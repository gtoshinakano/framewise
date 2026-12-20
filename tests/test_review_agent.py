"""The review agent's blocks, packets and undoable actions (review_agent.py, review_agent_api.py; docs/review-agent.md)."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app import agent_log, db, media, review_agent as ra, review_decisions
from app.main import app

MAI, SAKUTA = 'ch-mai', 'ch-sakuta'


def cut(index, start, end, enabled=1):
    return {'id': f'c{index + 1}', 'cut_index': index, 'start_time': start, 'end_time': end, 'analysis_enabled': enabled}


def line(start, end):
    return {'start_time': start, 'end_time': end}


class PlanBlocksTest(unittest.TestCase):
    def test_short_episode_is_one_block(self):
        plan = ra.plan_blocks([cut(0, 0, 10), cut(1, 10, 25)], [])
        self.assertEqual([(b['from_cut'], b['to_cut']) for b in plan], [(1, 2)])

    def test_splits_under_the_limit_at_a_clean_edge_with_the_longest_silence(self):
        cuts = [cut(i, i * 30.0, i * 30.0 + 30) for i in range(8)]  # 240 s
        lines = [line(58, 62),            # crosses the edge at 60
                 line(100, 119.5),        # 0.5 s before 120
                 line(181, 190)]          # 1 s after 180: less silence (±5 s window) than around 150
        plan = ra.plan_blocks(cuts, lines, max_seconds=180, min_seconds=20)
        self.assertTrue(all(block['seconds'] <= 180 for block in plan))
        edges = [block['end'] for block in plan[:-1]]
        self.assertNotIn(60, edges)
        self.assertEqual(edges[0], 150)

    def test_sequenced_cuts_form_their_own_block(self):
        cuts = [cut(i, i * 10.0, i * 10.0 + 10) for i in range(5)]
        plan = ra.plan_blocks(cuts, [], [(1, 2, 's1', 'Rooftop')])
        self.assertEqual([(b['from_cut'], b['to_cut'], bool(b.get('sequence'))) for b in plan], [(1, 1, False), (2, 3, True), (4, 5, False)])

    def test_reports_speech_across_block_edges(self):
        plan = ra.plan_blocks([cut(i, i * 100.0, i * 100.0 + 100) for i in range(3)], [line(195, 205)], max_seconds=180)
        self.assertIn('end', plan[1].get('speech_crosses', []))  # 200 is the only edge and it is inside speech


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = (db.DATA_DIR, db.DB_PATH, media.DATA_DIR)
        db.DATA_DIR = media.DATA_DIR = Path(self.tmp.name)
        db.DB_PATH = db.DATA_DIR / 'app.sqlite3'
        db.init_db()
        with db.connect() as conn:
            conn.execute("INSERT INTO projects(id,title) VALUES ('p','P')")
            conn.execute("""INSERT INTO episodes(id,project_id,title,original_filename,original_ext,status,settings_json,duration,has_audio)
                VALUES ('e','p','Episode','a.mp4','.mp4','ready','{}',20,1)""")
            for character, title in ((MAI, 'Mai'), (SAKUTA, 'Sakuta')):
                conn.execute("INSERT INTO context_items(id,project_id,kind,title,content) VALUES (?,?,'character',?,'')", (character, 'p', title))
            for index in range(3):
                conn.execute('INSERT INTO cuts(id,episode_id,cut_index,start_time,end_time) VALUES (?,?,?,?,?)',
                             (f'c{index + 1}', 'e', index, index * 5.0, index * 5.0 + 5))
            conn.execute("""INSERT INTO character_detection_runs(id,cut_id,cut_start,cut_end,frames_json,model_id,phase) VALUES ('r1','c1',0,5,?,'m','complete')""",
                         (json.dumps([{'position': 'first', 'time': 0, 'image_size': [1280, 720]}]),))
            conn.execute("""INSERT INTO character_detections(id,run_id,position,box_json,character_context_id,label_source,candidates_json)
                VALUES ('d1','r1','first','[100,100,500,700]',NULL,NULL,?),('d2','r1','first','[700,100,900,600]',?, 'manual',NULL)""",
                         (json.dumps([{'character_id': MAI, 'score': 0.7}]), SAKUTA))
            conn.execute("""INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,speaker_label,origin)
                VALUES ('t1','e',0.5,2,'Hello.','SPEAKER_01','model'),('t2','e',2.5,4,'Bye.','SPEAKER_01','model')""")
            conn.execute("""INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,speaker_label,character_context_id,origin,speaker_source)
                VALUES ('t3','e',6,7,'Mine.','SPEAKER_02',?,'model','manual')""", (SAKUTA,))
        self.client = TestClient(app)
        self.run = self.client.post('/api/episodes/e/review-agent/runs', json={'from_cut': 1, 'to_cut': 3, 'model': 'test'}).json()['id']

    def tearDown(self):
        db.DATA_DIR, db.DB_PATH, media.DATA_DIR = self.old
        self.tmp.cleanup()

    def act(self, cut_id, surface, actions, **extra):
        return self.client.post(f'/api/cuts/{cut_id}/review-agent/{surface}', json={'actions': actions, 'run_id': self.run, **extra})


class CharactersTest(Base):
    def test_packet_numbers_boxes_and_marks_the_persons(self):
        packet = self.client.get('/api/cuts/c1/review-agent/characters').json()
        self.assertEqual([b['box'] for b in packet['boxes']], ['B1', 'B2'])
        self.assertEqual(packet['unnamed'], ['B1'])
        self.assertTrue(packet['boxes'][1]['set_by_person'])
        self.assertEqual(packet['boxes'][0]['candidates'][0]['character'], 'Mai')

    def test_dry_run_changes_nothing_and_refusals_are_reported(self):
        answer = self.act('c1', 'characters', [{'do': 'name', 'box': 'B1', 'character': 'Mai'}, {'do': 'remove', 'box': 'B2'}], dry_run=True).json()
        self.assertEqual(len(answer['applied']), 1)
        self.assertIn('person', answer['refused'][0]['reason'])
        self.assertIsNone(db.one("SELECT character_context_id FROM character_detections WHERE id='d1'")['character_context_id'])
        with db.connect() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM agent_decisions").fetchone()[0], 0)

    def test_name_add_and_undo_the_run(self):
        answer = self.act('c1', 'characters', [{'do': 'name', 'box': 'B1', 'character': 'mai', 'why': 'hair'},
                                              {'do': 'add', 'xyxy': [950, 100, 1100, 500], 'character': 'Unregistered', 'not_these': ['Mai', 'Sakuta']}]).json()
        self.assertEqual(answer['refused'], [])
        row = db.one("SELECT character_context_id,label_source FROM character_detections WHERE id='d1'")
        self.assertEqual((row['character_context_id'], row['label_source']), (MAI, 'agent'))
        self.assertEqual(len(answer['now']['boxes']), 3)
        self.assertEqual(answer['now']['boxes'][2]['character'], 'Unregistered 1')
        tiers = {r['tier'] for r in db.all_rows('SELECT tier FROM agent_decisions WHERE run_id=?', (self.run,))}
        self.assertEqual(tiers, {'reviewer'})
        undone = self.client.post(f'/api/agent-runs/{self.run}/undo').json()
        self.assertEqual(undone['conflicts'], [])
        self.assertIsNone(db.one("SELECT character_context_id FROM character_detections WHERE id='d1'")['character_context_id'])
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM character_detections WHERE run_id='r1'")['n'], 2)

    def test_undo_is_row_level(self):
        answer = self.act('c1', 'characters', [{'do': 'add', 'xyxy': [950, 100, 1100, 500]}]).json()
        decision = answer['applied'][0]['decision_id']
        with db.connect() as conn:  # someone else changes another box of the same run afterwards
            conn.execute("UPDATE character_detections SET box_json='[110,100,500,700]' WHERE id='d1'")
        self.assertEqual(self.client.post(f'/api/agent-decisions/{decision}/undo').status_code, 200)
        rows = {r['id']: r['box_json'] for r in db.all_rows("SELECT id,box_json FROM character_detections WHERE run_id='r1'")}
        self.assertEqual(set(rows), {'d1', 'd2'})
        self.assertEqual(rows['d1'], '[110,100,500,700]')  # the other change stays

    def test_undo_refuses_when_its_own_row_changed(self):
        answer = self.act('c1', 'characters', [{'do': 'add', 'xyxy': [950, 100, 1100, 500]}]).json()
        added = [b for b in answer['now']['boxes'] if b['xyxy'][0] == 950][0]['id']
        with db.connect() as conn:
            conn.execute("UPDATE character_detections SET box_json='[940,100,1100,500]' WHERE id=?", (added,))
        self.assertEqual(self.client.post(f"/api/agent-decisions/{answer['applied'][0]['decision_id']}/undo").status_code, 409)

    def test_unknown_name_is_refused_with_suggestions(self):
        answer = self.act('c1', 'characters', [{'do': 'name', 'box': 'B1', 'character': 'Rio'}]).json()
        self.assertEqual(answer['applied'], [])
        self.assertIn('Rio', answer['refused'][0]['reason'])

    def test_sequenced_cut_is_refused(self):
        with db.connect() as conn:
            conn.execute("""INSERT INTO sequences(id,episode_id,title,first_cut_id,last_cut_id,start_time,end_time,cuts_json) VALUES ('s','e','S','c1','c1',0,5,'[]')""")
        self.assertEqual(self.act('c1', 'characters', [{'do': 'name', 'box': 'B1', 'character': 'Mai'}]).status_code, 409)


class VoicesTest(Base):
    def test_speaker_and_leave_write_revisions_and_undo_restores(self):
        packet = self.client.get('/api/cuts/c1/review-agent/voices').json()
        self.assertEqual(packet['open'], ['L1', 'L2'])
        answer = self.act('c1', 'voices', [{'do': 'speaker', 'lines': ['L1'], 'character': 'Mai'}, {'do': 'leave', 'lines': ['L2']}]).json()
        self.assertEqual(answer['refused'], [])
        current = {r['text']: r for r in db.all_rows("SELECT text,character_context_id,speaker_source FROM transcript_segments WHERE superseded_by IS NULL AND deleted=0")}
        self.assertEqual((current['Hello.']['character_context_id'], current['Hello.']['speaker_source']), (MAI, 'agent'))
        self.assertEqual(current['Bye.']['speaker_source'], 'left_unknown')
        self.assertEqual(self.client.get('/api/cuts/c1/review-agent/voices').json()['open'], [])
        self.client.post(f'/api/agent-runs/{self.run}/undo')
        current = {r['text']: r for r in db.all_rows("SELECT text,character_context_id,speaker_source FROM transcript_segments WHERE superseded_by IS NULL AND deleted=0")}
        self.assertIsNone(current['Hello.']['character_context_id'])
        self.assertIsNone(current['Bye.']['speaker_source'])

    def test_two_decisions_on_one_line_undo_newest_first(self):
        first = self.act('c1', 'voices', [{'do': 'speaker', 'lines': ['L1'], 'character': 'Mai'}]).json()['applied'][0]['decision_id']
        second = self.act('c1', 'voices', [{'do': 'speaker', 'lines': ['L1'], 'character': 'Sakuta'}]).json()['applied'][0]['decision_id']
        self.assertEqual(self.client.post(f'/api/agent-decisions/{second}/undo').status_code, 200)
        self.assertEqual(self.client.post(f'/api/agent-decisions/{first}/undo').status_code, 200)
        head = db.one("SELECT character_context_id FROM transcript_segments WHERE text='Hello.' AND superseded_by IS NULL AND deleted=0")
        self.assertIsNone(head['character_context_id'])

    def test_a_line_the_person_set_is_refused(self):
        answer = self.act('c2', 'voices', [{'do': 'speaker', 'lines': ['L1'], 'character': 'Mai'}]).json()
        self.assertEqual(answer['applied'], [])
        self.assertIn('person', answer['refused'][0]['reason'])


class ReadinessTest(Base):
    def test_blocks_and_readiness_routes(self):
        blocks = self.client.get('/api/episodes/e/review-agent/blocks').json()['blocks']
        self.assertEqual((blocks[0]['from_cut'], blocks[0]['to_cut']), (1, 3))
        state = self.client.get('/api/episodes/e/review-agent/readiness', params={'from_cut': 1, 'to_cut': 3}).json()
        self.assertFalse(state['ready_for_sequence'])
        self.assertIn(state['next'], ra.PHASES + ('wait',))
        self.assertIn(1, state['phases'].get('voices', []))
        self.assertEqual(self.client.get('/api/cuts/nope/review-agent/characters').status_code, 404)

    def test_failed_jobs_are_reported_until_a_later_job_settles_them(self):
        with db.connect() as conn:
            conn.execute("""INSERT INTO jobs(id,episode_id,pipeline,status,error,payload_json) VALUES
                ('j1','e','character_detect','failed','GPU gone','{"cut_id": "c2"}')""")
        state = self.client.get('/api/episodes/e/review-agent/readiness', params={'from_cut': 1, 'to_cut': 3}).json()
        self.assertEqual(state['failed_jobs'], [{'cut': 2, 'pipeline': 'character_detect', 'error': 'GPU gone'}])
        with db.connect() as conn:
            conn.execute("""INSERT INTO jobs(id,episode_id,pipeline,status,payload_json) VALUES ('j2','e','character_detect','done','{"cut_id": "c2"}')""")
        state = self.client.get('/api/episodes/e/review-agent/readiness', params={'from_cut': 1, 'to_cut': 3}).json()
        self.assertEqual(state['failed_jobs'], [])


class GuardsTest(Base):
    def test_nested_action_fields_are_flattened(self):
        flat = ra.flatten_action({'do': 'add_box', 'add_box': {'frame': 'F2', 'xyxy': [1, 2, 3, 4]}, 'why': 'w'})
        self.assertEqual(flat, {'do': 'add_box', 'frame': 'F2', 'xyxy': [1, 2, 3, 4], 'why': 'w'})
        self.assertEqual(ra.flatten_action({'name': {'box': 'B1', 'character': 'Mai'}})['do'], 'name')
        answer = self.act('c1', 'characters', [{'name': {'box': 'B1', 'character': 'Mai'}}], dry_run=True).json()
        self.assertEqual(len(answer['applied']), 1, answer)

    def test_a_second_box_over_the_same_area_is_refused(self):
        answer = self.act('c1', 'characters', [{'do': 'add', 'xyxy': [105, 100, 500, 700]}], dry_run=True).json()
        self.assertIn('B1 already covers that area', answer['refused'][0]['reason'])

    def test_the_other_surfaces_action_names_are_accepted(self):
        answer = self.act('c1', 'characters', [{'do': 'add_box', 'xyxy': [950, 100, 1100, 500]},
                                              {'do': 'teleport', 'box': 'B1'}], dry_run=True).json()
        self.assertEqual(answer['applied'][0]['action']['do'], 'add')
        self.assertIn('use name, confirm', answer['refused'][0]['reason'])

    def test_one_character_on_two_colours_is_reported(self):
        with db.connect() as conn:
            conn.execute("""INSERT INTO target_detection_runs(id,cut_id,selection_key,cut_start,cut_end,frames_json,candidates_json,input_json)
                VALUES ('tr','c2','k',5,10,'[]','[]','{}')""")
            for slot in (0, 1, 2):
                conn.execute("INSERT INTO target_slots(run_id,slot,origin,character_context_id,label_source,ignored) VALUES ('tr',?,'appeared',?,'manual',?)",
                             (slot, MAI if slot < 2 else SAKUTA, 0))
                conn.execute("INSERT INTO target_detections(id,run_id,frame_ordinal,slot,box_json,source) VALUES (?,?,?,?,?,?)",
                             (f'td{slot}', 'tr', 10 + slot, slot, '[0,0,10,10]', 'tracker'))
            self.assertEqual(ra.duplicate_colours(conn, 'c2'), {'Mai': [1, 2]})
            conn.execute("UPDATE target_slots SET ignored=1 WHERE run_id='tr' AND slot=1")
            self.assertEqual(ra.duplicate_colours(conn, 'c2'), {})


class NewCardTest(Base):
    def test_a_new_card_needs_the_nearby_cast_ruled_out(self):
        refused = self.act('c1', 'characters', [{'do': 'name', 'box': 'B1', 'character': 'unregistered'}]).json()
        self.assertIn('Sakuta', refused['refused'][0]['reason'])
        answer = self.act('c1', 'characters', [{'do': 'name', 'box': 'B1', 'character': 'unregistered', 'not_these': ['sakuta'],
                                                'why': 'older, different hair'}]).json()
        self.assertEqual(len(answer['applied']), 1, answer)
        summary = db.one("SELECT summary FROM agent_decisions WHERE tier='reviewer' ORDER BY rowid DESC LIMIT 1")['summary']
        self.assertIn('Unregistered 1', summary)


class AddressedNameTest(Base):
    def test_a_line_that_says_the_name_is_not_given_to_that_character(self):
        with db.connect() as conn:
            conn.execute("UPDATE transcript_segments SET text='さくた、待って。' WHERE id='t1'")
            conn.execute("INSERT INTO project_name_glossary(id,project_id,spelling,reading,character_context_id,part) VALUES ('g','p','咲太','さくた',?,'given')", (SAKUTA,))
        refused = self.act('c1', 'voices', [{'do': 'speaker', 'lines': ['L1'], 'character': 'Sakuta'}]).json()
        self.assertIn("Sakuta's name", refused['refused'][0]['reason'])
        self.assertEqual(len(self.act('c1', 'voices', [{'do': 'speaker', 'lines': ['L1'], 'character': 'Mai'}]).json()['applied']), 1)

    def test_dry_run_reports_what_it_would_leave(self):
        answer = self.act('c1', 'characters', [{'do': 'remove', 'box': 'B1'}], dry_run=True).json()
        self.assertEqual(len(answer['would_be']['boxes']), 1)
        self.assertEqual(len(answer['now']['boxes']), 2)


class ContinuityTest(Base):
    def setUp(self):
        super().setUp()
        with db.connect() as conn:  # cut 2 shows Sakuta on its first frame, cut 1 has him on B2
            conn.execute("""INSERT INTO character_detection_runs(id,cut_id,cut_start,cut_end,frames_json,model_id,phase) VALUES ('r2','c2',5,10,?,'m','complete')""",
                         (json.dumps([{'position': 'first', 'time': 5, 'image_size': [1280, 720]}]),))
            conn.execute("""INSERT INTO character_detections(id,run_id,position,box_json,character_context_id,label_source)
                VALUES ('e1','r2','first','[100,100,500,700]',?,'auto')""", (SAKUTA,))
            conn.execute("UPDATE character_detections SET label_source='auto' WHERE id='d2'")

    def test_one_person_is_never_named_on_two_boxes(self):
        # Episode 4 cut 63: Marika and the girl seen from behind were both named Marika
        answer = self.act('c1', 'characters', [{'do': 'name', 'box': 'B1', 'character': 'Mai'},
                                              {'do': 'name', 'box': 'B2', 'character': 'Mai', 'not_these': ['Sakuta'], 'why': 'a girl'}]).json()
        self.assertEqual(len(answer['applied']), 1, answer)
        self.assertIn('B1 is already Mai', answer['refused'][0]['reason'])

    def test_renaming_away_a_character_the_scene_shows_is_refused(self):
        answer = self.act('c1', 'characters', [{'do': 'name', 'box': 'B2', 'character': 'Mai'}]).json()
        self.assertEqual(answer['applied'], [])
        self.assertIn('Sakuta', answer['refused'][0]['reason'])
        again = self.act('c1', 'characters', [{'do': 'name', 'box': 'B2', 'character': 'Mai', 'not_these': ['Sakuta'], 'why': 'a girl'}]).json()
        self.assertEqual(len(again['applied']), 1, again)

    def test_an_existing_unregistered_card_needs_the_cast_ruled_out(self):
        self.client.post('/api/projects/p/unregistered-characters')
        answer = self.act('c1', 'characters', [{'do': 'name', 'box': 'B1', 'character': 'Unregistered 1'}]).json()
        self.assertIn('Sakuta', answer['refused'][0]['reason'])


class ReviewerTierTest(unittest.TestCase):
    def test_migration_keeps_rows_and_allows_the_reviewer_tier(self):
        conn = sqlite3.connect(':memory:')
        conn.row_factory = sqlite3.Row
        conn.execute("""CREATE TABLE agent_decisions (id TEXT PRIMARY KEY, run_id TEXT, episode_id TEXT NOT NULL, cut_id TEXT, kind TEXT NOT NULL,
            tier TEXT NOT NULL CHECK(tier IN ('rules','local','claude','human')), target_table TEXT NOT NULL, target_id TEXT NOT NULL,
            before_json TEXT, after_json TEXT, evidence_json TEXT, confidence REAL, note TEXT, created_at TEXT, undone_at TEXT, overridden_at TEXT)""")
        conn.execute("INSERT INTO agent_decisions(id,episode_id,kind,tier,target_table,target_id) VALUES ('a','e','k','rules','t','x')")
        before = {row[0] for row in conn.execute("PRAGMA table_info(agent_decisions)")}
        db.add_reviewer_tier(conn)
        self.assertEqual({row[0] for row in conn.execute("PRAGMA table_info(agent_decisions)")}, before)
        conn.execute("INSERT INTO agent_decisions(id,episode_id,kind,tier,target_table,target_id) VALUES ('b','e','k','reviewer','t','x')")
        self.assertEqual(conn.execute('SELECT COUNT(*) FROM agent_decisions').fetchone()[0], 2)
        db.add_reviewer_tier(conn)  # a second run changes nothing
        self.assertEqual(conn.execute('SELECT COUNT(*) FROM agent_decisions').fetchone()[0], 2)

    def test_reviewer_answers_count_as_the_persons_for_the_gate(self):
        conn = sqlite3.connect(':memory:')
        conn.row_factory = sqlite3.Row
        conn.execute("""CREATE TABLE agent_decisions (id TEXT, cut_id TEXT, kind TEXT, tier TEXT, target_table TEXT, target_id TEXT, after_json TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP, undone_at TEXT, overridden_at TEXT)""")
        conn.execute("""INSERT INTO agent_decisions(id,cut_id,kind,tier,target_table,target_id,after_json) VALUES ('a','c','review_answers','reviewer','cut_brief_instructions','c','{"instructions":"x"}')""")
        self.assertFalse(review_decisions.agent_wrote(conn, 'c', 'x'))


if __name__ == '__main__':
    unittest.main()
