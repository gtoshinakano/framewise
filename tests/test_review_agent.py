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

    def box_mai(self):
        """Mai in the scene (a named box on cut 1), so lines may be given to her (EP5_FIXES B2)."""
        with db.connect() as conn:
            conn.execute("""INSERT INTO character_detections(id,run_id,position,box_json,character_context_id,label_source)
                VALUES ('d3','r1','first','[950,100,1100,500]',?,'manual')""", (MAI,))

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


class LeaveAndWorklistTest(Base):
    """EP5_FIXES B1: a box the agent leaves unnamed settles the gate, and the worklist covers every gate."""

    def gate_cuts(self):
        from app import review_report
        with db.connect() as conn:
            report = review_report.report(conn, 'e')
        return {item['cut'] for item in report['gates']['first_frame']} | {item['cut'] for item in report['gates']['target_frames']}

    def worklist_cuts(self):
        from app import review_agent_batch
        with db.connect() as conn:
            stages = review_agent_batch.worklist(conn, 'e')['stages']
        found = set()
        for entry in stages:
            if entry['stage'] in ('names', 'targets'):
                for part in str(entry['cuts']).split(','):
                    if part.strip():
                        first, _, last = part.strip().partition('-')
                        found.update(range(int(first), int(last or first) + 1))
        return found

    def test_leave_writes_left_settles_the_gate_and_undoes(self):
        self.assertEqual(self.gate_cuts(), {1})
        self.assertIn(1, self.worklist_cuts())
        short = self.act('c1', 'characters', [{'do': 'leave', 'box': 'B1', 'why': 'dark'}]).json()
        self.assertIn('why', short['refused'][0]['reason'])
        answer = self.act('c1', 'characters', [{'do': 'leave', 'box': 'B1', 'why': 'a blurred figure behind glass, no face'}]).json()
        self.assertEqual(answer['refused'], [])
        self.assertEqual(db.one("SELECT label_source FROM character_detections WHERE id='d1'")['label_source'], 'left')
        self.assertEqual(self.gate_cuts(), set())
        self.assertNotIn(1, self.worklist_cuts())
        from app import cut_readiness
        with db.connect() as conn:
            self.assertNotIn('box 1 has no character', ' '.join(cut_readiness.cut(conn, 'c1')['held']['visual']))
        self.assertEqual(self.client.post(f"/api/agent-decisions/{answer['applied'][0]['decision_id']}/undo").status_code, 200)
        self.assertIsNone(db.one("SELECT label_source FROM character_detections WHERE id='d1'")['label_source'])

    def test_recognition_rerun_never_relabels_a_left_box(self):
        from app import anime_bulk
        self.act('c1', 'characters', [{'do': 'leave', 'box': 'B1', 'why': 'a blurred figure behind glass, no face'}])
        with db.connect() as conn:
            conn.execute("UPDATE character_detections SET label_source='manual' WHERE id='d2'")
            eligible = anime_bulk.eligible_cuts(conn, 'e', 'recognize', rerun=True)
        self.assertNotIn('c1', [cut['id'] if isinstance(cut, dict) else cut for cut in eligible])

    def test_an_open_target_question_on_a_replaced_run_is_settled(self):
        from app import character_decisions
        with db.connect() as conn:
            conn.execute("""INSERT INTO target_detection_runs(id,cut_id,selection_key,cut_start,cut_end,frames_json) VALUES ('old','c1','k0',0,5,?)""",
                         (json.dumps([{'ordinal': 3, 'review': {'flags': ['low_match']}}]),))
            conn.execute("""INSERT INTO target_detection_runs(id,cut_id,selection_key,cut_start,cut_end,frames_json) VALUES ('new','c1','k1',0,5,'[]')""")
            evidence = {'run_id': 'old', 'frames': [{'ordinal': 3, 'frame': 'F2', 'flags': ['low_match']}], 'unnamed_colours': []}
            self.assertTrue(character_decisions.target_settled(conn, evidence))
            evidence['run_id'] = 'new'
            self.assertTrue(character_decisions.target_settled(conn, evidence))  # the current run has no flag there


class AbsentSpeakerTest(Base):
    """EP5_FIXES B2: an automatic line given to someone nobody boxed in the scene is a speakers item and needs off_screen."""

    def setUp(self):
        super().setUp()
        with db.connect() as conn:
            conn.execute("INSERT INTO context_items(id,project_id,kind,title,content) VALUES ('ch-rio','p','character','Rio','')")
            conn.execute("""INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,speaker_label,character_context_id,origin,speaker_source,confidence)
                VALUES ('t4','e',11,12,'Listen.','SPEAKER_03','ch-rio','model','model','medium')""")

    def speaker_items(self):
        from app import review_agent_batch
        with db.connect() as conn:
            return list(review_agent_batch.items(conn, 'e', 'speakers'))

    def test_absent_line_is_an_item_and_the_guard_wants_off_screen(self):
        found = [item for item in self.speaker_items() if item['key'] == 't4']
        self.assertEqual(len(found), 1)
        self.assertIn('not in this scene', found[0]['check'])
        refused = self.act('c3', 'voices', [{'do': 'speaker', 'lines': ['L1'], 'character': 'Rio', 'why': 'voice'}]).json()
        self.assertIn('off_screen', refused['refused'][0]['reason'])
        kept = self.act('c3', 'voices', [{'do': 'speaker', 'lines': ['L1'], 'character': 'Rio', 'off_screen': True,
                                          'why': 'she calls on the phone from home'}]).json()
        self.assertEqual(kept['refused'], [])
        self.assertEqual([item for item in self.speaker_items() if item['text'] == 'Listen.'], [])

    def test_a_narrator_or_a_boxed_character_is_not_absent(self):
        from app import autopilot_profile
        with db.connect() as conn:
            autopilot_profile.save(conn, 'p', {'narrators': ['ch-rio']})
        self.assertEqual([item for item in self.speaker_items() if item['key'] == 't4'], [])
        with db.connect() as conn:
            autopilot_profile.save(conn, 'p', {})
            conn.execute("UPDATE character_detections SET character_context_id='ch-rio' WHERE id='d1'")  # cut 1 is two cuts away
        self.assertEqual([item for item in self.speaker_items() if item['key'] == 't4'], [])


class OwnershipTest(Base):
    """EP5_FIXES B4: a live session owns its cuts; a change after another agent read a cut is refused."""

    def setUp(self):
        super().setUp()
        with db.connect() as conn:  # the base block run (cuts 1-3) is done
            conn.execute("UPDATE agent_runs SET status='finished' WHERE id=?", (self.run,))
        self.run = self.client.post('/api/episodes/e/review-agent/runs', json={'agent': 'session'}).json()['id']

    def test_overlapping_sessions_and_writes_are_refused(self):
        claude = self.client.post('/api/episodes/e/review-agent/runs', json={'cuts': '1-2', 'agent': 'claude'}).json()['id']
        overlap = self.client.post('/api/episodes/e/review-agent/runs', json={'cuts': '2-3', 'agent': 'hermes'})
        self.assertEqual(overlap.status_code, 409)
        self.assertIn('claude', overlap.json()['detail'])
        hermes = self.client.post('/api/episodes/e/review-agent/runs', json={'cuts': '3', 'agent': 'hermes'}).json()['id']
        refused = self.client.post('/api/cuts/c1/review-agent/characters', json={'actions': [{'do': 'name', 'box': 'B1', 'character': 'Mai'}],
                                                                                 'run_id': hermes})
        self.assertEqual(refused.status_code, 409)
        self.assertIn("another agent's session", refused.json()['detail'])
        mine = self.client.post('/api/cuts/c1/review-agent/characters', json={'actions': [{'do': 'name', 'box': 'B1', 'character': 'Mai'}],
                                                                              'run_id': claude})
        self.assertEqual(mine.json()['refused'], [])
        with db.connect() as conn:  # a session that went quiet stops owning its cuts
            conn.execute("UPDATE agent_runs SET active_at=datetime('now','-11 minutes'),started_at=datetime('now','-11 minutes') WHERE id=?", (claude,))
        later = self.client.post('/api/cuts/c1/review-agent/characters', json={'actions': [{'do': 'confirm', 'box': 'B1'}], 'run_id': hermes})
        self.assertEqual(later.status_code, 200, later.text)

    def test_the_same_agent_takes_its_cuts_back_when_restarted(self):
        first = self.client.post('/api/episodes/e/review-agent/runs', json={'cuts': '1-2', 'agent': 'claude'}).json()['id']
        again = self.client.post('/api/episodes/e/review-agent/runs', json={'cuts': '1-2', 'agent': 'claude'})
        self.assertEqual(again.status_code, 200, again.text)
        with db.connect() as conn:
            self.assertEqual(conn.execute('SELECT status FROM agent_runs WHERE id=?', (first,)).fetchone()[0], 'finished')
        stale = self.client.post('/api/cuts/c1/review-agent/characters', json={'actions': [{'do': 'confirm', 'box': 'B1'}], 'run_id': first})
        self.assertEqual(stale.status_code, 409)  # the replaced run no longer writes there
        mine = self.client.post('/api/cuts/c1/review-agent/characters', json={'actions': [{'do': 'confirm', 'box': 'B1'}], 'run_id': again.json()['id']})
        self.assertEqual(mine.status_code, 200, mine.text)

    def test_a_change_after_reading_is_refused(self):
        import time
        seen = time.time() - 5
        other = self.client.post('/api/episodes/e/review-agent/runs', json={'agent': 'hermes'}).json()['id']
        self.client.post('/api/cuts/c1/review-agent/characters', json={'actions': [{'do': 'name', 'box': 'B1', 'character': 'Mai'}], 'run_id': other})
        stale = self.client.post('/api/cuts/c1/review-agent/characters', json={'actions': [{'do': 'remove', 'box': 'B1', 'why': 'background'}],
                                                                               'run_id': self.run, 'seen': seen})
        self.assertEqual(stale.status_code, 409)
        self.assertIn('read it again', stale.json()['detail'])
        fresh = self.client.post('/api/cuts/c1/review-agent/characters', json={'actions': [{'do': 'confirm', 'box': 'B1'}],
                                                                               'run_id': self.run, 'seen': time.time() + 1})
        self.assertEqual(fresh.status_code, 200, fresh.text)

    def test_a_session_that_reads_stays_live(self):
        # Ep 6: a session reading for over ten minutes (or focused again) lost its cuts though its agent still worked
        claude = self.client.post('/api/episodes/e/review-agent/runs', json={'cuts': '1-2', 'agent': 'claude'}).json()['id']
        with db.connect() as conn:
            conn.execute("UPDATE agent_runs SET active_at=datetime('now','-11 minutes'),started_at=datetime('now','-11 minutes') WHERE id=?", (claude,))
        self.assertEqual(self.client.post(f'/api/agent-runs/{claude}/active').status_code, 200)
        overlap = self.client.post('/api/episodes/e/review-agent/runs', json={'cuts': '2', 'agent': 'hermes'})
        self.assertEqual(overlap.status_code, 409)
        self.client.post(f'/api/agent-runs/{claude}/finish', json={'summary': {}})
        self.assertEqual(self.client.post(f'/api/agent-runs/{claude}/active').status_code, 409)

    def test_an_app_rule_written_after_reading_does_not_refuse(self):
        # Ep 6 cut 3: a re-run review accepted an emotion (a decision without a run) and the agent's answer was refused
        import time
        seen = time.time() - 5
        with db.connect() as conn:
            conn.execute("""INSERT INTO agent_decisions(id,episode_id,cut_id,kind,tier,target_table,target_id,before_json,after_json)
                VALUES ('app1','e','c1','review_answers','rules','cut_brief_instructions','c1','{}','{}')""")
        answer = self.client.post('/api/cuts/c1/review-agent/characters', json={'actions': [{'do': 'name', 'box': 'B1', 'character': 'Mai'}],
                                                                                'run_id': self.run, 'seen': seen})
        self.assertEqual(answer.status_code, 200, answer.text)


class ContinuityNameTest(Base):
    """EP5_FIXES C1: a name carried from the cut next to it, logged as continuity; look-alikes still need a comparison."""

    def setUp(self):
        super().setUp()
        with db.connect() as conn:
            conn.execute("""INSERT INTO character_detection_runs(id,cut_id,cut_start,cut_end,frames_json,model_id,phase) VALUES ('r2','c2',5,10,?,'m','complete')""",
                         (json.dumps([{'position': 'first', 'time': 5, 'image_size': [1280, 720]}]),))
            conn.execute("""INSERT INTO character_detections(id,run_id,position,box_json,character_context_id,label_source)
                VALUES ('e1','r2','first','[100,100,500,700]',NULL,NULL)""")

    def test_continuity_needs_a_confirmed_neighbour_and_no_look_alike(self):
        action = {'do': 'name', 'box': 'B1', 'character': 'Sakuta', 'continuity': True, 'why': 'same jacket and place as in cut 1'}
        from app import autopilot_profile
        with db.connect() as conn:
            autopilot_profile.save(conn, 'p', {'look_alikes': [[SAKUTA, MAI]]})
        self.assertIn('look-alike', self.act('c2', 'characters', [action]).json()['refused'][0]['reason'])
        with db.connect() as conn:
            autopilot_profile.save(conn, 'p', {})
        answer = self.act('c2', 'characters', [action]).json()
        self.assertEqual(answer['refused'], [])
        evidence = json.loads(db.one("SELECT evidence_json FROM agent_decisions WHERE target_id='e1'")['evidence_json'])
        self.assertEqual(evidence['continuity'], {'confirmed_on_cut': 1})
        self.assertIn('within', self.act('c2', 'characters', [{**action, 'character': 'Mai'}]).json()['refused'][0]['reason'])


class ReviewSurfaceTest(Base):
    """EP5_FIXES C3/C4: change only an agent's answer, answer_text when no option fits, contradictions listed once."""

    def setUp(self):
        super().setUp()
        content = {'summary': 's', 'questions': [
            {'id': 'q1', 'topic': 'emotion', 'character': 'Mai', 'question': 'Calm or tense?', 'options': [{'id': 'a', 'text': 'calm'}, {'id': 'b', 'text': 'tense'}], 'recommended': 'a'},
            {'id': 'q2', 'topic': 'objects', 'character': '', 'question': 'What does she hold?', 'options': [{'id': 'a', 'text': 'a cup'}, {'id': 'b', 'text': 'a phone'}], 'recommended': 'a'}],
            'visual_check': [{'character': 'Mai', 'picture': 'F1', 'claim': 'smiles', 'verdict': 'contradicts'},
                             {'character': 'Sakuta', 'picture': 'F2', 'claim': 'sits', 'verdict': 'contradicts'}]}
        with db.connect() as conn:
            conn.execute('INSERT INTO analysis_results(id,cut_id,kind,title,content,settings_json) VALUES (?,?,?,?,?,?)',
                         ('rv', 'c1', 'cut_description', 'Consistency summary', json.dumps(content), json.dumps({'structured_type': 'consistency_summary'})))

    def test_change_answer_text_and_contradictions(self):
        packet = self.client.get('/api/cuts/c1/review-agent/review').json()
        self.assertEqual([item['character'] for item in packet['contradictions']], ['Sakuta'])  # Mai's is question q1's business
        self.assertEqual(self.act('c1', 'review', [{'question': 'q1', 'option': 'a'}]).json()['refused'], [])
        changed = self.act('c1', 'review', [{'do': 'change', 'question': 'q1', 'option': 'b', 'why': 'her fists are clenched'}]).json()
        self.assertEqual(changed['refused'], [])
        self.assertIn('Emotion (Mai): tense', db.one("SELECT content FROM cut_brief_instructions WHERE cut_id='c1'")['content'])
        with db.connect() as conn:  # the person writes their own answer
            conn.execute("UPDATE cut_brief_instructions SET content='- Emotion (Mai): calm' WHERE cut_id='c1'")
        refused = self.act('c1', 'review', [{'do': 'change', 'question': 'q1', 'option': 'b', 'why': 'clenched fists'}]).json()
        self.assertIn('by the person', refused['refused'][0]['reason'])
        text = self.act('c1', 'review', [{'do': 'answer_text', 'question': 'q2', 'text': 'a paper bag', 'why': 'no option fits the picture'}]).json()
        self.assertEqual(text['refused'], [])
        self.assertIn('a paper bag', db.one("SELECT content FROM cut_brief_instructions WHERE cut_id='c1'")['content'])


class VoicesTest(Base):
    def test_speaker_and_leave_write_revisions_and_undo_restores(self):
        self.box_mai()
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
        self.box_mai()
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


class ErgonomicsTest(Base):
    """EP5_FIXES E1/E2: handles stay those of the packet within one request; an unused colour number opens that colour."""

    def test_handles_are_stable_within_a_request(self):
        with db.connect() as conn:
            conn.execute("""INSERT INTO character_detections(id,run_id,position,box_json) VALUES ('d4','r1','first','[950,100,1100,500]')""")
        # B1 removed first: B3 still means d4 (it would be B2 after the removal)
        answer = self.act('c1', 'characters', [{'do': 'remove', 'box': 'B1', 'why': 'a background passer-by'},
                                              {'do': 'remove', 'box': 'B3', 'why': 'a background passer-by'},
                                              {'do': 'remove', 'box': 'B1', 'why': 'again'}]).json()
        self.assertEqual([a['action']['box'] for a in answer['applied']], ['B1', 'B3'])
        self.assertIn('B1 was already removed by this request', answer['refused'][0]['reason'])
        self.assertEqual({row['id'] for row in db.all_rows("SELECT id FROM character_detections WHERE run_id='r1'")}, {'d2'})

    def test_add_box_with_an_unused_colour_opens_it(self):
        from unittest import mock
        from app import target_characters_api
        with db.connect() as conn:
            conn.execute("""INSERT INTO target_detection_runs(id,cut_id,selection_key,cut_start,cut_end,frames_json,candidates_json,input_json)
                VALUES ('tr','c1','k',0,5,'[]','[]','{}')""")
            conn.execute("INSERT INTO target_slots(run_id,slot,origin) VALUES ('tr',0,'first_frame')")
        state = {'run': {'id': 'tr', 'frames': [{'ordinal': 1, 'mirror': True, 'image_size': [1280, 720]}, {'ordinal': 9, 'image_size': [1280, 720]}],
                         'slots': [{'slot': 0, 'ignored': False}], 'detections': []}}
        with mock.patch.object(ra, '_target_state', lambda cut_id, conn: state), \
                mock.patch.object(target_characters_api, 'add_box_in', lambda conn, run_id, body: {'slot': body.slot}):
            answer = self.act('c1', 'targets', [{'do': 'add_box', 'frame': 'F2', 'xyxy': [100, 100, 300, 600], 'colour': 4, 'why': 'she walks in'}]).json()
        self.assertEqual(answer['refused'], [], answer)
        self.assertEqual({row['slot'] for row in db.all_rows("SELECT slot FROM target_slots WHERE run_id='tr'")}, {0, 3})

    def test_promote_with_an_unused_colour_opens_it(self):
        # Episode 6 cut 40: Marika walks in; promoting her crops to colour 3 was refused ("no colour 3")
        from unittest import mock
        from app import target_characters_api
        with db.connect() as conn:
            conn.execute("""INSERT INTO target_detection_runs(id,cut_id,selection_key,cut_start,cut_end,frames_json,candidates_json,input_json)
                VALUES ('tr','c1','k',0,5,'[]','[]','{}')""")
            conn.execute("INSERT INTO target_slots(run_id,slot,origin) VALUES ('tr',0,'first_frame')")
        state = {'run': {'id': 'tr', 'frames': [{'ordinal': 1, 'mirror': True, 'image_size': [1280, 720]}, {'ordinal': 9, 'image_size': [1280, 720]}],
                         'slots': [{'slot': 0, 'ignored': False}], 'detections': []}}
        seen = []
        with mock.patch.object(ra, '_target_state', lambda cut_id, conn: state), \
                mock.patch.object(target_characters_api, 'decide_candidate_in', lambda conn, run_id, candidate, body: seen.append(body.slot)):
            answer = self.act('c1', 'targets', [{'do': 'promote', 'candidate': 'cand-1', 'colour': 3, 'why': 'she walks in'},
                                               {'do': 'promote', 'candidate': 'cand-2', 'colour': 3, 'why': 'still her'}]).json()
        self.assertEqual(answer['refused'], [], answer)
        self.assertEqual(seen, [2, 2])
        self.assertEqual({row['slot'] for row in db.all_rows("SELECT slot FROM target_slots WHERE run_id='tr'")}, {0, 2})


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
        self.box_mai()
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
