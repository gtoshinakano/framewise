"""The review agent's batches (review_agent_batch.py; docs/review-agent.md, *Batches*): the worklist's stages and order,
the items each stage hands out, the voice no line covers, the new ``add``/``pad`` line actions and ``new_character``,
each undoable."""
import json
import tempfile
import unittest
import unittest.mock
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app import db, line_padding, media, review_agent_batch as batch, review_agent_lines as lines, vocal_track
from app.main import app

MAI, SAKUTA = 'ch-mai', 'ch-sakuta'


def write_vocals(directory, seconds, voiced):
    """A 16 kHz voice track with a 300 Hz tone in the ``voiced`` spans and silence elsewhere, marked ready."""
    directory.mkdir(parents=True, exist_ok=True)
    rate = 16000
    samples = np.zeros(int(seconds * rate), dtype=np.float32)
    for a, b in voiced:
        t = np.arange(int(a * rate), int(b * rate))
        samples[t] = 0.3 * np.sin(2 * np.pi * 300 * t / rate)
    with wave.open(str(directory / vocal_track.FILENAME), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((samples * 32767).astype('<i2').tobytes())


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
                VALUES ('e','p','Episode','a.mp4','.mp4','ready','{}',30,1)""")
            for character, title in ((MAI, 'Mai'), (SAKUTA, 'Sakuta')):
                conn.execute("INSERT INTO context_items(id,project_id,kind,title,content) VALUES (?,?,'character',?,'')", (character, 'p', title))
            for index in range(3):
                conn.execute('INSERT INTO cuts(id,episode_id,cut_index,start_time,end_time) VALUES (?,?,?,?,?)',
                             (f'c{index + 1}', 'e', index, index * 10.0, index * 10.0 + 10))
            frames = json.dumps([{'position': 'first', 'time': 0, 'image_size': [1280, 720]}])
            conn.execute("INSERT INTO character_detection_runs(id,cut_id,cut_start,cut_end,frames_json,model_id,phase) VALUES ('r1','c1',0,10,?,'m','complete')", (frames,))
            conn.execute("""INSERT INTO character_detections(id,run_id,position,box_json,character_context_id,label_source,candidates_json) VALUES
                ('d1','r1','first','[100,100,500,700]',NULL,NULL,?),
                ('d2','r1','first','[700,100,900,600]',?,'auto',?),
                ('d3','r1','first','[950,100,1100,600]',?,'manual',NULL)""",
                         (json.dumps([{'character_id': MAI, 'score': 0.7}]), MAI, json.dumps([{'character_id': MAI, 'score': 0.8}]), SAKUTA))
            conn.execute("INSERT INTO character_detection_runs(id,cut_id,cut_start,cut_end,frames_json,model_id,phase) VALUES ('r2','c2',10,20,?,'m','complete')", (frames,))
            rows = [('t1', 1.0, 2.0, 'こんにちは', MAI, 'voice', 'high', 'SPEAKER_01'),
                    ('t2', 3.0, 4.0, 'はい', MAI, 'manual', None, 'SPEAKER_01'),
                    ('t3', 11.0, 12.0, 'そうだね', None, None, None, 'SPEAKER_01'),
                    ('t4', 21.0, 22.0, 'Good morning', None, None, None, 'SPEAKER_02')]
            for row in rows:
                conn.execute("""INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,character_context_id,speaker_source,confidence,
                    speaker_label,origin) VALUES (?,?,?,?,?,?,?,?,?,'model')""", (row[0], 'e', *row[1:]))
        self.directory = media.episode_dir('p', 'e')
        write_vocals(self.directory, 30, [(0.95, 2.1), (2.95, 4.05), (6.0, 7.5), (10.9, 12.2), (20.9, 22.1)])
        self.client = TestClient(app)
        self.run = self.client.post('/api/episodes/e/review-agent/runs', json={'model': 'test'}).json()['id']
        self.ready = unittest.mock.patch.object(vocal_track, 'ready_path', lambda directory: directory / vocal_track.FILENAME)
        self.ready.start()

    def tearDown(self):
        self.ready.stop()
        db.DATA_DIR, db.DB_PATH, media.DATA_DIR = self.old
        self.tmp.cleanup()


class WorklistTest(Base):
    def test_stages_items_and_order(self):
        with db.connect() as conn:
            report = batch.worklist(conn, 'e')
            names = batch.items(conn, 'e', 'names')
            empty = batch.items(conn, 'e', 'empty')
            speakers = batch.items(conn, 'e', 'speakers')
            found = batch.items(conn, 'e', 'lines')
        stages = {entry['stage']: entry for entry in report['stages']}
        self.assertEqual([entry['stage'] for entry in report['stages']], list(batch.STAGES))
        # d1 is unnamed, d2 an automatic label nobody confirmed; d3 is the person's and never handed out
        self.assertEqual([(item['box'], item['kind']) for item in names], [('B1', 'unnamed'), ('B2', 'unconfirmed')])
        self.assertEqual([item['cut'] for item in empty], [2])
        self.assertEqual(stages['names']['items'], 2)
        # the open lines: t3 and t4 (t1 is a high-confidence voice match, t2 the person's)
        self.assertEqual({item['key'] for item in speakers}, {'t3', 't4'})
        self.assertEqual(next(item for item in speakers if item['key'] == 't3')['label_usually'], {'Mai': 2})
        # cut 1 has voice no line covers (6.0-7.5 s), cut 3 a line in English
        by_cut = {item['cut']: item for item in found}
        self.assertEqual(by_cut[1]['voice_without_line'][0]['from'], 6.0)
        self.assertEqual(by_cut[3]['flagged'][0]['flags'], ['not_in_spoken_language'])
        self.assertIn(report['next'], ('prepare', 'names'))

    def test_skipped_items_are_not_handed_out_again(self):
        with db.connect() as conn:
            names = batch.items(conn, 'e', 'names', skipped={'c1:d1'})
        self.assertEqual([item['box'] for item in names], ['B2'])


class BehindTest(Base):
    def test_an_ignored_opening_colour_is_not_a_missing_one(self):
        # Ep6 cut 47: the shopper's colour was ignored; F1 then had one visible box against two first-frame boxes and the
        # worklist asked for Detect again although nothing on the first frame changed
        packet = {'run_id': 'tr', 'colours': [{'colour': 1}, {'colour': 2}, {'colour': 3, 'ignored': True}],
                  'frames': [{'frame': 'F1', 'boxes': [{'colour': 1}, {'colour': 2}, {'colour': 3}]}]}
        with db.connect() as conn:
            conn.execute("""INSERT INTO target_detection_runs(id,cut_id,selection_key,cut_start,cut_end,frames_json,candidates_json,input_json)
                VALUES ('tr','c1','k',0,10,'[]','[]','{}')""")
            for slot, detection in enumerate(('d1', 'd2', 'd3')):
                conn.execute('INSERT INTO target_slots(run_id,slot,origin,first_detection_id,ignored) VALUES (?,?,?,?,?)',
                             ('tr', slot, 'first_frame', detection, int(slot == 2)))
            self.assertFalse(batch._behind(conn, 'c1', packet))
            conn.execute("DELETE FROM target_slots WHERE run_id='tr' AND slot=2")  # a first-frame box with no colour
            packet['colours'] = packet['colours'][:2]
            packet['frames'][0]['boxes'] = packet['frames'][0]['boxes'][:2]
            self.assertTrue(batch._behind(conn, 'c1', packet))


class LineActionsTest(Base):
    def act(self, actions, cut='c1'):
        return self.client.post(f'/api/cuts/{cut}/review-agent/voices', json={'actions': actions, 'run_id': self.run}).json()

    def test_voice_without_line(self):
        with db.connect() as conn:
            found = lines.voice_without_line(conn, 'e', 0, 10)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]['start'], 6.0, places=1)

    def test_add_a_missed_line_wraps_it_in_its_voice_and_undo_removes_it(self):
        answer = self.act([{'do': 'add', 'from': 6.2, 'to': 7.3, 'text': 'ありがとう', 'character': 'Mai', 'why': 'voice without a line, heard ありがとう'}])
        self.assertEqual(answer['refused'], [])
        row = db.one("SELECT * FROM transcript_segments WHERE text='ありがとう' AND superseded_by IS NULL AND deleted=0")
        self.assertAlmostEqual(row['start_time'], 6.0 - line_padding.PAD_BEFORE, places=1)
        self.assertAlmostEqual(row['end_time'], 7.5 + line_padding.PAD_AFTER, places=1)
        self.assertEqual((row['origin'], row['character_context_id'], row['speaker_source']), ('model', MAI, 'agent'))
        self.assertEqual(self.client.post(f'/api/agent-runs/{self.run}/undo').json()['conflicts'], [])
        self.assertIsNone(db.one("SELECT 1 FROM transcript_segments WHERE text='ありがとう' AND superseded_by IS NULL AND deleted=0"))

    def test_a_short_interjection_is_wrapped_in_its_voice(self):
        answer = self.act([{'do': 'add', 'from': 6.6, 'to': 6.75, 'text': 'あ！', 'why': 'voice without a line, heard あ！'}])
        self.assertEqual(answer['refused'], [])
        row = db.one("SELECT * FROM transcript_segments WHERE text='あ！' AND superseded_by IS NULL AND deleted=0")
        self.assertLess(row['start_time'], 6.1)
        self.assertGreater(row['end_time'], 7.4)

    def test_checked_cut_leaves_the_lines_stage_until_it_changes(self):
        with db.connect() as conn:
            before = [item['cut'] for item in batch.items(conn, 'e', 'lines')]
        self.assertTrue(before)
        refused = self.act([{'do': 'checked', 'why': 'x'}])['refused']
        self.assertIn('Say in "why"', refused[0]['reason'])
        answer = self.act([{'do': 'checked', 'why': 'the stretch is music, no words'}])
        self.assertEqual(answer['refused'], [])
        with db.connect() as conn:
            self.assertNotIn(1, [item['cut'] for item in batch.items(conn, 'e', 'lines')])
        self.act([{'do': 'rewrite', 'line': 't1', 'text': 'こんばんは', 'why': 'heard こんばんは'}])
        with db.connect() as conn:
            self.assertIn(1, [item['cut'] for item in batch.items(conn, 'e', 'lines')])

    def test_a_speaker_given_later_keeps_the_cut_checked(self):
        # Ep 6 cut 52: naming who says お (a new revision, the same words and times) put the cut back in the lines stage
        self.assertEqual(self.act([{'do': 'checked', 'why': 'the stretch is music, no words'}])['refused'], [])
        row = db.one("SELECT * FROM transcript_segments WHERE id='t1'")
        with db.connect() as conn:
            conn.execute("""INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,character_context_id,speaker_source,origin,parent_id)
                VALUES ('t1b','e',?,?,?,?,'agent','model','t1')""", (row['start_time'], row['end_time'], row['text'], SAKUTA))
            conn.execute("UPDATE transcript_segments SET superseded_by='t1b' WHERE id='t1'")
            self.assertNotIn(1, [item['cut'] for item in batch.items(conn, 'e', 'lines')])

    def test_a_check_made_with_the_older_print_still_counts(self):
        with db.connect() as conn:
            cut = conn.execute("SELECT * FROM cuts WHERE id='c1'").fetchone()
            old = lines.checked_print(conn, 'e', cut, legacy=True)
        self.assertEqual(self.act([{'do': 'checked', 'why': 'the stretch is music, no words'}])['refused'], [])
        with db.connect() as conn:
            conn.execute("UPDATE agent_decisions SET after_json=? WHERE kind=?", (json.dumps({'print': old}), lines.KIND_LINES_CHECKED))
            self.assertNotIn(1, [item['cut'] for item in batch.items(conn, 'e', 'lines')])

    def test_a_line_across_cuts_is_checked_once_for_all_of_them(self):
        # Ep 6 cuts 10-18: one laugh over a montage was one worklist item per cut
        with db.connect() as conn:
            conn.execute("UPDATE transcript_segments SET end_time=22.3 WHERE id='t3'")
            conn.execute("UPDATE transcript_segments SET deleted=1 WHERE id='t4'")
        answer = self.act([{'do': 'checked', 'why': 'one laugh over two cuts, the words are right'}], cut='c2')
        self.assertEqual(answer['refused'], [])
        with db.connect() as conn:
            self.assertIsNotNone(lines.last_checked(conn, 'c3'))
            self.assertIsNone(lines.last_checked(conn, 'c1'))  # its own lines are not among the checked ones

    def test_add_refuses_a_copy_of_a_nearby_line(self):
        answer = self.act([{'do': 'add', 'from': 6.2, 'to': 7.3, 'text': 'こんにちは！', 'why': 'voice without a line, heard こんにちは'}])
        self.assertIn('already the line', answer['refused'][0]['reason'])

    def test_line_handles_by_id_follow_revisions(self):
        first = self.act([{'do': 'rewrite', 'line': 't1', 'text': 'こんばんは', 'why': 'heard こんばんは'}])
        self.assertEqual(first['refused'], [])
        second = self.act([{'do': 'retime', 'line': 't1', 'from': 0.9, 'to': 2.2, 'why': 'wrap the voice'}])
        self.assertEqual(second['refused'], [])
        row = db.one("SELECT * FROM transcript_segments WHERE text='こんばんは' AND superseded_by IS NULL AND deleted=0")
        self.assertAlmostEqual(row['start_time'], 0.9)

    def test_add_refuses_over_an_existing_line(self):
        answer = self.act([{'do': 'add', 'from': 1.0, 'to': 2.0, 'text': 'さようなら', 'why': 'heard it again'}])
        self.assertIn('already holds', answer['refused'][0]['reason'])

    def test_pad_wraps_automatic_lines_only(self):
        answer = self.act([{'do': 'pad', 'why': 'wrap the lines'}])
        self.assertEqual(answer['refused'], [])
        t1 = db.one("SELECT * FROM transcript_segments WHERE text='こんにちは' AND superseded_by IS NULL")
        self.assertAlmostEqual(t1['start_time'], 0.95 - line_padding.PAD_BEFORE, places=1)
        person = db.one("SELECT * FROM transcript_segments WHERE id='t2'")
        self.assertIsNone(person['superseded_by'])  # the person's line (speaker_source manual) stays


class PadRouteTest(Base):
    def test_pad_route_dry_run_and_apply(self):
        dry = self.client.post('/api/episodes/e/transcript/pad', json={'dry_run': True}).json()
        self.assertGreaterEqual(dry['padded'], 2)
        self.assertIsNone(db.one("SELECT superseded_by FROM transcript_segments WHERE id='t1'")['superseded_by'])
        done = self.client.post('/api/episodes/e/transcript/pad', json={}).json()
        self.assertEqual(done['padded'], dry['padded'])
        self.assertIsNotNone(db.one("SELECT superseded_by FROM transcript_segments WHERE id='t1'")['superseded_by'])
        self.assertIsNone(db.one("SELECT superseded_by FROM transcript_segments WHERE id='t2'")['superseded_by'])


class NewCharacterTest(Base):
    def test_new_character_labels_the_box_and_undo_removes_it(self):
        answer = self.client.post('/api/cuts/c1/review-agent/characters', json={'run_id': self.run, 'actions': [
            {'do': 'new_character', 'box': 'B1', 'name': "Mai's classmate", 'why': 'speaks in cuts 3 and 5; the lines call her Mai\'s classmate'}]}).json()
        self.assertEqual(answer['refused'], [])
        character = db.one("SELECT * FROM context_items WHERE title=?", ("Mai's classmate",))
        box = db.one("SELECT * FROM character_detections WHERE id='d1'")
        self.assertEqual((box['character_context_id'], box['label_source']), (character['id'], 'agent'))
        self.assertEqual(self.client.post(f'/api/agent-runs/{self.run}/undo').json()['conflicts'], [])
        self.assertIsNone(db.one("SELECT 1 FROM context_items WHERE title=?", ("Mai's classmate",)))
        self.assertIsNone(db.one("SELECT character_context_id FROM character_detections WHERE id='d1'")['character_context_id'])

    def test_new_character_needs_a_reason_and_never_a_card_name(self):
        answer = self.client.post('/api/cuts/c1/review-agent/characters', json={'run_id': self.run, 'actions': [
            {'do': 'new_character', 'box': 'B1', 'name': 'Unregistered 4', 'why': 'a person'}]}).json()
        self.assertTrue(answer['refused'])

    def test_a_name_undone_on_a_box_is_refused_again(self):
        body = {'run_id': self.run, 'actions': [{'do': 'new_character', 'box': 'B1', 'name': "Mai's classmate", 'why': 'speaks in cuts 3 and 5'}]}
        self.assertEqual(self.client.post('/api/cuts/c1/review-agent/characters', json=body).json()['refused'], [])
        character = db.one("SELECT id FROM context_items WHERE title=?", ("Mai's classmate",))['id']
        with db.connect() as conn:  # as if a name decision on d1 had been undone
            conn.execute("INSERT INTO agent_decisions (id, run_id, episode_id, cut_id, kind, tier, target_table, target_id, before_json, after_json, "
                         "summary, created_at, undone_at) VALUES ('u1', ?, 'e', 'c1', 'box_names', 'reviewer', 'character_detections', 'd1', '{}', ?, "
                         "'x', datetime('now'), datetime('now'))", (self.run, json.dumps({'character_context_id': character})))
        answer = self.client.post('/api/cuts/c1/review-agent/characters', json={'run_id': self.run, 'actions': [
            {'do': 'name', 'box': 'B1', 'character': "Mai's classmate", 'why': 'looks like them'}]}).json()
        self.assertIn('undone as wrong', answer['refused'][0]['reason'])

    def test_first_frame_empty_needs_people_later_and_settles_the_empty_item(self):
        from app import review_agent as ra
        body = lambda why: {'run_id': self.run, 'actions': [{'do': 'first_frame_empty', 'why': why}]}
        with unittest.mock.patch.object(ra, 'first_frame', return_value=({'x': 1}, {}, [])), \
                unittest.mock.patch.object(ra, 'later_people', return_value={}):
            refused = self.client.post('/api/cuts/c1/review-agent/characters', json=body('Kippei comes in at F2')).json()['refused']
        self.assertIn('No characters instead', refused[0]['reason'])
        with unittest.mock.patch.object(ra, 'first_frame', return_value=({'x': 1}, {}, [])), \
                unittest.mock.patch.object(ra, 'later_people', return_value={'F2': 1}):
            answer = self.client.post('/api/cuts/c1/review-agent/characters', json=body('Kippei comes in at F2')).json()
            self.assertEqual(answer['refused'], [])
            with db.connect() as conn:
                self.assertTrue(ra.empty_checked(conn, 'c1'))
                self.assertNotIn('c1', [item['key'] for item in batch.items(conn, 'e', 'empty')])



class TargetSuspectsTest(unittest.TestCase):
    def test_a_new_colour_where_one_vanished_and_a_jump(self):
        frames = [{'frame': 'F1', 'boxes': [{'colour': 1, 'xyxy': [343, 145, 445, 428]}, {'colour': 2, 'xyxy': [402, 150, 504, 430]}]},
                  {'frame': 'F2', 'boxes': [{'colour': 1, 'xyxy': [298, 144, 392, 425]}]},
                  {'frame': 'F3', 'boxes': [{'colour': 1, 'xyxy': [294, 138, 385, 420]}, {'colour': 3, 'xyxy': [384, 153, 462, 425]}]},
                  {'frame': 'F4', 'boxes': [{'colour': 1, 'xyxy': [296, 141, 385, 426]}, {'colour': 3, 'xyxy': [125, 16, 471, 480]}]}]
        found = [(s['frame'], s['colour'], s['kind']) for s in batch.target_suspects(frames)]
        self.assertEqual(found, [('F3', 3, 'continues'), ('F4', 3, 'jump')])

    def test_a_steady_track_has_none(self):
        frames = [{'frame': f'F{n}', 'boxes': [{'colour': 1, 'xyxy': [100 + n, 100, 200 + n, 400]}]} for n in range(1, 5)]
        self.assertEqual(batch.target_suspects(frames), [])


if __name__ == '__main__':
    unittest.main()
