"""What may make a picture result stale: only a change of the cut's boundaries makes the first frame stale, and
audio-side work (subtitles) never makes a picture result stale (2026-11-24). Since D37 a subtitle run makes nothing stale at
all (tests/test_subtitle_pipeline.py); the marks earlier runs left are cleared once."""
import json
import unittest

import tests.test_analysis as analysis_tests
from app import analysis_context, db, structured_results

KINDS = ('initial_frame', 'keyframe_analysis', 'performance_beats', 'consistency_summary')


class StaleRulesTest(unittest.TestCase):
    setUp = analysis_tests.AnalysisTest.setUp
    tearDown = analysis_tests.AnalysisTest.tearDown

    def results(self, reason=None):
        with db.connect() as conn:
            for cut_id in ('c1', 'c2'):
                for kind in KINDS:
                    kind_name, title = structured_results.KINDS[kind]
                    conn.execute("""INSERT INTO analysis_results(id,cut_id,kind,title,content,origin,settings_json,stale_reason)
                        VALUES (?,?,?,?,'{}','model',?,?)""", (f'{cut_id}-{kind}', cut_id, kind_name, title,
                                                               json.dumps({'structured_type': kind}), reason))
                conn.execute("""INSERT INTO analysis_results(id,cut_id,kind,title,content,origin,stale_reason)
                    VALUES (?,?,'production_brief','Cut summary','x','model',?)""", (f'{cut_id}-summary', cut_id, reason))

    def stale(self):
        return {row['id']: row['stale_reason'] for row in db.all_rows('SELECT id,stale_reason FROM analysis_results WHERE stale_reason IS NOT NULL')}

    def test_marks_left_by_subtitle_runs_are_cleared_once(self):
        self.results('Episode subtitles changed')
        with db.connect() as conn:
            conn.execute("UPDATE analysis_results SET stale_reason='Transcript changed' WHERE id='c2-summary'")
            conn.execute("UPDATE episodes SET transcript_stale_reason='Excluded audio ranges changed',speaker_attribution_stale_reason='Name glossary changed'")
            conn.execute("DELETE FROM app_flags WHERE name='prep-flags-cleanup-v1'")
        db.init_db()
        self.assertEqual(self.stale(), {'c2-summary': 'Transcript changed'})  # the person's own edits leave the same reason: kept
        episode = db.one("SELECT transcript_stale_reason,speaker_attribution_stale_reason FROM episodes WHERE id='e'")
        self.assertEqual(episode, {'transcript_stale_reason': None, 'speaker_attribution_stale_reason': None})

    def test_first_frame_box_edits_never_stale_the_first_frame_description(self):
        self.results()
        with db.connect() as conn:
            structured_results.invalidate_cut_timing(conn, ['c1'])
        self.assertEqual(self.stale()['c1-initial_frame'], 'Cut timing changed')

    def test_first_frame_people_stale_only_the_texts_that_read_the_boxes(self):
        """2026-12-19 (user): keyframes and beats keep their state when the first frame's people change."""
        self.results()
        with db.connect() as conn:
            structured_results.invalidate_detections(conn, 'c1')
        self.assertEqual(set(self.stale()), {'c1-consistency_summary', 'c1-summary'})

    def test_target_frames_and_the_character_setting_stale_the_keyframes_and_after(self):
        everything = {'c1-keyframe_analysis', 'c1-performance_beats', 'c1-consistency_summary', 'c1-summary'}
        for call in (lambda conn: structured_results.invalidate_detections(conn, 'c1', target=True),
                     lambda conn: structured_results.invalidate_detections(conn, 'c1', reason='The cut’s character setting changed', pictures=True)):
            with self.subTest():
                with db.connect() as conn:
                    conn.execute('DELETE FROM analysis_results')
                self.results()
                with db.connect() as conn:
                    call(conn)
                self.assertEqual(set(self.stale()), everything)

    def test_a_running_picture_job_restarts_only_when_who_is_on_the_frames_changes(self):
        """2026-12-19 (user): a confirmed name, a moved box, a reviewed frame or edited notes keep a running GPU job's result."""
        def item(label='ann', source='auto', box=(1, 1, 9, 9), notes='', slot_label='ann', target_box=(2, 2, 8, 8), reviewed=False):
            return {'stages': ['initial_frame', 'keyframe_analysis'], 'base_result_ids': {}, 'character_references': [], 'selection_key': 'k',
                    'context': {'cut': {'id': 'c1', 'start_time': 0, 'end_time': 2},
                                'character_detections': {'run_id': 'r1', 'detections': [
                                    {'id': 'd1', 'position': 'first', 'box': list(box), 'character_context_id': label, 'label_source': source}]},
                                'context_items': [{'id': 'ann', 'kind': 'character', 'title': 'Ann', 'content': notes}]},
                    'target_run': {'id': 't1', 'review_version': 2 if reviewed else 1,
                                   'frames': [{'ordinal': 4, 'review': {'reviewed': reviewed}}],
                                   'slots': [{'slot': 1, 'character_context_id': slot_label, 'label_source': 'manual' if reviewed else 'auto', 'ignored': False}],
                                   'detections': [{'id': 'x1', 'frame_ordinal': 4, 'slot': 1, 'box': list(target_box), 'source': 'manual' if reviewed else 'auto'}]}}
        stamp = lambda **changes: analysis_context.visual_fingerprint(None, {'gathered': item(**changes)})
        same = [{'source': 'manual'}, {'box': (2, 2, 8, 8)}, {'notes': 'New details.'}, {'target_box': (3, 3, 7, 7)}, {'reviewed': True}]
        for change in same:
            with self.subTest(change=change):
                self.assertEqual(stamp(**change), stamp())
        for change in ({'label': 'bob'}, {'slot_label': 'bob'}):
            with self.subTest(change=change):
                self.assertNotEqual(stamp(**change), stamp())

    def test_a_confirmed_or_moved_first_frame_box_stales_nothing(self):
        self.results()
        with db.connect() as conn:
            conn.execute("""INSERT INTO character_detection_runs(id,cut_id,cut_start,cut_end,frames_json,model_id)
                SELECT 'r1',id,start_time,end_time,'[]','m' FROM cuts WHERE id='c1'""")
            structured_results.opening_box_edited(conn, 'r1', 'first', changed=False)
        self.assertEqual(self.stale(), {})
        with db.connect() as conn:
            structured_results.opening_box_edited(conn, 'r1', 'first')
        self.assertEqual(set(self.stale()), {'c1-consistency_summary', 'c1-summary'})

    def test_marks_the_rules_forbid_are_cleared_once(self):
        self.results('Episode subtitles changed')
        with db.connect() as conn:
            conn.execute("UPDATE analysis_results SET stale_reason='Cut timing changed' WHERE id='c2-initial_frame'")
            conn.execute("DELETE FROM app_flags WHERE name='picture-stale-rules-v1'")
            db.clear_picture_stale_marks(conn)
        stale = self.stale()
        self.assertNotIn('c1-initial_frame', stale)
        self.assertNotIn('c1-keyframe_analysis', stale)
        self.assertEqual(stale['c2-initial_frame'], 'Cut timing changed')
        self.assertEqual(stale['c1-performance_beats'], 'Episode subtitles changed')
        with db.connect() as conn:  # the flag is set: a later mark stays
            conn.execute("UPDATE analysis_results SET stale_reason='Episode subtitles changed' WHERE id='c1-initial_frame'")
            db.clear_picture_stale_marks(conn)
        self.assertIn('c1-initial_frame', self.stale())


if __name__ == '__main__':
    unittest.main()


class SpeakerFollowTest(unittest.TestCase):
    """EP5_FIXES A4: a speaker fix carries into the beats in place and stales only the review and Cut summary."""
    setUp = analysis_tests.AnalysisTest.setUp
    tearDown = analysis_tests.AnalysisTest.tearDown

    def seed(self):
        from tests.test_performance_beats import BeatsTest, answer
        from app import performance_beats
        BeatsTest.seed(self)
        with db.connect() as conn:
            conn.execute("INSERT INTO context_items(id,project_id,kind,title) VALUES ('ctx2','p','character','Other')")
            data, ctx, based_on = performance_beats.gather(conn, 'c1')
        given = answer(('S1', 'S2'))
        given['speech'][1]['delivery'] = 'off_screen'
        content = {**performance_beats.validate(given, ctx), 'based_on': based_on}
        with db.connect() as conn:
            conn.execute("""INSERT INTO analysis_results(id,cut_id,kind,title,content,origin,settings_json)
                VALUES ('beats','c1','cut_description','Performance beats',?,'model',?)""", (json.dumps(content), json.dumps({'structured_type': 'performance_beats'})))
            conn.execute("""INSERT INTO analysis_results(id,cut_id,kind,title,content,origin,settings_json)
                VALUES ('review','c1','cut_description','Consistency summary','{}','model',?)""", (json.dumps({'structured_type': 'consistency_summary'}),))

    def beats(self):
        return db.one("""SELECT id,content,stale_reason,settings_json FROM analysis_results WHERE cut_id='c1' AND superseded_by IS NULL
            AND json_extract(settings_json,'$.structured_type')='performance_beats'""")

    def put(self, segment_id, **changes):
        row = db.one('SELECT * FROM transcript_segments WHERE id=?', (segment_id,))
        body = {key: row[key] for key in ('start_time', 'end_time', 'text', 'speaker_label', 'character_context_id')}
        response = self.client.put(f'/api/transcript-segments/{segment_id}', json={**body, **changes})
        self.assertEqual(response.status_code, 200, response.text)

    def test_an_off_screen_line_takes_its_new_speaker_in_place(self):
        self.seed()
        self.put('t2', character_context_id='ctx2')
        beats = self.beats()
        self.assertNotEqual(beats['id'], 'beats')
        self.assertIsNone(beats['stale_reason'])
        speech = json.loads(beats['content'])['speech']
        self.assertEqual((speech[1]['speaker'], speech[1]['character_context_id'], speech[1]['delivery']), ('Other', 'ctx2', 'off_screen'))
        self.assertEqual(json.loads(beats['settings_json'])['speakers_followed'][0]['to'], 'Other')
        self.assertEqual(db.one("SELECT stale_reason FROM analysis_results WHERE id='review'")['stale_reason'], 'Speaker changed')

    def test_beats_whose_acting_names_the_old_speaker_turn_stale(self):
        self.seed()
        self.put('t1', character_context_id='ctx2')  # Hero acts in the beats and is lip-synced
        self.assertEqual(self.beats()['stale_reason'], 'Speaker changed')

    def test_a_text_change_still_stales_the_beats(self):
        self.seed()
        self.put('t2', text='Hello once more')
        self.assertEqual(self.beats()['stale_reason'], 'Transcript changed')
