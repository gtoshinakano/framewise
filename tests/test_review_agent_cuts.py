"""The review agent working cut by cut over a whole episode (review_agent_cuts.py; docs/review-agent.md "Working with the person")."""
import json
import unittest

from app import db, review_agent_cuts as rc

from tests.test_review_agent import Base


def row(cut, **parts):
    base = {'cut': cut, 'cut_id': f'c{cut}', 'boxes': {'state': 'done', 'count': 1}, 'keyframes': {'state': 'current'},
            'target_frames': {'state': 'current'}, 'edited_results': [],
            'results': {'first_frame': 'current', 'keyframe_analysis': 'current', 'beats': 'current', 'consistency': 'current', 'summary': 'current'}}
    for key, value in parts.items():
        base[key] = {**base[key], **value} if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return base


class PureTest(unittest.TestCase):
    def test_cut_lists_and_ranges(self):
        self.assertEqual(rc.parse_cuts('1-3, 7 9-10'), [1, 2, 3, 7, 9, 10])
        self.assertEqual(rc.parse_cuts([5, '2-3']), [2, 3, 5])
        self.assertIsNone(rc.parse_cuts('all'))
        self.assertEqual(rc.ranges([10, 1, 2, 3, 7, 9]), '1-3, 7, 9-10')
        with self.assertRaises(rc.Refused):
            rc.parse_cuts('cut five')

    def test_filters_combine_and_ignore_cuts_switched_off(self):
        rows = [row(1, keyframes={'state': 'missing'}), row(2, results={'keyframe_analysis': 'stale'}),
                row(3, keyframes={'state': 'missing'}, analysis_off=True), row(4)]
        test = rc.matcher('keyframes_missing|keyframe_analysis_stale')
        self.assertEqual([r['cut'] for r in rows if test(r)], [1, 2])
        self.assertEqual([r['cut'] for r in rows if rc.matcher('analysis_off')(r)], [3])
        self.assertEqual([r['cut'] for r in rows if rc.matcher('!keyframes_missing,!analysis_off')(r)], [2, 4])
        with self.assertRaises(rc.Refused):
            rc.matcher('keyframes_gone')

    def test_pending_lists_every_open_step_in_order_with_who_does_it(self):
        item = row(7, boxes={'unnamed': 2}, results={'beats': 'stale', 'consistency': 'missing', 'summary': 'missing'},
                   jobs={'beats': 'queued'}, questions={'open': 1})
        steps = [(p['step'], p['state'], p['by']) for p in rc.pending(item)]
        self.assertEqual(steps, [('names', 'open', 'person'), ('beats', 'stale', 'running'), ('consistency', 'missing', 'app'),
                                 ('answers', 'open', 'person'), ('summary', 'missing', 'app')])
        self.assertEqual([p['step'] for p in rc.pending(item, goal='beats')], ['names', 'beats'])
        with self.assertRaises(rc.Refused):
            rc.pending(item, goal='everything')

    def test_an_older_cut_with_a_video_analysis_needs_no_keyframes_for_its_summary(self):
        self.assertEqual(rc.pending(row(3, results={'keyframe_analysis': 'video'})), [])

    def test_report_groups_by_next_step(self):
        report = rc.pending_report([row(1), row(2, results={'summary': 'missing'}), row(3, results={'summary': 'missing'}),
                                    row(4, analysis_off=True)])
        self.assertEqual(report['done'], {'cuts': '1', 'count': 1})
        self.assertEqual(report['next_step'], [{'what': 'Cut summary (missing, app)', 'cuts': '2-3', 'count': 2}])
        self.assertEqual(report['left_out'], {'analysis off': '4'})

    def test_plan_never_writes_over_the_persons_edit_unless_named(self):
        rows = [row(1, edited_results=['Cut summary']), row(2, results={'summary': 'stale'}), row(3)]
        plan = rc.plan(rows, 'summary', redo=True)
        self.assertEqual([item['cut'] for item in plan['queue']], [2, 3])
        self.assertEqual(plan['protected'], [{'cut': 1, 'would_replace': ['Cut summary']}])
        plan = rc.plan(rows, 'summary', redo=True, overwrite=[1])
        self.assertEqual(plan['queue'][0]['replaces_person_work'], ['Cut summary'])
        self.assertEqual(plan['protected'], [])
        plan = rc.plan(rows, 'summary')  # without redo only the stale one
        self.assertEqual([item['cut'] for item in plan['queue']], [2])

    def test_plan_skips_with_a_reason(self):
        rows = [row(1, sequence='Rooftop', results={'summary': 'missing'}), row(2, analysis_off=True, results={'summary': 'missing'}),
                row(3, jobs={'summary': 'running'}, results={'summary': 'missing'}),
                row(4, results={'summary': 'missing'}, questions={'open': 2}),
                row(5, results={'consistency': 'missing', 'summary': 'missing'})]
        plan = rc.plan(rows, 'summary')
        self.assertEqual(plan['queue'], [])
        reasons = {cuts: reason for reason, cuts in plan['skipped'].items()}
        self.assertIn('sequence', reasons['1'])
        self.assertIn('analysis is off', reasons['2'])
        self.assertIn('already queued', reasons['3'])
        self.assertIn('questions still open', reasons['4'])
        self.assertIn('consistency first', reasons['5'])
        self.assertEqual([i['cut'] for i in rc.plan(rows[3:4], 'summary', with_open_questions=True)['queue']], [4])

    def test_recognition_and_detection_only_where_there_is_something_to_do(self):
        rows = [row(1, boxes={'unnamed': 1}), row(2, boxes={'person': 1}), row(3, boxes={'state': 'missing'}), row(4, no_characters=True)]
        self.assertEqual([i['cut'] for i in rc.plan(rows, 'recognize')['queue']], [1, 3])
        self.assertEqual([i['cut'] for i in rc.plan(rows, 'boxes', redo=True)['queue']], [3])  # never again over finished boxes
        rows = [row(1, target_frames={'state': 'stale'}), row(2), row(3, target_frames={'state': 'missing'})]
        self.assertEqual([i['cut'] for i in rc.plan(rows, 'target_frames')['queue']], [1, 3])


class RoutesTest(Base):
    def setUp(self):
        super().setUp()
        with db.connect() as conn:
            conn.execute("UPDATE cuts SET analysis_enabled=0 WHERE id='c3'")
            for title, kind, origin in (('Consistency summary', 'consistency_summary', 'model'), ('Cut summary', None, 'manual_edit')):
                conn.execute("""INSERT INTO analysis_results(id,cut_id,kind,title,content,origin,settings_json) VALUES (?,?,?,?,?,?,?)""",
                             (f'r-{title}', 'c1', 'text', title, json.dumps({'questions': []}), origin,
                              json.dumps({'structured_type': kind} if kind else {})))

    def test_table_filters_and_counts(self):
        answer = self.client.get('/api/episodes/e/review-agent/cuts', params={'where': 'unnamed_boxes'}).json()
        self.assertEqual(answer['matched'], '1')
        self.assertEqual(answer['cuts'][0]['boxes']['unnamed'], 1)
        self.assertIn('Cut summary edited by hand', answer['cuts'][0]['by_person'])
        self.assertEqual(answer['counts'].get('analysis_off'), 1)
        self.assertNotIn(3, [r['cut'] for r in self.client.get('/api/episodes/e/review-agent/cuts', params={'where': 'boxes_missing'}).json()['cuts']])
        self.assertEqual(self.client.get('/api/episodes/e/review-agent/cuts', params={'where': 'nonsense'}).status_code, 409)
        self.assertIn('unnamed_boxes', self.client.get('/api/episodes/e/review-agent/filters').json()['filters'])

    def test_pending_route(self):
        report = self.client.get('/api/episodes/e/review-agent/pending', params={'cuts': '1-3'}).json()
        self.assertEqual(report['left_out'], {'analysis off': '3'})
        first = {item['what']: item['cuts'] for item in report['next_step']}
        self.assertEqual(first['Names on first-frame boxes (open, person)'], '1')
        self.assertEqual(first['First-frame character detection (missing, app)'], '2')

    def test_queue_protects_and_dry_run_queues_nothing(self):
        answer = self.client.post('/api/episodes/e/review-agent/queue', json={'step': 'summary', 'cuts': '1-3', 'redo': True}).json()
        self.assertEqual(answer['protected'], [{'cut': 1, 'would_replace': ['Cut summary']}])
        self.assertEqual(answer['job_ids'], [])
        dry = self.client.post('/api/episodes/e/review-agent/queue', json={'step': 'recognize', 'cuts': [1, 2], 'dry_run': True}).json()
        self.assertEqual(dry['would_queue'], '1-2')
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM jobs")['n'], 0)

    def test_queue_inserts_jobs_once(self):
        answer = self.client.post('/api/episodes/e/review-agent/queue', json={'step': 'recognize', 'cuts': '1'}).json()
        self.assertEqual(answer['queued'], '1')
        self.assertEqual(len(answer['job_ids']), 1)
        job = db.one("SELECT pipeline,payload_json FROM jobs WHERE id=?", (answer['job_ids'][0],))
        self.assertEqual((job['pipeline'], json.loads(job['payload_json'])['cut_id']), ('character_detect', 'c1'))
        again = self.client.post('/api/episodes/e/review-agent/queue', json={'step': 'recognize', 'cuts': '1'}).json()
        self.assertEqual(again['skipped'], {'already queued or running': '1'})
        activity = self.client.get('/api/episodes/e/review-agent/activity', params={'cuts': '1'}).json()
        self.assertTrue(activity['busy'])
        self.assertEqual(activity['jobs'], {'characters queued': '1'})

    def test_a_session_run_has_no_block(self):
        answer = self.client.post('/api/episodes/e/review-agent/runs', json={'model': 'test'})
        self.assertEqual(answer.status_code, 200)
        self.assertIsNone(answer.json()['from_cut'])
        self.assertEqual(self.client.post('/api/episodes/e/review-agent/runs', json={'from_cut': 2}).status_code, 422)


if __name__ == '__main__':
    unittest.main()
