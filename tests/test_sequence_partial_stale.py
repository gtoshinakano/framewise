"""A dialogue edit stales only the shots it touches; one shot can be stopped; only stale shots can be written (the model is faked)."""
import json
import unittest

from app import db, job_kinds, sequence_edit, sequence_evidence as evidence, sequence_view
from tests.test_sequence_pipeline import SequenceBase


class PartialStaleTest(SequenceBase):
    def written(self):
        """Every shot written from a compiled and confirmed dialogue (a source dialogue turns compiled on its first edit, which is a real change)."""
        sequence_id = self.create(review=None)
        self.work()
        result = self.compilation(sequence_id)
        self.assertEqual(self.client.post(f'/api/sequences/{sequence_id}/compilation/confirm', json={'result_id': result['id']}).status_code, 200)
        self.run_step(sequence_id, 'direct')
        self.work()
        self.run_step(sequence_id, 'shots')
        self.work()
        return sequence_id

    def directed(self):
        sequence_id = self.create(review=None)
        self.work()
        result = self.compilation(sequence_id)
        self.client.post(f'/api/sequences/{sequence_id}/compilation/confirm', json={'result_id': result['id']})
        self.run_step(sequence_id, 'direct')
        self.work()
        return sequence_id

    def compilation(self, sequence_id):
        return self.detail(sequence_id)['compilation']['result']

    def save_dialogue(self, sequence_id, change):
        """Edit the current dialogue with ``change(lines)`` and save it as final, like Save & continue on the Dialogue tab."""
        result = self.compilation(sequence_id)
        content = result['content']
        change(content['lines'])
        response = self.client.put(f'/api/sequences/{sequence_id}/compilation', json={'result_id': result['id'], 'content': content, 'confirm': True})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    @staticmethod
    def add_line(t0, t1, text):
        def change(lines):
            template = dict(lines[0])
            template.pop('id', None)
            template.pop('parts', None)
            lines.append({**template, 't0': t0, 't1': t1, 'text': text, 'original_text': text})
            lines.sort(key=lambda line: line['t0'])
        return change

    def test_a_new_line_stales_only_its_own_shot_although_every_later_line_is_renumbered(self):
        sequence_id = self.written()
        before = self.detail(sequence_id)
        self.assertEqual([shot['stale'] for shot in before['shots']], [[], [], []])
        self.assertEqual([line['line'] for shot in before['shots'] for line in shot['lines']], ['L1', 'L2', 'L3'])
        after = self.save_dialogue(sequence_id, self.add_line(1.4, 1.8, 'ね'))  # a second line in shot 1: shot 2 and 3 lines become L3, L4
        self.assertEqual([line['line'] for shot in after['shots'] for line in shot['lines']], ['L1', 'L2', 'L3', 'L4'])
        self.assertEqual([shot['stale'] for shot in after['shots']], [['plan'], [], []])
        self.assertEqual(self.run_step(sequence_id, 'shots')['queued'], 1)

    def test_shots_written_before_line_free_fingerprints_are_compared_in_their_own_form(self):
        sequence_id = self.written()
        with db.connect() as conn:
            current = sequence_view.state(conn, store_sequence(conn, sequence_id))
            for shot in current['shots']:
                row = current['shot_rows'][shot['key']]
                settings = json.loads(row['settings_json'])
                settings['hashes'] = evidence.shot_hashes(current['ctx'], current['bible'], shot, legacy=True)
                self.assertNotIn('v', settings['hashes'])
                conn.execute('UPDATE sequence_results SET settings_json=? WHERE id=?', (json.dumps(settings), row['id']))
        self.assertEqual([shot['stale'] for shot in self.detail(sequence_id)['shots']], [[], [], []])  # no shot turns stale on deploy
        detail = self.save_dialogue(sequence_id, self.add_line(1.4, 1.8, 'ね'))
        self.assertEqual([shot['stale'] for shot in detail['shots']], [['plan'], ['plan'], ['plan']])  # the old form still counts line ids

    def test_a_shot_being_written_keeps_its_inputs_when_another_shots_dialogue_changes(self):
        sequence_id = self.written()
        keys = [shot['key'] for shot in self.detail(sequence_id)['shots']]
        [job_id] = self.run_step(sequence_id, 'shots', shot_keys=[keys[2]])['job_ids']
        job = db.one('SELECT * FROM jobs WHERE id=?', (job_id,))
        kind = job_kinds.KINDS['sequence']
        with db.connect() as conn:
            stamp = kind.inputs(conn, job)
        self.save_dialogue(sequence_id, self.add_line(1.4, 1.8, 'ね'))
        with db.connect() as conn:
            self.assertEqual(kind.inputs(conn, job), stamp)
        # A neighbour written meanwhile does not restart it either.
        self.run_step(sequence_id, 'shots', shot_keys=[keys[1]], instruction='Keep the mouth closed.')
        with db.connect() as conn:
            conn.execute("UPDATE jobs SET status='done' WHERE id=?", (job_id,))
        self.work()
        with db.connect() as conn:
            self.assertEqual(kind.inputs(conn, job), stamp)
        # Its own words do.
        def change(lines):
            lines[-1]['text'] = 'またね'
        self.save_dialogue(sequence_id, change)
        with db.connect() as conn:
            self.assertNotEqual(kind.inputs(conn, job), stamp)

    def test_one_shot_can_be_stopped_and_the_others_and_the_review_go_on(self):
        sequence_id = self.directed()
        jobs = self.run_step(sequence_id, 'shots')['job_ids']
        [review] = self.run_step(sequence_id, 'review')['job_ids']
        self.assertEqual(set(json.loads(db.one('SELECT payload_json FROM jobs WHERE id=?', (review,))['payload_json'])['depends_on']) & set(jobs), set(jobs))
        key = self.detail(sequence_id)['shots'][1]['key']
        url = f'/api/sequences/{sequence_id}/shots/{key}/cancel'
        self.assertEqual(self.client.post(url).json(), {'cancelled': 1})
        self.assertEqual(self.client.post(url).status_code, 404)
        rows = {row['id']: row['status'] for row in db.all_rows("SELECT id,status FROM jobs WHERE pipeline='sequence'")}
        self.assertEqual([rows[job_id] for job_id in jobs], ['queued', 'cancelled', 'queued'])
        self.assertEqual(rows[review], 'queued')
        self.assertNotIn(jobs[1], json.loads(db.one('SELECT payload_json FROM jobs WHERE id=?', (review,))['payload_json'])['depends_on'])
        self.assertEqual(self.work(), 3)  # two shots and the review
        detail = self.detail(sequence_id)
        self.assertEqual([shot['result'] is not None for shot in detail['shots']], [True, False, True])
        self.assertIsNotNone(detail['review'])

    def test_stopping_a_shot_of_a_waiting_batch_lets_the_batch_finish(self):
        sequence_id = self.directed()
        with db.connect() as conn:
            conn.execute("INSERT INTO jobs(id,episode_id,pipeline,status,payload_json) VALUES ('busy','e','analyze','queued','{\"cut_ids\":[\"c1\"]}')")
        [batch] = self.run_step(sequence_id, 'shots')['job_ids']  # waits for the analysis, then queues one job per shot
        with db.connect() as conn:
            conn.execute("UPDATE jobs SET status='done' WHERE id='busy'")
        self.work(limit=1)
        children = json.loads(db.one('SELECT payload_json FROM jobs WHERE id=?', (batch,))['payload_json'])['depends_on']
        key = self.detail(sequence_id)['shots'][0]['key']
        self.assertEqual(self.client.post(f'/api/sequences/{sequence_id}/shots/{key}/cancel').json(), {'cancelled': 1})
        self.assertEqual(db.one('SELECT status FROM jobs WHERE id=?', (batch,))['status'], 'queued')
        self.work()
        self.assertEqual(db.one('SELECT status FROM jobs WHERE id=?', (batch,))['status'], 'done')
        shots = db.all_rows(f"SELECT status FROM jobs WHERE id IN ({','.join('?' * len(children))}) AND json_extract(payload_json,'$.step')='shot'", tuple(children))
        self.assertEqual(sorted(row['status'] for row in shots), ['cancelled', 'done', 'done'])

    def test_write_stale_shots_leaves_missing_ones_alone(self):
        sequence_id = self.written()
        keys = [shot['key'] for shot in self.detail(sequence_id)['shots']]
        with db.connect() as conn:
            conn.execute("DELETE FROM sequence_results WHERE type='shot' AND shot_key=?", (keys[2],))
        self.save_dialogue(sequence_id, self.add_line(1.4, 1.8, 'ね'))
        statuses = [(shot['result'] is not None, shot['stale']) for shot in self.detail(sequence_id)['shots']]
        self.assertEqual(statuses, [(True, ['plan']), (True, []), (False, [])])
        queued = self.run_step(sequence_id, 'shots', stale_only=True)['job_ids']
        self.assertEqual([json.loads(db.one('SELECT payload_json FROM jobs WHERE id=?', (job,))['payload_json'])['shot_key'] for job in queued], [keys[0]])
        self.assertEqual(self.run_step(sequence_id, 'shots')['queued'], 2)  # the plain button also writes the missing one (the stale one is reused)


class DialogueRebaseTest(SequenceBase):
    def test_a_moved_dialogue_start_moves_only_the_shots_beside_it(self):
        with db.connect() as conn:
            conn.execute("DELETE FROM transcript_segments WHERE episode_id='e'")
            conn.execute("""INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,speaker_label,origin) VALUES
                ('l1','e',1.4,1.94,'最終電気だと','SPEAKER_01','model'),
                ('l2','e',2.08,2.65,'思った。','SPEAKER_01','model'),
                ('l3','e',5.0,6.0,'じゃあね','SPEAKER_02','model')""")
        self.answers['compile'] = lambda data: {'lines': [{'ids': ['L1', 'L2'], 'text': '最終電車だと思った。', 'speaker': 'Hero', 'subtitle_ids': [], 'confidence': 'high', 'note': '', 'continues_next': False},
                                                          {'ids': ['L3'], 'text': 'じゃあね', 'speaker': None, 'subtitle_ids': [], 'confidence': 'high', 'note': '', 'continues_next': False}],
                                                'voices': [], 'open_questions': []}
        sequence_id = self.create(review=None)
        self.work()
        result = self.detail(sequence_id)['compilation']['result']
        self.assertEqual(self.client.post(f'/api/sequences/{sequence_id}/compilation/confirm', json={'result_id': result['id']}).status_code, 200)
        self.run_step(sequence_id, 'direct')
        self.work()
        self.run_step(sequence_id, 'shots')
        self.work()
        before = self.detail(sequence_id)
        start = before['shots'][1]['start_time']
        self.assertGreater(start, 2.65)
        # The phrase now ends a little later: the dialogue's shot start after it moves with it.
        after = self.extend_phrase(sequence_id, 0.1)
        self.assertEqual(after['plan_problems'], [])
        self.assertGreater(after['shots'][1]['start_time'], start)
        self.assertEqual((after['plan']['origin'], after['plan']['content']['compilation_id']), ('manual_edit', after['compilation']['result']['id']))
        self.assertEqual(after['shots'][2]['key'], before['shots'][2]['key'])
        self.assertEqual([shot['result'] is not None for shot in after['shots']], [False, False, True])  # the two shots beside the moved start
        self.assertEqual(after['shots'][2]['stale'], [])
        # So much later that the phrase can no longer stay in shot 1: the app's choice keeps it whole in shot 2.
        later = self.extend_phrase(sequence_id, 0.3)
        self.assertEqual(later['plan_problems'], [])
        self.assertEqual(later['shots'][1]['start_time'], 1.25)
        self.assertEqual(later['plan']['content']['boundaries'], [{'after_cut_id': 'c1', 'choice': 'before_line', 'reason': sequence_edit.DIALOGUE_MOVED, 'by': 'app'}])
        self.assertEqual((later['shots'][2]['key'], later['shots'][2]['stale']), (before['shots'][2]['key'], []))

    def extend_phrase(self, sequence_id, seconds):
        result = self.detail(sequence_id)['compilation']['result']
        content = result['content']
        content['lines'][0]['t1'] = round(content['lines'][0]['t1'] + seconds, 3)
        response = self.client.put(f'/api/sequences/{sequence_id}/compilation', json={'result_id': result['id'], 'content': content, 'confirm': True})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()


def store_sequence(conn, sequence_id):
    from app import sequence_store
    return sequence_store.get(conn, sequence_id)


if __name__ == '__main__':
    unittest.main()
