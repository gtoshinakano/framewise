"""The subtitle strip is located on the auxiliary GPU (subtitle_locate) while an aux worker serves it, and in place otherwise."""
import json
import os
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app import aux_state, db, inference_worker, single_cut_pipeline, subtitle_locate, subtitle_pipeline, subtitle_reader, subtitle_scan, worker
from tests.test_subtitle_pipeline import FakeImage, SubtitleJobTest


def serve(pipelines=('character_detect', 'subtitle_locate', 'keyframes'), at=None):
    with db.connect() as conn:
        conn.execute('UPDATE aux_worker_state SET heartbeat=?,pipelines_json=?,device=? WHERE id=1',
                     (time.time() if at is None else at, json.dumps(list(pipelines)), 'cuda'))


class SubtitleLocateTest(SubtitleJobTest):

    def locate(self, box=(200, 560, 1080, 660)):
        """Run the next queued locate job with WeVisOne replaced by a stand-in; returns (job id, model loads)."""
        claimed = worker.claim_job(('subtitle_locate',))
        self.assertIsNotNone(claimed)
        modules = {'PIL': SimpleNamespace(Image=SimpleNamespace(open=lambda data: FakeImage())),
                   'wevisone_vl': SimpleNamespace(),
                   'wevisone_vl.visualization': SimpleNamespace(parse_predictions=lambda response, w, h: {'subtitles': [{'type': 'box', 'coords': list(box)}]})}
        loads = []
        model = SimpleNamespace(predict=lambda image, task, **kwargs: SimpleNamespace(response='boxes'))
        with patch.dict(sys.modules, modules), patch.object(inference_worker, 'get_model', side_effect=lambda: loads.append(1) or model), \
             patch.object(single_cut_pipeline, 'release_gpu_models') as release, patch.object(subtitle_reader, 'extract_frame', return_value=b'jpeg'), \
             patch.object(subtitle_scan, 'outline_share_of', return_value=.92):
            subtitle_locate.process(*claimed)
        worker.release_lease(*claimed)
        if loads:
            release.assert_called()  # the ~9 GB model never stays on the RTX after the job
        return claimed[0], len(loads)

    def test_without_an_aux_worker_the_subtitle_job_locates_in_place_as_before(self):
        self.prepare()
        serve(at=time.time() - 3600)  # a stale heartbeat: the aux worker is gone
        job_id = self.queue()
        self.assertIsNone(db.one("SELECT id FROM jobs WHERE pipeline='subtitle_locate'"))
        self.assertFalse(json.loads(db.one('SELECT payload_json FROM jobs WHERE id=?', (job_id,))['payload_json']).get('depends_on'))
        _, calls = self.run_job()
        self.assertEqual(calls['locate'], 1)
        self.assertEqual(self.job(job_id)['status'], 'done')

    def test_with_an_aux_worker_the_strip_is_located_first_and_the_subtitle_job_reuses_it(self):
        self.prepare()
        serve()
        job_id = self.queue()
        locate_id = db.one("SELECT id FROM jobs WHERE pipeline='subtitle_locate'")['id']
        self.assertIn(locate_id, json.loads(db.one('SELECT payload_json FROM jobs WHERE id=?', (job_id,))['payload_json'])['depends_on'])
        self.assertIsNone(worker.claim_job(('subtitles',)))     # waits for the strip
        self.assertEqual(self.queue(), job_id)                   # an identical request reuses both jobs
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM jobs WHERE pipeline='subtitle_locate'")['n'], 1)

        located, loads = self.locate()
        self.assertEqual((located, loads), (locate_id, 1))
        self.assertEqual(self.job(locate_id)['status'], 'done')
        band = db.one('SELECT band_json,device FROM subtitle_bands WHERE episode_id=?', ('e',))
        self.assertGreater(json.loads(band['band_json'])['bottom'], json.loads(band['band_json'])['top'])

        _, calls = self.run_job()
        self.assertEqual(calls['locate'], 0)                    # WeVisOne never loads in the inference worker
        self.assertEqual(self.job(job_id)['status'], 'done')
        run = db.one("SELECT band_json,diagnostics_json FROM subtitle_runs WHERE episode_id='e'")
        self.assertEqual(json.loads(run['band_json']), json.loads(band['band_json']))
        self.assertIn('located_on', json.loads(run['diagnostics_json'])['timings'])

    def test_a_job_queued_without_the_locate_step_hands_it_to_the_aux_gpu_instead_of_the_cpu(self):
        self.prepare()
        job_id = self.queue()                                   # queued while no aux worker served
        self.assertIsNone(db.one("SELECT id FROM jobs WHERE pipeline='subtitle_locate'"))
        serve()                                                 # the aux worker is up when the job starts
        _, calls = self.run_job()
        self.assertEqual(calls, {'locate': 0, 'scan': 0})       # neither WeVisOne nor the scan ran here
        locate_id = db.one("SELECT id FROM jobs WHERE pipeline='subtitle_locate'")['id']
        row = db.one('SELECT status,stage,payload_json,lease_owner FROM jobs WHERE id=?', (job_id,))
        self.assertEqual((row['status'], row['lease_owner']), ('queued', None))
        self.assertIn('subtitle strip', row['stage'])
        self.assertIn(locate_id, json.loads(row['payload_json'])['depends_on'])
        self.assertIsNone(worker.claim_job(('subtitles',)))
        self.locate()
        _, calls = self.run_job()
        self.assertEqual(calls['locate'], 0)
        self.assertEqual(self.job(job_id)['status'], 'done')
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM subtitle_runs WHERE episode_id='e'")['n'], 1)  # the run was continued

    def test_a_job_that_already_waited_for_a_strip_locates_in_place_rather_than_loop(self):
        self.prepare()
        serve()
        job_id = self.queue()
        locate_id = db.one("SELECT id FROM jobs WHERE pipeline='subtitle_locate'")['id']
        with db.connect() as conn:  # the strip job finished, but its strip was for other video files
            conn.execute("UPDATE jobs SET status='done' WHERE id=?", (locate_id,))
        _, calls = self.run_job()
        self.assertEqual(calls['locate'], 1)
        self.assertEqual(self.job(job_id)['status'], 'done')

    def test_a_transcript_change_after_locating_keeps_the_strip_of_the_same_video(self):
        self.prepare()
        serve()
        job_id = self.queue()
        self.locate()
        with db.connect() as conn:  # new speech times change the fingerprint, not the video
            conn.execute("INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text) VALUES ('t3','e',40,42,'Oi')")
        _, calls = self.run_job()
        self.assertEqual(calls['locate'], 0)
        self.assertEqual(self.job(job_id)['status'], 'done')

    def test_a_second_locate_of_the_same_inputs_does_no_work(self):
        self.prepare()
        serve()
        self.queue()
        self.locate()
        with db.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            again = subtitle_locate.queue(conn, 'e')
        self.assertIsNotNone(again)
        located, loads = self.locate()
        self.assertEqual((located, loads), (again, 0))
        self.assertIn('already located', self.job(again)['stage'])
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM subtitle_bands")['n'], 1)

    def test_a_failed_strip_cancels_the_waiting_subtitle_job(self):
        self.prepare()
        serve()
        job_id = self.queue()
        claimed = worker.claim_job(('subtitle_locate',))
        with patch.object(subtitle_pipeline, 'locate_band', side_effect=RuntimeError('CUDA out of memory')):
            subtitle_locate.process(*claimed)
        self.assertEqual(self.job(claimed[0])['status'], 'failed')
        self.assertIn('CUDA out of memory', self.job(claimed[0])['error'])
        self.assertIsNone(worker.claim_job(('subtitles',)))
        self.assertIn(self.job(job_id)['status'], ('cancelled', 'queued'))

    def test_the_inference_worker_claims_a_left_over_strip_only_while_no_aux_worker_serves(self):
        with patch.dict(os.environ, {'CLAIM_AUX_LANE': '0'}):
            serve()
            self.assertEqual(inference_worker.aux_pipelines(), ())
            serve(at=time.time() - 3600)
            self.assertEqual(inference_worker.aux_pipelines(), ('subtitle_locate',))
            serve(pipelines=('character_detect',))
            self.assertEqual(inference_worker.aux_pipelines(), ('subtitle_locate',))
        with patch.dict(os.environ, {'CLAIM_AUX_LANE': '1'}):
            self.assertIn('subtitle_locate', inference_worker.aux_pipelines())
            self.assertIn('character_detect', inference_worker.aux_pipelines())

    def test_aux_state_reports_a_live_worker_and_its_lanes(self):
        self.assertFalse(aux_state.serves('subtitle_locate'))
        serve()
        self.assertTrue(aux_state.serves('subtitle_locate'))
        self.assertFalse(aux_state.serves('transcribe'))


if __name__ == '__main__':
    unittest.main()
