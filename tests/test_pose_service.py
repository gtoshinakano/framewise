"""DWPose for the keyframe stage on the aux worker's RTX: the request rows, the fallback and the claim gate."""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import db, job_kinds, keyframe_pose, media, pose_service, worker


class FakeModel:
    """Stands in for DWPose: one detected person that is not an anchor, keypoints derived from the box."""
    provider = 'CUDAExecutionProvider'

    def __init__(self):
        self.calls = 0

    def detect(self, bgr):
        self.calls += 1
        h, w = bgr.shape[:2]
        return [[w * .1, h * .1, w * .6, h * .9, .9]]

    def keypoints(self, rgb, box):
        return [[round(box[0], 1), round(box[1], 1), .9]] * 133


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = db.DATA_DIR, db.DB_PATH, media.DATA_DIR
        db.DATA_DIR = media.DATA_DIR = Path(self.tmp.name)
        db.DB_PATH = Path(self.tmp.name) / 'app.sqlite3'
        db.init_db()
        self.image = np.full((90, 160, 3), 120, dtype=np.uint8)

    def tearDown(self):
        db.DATA_DIR, db.DB_PATH, media.DATA_DIR = self.old
        self.tmp.cleanup()

    def beat(self, provider='CUDAExecutionProvider', error=None, age=0):
        with db.connect() as conn:
            conn.execute('UPDATE pose_service_state SET heartbeat=?,provider=?,error=? WHERE id=1', (time.time() - age, provider, error))


class ServiceTest(Base):
    def serve(self, model):
        stop = threading.Event()
        def run():
            while not stop.is_set():
                claimed = pose_service.claim()
                if claimed:
                    pose_service.process(*claimed, lambda: model)
                else:
                    time.sleep(.01)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return stop, thread

    def test_a_request_is_answered_by_the_service_with_the_same_people_as_the_direct_call(self):
        model, local = FakeModel(), FakeModel()
        anchors = [{'box': [110., 10., 150., 80.], 'name': 'Hero', 'source': 'target'}]
        stop, thread = self.serve(model)
        try:
            remote = pose_service.RemotePose(lambda: local)
            people, detected = remote.people_for_frame(self.image, anchors)
        finally:
            stop.set(); thread.join(2)
        direct, direct_count = keyframe_pose.people_for_frame(FakeModel(), self.image, anchors, direct=True)
        self.assertEqual((people, detected), (direct, direct_count))
        self.assertEqual([p['name'] for p in people], ['Hero', None])
        self.assertEqual(local.calls, 0)  # the CPU model was never needed
        self.assertEqual(db.one('SELECT COUNT(*) AS n FROM pose_requests')['n'], 0)  # the row and the png are gone
        self.assertEqual(list((Path(self.tmp.name) / 'tmp').glob('pose-*.png')), [])

    def test_the_stage_dispatches_to_the_remote_model_and_direct_skips_it(self):
        class Remote:
            def people_for_frame(self, bgr, anchors):
                return ['remote'], 0
        self.assertEqual(keyframe_pose.people_for_frame(Remote(), self.image, []), (['remote'], 0))
        people, _ = keyframe_pose.people_for_frame(FakeModel(), self.image, [], direct=True)
        self.assertEqual(len(people), 1)

    def test_a_failed_request_falls_back_to_the_cpu_model_for_the_rest_of_the_run(self):
        local = FakeModel()
        class Broken:
            def __call__(self):
                raise RuntimeError('CUDA out of memory')
        stop = threading.Event()
        def run():
            while not stop.is_set():
                claimed = pose_service.claim()
                if claimed:
                    pose_service.process(*claimed, Broken())
                else:
                    time.sleep(.01)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            remote = pose_service.RemotePose(lambda: local)
            people, _ = remote.people_for_frame(self.image, [])
            self.assertEqual(len(people), 1)
            self.assertFalse(remote.remote)
            self.assertEqual(remote.provider, 'CPUExecutionProvider')
            remote.people_for_frame(self.image, [])
            self.assertEqual(local.calls, 2)
            self.assertEqual(db.one('SELECT COUNT(*) AS n FROM pose_requests')['n'], 0)
        finally:
            stop.set(); thread.join(2)

    def test_a_service_that_stops_answering_is_given_up_on_at_the_timeout(self):
        local = FakeModel()
        remote = pose_service.RemotePose(lambda: local, timeout=.3)
        self.beat()
        started = time.monotonic()
        people, _ = remote.people_for_frame(self.image, [])
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(len(people), 1)
        self.assertEqual(local.calls, 1)

    def test_the_local_model_is_used_when_nobody_serves_or_the_service_runs_on_the_cpu(self):
        local = object()
        self.assertIs(pose_service.open_pose(lambda: local), local)  # no heartbeat yet
        self.beat(age=120)
        self.assertIs(pose_service.open_pose(lambda: local), local)  # a stale heartbeat
        self.beat(provider='CPUExecutionProvider')
        self.assertIs(pose_service.open_pose(lambda: local), local)
        self.beat(error='could not load')
        self.assertIs(pose_service.open_pose(lambda: local), local)
        self.beat()
        remote = pose_service.open_pose(lambda: local)
        self.assertIsInstance(remote, pose_service.RemotePose)
        self.assertEqual(remote.provider, 'CUDAExecutionProvider')

    def test_an_abandoned_running_request_is_failed_for_its_client(self):
        with db.connect() as conn:
            conn.execute("INSERT INTO pose_requests(id,image_path,anchors_json,status,lease_owner,lease_until,created_at) VALUES ('r','x','[]','running','o',?,?)",
                         (time.time() - 5, time.time() - 10))
        self.assertIsNone(pose_service.claim())
        self.assertEqual(db.one("SELECT status FROM pose_requests WHERE id='r'")['status'], 'failed')


class ClaimGateTest(Base):
    def test_the_api_media_worker_leaves_the_keyframe_selection_to_a_live_aux_worker(self):
        self.assertIn('keyframes', job_kinds.pipelines_for('media'))
        self.assertIn('keyframes', worker.media_pipelines())
        self.beat()
        self.assertNotIn('keyframes', worker.media_pipelines())
        self.assertIn('hardcuts', worker.media_pipelines())
        self.beat(age=120)
        self.assertIn('keyframes', worker.media_pipelines())

    def test_keyframes_has_a_handler_so_every_lane_runs_it_the_same_way(self):
        kind = job_kinds.KINDS['keyframes']
        self.assertEqual(kind.handler, 'keyframes.run_job')
        self.assertEqual(kind.lane, 'media')


if __name__ == '__main__':
    unittest.main()
