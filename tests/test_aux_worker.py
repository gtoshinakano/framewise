import json
import os
import sys
import types
import unittest
from unittest.mock import Mock, patch

from app import anime_bulk, aux_worker, inference_worker, job_kinds, keyframe_pose, point_detect


class AuxWorkerTest(unittest.TestCase):
    def test_aux_lane_is_character_detection_and_the_subtitle_strip_on_the_aux_device(self):
        self.assertEqual(job_kinds.pipelines_for('aux'), ('character_detect', 'subtitle_locate', 'second_ear'))
        for name in job_kinds.pipelines_for('aux'):
            self.assertEqual(job_kinds.KINDS[name].resources, frozenset({'aux_gpu'}))
        for name in job_kinds.pipelines_for('audio'):
            self.assertIn('aux_gpu', job_kinds.KINDS[name].resources)
            self.assertNotIn('gpu', job_kinds.KINDS[name].resources)

    def test_inference_worker_leaves_the_lane_to_the_aux_worker_when_told(self):
        with patch.dict(os.environ, {'CLAIM_AUX_LANE': '0'}), patch('app.aux_state.serves', return_value=True):
            self.assertEqual(inference_worker.aux_pipelines(), ())
        with patch.dict(os.environ, {}):
            os.environ.pop('CLAIM_AUX_LANE', None)
            self.assertEqual(inference_worker.aux_pipelines(), ('character_detect', 'subtitle_locate'))

    def test_dispatch_runs_bulk_workflows_and_fails_the_older_matcher(self):
        def job(workflow):
            return {'pipeline': 'character_detect', 'episode_id': 'e', 'payload_json': json.dumps({'workflow': workflow} if workflow else {})}

        with patch('app.db.one', return_value=job('target_frames_v1')), \
                patch.object(inference_worker, 'run_character_detection') as run, \
                patch.object(inference_worker, 'fail_job') as fail:
            aux_worker.run('j', 'o')
        run.assert_called_once_with('j', 'o', {'workflow': 'target_frames_v1'}, 'e', None)
        fail.assert_not_called()
        with patch('app.db.one', return_value=job(None)), \
                patch.object(inference_worker, 'run_character_detection') as run, \
                patch.object(inference_worker, 'fail_job') as fail:
            aux_worker.run('j', 'o')
        run.assert_not_called()
        self.assertIn('queue character detection again', str(fail.call_args.args[3]))

    def test_dwpose_provider_comes_from_the_environment_with_the_cpu_as_fallback(self):
        calls = []

        class Session:
            def __init__(self, path, options, providers):
                calls.append(providers)
                self.providers = providers

            def get_providers(self):
                return self.providers

        fake = types.SimpleNamespace(SessionOptions=lambda: types.SimpleNamespace(), InferenceSession=Session)
        with patch.dict(sys.modules, {'onnxruntime': fake}):
            with patch.dict(os.environ, {'DWPOSE_PROVIDER': 'CUDAExecutionProvider'}):
                pose = keyframe_pose.DWPose('/nowhere')
            self.assertEqual(calls[-1], ['CUDAExecutionProvider', 'CPUExecutionProvider'])
            self.assertEqual(pose.provider, 'CUDAExecutionProvider')
            with patch.dict(os.environ, {}):
                os.environ.pop('DWPOSE_PROVIDER', None)
                pose = keyframe_pose.DWPose('/nowhere')
            self.assertEqual(calls[-1], ['CPUExecutionProvider'])
            self.assertEqual(pose.provider, 'CPUExecutionProvider')

    def test_release_job_keeps_models_and_forgets_job_state(self):
        runtime = anime_bulk.BulkRuntime()
        runtime.detector = detector = object()
        runtime.embedder = embedder = object()
        runtime.gallery = gallery = object()
        runtime.prepared_frames = {'j': 1}
        runtime.inputs = {'j': 2}
        runtime.release_job()
        self.assertIs(runtime.detector, detector)
        self.assertIs(runtime.embedder, embedder)
        self.assertIs(runtime.gallery, gallery)
        self.assertEqual(runtime.prepared_frames, {})
        self.assertEqual(runtime.inputs, {})

    def test_close_forgets_the_pose_model(self):
        runtime = anime_bulk.BulkRuntime()
        runtime.target_pose = object()
        runtime.close()
        self.assertFalse(hasattr(runtime, 'target_pose'))
        self.assertIsNone(runtime.detector)

    def test_given_runtime_is_reused_not_closed(self):
        runtime = Mock()
        with patch('app.target_characters.process') as process, \
                patch('app.worker.sweep_character_frames'):
            inference_worker.run_character_detection('j', 'o', {'workflow': 'target_frames_v1'}, 'e', runtime)
        process.assert_called_once_with('j', 'o', runtime)
        runtime.release_job.assert_called_once_with()
        runtime.close.assert_not_called()

    def test_without_runtime_a_fresh_one_is_closed(self):
        with patch('app.anime_bulk.BulkRuntime') as bulk_runtime, \
                patch('app.target_characters.process'), \
                patch('app.worker.sweep_character_frames'):
            inference_worker.run_character_detection('j', 'o', {'workflow': 'target_frames_v1'}, 'e')
        runtime = bulk_runtime.return_value
        runtime.close.assert_called_once_with()
        runtime.release_job.assert_not_called()

    def test_aux_run_passes_the_runtime_on(self):
        job = {'pipeline': 'character_detect', 'episode_id': 'e',
               'payload_json': json.dumps({'workflow': 'target_frames_v1'})}
        runtime = object()
        with patch('app.db.one', return_value=job), \
                patch.object(inference_worker, 'run_character_detection') as run:
            aux_worker.run('j', 'o', runtime)
        run.assert_called_once_with('j', 'o', {'workflow': 'target_frames_v1'}, 'e', runtime)



class IdleReleaseTest(unittest.TestCase):
    def test_kept_models_are_released_after_the_idle_time_only(self):
        runtime = anime_bulk.BulkRuntime()
        runtime.detector = object()
        with patch.object(aux_worker, 'IDLE_RELEASE', 300.0), patch.object(runtime, 'close', wraps=runtime.close) as close:
            self.assertFalse(aux_worker.release_when_idle(runtime, idle_since=1000.0, now=1200.0))
            self.assertTrue(aux_worker.release_when_idle(runtime, idle_since=1000.0, now=1301.0))
            close.assert_called_once()
            self.assertFalse(aux_worker.holds_models(runtime))
            self.assertFalse(aux_worker.release_when_idle(runtime, idle_since=1000.0, now=5000.0))  # nothing left to release

    def test_zero_keeps_them_and_no_runtime_is_fine(self):
        runtime = anime_bulk.BulkRuntime()
        runtime.embedder = object()
        with patch.object(aux_worker, 'IDLE_RELEASE', 0.0):
            self.assertFalse(aux_worker.release_when_idle(runtime, idle_since=0.0, now=10 ** 6))
        self.assertTrue(aux_worker.holds_models(runtime))
        self.assertFalse(aux_worker.release_when_idle(None, idle_since=0.0, now=10 ** 6))

    def test_point_detector_lets_go_of_its_model_when_idle(self):
        detector = point_detect.Detector()
        detector.model, detector.used = object(), 100.0
        with patch.object(point_detect, 'IDLE_RELEASE', 300.0):
            self.assertFalse(detector.release_when_idle(now=200.0))
            self.assertTrue(detector.release_when_idle(now=401.0))
        self.assertIsNone(detector.model)


if __name__ == '__main__':
    unittest.main()
