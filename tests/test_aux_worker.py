import json
import os
import sys
import types
import unittest
from unittest.mock import Mock, patch

from app import anime_bulk, aux_worker, inference_worker, job_kinds, keyframe_pose


class AuxWorkerTest(unittest.TestCase):
    def test_aux_lane_is_character_detection_and_the_subtitle_strip_on_the_aux_device(self):
        self.assertEqual(job_kinds.pipelines_for('aux'), ('character_detect', 'subtitle_locate'))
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


if __name__ == '__main__':
    unittest.main()
