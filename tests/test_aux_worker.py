import json
import os
import sys
import types
import unittest
from unittest.mock import patch

from app import aux_worker, inference_worker, job_kinds, keyframe_pose


class AuxWorkerTest(unittest.TestCase):
    def test_aux_lane_is_character_detection_on_the_aux_device(self):
        self.assertEqual(job_kinds.pipelines_for('aux'), ('character_detect',))
        self.assertEqual(job_kinds.KINDS['character_detect'].resources, frozenset({'aux_gpu'}))
        for name in job_kinds.pipelines_for('audio'):
            self.assertIn('aux_gpu', job_kinds.KINDS[name].resources)
            self.assertNotIn('gpu', job_kinds.KINDS[name].resources)

    def test_inference_worker_leaves_the_lane_to_the_aux_worker_when_told(self):
        with patch.dict(os.environ, {'CLAIM_AUX_LANE': '0'}):
            self.assertEqual(inference_worker.aux_pipelines(), ())
        with patch.dict(os.environ, {}):
            os.environ.pop('CLAIM_AUX_LANE', None)
            self.assertEqual(inference_worker.aux_pipelines(), ('character_detect',))

    def test_dispatch_runs_bulk_workflows_and_fails_the_older_matcher(self):
        def job(workflow):
            return {'pipeline': 'character_detect', 'episode_id': 'e', 'payload_json': json.dumps({'workflow': workflow} if workflow else {})}

        with patch('app.db.one', return_value=job('target_frames_v1')), \
                patch.object(inference_worker, 'run_character_detection') as run, \
                patch.object(inference_worker, 'fail_job') as fail:
            aux_worker.run('j', 'o')
        run.assert_called_once_with('j', 'o', {'workflow': 'target_frames_v1'}, 'e')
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


if __name__ == '__main__':
    unittest.main()
