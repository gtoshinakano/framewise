"""Standalone transport keeps lifecycle ownership outside the Framewise worker."""
import io
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch, Mock

import tests.test_analysis as analysis_tests
from app import db, local_text_runtime, visual_models, frame_model, inference_worker, sequence_evidence, sequence_direction
from app.assistant import providers


class StandaloneQwen4Test(unittest.TestCase):
    setUp = analysis_tests.AnalysisTest.setUp
    tearDown = analysis_tests.AnalysisTest.tearDown

    def connection(self):
        return patch.dict(os.environ, {'QWEN4_BASE_URL': 'http://standalone:8087',
                                      'QWEN4_API_KEY': 'test-secret', 'QWEN4_API_KEY_FILE': '',
                                      'QWEN4_SLOTS': '1', 'QWEN4_CONTEXT_SIZE': '32768'})

    def test_text_and_pictures_share_connection_across_stop_and_reconcile(self):
        with self.connection(), patch.object(local_text_runtime.subprocess, 'Popen') as process:
            runtime = local_text_runtime.LocalTextRuntime()
            props = io.BytesIO(json.dumps({'modalities': {'vision': True}}).encode())
            with patch.object(local_text_runtime.urllib.request, 'urlopen', return_value=props) as probe:
                with runtime.request() as (url, variant):
                    self.assertEqual((url, variant), ('http://standalone:8087', 'qwen4'))
                runtime.stop('Cancel a job')
                runtime.reconcile()
                with runtime.visual_session(variants=('qwen4',)) as visual:
                    self.assertEqual(visual, url)
                self.assertTrue(runtime.vision)
                self.assertEqual(probe.call_count, 1)
                self.assertEqual(probe.call_args.args[0].get_header('Authorization'), 'Bearer test-secret')
            process.assert_not_called()
            self.assertEqual(db.one('SELECT variant,state FROM local_text_model_state WHERE id=1'),
                             {'variant': 'qwen4', 'state': 'loaded'})

    def test_credentials_only_go_to_configured_server(self):
        with self.connection():
            own = urllib.request.Request('http://standalone:8087/v1/chat/completions')
            other = urllib.request.Request('http://standalone:80870/v1/chat/completions')
            local_text_runtime.authenticate(own)
            local_text_runtime.authenticate(other)
            self.assertEqual(own.get_header('Authorization'), 'Bearer test-secret')
            self.assertIsNone(other.get_header('Authorization'))

    def test_old_choices_and_queued_snapshots_use_qwen4(self):
        with self.connection():
            with db.connect() as conn:
                conn.execute("UPDATE text_generation_settings SET local_model='mtp' WHERE id=1")
            self.assertEqual(local_text_runtime.selected_variant(), 'qwen4')
            model = visual_models.for_job({'models': {'initial_frame': 'qwen36-35b'}}, 'initial_frame')
            self.assertEqual(model.key, 'qwen4-35b')
            self.assertTrue(model.resident)
            self.assertEqual(local_text_runtime.server_slots(), 1)
            self.assertEqual(providers.LocalQwen.context_limit(), 32768)
            self.assertEqual(self.client.get('/api/text-generation-settings').json()['local_model'], 'qwen4')
            self.assertEqual(self.client.put('/api/local-text-model', json={'loaded': False}).status_code, 409)

    def test_sequence_shot_fits_single_standalone_slot_with_two_worker_threads(self):
        with self.connection(), patch.dict(os.environ, {'TEXT_JOB_CONCURRENCY': '2'}), \
                patch('app.remote_text.bound', return_value=None):
            spec = sequence_direction.STEPS['shot']
            payload = {'evidence': 'x' * (2457 * 4)}
            result, level = sequence_evidence.fit(lambda level: payload, spec['system'], spec['max_tokens'], 'local')
            self.assertEqual((result, level), (payload, 0))
            self.assertEqual(sequence_evidence.slot_tokens('local'), providers.LocalQwen.context_limit())
            with patch.dict(os.environ, {'QWEN4_SLOTS': '2'}):
                self.assertEqual(sequence_evidence.slot_tokens('local'), 16384)
            with patch.dict(os.environ, {'QWEN4_SLOTS': '4'}):
                self.assertEqual(sequence_evidence.slot_tokens('local'), 8192)

    def test_context_budgets_keep_managed_and_remote_limits(self):
        with patch.dict(os.environ, {'QWEN4_BASE_URL': '', 'QWEN36_CONTEXT_SIZE': '65536', 'TEXT_JOB_CONCURRENCY': '2'}), \
                patch('app.remote_text.bound', return_value=None):
            self.assertEqual(sequence_evidence.slot_tokens('local'), 32768)
            self.assertEqual(providers.LocalQwen.context_limit(), 32768)
        with self.connection(), patch('app.remote_text.bound', return_value=SimpleNamespace(model='remote-model')), \
                patch('app.remote_text.model_context', return_value=48000):
            self.assertEqual(sequence_evidence.slot_tokens('local'), 48000)

    def test_oversized_sequence_names_standalone_context_setting(self):
        with self.connection(), patch('app.remote_text.bound', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'raise QWEN4_CONTEXT_SIZE'):
                sequence_evidence.fit(lambda level: {'text': 'x' * 200000}, '', 6144, 'local')

    def test_unreachable_server_never_launches_a_local_model(self):
        with self.connection(), patch.object(local_text_runtime.subprocess, 'Popen') as process:
            runtime = local_text_runtime.LocalTextRuntime()
            with patch.object(local_text_runtime.urllib.request, 'urlopen', side_effect=urllib.error.URLError('offline')):
                with self.assertRaisesRegex(RuntimeError, 'Standalone Qwen4 is unavailable'):
                    runtime.ensure()
            process.assert_not_called()
            self.assertEqual(db.one('SELECT state FROM local_text_model_state WHERE id=1')['state'], 'error')

    def test_missing_vision_is_reported_and_visual_stage_refuses_it(self):
        with self.connection():
            runtime = local_text_runtime.LocalTextRuntime()
            with patch.object(local_text_runtime.urllib.request, 'urlopen', return_value=io.BytesIO(b'{"modalities":{"vision":false}}')):
                runtime.ensure()
                with self.assertRaisesRegex(RuntimeError, 'without its vision projector'):
                    with runtime.visual_session():
                        pass

    def test_subtitle_locator_can_load_on_cpu_without_a_gpu(self):
        factory = Mock()
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'model.safetensors').touch()
            with patch.dict(os.environ, {'WEVISONE_MODEL_PATH': folder, 'WEVISONE_DEVICE': 'cpu'}), \
                 patch.dict('sys.modules', {'torch': SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
                                           'wevisone_vl': SimpleNamespace(WeVisOneVL=factory)}), \
                 patch.object(inference_worker, '_model', None):
                inference_worker.get_model()
        self.assertEqual(factory.call_args.kwargs['device'], 'cpu')
        self.assertEqual(factory.call_args.kwargs['dtype'], 'float32')
