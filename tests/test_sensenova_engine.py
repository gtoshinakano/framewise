"""SenseNova Loop 9B as a fourth local engine: its own llama.cpp build, files, sampling and the resident-model rule."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tests.test_analysis as analysis_tests
from app import db, job_kinds, local_text_runtime, visual_models

SENSENOVA = visual_models.MODELS['sensenova-loop-9b']
QWEN36 = visual_models.MODELS['qwen36-35b']
ENTRY = visual_models.MANIFEST['sensenova-loop-9b']


def select(variant):
    with db.connect() as conn:
        conn.execute('UPDATE text_generation_settings SET local_model=? WHERE id=1', (variant,))


class RegistryTest(unittest.TestCase):
    def test_variant_names_its_own_server_files_and_family(self):
        info = local_text_runtime.VARIANTS['sensenova']
        self.assertEqual(local_text_runtime.family('sensenova'), 'sensenova')
        self.assertEqual(local_text_runtime.known_variant('sensenova'), 'sensenova')
        self.assertEqual(local_text_runtime.model_id_for('sensenova'), local_text_runtime.SENSENOVA_ID)
        self.assertEqual(local_text_runtime.revision_for('sensenova'), f"sensenova:{ENTRY['revision']}")
        self.assertTrue(local_text_runtime.own_server('sensenova'))
        self.assertTrue(local_text_runtime.own_server('inkling'))
        self.assertFalse(local_text_runtime.own_server('mtp'))
        self.assertNotEqual(local_text_runtime.server_path('sensenova'), local_text_runtime.server_path('inkling'))
        self.assertNotEqual(local_text_runtime.server_path('sensenova'), local_text_runtime.server_path('mtp'))
        self.assertIn('build-llamacpp-sensenova.sh', info['install'])
        env = {'SENSENOVA_SERVER_PATH': '/x/llama-server', 'SENSENOVA_MODEL_PATH': '/x/m.gguf', 'SENSENOVA_PROJECTOR_PATH': '/x/p.gguf'}
        with patch.dict('os.environ', env):
            self.assertEqual(local_text_runtime.server_path('sensenova'), Path('/x/llama-server'))
            self.assertEqual(local_text_runtime.variant_path('sensenova'), Path('/x/m.gguf'))
            self.assertEqual(local_text_runtime.projector_path('sensenova'), Path('/x/p.gguf'))

    def test_the_manifest_pins_the_files_the_variant_and_the_visual_model_name(self):
        files = {item['name']: item for item in ENTRY['files']}
        model = local_text_runtime.variant_path('sensenova').name
        self.assertEqual(files[model]['size'], local_text_runtime.VARIANTS['sensenova']['size'])
        self.assertIn(local_text_runtime.projector_path('sensenova').name, files)
        self.assertIn(SENSENOVA.projector_file[1], files)
        self.assertTrue(all(len(item['sha256']) == 64 for item in files.values()))
        self.assertEqual(len(ENTRY['revision']), 40)  # a commit, not a branch: community quants are re-uploaded

    def test_flags_sampling_and_optional_mtp(self):
        self.assertIn('--reasoning-budget', local_text_runtime.server_flags('sensenova'))
        args = local_text_runtime.variant_args('sensenova')
        self.assertEqual(args[args.index('--temp') + 1], '1.0')  # generation_config.json
        self.assertEqual(args[args.index('--top-p') + 1], '0.95')
        self.assertNotIn('--spec-type', args)  # the ROCmFPX file has no MTP head
        with patch.dict('os.environ', {'SENSENOVA_ARGS': '--image-min-tokens 1024 -lv 4'}):
            self.assertEqual(local_text_runtime.variant_args('sensenova')[-4:], ['--image-min-tokens', '1024', '-lv', '4'])
        self.assertEqual(local_text_runtime.sampling_extra('sensenova'), {'top_p': 0.95})
        # Its chat template reads enable_thinking, which is always sent.
        self.assertEqual(local_text_runtime.thinking_kwargs(False)['enable_thinking'], False)

    def test_an_installed_model_without_its_server_is_not_available(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / 'm.gguf'
            model.write_bytes(b'x')
            server = Path(folder) / 'llama-server'
            with patch.dict('os.environ', {'SENSENOVA_MODEL_PATH': str(model), 'SENSENOVA_SERVER_PATH': str(server)}):
                info = local_text_runtime.variant_status('sensenova')
                self.assertFalse(info['available'])
                self.assertIn('llama-server is missing', info['detail'])
                server.write_bytes(b'x')
                self.assertEqual(local_text_runtime.variant_status('sensenova'), {'available': True, 'detail': 'Installed'})

    def test_a_missing_selection_falls_back_to_qwen_first(self):
        with tempfile.TemporaryDirectory() as folder:
            qwen = Path(folder) / 'qwen.gguf'
            qwen.write_bytes(b'x')
            env = {'SENSENOVA_MODEL_PATH': str(Path(folder) / 'none.gguf'), 'QWEN36_MTP_MODEL_PATH': str(qwen),
                   'QWEN36_MODEL_PATH': str(Path(folder) / 'none2.gguf'), 'INKLING_MODEL_PATH': str(Path(folder) / 'none3.gguf')}
            with patch.dict('os.environ', env):
                self.assertEqual(local_text_runtime.resolve_variant('sensenova'), 'mtp')


class ResidentRuleTest(unittest.TestCase):
    setUp = analysis_tests.AnalysisTest.setUp
    tearDown = analysis_tests.AnalysisTest.tearDown

    def files(self, folder):
        env = {}
        for variable in ('SENSENOVA_MODEL_PATH', 'QWEN36_MTP_MODEL_PATH'):
            path = Path(folder) / f'{variable}.gguf'
            path.write_bytes(b'x')
            env[variable] = str(path)
        env['QWEN36_MODEL_PATH'] = str(Path(folder) / 'none.gguf')
        return env

    def test_it_takes_every_role_and_is_resident_only_as_the_text_engine(self):
        self.assertEqual(set(SENSENOVA.roles), set(visual_models.ROLES))
        payload = {'models': {'initial_frame': 'sensenova-loop-9b', 'keyframe_analysis': 'sensenova-loop-9b'}}
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', self.files(folder)):
            select('mtp')
            self.assertFalse(visual_models.resolve(SENSENOVA).resident)
            self.assertFalse(visual_models.runs_resident(payload, ('initial_frame', 'keyframe_analysis')))
            self.assertTrue(job_kinds.KINDS['character_profile'].needs_device({'models': {'character_profile': 'sensenova-loop-9b'}}))
            select('sensenova')
            self.assertTrue(visual_models.resolve(SENSENOVA).resident)
            self.assertFalse(visual_models.resolve(QWEN36).resident)
            self.assertTrue(visual_models.runs_resident(payload, ('initial_frame', 'keyframe_analysis')))
            self.assertFalse(job_kinds.KINDS['character_profile'].needs_device({'models': {'character_profile': 'sensenova-loop-9b'}}))

    def test_results_record_the_sensenova_build_and_projector(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', self.files(folder)):
            select('sensenova')
            model = visual_models.resolve(SENSENOVA)
            self.assertEqual(model.model_id, local_text_runtime.SENSENOVA_ID)
            self.assertEqual(model.revision, f"sensenova:{ENTRY['revision']}+mmproj-sha256:c5bf826787f1")
            self.assertEqual(model.label, 'SenseNova Loop 9B · Q8_0 ROCmFPX + vision')

    def test_a_private_server_runs_its_own_build_with_its_sampling(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', self.files(folder)):
            select('mtp')
            model = visual_models.resolve(SENSENOVA)
            args = model.private_args()
            self.assertNotIn('--jinja', args)  # frame_server adds it
            self.assertIn('--top-p', args)
            server, gguf, projector = model.server_files()
            self.assertEqual(server, local_text_runtime.server_path('sensenova'))
            self.assertEqual(gguf, local_text_runtime.variant_path('sensenova'))
            self.assertEqual(projector, local_text_runtime.projector_path('sensenova'))

    def test_the_overview_and_the_status_name_the_build_script(self):
        listing = {item['key']: item for item in visual_models.overview()['models']}
        self.assertEqual(listing['sensenova-loop-9b']['install'], 'python3 scripts/install-model.py sensenova-loop-9b')
        self.assertEqual(visual_models.overview()['selected'], visual_models.DEFAULTS)  # never a default
        with tempfile.TemporaryDirectory() as folder:
            env = {'SENSENOVA_MODEL_PATH': str(Path(folder) / 'm.gguf'), 'SENSENOVA_PROJECTOR_PATH': str(Path(folder) / 'p.gguf'),
                   'SENSENOVA_SERVER_PATH': str(Path(folder) / 'llama-server')}
            with patch.dict('os.environ', env):
                self.assertEqual(visual_models.status('sensenova-loop-9b'), {'available': False, 'detail': 'Not installed'})
                Path(env['SENSENOVA_MODEL_PATH']).write_bytes(b'x')
                Path(env['SENSENOVA_PROJECTOR_PATH']).write_bytes(b'x')
                self.assertEqual(visual_models.status('sensenova-loop-9b')['detail'], 'llama-server runtime is missing')
                Path(env['SENSENOVA_SERVER_PATH']).write_bytes(b'x')
                self.assertEqual(visual_models.status('sensenova-loop-9b'), {'available': True, 'detail': 'Installed'})

    def test_the_text_engine_can_be_chosen_only_once_installed(self):
        self.assertEqual(self.client.put('/api/text-generation-settings', json={'text_provider': 'local', 'local_thinking': False,
                         'openrouter_model': 'openrouter/free', 'local_model': 'sensenova'}).status_code, 409)
        self.assertEqual(self.client.put('/api/visual-models', json={'role': 'initial_frame', 'model': 'sensenova-loop-9b'}).status_code, 409)


if __name__ == '__main__':
    unittest.main()
