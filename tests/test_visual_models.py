import json
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app import db, frame_model, job_kinds, local_text_runtime, media, single_cut_pipeline, visual_models
from app.visual_contracts import AUDIO_NOTE
import tests.test_analysis as analysis_tests

LFM = visual_models.MODELS['lfm3-omni-2b']
QWEN4 = visual_models.MODELS['qwen4-35b']
INSTALLER = Path(__file__).resolve().parent.parent / 'scripts' / 'install-model.py'
def report(**available):
    with db.connect() as conn:
        conn.execute('UPDATE visual_model_state SET models_json=?,updated_at=? WHERE id=1',
                     (json.dumps({key: {'available': ok, 'detail': 'Installed' if ok else 'Not installed'} for key, ok in available.items()}), time.time()))


def select(variant):
    with db.connect() as conn:
        conn.execute('UPDATE text_generation_settings SET local_model=? WHERE id=1', (variant,))


class RegistryTest(unittest.TestCase):
    setUp = analysis_tests.AnalysisTest.setUp  # a resident model names the variant that is selected, which is read from the database
    tearDown = analysis_tests.AnalysisTest.tearDown

    def test_defaults_are_todays_models_and_every_role_has_one(self):
        self.assertEqual(visual_models.DEFAULTS, {'initial_frame': 'qwen4-35b', 'keyframe_analysis': 'qwen4-35b', 'character_profile': 'qwen4-35b'})
        for role, key in visual_models.DEFAULTS.items():
            self.assertTrue(visual_models.supports(key, role))
        self.assertNotIn('qwen35-27b', visual_models.MODELS)  # removed 2026-11-21
        self.assertIn('inkling2-mini', visual_models.MODELS)
        self.assertIn('sensenova-loop-9b', visual_models.MODELS)  # added 2026-11-30, never a default
        self.assertEqual(visual_models.general().key, 'qwen4-35b')  # subtitle reading and the older character matcher have no role
        self.assertNotIn('qwen3-vl-8b', visual_models.MODELS)  # the video stage was replaced by keyframes
        self.assertNotIn('video_analysis', visual_models.ROLES)

    def test_lfm3_runs_stills_only_and_is_pinned_in_the_manifest(self):
        self.assertEqual(set(LFM.roles), {'initial_frame', 'character_profile'})  # it failed at describing changes between keyframes
        entry = visual_models.MANIFEST[LFM.manifest]
        self.assertEqual(LFM.revision, entry['revision'])
        self.assertEqual({item['name'] for item in entry['files']}, {LFM.path('model').name, LFM.path('projector').name})
        self.assertTrue(all(len(item['sha256']) == 64 for item in entry['files']))
        self.assertIn('--reasoning', LFM.server_args)
        for model in visual_models.MODELS.values():
            self.assertTrue(model.manifest is None or model.manifest in visual_models.MANIFEST)

    def test_dwpose_is_a_pinned_helper_found_in_its_folder(self):
        dwpose = visual_models.MODELS['dwpose']
        self.assertEqual(dwpose.roles, ())
        entry = visual_models.MANIFEST['dwpose']
        self.assertEqual(dwpose.revision, entry['revision'])
        self.assertEqual({item['name'] for item in entry['files']}, {dwpose.path('detector').name, dwpose.path('pose').name})
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', {'DWPOSE_DIR': folder}):
            self.assertEqual(visual_models.status('dwpose'), {'available': False, 'detail': 'Not installed'})
            (Path(folder) / 'yolox_l.onnx.partial').write_bytes(b'x' * 1000)
            self.assertRegex(visual_models.status('dwpose')['detail'], r'^Downloading \d+%$')
            (Path(folder) / 'yolox_l.onnx.partial').unlink()
            (Path(folder) / 'yolox_l.onnx').touch(); (Path(folder) / 'dw-ll_ucoco_384.onnx').touch()
            self.assertEqual(visual_models.status('dwpose'), {'available': True, 'detail': 'Installed'})

    def test_video_prompt_offers_no_label_to_copy(self):
        # LFM3-Omni-2B copied the old example label "girl with red umbrella" into cuts without any umbrella.
        from app.visual_contracts import VIDEO_INSTRUCTION
        self.assertNotIn('umbrella', VIDEO_INSTRUCTION)
        self.assertIn('never invent a name', VIDEO_INSTRUCTION)

    def test_a_job_runs_its_snapshot_else_the_default(self):
        self.assertEqual(visual_models.for_job({}, 'initial_frame').key, 'qwen4-35b')
        self.assertEqual(visual_models.for_job({'models': {'initial_frame': 'lfm3-omni-2b'}}, 'initial_frame').key, 'lfm3-omni-2b')
        self.assertEqual(visual_models.for_job({'models': {'initial_frame': 'qwen35-27b'}}, 'initial_frame').key, 'qwen4-35b')  # removed: a job queued with it runs on the default
        self.assertEqual(visual_models.for_job({'models': {'initial_frame': 'inkling2-mini'}}, 'initial_frame').key, 'inkling2-mini')
        self.assertEqual(visual_models.for_job({'models': {'keyframe_analysis': 'lfm3-omni-2b'}}, 'keyframe_analysis').key, 'qwen4-35b')  # cannot run that role
        self.assertEqual(visual_models.for_job({'models': {'initial_frame': 'qwen3-vl-8b'}}, 'initial_frame').key, 'qwen4-35b')  # removed
        self.assertEqual(single_cut_pipeline.job_models({'models': {'initial_frame': 'lfm3-omni-2b', 'video_analysis': 'qwen3-vl-8b'}}),
                         {'initial_frame': LFM, 'keyframe_analysis': visual_models.resolve(visual_models.MODELS['qwen4-35b'])})

    def test_status_reports_installed_downloading_and_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            server, model, projector = folder / 'llama-server', folder / LFM.path('model').name, folder / LFM.path('projector').name
            env = {'LLAMA_SERVER_PATH': str(server), 'LFM3_OMNI_MODEL_PATH': str(model), 'LFM3_OMNI_PROJECTOR_PATH': str(projector)}
            with patch.dict('os.environ', env):
                self.assertEqual(visual_models.status('lfm3-omni-2b'), {'available': False, 'detail': 'Not installed'})
                model.with_name(model.name + '.partial').write_bytes(b'x' * 1000)
                self.assertRegex(visual_models.status('lfm3-omni-2b')['detail'], r'^Downloading \d+%$')
                model.with_name(model.name + '.partial').unlink()
                model.touch(); projector.touch()
                self.assertEqual(visual_models.status('lfm3-omni-2b')['detail'], 'llama-server runtime is missing')
                server.touch()
                self.assertEqual(visual_models.status('lfm3-omni-2b'), {'available': True, 'detail': 'Installed'})
                visual_models.require('lfm3-omni-2b')
                projector.unlink()
                with self.assertRaisesRegex(RuntimeError, 'install-model.py lfm3-omni-2b'):
                    visual_models.require('lfm3-omni-2b')

    def test_frame_server_passes_the_models_own_arguments(self):
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder) / name for name in ('llama-server', 'model.gguf', 'mmproj.gguf')]
            for path in files:
                path.touch()
            with patch('subprocess.Popen', side_effect=RuntimeError('stop')) as popen, self.assertRaisesRegex(RuntimeError, 'stop'):
                with frame_model.frame_server(*files, extra_args=LFM.server_args):
                    pass
        args = popen.call_args.args[0]
        self.assertEqual(args[args.index('-m') + 1], str(files[1]))
        self.assertEqual(args[-2:], ['--reasoning', 'off'])


class Qwen36Test(unittest.TestCase):
    setUp = analysis_tests.AnalysisTest.setUp
    tearDown = analysis_tests.AnalysisTest.tearDown

    def test_qwen4_is_the_resident_default_and_qwen36_is_retired(self):
        qwen = visual_models.resolve(QWEN4)
        self.assertTrue(qwen.resident)
        self.assertEqual(qwen.model_id, local_text_runtime.VARIANTS['qwen4']['id'])
        self.assertEqual(qwen.path('projector'), local_text_runtime.projector_path('qwen4'))
        self.assertNotIn('qwen36-35b', visual_models.MODELS)
        for retired in ('standard', 'mtp'):
            self.assertFalse(local_text_runtime.variant_status(retired)['available'])

    def test_callers_without_a_role_use_it_too(self):
        self.assertEqual(visual_models.general().key, 'qwen4-35b')
        self.assertFalse(hasattr(frame_model, 'default_server_files'))  # subtitle reading and the older matcher read the registry now

    @unittest.skipUnless(INSTALLER.is_file(), 'scripts/ is not mounted next to tests/ (mount it read-only to run this)')
    def test_the_installer_keeps_the_token_on_hugging_face(self):
        import importlib.util
        import urllib.request
        spec = importlib.util.spec_from_file_location('install_model', INSTALLER)
        installer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(installer)
        handler = installer.KeepTokenOnItsHost()
        request = urllib.request.Request('https://huggingface.co/repo/resolve/main/f.gguf', headers={'Authorization': 'Bearer secret', 'Range': 'bytes=0-'})
        away = handler.redirect_request(request, None, 302, 'Found', {}, 'https://cdn-lfs.example.net/signed?x=1')
        self.assertNotIn('Authorization', {key.title() for key in away.headers})
        self.assertIn('Range', {key.title() for key in away.headers})
        same = handler.redirect_request(request, None, 302, 'Found', {}, 'https://huggingface.co/other/path')
        self.assertEqual(same.get_header('Authorization'), 'Bearer secret')
        installer.MANIFEST = Path(visual_models.__file__).with_name('model_manifest.json')  # the copy of the script run by the test recipe sits elsewhere
        self.assertTrue(installer.load()['qwen36-vision']['gated'])


class Qwen4ResidentTest(unittest.TestCase):
    setUp = analysis_tests.AnalysisTest.setUp
    tearDown = analysis_tests.AnalysisTest.tearDown

    def files(self, folder):
        env = {}
        model = Path(folder) / 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
        model.with_name(model.name.replace('00001-of-00002', '00002-of-00002')).write_bytes(b'x')
        model.write_bytes(b'x')
        env['QWEN4_MODEL_PATH'] = str(model)
        for variable in ('QWEN4_PROJECTOR_PATH', 'QWEN4_SERVER_PATH', 'INKLING_MODEL_PATH'):  # Qwen 3.6 MTP stays installed, so Qwen4 is not a fallback engine
            path = Path(folder) / f'{variable}.bin'
            path.write_bytes(b'x')
            env[variable] = str(path)
        return env

    def test_it_takes_every_role_and_is_resident_only_as_the_text_engine(self):
        self.assertEqual(set(QWEN4.roles), set(visual_models.ROLES))
        payload = {'workflow': 'single_cut_v2', 'models': {'initial_frame': 'qwen4-35b', 'keyframe_analysis': 'qwen4-35b'}}
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', self.files(folder)):
            select('qwen4')
            model = visual_models.resolve(QWEN4)
            self.assertTrue(model.resident)
            self.assertEqual(model.label, 'Qwen4 35B A3B · UD-Q4_K_XL + vision')
            self.assertEqual((model.model_id, model.revision), ('unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL', 'unsloth:93903a4'))
            self.assertFalse(job_kinds.KINDS['analyze'].needs_device(payload))
            self.assertFalse(job_kinds.KINDS['character_profile'].needs_device({'models': {'character_profile': 'qwen4-35b'}}))

    def test_a_private_server_runs_the_qwen4_build_with_its_fit_flags(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', self.files(folder)):
            select('inkling')
            model = visual_models.resolve(QWEN4)
            self.assertFalse(model.resident)
            server, gguf, projector = model.server_files()
            self.assertEqual(server, local_text_runtime.server_path('qwen4'))
            self.assertEqual(gguf, local_text_runtime.variant_path('qwen4'))
            self.assertEqual(projector, local_text_runtime.projector_path('qwen4'))
            args = list(model.private_args())
            self.assertNotIn('--jinja', args)  # frame_server adds it
            self.assertIn('--fit', args)
            self.assertEqual(args[args.index('--fit') + 1], 'on')

    def test_the_text_engine_can_be_chosen_only_once_installed(self):
        self.assertEqual(self.client.put('/api/text-generation-settings', json={'text_provider': 'local', 'local_thinking': False,
                         'openrouter_model': 'openrouter/free', 'local_model': 'inkling'}).status_code, 409)
        self.assertEqual(self.client.put('/api/visual-models', json={'role': 'initial_frame', 'model': 'inkling2-mini'}).status_code, 409)


class SettingsApiTest(unittest.TestCase):
    setUp = analysis_tests.AnalysisTest.setUp
    tearDown = analysis_tests.AnalysisTest.tearDown

    def payload(self, job_id):
        return json.loads(db.one('SELECT payload_json FROM jobs WHERE id=?', (job_id,))['payload_json'])

    def test_overview_lists_roles_models_and_the_defaults(self):
        data = self.client.get('/api/visual-models').json()
        self.assertEqual([role['role'] for role in data['roles']], list(visual_models.ROLES))
        self.assertEqual(data['selected'], visual_models.DEFAULTS)
        self.assertFalse(data['worker_reported'])
        lfm = next(model for model in data['models'] if model['key'] == 'lfm3-omni-2b')
        self.assertEqual(lfm['install'], 'python3 scripts/install-model.py lfm3-omni-2b')

    def test_choice_is_refused_for_a_wrong_role_or_a_missing_model(self):
        self.assertEqual(self.client.put('/api/visual-models', json={'role': 'initial_frame', 'model': 'qwen3-vl-8b'}).status_code, 422)
        self.assertEqual(self.client.put('/api/visual-models', json={'role': 'nope', 'model': 'qwen35-27b'}).status_code, 422)
        self.assertEqual(self.client.put('/api/visual-models', json={'role': 'initial_frame', 'model': 'lfm3-omni-2b'}).status_code, 409)  # never reported
        report(**{'lfm3-omni-2b': False})
        response = self.client.put('/api/visual-models', json={'role': 'initial_frame', 'model': 'lfm3-omni-2b'})
        self.assertEqual(response.status_code, 409)
        self.assertIn('Not installed', response.json()['detail'])
        # The default is always allowed, so the user can switch back without the worker.
        self.assertEqual(self.client.put('/api/visual-models', json={'role': 'initial_frame', 'model': 'qwen4-35b'}).status_code, 200)
        # Inkling is an ordinary choice: it must be reported as installed first. Qwen3.5 no longer exists.
        self.assertEqual(self.client.put('/api/visual-models', json={'role': 'initial_frame', 'model': 'inkling2-mini'}).status_code, 409)
        self.assertEqual(self.client.put('/api/visual-models', json={'role': 'initial_frame', 'model': 'qwen35-27b'}).status_code, 422)

    def test_queued_jobs_snapshot_the_choice_and_keep_it(self):
        report(**{'lfm3-omni-2b': True})
        self.assertEqual(self.client.put('/api/visual-models', json={'role': 'initial_frame', 'model': 'lfm3-omni-2b'}).json()['selected']['initial_frame'], 'lfm3-omni-2b')
        self.assertEqual(self.client.put('/api/visual-models', json={'role': 'keyframe_analysis', 'model': 'lfm3-omni-2b'}).status_code, 422)
        single = self.client.post('/api/cuts/c1/analyze').json()['job_id']
        self.assertEqual(self.payload(single)['models'], {'initial_frame': 'lfm3-omni-2b', 'keyframe_analysis': 'qwen4-35b'})
        self.client.put('/api/visual-models', json={'role': 'initial_frame', 'model': 'qwen4-35b'})
        batch = self.client.post('/api/episodes/e/visual-analysis').json()['job_ids'][0]
        self.assertEqual(self.payload(batch)['models'], {'initial_frame': 'qwen4-35b', 'keyframe_analysis': 'qwen4-35b'})
        self.assertEqual(self.payload(single)['models']['initial_frame'], 'lfm3-omni-2b')  # queued work keeps its model

    def test_a_saved_choice_for_the_removed_video_role_is_ignored(self):
        with db.connect() as conn:
            conn.execute("INSERT INTO visual_model_settings(role,model) VALUES ('video_analysis','qwen3-vl-8b')")
        self.assertEqual(visual_models.selected(), visual_models.DEFAULTS)


class DefaultMigrationTest(unittest.TestCase):
    setUp = analysis_tests.AnalysisTest.setUp
    tearDown = analysis_tests.AnalysisTest.tearDown

    def test_a_saved_qwen35_choice_was_the_old_default_and_is_dropped_once(self):
        with db.connect() as conn:  # a database from before the change: no flag, the old default saved by the Visual engine dialog
            conn.execute("DELETE FROM app_flags WHERE name='visual-default-qwen36'")
            conn.executemany('INSERT INTO visual_model_settings(role,model) VALUES (?,?)',
                             [('initial_frame', 'qwen35-27b'), ('keyframe_analysis', 'qwen35-27b'), ('character_profile', 'lfm3-omni-2b'), ('video_analysis', 'qwen3-vl-8b')])
        db.init_db()
        self.assertEqual(visual_models.selected(), {'initial_frame': 'qwen4-35b', 'keyframe_analysis': 'qwen4-35b', 'character_profile': 'lfm3-omni-2b'})
        with db.connect() as conn:  # Qwen3.5 was removed on 2026-11-21: a choice saved afterwards by an old client falls back to the default
            conn.execute("INSERT INTO visual_model_settings(role,model) VALUES ('initial_frame','qwen35-27b') ON CONFLICT(role) DO UPDATE SET model=excluded.model")
        self.assertEqual(visual_models.selected()['initial_frame'], 'qwen4-35b')


@unittest.skipUnless(shutil.which('ffmpeg'), 'needs ffmpeg')
class AudioClipTest(unittest.TestCase):
    def test_a_listening_clip_keeps_the_soundtrack_and_a_silent_one_does_not(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=320x240:rate=25:duration=2', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=2',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(source)], check=True)
            def streams(path):
                info = json.loads(media.run(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(path)]).stdout)
                return {stream['codec_type']: stream for stream in info['streams']}
            listening = media.prepare_analysis_video(source, Path(folder) / 'with.mp4', 0.5, 1.5, 320, 240, 4, keep_audio=True)
            silent = media.prepare_analysis_video(source, Path(folder) / 'without.mp4', 0.5, 1.5, 320, 240, 4)
            audio = streams(Path(folder) / 'with.mp4').get('audio')
            self.assertTrue(listening['has_audio'])
            self.assertEqual((audio['sample_rate'], audio['channels']), ('16000', 1))
            self.assertNotIn('audio', streams(Path(folder) / 'without.mp4'))
            self.assertNotIn('has_audio', silent)
