import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('DATA_DIR', tempfile.mkdtemp())

from app import aux_room, aux_worker, anime_bulk, db  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class MakeRoomTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.patch = patch.object(db, 'DATA_DIR', Path(self.dir.name))
        self.patch.start()
        self.env = patch.dict(os.environ, {'AUX_FREE_COMFYUI_URLS': 'http://a:1, http://b:2/'}, clear=False)
        self.env.start()
        os.environ.pop('AUX_ROOM_MB', None)

    def tearDown(self):
        self.env.stop()
        self.patch.stop()
        self.dir.cleanup()

    def test_enough_room_touches_nothing(self):
        calls = []
        out = aux_room.make_room('transcribe', measure=lambda: 12000, free_comfy=calls.append, ask_aux=lambda: calls.append('aux'))
        self.assertFalse(out['freed'])
        self.assertEqual(calls, [])

    def test_short_card_frees_every_comfyui_and_the_aux_worker_then_waits(self):
        readings = iter([500, 600, 3000, 9000])
        asked, clock = [], Clock()
        out = aux_room.make_room('transcribe', measure=lambda: next(readings), free_comfy=lambda url: asked.append(url) or url.endswith('1'),
                                 ask_aux=lambda: asked.append('aux'), wait=20, sleep=clock.sleep, clock=clock)
        self.assertEqual(asked, ['http://a:1', 'http://b:2', 'aux'])
        self.assertEqual(out['comfyui'], ['http://a:1'])
        self.assertEqual((out['free_mb'], out['free_after_mb']), (500, 9000))

    def test_still_short_gives_up_after_the_wait_and_never_raises(self):
        clock = Clock()
        out = aux_room.make_room('vocals', measure=lambda: 100, free_comfy=lambda url: False, ask_aux=lambda: None,
                                 wait=5, sleep=clock.sleep, clock=clock)
        self.assertEqual(out['free_after_mb'], 100)
        self.assertLessEqual(clock.t, 6)
        self.assertIn('error', aux_room.make_room('vocals', measure=lambda: 1 / 0))

    def test_no_cuda_does_nothing(self):
        self.assertFalse(aux_room.make_room('transcribe', measure=lambda: None, ask_aux=lambda: 1 / 0)['freed'])

    def test_needs_per_pipeline_and_override(self):
        self.assertEqual(aux_room.needed_mb('vocals'), aux_room.NEEDS_MB['vocals'])
        self.assertEqual(aux_room.needed_mb('unknown'), aux_room.DEFAULT_NEED_MB)
        with patch.dict(os.environ, {'AUX_ROOM_MB': '1234'}):
            self.assertEqual(aux_room.needed_mb('transcribe'), 1234)
        with patch.dict(os.environ, {'AUX_FREE_COMFYUI_URLS': ''}):
            self.assertEqual(aux_room.comfyui_urls(), [])

    def test_aux_jobs_have_their_own_needs(self):
        self.assertGreaterEqual(aux_room.needed_mb('subtitle_locate'), 10000)
        self.assertEqual(aux_room.needed_mb('character_detect'), aux_room.NEEDS_MB['character_detect'])

    def test_out_of_memory_is_recognised_without_torch(self):
        class OutOfMemoryError(RuntimeError):
            pass
        self.assertTrue(aux_room.is_out_of_memory(OutOfMemoryError('x')))
        self.assertTrue(aux_room.is_out_of_memory(RuntimeError('CUDA out of memory. Tried to allocate 48.00 MiB')))
        self.assertFalse(aux_room.is_out_of_memory(ValueError('bad frame')))

    def test_aux_worker_drops_its_own_models_when_short(self):
        runtime = anime_bulk.BulkRuntime()
        runtime.detector = object()
        seen = {}

        def fake_make_room(pipeline, ask_aux):
            seen['pipeline'] = pipeline
            ask_aux()
            return {'freed': True}
        with patch.object(aux_room, 'make_room', fake_make_room), patch.object(runtime, 'close') as close:
            aux_worker.make_room_for('subtitle_locate', runtime)
        self.assertEqual(seen['pipeline'], 'subtitle_locate')
        close.assert_called_once()

    def test_aux_worker_releases_once_per_request(self):
        runtime = anime_bulk.BulkRuntime()
        runtime.detector = object()
        self.assertEqual(aux_worker.release_on_request(runtime, 50.0), 50.0)  # no request yet
        aux_room.request_release()
        with patch.object(runtime, 'close', wraps=runtime.close) as close:
            handled = aux_worker.release_on_request(runtime, 50.0)
            self.assertGreater(handled, 50.0)
            close.assert_called_once()
            self.assertEqual(aux_worker.release_on_request(runtime, handled), handled)
            close.assert_called_once()
        self.assertFalse(aux_worker.holds_models(runtime))

    def test_without_models_the_cache_is_still_emptied(self):
        aux_room.request_release()
        with patch.object(aux_worker, 'empty_cuda_cache') as empty:
            aux_worker.release_on_request(None, 0.0)
        empty.assert_called_once()


if __name__ == '__main__':
    unittest.main()
