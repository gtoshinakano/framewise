import json
import sys
import tempfile
import time
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

from app import db, job_kinds, media, vocal_track
from app.main import app


def write_wav(path, samples, rate, channels=1):
    data = np.clip(np.asarray(samples, dtype=np.float64), -1, 1)
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((data * 32767).astype('<i2').tobytes())


def blocks_of(signal):
    for start in range(0, signal.shape[1], vocal_track.STEP):
        yield signal[:, start:start + vocal_track.STEP]


class OverlapAddTests(unittest.TestCase):
    def test_a_separator_that_returns_its_input_gives_the_input_back_at_every_length(self):
        rng = np.random.default_rng(1)
        step, chunk = vocal_track.STEP, vocal_track.CHUNK
        for length in (1000, step - 1, step, step + 1, chunk, chunk + 12345, 3 * step, 5 * step + 777):
            signal = rng.uniform(-1, 1, size=(2, length)).astype(np.float32)
            out = np.concatenate(list(vocal_track.overlap_add(blocks_of(signal), lambda part: part.mean(axis=0))))
            self.assertEqual(out.shape, (length,), length)
            self.assertTrue(np.isfinite(out).all(), length)
            np.testing.assert_allclose(out, signal.mean(axis=0), atol=2e-6, err_msg=str(length))

    def test_windows_start_every_half_window_and_are_always_full_size(self):
        seen = []
        signal = np.tile(np.arange(4 * vocal_track.STEP + 10, dtype=np.float32), (2, 1))

        def separate(part):
            seen.append((part.shape, float(part[0, 0])))
            return part.mean(axis=0)

        list(vocal_track.overlap_add(blocks_of(signal), separate))
        self.assertEqual([shape for shape, _ in seen], [(2, vocal_track.CHUNK)] * len(seen))
        self.assertEqual([start for _, start in seen], [float(k * vocal_track.STEP) for k in range(len(seen))])

    def test_an_empty_stream_yields_nothing(self):
        self.assertEqual(list(vocal_track.overlap_add(iter([]), lambda part: part.mean(axis=0))), [])


class VocalTrackApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = db.DATA_DIR, db.DB_PATH, media.DATA_DIR
        db.DATA_DIR = media.DATA_DIR = Path(self.tmp.name)
        db.DB_PATH = db.DATA_DIR / 'db.sqlite'
        db.init_db()
        with db.connect() as conn:
            conn.execute("INSERT INTO projects(id,title) VALUES('p','Project')")
            conn.execute("INSERT INTO episodes(id,project_id,title,original_filename,original_ext,duration,has_audio,settings_json) VALUES('e','p','Episode','x.wav','.wav',3,1,'{}')")
            conn.execute("INSERT INTO episodes(id,project_id,title,original_filename,original_ext,duration,has_audio,settings_json) VALUES('mute','p','Mute','y.mp4','.mp4',3,0,'{}')")
        self.dir = media.episode_dir('p', 'e')
        t = np.arange(3 * 16000) / 16000
        write_wav(self.dir / 'audio.wav', 0.5 * np.sin(2 * np.pi * 220 * t), 16000)
        t44 = np.arange(3 * 44100) / 44100
        tone = 0.5 * np.sin(2 * np.pi * 220 * t44)
        write_wav(self.dir / 'original.wav', np.stack([tone, tone], axis=1).reshape(-1), 44100, channels=2)
        self.client = TestClient(app)

    def tearDown(self):
        db.DATA_DIR, db.DB_PATH, media.DATA_DIR = self.old
        self.tmp.cleanup()

    def test_the_kind_runs_on_the_audio_worker_and_marks_nothing(self):
        kind = job_kinds.KINDS['vocals']
        self.assertIn('vocals', job_kinds.pipelines_for('audio'))
        self.assertEqual(kind.resources, frozenset({'aux_gpu', 'audio'}))
        self.assertFalse(kind.affects_episode)

    def test_queue_reuses_an_active_request_and_needs_audio(self):
        first = self.client.post('/api/episodes/e/vocals')
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(self.client.post('/api/episodes/e/vocals').json(), first.json())
        self.assertEqual(self.client.post('/api/episodes/mute/vocals').status_code, 400)
        status = self.client.get('/api/episodes/e/vocals').json()
        self.assertEqual((status['state'], status['job']['status']), ('missing', 'queued'))

    def test_missing_track_gives_null_peaks_and_no_media(self):
        result = self.client.get('/api/episodes/e/waveform-range?start=0&end=2&bins=10&vocals=true').json()
        self.assertEqual(len(result['peaks']), 10)
        self.assertIsNone(result['vocals'])
        self.assertEqual(result['ranges'], [])
        with db.connect() as conn:
            conn.execute("INSERT INTO episode_audio_ranges(id,episode_id,start_time,end_time,kind,source) VALUES('r','e',1,2.5,'OP','user'),('r2','e',2.6,2.9,'ED','user')")
        ranges = self.client.get('/api/episodes/e/waveform-range?start=0&end=2&bins=10&vocals=true').json()['ranges']
        self.assertEqual(ranges, [{'start': 1.0, 'end': 2.5, 'kind': 'OP'}])
        self.assertNotIn('vocals', self.client.get('/api/episodes/e/waveform-range?start=0&end=2&bins=10').json())
        self.assertEqual(self.client.get('/api/episodes/e/media/vocals').status_code, 404)

    def run_job(self, model):
        import torch  # noqa: F401  loaded before sys.modules is patched, so restoring it never unloads torch
        job_id = self.client.post('/api/episodes/e/vocals').json()['job_id']
        with db.connect() as conn:
            conn.execute("UPDATE jobs SET status='running',lease_owner='o',lease_until=? WHERE id=?", (time.time() + 600, job_id))
        weights = self.dir / 'weights.safetensors'
        weights.write_bytes(b'x')
        fake = types.ModuleType('app.mel_band_roformer')
        fake.load = lambda path, device: model
        with mock.patch.dict(sys.modules, {'app.mel_band_roformer': fake}), mock.patch.object(vocal_track, 'MODEL_PATH', weights), \
                mock.patch.dict('os.environ', {'VOCALS_DEVICE': 'cpu'}):
            vocal_track.process(job_id, 'o')
        return db.one('SELECT * FROM jobs WHERE id=?', (job_id,))

    def test_a_job_writes_a_16k_voice_track_on_the_audio_clock_and_a_new_prepare_makes_it_stale(self):
        job = self.run_job(lambda audio: audio * 0.5)
        self.assertEqual(job['status'], 'done', job['error'])
        with wave.open(str(self.dir / 'vocals.wav'), 'rb') as track:
            self.assertEqual((track.getframerate(), track.getnchannels(), track.getsampwidth()), (16000, 1, 2))
            self.assertAlmostEqual(track.getnframes() / 16000, 3.0, delta=0.01)
            peak = np.abs(np.frombuffer(track.readframes(track.getnframes()), '<i2')).max() / 32768
        self.assertAlmostEqual(peak, 0.25, delta=0.02)
        self.assertFalse((self.dir / 'vocals.partial.wav').exists())
        made = json.loads((self.dir / 'vocals.json').read_text())
        self.assertEqual(made['source'], 'original.wav')
        self.assertEqual(json.loads(job['input_json'])['model'], vocal_track.MODEL_ID)
        status = self.client.get('/api/episodes/e/vocals').json()
        self.assertEqual(status['state'], 'ready')
        result = self.client.get('/api/episodes/e/waveform-range?start=0&end=2&bins=10&vocals=true').json()
        self.assertEqual(len(result['vocals']), 10)
        self.assertTrue(all(abs(v - 0.25) < 0.03 for v in result['vocals']), result['vocals'])
        self.assertEqual(self.client.get('/api/episodes/e/media/vocals').status_code, 200)
        # Prepare writes audio.wav again: the track no longer matches and is neither drawn nor played.
        time.sleep(0.01)
        write_wav(self.dir / 'audio.wav', np.zeros(16000), 16000)
        self.assertEqual(self.client.get('/api/episodes/e/vocals').json()['state'], 'stale')
        self.assertIsNone(self.client.get('/api/episodes/e/waveform-range?start=0&end=1&bins=10&vocals=true').json()['vocals'])
        self.assertEqual(self.client.get('/api/episodes/e/media/vocals').status_code, 404)

    def test_a_failing_model_fails_the_job_and_leaves_no_partial_file(self):
        def broken(audio):
            raise RuntimeError('out of memory')
        job = self.run_job(broken)
        self.assertEqual(job['status'], 'failed')
        self.assertIn('out of memory', job['error'])
        self.assertFalse((self.dir / 'vocals.partial.wav').exists())
        self.assertFalse((self.dir / 'vocals.wav').exists())


if __name__ == '__main__':
    unittest.main()
