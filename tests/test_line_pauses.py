import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app import db, line_padding, line_pauses, media
from app.main import app


def write_wav(path: Path, seconds: float, voiced: list[tuple[float, float]], rate=16000):
    samples = np.zeros(int(seconds * rate), dtype=np.float32)
    t = np.arange(len(samples)) / rate
    for start, end in voiced:
        mask = (t >= start) & (t < end)
        samples[mask] = 0.3 * np.sin(2 * np.pi * 220 * t[mask])
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1); out.setsampwidth(2); out.setframerate(rate)
        out.writeframes((samples * 32767).astype('<i2').tobytes())


class PlanTests(unittest.TestCase):
    def test_word_gaps_split_on_whole_words(self):
        row = {'start_time': 0.0, 'end_time': 4.0, 'text': 'Hello there. How are you',
               'words_json': json.dumps([[0.0, 0.5, 'Hello'], [0.5, 1.0, 'there.'], [2.0, 2.4, 'How'], [2.4, 2.7, 'are'], [2.7, 3.2, 'you']])}
        self.assertEqual(line_pauses.plan(row), [(1.5, 'Hello there.', 'How are you')])

    def test_audio_pauses_divide_the_text_near_punctuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'a.wav'
            write_wav(path, 5, [(0.2, 1.8), (2.6, 4.6)])
            env = line_padding.envelope(path, 0.0, 5.0)
        row = {'start_time': 0.0, 'end_time': 5.0, 'text': 'こんにちは、元気ですか。はい元気です', 'words_json': None}
        steps = line_pauses.plan(row, env, 0.0)
        self.assertEqual(len(steps), 1)
        at, left, right = steps[0]
        self.assertAlmostEqual(at, 2.2, delta=0.1)
        self.assertEqual(left + right, row['text'])
        self.assertTrue(left.endswith(('、', '。')), left)

    def test_no_pause_means_no_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'a.wav'
            write_wav(path, 3, [(0.1, 2.9)])
            env = line_padding.envelope(path, 0.0, 3.0)
        self.assertEqual(line_pauses.plan({'start_time': 0.0, 'end_time': 3.0, 'text': 'one long sentence', 'words_json': None}, env, 0.0), [])

    def test_divide_text_never_leaves_an_empty_part(self):
        self.assertIsNone(line_pauses.divide_text('ab', [1, 1, 1]))
        self.assertEqual(line_pauses.divide_text('abcd', [1, 1]), ['ab', 'cd'])


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = db.DATA_DIR, db.DB_PATH, media.DATA_DIR
        db.DATA_DIR = media.DATA_DIR = Path(self.tmp.name)
        db.DB_PATH = db.DATA_DIR / 'db.sqlite'
        db.init_db()
        with db.connect() as conn:
            conn.execute("INSERT INTO projects(id,title) VALUES('p','Project')")
            conn.execute("INSERT INTO episodes(id,project_id,title,original_filename,original_ext,duration,has_audio,settings_json) VALUES('e','p','Episode','x.mp4','.mp4',20,1,'{}')")
            conn.execute("INSERT INTO context_items(id,project_id,kind,title) VALUES('c','p','character','Alice')")
            conn.execute("INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,speaker_label,character_context_id,origin,speaker_source,confidence) VALUES('s1','e',10,15,'First sentence. Second one here','S1','c','model','voice','high')")
            conn.execute("INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,speaker_label,character_context_id,origin) VALUES('s2','e',16,18,'Short','S1','c','model')")
        write_wav(media.episode_dir('p', 'e') / 'audio.wav', 20, [(10.1, 11.8), (12.8, 14.9), (16.1, 17.9)])
        self.client = TestClient(app)

    def tearDown(self):
        db.DATA_DIR, db.DB_PATH, media.DATA_DIR = self.old
        self.tmp.cleanup()

    def test_splits_into_parts_that_keep_the_speaker(self):
        response = self.client.post('/api/transcript-segments/s1/split-pauses', json={})
        self.assertEqual(response.status_code, 200, response.text)
        parts = response.json()
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0]['start_time'], 10)
        self.assertEqual(parts[1]['end_time'], 15)
        self.assertEqual(parts[0]['text'], 'First sentence.')
        self.assertEqual(parts[1]['text'], 'Second one here')
        self.assertTrue(all(part['character_context_id'] == 'c' for part in parts))
        current = {row['id'] for row in self.client.get('/api/episodes/e/transcript').json()}
        self.assertEqual(current, {parts[0]['id'], parts[1]['id'], 's2'})

    def test_a_line_without_pause_answers_422(self):
        self.assertEqual(self.client.post('/api/transcript-segments/s2/split-pauses').status_code, 422)

    def test_confirm_returns_the_new_revisions(self):
        answer = self.client.post('/api/episodes/e/transcript/confirm-speakers', json={'segment_ids': ['s2']}).json()
        self.assertEqual(answer['confirmed'], 1)
        self.assertEqual(answer['lines'][0]['replaces'], 's2')
        self.assertEqual(answer['lines'][0]['line']['speaker_source'], 'manual')


if __name__ == '__main__':
    unittest.main()
