"""The second ear (second_ear.py, EP5_FIXES B3): Whisper re-hears automatic lines; the lines stage reads the hearings."""
import json
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from app import db, job_kinds, media, review_agent_batch, line_reading, review_agent_lines, second_ear, vocal_track, worker


def write_wav(path, seconds, rate=16000):
    t = np.arange(int(seconds * rate)) / rate
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype('<i2').tobytes())


class SecondEarTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = db.DATA_DIR, db.DB_PATH, media.DATA_DIR
        db.DATA_DIR = media.DATA_DIR = Path(self.tmp.name)
        db.DB_PATH = db.DATA_DIR / 'db.sqlite'
        db.init_db()
        with db.connect() as conn:
            conn.execute("INSERT INTO projects(id,title) VALUES('p','Project')")
            conn.execute("""INSERT INTO episodes(id,project_id,title,original_filename,original_ext,duration,has_audio,settings_json)
                VALUES('e','p','Episode','x.wav','.wav',10,1,'{}')""")
            conn.execute("INSERT INTO cuts(id,episode_id,cut_index,start_time,end_time) VALUES ('c1','e',0,0,10)")
            conn.execute("""INSERT INTO transcript_segments(id,episode_id,start_time,end_time,text,origin) VALUES
                ('t1','e',1,2,'おはようございます','model'),('t2','e',3,4,'さようなら','model'),('t3','e',5,6,'はい','manual_edit')""")
        directory = media.episode_dir('p', 'e')
        write_wav(directory / 'audio.wav', 10)
        write_wav(directory / 'vocals.wav', 10)
        (directory / vocal_track.SIDECAR).write_text(json.dumps({'audio': vocal_track._identity(directory / 'audio.wav'), 'created': 1}))
        model_dir = Path(self.tmp.name) / 'whisper'
        model_dir.mkdir()
        (model_dir / 'model.safetensors').write_bytes(b'x')
        self.patches = [mock.patch.object(second_ear, 'MODEL_DIR', model_dir), mock.patch.object(second_ear, 'load_model', lambda device: 'model'),
                        mock.patch.dict('os.environ', {'WHISPER_DEVICE': 'cpu'})]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        db.DATA_DIR, db.DB_PATH, media.DATA_DIR = self.old
        self.tmp.cleanup()

    def run_job(self, heard):
        with db.connect() as conn:
            job_id = worker.insert_job(conn, 'e', 'second_ear', {})
            conn.execute("UPDATE jobs SET status='running',lease_owner='o',lease_until=? WHERE id=?", (time.time() + 600, job_id))
        calls = []

        def hear(model, clips, language):
            calls.append((len(clips), language))
            return [heard.pop(0) for _ in clips]
        with mock.patch.object(second_ear, 'hear', hear), mock.patch.object(line_reading, 'voice_without_line', lambda *a, **k: []):
            second_ear.process(job_id, 'o')
        return db.one('SELECT * FROM jobs WHERE id=?', (job_id,)), calls

    def test_the_kind_is_aux_work_and_marks_nothing(self):
        kind = job_kinds.KINDS['second_ear']
        self.assertIn('second_ear', job_kinds.pipelines_for('aux'))
        self.assertEqual(kind.resources, frozenset({'aux_gpu'}))
        self.assertFalse(kind.affects_episode)

    def test_hears_automatic_lines_once_per_text_and_flags_other_words(self):
        job, calls = self.run_job(['おはようございます', 'またね'])
        self.assertEqual(job['status'], 'done', job['error'])
        self.assertEqual(calls, [(2, 'ja')])  # the person's line is never heard
        with db.connect() as conn:
            self.assertEqual(second_ear.hearing(conn, {'id': 't1', 'text': 'おはようございます'})['same_words'], 1.0)
            self.assertLess(second_ear.hearing(conn, {'id': 't2', 'text': 'さようなら'})['same_words'], second_ear.DIFFERS)
            items = list(review_agent_batch.items(conn, 'e', 'lines'))
        self.assertEqual(len(items), 1)
        flagged = {entry['line']: entry['flags'] for entry in items[0]['flagged']}
        self.assertIn('heard_other_words', flagged['L2'])
        self.assertEqual([line.get('heard') for line in items[0]['lines'] if line['line'] == 'L2'], ['またね'])
        again, calls = self.run_job([])
        self.assertEqual((again['status'], calls), ('done', []))  # nothing new to hear
        with db.connect() as conn:
            conn.execute("UPDATE transcript_segments SET text='さよなら' WHERE id='t2'")
        _, calls = self.run_job(['さよなら'])
        self.assertEqual(calls, [(1, 'ja')])  # only the edited line

    def test_no_voice_track_skips(self):
        (media.episode_dir('p', 'e') / 'vocals.wav').unlink()
        job, calls = self.run_job([])
        self.assertEqual((job['status'], calls), ('done', []))
        self.assertIn('voice track', job['stage'])


if __name__ == '__main__':
    unittest.main()


class UnreliableTest(unittest.TestCase):
    """Whisper's stock phrases and loops are not readings of the voice (Ep 6 cuts 2-5)."""

    def test_stock_phrases_loops_and_overlong_text(self):
        self.assertEqual(second_ear.unreliable('ご視聴ありがとうございました', 2.0), 'stock_phrase')
        self.assertEqual(second_ear.unreliable('おい' * 200, 1.0), 'loop')
        self.assertEqual(second_ear.unreliable('お姫様、舞踏会の時間です。' * 3, 1.0), 'too_long')
        self.assertIsNone(second_ear.unreliable('お姫様、舞踏会の時間です。', 2.2))
        self.assertIsNone(second_ear.unreliable('', 1.0))
