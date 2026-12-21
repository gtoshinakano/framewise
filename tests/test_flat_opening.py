"""Flat opening frames are skipped for the opening picture and identified for sequence direction."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from app import db, media, sequence_timeline, worker


class FlatOpeningTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = db.DATA_DIR, db.DB_PATH, media.DATA_DIR
        db.DATA_DIR = media.DATA_DIR = Path(self.tmp.name)
        db.DB_PATH = Path(self.tmp.name) / 'app.sqlite3'
        db.init_db()
        with db.connect() as conn:
            conn.execute("INSERT INTO projects(id,title,synopsis) VALUES ('p','Film','')")
            conn.execute("INSERT INTO episodes(id,project_id,title,original_filename,original_ext,status,settings_json) VALUES "
                         "('e','p','Episode','source.mp4','.mp4','ready',?)", (json.dumps({}),))
            conn.execute("INSERT INTO cuts(id,episode_id,cut_index,start_time,end_time) VALUES ('c1','e',0,0,2)")
        (media.episode_dir('p', 'e') / 'proxy.mp4').touch()

    def tearDown(self):
        db.DATA_DIR, db.DB_PATH, media.DATA_DIR = self.old
        self.tmp.cleanup()

    def test_flat_frame_classifies_white_black_gray_and_noisy_images(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            images = {'white': 'flash', 'black': 'fade', 'gray': 'flat'}
            for name, expected in images.items():
                path = folder / f'{name}.jpg'
                Image.new('RGB', (32, 32), {'white': 'white', 'black': 'black', 'gray': 'gray'}[name]).save(path)
                self.assertEqual(media.flat_frame(path), expected)
            noisy = folder / 'noisy.jpg'
            Image.effect_noise((64, 64), 64).save(noisy)
            self.assertIsNone(media.flat_frame(noisy))

    def test_timeline_carries_opening_only_for_a_marked_cut(self):
        cut = {'id': 'c1', 'cut_index': 14, 'start_time': 0.0, 'end_time': 2.0,
               'first_frame_time': 1 / 24, 'opening': 'flash'}
        timeline = sequence_timeline.build([cut], [], [])
        shot = sequence_timeline.expand(sequence_timeline.decide(timeline), timeline)[0]
        self.assertEqual(shot['frame']['time'], 1 / 24)
        self.assertEqual(shot['frame']['opening'], 'flash')

        del cut['opening']
        timeline = sequence_timeline.build([cut], [], [])
        shot = sequence_timeline.expand(sequence_timeline.decide(timeline), timeline)[0]
        self.assertNotIn('opening', shot['frame'])

    def test_rebuild_moves_a_flash_to_the_first_real_frame(self):
        worker.enqueue('e', 'cutframes', {'cut_ids': ['c1']})

        def extract(_proxy, target, timestamp, *_args, **_kwargs):
            if timestamp < 1 / 24:
                Image.new('RGB', (32, 32), 'white').save(target)
            else:
                Image.effect_noise((64, 64), 64).save(target)
            return timestamp

        with patch.object(media, 'extract_cut_frame', side_effect=extract):
            while claimed := worker.claim_job(('cutframes',)):
                worker.process(*claimed)

        cut = db.one('SELECT first_frame_time,opening FROM cuts WHERE id=?', ('c1',))
        self.assertEqual(cut['opening'], 'flash')
        self.assertAlmostEqual(cut['first_frame_time'], 1 / 24)

    def test_rebuild_keeps_the_original_time_when_every_frame_is_flat(self):
        worker.enqueue('e', 'cutframes', {'cut_ids': ['c1']})

        def extract(_proxy, target, timestamp, *_args, **_kwargs):
            Image.new('RGB', (32, 32), 'white').save(target)
            return timestamp

        with patch.object(media, 'extract_cut_frame', side_effect=extract):
            while claimed := worker.claim_job(('cutframes',)):
                worker.process(*claimed)

        original, _ = media.cut_frame_times(0, 2)
        cut = db.one('SELECT first_frame_time,opening FROM cuts WHERE id=?', ('c1',))
        self.assertEqual(cut['opening'], 'flash')
        self.assertAlmostEqual(cut['first_frame_time'], original)

    def test_flat_frame_of_an_unreadable_file_is_none(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            broken = folder / 'broken.jpg'
            broken.write_bytes(b'not a jpeg')
            self.assertIsNone(media.flat_frame(broken))
            self.assertIsNone(media.flat_frame(folder / 'missing.jpg'))


if __name__ == '__main__':
    unittest.main()
