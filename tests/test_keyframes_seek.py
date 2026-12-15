"""The keyframe selection's decode starts near the first wanted cut and still reports the whole file's ordinals."""
import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import keyframes


class SeekedDecodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / 'clip.mp4'
        # 30 s at 29.97 fps with B-frames and a keyframe about every 2 s; every frame differs (the counter is drawn in the picture).
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=30000/1001:duration=30', '-c:v', 'libx264',
                        '-g', '60', '-bf', '2', '-pix_fmt', 'yuv420p', str(cls.path)], check=True)
        cls.full = {o: (ts, hashlib.md5(f.tobytes()).hexdigest()) for o, ts, f in keyframes.decoded(cls.path, 96, 64, 64)}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def seeked(self, start, count=40):
        out = []
        for o, ts, f in keyframes.decoded(self.path, 96, 64, 64, start):
            out.append((o, ts, hashlib.md5(f.tobytes()).hexdigest()))
            if len(out) >= count:
                break
        return out

    def test_a_seeked_decode_gives_the_same_ordinals_times_and_pixels_as_the_full_one(self):
        self.assertGreater(len(self.full), 800)
        for start in (8.0, 12.34, 20.0, 29.0):
            frames = self.seeked(start)
            self.assertGreater(frames[0][0], 0, 'the decode really started later')
            self.assertLessEqual(frames[0][1], start)
            for ordinal, ts, digest in frames:
                self.assertEqual(self.full[ordinal], (ts, digest), (start, ordinal))
            self.assertEqual([f[0] for f in frames], list(range(frames[0][0], frames[0][0] + len(frames))))

    def test_an_early_start_or_no_start_decodes_from_the_first_frame(self):
        self.assertEqual(self.seeked(None)[0][0], 0)
        self.assertEqual(self.seeked(3.0)[0][0], 0)

    def test_the_whole_run_to_the_end_matches(self):
        frames = list(keyframes.decoded(self.path, 96, 64, 64, 25.0))
        self.assertEqual(frames[-1][0], len(self.full) - 1)
        self.assertEqual(len(frames) + frames[0][0], len(self.full))

    def test_a_timeline_that_has_no_frame_where_the_decoder_started_decodes_from_the_start(self):
        real = keyframes.frame_times(self.path)
        with patch.object(keyframes, 'frame_times', return_value=[t + 0.01 for t in real]):
            frames = list(keyframes.decoded(self.path, 96, 64, 64, 20.0))
        self.assertEqual(frames[0][0], 0)
        self.assertEqual(len(frames), len(self.full))
        for ordinal, ts, f in frames[:5]:
            self.assertEqual(self.full[ordinal], (ts, hashlib.md5(f.tobytes()).hexdigest()))

    def test_a_probe_that_fails_decodes_from_the_start(self):
        with patch.object(keyframes, 'frame_times', side_effect=subprocess.CalledProcessError(1, 'ffprobe')):
            self.assertIsNone(keyframes.seek_base(self.path, 20.0))
            self.assertEqual(self.seeked(20.0, 3)[0][0], 0)


if __name__ == '__main__':
    unittest.main()
