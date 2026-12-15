"""The keyframe frame scoring in torch (the aux worker's RTX) gives the numpy scores, so the selection does not change."""
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:  # the API image has no torch: the scoring stays on numpy there
    torch = None

from app import keyframes


@unittest.skipIf(torch is None, 'torch is not installed')
class TorchScoringTest(unittest.TestCase):
    def frames(self, height=480, width=640, count=12, seed=3):
        rng = np.random.default_rng(seed)
        base = rng.integers(0, 255, (height, width), dtype=np.uint8)
        out = []
        for i in range(count):
            frame = base.copy()
            frame[(i * 17) % height:(i * 17) % height + 60, (i * 31) % width:(i * 31) % width + 90] = 255 - frame[0, 0]
            out.append(frame)
        return out

    def mask(self, shape, top=.8):
        mask = np.ones(shape, dtype=bool)
        mask[int(top * shape[0]):, :] = False
        return mask

    def test_scores_match_numpy_for_odd_sizes_grids_and_normalizations(self):
        for shape, grid, norm in (((480, 640), 4, 12.), ((101, 133), 4, 12.), ((250, 333), 7, 255.), ((64, 64), 1, 12.)):
            frames = self.frames(*shape, count=5)
            mask = self.mask(shape)
            c = keyframes.config({'grid': grid, 'normalization': norm})
            for a, b in zip(frames, frames[1:]):
                cpu = keyframes.compare_cpu(a, b, mask, c)
                gpu = keyframes.compare_torch(a, b, mask, c, torch, torch.device('cpu'))
                for x, y in zip(cpu, gpu):
                    self.assertAlmostEqual(x, y, places=5, msg=f'{shape} grid {grid}')

    def select(self, frames):
        shot = keyframes.Shot({'id': 'c', 'start_time': 0., 'end_time': len(frames) / 10}, {}, {'top': .8, 'bottom': 1., 'source': 'fallback'})
        for i, frame in enumerate(frames):
            shot.add(i, i / 10, frame)
        return shot.finish()

    def test_the_selected_frames_are_the_same_on_either_device(self):
        a = np.zeros((120, 160), dtype=np.uint8)
        b = a.copy(); b[20:60, 30:90] = 255
        c = a.copy(); c[70:110, 100:150] = 200
        frames = [a, a, b, b, b, a, c, c, a, a]
        with patch.object(keyframes, '_GPU', False):
            expected = self.select(frames)
        with patch.object(keyframes, '_GPU', (torch, torch.device('cpu'))):
            got = self.select(frames)
        self.assertEqual([f['frame_index'] for f in got['selected_frames']], [f['frame_index'] for f in expected['selected_frames']])
        self.assertEqual([f['reason'] for f in got['selected_frames']], [f['reason'] for f in expected['selected_frames']])
        self.assertAlmostEqual(got['shot_change_score'], expected['shot_change_score'], places=4)
        self.assertEqual(got['detected_events'], expected['detected_events'])

    def test_a_failing_device_drops_back_to_numpy_once(self):
        a = np.zeros((40, 40), dtype=np.uint8); b = a.copy(); b[10:20, 10:20] = 255
        mask = np.ones((40, 40), dtype=bool)
        c = keyframes.config({})
        with patch.object(keyframes, '_GPU', (torch, torch.device('cpu'))), \
                patch.object(keyframes, 'compare_torch', side_effect=RuntimeError('CUDA error')):
            first = keyframes.compare(a, b, mask, c)
            self.assertIs(keyframes._GPU, False)
        self.assertEqual(first, keyframes.compare_cpu(a, b, mask, c))

    def test_the_device_is_the_cpu_unless_asked_for(self):
        with patch.object(keyframes, '_GPU', None), patch.dict('os.environ', {'KEYFRAME_DEVICE': 'cpu'}):
            self.assertIsNone(keyframes.gpu())
        with patch.object(keyframes, '_GPU', None), patch.dict('os.environ', {'KEYFRAME_DEVICE': 'cuda'}), \
                patch('torch.cuda.is_available', return_value=False):
            self.assertIsNone(keyframes.gpu())


if __name__ == '__main__':
    unittest.main()
