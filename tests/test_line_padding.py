import unittest

import numpy as np

from app import line_padding as lp


def env(seconds, voiced):
    """An envelope of ``seconds`` with voice (-20 dB) in the given (start, end) spans, silence (-90 dB) elsewhere."""
    out = np.full(int(round(seconds / lp.FRAME)), -90.0)
    for a, b in voiced:
        out[int(round(a / lp.FRAME)):int(round(b / lp.FRAME))] = -20.0
    return out


def line(i, a, b):
    return {'id': i, 'start_time': a, 'end_time': b}


class PlanTest(unittest.TestCase):
    def test_wraps_the_voice_with_padding(self):
        changes, silent = lp.plan([line('a', 1.2, 2.0)], env(5, [(1.1, 2.3)]), 0.0)
        start, end = changes['a'][:2]
        self.assertAlmostEqual(start, 1.1 - lp.PAD_BEFORE, places=2)
        self.assertAlmostEqual(end, 2.3 + lp.PAD_AFTER, places=2)
        self.assertEqual(silent, [])

    def test_tightens_silence_around_the_voice(self):
        changes, _ = lp.plan([line('a', 0.5, 3.0)], env(5, [(1.0, 2.0)]), 0.0)
        self.assertAlmostEqual(changes['a'][0], 1.0 - lp.PAD_BEFORE, places=2)
        self.assertAlmostEqual(changes['a'][1], 2.0 + lp.PAD_AFTER, places=2)

    def test_neighbours_share_the_silence(self):
        lines = [line('a', 1.0, 2.0), line('b', 2.06, 3.0)]
        changes, _ = lp.plan(lines, env(5, [(1.0, 2.0), (2.06, 3.0)]), 0.0)
        a_end = changes.get('a', (1.0, 2.0))[1]
        b_start = changes.get('b', (2.06, 3.0))[0]
        self.assertLessEqual(a_end, b_start + 1e-6)

    def test_person_lines_bound_and_stay(self):
        lines = [line('a', 1.0, 2.0), line('p', 2.05, 3.0)]
        changes, _ = lp.plan(lines, env(5, [(1.0, 2.0), (2.05, 3.0)]), 0.0, editable=lambda l: l['id'] != 'p')
        self.assertNotIn('p', changes)
        self.assertLessEqual(changes.get('a', (0, 2.0))[1], 2.05)

    def test_no_voice_is_left_alone(self):
        changes, silent = lp.plan([line('a', 1.0, 2.0)], env(5, []), 0.0)
        self.assertEqual(changes, {})
        self.assertEqual(silent, ['a'])

    def test_reach_limits_how_far_an_edge_follows_the_voice(self):
        changes, _ = lp.plan([line('a', 2.0, 3.0)], env(10, [(0.0, 3.0)]), 0.0)
        self.assertGreaterEqual(changes['a'][0], 2.0 - lp.REACH - lp.PAD_BEFORE - 0.02)

    def test_fragments_and_tangled_lines_stay(self):
        lines = [line('a', 1.0, 1.01), line('b', 1.0, 1.08), line('c', 3.0, 3.1)]
        changes, _ = lp.plan(lines, env(5, [(0.5, 1.6), (2.9, 3.4)]), 0.0)
        self.assertEqual(changes, {})


if __name__ == '__main__':
    unittest.main()
