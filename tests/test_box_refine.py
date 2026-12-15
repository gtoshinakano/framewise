"""Review agent: tight boxes from SAM3 masks (scripts/review-agent/box_refine.py) and the framewise_refine_boxes tool,
with ComfyUI and the Framewise API faked."""
import importlib
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts' / 'review-agent'))
box_refine = importlib.import_module('box_refine')


def mask(width, height, *rects):
    """A Mask with the given ``(x1, y1, x2, y2)`` rectangles on (exclusive far edges)."""
    raw = bytearray(width * height)
    for x1, y1, x2, y2 in rects:
        for y in range(y1, y2):
            raw[y * width + x1:y * width + x2] = b'\xff' * (x2 - x1)
    return box_refine.Mask(bytes(raw), width, height)


class MaskTest(unittest.TestCase):
    def test_components_split_and_join(self):
        m = mask(40, 30, (2, 2, 10, 12), (20, 5, 30, 25))
        blobs = m.components()
        self.assertEqual([b['xyxy'] for b in blobs], [[20.0, 5.0, 30.0, 25.0], [2.0, 2.0, 10.0, 12.0]])
        self.assertEqual([b['area'] for b in blobs], [200, 80])
        diagonal = mask(10, 10, (0, 0, 3, 3), (3, 3, 6, 6))  # touching only at a corner: one person
        self.assertEqual(len(diagonal.components()), 1)

    def test_u_shape_merges_into_one_blob(self):
        m = mask(20, 20, (2, 2, 5, 15), (12, 2, 15, 15), (2, 15, 15, 18))  # two arms joined below
        self.assertEqual(len(m.components()), 1)
        self.assertEqual(m.components()[0]['xyxy'], [2.0, 2.0, 15.0, 18.0])

    def test_main_box_keeps_occluded_parts_and_drops_specks(self):
        body, legs, speck = (10, 0, 50, 60), (20, 70, 40, 90), (90, 90, 91, 91)
        m = mask(100, 100, body, legs, speck)
        self.assertEqual(box_refine.main_box(m)['xyxy'], [10.0, 0.0, 50.0, 90.0])
        self.assertEqual(box_refine.main_box(m, within=[0, 0, 55, 65])['xyxy'], [10.0, 0.0, 50.0, 60.0])
        self.assertIsNone(box_refine.main_box(mask(10, 10)))

    def test_point_lookup(self):
        m = mask(10, 10, (2, 2, 5, 5))
        self.assertTrue(m.at(3, 3))
        self.assertFalse(m.at(6, 6))
        self.assertFalse(m.at(-1, 3))


def person(xyxy, score=0.9, m=None):
    return {'xyxy': [float(v) for v in xyxy], 'area': box_refine.area(xyxy), 'score': score, 'mask': m}


class DecideTest(unittest.TestCase):
    SIZE = (1000, 600)

    def test_detector_and_prompt_agree_on_a_box_that_was_too_big(self):
        old = [100, 50, 500, 590]
        result = box_refine.decide(old, [person([180, 80, 400, 560])], {'xyxy': [182, 82, 398, 560]}, size=self.SIZE)
        self.assertEqual(result['confidence'], 'high')
        self.assertEqual(result['xyxy'], [180.0, 80.0, 400.0, 560.0])

    def test_instance_of_another_box_is_not_taken(self):
        # cut 9: the right-hand person's mask reaches into the left box, but belongs to the right box
        boxes = [[271, 289, 322, 386], [308, 271, 350, 395]]
        right = person([296, 284, 349, 392])
        owners = box_refine.owners([right], boxes)
        self.assertEqual(owners, [1])
        result = box_refine.decide(boxes[0], [right], {'xyxy': [275, 292, 326, 386]}, owner_of=owners, index=0, size=(640, 480))
        self.assertEqual(result['confidence'], 'medium')
        self.assertEqual(result['xyxy'], [275, 292, 326, 386])

    def test_prompt_inside_instance_takes_the_fuller_person(self):
        result = box_refine.decide([100, 100, 200, 200], [person([90, 80, 210, 400])], {'xyxy': [100, 100, 200, 200]}, size=self.SIZE)
        self.assertEqual(result['confidence'], 'high')
        self.assertEqual(result['xyxy'], [90.0, 80.0, 210.0, 400.0])

    def test_child_in_front_of_an_adult_is_not_swallowed(self):
        # the child's box lies inside the adult's box, but the child's pixels are not the adult's (occlusion)
        adult = mask(100, 100, (10, 0, 90, 40), (10, 40, 30, 100), (70, 40, 90, 100))
        child = mask(100, 100, (30, 40, 70, 100))
        result = box_refine.decide([28, 38, 72, 100], [person([10, 0, 90, 100], m=adult)],
                                   {'xyxy': [30.0, 40.0, 70.0, 100.0], 'mask': child}, size=(100, 100))
        self.assertEqual(result['xyxy'], [30.0, 40.0, 70.0, 100.0])
        self.assertNotEqual(result['confidence'], 'high')

    def test_box_too_small_takes_the_whole_person_when_the_pixels_agree(self):
        whole = mask(100, 100, (20, 0, 60, 100))
        upper = mask(100, 100, (20, 0, 60, 40))
        result = box_refine.decide([20, 0, 60, 40], [person([20, 0, 60, 100], m=whole)], {'xyxy': [20.0, 0.0, 60.0, 40.0], 'mask': upper},
                                   size=(100, 100))
        self.assertEqual((result['confidence'], result['xyxy']), ('high', [20.0, 0.0, 60.0, 100.0]))

    def test_disagreement_is_low_with_the_other_reading(self):
        result = box_refine.decide([100, 100, 300, 400], [person([100, 100, 190, 400])], {'xyxy': [200, 100, 300, 400]}, size=self.SIZE)
        self.assertEqual(result['confidence'], 'low')
        self.assertEqual(len(result['alternatives']), 1)

    def test_two_people_in_one_box(self):
        result = box_refine.decide([100, 100, 400, 500], [person([110, 120, 240, 490]), person([260, 110, 390, 495])], None, size=self.SIZE)
        self.assertEqual(len(result['people_inside']), 2)
        self.assertTrue(any('Split' in w for w in result['warnings']))

    def test_point_takes_the_person_whose_mask_holds_it(self):
        left = mask(100, 100, (10, 10, 40, 90))
        right = mask(100, 100, (35, 10, 80, 90), (20, 40, 36, 45))  # an arm reaching across the left person's box
        instances = [person([10, 10, 40, 90], m=left), person([20, 10, 80, 90], m=right)]
        result = box_refine.decide(None, instances, None, point=(15, 60))
        self.assertEqual(result['xyxy'], [10.0, 10.0, 40.0, 90.0])

    def test_one_reading_that_lost_the_frame_edge_is_low(self):
        # cut 154: a boy seen from behind, cut by the bottom of the frame; SAM's only reading is his hair
        result = box_refine.decide([0, 1, 430, 590], [], {'xyxy': [0, 0, 359, 398]}, size=self.SIZE)
        self.assertEqual(result['confidence'], 'low')
        self.assertIn('bottom', result['warnings'][0])
        # the same fit with both readings agreeing stays high: the person really ends there
        agreed = box_refine.decide([0, 1, 430, 590], [person([0, 0, 359, 398])], {'xyxy': [0, 0, 359, 398]}, size=self.SIZE)
        self.assertEqual(agreed['confidence'], 'high')

    def test_nothing_found(self):
        result = box_refine.decide([0, 0, 10, 10], [], None)
        self.assertIsNone(result['xyxy'])
        self.assertEqual(result['confidence'], 'none')

    def test_finish_pads_clamps_and_scales(self):
        self.assertEqual(box_refine.finish([0, 10, 100, 110], pad=0.02, size=(200, 112), scale=2.0), [0.0, 16.0, 204.0, 224.0])
        self.assertEqual(box_refine.finish([10, 10, 20, 20], pad=0, size=(100, 100), scale=1.25), [12.5, 12.5, 25.0, 25.0])
        self.assertEqual(box_refine.at_edges([0, 5, 50, 100], (100, 100)), ['left', 'bottom'])


class ToolTest(unittest.TestCase):
    """framewise_refine_boxes against a fake frame: picture 500x300 for a packet of 1000x600 (scale 2)."""

    @classmethod
    def setUpClass(cls):
        cls.mcp = importlib.import_module('framewise_review_mcp')

    def run_tool(self, args, frame_boxes, segment, packet=None):
        mcp = self.mcp
        packet = packet or {'boxes': [{'box': box['name'], 'set_by_person': box.get('set_by_person', False)} for box in frame_boxes]}
        with mock.patch.object(mcp, 'cut_id', return_value='cut-1'), \
                mock.patch.object(mcp, '_frame_and_boxes', return_value=(b'jpeg', frame_boxes, [1000, 600], packet)), \
                mock.patch.object(mcp.comfy_tools, 'image_size', return_value=(500, 300)), \
                mock.patch.object(mcp.comfy_tools, 'segment', side_effect=segment) as seg, \
                mock.patch.object(mcp, 'tool_apply', return_value={'applied': ['d1']}) as apply:
            return mcp.tool_refine_boxes(args), seg, apply

    def test_too_big_box_gets_a_resize_action_in_packet_pixels(self):
        boxes = [{'name': 'B1', 'xyxy': [100.0, 50.0, 700.0, 600.0]}]
        person_mask = mask(500, 300, (100, 40, 250, 300))

        def segment(jpeg, prompts, **kw):
            self.assertEqual(len(prompts), 1)
            return {'size': [500, 300], 'instances': [{'xyxy': [100.0, 40.0, 250.0, 300.0], 'score': 0.9, 'mask': person_mask}],
                    'boxes': [person_mask], 'point': None, 'seconds': 1.0}
        report, _seg, apply = self.run_tool({'cut': 3, 'pad': 0}, boxes, segment)
        item = report['boxes'][0]
        self.assertEqual(item['confidence'], 'high')
        self.assertEqual(item['xyxy'], [200.0, 80.0, 500.0, 600.0])
        self.assertEqual(item['action'], {'do': 'resize', 'box': 'B1', 'xyxy': [200.0, 80.0, 500.0, 600.0], 'why': "fitted to the person's SAM3 mask"})
        apply.assert_not_called()

    def test_apply_sends_target_frame_moves_and_skips_fitting_and_person_set_boxes(self):
        boxes = [{'name': 'colour 1', 'xyxy': [100.0, 50.0, 700.0, 600.0]}, {'name': 'colour 2', 'xyxy': [800.0, 100.0, 1000.0, 600.0]}]
        one = mask(500, 300, (100, 40, 250, 300))
        two = mask(500, 300, (400, 50, 500, 300))

        def segment(jpeg, prompts, **kw):
            return {'size': [500, 300], 'instances': [{'xyxy': [100.0, 40.0, 250.0, 300.0], 'score': 0.9, 'mask': one},
                                                      {'xyxy': [400.0, 50.0, 500.0, 300.0], 'score': 0.9, 'mask': two}],
                    'boxes': [one, two], 'point': None, 'seconds': 1.0}
        packet = {'frames': [{'frame': 'F2', 'boxes': []}]}
        report, _seg, apply = self.run_tool({'cut': 3, 'frame': 'f2', 'apply': True, 'pad': 0}, boxes, segment, packet)
        self.assertTrue(report['boxes'][1]['already_fits'])
        self.assertNotIn('action', report['boxes'][1])
        sent = apply.call_args[0][0]
        self.assertEqual(sent['surface'], 'targets')
        self.assertEqual(sent['actions'], [{'do': 'move_box', 'frame': 'F2', 'colour': 1, 'xyxy': [200.0, 80.0, 500.0, 600.0],
                                            'why': "fitted to the person's SAM3 mask"}])

    def test_point_for_a_new_person_and_person_set_boxes(self):
        boxes = [{'name': 'B1', 'xyxy': [0.0, 0.0, 200.0, 600.0], 'set_by_person': True}]
        new = mask(500, 300, (300, 100, 400, 300))
        old = mask(500, 300, (10, 0, 90, 300))

        def segment(jpeg, prompts, positive=None, negative=None, **kw):
            self.assertEqual(prompts, [])
            self.assertEqual(positive, [[350.0, 200.0]])  # packet [700, 400] → picture
            return {'size': [500, 300], 'instances': [{'xyxy': [10.0, 0.0, 90.0, 300.0], 'score': 0.9, 'mask': old},
                                                      {'xyxy': [300.0, 100.0, 400.0, 300.0], 'score': 0.8, 'mask': new}],
                    'boxes': [], 'point': new, 'seconds': 1.0}
        report, _seg, _apply = self.run_tool({'cut': 3, 'point': [700, 400], 'pad': 0}, boxes, segment)
        item = report['boxes'][0]
        self.assertEqual(item['box'], 'new')
        self.assertEqual(item['action']['do'], 'add')
        self.assertEqual(item['xyxy'], [600.0, 200.0, 800.0, 600.0])

    def test_bad_arguments(self):
        with self.assertRaises(self.mcp.ToolError):
            self.run_tool({'cut': 3, 'box': 'B9'}, [{'name': 'B1', 'xyxy': [0.0, 0.0, 10.0, 10.0]}], lambda *a, **k: None)
        with self.assertRaises(self.mcp.ToolError):
            self.run_tool({'cut': 3, 'xyxy': [5, 5, 1, 1]}, [], lambda *a, **k: None)

    def test_registered_with_a_schema(self):
        tools = {tool['name']: tool for tool in self.mcp.tool_list()}
        self.assertIn('framewise_refine_boxes', tools)
        self.assertEqual(tools['framewise_refine_boxes']['inputSchema']['required'], ['cut'])
        self.assertIn('episode', tools['framewise_refine_boxes']['inputSchema']['properties'])


if __name__ == '__main__':
    unittest.main()
