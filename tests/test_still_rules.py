"""The opening still of a shot: no clothes for characters with a sheet, only people the frame shows, and a clear gaze."""
import copy
import json
import unittest
from unittest.mock import patch

import tests.test_sequence_pipeline as pipeline_tests
import tests.test_sequence_prompt as prompt_tests
from app import pose_detail, sequence_direction as direction, sequence_evidence as evidence, sequence_pipeline, still_vocabulary
from app.assistant import images

MAI = {'ref': 'B1', 'character_context_id': 'mai', 'name': 'Mai Sakurajima', 'box': [10, 100, 300, 900]}
SAKUTA = {'ref': 'B2', 'character_context_id': 'sakuta', 'name': 'Sakuta Azusagawa', 'box': [600, 100, 900, 900]}
FIRST = {'strategy': 'cut_first_frame', 'cut_id': 'c1', 'time': 0.0}


def person(name, **fields):
    return {'character': name, 'character_context_id': name.lower(), 'appearance': 'long dark hair', 'position': 'screen-left', 'pose': 'standing',
            'expression': 'calm', 'gaze': 'at Sakuta', **fields}


def validate(still=None, roster=prompt_tests.ROSTER, hidden=(), generated=True):
    content = prompt_tests.answer()
    content['still'] = {**content['still'], 'placement': 'Mai stands in the foreground screen-left, looking toward screen-right at Sakuta; Sakuta stands in the background screen-right, looking at Mai.',
                        'subjects': 'Mai Sakurajima with a calm face; Sakuta Azusagawa with a faint smile.', **(still or {})}
    return direction.validate_shot(content, prompt_tests.shot(), prompt_tests.BIBLE, roster, prompt_tests.SCENARIO, prompt_tests.DIALOGUE, generated=generated, hidden=hidden)


class StillValidatorTest(unittest.TestCase):
    def test_a_character_with_a_sheet_is_never_dressed_in_the_still(self):
        validate()
        roster = [{**prompt_tests.ROSTER[0], 'outfit_names': ['Pink Office Blouse']}, prompt_tests.ROSTER[1]]
        with self.assertRaisesRegex(ValueError, 'still.subjects names an outfit of Mai Sakurajima'):
            validate({'subjects': 'Mai Sakurajima, calm, wearing Pink Office Blouse.'}, roster)
        for subjects in ('Mai Sakurajima, calm, wearing a white collared shirt.', 'Mai: calm. Outfit: school blazer.', 'Sakuta wears his white shirt.'):
            with self.subTest(subjects=subjects), self.assertRaisesRegex(ValueError, 'the character sheet carries them'):
                validate({'subjects': subjects})
        # A person without a sheet keeps a short clothes phrase; something held is a prop.
        validate({'subjects': 'Mai Sakurajima holds a silver phone to her ear. The station attendant wears a navy cap.'})
        validate({'subjects': 'Mai Sakurajima, calm, wearing a white collared shirt.'}, generated=False)  # a hand edit is not held to it
        card = [*prompt_tests.ROSTER, {'name': 'Unregistered 1', 'character_context_id': 'u1', 'unregistered': True}]
        validate({'subjects': 'Unregistered 1 wears a grey hoodie.'}, card)

    def test_nobody_looks_into_the_camera_outside_a_point_of_view_shot(self):
        for placement in ('Mai stands in the foreground screen-left, eyes looking directly into the camera.', 'Mai in the foreground, centre, gazing at the viewer.',
                          'Mai in the foreground, centre, staring straight into the lens.', 'Mai in the foreground, centre, eyes looking slightly upward toward the camera.'):
            with self.subTest(placement=placement), self.assertRaisesRegex(ValueError, 'looks into the camera'):
                validate({'placement': placement})
        validate({'placement': 'Mai stands in the foreground, centre, torso facing the camera, eyes just past the camera at Sakuta, off screen.'})
        validate({'placement': 'Mai stands in the foreground, centre, eyes toward screen-left, body leaning toward the camera.'})
        validate({'placement': 'Mai stands in the foreground, centre, eyes looking directly into the camera.', 'shot': "Point-of-view medium close-up from Sakuta's eyes."})

    def test_a_person_the_opening_frame_does_not_show_stays_out_of_the_still(self):
        hidden = ['Sakuta Azusagawa']
        with self.assertRaisesRegex(ValueError, 'still describes Sakuta Azusagawa, who cannot be recognized'):
            validate({'placement': 'Mai stands in the foreground screen-left. Sakuta stands in the background screen-right, head lowered.'}, hidden=hidden)
        # Looking at the hidden person, or saying they are out of the picture, does not describe them.
        validate({'placement': 'Mai stands in the foreground screen-left, looking toward screen-right at Sakuta.', 'subjects': 'Mai Sakurajima with a calm face. Sakuta is off screen.'}, hidden=hidden)
        validate({'placement': 'Mai stands in the foreground screen-left. Sakuta stands in the background screen-right.'}, hidden=hidden, generated=False)

    def test_the_rules_are_in_the_shot_prompt_and_the_vocabulary_never_offers_the_camera_as_a_target(self):
        for rule in ('CLOTHES IN THE STILL', 'WHO IS IN THE STILL', 'GAZE IN THE STILL', pose_detail.GAZE_RULE, 'in_opening_frame: not recognizable'):
            self.assertIn(rule, direction.SHOT_SYSTEM)
        self.assertNotIn('the outfit only as a very short reference', direction.SHOT_SYSTEM)
        block = still_vocabulary.still_block()
        if block:
            self.assertNotIn('directly into the camera', block)
            self.assertNotIn('- eyes.gaze_target: the camera;', block)
            self.assertIn('another character', block)
        self.assertNotIn('only picture you see', direction.REFERENCE_PICTURE_NOTE)


class OpeningVisibilityTest(unittest.TestCase):
    def results(self, *people, keyframes=None):
        found = {'initial_frame': {'content': {'composition': 'MS', 'visible_characters': list(people)}}}
        if keyframes:
            found['keyframe_analysis'] = {'content': {'frames': [{'label': 'F1', 't': 0.0, 'characters': keyframes}]}}
        return found

    def test_the_three_signals_mark_a_person_not_recognizable_on_the_cuts_first_frame_only(self):
        readable = pose_detail.resolve({'body_pose': 'standing', 'body_yaw': 0, 'head_yaw': 30, 'head_pitch': 0, 'eye_gaze': 'right', 'gaze_target': 'B2', 'gaze_object': ''}, MAI, [MAI, SAKUTA])
        blank = pose_detail.resolve({'body_pose': 'unclear', 'body_yaw': None, 'head_yaw': None, 'head_pitch': None, 'eye_gaze': 'unclear', 'gaze_target': 'unclear', 'gaze_object': ''}, SAKUTA, [MAI, SAKUTA])
        mai = person('Mai Sakurajima', pose_detail=readable)
        cases = {
            'keyframe': (self.results(mai, person('Sakuta Azusagawa'), keyframes=[{'name': 'Sakuta Azusagawa', 'state': 'Not visible.'}, {'name': 'Mai Sakurajima', 'state': 'standing'}]), 'keyframe'),
            'text': (self.results(mai, {'character': 'Sakuta Azusagawa', 'appearance': 'not visible', 'position': '', 'pose': 'Not visible', 'expression': 'unclear', 'gaze': ''}), 'saw nothing'),
            'skipped': (self.results(mai, {'character': 'Sakuta Azusagawa', 'pose_detail': {'status': 'missing'}}), 'saw nothing'),
            'pose': (self.results(mai, person('Sakuta Azusagawa', pose_detail=blank)), 'pose reading'),
        }
        for name, (results, why) in cases.items():
            with self.subTest(name):
                found = evidence.opening_visibility(results, {'frame': FIRST})
                self.assertEqual(list(found), ['Sakuta Azusagawa'])
                self.assertIn(why, found['Sakuta Azusagawa'])
                self.assertEqual(evidence.opening_visibility(results, {'frame': {**FIRST, 'strategy': 'frame_at_time'}}), {})  # a later moment: the picture decides
        # A missing pose block alone says nothing: the frame model may simply have failed on it.
        self.assertEqual(evidence.opening_visibility(self.results(mai, person('Sakuta Azusagawa', pose_detail={'status': 'missing'})), {'frame': FIRST}), {})

    def test_the_still_view_drops_a_hidden_person_and_applies_the_gaze_rule(self):
        camera = {'state': 'standing', 'eyes': 'directly into the camera', 'looking_at': 'the camera'}
        frame = {'visible_characters': [person('Mai Sakurajima', pose_detail=camera), person('Sakuta Azusagawa')]}
        view = evidence.still_frame_view(frame, {'Sakuta Azusagawa': 'why'})
        mai, sakuta = view['visible_characters']
        self.assertEqual(sakuta, {'character': 'Sakuta Azusagawa', 'in_opening_frame': evidence.HIDDEN_NOTE})
        self.assertEqual(mai['pose_detail'], {'state': 'standing', 'eyes': 'straight ahead', 'looking_at': evidence.CAMERA_LOOK})
        self.assertEqual(frame['visible_characters'][0]['pose_detail'], camera)  # the stored view is not changed
        self.assertEqual(evidence._reading(pose_detail.resolve({'body_pose': 'standing', 'body_yaw': 0, 'head_yaw': 0, 'head_pitch': 0, 'eye_gaze': 'center', 'gaze_target': 'camera', 'gaze_object': ''}, MAI, [MAI])),
                         'standing; torso facing the camera; head facing the camera; looking just past the camera at whom they talk to')


class OpeningPictureFlowTest(pipeline_tests.SequenceBase):
    def rewrite_first(self, sequence_id):
        key = self.detail(sequence_id)['shots'][0]['key']
        self.calls.clear()
        self.run_step(sequence_id, 'shots', shot_keys=[key])
        self.assertEqual(self.work(), 1)
        return self.detail(sequence_id)['shots'][0]['result']

    def test_the_director_sees_the_opening_still_when_the_engine_can_read_images(self):
        sequence_id = self.written()
        seen, original = [], self.fake_chat

        def chat(model, system, payload, fields, **kwargs):
            seen.append((system, kwargs.get('images'), json.loads(payload)))
            return original(model, system.replace(direction.OPENING_PICTURE_NOTE, ''), payload, fields, **kwargs)

        with patch.object(self, 'fake_chat', chat), patch('app.inference_worker.endpoint_vision', return_value=True), \
                patch('app.assistant.images.picture', return_value=b'open') as cut:
            result = self.rewrite_first(sequence_id)
            system, pictures, sent = seen[-1]
            self.assertEqual((system, pictures), (direction.SHOT_SYSTEM + direction.OPENING_PICTURE_NOTE, [(sequence_pipeline.OPENING_CAPTION, b'open')]))
            self.assertTrue(sent['shot']['initial_frame']['picture_attached'])
            cut.assert_called_with('c1', 'first')
            self.assertEqual(result['opening_picture'], 'attached')
            cut.side_effect = images.FrameError('The original video of this cut is not available')
            result = self.rewrite_first(sequence_id)
            self.assertEqual((seen[-1][0], seen[-1][1]), (direction.SHOT_SYSTEM, None))
            self.assertTrue(result['opening_picture'].startswith('the frame could not be cut'))
        result = self.rewrite_first(sequence_id)  # the test provider cannot see
        self.assertEqual(result['opening_picture'], 'the text engine cannot read images')
        self.assertFalse(self.calls[0][1]['shot']['initial_frame']['picture_attached'])

    def test_a_person_the_first_frame_saw_nothing_of_is_kept_out_of_the_still(self):
        sequence_id = self.written()
        blank = copy.deepcopy(pipeline_tests.FRAME)
        blank['visible_characters'][0].update({key: 'not visible' for key in evidence.PERSON_TEXT})
        with pipeline_tests.db.connect() as conn:
            conn.execute("UPDATE analysis_results SET content=? WHERE id='c1-initial_frame'", (json.dumps(blank),))
        key = self.detail(sequence_id)['shots'][0]['key']
        self.calls.clear()
        self.run_step(sequence_id, 'shots', shot_keys=[key])
        self.work()
        own = next(cut for cut in self.calls[0][1]['cuts'] if cut['cut'] == 1)
        self.assertEqual(own['first_frame']['visible_characters'], [{'character': 'Hero', 'in_opening_frame': evidence.HIDDEN_NOTE}])
        # The fake director still stages Hero, so its answer is refused with the reason.
        job = self.jobs()[-1]
        self.assertEqual(job['status'], 'failed')
        self.assertIn('who cannot be recognized in the opening frame', job['error'])

        def without_hero(data):
            answer = pipeline_tests.shot_answer([item['speaker'] for item in data.get('speakers') or []], data['shot']['seconds'])
            answer['still'].update({'placement': 'No person is visible in the opening frame.', 'subjects': ''})
            return answer
        self.answers['shot'] = without_hero
        result = self.rewrite_first(sequence_id)
        self.assertEqual(result['hidden_in_still'], ['Hero'])
        self.assertNotIn('Hero', result['derived']['still_prompt'].split('Cinematic camera')[0].split('A single frozen frame')[0].replace('No person', ''))


if __name__ == '__main__':
    unittest.main()
