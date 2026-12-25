"""Review agent MCP server, working for the person (scripts/review-agent/framewise_review_mcp.py): finding the episode the
person names, the session that replaces the block, and the guards of framewise_run. Stdlib only, the Framewise API faked:
``python3 -m unittest tests.test_review_agent_mcp``."""
import importlib
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts' / 'review-agent'))
mcp = importlib.import_module('framewise_review_mcp')

EPISODES = [{'id': f'sby-{n}', 'name': f'Seishun Buta Yarou / Episode {n}', 'project': 'Seishun Buta Yarou', 'title': f'Episode {n}', 'status': 'ready'}
            for n in range(1, 8)]
EPISODES.append({'id': 'ab-1', 'name': 'Aishiteruze Baby / Episode 1', 'project': 'Aishiteruze Baby', 'title': 'Episode 1', 'status': 'ready'})


class Session(unittest.TestCase):
    def setUp(self):
        self.saved = {key: (value.copy() if isinstance(value, (dict, set)) else value) for key, value in mcp.STATE.items()}
        patcher = mock.patch.object(mcp, 'episodes', return_value=EPISODES)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        mcp.STATE.clear()
        mcp.STATE.update(self.saved)


class FindEpisodeTest(Session):
    def names(self, *args):
        return [item['id'] for item in mcp.find_episodes(*args)]

    def test_project_and_episode_in_many_spellings(self):
        self.assertEqual(self.names('Episode 3', 'Seishun Buta Yarou'), ['sby-3'])
        self.assertEqual(self.names('3', 'SBY'), ['sby-3'])
        self.assertEqual(self.names('ep 03', 'buta'), ['sby-3'])
        self.assertEqual(self.names('Episode 3 of Seishun Buta Yarou'), ['sby-3'])
        self.assertEqual(self.names('SBY 3'), ['sby-3'])
        self.assertEqual(self.names('Episode 1 of Aishiteruze Baby'), ['ab-1'])

    def test_ambiguous_names_list_every_match(self):
        self.assertEqual(sorted(self.names('Episode 1')), ['ab-1', 'sby-1'])
        self.assertEqual(self.names('Episode 9', 'SBY'), [])

    def test_focus_asks_when_unsure_and_opens_one_session(self):
        answer = mcp.tool_focus({'episode': 'Episode 1'})
        self.assertEqual(len(answer['found']), 2)
        self.assertIn('ask the person', answer['note'])

        def api(method, path, body=None, params=None, **_):
            if path.endswith('/review-agent/runs'):
                self.assertNotIn('from_cut', body)
                return {'id': 'run-1'}
            if path.endswith('/review-agent/cuts'):
                return {'cuts_checked': 369, 'counts': {'unnamed_boxes': 4}}
            if path.endswith('/blocks'):
                return {'blocks': [{'from_cut': 1, 'to_cut': 5}, {'from_cut': 6, 'to_cut': 8, 'sequence': 'Rooftop'}]}
            if path.endswith('/activity'):
                return {'jobs': {}, 'episode_jobs': [], 'failed': {}}
            if path.endswith('/cast'):
                return {'characters': [{'name': 'Mai', 'unregistered': False, 'boxed_in_episode': 9, 'lines_in_episode': 3}]}
            raise AssertionError(path)
        with mock.patch.object(mcp, 'api', side_effect=api):
            answer = mcp.tool_focus({'episode': '3', 'project': 'SBY'})
            self.assertEqual((answer['episode_id'], answer['cuts'], answer['sequences']), ('sby-3', 369, [{'cuts': '6-8', 'title': 'Rooftop'}]))
            self.assertEqual((mcp.STATE['mode'], mcp.STATE['run_id'], mcp.STATE['episode']), ('session', 'run-1', 'sby-3'))
            # a long name is a name, not an id (a 32-character request once matched nothing)
            self.assertEqual(mcp.tool_focus({'episode': 'Episode 3 of Seishun Buta Yarou'})['episode_id'], 'sby-3')


class SessionGuardsTest(Session):
    def setUp(self):
        super().setUp()
        mcp.STATE.update(mode='session', episode='sby-3', episode_name='SBY / Episode 3', from_cut=None, to_cut=None, run_id='run-1',
                         protected_seen=set(), last_queued=None, cuts={'sby-3': {n: f'cut-{n}' for n in range(1, 400)}})

    def test_cuts_outside_any_block_are_fine_in_a_session(self):
        self.assertEqual(mcp.cut_id({'cut': 250}), 'cut-250')

    def test_block_steps_refuse_in_a_session(self):
        with self.assertRaises(mcp.ToolError):
            mcp.tool_queue_checked({'step': 'evaluate'})
        with self.assertRaises(mcp.ToolError):
            mcp.tool_finish_block({'summary': 'done'})

    def test_overwrite_needs_the_protected_list_and_the_persons_words(self):
        calls = []

        def api(method, path, body=None, params=None, **_):
            calls.append(body)
            return {'step': 'summary', 'queue': [], 'skipped': {}, 'protected': [{'cut': 112, 'would_replace': ['Cut summary']}],
                    'job_ids': [], 'queued': '', 'dry_run': False}
        with mock.patch.object(mcp, 'api', side_effect=api):
            refused = mcp.tool_run({'step': 'summary', 'cuts': '100-120', 'overwrite_cuts': [112], 'person_agreed': 'yes'})
            self.assertIn('never reported as protected', refused['refused'])
            self.assertEqual(calls, [])
            first = mcp.tool_run({'step': 'summary', 'cuts': '100-120', 'redo': True})
            self.assertIn('ask_the_person', first)
            refused = mcp.tool_run({'step': 'summary', 'cuts': '100-120', 'overwrite_cuts': '112'})
            self.assertIn('Ask them first', refused['refused'])
            mcp.tool_run({'step': 'summary', 'cuts': '100-120', 'redo': True, 'overwrite_cuts': '112', 'person_agreed': 'yes, rewrite 112'})
        self.assertEqual(calls[-1]['overwrite_cuts'], '112')
        self.assertEqual(calls[-1]['cuts'], '100-120')

    def test_a_block_run_never_overwrites(self):
        mcp.STATE.update(mode='block', from_cut=1, to_cut=20)
        mcp.STATE['protected_seen'].add(('summary', 5))
        answer = mcp.tool_run({'step': 'summary', 'overwrite_cuts': [5], 'person_agreed': 'yes'})
        self.assertIn('No person', answer['refused'])

    def test_cut_lists(self):
        self.assertEqual(mcp._numbers('1-3, 7'), [1, 2, 3, 7])
        self.assertEqual(mcp._cut_list([1, 2]), '1, 2')
        self.assertIsNone(mcp._cut_list('all'))

    def test_every_session_tool_is_listed_with_an_episode_argument(self):
        tools = {tool['name']: tool for tool in mcp.tool_list()}
        for name in ('framewise_focus', 'framewise_cuts', 'framewise_pending', 'framewise_run', 'framewise_filters'):
            self.assertIn(name, tools)
        self.assertIn('episode', tools['framewise_run']['inputSchema']['properties'])
        self.assertIn('Episode 3', tools['framewise_focus']['inputSchema']['properties']['episode']['description'])  # its own, the name


if __name__ == '__main__':
    unittest.main()


class ErgonomicsTest(Session):
    """EP5_FIXES E3/E5: a blocked action never holds back the others; a malformed merge is explained."""

    def test_blocked_actions_go_back_and_the_rest_apply(self):
        mcp.STATE.update(run_id='run', seen={}, refusals={})
        sent = []
        ok = {'do': 'confirm', 'box': 'B1', 'why': 'right'}
        bad = {'do': 'name', 'box': 'B2', 'character': 'Mai', 'why': 'looks like her'}
        with mock.patch.object(mcp, 'cut_id', return_value='c1'), \
                mock.patch.object(mcp, '_identity_check', side_effect=lambda cut, surface, actions: [{'action': bad, 'reason': 'compare first'}] if bad in actions else []), \
                mock.patch.object(mcp, '_two_people_check', return_value=[]), mock.patch.object(mcp, '_split_check', return_value=[]), \
                mock.patch.object(mcp, '_duplicate_check', return_value=[]), mock.patch.object(mcp, '_target_remove_check', return_value=[]), \
                mock.patch.object(mcp, 'api', side_effect=lambda method, path, body=None, **kw: sent.append(body) or
                                  {'applied': [{'action': a} for a in body['actions']], 'refused': [], 'now': {'boxes': []}}):
            result = mcp.tool_apply({'cut': 1, 'surface': 'characters', 'actions': [ok, bad]})
        self.assertEqual(sent[0]['actions'], [ok])
        self.assertEqual([r['reason'] for r in result['refused']], ['compare first'])
        self.assertIn('now', result)

    def test_a_malformed_merge_is_explained(self):
        mcp.STATE.update(batch={'stage': 'targets', 'episode': 'e', 'items': {1: {'cut': 3, 'key': 'k', 'flagged': []}}}, decided={})
        with mock.patch.object(mcp, '_apply_on', return_value={'applied': [], 'refused': []}), mock.patch.object(mcp, '_skipped', return_value=set()):
            answer = mcp.tool_decide({'decisions': [{'item': 1, 'merge': [{'colour': 3, 'into': 1}, 'x'], 'why': 'same girl'}]})
        notes = [entry.get('note') for entry in answer['left']]
        self.assertTrue(any('not understood' in (note or '') for note in notes), answer)

    def test_frames_stay_open_when_a_fix_of_the_cut_is_refused(self):
        # Ep 6 cut 40: Marika's promotes were refused, yet frames_ok marked the frames right and the item left the worklist
        mcp.STATE.update(batch={'stage': 'targets', 'episode': 'e', 'items': {1: {'cut': 40, 'key': 'k40', 'flagged': ['F2']}}}, decided={})
        sent, skipped = [], set()

        def apply_on(cut, surface, actions):
            sent.append([a['do'] for a in actions])
            return {'applied': [], 'refused': [{'action': a, 'reason': 'no colour 3'} for a in actions if a['do'] == 'promote']}
        with mock.patch.object(mcp, '_apply_on', side_effect=apply_on), mock.patch.object(mcp, '_skipped', return_value=skipped), \
                mock.patch.object(mcp, '_unboxed_people', return_value=None):
            answer = mcp.tool_decide({'decisions': [{'item': 1, 'actions': [{'do': 'promote', 'frame': 'F2', 'candidate': 'x', 'colour': 3}],
                                                     'frames_ok': 'all', 'why': 'Marika walks in on F2'}]})
        self.assertEqual(sent, [['promote']])
        self.assertNotIn('k40', skipped)
        self.assertTrue(any('not marked right' in (entry.get('note') or '') for entry in answer['left']), answer)

    def test_a_session_over_many_cuts_has_looks_for_them(self):
        mcp.STATE.update(mode='session', own_cuts='61-306')
        self.assertEqual(mcp.look_budget(), 3 * 246)
        mcp.STATE.update(own_cuts='2-5')
        self.assertEqual(mcp.look_budget(), mcp.LOOKS_PER_BLOCK)
        mcp.STATE.update(mode='block')
        self.assertEqual(mcp.look_budget(), mcp.LOOKS_PER_BLOCK)

    def test_a_session_marks_itself_active_at_most_once_a_minute(self):
        mcp.STATE.update(mode='session', run_id='r1', alive_at=0)
        with mock.patch.object(mcp, 'api') as api:
            mcp._keep_alive()
            mcp._keep_alive()
        self.assertEqual(api.call_args_list, [mock.call('POST', '/api/agent-runs/r1/active')])
        mcp.STATE.update(mode='block', alive_at=0)
        with mock.patch.object(mcp, 'api') as api:
            mcp._keep_alive()
        api.assert_not_called()

    def test_whisper_loops_are_shortened_before_the_model_reads_them(self):
        # Ep 6 cut 65: about 1,000 ぁ in one reply ended Hermes's run in a repetition loop
        text, looped = mcp._tame('はぁ' + 'ぁ' * 1000)
        self.assertTrue(looped)
        self.assertEqual(text, 'はぁぁぁ…')
        self.assertEqual(mcp._tame('ありがとう、ありがとう'), ('ありがとう、ありがとう', False))
        self.assertTrue(mcp._tame('いやいやいやいやいやいやいや')[1])

    def test_all_frames_right_covers_frames_flagged_by_the_fixes(self):
        # Ep 6 cut 47: Detect again kept the reviews (no flagged frame), the merge in the same answer cleared them
        mcp.STATE.update(batch={'stage': 'targets', 'episode': 'e', 'items': {1: {'cut': 47, 'key': 'k47', 'flagged': []}}}, decided={})
        sent = []

        def apply_on(cut, surface, actions):
            sent.append([(a['do'], a.get('frame')) for a in actions])
            return {'applied': [{'action': a} for a in actions], 'refused': []}
        with mock.patch.object(mcp, '_apply_on', side_effect=apply_on), mock.patch.object(mcp, '_skipped', return_value=set()), \
                mock.patch.object(mcp, 'cut_id', return_value='c47'), \
                mock.patch.object(mcp, 'api', return_value={'flagged': ['F2', 'F3']}):
            mcp.tool_decide({'decisions': [{'item': 1, 'merge': [[4, 2]], 'frames_ok': 'all', 'why': 'colour 4 is Kippei too'}]})
        self.assertEqual(sent, [[('merge', None)], [('reviewed', 'F2'), ('reviewed', 'F3')]])

    def test_a_split_goes_whole_when_its_new_boxes_are_held(self):
        mcp.STATE.update(run_id='run', seen={}, refusals={})
        sent = []
        add = {'do': 'add', 'xyxy': [0, 0, 10, 10], 'character': 'Ken', 'why': 'split'}
        remove = {'do': 'remove', 'box': 'B2', 'why': 'split'}
        ok = {'do': 'confirm', 'box': 'B1', 'why': 'right'}
        with mock.patch.object(mcp, 'cut_id', return_value='c1'), \
                mock.patch.object(mcp, '_identity_check', side_effect=lambda cut, surface, actions: [{'action': add, 'reason': 'compare first'}] if add in actions else []), \
                mock.patch.object(mcp, '_two_people_check', return_value=[]), mock.patch.object(mcp, '_split_check', return_value=[]), \
                mock.patch.object(mcp, '_duplicate_check', return_value=[]), mock.patch.object(mcp, '_target_remove_check', return_value=[]), \
                mock.patch.object(mcp, 'api', side_effect=lambda method, path, body=None, **kw: sent.append(body) or
                                  {'applied': [{'action': a} for a in body['actions']], 'refused': [], 'now': {}}):
            mcp.tool_apply({'cut': 1, 'surface': 'characters', 'actions': [ok, add, remove]})
        self.assertEqual(sent[0]['actions'], [ok])


    def test_a_split_does_not_box_a_person_inside_another_loose_box(self):
        # Ep 6 cut 34: Yuzuyu's loose B2 held her detection; the split of B1 must box only the two others, named left to right
        mcp.STATE.update(batch={'stage': 'names', 'episode': 'e', 'items': {1: {'cut': 34, 'box': 'B1', 'kind': 'unnamed', 'now': None}}},
                         decided={})
        seen = {'app_boxes': [{'name': 'B1', 'xyxy': [130, 100, 400, 450]}, {'name': 'B2', 'xyxy': [100, 90, 260, 440]}],
                'comparison': {'matched': [], 'no_detection': ['B1', 'B2'],
                               'two_people_in_one_box': [{'box': 'B1', 'people_inside': [[140, 180, 220, 400], [220, 190, 310, 360],
                                                                                         [300, 190, 380, 420]]}]}}
        sent = []
        with mock.patch.object(mcp, 'tool_detect_people', return_value=seen), mock.patch.object(mcp, '_skipped', return_value=set()), \
                mock.patch.object(mcp, '_apply_on', side_effect=lambda cut, surface, actions, *a, **k: sent.extend(actions) or
                                  {'applied': [{'action': x} for x in actions], 'refused': []}):
            mcp.tool_decide({'decisions': [{'item': 1, 'do': 'split', 'names': ['Marika', 'Ken'], 'why': 'two children in one box'}]})
        adds = [(a['xyxy'][0], a.get('character')) for a in sent if a['do'] == 'add']
        self.assertEqual(adds, [(220, 'Marika'), (300, 'Ken')])

    def test_a_refused_connection_is_waited_out(self):
        import urllib.error
        calls = []

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b'{"ok": true}'

        def urlopen(request, timeout=None):
            calls.append(1)
            if len(calls) == 1:
                raise urllib.error.URLError(ConnectionRefusedError(111, 'refused'))
            if len(calls) == 2:  # Ep 6: chopper.local did not resolve once
                raise urllib.error.URLError(mcp.socket.gaierror(-2, 'Name or service not known'))
            return Response()
        with mock.patch.object(mcp.urllib.request, 'urlopen', urlopen), mock.patch.object(mcp.time, 'sleep', lambda s: None):
            self.assertEqual(mcp.api('GET', '/api/health'), {'ok': True})
        self.assertEqual(len(calls), 3)
