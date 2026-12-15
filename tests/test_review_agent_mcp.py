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
