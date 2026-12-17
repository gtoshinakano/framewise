"""Review agent's ears and original subtitles (scripts/review-agent: framewise_hear, the voice-reference tools,
subtitle_refs.py): parsing SRT/ASS/VTT, zips read in memory, nothing downloaded written to disk or to the call log, the
alignment with the transcript, and the MCP guards (hear before editing a line, read the references before changing them).
Stdlib only, the Framewise API, ComfyUI and the internet faked: ``python3 -m unittest tests.test_review_agent_ears``."""
import importlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts' / 'review-agent'))
subs = importlib.import_module('subtitle_refs')
comfy = importlib.import_module('comfy_tools')
mcp = importlib.import_module('framewise_review_mcp')

SRT = """1
00:00:10,000 --> 00:00:12,500
でも柚子いつも食べきれなくて

2
00:00:13,000 --> 00:00:15,000
(心)だからママ　柚子のこと

3
00:00:20,000 --> 00:00:22,000
嫌いになっちゃったんだ
"""

ASS = """[Script Info]
Title: test

[V4+ Styles]
Format: Name, Fontname
Style: Default,Arial

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:02.50,Default,Mai,0,0,0,,{\\an8}こんにちは\\N元気？
Dialogue: 0,0:00:03.00,0:00:04.00,Sign,,0,0,0,,看板
Dialogue: 0,0:00:05.00,0:00:06.00,OP,,0,0,0,,♪歌
Dialogue: 0,0:00:07.00,0:00:08.00,Default,,0,0,0,,ﾊﾞｲﾄ
"""

VTT = """WEBVTT

00:01.000 --> 00:02.000
<v Mai>Hello there

00:00:03.500 --> 00:00:04.000
second
"""


class Clean(unittest.TestCase):
    def setUp(self):
        subs.forget()
        self.addCleanup(subs.forget)


class ParseTest(Clean):
    def test_srt_ass_and_vtt(self):
        cues = subs.parse(SRT, 'ep.srt')
        self.assertEqual([round(cue['start'], 1) for cue in cues], [10.0, 13.0, 20.0])
        ass = subs.parse(ASS, 'ep.ass')
        self.assertEqual([cue['lines'][0]['text'] for cue in ass], ['こんにちは', 'ﾊﾞｲﾄ'])  # signs and songs left out
        self.assertEqual(ass[0]['lines'][1]['text'], '元気？')
        self.assertEqual(ass[0]['lines'][0]['tag'], 'Mai')
        self.assertEqual(subs._cue_text(ass[1]), 'バイト')  # half-width katakana normalised
        vtt = subs.parse(VTT, 'ep.vtt')
        self.assertEqual([(cue['start'], subs._cue_text(cue)) for cue in vtt], [(1.0, 'Hello there'), (3.5, 'second')])

    def test_language_and_decoding(self):
        self.assertEqual(subs.guess_language(subs.parse(SRT, 'a.srt')), 'Japanese')
        self.assertTrue(subs.guess_language(subs.parse(VTT, 'a.vtt')).startswith('Latin'))
        self.assertEqual(subs.decode(SRT.encode('cp932')), SRT)
        self.assertEqual(subs.decode(b'\xef\xbb\xbf' + SRT.encode('utf-8')), SRT)

    def test_urls_with_spaces_are_quoted(self):
        url = subs.safe_url('https://kitsunekko.net/subtitles/japanese/Some Show/Some_Show_03.srt')
        self.assertNotIn(' ', url)
        self.assertTrue(url.endswith('Some%20Show/Some_Show_03.srt'))


class FetchTest(Clean):
    def fake(self, data, kind, name, url='https://example.org/x'):
        return mock.patch.object(subs, '_get', return_value=(data, kind, url, name))

    def test_a_file_is_parsed_in_memory_and_nothing_touches_the_disk(self):
        before = set(os.listdir(tempfile.gettempdir()))
        with self.fake(SRT.encode('utf-8'), 'application/x-subrip', 'show_03.srt'), mock.patch('builtins.open', side_effect=AssertionError('written')):
            result = subs.fetch('https://example.org/show_03.srt')
        self.assertEqual(result['kind'], 'file')
        ref = result['refs'][0]
        self.assertEqual((ref['cues'], ref['language']), (3, 'Japanese'))
        self.assertEqual(set(os.listdir(tempfile.gettempdir())), before)
        self.assertEqual(subs.forget(), [ref['ref']])
        self.assertEqual(subs.REFS, {})

    def test_a_zip_gives_one_reference_per_subtitle_file(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            archive.writestr('pack/ep01.srt', SRT)
            archive.writestr('pack/ep02.ass', ASS)
            archive.writestr('pack/readme.txt', 'hi')
        with self.fake(buffer.getvalue(), 'application/zip', 'pack.zip'):
            result = subs.fetch('https://example.org/pack.zip')
        self.assertEqual(sorted(ref['name'] for ref in result['refs']), ['ep01.srt', 'ep02.ass'])

    def test_a_page_lists_its_subtitle_links_and_unopenable_archives(self):
        page = ('<html><title>Show</title><a href="/files/Show 03.srt">Show 03</a><a href="pack.7z">all</a>'
                '<a href="/about">about</a></html>').encode()
        with self.fake(page, 'text/html; charset=utf-8', 'dirlist.php', 'https://subs.example.org/dir/list'):
            result = subs.fetch('https://subs.example.org/dir/list')
        self.assertEqual(result['kind'], 'page')
        self.assertEqual({link['url']: link['opens'] for link in result['links']},
                         {'https://subs.example.org/files/Show%2003.srt': True, 'https://subs.example.org/dir/pack.7z': False})

    def test_7z_and_rar_are_refused_with_what_to_do(self):
        with self.fake(b'7z\xbc\xaf', 'application/octet-stream', 'pack.7z'):
            with self.assertRaises(subs.SubtitleError) as caught:
                subs.fetch('https://example.org/pack.7z')
        self.assertIn('.srt', str(caught.exception))


class AlignTest(Clean):
    def keep(self, text, name='ep.srt'):
        with mock.patch.object(subs, '_get', return_value=(text.encode(), 'text/plain', 'https://x/' + name, name)):
            return subs.fetch('https://x/' + name)['refs'][0]['ref']

    def test_offset_found_from_the_transcript(self):
        ref = self.keep(SRT)
        lines = [{'id': 'a', 'start_time': 110.4, 'end_time': 112.9, 'text': 'でも柚子いつも食べきれなくて'},
                 {'id': 'b', 'start_time': 113.4, 'end_time': 115.4, 'text': 'だからママ柚子のこと'},
                 {'id': 'c', 'start_time': 120.4, 'end_time': 122.4, 'text': '嫌いになっちゃったんだ'}]
        state, cues = subs.window(ref, 'ep', lines, 112.0, 116.0)
        self.assertTrue(state['ok'])
        self.assertAlmostEqual(state['runs'][0]['offset'], 100.4, places=1)
        self.assertEqual([cue['text'] for cue in cues], ['でも柚子いつも食べきれなくて', 'だからママ 柚子のこと'])

    def test_a_manual_offset_needs_no_transcript(self):
        ref = self.keep(SRT)
        state, cues = subs.window(ref, 'ep', [], 25.0, 26.0, offset=5.0)
        self.assertEqual(state['manual_offset'], 5.0)
        self.assertEqual(cues[0]['from'], 25.0)

    def test_unknown_reference(self):
        with self.assertRaises(subs.SubtitleError):
            subs.window('nope', 'ep', [], 0, 1)


class McpCase(Clean):
    def setUp(self):
        super().setUp()
        self.saved = {key: (value.copy() if isinstance(value, (dict, set)) else value) for key, value in mcp.STATE.items()}
        mcp.STATE.update(episode='00000000-0000-4000-8000-000000000001', mode='session', run_id='run-1', heard=set(), words_heard=set(), refs_seen=False)

    def tearDown(self):
        mcp.STATE.clear()
        mcp.STATE.update(self.saved)


PACKET = {'cut': 149, 'seconds': 15.0, 'starts_at': 785.0, 'spoken_language': 'Japanese', 'lines': [
    {'line': 'L1', 'from': 1.0, 'to': 14.9, 'text': 'Yuzu, I always eat it all. I leave some.', 'speaker': 'Yuzuyu', 'flags': ['not_in_spoken_language', 'long']},
    {'line': 'L2', 'from': -0.5, 'to': 0.4, 'text': 'ねえ', 'set_by_person': True}]}

HEARD = {'whisper': 'large-v3-turbo', 'seconds': 12.0, 'language': 'Japanese', 'lines': [
    {'speaker': 'L1', 'start': 1.3, 'end': 15.2, 'text': 'でもゆずいつも食べきれなくて残しちゃうから', 'words': [
        {'text': 'でもゆずいつも食べきれなくて', 'start': 1.3, 'end': 5.9}, {'text': '残しちゃうから', 'start': 6.8, 'end': 10.9}]},
    {'speaker': 'L2', 'start': 0.0, 'end': 0.8, 'text': 'ねえ', 'words': [{'text': 'ねえ', 'start': 0.0, 'end': 0.8}]},
    {'speaker': 'L1', 'start': 15.3, 'end': 15.7, 'text': 'うん', 'found_by': 'whisper', 'words': []}]}


class HearTest(McpCase):
    def api(self, method, path, body=None, params=None, raw=False, **_):
        if path.endswith('/review-agent/voices'):
            return PACKET
        if path.endswith('/review-agent/audio'):
            self.span = params
            return b'RIFF'
        raise AssertionError(path)

    def test_hear_compares_every_line_and_marks_the_cut_heard(self):
        with mock.patch.object(mcp, 'api', side_effect=self.api), mock.patch.object(mcp, 'cut_id', return_value='cut-149'), \
                mock.patch.object(mcp.comfy_tools, 'hear', return_value=HEARD) as hear:
            result = mcp.tool_hear({'cut': 149})
        self.assertEqual(self.span, {'start': -0.9, 'end': 15.4})  # the lines plus a margin, before the cut too
        turns = hear.call_args.args[1]
        self.assertEqual([turn['speaker'] for turn in turns], ['L2', 'L1'])  # in time order
        self.assertEqual(turns[0]['start'], 0.4)  # clip -0.5 is 0.4 s into the WAV
        self.assertEqual(hear.call_args.kwargs['language'], 'Japanese')
        first = result['lines'][0]
        self.assertEqual(first['phrases'][1], {'text': '残しちゃうから', 'from': 5.9, 'to': 10.0})
        hints = ' '.join(first['hints'])
        self.assertIn('rewrite it as heard', hints)
        self.assertIn('split candidate at 5.90', hints)
        self.assertTrue(result['lines'][1]['set_by_person'])
        self.assertEqual(result['speech_without_line'][0]['text'], 'うん')
        self.assertIn('cut-149', mcp.STATE['words_heard'])

    def test_long_spans_are_heard_in_short_windows(self):
        with mock.patch.object(mcp, 'api', side_effect=self.api), mock.patch.object(mcp, 'cut_id', return_value='cut-149'), \
                mock.patch.object(mcp.comfy_tools, 'hear', side_effect=AssertionError('no ComfyUI here')):
            with self.assertRaises(mcp.ToolError):
                mcp.tool_hear({'cut': 149, 'start': 0, 'end': 130})
        lines = [{'line': 'L1', 'from': 1.0, 'to': 9.0}, {'line': 'L2', 'from': 10.0, 'to': 40.0}, {'line': 'L3', 'from': 41.0, 'to': 44.0}]
        windows = mcp.hear_windows(0.0, 45.0, lines)
        self.assertTrue(all(b - a <= mcp.HEAR_WINDOW + 1e-6 for a, b, _ in windows))
        self.assertEqual(windows[0][1], 9.05)  # cut in the silence after L1, not inside L2
        self.assertEqual((windows[0][0], windows[-1][1]), (0.0, 45.0))
        heard = [turn['speaker'] for _, _, turns in windows for turn in turns]
        self.assertEqual(heard.count('L2'), 2)  # a 30 s line is heard in two parts
        self.assertEqual(heard[0], 'L1')

    def test_line_edits_wait_for_the_ears_but_speakers_do_not(self):
        calls = []

        def api(method, path, body=None, **_):
            calls.append(path)
            return {'applied': [], 'refused': [], 'now': {}}
        with mock.patch.object(mcp, 'api', side_effect=api), mock.patch.object(mcp, 'cut_id', return_value='cut-149'), \
                mock.patch.object(mcp, '_two_people_check', return_value=[]):
            refused = mcp.tool_apply({'cut': 149, 'surface': 'voices', 'actions': [{'do': 'rewrite', 'line': 'L1', 'text': 'でも'}]})
            self.assertIn('framewise_hear', refused['refused'][0]['reason'])
            self.assertEqual(calls, [])
            mcp.STATE['words_heard'].add('cut-149')
            mcp.tool_apply({'cut': 149, 'surface': 'voices', 'actions': [{'do': 'split', 'line': 'L1', 'at': [5.9], 'texts': ['a', 'b']}]})
        self.assertTrue(calls)

    def test_the_line_actions_are_documented_in_apply(self):
        description = next(entry[2] for entry in mcp.TOOLS if entry[0] == 'framewise_apply')
        for action in ('retime', 'split', 'merge', 'rewrite'):
            self.assertIn(action, description)


class ReferenceToolsTest(McpCase):
    def test_references_are_read_before_they_change(self):
        with self.assertRaises(mcp.ToolError):
            mcp.tool_voice_refs_apply({'actions': [{'do': 'remove', 'sample': 's1', 'why': 'x'}]})
        with mock.patch.object(mcp, 'api', return_value={'characters': []}):
            mcp.tool_voice_refs({})
        with mock.patch.object(mcp, 'api', return_value={'applied': []}) as api:
            mcp.tool_voice_refs_apply({'actions': [{'do': 'remove', 'sample': 's1', 'why': 'x'}], 'dry_run': True})
        body = api.call_args.args[2]
        self.assertEqual((body['run_id'], body['dry_run']), ('run-1', True))

    def test_block_mode_never_removes_the_persons_samples(self):
        mcp.STATE.update(mode='block', refs_seen=True)
        with self.assertRaises(mcp.ToolError):
            mcp.tool_voice_refs_apply({'actions': [{'do': 'remove', 'sample': 's1', 'why': 'x', 'person_agreed': 'yes'}]})


class SubtitleToolsTest(McpCase):
    def test_subtitle_text_never_reaches_the_call_log(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'calls.jsonl')
            with mock.patch.object(mcp, 'LOG_DIR', folder), mock.patch.object(mcp, 'LOG_PATH', path):
                mcp.log_call('framewise_subtitles_for_cut', {'cut': 3}, 0, True, {'cues': [{'text': '秘密の台詞'}]})
                mcp.log_call('framewise_hear', {'cut': 3}, 0, True, {'lines': []})
            text = Path(path).read_text(encoding='utf-8')
        self.assertNotIn('秘密の台詞', text)
        self.assertIn('not_logged', text)
        self.assertIn('framewise_hear', text)

    def test_for_cut_lines_up_captions_with_the_lines(self):
        with mock.patch.object(subs, '_get', return_value=(SRT.encode(), 'text/plain', 'https://x/a.srt', 'a.srt')):
            ref = subs.fetch('https://x/a.srt')['refs'][0]['ref']
        packet = {'cut': 4, 'seconds': 6.0, 'starts_at': 110.0, 'lines': [{'line': 'L1', 'from': 0.0, 'to': 2.5, 'text': 'でも柚子いつも食べきれなくて'}]}
        with mock.patch.object(mcp, 'api', return_value=packet), mock.patch.object(mcp, 'cut_id', return_value='cut-4'):
            result = mcp.tool_subtitles_for_cut({'cut': 4, 'ref': ref, 'offset': 100.0})
        self.assertEqual(result['cues'][0], {'from': 0.0, 'to': 2.5, 'text': 'でも柚子いつも食べきれなくて'})
        self.assertEqual(result['by_line'][0]['same_words'], 1.0)

    def test_a_new_episode_forgets_the_subtitles(self):
        subs.REFS['s1'] = {'name': 'a', 'url': 'u', 'cues': [], 'language': 'Japanese', 'fetched': ''}
        mcp.STATE.update(mode='block', run_id=None)
        with mock.patch.object(mcp, 'api', return_value={'id': 'run-2'}):
            mcp._open_session('ep-2', 'Episode 2')
        self.assertEqual(subs.REFS, {})

    def test_new_tools_are_listed(self):
        names = {tool['name'] for tool in mcp.tool_list()}
        for name in ('framewise_hear', 'framewise_transcript', 'framewise_voice_refs', 'framewise_voice_refs_apply', 'framewise_hear_reference',
                     'framewise_subtitles_search', 'framewise_subtitles_fetch', 'framewise_subtitles_for_cut', 'framewise_subtitles_forget'):
            self.assertIn(name, names)
        json.dumps(mcp.tool_list())


class ComfyMemoryTest(unittest.TestCase):
    OOM = comfy.ComfyError('ComfyUI failed: {"exception_message": "Allocation on device 0 would exceed allowed memory. (out of memory)"}')

    def test_out_of_memory_frees_the_cache_and_runs_once_more(self):
        with mock.patch.object(comfy, '_run', side_effect=[self.OOM, ({'out': {}}, 3.0)]) as run, \
                mock.patch.object(comfy, 'free_memory', return_value=6000) as free:
            self.assertEqual(comfy.run({'graph': 1}), ({'out': {}}, 3.0))
        self.assertEqual(run.call_count, 2)
        free.assert_called_once()

    def test_a_second_failure_tells_the_agent_to_move_on(self):
        with mock.patch.object(comfy, '_run', side_effect=[self.OOM, self.OOM]), mock.patch.object(comfy, 'free_memory', return_value=900):
            with self.assertRaises(comfy.ComfyError) as caught:
                comfy.run({'graph': 1})
        self.assertIn('Do not retry now', str(caught.exception))

    def test_other_errors_are_not_retried(self):
        with mock.patch.object(comfy, '_run', side_effect=comfy.ComfyError('ComfyUI refused the workflow')) as run, \
                mock.patch.object(comfy, 'free_memory') as free:
            with self.assertRaises(comfy.ComfyError):
                comfy.run({'graph': 1})
        self.assertEqual(run.call_count, 1)
        free.assert_not_called()

    def test_room_is_made_only_when_the_card_is_short(self):
        with mock.patch.object(comfy, 'vram_free_mb', return_value=1700), mock.patch.object(comfy, 'free_memory', return_value=6100) as free:
            self.assertEqual(comfy.make_room('hear'), {'free_before_mb': 1700, 'free_after_mb': 6100})
        free.assert_called_once()
        with mock.patch.object(comfy, 'vram_free_mb', return_value=8000), mock.patch.object(comfy, 'free_memory') as free:
            self.assertIsNone(comfy.make_room('hear'))
            self.assertIsNone(comfy.make_room('detect_people'))
        free.assert_not_called()


if __name__ == '__main__':
    unittest.main()
