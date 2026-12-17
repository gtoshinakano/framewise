"""Original subtitles from the internet as a reference for the review agent's transcript fixes (stdlib only).

The automatic transcript sometimes writes a Japanese line in English or romaji, or mishears a name. A real subtitle file
of the episode (kitsunekko, jimaku, a URL the person gives) holds the original words, so the agent can rewrite those
lines from it after checking them by ear. This module:

* ``search(query)``: a DuckDuckGo search plus kitsunekko's Japanese folder list, subtitle sites first;
* ``fetch(url)``: a page gives its links to subtitle files; a ``.srt``/``.ass``/``.ssa``/``.vtt`` file, or a ``.zip`` of
  them, is parsed into cues (``.7z``/``.rar`` cannot be opened with the standard library and are only listed);
* ``align(ref, lines)``: the cues' offset against the episode's transcript (piecewise, a release may move the opening),
  with the srt-fix skill's estimator (``.agents/skills/framewise-srt-fix/srt_fix.py``);
* ``window(ref, start, end)``: the aligned cues over a span of the episode.

**Nothing downloaded is ever written to disk.** Bytes are read into memory, parsed and dropped; only the parsed cues stay,
in this process, until ``forget`` (the agent calls it when done, a focus on another episode calls it) or the process ends.
The MCP server leaves subtitle text out of its call log for the same reason. Docs: docs/review-agent.md.
"""
import html
import io
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
USER_AGENT = 'framewise-review/1.0 (subtitle reference fetcher; stdlib urllib)'
MAX_BYTES = 20 * 2 ** 20
MAX_FILES = 40
SUBTITLE = ('.srt', '.ass', '.ssa', '.vtt')
ARCHIVE = ('.zip',)
UNSUPPORTED = ('.7z', '.rar', '.tar', '.gz', '.xz', '.lzh')
SITES = ('kitsunekko.net', 'jimaku.cc', 'opensubtitles', 'subscene', 'animetosho', 'subtitles.ajatt', 'subdl', 'addic7ed', 'podnapisi')
KITSUNEKKO = 'https://kitsunekko.net'
REFS = {}          # ref -> {name, url, cues, language, fetched}
ALIGNED = {}       # (ref, episode) -> {runs, offsets, share}


class SubtitleError(Exception):
    pass


def _srt_fix():
    path = ROOT / '.agents' / 'skills' / 'framewise-srt-fix' / 'srt_fix.py'
    loader = SourceFileLoader('framewise_srt_fix', str(path))
    module = module_from_spec(spec_from_loader('framewise_srt_fix', loader))
    loader.exec_module(module)
    return module


_SRT = None


def srt_fix():
    global _SRT
    if _SRT is None:
        _SRT = _srt_fix()
    return _SRT


# --- download (memory only) -----------------------------------------------------------------------------------------------

def _get(url, limit=MAX_BYTES, timeout=60):
    if not re.match(r'^https?://', url or ''):
        raise SubtitleError('Give an http(s) URL')
    url = safe_url(url)
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Accept': '*/*'})
    for attempt in (1, 2):  # small subtitle sites time out now and then; one more try, never a loop
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read(limit + 1)
                kind = response.headers.get('Content-Type', '')
                final = response.geturl()
                disposition = response.headers.get('Content-Disposition', '')
            break
        except urllib.error.HTTPError as exc:
            raise SubtitleError(f'{url} answered {exc.code}') from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if attempt == 2:
                raise SubtitleError(f'{url} is not reachable: {exc}') from None
            time.sleep(3)
    if len(data) > limit:
        raise SubtitleError(f'{url} is larger than {limit // 2 ** 20} MB: not a subtitle file')
    name = ''
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', disposition, re.I)
    if match:
        name = urllib.parse.unquote(match.group(1))
    return data, kind, final, name or urllib.parse.unquote(urllib.parse.urlparse(final).path.rsplit('/', 1)[-1])


def safe_url(url):
    """``url`` with spaces and other characters a request line cannot carry percent-encoded (kitsunekko links have spaces)."""
    return urllib.parse.quote(url, safe=":/?&=%#+~@!$,;'()*[]")


def decode(data):
    """Subtitle bytes as text: a BOM decides, else UTF-8, then the Japanese encodings older files use."""
    if data.startswith(b'\xff\xfe') or data.startswith(b'\xfe\xff'):
        return data.decode('utf-16')
    for encoding in ('utf-8-sig', 'cp932', 'euc_jp', 'utf-16'):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode('utf-8', 'replace')


# --- search ---------------------------------------------------------------------------------------------------------------

def _rank(url):
    return 0 if any(site in url for site in SITES) else 1


def search(query, limit=10):
    """Results ``[{title, url, snippet}]`` from DuckDuckGo and kitsunekko's Japanese folders; subtitle sites first."""
    if not str(query or '').strip():
        raise SubtitleError('Give a query, e.g. the series title (romaji), the episode number and "japanese subtitles"')
    results, errors = [], []
    try:
        page = decode(_get('https://html.duckduckgo.com/html/?' + urllib.parse.urlencode({'q': query}), limit=2 * 2 ** 20)[0])
        for match in re.finditer(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>(.*?)(?=<a[^>]*class="result__a"|$)', page, re.S):
            href = html.unescape(match.group(1))
            target = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get('uddg', [href])[0]
            if target.startswith('//'):
                target = 'https:' + target
            snippet = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', match.group(3), re.S)
            results.append({'title': _text(match.group(2)), 'url': target, 'snippet': _text(snippet.group(1))[:200] if snippet else ''})
        if not results and 'anomaly' in page.lower():
            errors.append('web search: DuckDuckGo refused the automated request (a bot check, which this tool does not get around); '
                          'use the kitsunekko results, or ask the person for a URL')
    except SubtitleError as exc:
        errors.append(f'web search: {exc}')
    for site, finder in (('jimaku', jimaku), ('kitsunekko', kitsunekko)):
        try:
            results = finder(query) + results
        except SubtitleError as exc:
            errors.append(f'{site}: {exc}')
    if not any(item['url'].startswith((KITSUNEKKO, JIMAKU)) for item in results):
        errors.append('neither kitsunekko nor jimaku.cc lists this series (by its romaji or English title): probably no Japanese '
                      'subtitle file exists online. Go on without subtitles, or ask the person for a URL; do not guess URLs.')
    seen, ranked = set(), []
    for item in sorted(results, key=lambda item: _rank(item['url'])):
        if item['url'] not in seen:
            seen.add(item['url'])
            ranked.append(item)
    return {'results': ranked[:limit], **({'errors': errors} if errors else {})}


def _text(fragment):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', fragment or ''))).strip()


def _words(text):
    return [word for word in re.findall(r'[a-z0-9]+', unicodedata.normalize('NFKC', text).lower()) if word not in
            ('the', 'no', 'wa', 'wo', 'ga', 'episode', 'ep', 'japanese', 'subtitles', 'subtitle', 'subs', 'srt', 'ass', 'anime', 'season')]


JIMAKU = 'https://jimaku.cc'


def jimaku(query, limit=5):
    """jimaku.cc's entries (the home page lists every series, romaji and Japanese titles) sharing the most words with the query."""
    wanted = set(_words(query))
    if not wanted:
        return []
    page = decode(_get(JIMAKU + '/', limit=8 * 2 ** 20)[0])
    found = []
    for href, label in re.findall(r'<a[^>]+href="(/entry/\d+)"[^>]*>(.*?)</a>', page, re.S):
        name = _text(label)
        score = len(wanted & set(_words(name)))
        if score:
            found.append((score, name, JIMAKU + href))
    found.sort(key=lambda item: (-item[0], len(item[1])))
    return [{'title': f'jimaku: {name}', 'url': url, 'snippet': 'entry with subtitle files (fetch it for the list)'} for score, name, url in found[:limit]
            if score >= max(1, min(2, len(wanted)))]


def kitsunekko(query, limit=5):
    """Kitsunekko's Japanese subtitle folders whose name shares the most words with the query."""
    wanted = set(_words(query))
    if not wanted:
        return []
    page = decode(_get(f'{KITSUNEKKO}/dirlist.php?dir=subtitles%2Fjapanese%2F', limit=4 * 2 ** 20)[0])
    found = []
    for href, name in re.findall(r'href="(/dirlist\.php\?dir=subtitles%2Fjapanese%2F[^"]+)"[^>]*>\s*(?:<[^>]+>\s*)*([^<]+)', page):
        score = len(wanted & set(_words(name)))
        if score:
            found.append((score, name.strip(), KITSUNEKKO + html.unescape(href)))
    found.sort(key=lambda item: (-item[0], len(item[1])))
    return [{'title': f'kitsunekko: {name}', 'url': url, 'snippet': 'folder of Japanese subtitle files'} for score, name, url in found[:limit]
            if score >= max(1, min(2, len(wanted)))]


# --- fetch and parse ------------------------------------------------------------------------------------------------------

def _links(page, base):
    links = []
    for href, label in re.findall(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', page, re.S):
        url = safe_url(urllib.parse.urljoin(base, html.unescape(href)))
        name = urllib.parse.unquote(urllib.parse.urlparse(url).path.rsplit('/', 1)[-1]).lower()
        if name.endswith(SUBTITLE + ARCHIVE + UNSUPPORTED) or '/download' in url.lower():
            links.append({'url': url, 'name': _text(label)[:120] or name, 'opens': not name.endswith(UNSUPPORTED)})
    unique = {link['url']: link for link in links}
    return list(unique.values())


def fetch(url):
    """A page: its subtitle links. A subtitle file or a zip of them: parsed into references (``ref`` ids)."""
    data, kind, final, name = _get(url)
    lower = name.lower()
    if lower.endswith(UNSUPPORTED):
        raise SubtitleError(f'{name} is a {lower.rsplit(".", 1)[-1]} archive, which cannot be opened here: pick a .srt, .ass, .vtt or .zip file instead')
    if lower.endswith(ARCHIVE) or data[:4] == b'PK\x03\x04':
        refs = []
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = [info for info in archive.infolist() if info.filename.lower().endswith(SUBTITLE) and info.file_size <= MAX_BYTES][:MAX_FILES]
            if not members:
                raise SubtitleError(f'{name} holds no .srt, .ass or .vtt file')
            for info in members:
                refs.append(_keep(info.filename.rsplit('/', 1)[-1], final, archive.read(info)))
        return {'kind': 'archive', 'name': name, 'refs': refs}
    if lower.endswith(SUBTITLE) or (_looks_like_subtitles(data) and 'html' not in kind):
        return {'kind': 'file', 'refs': [_keep(name or 'subtitles', final, data)]}
    if 'html' in kind or data.lstrip()[:1] == b'<':
        page = decode(data)
        links = _links(page, final)
        title = re.search(r'<title>(.*?)</title>', page, re.S | re.I)
        return {'kind': 'page', 'title': _text(title.group(1)) if title else '', 'links': links[:80],
                'note': 'Fetch one of these links (the episode\'s own file). Files marked opens=false are 7z/rar archives this tool cannot open.'
                        if links else 'No subtitle file links on this page.'}
    raise SubtitleError(f'{url} is neither a page nor a subtitle file ({kind or "unknown type"})')


def _looks_like_subtitles(data):
    head = data[:4000]
    return (bool(re.search(rb'\d\d:\d\d[:.,]\d\d[,.]?\d* --> ', head)) or b'[Script Info]' in head
            or head.lstrip(b'\xef\xbb\xbf').startswith(b'WEBVTT'))


def _keep(name, url, data):
    text = decode(data)
    del data  # the bytes are not kept anywhere: only the parsed cues
    cues = parse(text, name)
    if not cues:
        raise SubtitleError(f'{name} has no subtitle cues')
    ref = 's' + uuid.uuid4().hex[:6]
    language = guess_language(cues)
    REFS[ref] = {'name': name, 'url': url, 'cues': cues, 'language': language, 'fetched': time.strftime('%H:%M:%S')}
    return {'ref': ref, 'name': name, 'cues': len(cues), 'language': language, 'from': round(cues[0]['start'], 1), 'to': round(cues[-1]['end'], 1),
            'sample': [_cue_text(cue)[:40] for cue in cues[len(cues) // 3:len(cues) // 3 + 3]]}


def parse(text, name=''):
    """Cues ``{n, start, end, lines: [{text, tag}]}`` (the srt-fix format) from SRT, ASS/SSA or WebVTT text."""
    lower = name.lower()
    if lower.endswith(('.ass', '.ssa')) or '[Events]' in text[:200000]:
        return parse_ass(text)
    if lower.endswith('.vtt') or text.lstrip('﻿').startswith('WEBVTT'):
        return parse_vtt(text)
    return srt_fix().parse_srt(text)


ASS_TAG = re.compile(r'\{[^}]*\}')
SKIP_STYLE = re.compile(r'sign|^op|^ed|song|karaoke|kara|title|note|lyrics|romaji|english|eng\b|translation', re.I)


def _ass_time(value):
    hours, minutes, seconds = value.strip().split(':')
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def parse_ass(text):
    """Dialogue events; signs, songs, karaoke and translation styles left out; override tags removed, ``\\N`` a line break."""
    fields, cues = None, []
    in_events = False
    for raw in text.lstrip('﻿').splitlines():
        line = raw.strip()
        if line.startswith('['):
            in_events = line.lower() == '[events]'
            continue
        if not in_events:
            continue
        if line.lower().startswith('format:'):
            fields = [field.strip().lower() for field in line.split(':', 1)[1].split(',')]
            continue
        if not line.lower().startswith('dialogue:') or not fields:
            continue
        values = line.split(':', 1)[1].split(',', len(fields) - 1)
        if len(values) < len(fields):
            continue
        event = dict(zip(fields, (value.strip() if key != 'text' else value for key, value in zip(fields, values))))
        if SKIP_STYLE.search(event.get('style', '')) or event.get('name', '').strip().lower() in ('sign', 'signs', 'op', 'ed'):
            continue
        body = ASS_TAG.sub('', event.get('text', '')).replace('\\N', '\n').replace('\\n', '\n').replace('\\h', ' ')
        rows = [row.strip() for row in body.split('\n') if row.strip() and '♪' not in row]
        if not rows:
            continue
        try:
            start, end = _ass_time(event['start']), _ass_time(event['end'])
        except (KeyError, ValueError):
            continue
        tag = event.get('name') or None
        cues.append({'n': len(cues) + 1, 'start': start, 'end': end, 'lines': [{'text': row, 'tag': tag} for row in rows]})
    cues.sort(key=lambda cue: (cue['start'], cue['n']))
    return cues


VTT_TIME = re.compile(r'(?:(\d+):)?(\d{1,2}):(\d{1,2})\.(\d{1,3})')


def _vtt_seconds(match):
    hours, minutes, seconds, millis = match.groups()
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(millis.ljust(3, '0')) / 1000


def parse_vtt(text):
    cues = []
    for block in re.split(r'\n\s*\n', text.lstrip('﻿').replace('\r\n', '\n')):
        rows = [row for row in block.split('\n') if row.strip()]
        timing = next((index for index, row in enumerate(rows) if '-->' in row), None)
        if timing is None:
            continue
        times = VTT_TIME.findall(rows[timing])
        if len(times) < 2:
            continue
        start, end = (_vtt_seconds(VTT_TIME.match(f'{h}:{m}:{s}.{ms}' if h else f'{m}:{s}.{ms}')) for h, m, s, ms in times[:2])
        lines = [{'text': re.sub(r'<[^>]+>', '', row).strip(), 'tag': None} for row in rows[timing + 1:] if '♪' not in row]
        lines = [line for line in lines if line['text']]
        if lines:
            cues.append({'n': len(cues) + 1, 'start': start, 'end': end, 'lines': lines})
    return cues


def _cue_text(cue):
    """The cue's words, NFKC-normalised (half-width ﾊﾞｲﾄ becomes バイト, ｡ becomes 。) so they compare with the transcript."""
    return unicodedata.normalize('NFKC', ' '.join(line['text'] for line in cue['lines']))


def guess_language(cues):
    counts = {'kana': 0, 'han': 0, 'latin': 0, 'hangul': 0}
    for cue in cues[:400]:
        for char in _cue_text(cue):
            if '぀' <= char <= 'ヿ':
                counts['kana'] += 1
            elif '㐀' <= char <= '鿿':
                counts['han'] += 1
            elif '가' <= char <= '힯':
                counts['hangul'] += 1
            elif char.isascii() and char.isalpha():
                counts['latin'] += 1
    total = sum(counts.values()) or 1
    if counts['kana'] / total > 0.05:
        return 'Japanese'
    if counts['hangul'] / total > 0.3:
        return 'Korean'
    if counts['han'] / total > 0.5:
        return 'Chinese'
    return 'Latin script (English or another language)' if counts['latin'] / total > 0.5 else 'unknown'


# --- alignment ------------------------------------------------------------------------------------------------------------

def get(ref):
    if ref not in REFS:
        raise SubtitleError(f'No subtitles "{ref}" in memory (known: {", ".join(REFS) or "none"}); fetch them again')
    return REFS[ref]


def align(ref, episode, lines):
    """Offsets of the cues against ``lines`` (the episode's current transcript), cached per episode."""
    key = (ref, episode)
    if key in ALIGNED:
        return ALIGNED[key]
    fix = srt_fix()
    cues = get(ref)['cues']
    lines = sorted(lines, key=lambda line: (line['start_time'], line['id']))
    runs, keyed, matched = fix.estimate_offsets(lines, cues)
    share = matched / keyed if keyed else 0.0
    if not runs:
        result = {'ok': False, 'share': round(share, 2), 'runs': [],
                  'note': 'No caption matched the transcript: wrong episode, another language, or the transcript is mostly wrong here. '
                          'Use framewise_subtitles_for_cut with "offset" (seconds to add) after finding one line by hand.'}
    else:
        offsets = fix.cue_offsets(cues, runs)
        result = {'ok': share >= fix.MIN_MATCH_SHARE, 'share': round(share, 2), 'offsets': offsets,
                  'runs': [{'cues': [run['first'] + 1, run['last'] + 1], 'offset': run['offset'], 'spread': run['spread']} for run in runs]}
        if share < fix.MIN_MATCH_SHARE:
            result['note'] = f'Only {share:.0%} of the captions were found in the transcript: probably not this episode\'s file.'
    ALIGNED[key] = result
    return result


def window(ref, episode, lines, start, end, offset=None, pad=1.0):
    """The aligned cues over ``[start, end]`` episode seconds: ``[{from, to, text, tag}]`` in episode seconds."""
    cues = get(ref)['cues']
    if offset is not None:
        shifts = [float(offset)] * len(cues)
        state = {'ok': True, 'manual_offset': float(offset)}
    else:
        state = align(ref, episode, lines)
        if not state.get('offsets'):
            return state, []
        shifts = state['offsets']
    found = []
    for cue, shift in zip(cues, shifts):
        a, b = cue['start'] + shift, cue['end'] + shift
        if b >= start - pad and a <= end + pad:
            found.append({'from': round(a, 2), 'to': round(b, 2), 'text': _cue_text(cue),
                          **({'tag': cue['lines'][0]['tag']} if cue['lines'][0].get('tag') else {})})
    return {key: value for key, value in state.items() if key != 'offsets'}, found


def forget(ref=None):
    """Drop parsed subtitles from memory (all of them without ``ref``). Returns what was dropped."""
    dropped = [ref] if ref else list(REFS)
    for key in dropped:
        REFS.pop(key, None)
    for key in [key for key in ALIGNED if key[0] in dropped]:
        ALIGNED.pop(key, None)
    return dropped


def summary():
    return [{'ref': ref, 'name': item['name'], 'cues': len(item['cues']), 'language': item['language'], 'fetched': item['fetched']}
            for ref, item in REFS.items()]


if __name__ == '__main__':  # a quick manual check: python3 subtitle_refs.py "query"
    import sys
    print(json.dumps(search(' '.join(sys.argv[1:]) or 'Seishun Buta Yarou japanese subtitles'), ensure_ascii=False, indent=1))
