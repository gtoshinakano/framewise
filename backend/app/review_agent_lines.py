"""Transcript repair and voice references for the review agent (docs/review-agent.md, *Transcript and voices*).

The automatic transcript (Qwen3-ASR, ``origin='model'``) has four kinds of mistakes the person used to fix by hand: a wrong
speaker, a line whose edges miss the voice, one line holding several sentences or speakers, and a line the recogniser
wrote in English or romaji although the episode is spoken in Japanese. The agent fixes them on the voices surface with
``retime``, ``split``, ``merge`` and ``rewrite`` (``speaker`` and ``leave`` stay in ``review_agent``), each one undoable
decision of kind ``reviewer_line_edits``. It also keeps the characters' voice references (``character_voice_samples``)
useful for the next transcription: a report of each character's samples and how they behave, and ``add``/``remove``
(kind ``reviewer_voice_refs``).

**A line the person touched is never changed:** any origin but ``model`` (``manual_edit``, ``manual``, ``srt_edit``,
``assistant_edit``) or a speaker the person set (``speaker_source='manual'``). The agent's own revisions keep the
source's ``model`` origin (like the line splitter, D17) with ``evidence_json.reviewer``, so they stay the agent's and a
later run may correct them again. API process only: reload ``video-analyzer``.
"""
import json
import math
import shutil
import uuid

from . import agent_log, line_edit, media, review_agent as ra, structured_results, unregistered, voice_resolver, worker

KIND_LINE_EDITS = 'reviewer_line_edits'
KIND_VOICE_REFS = 'reviewer_voice_refs'
KIND_LINES_CHECKED = 'reviewer_lines_checked'
LINE_ACTIONS = ('retime', 'split', 'merge', 'rewrite', 'remove', 'add', 'pad', 'checked')
COLUMNS = voice_resolver.COLUMNS.replace(' ', '').split(',')

LONG_LINE = 8.0          # seconds: a longer automatic line often holds several sentences or speakers
FRAGMENT = 0.35          # seconds: a shorter line is usually a word cut off its sentence
MAX_SHIFT = 5.0          # a retime moves an edge at most this far (the voice is near the line, never elsewhere)
MAX_MERGE_GAP = 1.5      # seconds of silence at most between two lines merged into one
MAX_MERGED = 15.0        # a merged line stays one breath of speech
MIN_PIECE = 0.15         # each piece of a split keeps at least this much time
MIN_REF_RANGE = 0.6      # a reference range shorter than this embeds badly (line_voices.MIN_CLIP)
REF_TOTAL = (2.0, 60.0)  # the voice_sample job's own limits
MAX_REF_RANGES = 8
CONFUSABLE = 0.65        # samples of two characters this similar can make the transcription swap them


# --- whose line, which language ----------------------------------------------------------------------------------------

def by_person(line):
    """True when the person touched the line (its words, times or speaker): the agent leaves it exactly as it is."""
    def value(key):
        try:
            return line[key]
        except (KeyError, IndexError):
            return None
    return (value('origin') or 'model') != 'model' or (value('speaker_source') or '') == 'manual'


def person_sql(alias=''):
    """``by_person`` as an SQL condition."""
    a = f'{alias}.' if alias else ''
    return f"(COALESCE({a}origin,'model')<>'model' OR COALESCE({a}speaker_source,'')='manual')"


def _kind(char):
    if '぀' <= char <= 'ヿ' or char in 'ー々〆ヶ':
        return 'kana'
    if '㐀' <= char <= '鿿' or '豈' <= char <= '﫿':
        return 'han'
    if '가' <= char <= '힯' or 'ᄀ' <= char <= 'ᇿ':
        return 'hangul'
    if char.isascii() and char.isalpha():
        return 'latin'
    if char.isalpha():
        return 'other'
    return None


def script_counts(text):
    counts = {}
    for char in text or '':
        kind = _kind(char)
        if kind:
            counts[kind] = counts.get(kind, 0) + 1
    return counts


def language_of(counts):
    """The language a set of characters is written in, as far as the script tells: Japanese (any kana), Korean, Chinese
    (han without kana), Latin (English or romaji: the script cannot tell them apart), else None."""
    if not counts:
        return None
    total = sum(counts.values())
    if counts.get('kana', 0) / total >= 0.05 or (counts.get('kana') and counts.get('han')):
        return 'Japanese'
    if counts.get('hangul', 0) / total >= 0.3:
        return 'Korean'
    if counts.get('han', 0) / total >= 0.5:
        return 'Chinese'
    if counts.get('latin', 0) / total >= 0.5:
        return 'Latin'
    return None


def spoken_language(conn, episode_id):
    """The language the episode is spoken in, from the script of its automatic lines (the recogniser writes most lines in
    the spoken language even when it translates some): ``{language, share, lines}``."""
    totals, lines = {}, 0
    for (text,) in conn.execute("SELECT text FROM transcript_segments WHERE episode_id=? AND superseded_by IS NULL AND deleted=0", (episode_id,)):
        language = language_of(script_counts(text))
        if language:
            totals[language] = totals.get(language, 0) + 1
            lines += 1
    if not lines:
        return {'language': None, 'share': 0.0, 'lines': 0}
    language, count = max(totals.items(), key=lambda item: item[1])
    return {'language': None if language == 'Latin' else language, 'share': round(count / lines, 2), 'lines': lines}


def foreign(text, language):
    """True when a line is written in another script than the spoken language (English or romaji in a Japanese episode)."""
    if not language:
        return False
    counts = script_counts(text)
    written = language_of(counts)
    if written is None or written == language:
        return False
    if written == 'Latin':
        return counts.get('latin', 0) >= 2
    return not (language == 'Japanese' and written == 'Chinese')  # a Japanese line can be all kanji


def flags(line, language):
    """Hints for one line (never decisions): what the agent should check by ear."""
    found = []
    seconds = line['end_time'] - line['start_time']
    if foreign(line['text'], language):
        found.append('not_in_spoken_language')
    if seconds > LONG_LINE:
        found.append('long')
    if seconds < FRAGMENT or sum(script_counts(line['text']).values()) <= 1:
        found.append('fragment')
    return found


# --- the episode's transcript to fix ---------------------------------------------------------------------------------------

def transcript_report(conn, episode_id, numbers=None):
    """Every active cut with automatic lines worth a check: handles as in the cut's voices packet, flags and counts.
    Lines the person touched are counted, never listed."""
    language = spoken_language(conn, episode_id)
    cuts = ra.active_cuts(conn, episode_id)
    if numbers is not None:
        wanted = set(numbers)
        cuts = [cut for cut in cuts if cut['cut_index'] + 1 in wanted]
    sequences = ra.sequence_ranges(conn, episode_id)
    rows, totals, person = [], {}, 0
    for cut in cuts:
        lines = ra.current_lines(conn, episode_id, cut['start_time'], cut['end_time'])
        items = []
        for number, line in enumerate(lines, 1):
            if by_person(line):
                person += 1
                continue
            found = flags(line, language['language'])
            if line['start_time'] < cut['start_time'] - ra.EDGE_EPS or line['end_time'] > cut['end_time'] + ra.EDGE_EPS:
                found.append('crosses_cut')
            if found:
                items.append({'line': f'L{number}', 'from': ra._round(line['start_time'] - cut['start_time']),
                              'to': ra._round(line['end_time'] - cut['start_time']), 'text': line['text'][:80], 'flags': found})
                for flag in found:
                    totals[flag] = totals.get(flag, 0) + 1
        if items:
            row = {'cut': cut['cut_index'] + 1, 'lines': items}
            if any(first <= cut['cut_index'] <= last for first, last, _id, _title in sequences):
                row['in_sequence'] = True
            rows.append(row)
    return {'spoken_language': language, 'flag_counts': totals, 'person_lines_left_alone': person, 'cuts': rows,
            'note': 'Flags are hints: hear the cut (framewise_hear) before changing a line. crosses_cut alone is often right '
                    '(a sentence spoken over a cut); a cut in a sequence is left alone.'}


# --- voice that no line covers (missed lines) ------------------------------------------------------------------------------

MISSED_DB = -40.0       # a frame of the voice track louder than this is voice (RMS; the track sits near -88 dB in silence)
MISSED_MIN = 0.35       # seconds of voice, at least, to count as a missed line
MISSED_JOIN = 0.25      # voiced parts closer than this are one stretch
MISSED_SLACK = 0.15     # voice this close to a line's edge belongs to the line


def _ranges(conn, episode_id):
    """The episode's opening/ending/repeat audio ranges: their voices are songs or a repeat, never lines to add."""
    return [(row[0], row[1]) for row in conn.execute(
        'SELECT start_time,end_time FROM episode_audio_ranges WHERE episode_id=? AND suppressed=0', (episode_id,))]


def voice_without_line(conn, episode_id, start, end, lines=None):
    """Stretches of the voice track in [start, end) that no current line covers (the waveform's amber marks):
    ``[{start, end, seconds, peak_db}]`` in episode seconds; [] without a voice track."""
    import numpy as np
    from . import line_padding
    track = line_padding.track_for(conn, episode_id)
    if not track or end - start < MISSED_MIN:
        return []
    env = line_padding.envelope(track, start, end)
    if lines is None:
        lines = ra.current_lines(conn, episode_id, start - 1, end + 1)
    frame = line_padding.FRAME
    times = start + (np.arange(len(env)) + 0.5) * frame
    covered = np.zeros(len(env), dtype=bool)
    for line in lines:
        covered |= (times >= line['start_time'] - MISSED_SLACK) & (times <= line['end_time'] + MISSED_SLACK)
    for a, b in _ranges(conn, episode_id):
        covered |= (times >= a) & (times <= b)
    voiced = (env > MISSED_DB) & ~covered
    found, current = [], None
    for index in np.flatnonzero(voiced):
        t = start + index * frame
        if current and t - current[1] <= MISSED_JOIN:
            current[1] = t + frame
        else:
            if current:
                found.append(current)
            current = [t, t + frame]
    if current:
        found.append(current)
    out = []
    for a, b in found:
        if b - a < MISSED_MIN:
            continue
        i0, i1 = int((a - start) / frame), int((b - start) / frame)
        out.append({'start': round(a, 2), 'end': round(b, 2), 'seconds': round(b - a, 2), 'peak_db': round(float(env[i0:i1].max()), 1)})
    return out


def lines_to_fix(conn, episode_id, start, end, language):
    """Automatic lines of a span that carry a flag other than crossing a cut (the cut table's ``lines_to_fix``)."""
    return sum(1 for line in ra.current_lines(conn, episode_id, start, end) if not by_person(line) and flags(line, language))


# --- line actions ----------------------------------------------------------------------------------------------------------

def _clip(cut, value, name):
    try:
        return round(cut['start_time'] + float(value), 3)
    except (TypeError, ValueError):
        raise ra.Refused(f'{name} must be clip seconds (a number)') from None


def _one_line(lines, action, conn=None):
    value = action.get('line') or action.get('lines')
    if isinstance(value, list):
        if len(value) != 1:
            raise ra.Refused(f"'{action['do']}' works on one line: give line (e.g. \"L3\")")
        value = value[0]
    if not value:
        raise ra.Refused(f"'{action['do']}' needs line (e.g. \"L3\")")
    return ra._line_refs(lines, [value], conn)[0]


def _editable(conn, rows):
    person = [row for row in rows if by_person(row)]
    if person:
        raise ra.Refused('The person fixed ' + ', '.join(f'"{row["text"][:24]}"' for row in person) + ': lines the person touched stay exactly '
                         'as they are (words, times, speaker). Work on the automatic lines around them.')


def _row(conn, line_id):
    return dict(conn.execute(f'SELECT {voice_resolver.COLUMNS},superseded_by,deleted FROM transcript_segments WHERE id=?', (line_id,)).fetchone())


def _reviewer_evidence(row, ctx, action, **extra):
    evidence = ra._load(row.get('evidence_json'), {}) or {}
    evidence['reviewer'] = {'run_id': ctx['run_id'], 'why': str(action.get('why') or '')[:500], **extra,
                            **({'model': ctx['model']} if ctx.get('model') else {}),
                            **({'heard_by': str(action['heard_by'])[:60]} if action.get('heard_by') else {})}
    return json.dumps(evidence, ensure_ascii=False)


def _revise(conn, row, **changes):
    """A new revision of ``row`` with ``changes``; the source is superseded. Returns the new id."""
    new_id = str(uuid.uuid4())
    values = {**{key: row[key] for key in COLUMNS}, **changes, 'id': new_id, 'parent_id': row['id']}
    ra._insert(conn, 'transcript_segments', {key: values[key] for key in COLUMNS})
    conn.execute('UPDATE transcript_segments SET superseded_by=? WHERE id=?', (new_id, row['id']))
    return new_id


def _check_language(text, language, action):
    if language and foreign(text, language) and not action.get('spoken_in_other_language'):
        raise ra.Refused(f'"{text[:40]}" is not written in {language}, the language this episode is spoken in. Write what is said in {language} '
                         '(hear the cut with framewise_hear, or take the line from original subtitles). If the voice really says it in '
                         'another language (a song in English, a loanword phrase), send it again with "spoken_in_other_language": true.')


def _overlaps(conn, episode_id, start, end, skip):
    """Current lines (other than ``skip``) that a span would cover by more than half of themselves."""
    found = []
    for line in ra.current_lines(conn, episode_id, start - 0.01, end + 0.01):
        if line['id'] in skip:
            continue
        shared = min(end, line['end_time']) - max(start, line['start_time'])
        if shared > 0.5 * max(0.05, line['end_time'] - line['start_time']):
            found.append(line)
    return found


def _says_name_check(conn, ctx, character_id, texts, action):
    addressed = [text for text in texts if ra.says_name(conn, character_id, text)]
    if addressed and not action.get('says_own_name'):
        raise ra.Refused(f"{', '.join(repr(text[:30]) for text in addressed)} says {ra._name(conn, ctx['names'], character_id)}'s name: people rarely "
                         'say their own name, so this is usually someone talking to them. Give it to the other person in the scene, or send '
                         '"says_own_name": true if you heard them say it about themselves.')


def line_action(conn, ctx, action, language):
    """``retime``, ``split``, ``merge``, ``rewrite`` or ``remove`` on one cut's lines (``ctx`` from ``review_agent.apply``)."""
    cut = ctx['cut']
    do = action['do']
    lines = ra.current_lines(conn, cut['episode_id'], cut['start_time'], cut['end_time'])
    if do == 'merge':
        return _merge(conn, ctx, action, lines, language)
    if do == 'remove':
        return _remove(conn, ctx, action, lines)
    if do == 'add':
        return _add(conn, ctx, action, lines, language)
    if do == 'pad':
        return _pad(conn, ctx, action, lines)
    if do == 'checked':
        return _checked(conn, ctx, action, lines)
    line = _one_line(lines, action, conn)
    _editable(conn, [line])
    row = _row(conn, line['id'])
    if do == 'retime':
        return _retime(conn, ctx, action, row)
    if do == 'rewrite':
        return _rewrite(conn, ctx, action, row, language)
    return _split(conn, ctx, action, row, language)


def _retime(conn, ctx, action, row):
    cut = ctx['cut']
    start = _clip(cut, action.get('from'), 'from') if action.get('from') is not None else row['start_time']
    end = _clip(cut, action.get('to'), 'to') if action.get('to') is not None else row['end_time']
    if end - start < 0.1:
        raise ra.Refused('A line lasts at least 0.1 s: "to" must come after "from"')
    if max(abs(start - row['start_time']), abs(end - row['end_time'])) > MAX_SHIFT and not action.get('far'):
        raise ra.Refused(f'That moves an edge more than {MAX_SHIFT:g} s. The voice of a line is near where the recogniser put it; if you heard it '
                         'elsewhere, the words may belong to another line. Send "far": true only after hearing it there.')
    if abs(start - row['start_time']) < 0.02 and abs(end - row['end_time']) < 0.02:
        raise ra.Refused('Those are the line\'s times already')
    covered = _overlaps(conn, row['episode_id'], start, end, {row['id']})
    if covered and not action.get('overlap_ok'):
        raise ra.Refused('The new times cover ' + ', '.join(f'"{line["text"][:20]}"' for line in covered) + ' (another line). Two people can talk at '
                         'once; if you heard that, send "overlap_ok": true. Otherwise stop at the other line.')
    duration = conn.execute('SELECT duration FROM episodes WHERE id=?', (row['episode_id'],)).fetchone()[0]
    if start < 0 or (duration and end > duration + 0.01):
        raise ra.Refused('The times run past the episode')
    new_id = _revise(conn, row, start_time=start, end_time=end, words_json=None,
                     evidence_json=_reviewer_evidence(row, ctx, action, retimed_from=[row['start_time'], row['end_time']]))
    structured_results.invalidate_transcript(conn, row['episode_id'], min(start, row['start_time']), max(end, row['end_time']), reason='Line timing changed')
    return _log_edit(conn, ctx, action, 'retime', [row], [new_id],
                     f'Retimed "{row["text"][:30]}" {_t(cut, row["start_time"])}–{_t(cut, row["end_time"])} → {_t(cut, start)}–{_t(cut, end)}')


def _rewrite(conn, ctx, action, row, language):
    text = str(action.get('text') or '').strip()
    if not text:
        raise ra.Refused("'rewrite' needs text: the words as spoken")
    if text == row['text'].strip():
        raise ra.Refused('That is the line\'s text already')
    _check_language(text, language, action)
    same = ''.join(text.split()) == ''.join(row['text'].split())
    new_id = _revise(conn, row, text=text, words_json=row['words_json'] if same else None,
                     evidence_json=_reviewer_evidence(row, ctx, action, rewrote_from=row['text']))
    structured_results.invalidate_transcript(conn, row['episode_id'], row['start_time'], row['end_time'], reason='Line text changed')
    return _log_edit(conn, ctx, action, 'rewrite', [row], [new_id], f'Rewrote "{row["text"][:30]}" as "{text[:40]}"')


def _split(conn, ctx, action, row, language):
    cut = ctx['cut']
    at = action.get('at')
    at = [at] if isinstance(at, (int, float, str)) else list(at or [])
    texts = action.get('texts') or action.get('parts')
    if not at or not isinstance(texts, list):
        raise ra.Refused("'split' needs at (clip seconds where each new line starts, e.g. [3.2]) and texts (one per piece, e.g. [\"…\", \"…\"])")
    texts = [str(item.get('text') if isinstance(item, dict) else item or '').strip() for item in texts]
    moments = [_clip(cut, value, 'at') for value in at]
    if len(texts) != len(moments) + 1:
        raise ra.Refused(f'{len(moments)} split point(s) make {len(moments) + 1} pieces: give {len(moments) + 1} texts')
    if any(not text for text in texts):
        raise ra.Refused('Every piece needs its words')
    edges = [row['start_time'], *moments, row['end_time']]
    if any(b - a < MIN_PIECE for a, b in zip(edges, edges[1:])):
        raise ra.Refused(f'Split points must lie inside the line ({_t(cut, row["start_time"])} to {_t(cut, row["end_time"])}), in order, '
                         f'each piece at least {MIN_PIECE:g} s long')
    squashed = ''.join(''.join(texts).split())
    if squashed != ''.join(row['text'].split()):
        if not action.get('rewritten'):
            raise ra.Refused('The pieces do not spell the line\'s text. A split keeps the words (put each word in its piece); to change words '
                             'as well (the line was in English or misheard), send "rewritten": true and write every piece as it is spoken.')
        for text in texts:
            _check_language(text, language, action)
    speakers = action.get('speakers')
    character_ids = None
    if speakers is not None:
        if not isinstance(speakers, list) or len(speakers) != len(texts):
            raise ra.Refused(f'speakers gives one character (or null: left for the speakers stage unless a person set the line\'s speaker) per piece: {len(texts)} entries')
        character_ids = [ra.resolve_character(conn, cut['project_id'], cut['episode_id'], value, cut=cut, action=action) if value else None
                         for value in speakers]
        for character_id, text in zip(character_ids, texts):
            if character_id:
                _says_name_check(conn, ctx, character_id, [text], action)
    current, made = row['id'], []
    try:
        for index, moment in enumerate(moments):
            rest = texts[index + 1:]
            right_text = ''.join(rest) if language in ('Japanese', 'Chinese') else ' '.join(rest)
            left, right = line_edit.split(conn, current, moment, texts[index], right_text, origin=row['origin'] or 'model')
            made.append(left)
            current = right
        made.append(current)
    except line_edit.LineEditError as exc:
        raise ra.Refused(exc.message) from None
    note = _reviewer_evidence(row, ctx, action, split_from=row['text'])
    for index, piece in enumerate(made):
        changes = {'evidence_json': note}
        if character_ids and character_ids[index]:
            changes.update(character_context_id=character_ids[index], speaker_source=agent_log.AGENT, confidence='high')
        elif len(made) > 1 and row['character_context_id'] and (row['speaker_source'] or '') not in ('manual', agent_log.AGENT, 'left_unknown'):
            # one automatic guess for a whole exchange (Episode 4 cut 43: Kippei, Yuzuyu and the teacher all became Misako):
            # a piece without a named speaker is asked again in the speakers stage
            changes.update(character_context_id=None, speaker_source=None, confidence=None)
        conn.execute(f"UPDATE transcript_segments SET {','.join(f'{key}=?' for key in changes)} WHERE id=?", [*changes.values(), piece])
    who = ''
    if character_ids:
        who = ' (' + ', '.join(ra._name(conn, ctx['names'], cid) if cid else 'kept' for cid in character_ids) + ')'
    return _log_edit(conn, ctx, action, 'split', [row], made, f'Split "{row["text"][:30]}" into {len(made)} lines at '
                     + ', '.join(_t(cut, moment) for moment in moments) + who)


def _remove(conn, ctx, action, lines):
    """Delete automatic lines that are not speech: the recogniser's loops over silence or music, words in a song the
    transcription should have masked, a line nobody says. A deletion revision (``deleted=1``) like the editor's Delete."""
    rows = ra._line_refs(lines, action.get('lines') or action.get('line') or [], conn)
    if not rows:
        raise ra.Refused("'remove' needs lines: [\"L4\"], the lines that are not speech")
    if len(str(action.get('why') or '').strip()) < 12:
        raise ra.Refused('Say in "why" what you heard there (e.g. "vocal activity 0% under it, Whisper heard nothing: a loop over silence"). '
                         'A line with a voice under it is retimed or rewritten, never removed')
    _editable(conn, rows)
    sources = [_row(conn, line['id']) for line in rows]
    made = [_revise(conn, row, evidence_json=_reviewer_evidence(row, ctx, action, removed=True)) for row in sources]
    conn.executemany('UPDATE transcript_segments SET deleted=1 WHERE id=?', [(line_id,) for line_id in made])
    structured_results.invalidate_transcript(conn, sources[0]['episode_id'], min(row['start_time'] for row in sources),
                                             max(row['end_time'] for row in sources), reason='Line removed')
    return _log_edit(conn, ctx, action, 'remove', sources, made, 'Removed ' + ', '.join(f'"{row["text"][:30]}"' for row in sources))


def _add(conn, ctx, action, lines, language):
    """A line the transcription missed: voice under it (the voices packet's ``voice_without_line``) and words heard by
    ``framewise_hear``. Saved as an automatic line (origin ``model``, model ``review-agent``), wrapped in its voice."""
    from . import line_padding
    cut = ctx['cut']
    text = str(action.get('text') or '').strip()
    if not text:
        raise ra.Refused("'add' needs text: the words heard there, in the spoken language")
    _check_language(text, language, action)
    if action.get('from') is None or action.get('to') is None:
        raise ra.Refused("'add' needs from and to (clip seconds), e.g. the voice_without_line stretch")
    start, end = _clip(cut, action['from'], 'from'), _clip(cut, action['to'], 'to')
    # A short interjection (「あ！」) is a real line: the voice track wraps it below (padding), so only nonsense is refused.
    if end - start < (0.2 if action.get('exact') else 0.05):
        raise ra.Refused('A line lasts at least 0.2 s (0.05 s when it is wrapped in its voice)')
    if end - start > MAX_MERGED:
        raise ra.Refused(f'A line lasts at most {MAX_MERGED:g} s: add one line per sentence')
    if len(str(action.get('why') or '').strip()) < 8:
        raise ra.Refused('Say in "why" what you heard there (e.g. "voice 1.2 s without a line, Whisper heard 「…」")')
    import difflib
    import re as _re

    def core(value):
        return _re.sub(r'[\s、。,.!?！？ー〜~…・「」]', '', value or '')
    for other in ra.current_lines(conn, cut['episode_id'], start - 8, end + 8):
        a, b = core(text), core(other['text'])
        if len(a) >= 4 and len(b) >= 4 and (a in b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.6):
            raise ra.Refused(f'That is already the line "{other["text"][:30]}" at {other["start_time"] - cut["start_time"]:.2f}–'
                             f'{other["end_time"] - cut["start_time"]:.2f} s (clip): one sentence is one line. Retime that line to '
                             'cover this voice instead of adding a copy.')
    covered = _overlaps(conn, cut['episode_id'], start, end, set())
    if covered and not action.get('overlap_ok'):
        raise ra.Refused('That span already holds ' + ', '.join(f'"{line["text"][:20]}"' for line in covered) + ': retime or rewrite that '
                         'line instead, or send "overlap_ok": true if two people really talk at once')
    character_id = None
    if action.get('character'):
        character_id = ra.resolve_character(conn, cut['project_id'], cut['episode_id'], action['character'], cut=cut, action=action)
        _says_name_check(conn, ctx, character_id, [text], action)
    new_id = str(uuid.uuid4())
    evidence = {'reviewer': {'run_id': ctx['run_id'], 'why': str(action.get('why') or '')[:500], 'added': True,
                             **({'model': ctx['model']} if ctx.get('model') else {})}}
    row = {'id': new_id, 'episode_id': cut['episode_id'], 'start_time': start, 'end_time': end, 'text': text, 'speaker_label': '',
           'character_context_id': character_id, 'origin': 'model', 'model_id': 'review-agent', 'job_id': None, 'parent_id': None,
           'words_json': None, 'speaker_source': agent_log.AGENT if character_id else None, 'confidence': 'high' if character_id else None,
           'evidence_json': json.dumps(evidence, ensure_ascii=False)}
    ra._insert(conn, 'transcript_segments', {key: row[key] for key in COLUMNS})
    track = line_padding.track_for(conn, cut['episode_id'])
    if track and not action.get('exact'):
        around = [dict(line) for line in ra.current_lines(conn, cut['episode_id'], start - 5, end + 5)]
        changes, _ = line_padding.wrap(around, track, editable=lambda line: line['id'] == new_id, trusted={new_id})
        if new_id in changes:
            conn.execute('UPDATE transcript_segments SET start_time=?,end_time=? WHERE id=?', (*changes[new_id][:2], new_id))
            start, end = changes[new_id][:2]
    structured_results.invalidate_transcript(conn, cut['episode_id'], start, end, reason='Line added')
    made = _row(conn, new_id)
    return ra._log(conn, ctx, kind=KIND_LINE_EDITS, table='transcript_segments', target=new_id,
                   before={'rows': []}, after={'action': 'add', 'sources': [], 'created': [new_id]}, why=action.get('why'),
                   summary=f'Added "{text[:40]}" {_t(cut, made["start_time"])}–{_t(cut, made["end_time"])}')


def _pad(conn, ctx, action, lines):
    """Wrap the cut's automatic lines (or the ones named) in their voice with the app's padding (``line_padding``)."""
    from . import line_padding
    cut = ctx['cut']
    track = line_padding.track_for(conn, cut['episode_id'])
    if not track:
        raise ra.Refused('The episode has no voice track yet: it is being separated or was never separated. Skip padding for now')
    wanted = {line['id'] for line in ra._line_refs(lines, action.get('lines'), conn)} if action.get('lines') else {line['id'] for line in lines}
    around = ra.current_lines(conn, cut['episode_id'], cut['start_time'] - 5, cut['end_time'] + 5)
    changes, _ = line_padding.wrap(around, track, editable=lambda line: line['id'] in wanted and not by_person(line))
    if not changes:
        raise ra.Refused('Every line there already wraps its voice (or has none under it): nothing to pad')
    sources, made = [], []
    for line_id, (start, end, onset, offset) in changes.items():
        row = _row(conn, line_id)
        made.append(_revise(conn, row, start_time=start, end_time=end,
                            evidence_json=_reviewer_evidence(row, ctx, action, padded_from=[row['start_time'], row['end_time']], voice=[onset, offset])))
        sources.append(row)
    return _log_edit(conn, ctx, action, 'pad', sources, made, f'Wrapped {len(made)} line(s) in their voice')


def _merge(conn, ctx, action, lines, language):
    cut = ctx['cut']
    rows = ra._line_refs(lines, action.get('lines') or [], conn)
    if len(rows) < 2:
        raise ra.Refused("'merge' needs lines: two or more neighbouring lines, e.g. [\"L2\", \"L3\"]")
    _editable(conn, rows)
    rows.sort(key=lambda line: (line['start_time'], line['id']))
    order = [line['id'] for line in sorted(lines, key=lambda line: (line['start_time'], line['id']))]
    positions = sorted(order.index(line['id']) for line in rows)
    if positions != list(range(positions[0], positions[0] + len(rows))):
        raise ra.Refused('Merge only neighbouring lines: another line lies between them')
    gaps = [b['start_time'] - a['end_time'] for a, b in zip(rows, rows[1:])]
    if max(gaps) > MAX_MERGE_GAP:
        raise ra.Refused(f'There are {max(gaps):.1f} s of silence between them: two lines that far apart are two lines')
    if rows[-1]['end_time'] - rows[0]['start_time'] > MAX_MERGED:
        raise ra.Refused(f'The merged line would last over {MAX_MERGED:g} s; keep sentences as separate lines')
    joined = ''
    for line in rows:
        joined = line_edit.join_text(joined, line['text'].strip()) if joined else line['text'].strip()
    text = str(action.get('text') or '').strip() or joined
    if text != joined:
        _check_language(text, language, action)
    speakers = {line['character_context_id'] for line in rows}
    character = action.get('character')
    if character:
        character_id = ra.resolve_character(conn, cut['project_id'], cut['episode_id'], character, cut=cut, action=action)
        _says_name_check(conn, ctx, character_id, [text], action)
    elif len(speakers) == 1:
        character_id = rows[0]['character_context_id']
    else:
        raise ra.Refused('These lines have different speakers: merge lines of one person, or say who speaks the merged line with "character"')
    labels = {line['speaker_label'] for line in rows}
    same = len(speakers) == 1 and character_id in speakers
    try:
        new_id = line_edit.merge(conn, cut['episode_id'], [line['id'] for line in rows], text, rows[0]['speaker_label'] if len(labels) == 1 else None,
                                 character_id, origin='model', speaker_source=agent_log.AGENT, confidence='high')
    except line_edit.LineEditError as exc:
        raise ra.Refused(exc.message) from None
    changes = {'evidence_json': _reviewer_evidence(_row(conn, rows[0]['id']), ctx, action, merged_from=[line['text'] for line in rows])}
    if not same:
        changes.update(speaker_source=agent_log.AGENT, confidence='high')
    conn.execute(f"UPDATE transcript_segments SET {','.join(f'{key}=?' for key in changes)} WHERE id=?", [*changes.values(), new_id])
    return _log_edit(conn, ctx, action, 'merge', [_row(conn, line['id']) for line in rows], [new_id],
                     f'Merged {len(rows)} lines into "{text[:40]}"')


def _t(cut, moment):
    return f'{moment - cut["start_time"]:.2f}s'


def checked_print(conn, episode_id, cut, lines=None):
    """What the agent saw when it checked a cut's lines: the current line ids and the voice stretches no line covers.
    Any edit (a new revision id) or a new stretch changes it, so the cut is checked again."""
    import hashlib
    lines = ra.current_lines(conn, episode_id, cut['start_time'], cut['end_time']) if lines is None else lines
    missed = voice_without_line(conn, episode_id, cut['start_time'], cut['end_time'], lines)
    text = '|'.join(sorted(line['id'] for line in lines)) + '#' + '|'.join(f"{p['start']:.1f}-{p['end']:.1f}" for p in missed)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def last_checked(conn, cut_id):
    row = conn.execute("""SELECT after_json FROM agent_decisions WHERE cut_id=? AND kind=? AND undone_at IS NULL
        ORDER BY created_at DESC, rowid DESC LIMIT 1""", (cut_id, KIND_LINES_CHECKED)).fetchone()
    return (ra._load(row['after_json'], {}) or {}).get('print') if row else None


def _checked(conn, ctx, action, lines):
    """The agent listened and every flagged line and voice stretch of the cut is right as it is (a short real word, a
    breath, music): remembered until the lines or the voice track change, so the cut leaves the worklist."""
    if len(str(action.get('why') or '').strip()) < 8:
        raise ra.Refused('Say in "why" what you checked (e.g. "「何？」 is a real short word; the 0.5 s stretch is a breath")')
    cut = ctx['cut']
    stamp = checked_print(conn, cut['episode_id'], cut, lines)
    return ra._log(conn, ctx, kind=KIND_LINES_CHECKED, table='cuts', target=cut['id'], before={}, after={'print': stamp},
                   why=action.get('why'), summary=f"Lines of cut {cut['cut_index'] + 1} checked: {str(action.get('why'))[:200]}")


agent_log.UNDO_KINDS[KIND_LINES_CHECKED] = lambda conn, decision: None  # only a note: undoing it puts the cut back on the list


def _log_edit(conn, ctx, action, what, sources, created, summary):
    return ra._log(conn, ctx, kind=KIND_LINE_EDITS, table='transcript_segments', target=sources[0]['id'],
                   before={'rows': [{key: source[key] for key in ('id', 'start_time', 'end_time', 'text', 'character_context_id', 'speaker_source')}
                                    for source in sources]},
                   after={'action': what, 'sources': [source['id'] for source in sources], 'created': created},
                   why=action.get('why'), summary=summary[:500])


def undo_line_edits(conn, decision):
    """Put the source lines back while every line the edit made is still current and unchanged."""
    after = ra._load(decision['after_json'], {}) or {}
    created, sources = after.get('created') or [], after.get('sources') or []
    removal = after.get('action') in ('remove', 'pad')  # one made line per source line
    rows = [conn.execute('SELECT * FROM transcript_segments WHERE id=?', (line_id,)).fetchone() for line_id in created]
    if any(row is None or row['superseded_by'] or (row['deleted'] and after.get('action') != 'remove') for row in rows):
        raise agent_log.UndoConflict('A line this edit made changed since (edited, split or removed); undo would overwrite that')
    if after.get('action') == 'add':
        for row in rows:
            gone = str(uuid.uuid4())
            ra._insert(conn, 'transcript_segments', {**{key: row[key] for key in COLUMNS}, 'id': gone, 'parent_id': row['id']})
            conn.execute('UPDATE transcript_segments SET deleted=1 WHERE id=?', (gone,))
            conn.execute('UPDATE transcript_segments SET superseded_by=? WHERE id=?', (gone, row['id']))
            structured_results.invalidate_transcript(conn, decision['episode_id'], row['start_time'], row['end_time'], reason='Line edit undone')
        return
    restored = []
    for index, source_id in enumerate(sources):
        source = conn.execute(f'SELECT {voice_resolver.COLUMNS} FROM transcript_segments WHERE id=?', (source_id,)).fetchone()
        if source is None:
            raise agent_log.UndoConflict('The original line is gone')
        new_id = str(uuid.uuid4())
        parent = created[index] if removal else created[0]  # a removal: each tombstone gives its own line back
        ra._insert(conn, 'transcript_segments', {**{key: source[key] for key in COLUMNS}, 'id': new_id, 'parent_id': parent})
        restored.append(new_id)
    for index, row in enumerate(rows):
        conn.execute('UPDATE transcript_segments SET superseded_by=? WHERE id=?', (restored[index] if removal else restored[0], row['id']))
    times = [row['start_time'] for row in rows] + [row['end_time'] for row in rows]
    before = (ra._load(decision['before_json'], {}) or {}).get('rows') or []
    times += [item['start_time'] for item in before] + [item['end_time'] for item in before]
    structured_results.invalidate_transcript(conn, decision['episode_id'], min(times), max(times), reason='Line edit undone')


agent_log.UNDO_KINDS[KIND_LINE_EDITS] = undo_line_edits


# --- voice references ------------------------------------------------------------------------------------------------------

def _vector(text):
    try:
        values = json.loads(text) if isinstance(text, str) else text
    except ValueError:
        return None
    if not values or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        return None
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values] if norm else None


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b)) if a and b and len(a) == len(b) else None


def _sample_vectors(row):
    """The sample's whole embedding and its per-range embeddings (when saved)."""
    vectors = [vector for vector in [_vector(row['embedding_json'])] if vector]
    for item in ra._load(row['range_embeddings_json'], []) or []:
        vector = _vector(item.get('embedding') if isinstance(item, dict) else None)
        if vector:
            vectors.append(vector)
    return vectors


def reviewer_samples(conn, episode_ids=None):
    """Sample ids the review agent added (live decisions), whatever episode they were made in."""
    found = set()
    for (after,) in conn.execute("SELECT after_json FROM agent_decisions WHERE kind=? AND undone_at IS NULL", (KIND_VOICE_REFS,)):
        data = ra._load(after, {}) or {}
        if data.get('action') == 'add' and data.get('sample_id'):
            found.add(data['sample_id'])
    return found


def voice_references(conn, episode_id, character=None):
    """Per character of the project: their voice samples and how they behave, and lines of this episode that would make a
    good new sample. Similarities are cosines of the stored Community-1 embeddings (the transcription's own model)."""
    episode = ra.episode_row(conn, episode_id)
    project_id = episode['project_id']
    characters = [dict(row) for row in conn.execute(f"""SELECT ci.id,ci.title FROM context_items ci WHERE ci.project_id=? AND ci.kind='character'
        AND {unregistered.not_card('ci')} ORDER BY ci.title""", (project_id,))]
    names = {row['id']: row['title'] for row in characters}
    samples = [dict(row) for row in conn.execute("""SELECT v.id,v.character_context_id,v.episode_id,v.start_time,v.end_time,v.ranges_json,v.source_filename,
        v.embedding_json,v.range_embeddings_json,v.created_at,e.title AS episode_title FROM character_voice_samples v JOIN context_items ci ON ci.id=v.character_context_id
        LEFT JOIN episodes e ON e.id=v.episode_id WHERE ci.project_id=? ORDER BY v.created_at""", (project_id,))]
    mine = reviewer_samples(conn)
    vectors = {sample['id']: _sample_vectors(sample) for sample in samples}
    by_character = {}
    for sample in samples:
        by_character.setdefault(sample['character_context_id'], []).append(sample)
    # This episode's lines: who the voice match picked, and where a later decision gave the line to someone else.
    stats = {}
    for row in conn.execute(f"""SELECT t.character_context_id AS now,t.speaker_source AS now_source,p.character_context_id AS was,p.speaker_source AS was_source,
            t.start_time,t.end_time FROM transcript_segments t LEFT JOIN transcript_segments p ON p.id=t.parent_id
            WHERE t.episode_id=? AND t.superseded_by IS NULL AND t.deleted=0""", (episode_id,)):
        if row['now'] and row['now_source'] in ('voice', 'voice_padded'):
            stats.setdefault(row['now'], {}).setdefault('settled_by_voice', 0)
            stats[row['now']]['settled_by_voice'] += 1
        if row['was'] and row['was_source'] in ('voice', 'voice_padded') and row['now'] != row['was'] and row['now_source'] in ('manual', 'agent'):
            stats.setdefault(row['was'], {}).setdefault('voice_picked_wrongly', 0)
            stats[row['was']]['voice_picked_wrongly'] += 1
        if row['now'] and row['now_source'] in ('manual', 'agent'):
            entry = stats.setdefault(row['now'], {})
            entry['confirmed_seconds'] = round(entry.get('confirmed_seconds', 0) + row['end_time'] - row['start_time'], 1)
    wanted = None
    if character:
        wanted = ra.resolve_character(conn, project_id, episode_id, character, create_card=False)
    out = []
    for item in characters:
        if wanted and item['id'] != wanted:
            continue
        own = by_character.get(item['id'], [])
        entry = {'character': item['title'], 'samples': []}
        for sample in own:
            ranges = ra._load(sample['ranges_json'], []) or ([] if sample['source_filename'] else [{'start_time': sample['start_time'], 'end_time': sample['end_time']}])
            view = {'sample': sample['id'], 'episode': sample['episode_title'] or ('upload' if sample['source_filename'] else None),
                    'seconds': round(sum(r['end_time'] - r['start_time'] for r in ranges), 1) if ranges else None,
                    'ranges': [[round(r['start_time'], 2), round(r['end_time'], 2)] for r in ranges][:MAX_REF_RANGES],
                    'made_by': 'reviewer' if sample['id'] in mine else 'person', 'created': sample['created_at']}
            if sample['source_filename']:
                view['file'] = sample['source_filename']
            mine_vectors = vectors.get(sample['id']) or []
            others_same = [v for other in own if other['id'] != sample['id'] for v in vectors.get(other['id']) or []]
            if mine_vectors and others_same:
                view['like_own_other_samples'] = round(max(_cos(a, b) for a in mine_vectors for b in others_same), 3)
            nearest = None
            for other in samples:
                if other['character_context_id'] == item['id']:
                    continue
                for a in mine_vectors:
                    for b in vectors.get(other['id']) or []:
                        value = _cos(a, b)
                        if value is not None and (nearest is None or value > nearest[1]):
                            nearest = (other['character_context_id'], value)
            if nearest:
                view['nearest_other'] = {'character': names.get(nearest[0], '?'), 'similarity': round(nearest[1], 3)}
                own_best = view.get('like_own_other_samples')
                if nearest[1] >= CONFUSABLE or (own_best is not None and nearest[1] >= own_best):
                    view['warning'] = (f"sounds as much like {names.get(nearest[0], '?')} as like {item['title']}: the transcription may give one's lines "
                                       'to the other. Listen to it; replace it with a cleaner range if it holds another voice, music or a shout.')
            entry['samples'].append(view)
        line_stats = stats.get(item['id'])
        if line_stats:
            entry['this_episode'] = line_stats
        if not own:
            entry['note'] = 'no voice sample: the transcription cannot recognise this voice'
        if len(own) < 2 or (line_stats or {}).get('voice_picked_wrongly'):
            candidates = reference_candidates(conn, episode_id, item['id'])
            if candidates:
                entry['candidate_lines'] = candidates
        if own or line_stats:
            out.append(entry)
    return {'episode': episode['title'], 'characters': out,
            'note': ('Samples are project-wide; the next transcription scores every line against them (a line is settled at a score of '
                     '0.45 with a 0.06 lead). Add a sample from lines of one clear voice (2 to 60 s in all, no other voice, music or effects '
                     'over it); remove one that holds another voice or sounds like another character. candidate_lines are lines '
                     'whose speaker a person or you settled.')}


def reference_candidates(conn, episode_id, character_id, limit=8):
    """Lines of one character, settled by the person or the agent, with no other line over them: good sample ranges."""
    rows = [dict(row) for row in conn.execute("""SELECT id,start_time,end_time,text FROM transcript_segments WHERE episode_id=? AND superseded_by IS NULL
        AND deleted=0 AND character_context_id=? AND speaker_source IN ('manual','agent') AND end_time-start_time>=? ORDER BY end_time-start_time DESC LIMIT 60""",
                                         (episode_id, character_id, max(MIN_REF_RANGE, 1.0)))]
    found = []
    for row in rows:
        if any(other['id'] != row['id'] for other in ra.current_lines(conn, episode_id, row['start_time'] + 0.05, row['end_time'] - 0.05)):
            continue
        cut = conn.execute('SELECT cut_index FROM cuts WHERE episode_id=? AND active=1 AND start_time<=? AND end_time>? ORDER BY cut_index LIMIT 1',
                           (episode_id, row['start_time'], row['start_time'])).fetchone()
        found.append({'line_id': row['id'], 'cut': cut['cut_index'] + 1 if cut else None, 'from': round(row['start_time'], 2),
                      'to': round(row['end_time'], 2), 'text': row['text'][:60]})
        if len(found) >= limit:
            break
    return found


def apply_references(conn, episode_id, actions, *, run_id=None, model=None, dry_run=False):
    """``add {character, lines|ranges}`` and ``remove {sample}`` on the project's voice samples. Returns
    ``{applied, refused, after_commit}``; ``after_commit`` lists files the caller deletes once the transaction committed."""
    if not isinstance(actions, list) or not actions:
        raise ra.Refused('Give a list of actions')
    episode = _episode(conn, episode_id)
    if run_id and not conn.execute('SELECT 1 FROM agent_runs WHERE id=? AND episode_id=?', (run_id, episode_id)).fetchone():
        raise ra.Refused('That agent run is not one of this episode')
    ctx = {'episode': episode, 'run_id': run_id, 'model': model, 'dry_run': dry_run, 'after_commit': []}
    applied, refused = [], []
    for action in actions:
        action = ra.flatten_action(action)
        if not isinstance(action, dict) or action.get('do') not in ('add', 'remove'):
            refused.append({'action': action, 'reason': 'Each action is {"do": "add", "character": "Name", "lines": ["<line id>", …]} or '
                            '{"do": "remove", "sample": "<sample id>", "why": "…"}'})
            continue
        conn.execute('SAVEPOINT reviewer_reference')
        try:
            decision = (_add_reference if action['do'] == 'add' else _remove_reference)(conn, ctx, action)
        except (ra.Refused, KeyError) as exc:
            conn.execute('ROLLBACK TO reviewer_reference')
            refused.append({'action': action, 'reason': str(exc.args[0]) if exc.args else 'refused'})
        else:
            applied.append({'action': action, **decision})
        conn.execute('RELEASE reviewer_reference')
    return {'applied': applied, 'refused': refused, 'after_commit': [] if dry_run else ctx['after_commit']}


def _episode(conn, episode_id):
    row = conn.execute('SELECT id,project_id,title,has_audio,duration FROM episodes WHERE id=?', (episode_id,)).fetchone()
    if row is None:
        raise KeyError('episode')
    return dict(row)


def _reference_character(conn, episode, value):
    character_id = ra.resolve_character(conn, episode['project_id'], episode['id'], value, create_card=False)
    row = conn.execute('SELECT id,title,unregistered FROM context_items WHERE id=?', (character_id,)).fetchone()
    if unregistered.is_card(row):
        raise ra.Refused('An Unregistered card stands for different people: it never has a voice sample')
    return row


def _log_reference(conn, ctx, *, target, before, after, summary, why):
    return agent_log.record(conn, episode_id=ctx['episode']['id'], run_id=ctx['run_id'], kind=KIND_VOICE_REFS, tier=ra.TIER,
                            target_table='character_voice_samples', target_id=target, before=before, after=after,
                            evidence={**({'why': why} if why else {}), **({'model': ctx['model']} if ctx.get('model') else {})}, summary=summary[:500])


def _add_reference(conn, ctx, action):
    episode = ctx['episode']
    if not action.get('character'):
        raise ra.Refused("'add' needs character")
    character = _reference_character(conn, episode, action['character'])
    if not episode['has_audio']:
        raise ra.Refused('This episode has no audio')
    ranges, texts = [], []
    for value in action.get('lines') or []:
        row = conn.execute('SELECT * FROM transcript_segments WHERE id=? AND episode_id=?', (str(value), episode['id'])).fetchone()
        if row is None or row['superseded_by'] or row['deleted']:
            raise ra.Refused(f'{value} is not a current line of this episode (use the line ids from candidate_lines or the voices packet)')
        if row['character_context_id'] != character['id']:
            raise ra.Refused(f'"{row["text"][:30]}" is not {character["title"]}\'s line: give it to them first (voices surface), or pick their own lines')
        if _overlaps(conn, episode['id'], row['start_time'], row['end_time'], {row['id']}):
            raise ra.Refused(f'Another line is spoken over "{row["text"][:30]}": a sample must hold one voice only')
        ranges.append({'start_time': round(row['start_time'], 3), 'end_time': round(row['end_time'], 3)})
        texts.append(row['text'][:40])
    for value in action.get('ranges') or []:
        try:
            start, end = (float(value[0]), float(value[1])) if isinstance(value, (list, tuple)) else (float(value['from']), float(value['to']))
        except (KeyError, TypeError, ValueError, IndexError):
            raise ra.Refused('ranges are [from, to] in episode seconds') from None
        ranges.append({'start_time': round(start, 3), 'end_time': round(end, 3)})
    if not ranges:
        raise ra.Refused("'add' needs lines (ids of the character's own lines) or ranges ([from, to] episode seconds)")
    if len(ranges) > MAX_REF_RANGES:
        raise ra.Refused(f'At most {MAX_REF_RANGES} ranges per sample')
    ranges.sort(key=lambda r: r['start_time'])
    if any(r['end_time'] - r['start_time'] < MIN_REF_RANGE for r in ranges):
        raise ra.Refused(f'Every range lasts at least {MIN_REF_RANGE:g} s (shorter ones embed badly)')
    if any(a['end_time'] > b['start_time'] for a, b in zip(ranges, ranges[1:])):
        raise ra.Refused('The ranges overlap')
    total = sum(r['end_time'] - r['start_time'] for r in ranges)
    if not REF_TOTAL[0] <= total <= REF_TOTAL[1] or (episode['duration'] and ranges[-1]['end_time'] > episode['duration']):
        raise ra.Refused(f'A sample holds {REF_TOTAL[0]:g} to {REF_TOTAL[1]:g} s of the episode in all (these hold {total:.1f} s)')
    if ctx['dry_run']:
        return {'would_queue': {'character': character['title'], 'seconds': round(total, 1), 'ranges': ranges}}
    job_id = worker.enqueue_in(conn, episode['id'], 'voice_sample', {'character_context_id': character['id'], 'ranges': ranges})
    decision = _log_reference(conn, ctx, target=job_id, before=None,
                              after={'action': 'add', 'sample_id': job_id, 'job_id': job_id, 'character_context_id': character['id'], 'ranges': ranges},
                              why=action.get('why'), summary=f'Queued a {total:.1f} s voice sample for {character["title"]}: ' + ' / '.join(texts)[:300])
    worker.wake_event.set()
    return {'decision_id': decision, 'job_id': job_id,
            'note': 'The audio worker embeds it (a job); it fails when the ranges hold no voice or two voices. framewise_voice_refs shows it once done.'}


def _retired(project_id, sample_id):
    path = media.voice_reference_path(project_id, sample_id)
    return path.parent / '.retired' / path.name


def _remove_reference(conn, ctx, action):
    episode = ctx['episode']
    sample_id = str(action.get('sample') or '').strip()
    row = conn.execute("""SELECT v.*,ci.project_id,ci.title FROM character_voice_samples v JOIN context_items ci ON ci.id=v.character_context_id
        WHERE v.id=?""", (sample_id,)).fetchone()
    if row is None or row['project_id'] != episode['project_id']:
        raise ra.Refused(f'{sample_id or "?"} is not a voice sample of this project (ids are in framewise_voice_refs)')
    if not str(action.get('why') or '').strip():
        raise ra.Refused("'remove' needs why: what is wrong with the sample (another voice in it, sounds like someone else, …)")
    if sample_id not in reviewer_samples(conn) and not str(action.get('person_agreed') or '').strip():
        raise ra.Refused(f'The person made this sample of {row["title"]}. Ask them first; send it again with "person_agreed": their words.')
    left = conn.execute('SELECT COUNT(*) FROM character_voice_samples WHERE character_context_id=? AND id<>?', (row['character_context_id'], sample_id)).fetchone()[0]
    if not left and not action.get('last_one'):
        raise ra.Refused(f'This is {row["title"]}\'s only sample: without it the transcription cannot recognise the voice. Add a better one first, '
                         'or send "last_one": true if no sample is better than this one.')
    snapshot = {key: row[key] for key in row.keys() if key not in ('project_id', 'title')}
    if not ctx['dry_run']:
        live = media.voice_reference_path(row['project_id'], sample_id)
        if live.is_file():
            retired = _retired(row['project_id'], sample_id)
            retired.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(live, retired)
            ctx['after_commit'].append(str(live))
    conn.execute('DELETE FROM character_voice_samples WHERE id=?', (sample_id,))
    decision = _log_reference(conn, ctx, target=sample_id, before={'row': snapshot}, after={'action': 'remove', 'sample_id': sample_id},
                              why=action.get('why'), summary=f'Removed a voice sample of {row["title"]}')
    return {'decision_id': decision}


def undo_references(conn, decision):
    after = ra._load(decision['after_json'], {}) or {}
    sample_id = after.get('sample_id')
    project = conn.execute('SELECT project_id FROM episodes WHERE id=?', (decision['episode_id'],)).fetchone()
    if after.get('action') == 'add':
        job = conn.execute('SELECT id,status FROM jobs WHERE id=?', (after.get('job_id'),)).fetchone()
        if job and job['status'] in ('queued', 'running'):
            worker.cancel_jobs(conn, [{'id': job['id']}], reason='The review agent\'s voice sample was undone')
        if conn.execute('DELETE FROM character_voice_samples WHERE id=?', (sample_id,)).rowcount and project:
            live = media.voice_reference_path(project['project_id'], sample_id)
            if live.is_file():
                retired = _retired(project['project_id'], sample_id)
                retired.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(live, retired)
                live.unlink(missing_ok=True)
        return
    row = (ra._load(decision['before_json'], {}) or {}).get('row')
    if not row:
        raise agent_log.UndoConflict('Nothing to restore')
    if conn.execute('SELECT 1 FROM character_voice_samples WHERE id=?', (sample_id,)).fetchone():
        raise agent_log.UndoConflict('The sample exists again')
    if not conn.execute('SELECT 1 FROM context_items WHERE id=?', (row['character_context_id'],)).fetchone():
        raise agent_log.UndoConflict('The character no longer exists')
    ra._insert(conn, 'character_voice_samples', row)
    if project:
        retired = _retired(project['project_id'], sample_id)
        if retired.is_file():
            live = media.voice_reference_path(project['project_id'], sample_id)
            live.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(retired, live)


agent_log.UNDO_KINDS[KIND_VOICE_REFS] = undo_references
