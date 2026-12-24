"""Reading transcript lines without the API (EP5_FIXES B3): whose a line is, which language it is written in, and the
voice no line covers. Shared by the review agent (``review_agent_lines`` re-exports these) and the second ear, which runs
in the aux worker where FastAPI is not installed. Keep this module free of FastAPI and of the review agent."""
from __future__ import annotations


def current_lines(conn, episode_id, start=None, end=None):
    """``review_agent.current_lines`` without the review agent."""
    clauses, args = ['episode_id=?', 'superseded_by IS NULL', 'deleted=0'], [episode_id]
    if start is not None:
        clauses.append('end_time>?')
        args.append(start)
    if end is not None:
        clauses.append('start_time<?')
        args.append(end)
    return [dict(row) for row in conn.execute(f"""SELECT id,start_time,end_time,text,speaker_label,character_context_id,origin,speaker_source,
        confidence,evidence_json,parent_id FROM transcript_segments WHERE {' AND '.join(clauses)} ORDER BY start_time,end_time,id""", args)]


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


# Simplified Chinese characters that Japanese never writes (EP5_FIXES B3: Qwen3-ASR wrote some Japanese lines in Chinese, and
# an all-kanji line passed as Japanese). Only unambiguous ones: 的, 了, 那 and the like are Japanese too.
CHINESE_ONLY = frozenset('们这说么个还对时过吗呢吧让给发经问边间东话见觉开关门车长马钱电买卖书习爱语读认识谁请谢该样'
                         '为听从现儿怎难够脸进远运专业钟错带师闻热页顺顾领')


def chinese_only(text):
    return sum(1 for char in text if char in CHINESE_ONLY)


def foreign(text, language):
    """True when a line is written in another script than the spoken language (English or romaji in a Japanese episode, or
    Chinese in a Japanese one)."""
    if not language:
        return False
    counts = script_counts(text)
    written = language_of(counts)
    if language == 'Japanese' and (chinese_only(text) >= 2 or (written == 'Chinese' and chinese_only(text) >= 1)):
        return True
    if written is None or written == language:
        return False
    if written == 'Latin':
        return counts.get('latin', 0) >= 2
    return not (language == 'Japanese' and written == 'Chinese')  # a Japanese line can be all kanji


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
        lines = current_lines(conn, episode_id, start - 1, end + 1)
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
