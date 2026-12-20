"""Line edges that wrap the whole spoken line with a small safe padding (user rule, 2026-12-19).

The aligner puts an automatic line's edges exactly on its first and last word, and those often fall inside the voice:
the line starts on the first consonant and stops before the last vowel has faded. The person retimes such lines so that
each one starts a little before the voice and ends a little after it (Aishiteruze Episode 3, 60 lines they retimed by
hand: the voice starts a median 0.05 s, p75 0.09 s after their start and ends a median 0.02 s, p75 0.10 s before their
end; untouched automatic lines had voice running on past their end in half of them).

``wrap`` reads the voice track (``vocal_track``: voices separated from music and effects, 16 kHz mono) in 10 ms frames
and moves each edge to the voiced edge of the line plus ``PAD_BEFORE`` / ``PAD_AFTER``:

* the voice of a line is the run of voiced frames that overlaps it, followed outward across short gaps
  (``BRIDGE``) for at most ``REACH`` past the old edge, so a breath or the tail of a vowel is kept but the next
  sentence is not;
* an edge never moves into another line: where two lines' padded spans meet, they share the silence between their
  voices (an overlap the lines already had is kept);
* a line with no voice under it is left as it is (``no_voice``);
* only automatic lines are changed (``by_person`` lines stay exactly as the person left them, and they bound their
  neighbours).

Used by the transcription (new lines, when the voice track is ready), by the voice separation job (every automatic line
once the track exists), by ``POST /api/episodes/{id}/transcript/pad`` and by the review agent (``pad`` action).
Automatic audio work marks nothing stale (D37), so padding does not either.
"""
from __future__ import annotations

import json
import uuid
import wave
from pathlib import Path

import numpy as np

FRAME = 0.01        # seconds per envelope frame
PAD_BEFORE = 0.05   # seconds of padding before the voice
PAD_AFTER = 0.08    # seconds after it (a vowel fades longer than a consonant starts)
VOICE_DB = -45.0    # a frame of the voice track louder than this is voice (outside lines the track sits near -88 dB)
RELATIVE_DB = 38.0  # ... and no quieter than the line's loudest frame minus this
BRIDGE = 0.12       # a gap this short inside a voice does not end it
REACH = 0.8         # an edge follows the voice at most this far past where the aligner put it
MIN_CHANGE = 0.02   # smaller moves are not worth a revision
GAP = 0.0           # seconds kept between two padded lines
MIN_LINE = 0.3      # a shorter line is a fragment: left as it is


def envelope(path: Path, start: float, end: float) -> np.ndarray:
    """dBFS per ``FRAME`` of [start, end) of a 16-bit WAV (frames before the file's start or past its end are silence)."""
    with wave.open(str(path), 'rb') as source:
        rate, width, channels, total = source.getframerate(), source.getsampwidth(), source.getnchannels(), source.getnframes()
        if width != 2:
            raise ValueError('Unsupported audio format')
        first, last = max(0, int(start * rate)), min(total, int(end * rate))
        source.setpos(first) if last > first else None
        raw = source.readframes(last - first) if last > first else b''
    hop = int(rate * FRAME)
    count = max(0, int(round((end - start) / FRAME)))
    samples = np.frombuffer(raw, dtype='<i2').astype(np.float32).reshape(-1, channels).mean(axis=1) / 32768 if raw else np.zeros(0, np.float32)
    lead = max(0, int(round((max(0.0, start) - start) / FRAME))) if start < 0 else 0
    out = np.full(count, -120.0, dtype=np.float32)
    usable = min(len(samples) // hop, count - lead) if hop else 0
    if usable > 0:
        frames = samples[:usable * hop].reshape(usable, hop)
        out[lead:lead + usable] = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    return out


def voiced_edges(env: np.ndarray, origin: float, start: float, end: float):
    """(onset, offset) of the voice of a line [start, end) in an envelope that begins at ``origin``; None without voice."""
    i0 = max(0, int(round((start - origin) / FRAME)))
    i1 = min(len(env), int(round((end - origin) / FRAME)))
    if i1 - i0 < 1:
        return None
    inside = env[i0:i1]
    threshold = max(VOICE_DB, float(inside.max()) - RELATIVE_DB)
    voiced = env > threshold
    hits = np.flatnonzero(voiced[i0:i1])
    if not len(hits):
        return None
    bridge, reach = int(round(BRIDGE / FRAME)), int(round(REACH / FRAME))
    first, last = i0 + int(hits[0]), i0 + int(hits[-1])
    # Follow the voice outward across short gaps, at most ``reach`` past the old edge.
    j, gap = first - 1, 0
    while j >= max(0, i0 - reach):
        if voiced[j]:
            first, gap = j, 0
        else:
            gap += 1
            if gap > bridge:
                break
        j -= 1
    j, gap = last + 1, 0
    while j < min(len(env), i1 + reach):
        if voiced[j]:
            last, gap = j, 0
        else:
            gap += 1
            if gap > bridge:
                break
        j += 1
    return origin + first * FRAME, origin + (last + 1) * FRAME


def plan(lines, env: np.ndarray, origin: float, editable=lambda line: True, duration: float | None = None, trusted=()):
    """New edges for ``lines`` (dicts with id, start_time, end_time, sorted by time; every line of the stretch, the ones
    that may not change included, because they bound their neighbours). Returns {id: (start, end, onset, offset)} for
    the editable lines whose edges move by at least ``MIN_CHANGE``, and the ids that have no voice under them. ``trusted``
    ids are wrapped even when short (a line the agent added over a short interjection, 「あ！」)."""
    lines = sorted(lines, key=lambda line: (line['start_time'], line['end_time']))
    voice, wanted = {}, {}
    tangled = set()  # fragments and lines over another line: the recogniser's leftovers, for the agent or the person
    for before, after in zip(lines, lines[1:]):
        if after['start_time'] < before['end_time'] - 0.05:
            tangled.update((before['id'], after['id']))
    for line in lines:
        if line['end_time'] - line['start_time'] < MIN_LINE and line['id'] not in trusted:
            tangled.add(line['id'])
    for line in lines:
        edges = voiced_edges(env, origin, line['start_time'], line['end_time']) if editable(line) and line['id'] not in tangled else None
        voice[line['id']] = edges
        if edges:
            wanted[line['id']] = [edges[0] - PAD_BEFORE, edges[1] + PAD_AFTER]
        else:
            wanted[line['id']] = [line['start_time'], line['end_time']]
    for before, after in zip(lines, lines[1:]):
        a, b = wanted[before['id']], wanted[after['id']]
        if a[1] + GAP <= b[0]:
            continue
        # Lines that already overlapped (two voices at once) keep at least that overlap; otherwise they share the silence.
        if before['end_time'] > after['start_time'] + 1e-3:
            a[1] = max(before['end_time'], min(a[1], b[1]))
            b[0] = min(after['start_time'], max(b[0], a[0]))
            continue
        left = voice[before['id']][1] if voice[before['id']] else before['end_time']
        right = voice[after['id']][0] if voice[after['id']] else after['start_time']
        middle = (left + right) / 2 if right > left else (before['end_time'] + after['start_time']) / 2
        if not editable(before):
            middle = max(middle, before['end_time'])
        if not editable(after):
            middle = min(middle, after['start_time'])
        if editable(before):
            a[1] = min(a[1], middle - GAP / 2)
        if editable(after):
            b[0] = max(b[0], middle + GAP / 2)
    changes, silent = {}, []
    for line in lines:
        if not editable(line) or line['id'] in tangled:
            continue
        if not voice[line['id']]:
            silent.append(line['id'])
            continue
        start, end = wanted[line['id']]
        start = max(0.0, round(start, 3))
        end = round(end if duration is None else min(end, duration), 3)
        if end - start < 0.1:
            continue
        if abs(start - line['start_time']) >= MIN_CHANGE or abs(end - line['end_time']) >= MIN_CHANGE:
            changes[line['id']] = (start, end) + tuple(round(x, 3) for x in voice[line['id']])
    return changes, silent


def wrap(lines, track: Path, editable=lambda line: True, duration: float | None = None, margin: float = 2.0, trusted=()):
    """``plan`` with the envelope of ``track`` read around the lines (one read per stretch of lines closer than 30 s)."""
    lines = sorted(lines, key=lambda line: (line['start_time'], line['end_time']))
    changes, silent = {}, []
    group = []

    def flush():
        if not group:
            return
        origin = max(0.0, group[0]['start_time'] - margin)
        env = envelope(track, origin, max(line['end_time'] for line in group) + margin)
        found, quiet = plan(group, env, origin, editable, duration, trusted)
        changes.update(found)
        silent.extend(quiet)

    for line in lines:
        if group and line['start_time'] - max(item['end_time'] for item in group) > 30:
            flush()
            group = []
        group.append(line)
    flush()
    return changes, silent


def track_for(conn, episode_id):
    """The episode's ready voice track, else None."""
    from . import media, vocal_track
    row = conn.execute('SELECT project_id FROM episodes WHERE id=?', (episode_id,)).fetchone()
    return vocal_track.ready_path(media.episode_dir(row[0], episode_id)) if row else None


def automatic(line) -> bool:
    """A line nobody touched: the review agent's own revisions count as automatic (they keep origin 'model')."""
    from .review_agent_lines import by_person
    return not by_person(line)


COLUMNS = ('id,episode_id,start_time,end_time,text,speaker_label,character_context_id,origin,model_id,job_id,parent_id,'
           'words_json,speaker_source,confidence,evidence_json')


def pad_episode(conn, episode_id, start=None, end=None, *, dry_run=False, reason='padding'):
    """Wrap the automatic current lines of an episode (or of [start, end)) in their voice. Each moved line gets a new
    revision (origin kept, words kept, ``evidence_json.padded`` = the old edges and the voice edges). Returns a report."""
    track = track_for(conn, episode_id)
    if not track:
        return {'padded': 0, 'skipped': 'no voice track: separate the voices first (POST /api/episodes/{id}/vocals)'}
    clauses, args = ['episode_id=?', 'superseded_by IS NULL', 'deleted=0'], [episode_id]
    if start is not None:
        clauses.append('end_time>?'); args.append(start - 5)
    if end is not None:
        clauses.append('start_time<?'); args.append(end + 5)
    rows = [dict(row) for row in conn.execute(f'SELECT {COLUMNS} FROM transcript_segments WHERE {" AND ".join(clauses)} ORDER BY start_time',
                                                    args)]
    duration = conn.execute('SELECT duration FROM episodes WHERE id=?', (episode_id,)).fetchone()[0]

    def editable(line):
        inside = (start is None or line['end_time'] > start) and (end is None or line['start_time'] < end)
        return inside and automatic(line)

    changes, silent = wrap(rows, track, editable, duration)
    moved = []
    by_id = {row['id']: row for row in rows}
    for line_id, (new_start, new_end, onset, offset) in changes.items():
        row = by_id[line_id]
        moved.append({'id': line_id, 'text': row['text'][:40], 'from': [row['start_time'], row['end_time']], 'to': [new_start, new_end],
                      'voice': [onset, offset]})
        if dry_run:
            continue
        evidence = json.loads(row['evidence_json'] or '{}') if (row['evidence_json'] or '').startswith('{') else {}
        evidence['padded'] = {'from': [row['start_time'], row['end_time']], 'voice': [onset, offset], 'reason': reason,
                              'pad': [PAD_BEFORE, PAD_AFTER]}
        new_id = str(uuid.uuid4())
        values = dict(row, id=new_id, parent_id=row['id'], start_time=new_start, end_time=new_end,
                      evidence_json=json.dumps(evidence, ensure_ascii=False))
        names = COLUMNS.split(',')
        conn.execute(f'INSERT INTO transcript_segments ({",".join(names)}) VALUES ({",".join("?" * len(names))})', [values[n] for n in names])
        conn.execute('UPDATE transcript_segments SET superseded_by=? WHERE id=?', (new_id, line_id))
    return {'padded': len(moved), 'no_voice': len(silent), 'lines': moved[:400], 'no_voice_ids': silent[:200], 'dry_run': dry_run}
