"""Split one transcript line at the pauses inside it (the speaker review's "Split on pauses", 2026-12-20).

Long lines are sometimes two or three sentences the aligner joined. The pauses come from the line's aligned words when
they still spell the text (a gap of at least ``MIN_PAUSE`` between two words), else from the audio: the voice track
(``vocal_track``) when it is current, else ``audio.wav``, read in 10 ms frames like ``line_padding``. Text without word
times is divided in proportion to the voiced time of each part, moved to the nearest punctuation or space when one is
close. Each part is a ``line_edit.split`` revision (a person's edit: ``manual_edit``), all in the caller's transaction.
"""
from __future__ import annotations

import re

import numpy as np

from . import line_edit, line_padding
from .transcript_parts import aligned_words, join_text

MIN_PAUSE = 0.35   # seconds of silence that count as a pause
EDGE = 0.25        # a part keeps at least this much time
MAX_PARTS = 12
BREAK = re.compile(r'[\s、。，,.!?！？…‥・」』）)]')


def _squashed(text):
    return ''.join(text.split())


def word_groups(words, text, min_pause=MIN_PAUSE):
    """[(at, left words)...] cut points from the gaps between aligned words, or None when the words do not spell `text`."""
    if not words or len(words) < 2:
        return None
    joined = ''
    for _, _, word in words:
        joined = join_text(joined, word.strip()) if joined else word.strip()
    if _squashed(joined) != _squashed(text):
        return None
    cuts = []
    for index in range(1, len(words)):
        gap = words[index][0] - words[index - 1][1]
        if gap >= min_pause:
            cuts.append(((words[index][0] + words[index - 1][1]) / 2, index))
    return cuts


def audio_pauses(env: np.ndarray, origin: float, start: float, end: float, min_pause=MIN_PAUSE):
    """Middles of the silent runs of at least `min_pause` with voice on both sides, inside [start, end)."""
    frame = line_padding.FRAME
    i0, i1 = max(0, int(round((start - origin) / frame))), min(len(env), int(round((end - origin) / frame)))
    if i1 - i0 < 3:
        return []
    inside = env[i0:i1]
    threshold = max(line_padding.VOICE_DB, float(inside.max()) - line_padding.RELATIVE_DB)
    voiced = inside > threshold
    hits = np.flatnonzero(voiced)
    if len(hits) < 2:
        return []
    result, run = [], None
    for index in range(int(hits[0]), int(hits[-1]) + 1):
        if not voiced[index]:
            run = index if run is None else run
            continue
        if run is not None and (index - run) * frame >= min_pause:
            result.append(origin + (i0 + (run + index) / 2) * frame)
        run = None
    return result


def _snap(text: str, position: int, low: int, high: int) -> int:
    """The nearest place after a break character within reach of `position`, inside (low, high); else `position`."""
    reach = max(2, len(text) // 10)
    best = None
    for candidate in range(max(low + 1, position - reach), min(high - 1, position + reach) + 1):
        if BREAK.match(text[candidate - 1]) and (best is None or abs(candidate - position) < abs(best - position)):
            best = candidate
    if best is not None:
        return best
    # Never inside a Latin word: move to its edge.
    left = position
    while low < left < high and text[left - 1].isascii() and text[left - 1].isalnum() and text[left].isascii() and text[left].isalnum():
        left -= 1
    return left if low < left < high else position


def divide_text(text: str, weights: list[float]) -> list[str] | None:
    """`text` in len(weights) consecutive non-empty parts, sized by the weights; None when it cannot be divided."""
    text = text.strip()
    total = sum(weights)
    if total <= 0 or len(text) < len(weights):
        return None
    positions, running, previous = [], 0.0, 0
    for index, weight in enumerate(weights[:-1]):
        running += weight
        remaining = len(weights) - index - 1
        raw = int(round(len(text) * running / total))
        raw = min(max(raw, previous + 1), len(text) - remaining)
        place = _snap(text, raw, previous, len(text) - remaining + 1)
        place = min(max(place, previous + 1), len(text) - remaining)
        positions.append(place)
        previous = place
    parts = [text[a:b].strip() for a, b in zip([0, *positions], [*positions, len(text)])]
    return parts if all(parts) else None


def plan(row, env=None, origin=0.0, min_pause=MIN_PAUSE):
    """[(at, left text, right text)...] in time order: where to split `row` and the text of each part. Empty: no pause."""
    start, end, text = row['start_time'], row['end_time'], row['text'].strip()
    words = aligned_words(row)
    groups = word_groups(words, text, min_pause)
    if groups:
        cuts = [(at, index) for at, index in groups if at - start >= EDGE and end - at >= EDGE][:MAX_PARTS - 1]
        if cuts:
            bounds = [0, *[index for _, index in cuts], len(words)]
            pieces = []
            for a, b in zip(bounds, bounds[1:]):
                piece = ''
                for _, _, word in words[a:b]:
                    piece = join_text(piece, word.strip()) if piece else word.strip()
                pieces.append(piece)
            return _steps([at for at, _ in cuts], pieces)
    if env is None:
        return []
    times = [at for at in audio_pauses(env, origin, start, end, min_pause) if at - start >= EDGE and end - at >= EDGE]
    times = _spaced(times, start, end)[:MAX_PARTS - 1]
    if not times:
        return []
    edges = [start, *times, end]
    weights = []
    for a, b in zip(edges, edges[1:]):
        i0, i1 = int(round((a - origin) / line_padding.FRAME)), int(round((b - origin) / line_padding.FRAME))
        part = env[max(0, i0):max(0, i1)]
        threshold = max(line_padding.VOICE_DB, float(env.max()) - line_padding.RELATIVE_DB)
        weights.append(max(1, int((part > threshold).sum())))
    pieces = divide_text(text, weights)
    return _steps(times, pieces) if pieces else []


def _spaced(times, start, end):
    """Pauses at least EDGE apart from each other (the parts between them keep some time)."""
    kept, last = [], start
    for at in times:
        if at - last >= EDGE and end - at >= EDGE:
            kept.append(at)
            last = at
    return kept


def _steps(times, pieces):
    """Each split as (at, left, right) on the remaining right part: the first split leaves pieces[1:] on its right."""
    steps = []
    for index, at in enumerate(times):
        rest = ''
        for piece in pieces[index + 1:]:
            rest = join_text(rest, piece) if rest else piece
        steps.append((at, pieces[index], rest))
    return steps


def split(conn, segment_id, env=None, origin=0.0, min_pause=MIN_PAUSE):
    """Split the current line at its pauses; returns the new line ids in time order ([] when it has no pause)."""
    row = line_edit._current(conn, segment_id)
    steps = plan(row, env, origin, min_pause)
    ids, current = [], segment_id
    for at, left, right in steps:
        left_id, right_id = line_edit.split(conn, current, at, left, right)
        ids.append(left_id)
        current = right_id
    if ids:
        ids.append(current)
    return ids
