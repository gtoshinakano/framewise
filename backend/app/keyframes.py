"""Shot keyframes. Indices are visual change indices, not movement percentages.

The frame scoring (``compare``, 97% of the time) runs on the auxiliary GPU when ``KEYFRAME_DEVICE`` names it (the aux
worker sets ``cuda``): the same arithmetic in torch, so the selected frames are the CPU ones. Anywhere else, or when the
device fails, it is the numpy version.
"""
import bisect
import hashlib
import json
import logging
import math
import os
import queue
import re
import subprocess
import threading
from collections import OrderedDict, deque

import cv2
import numpy as np

VERSION = 'keyframes-v2'
DEFAULTS = {'longest_edge': 640, 'grid': 4, 'normalization': 12.0, 'event_threshold': .15,
            'novelty_threshold': .12, 'state_novelty_threshold': .06, 'budget': 15, 'mask_top': .8, 'mask_bottom': 1.0,
            'blur': 3, 'ssim_low': .10, 'ssim_high': .22, 'ssim_threshold': .995,
            'global_weight': .35, 'regional_weight': .35, 'accumulated_weight': .30}


def config(overrides):
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError('Unknown settings: ' + ', '.join(sorted(unknown)))
    c = {**DEFAULTS, **overrides}
    for k, v in c.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f'Invalid {k}')
    for k, lo, hi in [('longest_edge', 64, 1920), ('grid', 1, 16), ('budget', 1, 15), ('blur', 1, 9)]:
        if int(c[k]) != c[k] or not lo <= c[k] <= hi:
            raise ValueError(f'Invalid {k}')
        c[k] = int(c[k])
    if c['blur'] % 2 != 1 or c['normalization'] <= 0:
        raise ValueError('Blur must be odd and normalization positive')
    if not 0 <= c['mask_top'] < c['mask_bottom'] <= 1 or (c['mask_top'] == 0 and c['mask_bottom'] == 1):
        raise ValueError('Invalid subtitle mask')
    for k in ('event_threshold', 'novelty_threshold', 'state_novelty_threshold', 'ssim_low', 'ssim_high', 'ssim_threshold'):
        if not 0 <= c[k] <= 1: raise ValueError(f'Invalid {k}')
    if c['state_novelty_threshold'] <= 0: raise ValueError('State novelty threshold must be positive')
    if c['ssim_low'] > c['ssim_high']: raise ValueError('Invalid SSIM band')
    weights = [c[k] for k in ('global_weight', 'regional_weight', 'accumulated_weight')]
    if min(weights) < 0 or not math.isclose(sum(weights), 1, abs_tol=1e-6): raise ValueError('Weights must be nonnegative and sum to 1')
    return c


def cache_key(source, cut, settings, mask):
    stat = source.stat()
    value = [VERSION, str(source.resolve()), stat.st_size, stat.st_mtime_ns, cut['id'], cut['start_time'], cut['end_time'], settings, mask]
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def mask_for(episode_id, settings, conn=None):
    from . import subtitle_store
    run = subtitle_store.current_run(episode_id, conn)
    band = (run or {}).get('band') or {}
    top, bottom = band.get('top'), band.get('bottom')
    if isinstance(top, (int, float)) and isinstance(bottom, (int, float)) and 0 <= top < bottom <= 1 and (top > 0 or bottom < 1):
        return {'top': top, 'bottom': bottom, 'source': 'detected', 'subtitle_run_id': run['id']}
    return {'top': settings['mask_top'], 'bottom': settings['mask_bottom'], 'source': 'fallback', 'subtitle_run_id': None}


def stored_key(conn, episode_id, cut, source, settings):
    """The cache key of the cut's selection for its boundaries and settings: the saved one when there is one, else the
    key a new selection would get (with today's subtitle mask). Raises ``OSError`` when the original is unreadable.

    Only a change of the cut's boundaries (or of the selector's settings) gives a cut a new selection. The subtitle
    band shapes a cut's first selection only: a later subtitle run must never make the frames, the Target frames and
    their reviews out of date, so a saved selection of these boundaries and settings is found without the mask. When
    several match, the one the cut's Target frames run uses wins, then the newest.
    """
    key = cache_key(source, cut, settings, mask_for(episode_id, settings, conn))
    if conn.execute('SELECT 1 FROM keyframe_results WHERE cache_key=?', (key,)).fetchone():
        return key
    matches = []
    for row in conn.execute('SELECT cache_key,result_json FROM keyframe_results WHERE cut_id=? ORDER BY rowid DESC', (cut['id'],)):
        result = json.loads(row['result_json'])
        if (result.get('start_timestamp_seconds') == cut['start_time'] and result.get('end_timestamp_seconds') == cut['end_time']
                and result.get('input_settings') == settings):
            matches.append((row['cache_key'], result))
    if not matches:
        return key
    used = {row['selection_key'] for row in conn.execute('SELECT selection_key FROM target_detection_runs WHERE cut_id=? AND cut_start=? AND cut_end=?',
                                                          (cut['id'], cut['start_time'], cut['end_time']))}
    if used:
        edits = edits_for(cut, conn)
        for match, result in matches:
            if apply_edits(match, result, edits)[0] in used:
                return match
    return matches[0][0]


def latest_job(conn, episode_id, cut_id):
    """The newest ``keyframes`` job that covers the cut (any status), or None."""
    return conn.execute('''SELECT j.id,j.status,j.error,j.payload_json FROM jobs j WHERE j.episode_id=? AND j.pipeline='keyframes'
                           AND (json_extract(j.payload_json,'$.all_cuts')=1
                           OR EXISTS (SELECT 1 FROM json_each(j.payload_json,'$.cut_ids') WHERE value=?)
                           OR EXISTS (SELECT 1 FROM json_each(j.payload_json,'$.cuts') WHERE json_extract(value,'$.id')=?))
                           ORDER BY j.rowid DESC LIMIT 1''', (episode_id, cut_id, cut_id)).fetchone()


def current_selection(cut_id, conn=None):
    """``(cut, source path, key, result)`` of the cut's latest selection; key and result are None when it is missing or stale.

    The cut is None when it does not exist or is not active. The result includes the frames the user added or
    removed (``apply_edits``); the key is the ``keyframe_results`` cache key (``stored_key``: the saved selection of the
    cut's boundaries and the settings of its latest selection job; a subtitle run never changes it), changed by those edits.
    """
    from . import db
    if conn is None:
        with db.connect() as conn:
            conn.execute('BEGIN')
            return current_selection(cut_id, conn)
    cut, source, key, result = base_selection(cut_id, conn)
    if key is None:
        return cut, source, key, result
    return (cut, source, *apply_edits(key, result, edits_for(cut, conn)))


def base_selection(cut_id, conn):
    """``current_selection`` without the user's edits: the automatic selection as the selector saved it."""
    from . import db, media
    cut = db.one('''SELECT c.*,e.project_id,e.original_ext FROM cuts c JOIN episodes e ON e.id=c.episode_id
                    WHERE c.id=? AND c.active=1''', (cut_id,), conn=conn)
    if not cut:
        return None, None, None, None
    source = media.episode_dir(cut['project_id'], cut['episode_id']) / f"original{cut['original_ext']}"
    job = latest_job(conn, cut['episode_id'], cut_id)
    if not job:
        return cut, source, None, None
    settings = json.loads(job['payload_json'])['keyframe_settings']
    try:
        key = stored_key(conn, cut['episode_id'], cut, source, settings)
    except OSError:
        return cut, source, None, None
    row = db.one('SELECT result_json FROM keyframe_results WHERE cache_key=?', (key,), conn=conn)
    return (cut, source, key, json.loads(row['result_json'])) if row else (cut, source, None, None)


def ensure_selection(conn, episode_id, cut_ids):
    """Queue keyframe selection for the cuts without a current one, inside the caller's transaction.

    The keyframe analysis needs the selection; the visual analysis job that runs it waits for the jobs returned
    here (``payload.depends_on``). A pending job that already covers a cut is reused. A new job uses the
    settings of the cut's latest selection, else the defaults, so a selection the user tuned is not reset.
    Returns the ids of the keyframes jobs to wait for.
    """
    from . import media, worker
    episode = conn.execute('SELECT project_id,original_ext FROM episodes WHERE id=?', (episode_id,)).fetchone()
    source = media.episode_dir(episode['project_id'], episode_id) / f"original{episode['original_ext']}"
    if not source.is_file():
        return []  # nothing to select from; the keyframe stage reports the missing selection itself
    waits, groups = [], {}
    for cut_id in cut_ids:
        cut = conn.execute('SELECT id,start_time,end_time FROM cuts WHERE id=? AND episode_id=? AND active=1', (cut_id, episode_id)).fetchone()
        if not cut:
            continue
        job = latest_job(conn, episode_id, cut_id)
        if job and job['status'] in ('queued', 'running'):
            waits.append(job['id'])
            continue
        settings = json.loads(job['payload_json'])['keyframe_settings'] if job else config({})
        try:
            key = stored_key(conn, episode_id, cut, source, settings)
        except OSError:
            key = None
        if key and conn.execute('SELECT 1 FROM keyframe_results WHERE cache_key=?', (key,)).fetchone():
            continue
        group = groups.setdefault(json.dumps(settings, sort_keys=True), {'keyframe_settings': settings, 'cut_ids': []})
        group['cut_ids'].append(cut_id)
    for payload in groups.values():
        waits.append(worker.enqueue_in(conn, episode_id, 'keyframes', payload))
    return list(dict.fromkeys(waits))


# -- frames the user adds or removes ---------------------------------------------------------------------------------

MAX_FRAMES = 30  # the selector stops at 15; a hand-edited cut may hold this many (about 8 vision-model windows)
BETWEEN = 4  # in-between frames offered between two selected frames


def edits_for(cut, conn):
    """The user's edits of the cut's selection, empty when there are none or they were made for other boundaries."""
    row = conn.execute('SELECT cut_start,cut_end,added_json,removed_json FROM keyframe_edits WHERE cut_id=?', (cut['id'],)).fetchone()
    if not row or row['cut_start'] != cut['start_time'] or row['cut_end'] != cut['end_time']:
        return {'added': [], 'removed': []}
    return {'added': json.loads(row['added_json']), 'removed': json.loads(row['removed_json'])}


def apply_edits(key, result, edits):
    """``(key, result)`` of the selection with the user's frames added (``reason: 'manual'``) and removed.

    The first frame is never removed and nothing is added before it. Edits that change nothing (a frame the
    selector also picked, a removed frame it no longer picks) leave the key and result as they are, so the
    selection's dependants only turn stale when the frames really differ.
    """
    if not edits.get('added') and not edits.get('removed'):
        return key, result
    frames = sorted(result['selected_frames'], key=lambda item: item['source_frame_index'])
    if not frames:
        return key, result
    first, start = frames[0]['source_frame_index'], result['start_timestamp_seconds']
    have = {item['source_frame_index'] for item in frames}
    removed = sorted(have & {ordinal for ordinal in edits.get('removed') or [] if ordinal != first})
    added = sorted((item for item in edits.get('added') or [] if item['ordinal'] not in have and item['ordinal'] > first
                    and start <= item['timestamp_seconds'] < result['end_timestamp_seconds']), key=lambda item: item['ordinal'])
    if not removed and not added:
        return key, result
    manual = [{'source_frame_index': item['ordinal'], 'timestamp_seconds': item['timestamp_seconds'],
               'relative_timestamp_seconds': item['timestamp_seconds'] - start, 'reason': 'manual'} for item in added]
    kept = [item for item in frames if item['source_frame_index'] not in removed]
    selected = sorted(kept + manual, key=lambda item: item['source_frame_index'])
    ordinals = [item['ordinal'] for item in added]
    edited = hashlib.sha256(json.dumps([key, ordinals, removed], separators=(',', ':')).encode()).hexdigest()
    return edited, {**result, 'selected_frames': selected, 'selected_frame_count': len(selected),
                    'edits': {'added': ordinals, 'removed': removed, 'base_key': key}}


def frames_between(source, a, b, cut):
    """Every decoded frame strictly between selected frames ``a`` and ``b`` (``b`` None: up to the cut's end).

    ``[(ordinal, timestamp_seconds)]`` on the selector's clock. Ordinals count from ``a``'s, so the frames are read
    with ffprobe around the gap instead of decoding the episode; a ``ValueError`` when ``a`` (or ``b``) cannot be
    matched to exactly one frame there.
    """
    from . import media
    text = media.run(['ffprobe', '-v', 'error', '-show_entries', 'format=start_time', '-of', 'default=noprint_wrappers=1:nokey=1', str(source)], timeout=30).stdout.strip()
    try:
        origin = float(text)
    except ValueError:
        origin = math.nan
    if not math.isfinite(origin):
        raise ValueError('The video has no usable start time')
    end = b['timestamp_seconds'] if b else cut['end_time']
    interval = f"{max(origin, origin + a['timestamp_seconds'] - .5):.6f}%{origin + end + .05:.6f}"
    probe = media.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-read_intervals', interval,
                       '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'csv=p=0', str(source)], timeout=60)
    times = []
    for line in probe.stdout.splitlines():
        try:
            times.append(float(line.split(',')[0]) - origin)
        except ValueError:
            continue

    def at(t):
        found = [index for index, value in enumerate(times) if abs(value - t) <= 1e-5]
        if len(found) != 1:
            raise ValueError('The frames around this gap could not be matched exactly')
        return found[0]

    index = at(a['timestamp_seconds'])
    if b and b['source_frame_index'] - a['source_frame_index'] != at(b['timestamp_seconds']) - index:
        raise ValueError('The frames around this gap could not be matched exactly')
    limit = end - 1e-5
    return [(a['source_frame_index'] + offset, times[index + offset]) for offset in range(1, len(times) - index)
            if times[index + offset] < limit]


def spread(frames, count=BETWEEN):
    """``count`` items evenly spaced through ``frames`` (all of them when there are not more)."""
    if len(frames) <= count:
        return list(frames)
    picks = [round(k * (len(frames) + 1) / (count + 1)) - 1 for k in range(1, count + 1)]
    return [frames[index] for index in dict.fromkeys(min(len(frames) - 1, max(0, pick)) for pick in picks)]


def neighbours(frames, ordinal):
    """The selected frames just before and after ``ordinal`` (either may be None)."""
    before = [item for item in frames if item['source_frame_index'] < ordinal]
    after = [item for item in frames if item['source_frame_index'] > ordinal]
    return (before[-1] if before else None), (after[0] if after else None)


def edit_frames(conn, cut_id, add=None, remove=None):
    """Add or remove one frame of the cut's selection inside the caller's write transaction; returns the new selection.

    Raises ``LookupError`` for an inactive cut and ``ValueError`` with a sentence for the user. The selection's
    dependants are marked stale and the Target frames run is re-keyed to the new selection, so the boxes the
    user reviewed on the other frames stay (a removed frame's boxes are kept in the correction log).
    """
    cut, source, key, result = current_selection(cut_id, conn)
    if not cut:
        raise LookupError('Active cut not found')
    if key is None:
        raise ValueError('This cut has no current frame selection; evaluate it first')
    _, _, _, base = base_selection(cut_id, conn)
    automatic = {item['source_frame_index'] for item in base['selected_frames']}
    frames = sorted(result['selected_frames'], key=lambda item: item['source_frame_index'])
    ordinals = [item['source_frame_index'] for item in frames]
    edits = edits_for(cut, conn)
    if add is not None:
        if add in ordinals:
            raise ValueError('That frame is already selected')
        if len(frames) >= MAX_FRAMES:
            raise ValueError(f'A cut can have at most {MAX_FRAMES} frames; remove one first')
        a, b = neighbours(frames, add)
        if a is None:
            raise ValueError('Frames can only be added after the first frame')
        match = next((t for ordinal, t in frames_between(source, a, b, cut) if ordinal == add), None)
        if match is None:
            raise ValueError('That frame is not inside this cut')
        edits['removed'] = [ordinal for ordinal in edits['removed'] if ordinal != add]
        if add not in automatic:
            edits['added'] = [*[item for item in edits['added'] if item['ordinal'] != add], {'ordinal': add, 'timestamp_seconds': match}]
    if remove is not None:
        if remove not in ordinals:
            raise ValueError('That frame is not selected')
        if remove == ordinals[0]:
            raise ValueError('The first frame cannot be removed')
        if len(frames) <= 2:
            raise ValueError('A cut keeps at least two frames')
        edits['added'] = [item for item in edits['added'] if item['ordinal'] != remove]
        if remove in automatic:
            edits['removed'] = sorted({*edits['removed'], remove})
    conn.execute('''INSERT INTO keyframe_edits(cut_id,cut_start,cut_end,added_json,removed_json) VALUES (?,?,?,?,?)
                    ON CONFLICT(cut_id) DO UPDATE SET cut_start=excluded.cut_start,cut_end=excluded.cut_end,
                    added_json=excluded.added_json,removed_json=excluded.removed_json,updated_at=CURRENT_TIMESTAMP''',
                 (cut_id, cut['start_time'], cut['end_time'], json.dumps(edits['added']), json.dumps(edits['removed'])))
    _, _, new_key, new_result = current_selection(cut_id, conn)
    if new_key == key:
        return new_result
    mark_stale(conn, cut_id, 'Target frames edited')
    carry_runs(conn, cut, new_key, new_result, prefer=key)
    return new_result


def carry_runs(conn, cut, key, result, prefer=None):
    """Move the cut's Target frames run onto the selection ``key`` instead of losing it (in the caller's transaction).

    A run made for the cut's current boundaries keeps its colours, names, boxes and frame reviews on every frame the
    new selection still has: the boxes of frames it lost go to the correction log (``frame_removed``) and frames it
    gained make it stale (``target_characters.uncovered``) until Detect again. The run on ``prefer`` (else the newest)
    is the one carried. Other runs, and every run of other boundaries (a hard-cut change), are archived and deleted.
    """
    from . import target_reviews
    keep = {item['source_frame_index'] for item in result['selected_frames']}
    runs = conn.execute('SELECT * FROM target_detection_runs WHERE cut_id=? ORDER BY rowid DESC', (cut['id'],)).fetchall()
    if any(run['selection_key'] == key for run in runs):
        carried = None
    else:
        same = [run for run in runs if run['cut_start'] == cut['start_time'] and run['cut_end'] == cut['end_time']]
        carried = next((run for run in same if run['selection_key'] == prefer), same[0] if same else None)
    for run in runs:
        if run['selection_key'] == key:
            continue
        if carried is None or run['id'] != carried['id']:
            target_reviews.archive_run(conn, run)
            conn.execute('DELETE FROM target_detection_runs WHERE id=?', (run['id'],))
            continue
        frames_json, candidates = json.loads(run['frames_json']), json.loads(run['candidates_json'])
        for ordinal in sorted({item['ordinal'] for item in frames_json} - keep):
            boxes = [target_reviews.box_row(row) for row in conn.execute('SELECT * FROM target_detections WHERE run_id=? AND frame_ordinal=?', (run['id'], ordinal))]
            if boxes:
                target_reviews.record(conn, run, 'frame_removed', boxes, frame_ordinal=ordinal)
            conn.execute('DELETE FROM target_detections WHERE run_id=? AND frame_ordinal=?', (run['id'], ordinal))
        frames_json = [item for item in frames_json if item['ordinal'] in keep]
        candidates = [item for item in candidates if item.get('frame_ordinal') is None or item.get('frame_ordinal') in keep]
        conn.execute('UPDATE target_detection_runs SET selection_key=?,frames_json=?,candidates_json=? WHERE id=?',
                     (key, json.dumps(frames_json), json.dumps(candidates), run['id']))


SEEK_MARGIN = 1.0   # seconds decoded before the first wanted frame: the decoder starts at the keyframe before it anyway
SEEK_MIN = 8.0      # a start this close to the beginning is cheaper to decode from the first frame
_TIMES = OrderedDict()


def frame_times(source):
    """Presentation times (seconds, sorted) of every video frame of ``source``, from the container's packets (no decoding,
    about 0.4 s for a 24-minute episode). A frame's position in this list is its ordinal."""
    stat = os.stat(source)
    key = (str(source), stat.st_size, stat.st_mtime_ns)
    if key not in _TIMES:
        out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', str(source)],
                             capture_output=True, text=True, check=True).stdout.split()
        _TIMES[key] = sorted(float(x) for x in out if x not in ('N/A', ''))
        while len(_TIMES) > 3:
            _TIMES.popitem(last=False)
    return _TIMES[key]


def seek_base(source, start):
    """The time to seek to for a decode that starts near ``start``, or ``None`` when the whole file is the cheaper or the only
    safe way (the start is early, or the packets give no usable timeline)."""
    if start is None or start < SEEK_MIN:
        return None
    try:
        times = frame_times(source)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if not times or any(b - a <= 0 for a, b in zip(times, times[1:])):
        return None  # duplicate presentation times: ordinals could not be told apart
    return max(0., start - SEEK_MARGIN)


def decoded(source, width, height, edge, start=None):
    """Stream grayscale images and FFmpeg presentation timestamps; never drop or duplicate frames.

    ``start`` (seconds) lets the decode begin shortly before it instead of at the first frame: a job for one cut near the end
    of an episode no longer decodes everything before it. The ordinals are the frames' positions in the whole file either way
    (the first decoded frame must be found in the container's own timeline; otherwise the decode starts from the beginning)."""
    scale = min(1, edge / max(width, height))
    w, h = max(2, round(width * scale)), max(2, round(height * scale))
    seek = seek_base(source, start)
    if seek:
        try:
            yield from _decoded(source, w, h, seek)
            return
        except SeekMismatch as exc:
            log.warning('Decoding %s from %.1fs did not line up with its frames (%s); decoding from the start', source, seek, exc)
    yield from _decoded(source, w, h, None)


class SeekMismatch(RuntimeError):
    """Raised before the first frame is yielded, when a seeked decode does not start where the container's frames say."""


def _decoded(source, w, h, seek):
    head = ['-ss', f'{seek:.6f}', '-copyts'] if seek else []
    cmd = ['ffmpeg', '-hide_banner', '-nostdin', '-nostats', '-loglevel', 'info', *head, '-i', str(source), '-map', '0:v:0', '-an', '-sn', '-dn', '-vf', f'scale={w}:{h},format=gray,showinfo', '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    stamps = queue.Queue()
    tail = deque(maxlen=20)
    def read_log():
        tb = None
        for raw in proc.stderr:
            line = raw.decode(errors='replace'); tail.append(line)
            if 'Parsed_showinfo' not in line: continue
            match = re.search(r'config in time_base:\s*(\d+)/(\d+)', line)
            if match: tb = int(match[1]) / int(match[2])
            match = re.search(r'\bn:\s*(\d+)\s+pts:\s*(-?\d+)', line)
            if match: stamps.put((int(match[1]), int(match[2]) * tb if tb is not None else None))
        stamps.put(None)
    thread = threading.Thread(target=read_log, daemon=True); thread.start()
    try:
        n = 0; last = -math.inf; base = 0
        while True:
            data = bytearray()
            while len(data) < w * h:
                part = proc.stdout.read(w * h - len(data))
                if not part: break
                data.extend(part)
            if not data: break
            if len(data) != w * h: raise RuntimeError('Incomplete decoded frame')
            stamp = stamps.get()
            if stamp is None or stamp[0] != n or stamp[1] is None or stamp[1] < last:
                raise RuntimeError('Missing or non-monotonic decoded presentation timestamp')
            last = stamp[1]
            if seek and n == 0:
                # The ordinal of the first decoded frame is where its own presentation time sits in the container's timeline.
                times = frame_times(source)
                base = bisect.bisect_left(times, last - 1e-3)
                if base >= len(times) or abs(times[base] - last) > 1e-3:
                    raise SeekMismatch(f'the first frame is at {last:.4f}s and the container has no frame there')
            yield base + n, last, np.frombuffer(data, dtype=np.uint8).reshape(h, w)
            n += 1
        if proc.wait() != 0: raise RuntimeError(''.join(tail)[-1800:])
        if stamps.get() is not None: raise RuntimeError('Unmatched decoded presentation timestamp')
    finally:
        if proc.poll() is None: proc.kill()
        proc.wait(); proc.stdout.close(); thread.join(timeout=2); proc.stderr.close()


def compare_cpu(a, b, mask, c):
    diff = cv2.absdiff(a, b).astype(np.float32)
    valid = mask
    global_score = min(1., float(diff[valid].mean()) / c['normalization'])
    regions = []
    for ys in np.array_split(np.arange(diff.shape[0]), c['grid']):
        for xs in np.array_split(np.arange(diff.shape[1]), c['grid']):
            region = diff[np.ix_(ys, xs)]; good = valid[np.ix_(ys, xs)]
            if good.any(): regions.append(min(1., float(region[good].mean()) / c['normalization']))
    regional = max(float(np.percentile(regions, 90)), .7 * max(regions))
    return global_score, regional, sum(x >= .15 for x in regions) / len(regions)


log = logging.getLogger('framewise.keyframes')
_GPU = None  # None: not resolved yet; False: numpy; else (torch, device)
_UPLOADS = OrderedDict()  # id(array) -> (array, tensor): a frame is compared against several others
_MASKS = OrderedDict()


def gpu():
    """``(torch, device)`` when ``KEYFRAME_DEVICE`` names a usable device (the aux worker's RTX), else ``None``."""
    global _GPU
    if _GPU is None:
        _GPU = False
        name = os.environ.get('KEYFRAME_DEVICE', 'cpu')
        if name != 'cpu':
            try:
                import torch
                if name.startswith('cuda') and not torch.cuda.is_available():
                    raise RuntimeError('CUDA is not available')
                _GPU = (torch, torch.device(name))
                log.info('Keyframe scoring runs on %s', name)
            except Exception as exc:  # noqa: BLE001 - the numpy scoring is always there
                log.warning('Keyframe scoring stays on the CPU: %s', exc)
    return _GPU or None


def _upload(array, torch, device):
    hit = _UPLOADS.get(id(array))
    if hit is not None and hit[0] is array:
        _UPLOADS.move_to_end(id(array))
        return hit[1]
    tensor = torch.from_numpy(np.ascontiguousarray(array)).to(device)
    _UPLOADS[id(array)] = (array, tensor)
    while len(_UPLOADS) > 24:
        _UPLOADS.popitem(last=False)
    return tensor


def _mask_data(mask, grid, torch, device):
    key = (id(mask), grid)
    hit = _MASKS.get(key)
    if hit is not None and hit['mask'] is mask:
        return hit
    rows = np.cumsum([0] + [len(x) for x in np.array_split(np.arange(mask.shape[0]), grid)])
    cols = np.cumsum([0] + [len(x) for x in np.array_split(np.arange(mask.shape[1]), grid)])
    counts = np.array([[mask[rows[i]:rows[i + 1], cols[j]:cols[j + 1]].sum() for j in range(grid)] for i in range(grid)], dtype=np.float64)
    data = {'mask': mask, 'valid': torch.from_numpy(mask.astype(np.float64)).to(device), 'total': float(mask.sum()), 'counts': counts,
            'rows': torch.as_tensor(rows, dtype=torch.long, device=device), 'cols': torch.as_tensor(cols, dtype=torch.long, device=device)}
    _MASKS[key] = data
    while len(_MASKS) > 8:
        _MASKS.popitem(last=False)
    return data


def compare_torch(a, b, mask, c, torch, device):
    """``compare_cpu`` in torch: the sums are exact integers in float64, so the scores match the numpy ones to rounding."""
    m = _mask_data(mask, c['grid'], torch, device)
    diff = (_upload(a, torch, device).to(torch.float64) - _upload(b, torch, device).to(torch.float64)).abs() * m['valid']
    summed = torch.nn.functional.pad(diff.cumsum(0).cumsum(1), (1, 0, 1, 0))[m['rows']][:, m['cols']]
    regions_sum = summed[1:, 1:] - summed[:-1, 1:] - summed[1:, :-1] + summed[:-1, :-1]
    packed = torch.cat([diff.sum().reshape(1), regions_sum.reshape(-1)]).cpu().numpy()
    global_score = min(1., float(packed[0]) / m['total'] / c['normalization'])
    counts, sums = m['counts'].reshape(-1), packed[1:]
    regions = [min(1., float(total / count) / c['normalization']) for total, count in zip(sums, counts) if count > 0]
    regional = max(float(np.percentile(regions, 90)), .7 * max(regions))
    return global_score, regional, sum(x >= .15 for x in regions) / len(regions)


def compare(a, b, mask, c):
    global _GPU
    using = gpu()
    if using is not None:
        try:
            return compare_torch(a, b, mask, c, *using)
        except Exception as exc:  # noqa: BLE001 - one failure and this process scores on the CPU from here on
            log.warning('Keyframe scoring on the GPU failed (%s); using the CPU', exc)
            _GPU = False
    return compare_cpu(a, b, mask, c)


def state_distance(a, b, mask, c):
    """Unclipped visual difference on a 0–1 grayscale scale, including regional changes."""
    raw_config = {**c, 'normalization': 255.0}
    global_change, regional_change, _ = compare(a, b, mask, raw_config)
    return max(global_change, regional_change)


def frame_budget(duration, configured):
    """Five frames per started five-second window, capped at 15 and the configured limit."""
    return min(configured, 15, 5 * math.ceil(duration / 5.0))


def frame_window(item):
    return int(item['relative_timestamp_seconds'] // 5.0)


def similarity(a, b, mask):
    x, y = a[mask].astype(np.float64), b[mask].astype(np.float64)
    mx, my = x.mean(), y.mean(); vx, vy = x.var(), y.var()
    return float(((2*mx*my + 6.5025) * (2*((x-mx)*(y-my)).mean() + 58.5225)) / ((mx*mx + my*my + 6.5025) * (vx+vy+58.5225)))


class Shot:
    def __init__(self, cut, settings, band):
        self.cut, self.c, self.band = cut, config(settings), band
        self.states = []; self.state_dropped = 0; self.events = []; self.event_count = 0; self.count = 0; self.prev = None; self.ref = None; self.active_event = None
        self.peak_g = self.peak_r = self.peak_a = self.peak_cov = 0.

    def add(self, ordinal, t, frame):
        c = self.c
        frame = frame.copy()
        frame[int(self.band['top'] * frame.shape[0]):math.ceil(self.band['bottom'] * frame.shape[0]), :] = 0
        frame = cv2.GaussianBlur(frame, (c['blur'], c['blur']), 0) if c['blur'] > 1 else frame
        if self.prev is None:
            self.mask = np.ones(frame.shape, dtype=bool)
            self.mask[int(self.band['top'] * frame.shape[0]):math.ceil(self.band['bottom'] * frame.shape[0]), :] = False
            if not self.mask.any(): raise RuntimeError('Subtitle mask leaves no usable pixels')
            self.first = self.ref = self.state_ref = frame
            g = r = a = cov = 0.
        else:
            g, r, cov = compare(frame, self.prev, self.mask, c)
            ag, ar, _ = compare(frame, self.first, self.mask, c)
            rg, rr, _ = compare(frame, self.ref, self.mask, c)
            a = max(.5*(ag+ar), .5*(rg+rr))
        score = c['global_weight']*g + c['regional_weight']*r + c['accumulated_weight']*a
        item = {'source_frame_index': ordinal, 'frame_index': self.count, 'timestamp_seconds': t,
                'relative_timestamp_seconds': t-self.cut['start_time'], 'global_change_score': 100*g,
                'regional_change_score': 100*r, 'accumulated_change_score': 100*a, 'change_score': 100*score, '_image': frame}
        if self.prev is not None and state_distance(frame, self.state_ref, self.mask, c) >= c['state_novelty_threshold']:
            self._record_state(item)
            self.state_ref = frame
        self.count += 1
        self.peak_g = max(self.peak_g, g); self.peak_r = max(self.peak_r, r); self.peak_a = max(self.peak_a, a); self.peak_cov = max(self.peak_cov, cov)
        strength = max(g, r, .5*(rg+rr) if self.prev is not None else 0)
        meaningful = strength >= c['event_threshold']
        if meaningful and c['ssim_low'] <= strength <= c['ssim_high'] and r <= 1.5*g and similarity(frame, self.prev, self.mask) >= c['ssim_threshold']: meaningful = False
        if meaningful:
            if self.active_event is None:
                self.active_event = {'peak': item, 'before': self.last, 'strength': strength}
                self.ref = frame
            elif strength > self.active_event['strength']:
                self.active_event.update(peak=item, strength=strength)
        elif self.active_event:
            self.active_event['after'] = item; self._record_event(self.active_event); self.ref = self.active_event['peak']['_image']; self.active_event = None
        self.prev = frame; self.last = item
        if self.count == 1: self.initial = item

    def _record_state(self, item):
        # Retain a bounded, time-spread set, including the latest state. Event peaks
        # are retained separately, so compacting these never removes transient evidence.
        self.states.append(item)
        if len(self.states) > 64:
            index = min(range(1, len(self.states) - 1),
                        key=lambda i: (self.states[i + 1]['timestamp_seconds'] - self.states[i - 1]['timestamp_seconds'], i))
            self.states.pop(index)
            self.state_dropped += 1

    def _record_event(self, event):
        self.event_count += 1
        self.events.append(event)
        if len(self.events) > 64:
            weakest = min(range(len(self.events)), key=lambda i: (self.events[i]['strength'], -i))
            self.events.pop(weakest)

    def finish(self):
        if not self.count: raise RuntimeError('No decoded frames within cut')
        if self.active_event: self.active_event['after'] = self.last; self._record_event(self.active_event); self.active_event = None
        c = self.c
        budget = frame_budget(self.cut['end_time'] - self.cut['start_time'], c['budget'])
        selected = [(self.initial, 'initial_state')]
        remaining = [(item, 'visual_state', -1) for item in self.states]
        for i, ev in enumerate(self.events):
            remaining.append((ev['peak'], 'localized_change_peak' if ev['peak']['regional_change_score'] > ev['peak']['global_change_score'] else 'global_change_peak', i))
            if ev['after']: remaining.append((ev['after'], 'event_after', i))
            if ev['before']: remaining.append((ev['before'], 'event_before', i))
        remaining.append((self.last, 'final_state', -1))
        threshold = c['state_novelty_threshold']
        distances = {}
        def distance(a, b):
            key = tuple(sorted((a['frame_index'], b['frame_index'])))
            if key not in distances:
                distances[key] = state_distance(a['_image'], b['_image'], self.mask, c)
            return distances[key]

        while len(selected) < budget and remaining:
            scored = []
            for item, reason, event in remaining:
                if any(item['frame_index'] == x['frame_index'] for x, _ in selected): continue
                if sum(frame_window(x) == frame_window(item) for x, _ in selected) >= 5: continue
                novelty = min(distance(item, x) for x, _ in selected)
                # A distinctive local event may affect a small part of the image.
                peak = event >= 0 and reason.endswith('peak')
                local_novelty = (min(max(compare(item['_image'], x['_image'], self.mask, c)[:2]) for x, _ in selected)
                                 if peak and novelty < threshold else 0)
                is_return = bool(
                    reason == 'final_state' and self.events and len(selected) > 1
                    and item['frame_index'] > self.events[-1]['peak']['frame_index']
                    and distance(item, self.initial) < threshold
                    and any(distance(x, self.initial) >= threshold for x, _ in selected[1:])
                    and not any(x['frame_index'] > self.events[-1]['peak']['frame_index']
                                and distance(item, x) < threshold for x, _ in selected[1:])
                )
                if novelty < threshold and not (peak and local_novelty >= c['novelty_threshold']) and not (is_return and len(selected) > 1):
                    continue
                temporal = min(abs(item['timestamp_seconds'] - x['timestamp_seconds']) for x, _ in selected) / max(.001, self.cut['end_time'] - self.cut['start_time'])
                # A peak is useful, but a saturated early peak must not crowd out
                # distinct stages of a continuous camera move.
                bonus = .02 if peak else 0
                scored.append((novelty + bonus + .06*temporal, -item['frame_index'], item, reason))
            if not scored: break
            _, _, item, reason = max(scored, key=lambda x: (x[0], x[1]))
            selected.append((item, reason))
            remaining = [x for x in remaining if x[0]['frame_index'] != item['frame_index']]

        def represented(item):
            return any(distance(item, chosen) < threshold for chosen, _ in selected)

        uncovered_states = sum(not represented(item) for item in self.states)
        covered_events = 0
        for event in self.events:
            before = event['before']['frame_index'] if event['before'] else event['peak']['frame_index']
            after = event['after']['frame_index'] if event['after'] else event['peak']['frame_index']
            if any(before <= item['frame_index'] <= after and
                   distance(item, event['peak']) < threshold
                   for item, _ in selected):
                covered_events += 1
        uncovered_events = self.event_count - covered_events
        limit_reached = len(selected) >= budget or any(sum(frame_window(x) == frame_window(item) for x, _ in selected) >= 5 for item in self.states if not represented(item))
        coverage_limited = bool(uncovered_events or (limit_reached and (uncovered_states or self.state_dropped)))
        shot_score = 100*min(1, .25*self.peak_g + .25*self.peak_r + .25*self.peak_a + .15*min(self.event_count/5, 1) + .10*self.peak_cov)
        frames = [{**{k:v for k,v in x.items() if k != '_image'}, 'reason': reason} for x, reason in sorted(selected, key=lambda y:y[0]['frame_index'])]
        return {'shot_id': self.cut['id'], 'start_timestamp_seconds': self.cut['start_time'], 'end_timestamp_seconds': self.cut['end_time'], 'duration_seconds': self.cut['end_time']-self.cut['start_time'], 'total_frames': self.count, 'shot_change_score': shot_score, 'change_level': 'low' if shot_score < 25 else 'moderate' if shot_score < 60 else 'high', 'coverage_limited': coverage_limited, 'detected_events': self.event_count, 'uncovered_events': uncovered_events, 'subtitle_mask': self.band, 'selected_frame_count': len(frames), 'selected_frames': frames}


def gather(conn, job):
    from . import db, media
    payload = json.loads(job['payload_json'])
    cut = db.one("""SELECT c.id,c.start_time,c.end_time,e.project_id,e.original_ext
        FROM cuts c JOIN episodes e ON e.id=c.episode_id WHERE c.id=? AND c.episode_id=? AND c.active=1""",
                 (job['unit_id'], job['episode_id']), conn=conn)
    if not cut:
        return {'skip': 'Cut archived or removed'}
    source = media.episode_dir(cut.pop('project_id'), job['episode_id']) / f"original{cut.pop('original_ext')}"
    settings = payload['keyframe_settings']
    band = mask_for(job['episode_id'], settings, conn)
    try:
        key = stored_key(conn, job['episode_id'], cut, source, settings)
    except OSError:
        return {'skip': 'Original video unavailable'}
    return {'cut': cut, 'mask': band, 'cache_key': key}


def inputs(conn, job):
    from . import job_inputs
    return job_inputs.fingerprint(job.get('gathered') or gather(conn, job))


def mark_stale(conn, cut_id, reason):
    """Mark the cut's results built on its keyframes stale."""
    conn.execute("""UPDATE analysis_results SET stale_reason=?
        WHERE cut_id=? AND superseded_by IS NULL AND
        (json_extract(settings_json,'$.structured_type') IN ('keyframe_analysis','performance_beats','consistency_summary')
         OR title='Cut summary')""", (reason, cut_id))


def invalidate(conn, job):
    mark_stale(conn, job['unit_id'], 'Target frame selection changed')


def process(job, owner, episode, payload, source):
    from . import db, job_inputs, media, worker
    settings = payload['keyframe_settings']
    with db.connect() as conn:
        conn.execute('BEGIN')
        active = conn.execute('SELECT id FROM cuts WHERE episode_id=? AND active=1 ORDER BY start_time', (episode['id'],)).fetchall()
        requested = None if payload.get('all_cuts') else set(payload.get('cut_ids', [cut['id'] for cut in payload.get('cuts', [])]))
        units = [job_inputs.JobInputs(conn, job, owner, row['id']) for row in active
                 if requested is None or row['id'] in requested]
        missing = [unit for unit in units if not unit.data.get('skip') and not conn.execute(
            'SELECT 1 FROM keyframe_results WHERE cache_key=?', (unit.data['cache_key'],)).fetchone()]
    if not missing:
        if not units:
            return 'Skipped · no active cuts'
        if all(unit.data.get('skip') for unit in units):
            return f"Skipped · {units[0].data['skip']}"
        return 'Complete'
    info = media.probe(source)
    worker.stage(job['id'], owner, episode['id'], 'Selecting keyframes')
    index, shot = 0, None

    def save(current, unit):
        result = {**current.finish(), 'input_fingerprint': unit.stamp, 'input_settings': settings}
        cut_id, key = unit.job['unit_id'], unit.data['cache_key']
        with unit.publish() as conn:
            conn.execute('INSERT INTO keyframe_results(cache_key,episode_id,cut_id,result_json) VALUES (?,?,?,?)',
                         (key, episode['id'], cut_id, json.dumps(result)))
            # The user's added and removed frames apply to the new selection too.
            key, selection = apply_edits(key, result, edits_for(unit.data['cut'], conn))
            # The Target frames run of these boundaries moves onto the new selection with the user's work.
            carry_runs(conn, unit.data['cut'], key, selection)

    for ordinal, timestamp, frame in decoded(source, info['width'], info['height'], settings['longest_edge'], missing[0].data['cut']['start_time']):
        if ordinal % 128 == 0:
            with db.connect() as conn:
                worker.require_lease(conn, job['id'], owner)
        while index < len(missing) and timestamp >= missing[index].data['cut']['end_time']:
            if shot is None:
                raise RuntimeError('No decoded frames within cut')
            save(shot, missing[index])
            index += 1
            shot = None
        if index == len(missing):
            break
        unit = missing[index]
        cut = unit.data['cut']
        if timestamp >= cut['start_time']:
            if shot is None:
                shot = Shot(cut, settings, unit.data['mask'])
            shot.add(ordinal, timestamp, frame)
    if index < len(missing) and shot is not None:
        save(shot, missing[index])
        index += 1
    if index < len(missing):
        raise RuntimeError('Video ended before all cuts were decoded')
    return 'Complete'


def run_job(job_id, owner):
    """The ``keyframes`` job from claim to done: the aux worker's thread runs it (the RTX scores the frames), and the API's
    media worker only while no aux worker serves."""
    from . import db, media, worker
    job = db.one("SELECT * FROM jobs WHERE id=? AND status='running' AND lease_owner=?", (job_id, owner))
    if not job:
        return
    episode = db.one('SELECT * FROM episodes WHERE id=?', (job['episode_id'],))
    if not episode:
        return
    original = media.episode_dir(episode['project_id'], episode['id']) / f"original{episode['original_ext']}"
    try:
        label = process(job, owner, episode, json.loads(job['payload_json']), original)
        with db.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            worker.require_lease(conn, job_id, owner)
            conn.execute("UPDATE jobs SET status='done',stage=?,error=NULL,lease_owner=NULL,lease_until=NULL,updated_at=CURRENT_TIMESTAMP WHERE id=?", (label, job_id))
            worker.sync_episode_status(conn, episode['id'])
    except worker.LeaseLost:
        return
    except Exception as exc:  # noqa: BLE001
        worker.fail_job(job_id, owner, episode['id'], exc)
        log.exception('Keyframe selection failed for episode %s', episode['id'])
