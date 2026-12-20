"""The voices of an episode without its music and effects: ``vocals.wav`` beside ``audio.wav`` (job kind ``vocals``).

The person checks lines against it in the line editor: the waveform draws both tracks, so sound with no voice in it
(music, effects) and voice no line covers stand out, and the editor can play the voices alone.

Mel-Band RoFormer (``mel_band_roformer.py``, the vocal model the review agent's ComfyUI uses) runs on the audio worker's
device (the RTX) over the original's first audio stream at 44.1 kHz stereo, in 8 s windows that overlap by half and are
cross-faded exactly as the ComfyUI node does. The result is written as 16 kHz mono PCM, the same clock and format as
``audio.wav``, so every reader of ``audio.wav`` (waveform peaks, playback) can read it the same way. ``vocals.json`` beside it
says which ``audio.wav`` and model it was made from: a new Prepare makes it stale. The original is never touched.
Nothing is a result: no revision, no stale marks, no approval.
"""
import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

from . import db, job_inputs, media, worker

log = logging.getLogger('framewise.vocals')

FILENAME = 'vocals.wav'
SIDECAR = 'vocals.json'
MODEL_PATH = Path(os.environ.get('MELBAND_MODEL_PATH', '/models/melband/MelBandRoformer_fp32.safetensors'))
MODEL_ID = 'Kijai/MelBandRoFormer_comfy:MelBandRoformer_fp32'
RATE = 44100
CHUNK = 352800        # 8 s at 44.1 kHz, the window the model was run with
STEP = CHUNK // 2     # windows overlap by half
FADE = CHUNK // 10    # cross-fade at each window's edges
OUTPUT_RATE = 16000


def _identity(path: Path):
    try:
        stat = path.stat()
    except OSError:
        return None
    return [path.name, stat.st_size, stat.st_mtime_ns]


def state(directory: Path) -> dict:
    """``{'state': 'ready'|'stale'|'missing', 'version'}``: ready while ``vocals.wav`` was made from the current ``audio.wav``."""
    vocals = directory / FILENAME
    if not vocals.is_file():
        return {'state': 'missing', 'version': None}
    try:
        made = json.loads((directory / SIDECAR).read_text())
    except (OSError, ValueError):
        made = {}
    version = str(made.get('created') or vocals.stat().st_mtime_ns)
    current = _identity(directory / 'audio.wav')
    fresh = isinstance(made, dict) and made.get('audio') == current
    return {'state': 'ready' if fresh else 'stale', 'version': version}


def ready_path(directory: Path) -> Path | None:
    return directory / FILENAME if state(directory)['state'] == 'ready' else None


def gather(conn, job):
    episode = db.one('SELECT id,project_id,original_ext,duration,has_audio FROM episodes WHERE id=?', (job['episode_id'],), conn=conn)
    directory = media.episode_dir(episode['project_id'], episode['id'])
    return {'episode': episode, 'original': _identity(directory / f"original{episode['original_ext']}"),
            'audio': _identity(directory / 'audio.wav')}


def inputs(conn, job):
    return job_inputs.fingerprint(job.get('gathered') or gather(conn, job))


def invalidate(conn, job):
    """Nothing is built on the voice track: it is only shown and played."""


def queue(conn, episode_id):
    """Queue a separation in the caller's transaction (an identical active request is reused)."""
    return worker.enqueue_in(conn, episode_id, 'vocals')


def window(first: bool, last: bool, length: int):
    import numpy as np
    weights = np.ones(CHUNK, dtype=np.float32)
    if not first:
        weights[:FADE] = np.linspace(0, 1, FADE, dtype=np.float32)
    if not last:
        weights[-FADE:] = np.linspace(1, 0, FADE, dtype=np.float32)
    return weights[:length]


def overlap_add(blocks, separate):
    """Cross-fade ``separate`` over windows of two consecutive blocks, block by block.

    ``blocks`` yields (2, n) float32 arrays of ``STEP`` samples (the last may be shorter); ``separate(part)`` returns the mono
    voices of one (2, CHUNK) window. Yields the mono voices of each block in order, so nothing longer than a window is held.
    """
    import numpy as np
    blocks = iter(blocks)
    current = next(blocks, None)
    pending = None
    first = True
    while current is not None and current.shape[1]:
        following = next(blocks, None)
        following = following if following is not None else np.zeros((2, 0), np.float32)
        last = following.shape[1] < STEP
        part = np.concatenate([current, following], axis=1)
        length = part.shape[1]
        if length < CHUNK:
            mode = 'reflect' if length > CHUNK // 2 + 1 else 'constant'
            part = np.pad(part, ((0, 0), (0, CHUNK - length)), mode=mode)
        voices = separate(part)[:length]
        weights = window(first, last, length)
        size = current.shape[1]
        total, weight = voices[:size] * weights[:size], weights[:size].copy()
        if pending is not None:
            total += pending[0][:size]
            weight += pending[1][:size]
        yield total / np.maximum(weight, 1e-8)
        pending = (voices[size:] * weights[size:], weights[size:])
        if last:
            if following.shape[1]:
                yield pending[0] / np.maximum(pending[1], 1e-8)
            return
        current, first = following, False


def _read_blocks(stream):
    import numpy as np
    size = STEP * 2 * 4
    while True:
        data = bytearray()
        while len(data) < size:
            chunk = stream.read(size - len(data))
            if not chunk:
                break
            data += chunk
        usable = len(data) - len(data) % 8
        if not usable:
            return
        yield np.frombuffer(bytes(data[:usable]), dtype='<f4').reshape(-1, 2).T.copy()
        if len(data) < size:
            return


def separate_file(source: Path, target: Path, model, device, progress=None):
    """Write the voices of ``source``'s first audio stream to ``target`` (16 kHz mono PCM)."""
    import numpy as np
    import torch

    def run_model(part):
        with torch.inference_mode():
            out = model(torch.from_numpy(part).to(device).unsqueeze(0))[0]
        return out.mean(dim=0).float().cpu().numpy()

    with tempfile.TemporaryFile() as decode_errors, tempfile.TemporaryFile() as encode_errors:
        decode = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(source), '-map', '0:a:0', '-vn',
                                   '-ac', '2', '-ar', str(RATE), '-f', 'f32le', '-'], stdout=subprocess.PIPE, stderr=decode_errors)
        encode = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-f', 'f32le', '-ar', str(RATE), '-ac', '1',
                                   '-i', '-', '-ar', str(OUTPUT_RATE), '-ac', '1', '-c:a', 'pcm_s16le', str(target)],
                                  stdin=subprocess.PIPE, stderr=encode_errors)
        written = 0
        try:
            for voices in overlap_add(_read_blocks(decode.stdout), run_model):
                encode.stdin.write(np.ascontiguousarray(voices, dtype='<f4').tobytes())
                written += len(voices)
                if progress:
                    progress(written / RATE)
            encode.stdin.close()
            decode.wait()
            encode.wait()
        finally:
            for proc in (decode, encode):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            for pipe in (decode.stdout, encode.stdin):
                if not pipe.closed:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        if decode.returncode != 0 or encode.returncode != 0 or not written:
            decode_errors.seek(0)
            encode_errors.seek(0)
            detail = (decode_errors.read() + encode_errors.read()).decode(errors='replace').strip()
            raise RuntimeError(f"Could not separate the voices: {detail[-600:] or 'no audio was decoded'}")
    return written / RATE


def process(job_id, owner):
    job = db.one("SELECT * FROM jobs WHERE id=? AND status='running' AND lease_owner=?", (job_id, owner))
    if not job:
        return
    directory = partial = model = None
    try:
        with db.connect() as conn:
            conn.execute('BEGIN')
            snapshot = job_inputs.JobInputs(conn, job, owner)
        episode = snapshot.data['episode']
        directory = media.episode_dir(episode['project_id'], episode['id'])
        if not episode['has_audio']:
            with snapshot.publish(invalidate=False) as conn:
                finish(conn, job_id, episode['id'], 'Skipped · this video has no audio track')
            return
        source = directory / f"original{episode['original_ext']}"
        if not source.is_file():
            source = directory / 'audio.wav'
        if not source.is_file():
            raise RuntimeError('The episode has no audio to separate: run Prepare first.')
        if not MODEL_PATH.is_file():
            raise RuntimeError('The voice separator (Mel-Band RoFormer) is not installed: run '
                               '`python3 scripts/install-model.py melband-roformer` on the host and recreate the audio worker.')
        import torch
        from . import mel_band_roformer
        device = os.environ.get('VOCALS_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
        worker.stage(job_id, owner, episode['id'], 'Loading the voice separator')
        started = time.monotonic()
        model = mel_band_roformer.load(MODEL_PATH, device)
        duration = float(episode['duration'] or 0)
        shown = [0.0, -1]

        def progress(seconds):
            percent = int(100 * seconds / duration) if duration > 0 else 0
            if percent != shown[1] and time.monotonic() - shown[0] >= 3:
                shown[:] = [time.monotonic(), percent]
                worker.stage(job_id, owner, episode['id'], f'Separating voices · {min(percent, 99)}%')

        partial = directory / 'vocals.partial.wav'
        seconds = separate_file(source, partial, model, device, progress)
        took = round(time.monotonic() - started, 1)
        log.info('vocals %s: %.0f s of audio in %.1f s on %s', episode['id'], seconds, took, device)
        with snapshot.publish(invalidate=False) as conn:
            partial.replace(directory / FILENAME)
            made = {'audio': snapshot.data['audio'], 'original': snapshot.data['original'], 'model': MODEL_ID, 'source': source.name,
                    'device': device, 'seconds': round(seconds, 3), 'took_seconds': took, 'created': time.time_ns(), 'job_id': job_id}
            (directory / SIDECAR).write_text(json.dumps(made))
            conn.execute('UPDATE jobs SET input_json=? WHERE id=?', (json.dumps({'fingerprint': snapshot.stamp, **made}), job_id))
            padded = ''
            try:
                from . import line_padding
                report = line_padding.pad_episode(conn, episode['id'], reason='voice track')
                padded = f" · {report['padded']} lines wrapped in their voice"
            except Exception:
                log.exception('Padding the lines of %s failed', episode['id'])
            finish(conn, job_id, episode['id'], f'Complete · {seconds / 60:.1f} min in {took:.0f} s{padded}')
    except worker.LeaseLost:
        log.info('Voice separation %s stopped before publishing', job_id)
    except Exception as exc:
        log.exception('Voice separation failed: %s', job_id)
        worker.fail_job(job_id, owner, job['episode_id'], exc)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
        del model


def finish(conn, job_id, episode_id, stage='Complete'):
    conn.execute("UPDATE jobs SET status='done',stage=?,error=NULL,lease_owner=NULL,lease_until=NULL,updated_at=CURRENT_TIMESTAMP WHERE id=?",
                 (stage, job_id))
    worker.sync_episode_status(conn, episode_id)
