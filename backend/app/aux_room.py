"""Make room on the RTX 4060 Ti before an audio job (2026-12-17).

The card is shared by three processes Framewise does not schedule together: the audio worker, the aux worker (its kept
AniRef/CCIP/DWPose and PyTorch's cache, released only after ``AUX_IDLE_RELEASE_SECONDS``) and the script-writer
project's ComfyUI (the review agent's ears and checks), which keeps every model it loaded until told otherwise. A
transcription failed with "CUDA out of memory" while ComfyUI held 6.2 GB and the aux worker 9 GB.

``make_room(pipeline)`` runs in the audio worker under the ``aux`` device lock, so no aux job can start meanwhile. When
the card has less free memory than the job needs (``NEEDS_MB``, ``AUX_ROOM_MB`` overrides them all) it asks every
ComfyUI in ``AUX_FREE_COMFYUI_URLS`` to unload its cached models (``POST /free``: they load again on their next use) and
asks the aux worker to drop its kept models (a request file in ``DATA_DIR`` the idle worker reads within 2 s), then waits
up to ``AUX_ROOM_WAIT_SECONDS`` for the memory to come back. It never fails a job: a card that stays short is logged and
the job runs as before. Stdlib only; PyTorch is used when present to read the free memory.

Since 2026-12-23 the aux worker calls it too, before each of its own jobs under the same lock, with ``ask_aux`` dropping
its own kept models in place (``aux_worker.make_room_for``); ``subtitle_locate`` also retries once after an out-of-memory
error, making room again first, because ComfyUI can load a model between the check and WeVisOne's load.
"""
import json
import logging
import os
import time
import urllib.request

from . import db

log = logging.getLogger('framewise.aux_room')

REQUEST_FILE = '.aux-release-request'
# Free VRAM (MB) each audio job wants before it starts. Transcription loads Community-1, Qwen3-ASR and its aligner.
# The aux worker's own jobs ask too (2026-12-23): WeVisOne for the subtitle strip reached 9.1 GB in the process while
# loading, and failed beside ComfyUI's 6 GB; character detection failed beside ComfyUI's 13.8 GB on 2026-12-22.
NEEDS_MB = {'transcribe': 8000, 'voice_sample': 3000, 'voice_resolver': 3000, 'vocals': 3000,
            'subtitle_locate': 10500, 'character_detect': 3000, 'second_ear': 4000}
DEFAULT_NEED_MB = 4000


def comfyui_urls():
    raw = os.environ.get('AUX_FREE_COMFYUI_URLS', 'http://192.168.0.6:8189')
    return [url.strip().rstrip('/') for url in raw.split(',') if url.strip()]


def needed_mb(pipeline):
    override = os.environ.get('AUX_ROOM_MB', '').strip()
    if override:
        return int(override)
    return NEEDS_MB.get(pipeline, DEFAULT_NEED_MB)


def free_mb():
    """Free memory of this process's CUDA device in MB (the whole card, every process), or None without CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return torch.cuda.mem_get_info()[0] // 2 ** 20
    except Exception:  # noqa: BLE001 - no torch or no device: nothing to measure
        return None


def free_comfyui(url, timeout=10):
    """Ask one ComfyUI to unload its cached models and node outputs; True when it accepted."""
    body = json.dumps({'unload_models': True, 'free_memory': True}).encode()
    request = urllib.request.Request(f'{url}/free', data=body, headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 300
    except Exception as exc:  # noqa: BLE001 - ComfyUI down or elsewhere: nothing of it to free
        log.info('Could not ask ComfyUI at %s to free its models: %s', url, exc)
        return False


def request_release():
    """Tell the aux worker to drop its kept models at its next idle moment."""
    (db.DATA_DIR / REQUEST_FILE).write_text(str(time.time()))


def release_requested_since(since):
    """The time of a release request made after ``since`` (a ``time.time()`` value), else None."""
    try:
        at = float((db.DATA_DIR / REQUEST_FILE).read_text().strip() or 0)
    except (OSError, ValueError):
        return None
    return at if at > since else None


def is_out_of_memory(exc):
    """True for PyTorch's CUDA out-of-memory error (matched by name so this module needs no torch)."""
    return type(exc).__name__ == 'OutOfMemoryError' or 'CUDA out of memory' in str(exc)


def make_room(pipeline, *, measure=free_mb, free_comfy=free_comfyui, ask_aux=request_release,
              wait=None, sleep=time.sleep, clock=time.monotonic):
    """Free the card for ``pipeline`` when it is short; returns what happened (for the log), never raises."""
    try:
        need = needed_mb(pipeline)
        before = measure()
        if before is None or before >= need:
            return {'needed_mb': need, 'free_mb': before, 'freed': False}
        comfy = [url for url in comfyui_urls() if free_comfy(url)]
        ask_aux()
        wait = float(os.environ.get('AUX_ROOM_WAIT_SECONDS', '20')) if wait is None else wait
        deadline = clock() + wait
        after = measure()
        while (after is None or after < need) and clock() < deadline:
            sleep(1.0)
            after = measure()
        outcome = {'needed_mb': need, 'free_mb': before, 'freed': True, 'free_after_mb': after, 'comfyui': comfy}
        if after is not None and after >= need:
            log.info('Made room on the aux GPU for %s: %s MB free -> %s MB (ComfyUI freed: %s)', pipeline, before, after, comfy or 'none')
        else:
            log.warning('The aux GPU is still short for %s after freeing ComfyUI and the aux worker: %s MB free, %s MB wanted. '
                        'Another process holds the rest; the job runs anyway.', pipeline, after, need)
        return outcome
    except Exception as exc:  # noqa: BLE001 - making room is best effort, the job decides
        log.warning('Could not make room on the aux GPU for %s: %s', pipeline, exc)
        return {'error': str(exc)}
