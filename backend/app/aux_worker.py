"""The auxiliary-device worker: character detection, point detection, DWPose for the keyframe stage and the keyframe
selection on the RTX (CUDA), beside Qwen4.

Qwen4 owns the R9700 through its standalone server, so the small vision models (AniRef, CCIP, DWPose) run here on their
own device: a ``character_detect`` job (lane ``aux``, resource ``aux_gpu``) no longer waits for visual analysis or text
work, and they no longer wait for it. ``job_scopes.conflict`` keeps one ``aux_gpu`` job at a time, shared with the
audio worker. Compose sets ``CLAIM_AUX_LANE=0`` on the inference worker when this service runs; without it the
inference worker claims the lane itself, as before. The models stay loaded between jobs (`AUX_KEEP_MODELS=0` turns it
off) and are released after ``AUX_IDLE_RELEASE_SECONDS`` (300) without an aux job, so an idle worker gives the RTX
back (it held 5.2 GB idle against 0.7 GB fresh, and the review agent's Whisper in ComfyUI ran out of memory beside
it, 2026-12-17); ``0`` keeps them for the worker's life. Restart this worker after changing the modules it imports.

Two more things run on the RTX here, on their own threads so they never wait for a detection job (and it never waits
for them): ``pose_service`` answers the keyframe stage's DWPose requests (the inference worker has no CUDA), and the
``keyframes`` lane claims the keyframe selection, whose frame scoring runs on this device (``KEYFRAME_DEVICE=cuda``).
The API's media worker claims ``keyframes`` itself, on the CPU, only while this worker's heartbeat is stale.

Since 2026-12-15 the ``aux`` lane also has ``subtitle_locate`` (WeVisOne finds the subtitle strip, ``subtitle_locate.py``):
the model is loaded for that job only and released after it. ``aux_state`` publishes this worker's heartbeat and lanes.
"""
import json
import logging
import os
import threading
import time

from . import anime_bulk, aux_room, db, gpu_device, inference_worker, job_kinds, worker

log = logging.getLogger('framewise.aux_worker')

KEEP_MODELS = os.environ.get('AUX_KEEP_MODELS', '1') != '0'
IDLE_RELEASE = float(os.environ.get('AUX_IDLE_RELEASE_SECONDS', '300') or 0)


def holds_models(runtime):
    return runtime is not None and (runtime.detector is not None or runtime.embedder is not None or runtime.gallery is not None
                                    or 'target_pose' in runtime.__dict__)


def release_when_idle(runtime, idle_since, now=None):
    """Close the kept models once the worker has had no job for ``IDLE_RELEASE`` seconds; True when it released."""
    now = time.monotonic() if now is None else now
    if IDLE_RELEASE <= 0 or not holds_models(runtime) or now - idle_since < IDLE_RELEASE:
        return False
    runtime.close()  # drops the models and empties PyTorch's CUDA cache (also what the keyframe scoring left reserved)
    log.info('Aux worker released its models after %.0f s without a job', now - idle_since)
    return True


def empty_cuda_cache():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def release_on_request(runtime, since):
    """The audio worker asked for room (``aux_room.make_room``): drop the kept models and PyTorch's cache now, also
    what the keyframe scoring left reserved when no model is loaded. Returns the request time handled, else ``since``."""
    at = aux_room.release_requested_since(since)
    if at is None:
        return since
    if holds_models(runtime):
        runtime.close()
    else:
        empty_cuda_cache()
    log.info('Aux worker let go of its models and cached GPU memory for an audio job')
    return at


def make_room_for(pipeline, runtime):
    """Before an aux job, under the ``aux`` lock: when the RTX is short, ComfyUI unloads its models and this worker drops
    its own kept ones (they load again for the job). The audio worker does the same for its jobs (``aux_room``)."""
    def drop_own():
        if holds_models(runtime):
            runtime.close()
        else:
            empty_cuda_cache()
    return aux_room.make_room(pipeline, ask_aux=drop_own)


def run(job_id, owner, runtime=None):
    job = db.one('SELECT pipeline,payload_json,episode_id FROM jobs WHERE id=?', (job_id,))
    payload = json.loads(job['payload_json'])
    kind = job_kinds.KINDS[job['pipeline']]
    if kind.handler:
        kind.run(job_id, owner)
    elif job['pipeline'] == 'character_detect' and payload.get('workflow') in inference_worker.CHARACTER_WORKFLOWS:
        inference_worker.run_character_detection(job_id, owner, payload, job['episode_id'], runtime)
    else:
        # The older WeVisOne + Qwen matcher needs the inference worker's text server: it is not run here.
        inference_worker.fail_job(job_id, owner, job['episode_id'],
                                  RuntimeError('This older character detection job cannot run any more; queue character detection again.'))


def keyframe_lane():
    """Keyframe selection jobs, one at a time, beside the main loop (the decode and the scoring use no model)."""
    from . import keyframes
    while True:
        try:
            claimed = worker.claim_job(('keyframes',))
            if not claimed:
                time.sleep(2)
                continue
            job_id, owner = claimed
            done = threading.Event()
            beat = threading.Thread(target=worker.heartbeat, args=(job_id, owner, done), daemon=True)
            beat.start()
            try:
                keyframes.run_job(job_id, owner)
            except (inference_worker.SummaryCancelled, worker.LeaseLost):
                log.info('Keyframe job %s stopped before its next checkpoint', job_id)
            finally:
                done.set()
                beat.join(timeout=1)
        except Exception:
            log.exception('Keyframe lane error')
            time.sleep(2)


def main():
    logging.basicConfig(level=logging.INFO)
    db.init_db()
    inference_worker.start_point_detect()
    from . import pose_service
    pose_service.start()
    threading.Thread(target=keyframe_lane, name='keyframe-lane', daemon=True).start()
    pipelines = job_kinds.pipelines_for('aux')
    log.info('Aux worker claiming %s', ', '.join(pipelines))
    # Queueing code hands work to this device only while this beats (aux_state.serves); else it stays on the CPU.
    from . import aux_state
    aux_state.start((*pipelines, 'keyframes'), device=os.environ.get('WEVISONE_DEVICE'))
    runtime = anime_bulk.BulkRuntime() if KEEP_MODELS else None
    log.info('Aux worker keeps its models loaded between jobs: %s (released after %.0f s idle)', KEEP_MODELS, IDLE_RELEASE)
    idle_since = time.monotonic()
    handled_request = time.time()  # requests from before this start found nothing loaded
    while True:
        try:
            claimed = worker.claim_job(pipelines)
            if not claimed:
                handled_request = release_on_request(runtime, handled_request)
                release_when_idle(runtime, idle_since)
                time.sleep(2)
                continue
            job_id, owner = claimed
            done = threading.Event()
            beat = threading.Thread(target=worker.heartbeat, args=(job_id, owner, done), daemon=True)
            beat.start()
            try:
                with gpu_device.hold(lambda: inference_worker.check_summary_lease(job_id, owner), device='aux'):
                    pipeline = (db.one('SELECT pipeline FROM jobs WHERE id=?', (job_id,)) or {'pipeline': None})['pipeline']
                    make_room_for(pipeline, runtime)
                    run(job_id, owner, runtime)
            except (inference_worker.SummaryCancelled, worker.LeaseLost):
                log.info('Aux job %s stopped before its next checkpoint', job_id)
            except Exception:
                if runtime is not None:
                    runtime.close()  # a failure may leave a model in a bad state: load fresh models for the next job
                raise
            finally:
                done.set()
                beat.join(timeout=1)
                idle_since = time.monotonic()
                # A job that failed inside its own handler (subtitle_locate out of memory, 2026-12-17) left ~9 GB
                # reserved in PyTorch's cache until the next release; kept models stay, only unused blocks go.
                empty_cuda_cache()
        except Exception:
            log.exception('Aux worker error')
            time.sleep(2)


if __name__ == '__main__':
    main()
