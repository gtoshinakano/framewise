"""The auxiliary-device worker: character detection and point detection on the RTX (CUDA), beside Qwen4.

Qwen4 owns the R9700 through its standalone server, so the small vision models (AniRef, CCIP, DWPose) run here on their
own device: a ``character_detect`` job (lane ``aux``, resource ``aux_gpu``) no longer waits for visual analysis or text
work, and they no longer wait for it. ``job_scopes.conflict`` keeps one ``aux_gpu`` job at a time, shared with the
audio worker. Compose sets ``CLAIM_AUX_LANE=0`` on the inference worker when this service runs; without it the
inference worker claims the lane itself, as before. The models stay loaded between jobs (`AUX_KEEP_MODELS=0` turns it
off). Restart this worker after changing the modules it imports.
"""
import json
import logging
import os
import threading
import time

from . import anime_bulk, db, gpu_device, inference_worker, job_kinds, worker

log = logging.getLogger('framewise.aux_worker')

KEEP_MODELS = os.environ.get('AUX_KEEP_MODELS', '1') != '0'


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


def main():
    logging.basicConfig(level=logging.INFO)
    db.init_db()
    inference_worker.start_point_detect()
    pipelines = job_kinds.pipelines_for('aux')
    log.info('Aux worker claiming %s', ', '.join(pipelines))
    runtime = anime_bulk.BulkRuntime() if KEEP_MODELS else None
    log.info('Aux worker keeps its models loaded between jobs: %s', KEEP_MODELS)
    while True:
        try:
            claimed = worker.claim_job(pipelines)
            if not claimed:
                time.sleep(2)
                continue
            job_id, owner = claimed
            done = threading.Event()
            beat = threading.Thread(target=worker.heartbeat, args=(job_id, owner, done), daemon=True)
            beat.start()
            try:
                with gpu_device.hold(lambda: inference_worker.check_summary_lease(job_id, owner), device='aux'):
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
        except Exception:
            log.exception('Aux worker error')
            time.sleep(2)


if __name__ == '__main__':
    main()
