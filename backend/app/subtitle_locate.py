"""The ``subtitle_locate`` job: find an episode's burned-in subtitle strip with WeVisOne on the auxiliary GPU (the RTX).

Stage 1 of the ``subtitles`` job (``subtitle_pipeline``) used to run WeVisOne-4B in float32 on the inference worker's CPU
(Qwen4 owns the R9700 and the ROCm image sees no GPU), which took every core and about 19 GB of RAM. Since 2026-12-15 a
subtitle request queues this job first, on lane ``aux`` with resource ``aux_gpu`` (one RTX job at a time, beside audio and
character detection), and the ``subtitles`` job depends on it. It saves the strip in ``subtitle_bands``; the subtitle job
takes it from there and only scans and reads.

Graceful by design: the request queues this step only while an aux worker serves it (``aux_state.serves``); otherwise,
and for jobs queued before this existed, the subtitle job locates in place as before. The inference worker claims a
queued locate job itself while no aux worker serves (``inference_worker.aux_pipelines``). WeVisOne is loaded for the job
and released afterwards, so its ~9 GB do not stay beside the audio models.
"""
import json
import logging
import time
import uuid

from . import aux_room, db, job_inputs, media, worker

log = logging.getLogger('framewise.subtitle_locate')

PIPELINE = 'subtitle_locate'
PROGRESS_SECONDS = 1.5

SCHEMA = """
CREATE TABLE IF NOT EXISTS subtitle_bands (
    id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, input_fingerprint TEXT NOT NULL, media_json TEXT NOT NULL,
    band_json TEXT NOT NULL, device TEXT, seconds REAL, job_id TEXT, created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS subtitle_bands_episode_idx ON subtitle_bands(episode_id, created_at);
"""


def init_schema(conn):
    conn.executescript(SCHEMA)


def _media_key(media):
    return json.dumps(media or {}, sort_keys=True)


def saved_band(conn, episode_id, stamp, media):
    """The strip located for exactly these inputs, else the newest one of the same video files (the transcript only
    chooses which frames are probed; the strip is a property of the video). None when there is none."""
    try:
        row = conn.execute('SELECT * FROM subtitle_bands WHERE episode_id=? AND input_fingerprint=? ORDER BY created_at DESC LIMIT 1',
                           (episode_id, stamp)).fetchone()
        if not row:
            row = conn.execute('SELECT * FROM subtitle_bands WHERE episode_id=? AND media_json=? ORDER BY created_at DESC LIMIT 1',
                               (episode_id, _media_key(media))).fetchone()
    except Exception:  # noqa: BLE001 - an old database without the table
        return None
    if not row:
        return None
    return {'band': json.loads(row['band_json']), 'seconds': row['seconds'], 'device': row['device']}


def queue(conn, episode_id, depends_on=()):
    """Queue the locate step inside the caller's transaction when an aux worker serves it; None otherwise (the subtitle
    job then locates in place)."""
    from . import aux_state
    if not aux_state.serves(PIPELINE):
        return None
    payload = {'depends_on': list(dict.fromkeys(depends_on))} if depends_on else {}
    return worker.insert_job(conn, episode_id, PIPELINE, payload)


def _already_located(conn, snapshot):
    episode_id = snapshot.data['episode']['id']
    if saved_band(conn, episode_id, snapshot.stamp, snapshot.data['media']):
        return True
    # An interrupted or failed subtitle run of these inputs keeps its strip and is continued by the next subtitle job.
    return bool(conn.execute("""SELECT 1 FROM subtitle_runs WHERE episode_id=? AND input_fingerprint=? AND band_json IS NOT NULL
        AND status IN ('running','failed','interrupted') LIMIT 1""", (episode_id, snapshot.stamp)).fetchone())


def _finish(conn, job_id, episode_id, label):
    conn.execute("UPDATE jobs SET status='done',stage=?,error=NULL,lease_owner=NULL,lease_until=NULL,updated_at=CURRENT_TIMESTAMP WHERE id=?",
                 (label, job_id))
    worker.sync_episode_status(conn, episode_id)


def process(job_id, owner):
    from . import inference_worker, subtitle_pipeline
    job = db.one("SELECT * FROM jobs WHERE id=? AND status='running' AND lease_owner=?", (job_id, owner))
    if not job:
        return
    cancel_check = lambda: inference_worker.check_summary_lease(job_id, owner)
    last = [0.]

    def progress(message, force=False):
        now = time.monotonic()
        if force or now - last[0] >= PROGRESS_SECONDS:
            last[0] = now
            worker.stage(job_id, owner, job['episode_id'], message)

    try:
        with db.connect() as conn:
            conn.execute('BEGIN')
            snapshot = job_inputs.JobInputs(conn, job, owner)
        episode = snapshot.data['episode']
        folder = media.episode_dir(episode['project_id'], episode['id'])
        original = folder / f"original{episode['original_ext']}"
        subtitle_pipeline.validate(episode, original)
        with snapshot.publish(invalidate=False) as conn:
            if _already_located(conn, snapshot):
                _finish(conn, job_id, episode['id'], 'Complete · strip already located')
                return
        started = time.monotonic()
        device = subtitle_pipeline.wevisone_device()
        spans = subtitle_pipeline.speech_spans(snapshot.data['speech'])
        try:
            band = subtitle_pipeline.locate_band(original, episode['duration'], spans, cancel_check, progress)
        except Exception as exc:
            # ComfyUI can load a model between the aux worker's room check and WeVisOne's load: free the card and try once more.
            if not aux_room.is_out_of_memory(exc):
                raise
            log.warning('Subtitle locate %s ran out of GPU memory; making room and trying once more', job_id)
            progress('Out of GPU memory: freeing the card and trying again', force=True)
            aux_room.make_room(PIPELINE, ask_aux=lambda: None)
            band = subtitle_pipeline.locate_band(original, episode['duration'], spans, cancel_check, progress)
        seconds = round(time.monotonic() - started, 1)
        with snapshot.publish(invalidate=False) as conn:  # a strip marks nothing stale (subtitle_pipeline.invalidate)
            conn.execute('''INSERT INTO subtitle_bands(id,episode_id,input_fingerprint,media_json,band_json,device,seconds,job_id,created_at)
                            VALUES (?,?,?,?,?,?,?,?,?)''',
                         (str(uuid.uuid4()), episode['id'], snapshot.stamp, _media_key(snapshot.data['media']), json.dumps(band),
                          device, seconds, job_id, time.time()))
            _finish(conn, job_id, episode['id'], f'Complete · strip located in {seconds:.0f} s')
        log.info('Subtitle strip of episode %s located on %s in %.1f s: %s', episode['id'], device, seconds,
                 {key: band.get(key) for key in ('top', 'bottom', 'outlined')})
    except inference_worker.SummaryCancelled:
        log.info('Subtitle locate %s was cancelled', job_id)
    except worker.LeaseLost:
        log.warning('Subtitle locate %s lost its lease', job_id)
    except Exception as exc:
        log.exception('Subtitle locate failed for job %s', job_id)
        inference_worker.fail_job(job_id, owner, job['episode_id'], exc)
