"""DWPose for the keyframe analysis on the auxiliary GPU (the RTX), asked for by the inference worker.

The keyframe stage runs in the inference worker, whose image has onnxruntime for the CPU only (its GPU is the R9700 and
belongs to Qwen4). The aux worker has the RTX and ``onnxruntime-gpu``, so it serves the stage's pose requests, like
``point_detect`` does for double-clicks: the stage writes one ``pose_requests`` row and the frame as a lossless PNG in
the shared data volume, this thread claims the row, runs the same ``keyframe_pose.people_for_frame`` on its CUDA
session and writes the people back. The stage never depends on it: ``RemotePose`` loads the CPU model beside it and
uses it for the rest of the run as soon as one request fails, or when the service's heartbeat is stale at load time.
Not a job kind: it answers inside a running job, in milliseconds.
"""
import json
import logging
import os
import threading
import time
import uuid

from . import db

log = logging.getLogger(__name__)
LEASE_SECONDS = 60
POLL_SECONDS = 0.05
BEAT_SECONDS = 5
ALIVE_SECONDS = 20
REQUEST_TIMEOUT = 90
KEEP_SECONDS = 3600

SCHEMA = """
CREATE TABLE IF NOT EXISTS pose_requests (
    id TEXT PRIMARY KEY, image_path TEXT NOT NULL, anchors_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued', result_json TEXT, error TEXT,
    lease_owner TEXT, lease_until REAL, created_at REAL NOT NULL, finished_at REAL
);
CREATE INDEX IF NOT EXISTS pose_requests_claim_idx ON pose_requests(status, created_at);
CREATE TABLE IF NOT EXISTS pose_service_state (id INTEGER PRIMARY KEY CHECK(id=1), heartbeat REAL NOT NULL DEFAULT 0, provider TEXT, error TEXT);
INSERT OR IGNORE INTO pose_service_state(id) VALUES (1);
"""


def init_schema(conn):
    conn.executescript(SCHEMA)


def state():
    """``{'alive', 'provider', 'error'}`` of the service, from its heartbeat."""
    row = db.one('SELECT heartbeat,provider,error FROM pose_service_state WHERE id=1')
    alive = bool(row and time.time() - row['heartbeat'] < ALIVE_SECONDS)
    return {'alive': alive, 'provider': row['provider'] if row else None, 'error': row['error'] if row else None}


def alive():
    """Whether an aux worker is serving (its heartbeat is fresh). The API's media worker keeps the keyframe selection to
    itself, on the CPU, only while nobody is."""
    try:
        return state()['alive']
    except Exception:  # noqa: BLE001 - an old database without the table: nobody serves
        return False


# --- the stage's side ----------------------------------------------------------------------------------------

def _tmp():
    folder = db.DATA_DIR / 'tmp'
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class RemotePose:
    """The ``DWPose`` of the keyframe stage when the aux worker serves it: ``people_for_frame`` goes to the RTX."""

    def __init__(self, local_factory, provider='CUDAExecutionProvider', timeout=REQUEST_TIMEOUT):
        self.provider, self.timeout = provider, timeout
        self._factory, self._local, self.remote = local_factory, None, True

    def local(self):
        if self._local is None:
            self._local = self._factory()
        return self._local

    def people_for_frame(self, bgr, anchors):
        from . import keyframe_pose
        if self.remote:
            try:
                return self._ask(bgr, anchors)
            except Exception as exc:  # noqa: BLE001 - the stage must finish: the rest of the run uses the CPU model
                log.warning('Pose service did not answer (%s); the rest of this run uses the CPU', exc)
                self.remote, self.provider = False, 'CPUExecutionProvider'
        return keyframe_pose.people_for_frame(self.local(), bgr, anchors, direct=True)

    def _ask(self, bgr, anchors):
        import cv2
        request_id = str(uuid.uuid4())
        path = _tmp() / f'pose-{request_id}.png'
        if not cv2.imwrite(str(path), bgr):
            raise RuntimeError('The frame could not be written')
        try:
            with db.connect() as conn:
                conn.execute('INSERT INTO pose_requests(id,image_path,anchors_json,created_at) VALUES (?,?,?,?)',
                             (request_id, str(path), json.dumps(anchors), time.time()))
            started = time.monotonic()
            while True:
                row = db.one('SELECT status,result_json,error FROM pose_requests WHERE id=?', (request_id,))
                if row and row['status'] == 'done':
                    found = json.loads(row['result_json'])
                    return found['people'], found['detected']
                if row and row['status'] == 'failed':
                    raise RuntimeError(row['error'] or 'The pose service failed')
                waited = time.monotonic() - started
                if waited > self.timeout or (waited > 10 and row and row['status'] == 'queued' and not alive()):
                    raise TimeoutError(f'no answer after {waited:.0f}s')
                time.sleep(POLL_SECONDS)
        finally:
            path.unlink(missing_ok=True)
            with db.connect() as conn:
                conn.execute('DELETE FROM pose_requests WHERE id=?', (request_id,))


def open_pose(local_factory):
    """``RemotePose`` while the aux worker serves a GPU provider, else the CPU model itself (``local_factory()``)."""
    try:
        service = state()
    except Exception:  # noqa: BLE001
        service = {'alive': False}
    if service['alive'] and service.get('provider') and service['provider'] != 'CPUExecutionProvider' and not service.get('error'):
        return RemotePose(local_factory, provider=service['provider'])
    return local_factory()


# --- the aux worker's side -----------------------------------------------------------------------------------

def claim():
    now = time.time()
    with db.connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        conn.execute("UPDATE pose_requests SET status='failed',error='The pose service restarted',lease_owner=NULL,lease_until=NULL,finished_at=? "
                     "WHERE status='running' AND (lease_until IS NULL OR lease_until<=?)", (now, now))
        conn.execute('DELETE FROM pose_requests WHERE created_at<?', (now - KEEP_SECONDS,))
        row = conn.execute("SELECT * FROM pose_requests WHERE status='queued' ORDER BY created_at,rowid LIMIT 1").fetchone()
        if not row:
            return None
        owner = str(uuid.uuid4())
        conn.execute("UPDATE pose_requests SET status='running',lease_owner=?,lease_until=? WHERE id=?", (owner, now + LEASE_SECONDS, row['id']))
        return dict(row), owner


def process(row, owner, model_factory):
    """Answer one claimed request; the row is written only while this thread still holds it."""
    from . import keyframe_pose
    status, result, error = 'done', None, None
    try:
        import cv2
        image = cv2.imread(row['image_path'], cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError('The frame file is missing')
        people, detected = keyframe_pose.people_for_frame(model_factory(), image, json.loads(row['anchors_json']), direct=True)
        result = json.dumps({'people': people, 'detected': detected})
    except Exception as exc:  # noqa: BLE001
        log.exception('Pose request %s failed', row['id'])
        status, error = 'failed', f'{type(exc).__name__}: {exc}'[:1000]
    with db.connect() as conn:
        conn.execute('UPDATE pose_requests SET status=?,result_json=?,error=?,lease_owner=NULL,lease_until=NULL,finished_at=? WHERE id=? AND lease_owner=?',
                     (status, result, error, time.time(), row['id'], owner))


class Model:
    """One DWPose on the configured provider for the thread's life, loaded on the first request."""

    def __init__(self):
        self.provider = os.environ.get('DWPOSE_PROVIDER') or 'CPUExecutionProvider'
        self.model, self.error = None, None

    def __call__(self):
        if self.model is None:
            from . import keyframe_pose
            threads = int(os.environ.get('DWPOSE_THREADS') or 0) or None
            try:
                self.model = keyframe_pose.DWPose(keyframe_pose.MODEL_DIR, threads=threads, provider=self.provider)
            except Exception as exc:  # noqa: BLE001 - reported in the heartbeat so the stage uses its own CPU model
                self.error = f'{type(exc).__name__}: {exc}'[:300]
                raise
            self.error = None
            self.provider = self.model.provider
        return self.model


def loop(stop_event):
    model = Model()
    try:
        model()  # load now, so the heartbeat tells the provider that really runs
    except Exception:  # noqa: BLE001 - recorded in model.error; the heartbeat says so and stages use their CPU model
        log.exception('The pose model could not be loaded')
    last_beat = 0.0
    while not stop_event.is_set():
        try:
            if time.monotonic() - last_beat > BEAT_SECONDS:
                with db.connect() as conn:
                    conn.execute('UPDATE pose_service_state SET heartbeat=?,provider=?,error=? WHERE id=1', (time.time(), model.provider, model.error))
                last_beat = time.monotonic()
            claimed = claim()
            if claimed:
                process(*claimed, model)
            else:
                stop_event.wait(POLL_SECONDS)
        except Exception:
            log.exception('Pose service error')
            stop_event.wait(2)


def start():
    """Serve pose requests on a daemon thread (the aux worker); ``POSE_SERVICE_WORKER=0`` leaves it off."""
    if os.environ.get('POSE_SERVICE_WORKER', '1') == '0':
        return None
    stop_event = threading.Event()
    threading.Thread(target=loop, args=(stop_event,), daemon=True, name='pose-service').start()
    return stop_event
