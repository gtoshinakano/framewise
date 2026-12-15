"""Whether an aux worker (aux_worker.py, the RTX) is running, and which pipelines it claims.

The aux worker writes a heartbeat every few seconds from its own thread, so a long job never makes it look gone. Queueing
code asks ``serves(pipeline)`` to decide whether to hand work to the RTX or keep it where it ran before (the CPU), and
the inference worker claims such a pipeline itself while nobody serves it. stdlib + db only: the API imports it.
"""
import json
import logging
import threading
import time

from . import db

log = logging.getLogger('framewise.aux_state')

ALIVE_SECONDS = 20
BEAT_SECONDS = 5

SCHEMA = """
CREATE TABLE IF NOT EXISTS aux_worker_state (id INTEGER PRIMARY KEY CHECK(id=1), heartbeat REAL NOT NULL DEFAULT 0,
    pipelines_json TEXT NOT NULL DEFAULT '[]', device TEXT);
INSERT OR IGNORE INTO aux_worker_state(id) VALUES (1);
"""


def init_schema(conn):
    conn.executescript(SCHEMA)


def state():
    row = db.one('SELECT heartbeat,pipelines_json,device FROM aux_worker_state WHERE id=1')
    alive = bool(row and time.time() - row['heartbeat'] < ALIVE_SECONDS)
    return {'alive': alive, 'pipelines': json.loads(row['pipelines_json']) if row else [], 'device': row['device'] if row else None}


def serves(pipeline):
    """Whether a live aux worker claims ``pipeline``."""
    try:
        current = state()
    except Exception:  # noqa: BLE001 - an old database without the table: nobody serves
        return False
    return current['alive'] and pipeline in current['pipelines']


def start(pipelines, device=None):
    """Beat on a daemon thread for the life of the aux worker."""
    stop_event = threading.Event()

    def loop():
        while not stop_event.is_set():
            try:
                with db.connect() as conn:
                    conn.execute('UPDATE aux_worker_state SET heartbeat=?,pipelines_json=?,device=? WHERE id=1',
                                 (time.time(), json.dumps(list(pipelines)), device))
            except Exception:  # noqa: BLE001 - the next beat tries again
                log.exception('Aux worker heartbeat failed')
            stop_event.wait(BEAT_SECONDS)

    threading.Thread(target=loop, daemon=True, name='aux-heartbeat').start()
    return stop_event
