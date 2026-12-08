"""Keep model teardown and the idle text server inside the shared GPU boundary."""
import fcntl
import threading
import time
from contextlib import contextmanager

from . import db, job_kinds


# One lock file per device: ``main`` is the R9700 (Qwen4 and the private llama-servers), ``aux`` the device of the
# auxiliary models (audio, character detection), so work on one never waits for the other.
LOCKS = {'main': '.gpu.lock', 'aux': '.aux-gpu.lock'}


def acquire(check=None, device='main'):
    handle = (db.DATA_DIR / LOCKS[device]).open('a+b')
    try:
        while True:
            if check:
                check()
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return handle
            except BlockingIOError:
                time.sleep(0.2)
    except BaseException:
        handle.close()
        raise


_held = threading.local()


@contextmanager
def hold(check=None, device='main'):
    with acquire(check, device) as handle:
        stack = _held.__dict__.setdefault('stack', [])
        entry = (device, handle)
        stack.append(entry)
        try:
            yield
        finally:
            stack.remove(entry)


def release_held():
    """Let go of the device lock the calling thread holds through ``hold``, if it holds one.

    A job that kept the GPU to itself (subtitle locating, the older character matcher) calls this before the resident
    Qwen server loads: the server takes the lock for as long as it runs, and a second lock on the same file from the
    same process would wait for the first one forever. The ``hold`` block still ends normally.
    """
    for device, handle in getattr(_held, 'stack', ()):
        if device != 'main':
            continue  # the auxiliary device's lock never stands in the server's way
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        except (OSError, ValueError):
            pass


def audio_requested():
    """A leased audio job that needs the main device, so the idle text server must make room for it."""
    pipelines = tuple(name for name in job_kinds.pipelines_for('audio') if 'gpu' in job_kinds.KINDS[name].resources)
    if not pipelines:
        return False
    marks = ','.join('?' for _ in pipelines)
    return bool(db.one(f'''SELECT 1 FROM jobs WHERE lease_owner IS NOT NULL AND lease_until>?
        AND pipeline IN ({marks}) LIMIT 1''', (time.time(), *pipelines)))
