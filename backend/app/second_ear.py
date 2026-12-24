"""A second ear for the transcript (EP5_FIXES B3, job kind ``second_ear``).

Whisper large-v3-turbo re-hears every automatic line on the episode's voice track (``vocals.wav``, ``vocal_track.py``) and
every voice stretch no line covers (``line_reading.voice_without_line``), told the spoken language so it transcribes
and never translates. Each hearing is saved in ``line_hearings`` keyed by the line's id and a hash of its text: an edited
line is heard again, an unchanged one never. Nothing is changed and nothing is marked stale: the review agent's lines
stage reads the hearings (a line whose words differ, a voice nobody wrote down) and decides by ear.

It runs on the auxiliary GPU (lane ``aux``, ``aux_worker``), and is queued by Prepare only while an aux worker serves it
(``aux_state.serves``) and the voice track is ready. The model is pinned in ``model_manifest.json``
(``python3 scripts/install-model.py whisper-large-v3-turbo``) and mounted at ``/models/whisper-large-v3-turbo``.
"""
import difflib
import hashlib
import logging
import os
import re
import time
import unicodedata
import uuid
import wave
from pathlib import Path

from . import db, job_inputs, media, worker

log = logging.getLogger('framewise.second_ear')

PIPELINE = 'second_ear'
MODEL_DIR = Path(os.environ.get('WHISPER_MODEL_PATH', '/models/whisper-large-v3-turbo'))
MODEL_ID = 'openai/whisper-large-v3-turbo@41f01f3f'
PAD = 0.15          # seconds of voice track on each side of a line
MAX_SECONDS = 28.0  # Whisper hears 30 s at a time
BATCH = 16
DIFFERS = 0.6       # same_words below this: the lines stage asks the agent to listen
LANGUAGES = {'Japanese': 'ja', 'English': 'en', 'Korean': 'ko', 'Chinese': 'zh'}

SCHEMA = """
CREATE TABLE IF NOT EXISTS line_hearings (
    id TEXT PRIMARY KEY,
    episode_id TEXT NOT NULL,
    line_id TEXT,
    text_hash TEXT,
    start_time REAL NOT NULL,
    end_time REAL NOT NULL,
    heard TEXT NOT NULL,
    same_words REAL,
    language TEXT,
    model TEXT NOT NULL,
    job_id TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS line_hearings_line_idx ON line_hearings(line_id, text_hash);
CREATE INDEX IF NOT EXISTS line_hearings_episode_idx ON line_hearings(episode_id, start_time);
"""


def init_schema(conn):
    conn.executescript(SCHEMA)


def text_hash(text):
    return hashlib.sha1((text or '').encode()).hexdigest()[:16]


def content(text):
    return [char.lower() for char in unicodedata.normalize('NFKC', text or '') if unicodedata.category(char)[0] in 'LN']


def similar(a, b):
    """The share of the same letters in the same order (the review agent's ``same_words``)."""
    a, b = content(a), content(b)
    if not a or not b:
        return 0.0
    return round(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), 2)


# Whisper's stock phrases: it writes them over silence, music or a sound it cannot read (they come from the closing credits
# of its training videos). Ep 6: 「ご視聴ありがとうございました」 over a cheer, 「おいおい…」 looped hundreds of times over a yell.
STOCK = re.compile(r'ご視聴ありがとうございました|ご覧いただきありがとうございま|チャンネル登録|高評価|おやすみなさい。$|字幕|'
                   r'(?i:thank(?:s| you) for watching|subscribe|subtitles? by|amara\.org)')
MAX_CHARS_PER_SECOND = 18  # Japanese speech runs about 8-10 letters a second; far more is a loop


def unreliable(text, seconds):
    """Why Whisper's text is not a reading of the voice (a stock phrase, one sound looped, more letters than fit the
    time), else None."""
    letters = content(text)
    if not letters:
        return None
    if STOCK.search(text or ''):
        return 'stock_phrase'
    joined = ''.join(letters)
    if re.search(r'(.{1,6}?)\1{5,}', joined):
        return 'loop'
    if len(letters) > MAX_CHARS_PER_SECOND * max(1.0, seconds) + 6:
        return 'too_long'
    return None


def hearing(conn, line):
    """The saved hearing of this line as it reads now, else None."""
    row = conn.execute("""SELECT heard,same_words,model FROM line_hearings WHERE line_id=? AND text_hash=?
        ORDER BY created_at DESC, rowid DESC LIMIT 1""", (line['id'], text_hash(line['text']))).fetchone()
    return dict(row) if row else None


def heard_between(conn, episode_id, start, end):
    """Hearings of voice stretches no line covered when they were heard, overlapping [start, end)."""
    return [dict(row) for row in conn.execute("""SELECT start_time,end_time,heard FROM line_hearings WHERE episode_id=? AND line_id IS NULL
        AND end_time>? AND start_time<? AND heard<>'' ORDER BY start_time""", (episode_id, start, end))]


def queue(conn, episode_id, depends_on=()):
    """Queue a hearing in the caller's transaction while an aux worker serves it; None otherwise."""
    from . import aux_state
    if not aux_state.serves(PIPELINE):
        return None
    payload = {'depends_on': list(dict.fromkeys(depends_on))} if depends_on else {}
    return worker.insert_job(conn, episode_id, PIPELINE, payload)


def gather(conn, job):
    from . import vocal_track
    episode = db.one('SELECT id,project_id FROM episodes WHERE id=?', (job['episode_id'],), conn=conn)
    directory = media.episode_dir(episode['project_id'], episode['id'])
    return {'episode': episode, 'vocals': vocal_track.state(directory), 'model': MODEL_ID}


def inputs(conn, job):
    return job_inputs.fingerprint(job.get('gathered') or gather(conn, job))


def invalidate(conn, job):
    """Nothing is built on a hearing: the agent only reads it."""


def _read(track, start, end):
    """Mono float32 samples of ``vocals.wav`` (16 kHz PCM) between start and end."""
    import numpy as np
    with wave.open(str(track), 'rb') as handle:
        rate = handle.getframerate()
        first = max(0, int(start * rate))
        handle.setpos(min(first, handle.getnframes()))
        frames = handle.readframes(max(0, int((end - start) * rate)))
        width, channels = handle.getsampwidth(), handle.getnchannels()
    data = np.frombuffer(frames, dtype={2: np.int16, 4: np.int32}[width]).astype(np.float32)
    data /= float(1 << (8 * width - 1))
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def work(conn, episode_id):
    """What is still to hear: automatic lines without a hearing of their current text, and voice stretches without one."""
    from . import line_reading
    lines = [line for line in line_reading.current_lines(conn, episode_id) if not line_reading.by_person(line)]
    todo = [{'line_id': line['id'], 'text': line['text'], 'start': line['start_time'], 'end': line['end_time']}
            for line in lines if line['text'] and not hearing(conn, line)]
    heard = {(round(row[0], 1), round(row[1], 1)) for row in conn.execute(
        'SELECT start_time,end_time FROM line_hearings WHERE episode_id=? AND line_id IS NULL', (episode_id,))}
    duration = (conn.execute('SELECT duration FROM episodes WHERE id=?', (episode_id,)).fetchone() or [0])[0] or 0
    for part in line_reading.voice_without_line(conn, episode_id, 0.0, float(duration), line_reading.current_lines(conn, episode_id)):
        if (round(part['start'], 1), round(part['end'], 1)) not in heard and part['seconds'] >= 0.4:
            todo.append({'line_id': None, 'text': None, 'start': part['start'], 'end': part['end']})
    return todo


def load_model(device):
    import torch
    from transformers import pipeline
    dtype = torch.float16 if str(device).startswith('cuda') else torch.float32
    return pipeline('automatic-speech-recognition', model=str(MODEL_DIR), dtype=dtype, device=device)


def hear(model, clips, language):
    """Texts Whisper hears in each clip (16 kHz mono arrays)."""
    kwargs = {'task': 'transcribe', **({'language': language} if language else {})}
    out = model([{'raw': clip, 'sampling_rate': rate} for clip, rate in clips], batch_size=BATCH, generate_kwargs=kwargs)
    return [str((item or {}).get('text') or '').strip() for item in out]


def process(job_id, owner):
    from . import aux_room, inference_worker, line_reading, vocal_track
    job = db.one("SELECT * FROM jobs WHERE id=? AND status='running' AND lease_owner=?", (job_id, owner))
    if not job:
        return
    model = None
    try:
        with db.connect() as conn:
            conn.execute('BEGIN')
            snapshot = job_inputs.JobInputs(conn, job, owner)
        episode = snapshot.data['episode']
        directory = media.episode_dir(episode['project_id'], episode['id'])
        track = vocal_track.ready_path(directory)
        if track is None:
            with snapshot.publish(invalidate=False) as conn:
                _finish(conn, job_id, episode['id'], 'Skipped · no current voice track (separate the voices first)')
            return
        if not (MODEL_DIR / 'model.safetensors').is_file():
            raise RuntimeError('Whisper large-v3-turbo is not installed: run `python3 scripts/install-model.py whisper-large-v3-turbo` '
                               'on the host and recreate the aux worker.')
        with db.connect() as conn:
            todo = work(conn, episode['id'])
            language = line_reading.spoken_language(conn, episode['id'])['language']
        if not todo:
            with snapshot.publish(invalidate=False) as conn:
                _finish(conn, job_id, episode['id'], 'Complete · every line already heard')
            return
        device = os.environ.get('WHISPER_DEVICE') or _default_device()
        worker.stage(job_id, owner, episode['id'], 'Loading Whisper')
        started = time.monotonic()
        try:
            model = load_model(device)
        except Exception as exc:
            if not aux_room.is_out_of_memory(exc):
                raise
            aux_room.make_room(PIPELINE, ask_aux=lambda: None)
            model = load_model(device)
        code = LANGUAGES.get(language)
        differs = 0
        for index in range(0, len(todo), BATCH):
            inference_worker.check_summary_lease(job_id, owner)
            part = todo[index:index + BATCH]
            clips = []
            for item in part:
                start = max(0.0, item['start'] - PAD)
                end = min(item['end'] + PAD, start + MAX_SECONDS)
                clips.append(_read(track, start, end))
            texts = hear(model, clips, code)
            with snapshot.publish(invalidate=False) as conn:
                for item, text in zip(part, texts):
                    if unreliable(text, item['end'] - item['start']):
                        text = ''  # heard, but nothing readable: kept so the line is not heard again, never shown as words
                    same = similar(item['text'], text) if item['line_id'] and text else None
                    differs += same is not None and same < DIFFERS
                    conn.execute("""INSERT INTO line_hearings(id,episode_id,line_id,text_hash,start_time,end_time,heard,same_words,language,model,job_id)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                                 (str(uuid.uuid4()), episode['id'], item['line_id'], text_hash(item['text']) if item['line_id'] else None,
                                  item['start'], item['end'], text, same, code, MODEL_ID, job_id))
            worker.stage(job_id, owner, episode['id'], f'Hearing lines · {min(index + BATCH, len(todo))}/{len(todo)}')
        took = round(time.monotonic() - started, 1)
        with snapshot.publish(invalidate=False) as conn:
            _finish(conn, job_id, episode['id'], f'Complete · {len(todo)} heard in {took:.0f} s, {differs} with other words')
        log.info('second ear %s: %d items in %.1f s on %s, %d differ', episode['id'], len(todo), took, device, differs)
    except inference_worker.SummaryCancelled:
        log.info('Second ear %s was cancelled', job_id)
    except worker.LeaseLost:
        log.info('Second ear %s lost its lease', job_id)
    except Exception as exc:
        log.exception('Second ear failed: %s', job_id)
        inference_worker.fail_job(job_id, owner, job['episode_id'], exc)
    finally:
        del model
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _default_device():
    import torch
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def _finish(conn, job_id, episode_id, stage):
    conn.execute("UPDATE jobs SET status='done',stage=?,error=NULL,lease_owner=NULL,lease_until=NULL,updated_at=CURRENT_TIMESTAMP WHERE id=?",
                 (stage, job_id))
    worker.sync_episode_status(conn, episode_id)


def summary(conn, episode_id):
    """For the API: how many automatic lines were heard and how many differ."""
    rows = conn.execute("""SELECT COUNT(*) AS heard, SUM(same_words<?) AS differ FROM line_hearings WHERE episode_id=? AND line_id IS NOT NULL""",
                        (DIFFERS, episode_id)).fetchone()
    return {'heard': rows['heard'] or 0, 'differ': rows['differ'] or 0}

