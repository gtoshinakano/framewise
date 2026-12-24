"""HTTP routes of the review agent (``review_agent.py``; docs/review-agent.md). API process only: reload ``video-analyzer``."""
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from . import agent_log, db, review_agent, review_agent_batch, review_agent_cuts, review_agent_lines, review_decisions, worker

router = APIRouter()

Surface = Literal['characters', 'targets', 'voices', 'review']


class ReviewRunStart(BaseModel):
    model_config = ConfigDict(extra='forbid')
    from_cut: int | None = Field(default=None, ge=1, description='First cut number of the block (inclusive); omit for a session over the whole episode.')
    to_cut: int | None = Field(default=None, ge=1, description='Last cut number of the block (inclusive); omit for a session over the whole episode.')
    agent: str = Field(default='omp-reviewer', max_length=80)
    model: str | None = Field(default=None, max_length=200, description='The model that decides (provenance only).')
    cuts: str | None = Field(default=None, max_length=400, description='A session that owns only these cuts ("2-60", "5,8-12"): '
                             'another live agent cannot write there (EP5_FIXES B4). Omit for the whole episode.')


class ReviewQueueRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    step: str = Field(description=f"One of {', '.join(review_agent_cuts.STEP_HELP)}.")
    cuts: list[int] | str | None = Field(default=None, description='Cut numbers or ranges ("1-43, 50"); omitted: every cut of the episode.')
    where: str | None = Field(default=None, max_length=400, description='Only cuts passing these filters ("a,b" both, "a|b" either, "!a" not).')
    redo: bool = Field(default=False, description='Also write again where the result is current.')
    overwrite_cuts: list[int] | str | None = Field(default=None, description="Cuts where the person agreed to replace their hand-edited result.")
    with_open_questions: bool = Field(default=False, description='summary: also on cuts whose review questions are still open.')
    dry_run: bool = Field(default=False, description='Plan only: what would be queued and why the rest is skipped.')


def _numbers(value):
    try:
        return review_agent_cuts.parse_cuts(value)
    except review_agent_cuts.Refused as exc:
        raise HTTPException(422, str(exc)) from exc


class ReviewActions(BaseModel):
    model_config = ConfigDict(extra='forbid')
    actions: list[dict[str, Any]] = Field(min_length=1, max_length=40, description='[{do, ..., why}] for this surface (docs/review-agent.md).')
    run_id: str | None = Field(default=None, description='The agent run from POST .../review-agent/runs; groups the decisions for undo.')
    model: str | None = Field(default=None, max_length=200)
    dry_run: bool = Field(default=False, description='Apply, report, then roll everything back.')
    seen: float | None = Field(default=None, description='Unix seconds when the agent read what it decides on: refused when another agent changed the cut since.')


class ReferenceActions(BaseModel):
    model_config = ConfigDict(extra='forbid')
    actions: list[dict[str, Any]] = Field(min_length=1, max_length=20, description='[{do: add, character, lines|ranges, why}] or [{do: remove, sample, why, person_agreed?}].')
    run_id: str | None = Field(default=None, description='The agent run; groups the decisions for undo.')
    model: str | None = Field(default=None, max_length=200)
    dry_run: bool = Field(default=False, description='Check everything, queue and delete nothing.')


class ListenRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    start: float | None = Field(default=None, ge=0, description='Clip seconds; default the cut start.')
    end: float | None = Field(default=None, ge=0, description='Clip seconds; default the cut end.')


def _read(work):
    with db.connect() as conn:
        conn.execute('BEGIN')
        try:
            return work(conn)
        except KeyError as exc:
            raise HTTPException(404, f'{exc.args[0] if exc.args else "item"} not found') from exc
        except review_agent.Refused as exc:
            raise HTTPException(409, str(exc)) from exc


@router.get('/api/episodes/{episode_id}/review-agent/blocks', summary='The episode cut into blocks the review agent works (future sequences)')
def get_blocks(episode_id: str, max_seconds: float = review_agent.MAX_SECONDS, min_seconds: float = review_agent.MIN_SECONDS,
               from_cut: int | None = None, to_cut: int | None = None, status: bool = False):
    def work(conn):
        review_agent.episode_row(conn, episode_id)
        found = review_agent.blocks(conn, episode_id, max_seconds=max_seconds, min_seconds=min_seconds, from_cut=from_cut, to_cut=to_cut)
        if status:
            for block in found:
                if not block.get('sequence'):
                    state = review_agent.readiness(conn, episode_id, block['from_cut'], block['to_cut'])
                    block.update(next=state['next'], ready_for_sequence=state['ready_for_sequence'], phases=state['phases'])
        return {'episode_id': episode_id, 'max_seconds': max_seconds, 'blocks': found}
    return _read(work)


@router.get('/api/episodes/{episode_id}/review-agent/readiness', summary='What a block still needs before it can become a sequence, and the next phase')
def get_readiness(episode_id: str, from_cut: int, to_cut: int):
    if to_cut < from_cut:
        raise HTTPException(422, 'to_cut must not come before from_cut')
    return _read(lambda conn: (review_agent.episode_row(conn, episode_id), review_agent.readiness(conn, episode_id, from_cut, to_cut))[1])


@router.get('/api/episodes/{episode_id}/review-agent/cast', summary='The characters the agent may name, most seen in this episode first')
def get_cast(episode_id: str):
    def work(conn):
        episode = review_agent.episode_row(conn, episode_id)
        return {'characters': review_agent.cast(conn, episode['project_id'], episode_id)}
    return _read(work)


@router.get('/api/episodes/{episode_id}/review-agent/references', summary='Pictures that surely show a character (saved references, boxes the person labelled)')
def get_references(episode_id: str, character: str, exclude_cut: str | None = None, near_cut: str | None = None, like: str | None = None):
    def work(conn):
        episode = review_agent.episode_row(conn, episode_id)
        character_id = review_agent.resolve_character(conn, episode['project_id'], episode_id, character, create_card=False)
        return {'character': character, 'references': review_agent.references(conn, episode['project_id'], character_id, exclude_cut=exclude_cut,
                                                                              near_cut=near_cut, like=like)}
    return _read(work)


@router.post('/api/episodes/{episode_id}/review-agent/runs', summary='Start a review agent run over a block or a whole-episode session (groups its decisions for undo)')
def start_run(episode_id: str, body: ReviewRunStart):
    if (body.from_cut is None) != (body.to_cut is None):
        raise HTTPException(422, 'Give both from_cut and to_cut for a block, or neither for a session over the episode')
    if body.from_cut is not None and body.to_cut < body.from_cut:
        raise HTTPException(422, 'to_cut must not come before from_cut')
    if body.cuts and body.from_cut is not None:
        raise HTTPException(422, 'Give cuts for a session, or from_cut and to_cut for a block')
    pairs = _pairs(_numbers(body.cuts)) if body.cuts else []
    if body.from_cut is not None:
        pairs = [(body.from_cut, body.to_cut)]
    purpose = (f'review block {body.from_cut}-{body.to_cut}' if body.from_cut is not None else
               f'review session, cuts {review_agent._ranges_text(pairs)}' if pairs else 'review session (cuts the person asks about)')
    with db.connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        if not agent_log.episode_exists(conn, episode_id):
            raise HTTPException(404, 'Episode not found')
        if pairs:
            other = review_agent.overlapping_run(conn, episode_id, pairs)
            while other and body.agent and other['agent'] == body.agent:
                # the same agent started again (a restarted session): its earlier run hands the cuts over, so it is not
                # locked out of its own range for the ten minutes the old run still counts as live
                agent_log.finish_run(conn, other['id'], {'text': 'replaced by a new session of the same agent'})
                other = review_agent.overlapping_run(conn, episode_id, pairs)
            if other:
                raise HTTPException(409, f"Cuts {review_agent._ranges_text(pairs)} overlap another agent's live session ({other['agent']}, cuts "
                                         f"{review_agent._ranges_text(other['cuts'])}): choose other cuts")
        run_id = agent_log.start_run(conn, episode_id, agent=body.agent, purpose=purpose,
                                     policy={'tier': review_agent.TIER, 'from_cut': body.from_cut, 'to_cut': body.to_cut, 'model': body.model,
                                             **({'cuts': [list(pair) for pair in pairs]} if body.cuts else {})})
    return {'id': run_id, 'episode_id': episode_id, 'from_cut': body.from_cut, 'to_cut': body.to_cut,
            **({'cuts': review_agent._ranges_text(pairs)} if body.cuts else {})}


def _pairs(numbers):
    """Consecutive runs of cut numbers: [1, 2, 3, 7] -> [(1, 3), (7, 7)]."""
    pairs = []
    for number in sorted(set(numbers or [])):
        if pairs and number == pairs[-1][1] + 1:
            pairs[-1] = (pairs[-1][0], number)
        else:
            pairs.append((number, number))
    return pairs


@router.get('/api/episodes/{episode_id}/review-agent/cuts', summary='Every cut (or the ones named) with what is done, missing, stale, open, running, failed and edited by hand')
def get_cuts(episode_id: str, cuts: str | None = None, where: str | None = None, rows: bool = True):
    numbers = _numbers(cuts)

    def work(conn):
        found = review_agent_cuts.table(conn, episode_id, numbers)
        test = review_agent_cuts.matcher(where)
        matched = [row for row in found['cuts'] if test(row)]
        answer = {'episode': found['episode'], 'cuts_checked': len(found['cuts']), 'where': where, 'matched': review_agent_cuts.ranges(row['cut'] for row in matched),
                  'count': len(matched), 'counts': review_agent_cuts.counts(found['cuts']), 'episode_jobs': found['episode_jobs']}
        if rows:
            for row in matched:  # the steps still open on the way to the Cut summary, in order
                if not row.get('analysis_off'):
                    row['open'] = [f"{item['step']}:{item['state']}/{item['by']}" for item in review_agent_cuts.pending(row)]
            answer['cuts'] = matched
        return answer
    return _read(work)


@router.get('/api/episodes/{episode_id}/review-agent/filters', summary='The filter names get_cuts and the queue accept, with their meaning')
def get_filters(episode_id: str):
    return {'filters': {name: meaning for name, (meaning, _test) in review_agent_cuts.FILTERS.items()},
            'steps': review_agent_cuts.STEP_HELP, 'goals': {step: label for step, label, _by in review_agent_cuts.CHAIN},
            'syntax': '"a,b": both; "a|b": either; "!a": not'}


@router.get('/api/episodes/{episode_id}/review-agent/pending', summary='Per cut, every step still open on the way to a goal (default the Cut summary)')
def get_pending(episode_id: str, goal: str = 'summary', cuts: str | None = None):
    numbers = _numbers(cuts)
    return _read(lambda conn: review_agent_cuts.pending_report(review_agent_cuts.table(conn, episode_id, numbers)['cuts'], goal))


@router.get('/api/episodes/{episode_id}/review-agent/activity', summary='Queued and running work and failures on these cuts (light, for waiting)')
def get_activity(episode_id: str, cuts: str | None = None):
    numbers = _numbers(cuts)
    return _read(lambda conn: (review_agent.episode_row(conn, episode_id), review_agent_cuts.activity(conn, episode_id, numbers))[1])


@router.post('/api/episodes/{episode_id}/review-agent/queue', summary="Queue one step for chosen cuts: only where it is missing or stale, never over the person's hand edits unless named")
def post_queue(episode_id: str, body: ReviewQueueRequest):
    numbers, overwrite = _numbers(body.cuts), _numbers(body.overwrite_cuts) or []
    with db.connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        try:
            review_agent.episode_row(conn, episode_id)
            result = review_agent_cuts.queue(conn, episode_id, body.step, numbers, where=body.where, redo=body.redo, overwrite=overwrite,
                                             with_open_questions=body.with_open_questions, dry_run=body.dry_run)
        except KeyError as exc:
            raise HTTPException(404, f'{exc.args[0] if exc.args else "item"} not found') from exc
        except review_agent.Refused as exc:
            raise HTTPException(409, str(exc)) from exc
        if body.dry_run:
            conn.rollback()
    if result.get('job_ids'):
        worker.wake_event.set()
    return result


@router.get('/api/episodes/{episode_id}/review-agent/worklist', summary="The person's manual work on these cuts as ordered stages, and the next one")
def get_worklist(episode_id: str, cuts: str | None = None, skipped: str | None = None):
    numbers = _numbers(cuts) if cuts else None
    keys = [key for key in (skipped or '').split(',') if key]
    return _read(lambda conn: review_agent_batch.worklist(conn, episode_id, numbers, skipped=keys))


@router.get('/api/episodes/{episode_id}/review-agent/batch', summary='The next open decisions of one stage, with their evidence')
def get_batch(episode_id: str, stage: str, cuts: str | None = None, size: int | None = None, skipped: str | None = None):
    if stage not in review_agent_batch.STAGES or stage == 'prepare':
        raise HTTPException(422, f"stage is one of {', '.join(s for s in review_agent_batch.STAGES if s != 'prepare')}")
    numbers = _numbers(cuts) if cuts else None
    keys = [key for key in (skipped or '').split(',') if key]
    limit = max(1, min(40, size or review_agent_batch.BATCH[stage]))

    def work(conn):
        found = review_agent_batch.items(conn, episode_id, stage, numbers, skipped=keys)
        answer = {'stage': stage, 'remaining': len(found), 'items': found[:limit]}
        if stage == 'speakers':
            answer['cast_in_episode'] = [item['name'] for item in review_agent.cast(conn, review_agent.episode_row(conn, episode_id)['project_id'], episode_id)
                                         if item['boxed_in_episode'] or item['lines_in_episode']][:20]
        return answer
    return _read(work)


@router.get('/api/episodes/{episode_id}/review-agent/batch/sheet', response_class=Response, summary='The picture of a batch (keys as the batch gave them)')
def get_batch_sheet(episode_id: str, stage: str, keys: str):
    wanted = [key for key in keys.split(',') if key][:40]

    def work(conn):
        try:
            return review_agent_batch.sheet(conn, episode_id, stage, wanted)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc
    return Response(content=_read(work), media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


@router.get('/api/episodes/{episode_id}/review-agent/reference-sheet', response_class=Response, summary='One picture that surely shows each named character')
def get_reference_sheet(episode_id: str, characters: str):
    def work(conn):
        try:
            return review_agent_batch.references_sheet(conn, episode_id, [name for name in characters.split(',') if name.strip()])
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc
    return Response(content=_read(work), media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


@router.get('/api/episodes/{episode_id}/review-agent/transcript', summary='Automatic transcript lines worth hearing again, per cut (the person\'s lines are left out)')
def get_transcript_report(episode_id: str, cuts: str | None = None):
    numbers = _numbers(cuts) if cuts else None
    return _read(lambda conn: review_agent_lines.transcript_report(conn, episode_id, numbers))


@router.get('/api/episodes/{episode_id}/review-agent/voice-references', summary="The characters' voice samples, how they behave, and lines that would make good new ones")
def get_voice_references(episode_id: str, character: str | None = None):
    return _read(lambda conn: review_agent_lines.voice_references(conn, episode_id, character))


@router.post('/api/episodes/{episode_id}/review-agent/voice-references', summary='Add (queue) or remove voice samples as undoable review agent decisions')
def post_voice_references(episode_id: str, body: ReferenceActions):
    with db.connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        try:
            result = review_agent_lines.apply_references(conn, episode_id, body.actions, run_id=body.run_id, model=body.model, dry_run=body.dry_run)
        except KeyError as exc:
            raise HTTPException(404, f'{exc.args[0] if exc.args else "item"} not found') from exc
        except review_agent.Refused as exc:
            raise HTTPException(409, str(exc)) from exc
        if body.dry_run:
            conn.rollback()
    for path in result.pop('after_commit', []):  # the WAV of a removed sample (a copy waits in .retired for undo)
        Path(path).unlink(missing_ok=True)
    result['dry_run'] = body.dry_run
    return result


@router.get('/api/cuts/{cut_id}/review-agent/picture', response_class=Response,
            summary='One frame of the cut (first, last, F3, or clip seconds), whole or cropped to fractions x1,y1,x2,y2')
def get_picture(cut_id: str, frame: str = 'first', crop: str | None = None, width: int | None = None):
    """``width`` scales the picture down (never up): a vision check of many pictures reads them much faster small."""
    from .assistant import images
    box = None
    if crop:
        try:
            box = [float(value) for value in crop.split(',')]
        except ValueError as exc:
            raise HTTPException(422, 'crop is four fractions x1,y1,x2,y2') from exc
    try:
        data = images.picture(cut_id, frame, box)
        if width and width >= 64:
            import cv2
            import numpy as np
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is not None and image.shape[1] > width:
                height = max(1, round(image.shape[0] * width / image.shape[1]))
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        return Response(content=data, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})
    except images.FrameError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get('/api/cuts/{cut_id}/review-agent/audio', response_class=Response, summary="A span of the cut's sound as 16 kHz mono WAV (clip seconds)")
def get_audio(cut_id: str, start: float | None = None, end: float | None = None, pad: float = 0.0):
    def work(conn):
        try:
            return review_agent.audio_clip(conn, cut_id, start, end, pad)
        except (ValueError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc
    return Response(content=_read(work), media_type='audio/wav', headers={'Cache-Control': 'no-store'})


@router.get('/api/cuts/{cut_id}/review-agent/{surface}', summary='One cut, one surface, compact: what the review agent decides on')
def get_packet(cut_id: str, surface: Surface, all_frames: bool = False):
    if surface == 'targets':
        return _read(lambda conn: review_agent.targets_packet(conn, cut_id, all_frames=all_frames))
    return _read(lambda conn: review_agent.PACKETS[surface](conn, cut_id))


@router.get('/api/cuts/{cut_id}/review-agent/{surface}/sheet', response_class=Response, summary='The JPEG sheet a vision model looks at for this surface')
def get_sheet(cut_id: str, surface: Surface, all_frames: bool = False):
    def work(conn):
        try:
            if surface == 'review':
                return review_decisions.review_sheet(conn, cut_id)
            if surface == 'targets':
                return review_agent.targets_sheet(conn, cut_id, all_frames=all_frames)
            return review_agent.SHEETS[surface](conn, cut_id)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc
    return Response(content=_read(work), media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


@router.post('/api/cuts/{cut_id}/review-agent/listen', summary="Re-listen to a span of the cut with the OpenRouter audio model (words, voice labels)")
def listen(cut_id: str, body: ListenRequest):
    from .assistant import audio_transcription
    cut = db.one('SELECT c.*,e.project_id,e.original_ext FROM cuts c JOIN episodes e ON e.id=c.episode_id WHERE c.id=? AND c.active=1', (cut_id,))
    if not cut:
        raise HTTPException(404, 'Active cut not found')
    duration = cut['end_time'] - cut['start_time']
    start = max(0.0, min(duration, body.start or 0.0))
    end = min(duration, body.end if body.end is not None else duration)
    if end - start < audio_transcription.MIN_SECONDS or end - start > audio_transcription.MAX_SECONDS:
        raise HTTPException(422, f'Listen to {audio_transcription.MIN_SECONDS:g} to {audio_transcription.MAX_SECONDS:g} seconds at a time')
    source = audio_transcription.audio_source(cut['project_id'], cut['episode_id'], cut['original_ext'])
    if source is None:
        raise HTTPException(409, 'This episode has no audio file yet')
    model = audio_transcription.settings_model()
    try:
        with tempfile.TemporaryDirectory(prefix='review-agent-listen-') as scratch:
            clip = audio_transcription.clip(source, Path(scratch) / 'cut.wav', cut['start_time'] + start, cut['start_time'] + end)
            segments, speakers = audio_transcription.transcribe(model, clip, end - start)
    except audio_transcription.TranscriptionError as exc:
        raise HTTPException(502, str(exc)) from exc
    return {'model': model, 'from': round(start, 2), 'to': round(end, 2), 'voices': speakers or [],
            'segments': [{'from': None if item['start'] is None else round(start + item['start'], 2),
                          'to': None if item['end'] is None else round(start + item['end'], 2), 'speaker': item['speaker'] or 'unlabeled',
                          'text': item['text']} for item in segments],
            'note': 'Words are the audio model\'s hearing; its times are estimates. Voice labels are per call, never character names.'}


@router.post('/api/cuts/{cut_id}/review-agent/{surface}', summary='Apply the review agent\'s actions on one surface of one cut (undoable decisions)')
def post_actions(cut_id: str, surface: Surface, body: ReviewActions):
    with db.connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        try:
            result = review_agent.apply(conn, cut_id, surface, body.actions, run_id=body.run_id, model=body.model, dry_run=body.dry_run,
                                        seen=body.seen)
        except KeyError as exc:
            raise HTTPException(404, f'{exc.args[0] if exc.args else "item"} not found') from exc
        except review_agent.Refused as exc:
            raise HTTPException(409, str(exc)) from exc
        if body.dry_run:
            try:  # what the actions would leave, read before the rollback (the MCP guards compare it with the detectors)
                result['would_be'] = (review_agent.targets_packet(conn, cut_id) if surface == 'targets' else review_agent.PACKETS[surface](conn, cut_id))
            except (KeyError, review_agent.Refused):
                result['would_be'] = None
            conn.rollback()
    with db.connect() as conn:
        conn.execute('BEGIN')
        try:
            result['now'] = (review_agent.targets_packet(conn, cut_id) if surface == 'targets' else review_agent.PACKETS[surface](conn, cut_id))
        except (KeyError, review_agent.Refused):
            result['now'] = None
    return result
