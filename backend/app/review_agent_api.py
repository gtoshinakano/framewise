"""HTTP routes of the review agent (``review_agent.py``; docs/review-agent.md). API process only: reload ``video-analyzer``."""
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from . import agent_log, db, review_agent, review_decisions

router = APIRouter()

Surface = Literal['characters', 'targets', 'voices', 'review']


class ReviewRunStart(BaseModel):
    model_config = ConfigDict(extra='forbid')
    from_cut: int = Field(ge=1, description='First cut number of the block (inclusive).')
    to_cut: int = Field(ge=1, description='Last cut number of the block (inclusive).')
    agent: str = Field(default='omp-reviewer', max_length=80)
    model: str | None = Field(default=None, max_length=200, description='The model that decides (provenance only).')


class ReviewActions(BaseModel):
    model_config = ConfigDict(extra='forbid')
    actions: list[dict[str, Any]] = Field(min_length=1, max_length=40, description='[{do, ..., why}] for this surface (docs/review-agent.md).')
    run_id: str | None = Field(default=None, description='The agent run from POST .../review-agent/runs; groups the decisions for undo.')
    model: str | None = Field(default=None, max_length=200)
    dry_run: bool = Field(default=False, description='Apply, report, then roll everything back.')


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
def get_references(episode_id: str, character: str, exclude_cut: str | None = None):
    def work(conn):
        episode = review_agent.episode_row(conn, episode_id)
        character_id = review_agent.resolve_character(conn, episode['project_id'], episode_id, character, create_card=False)
        return {'character': character, 'references': review_agent.references(conn, episode['project_id'], character_id, exclude_cut=exclude_cut)}
    return _read(work)


@router.post('/api/episodes/{episode_id}/review-agent/runs', summary='Start a review agent run over a block (groups its decisions for undo)')
def start_run(episode_id: str, body: ReviewRunStart):
    with db.connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        if not agent_log.episode_exists(conn, episode_id):
            raise HTTPException(404, 'Episode not found')
        run_id = agent_log.start_run(conn, episode_id, agent=body.agent, purpose=f'review block {body.from_cut}-{body.to_cut}',
                                     policy={'tier': review_agent.TIER, 'from_cut': body.from_cut, 'to_cut': body.to_cut, 'model': body.model})
    return {'id': run_id, 'episode_id': episode_id, 'from_cut': body.from_cut, 'to_cut': body.to_cut}


@router.get('/api/cuts/{cut_id}/review-agent/picture', response_class=Response,
            summary='One frame of the cut (first, last, F3, or clip seconds), whole or cropped to fractions x1,y1,x2,y2')
def get_picture(cut_id: str, frame: str = 'first', crop: str | None = None):
    from .assistant import images
    box = None
    if crop:
        try:
            box = [float(value) for value in crop.split(',')]
        except ValueError as exc:
            raise HTTPException(422, 'crop is four fractions x1,y1,x2,y2') from exc
    try:
        return Response(content=images.picture(cut_id, frame, box), media_type='image/jpeg', headers={'Cache-Control': 'no-store'})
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
            result = review_agent.apply(conn, cut_id, surface, body.actions, run_id=body.run_id, model=body.model, dry_run=body.dry_run)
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
