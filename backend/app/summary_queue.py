"""Queue consistency summaries and resolve their evidence at execution."""
import json
from . import analysis_context, consistency_evidence, consistency_summary, db, job_inputs, prompt_context, structured_results, worker


def missing_evidence(by_type, pending_beats=False):
    """Why a cut cannot be reviewed yet, or None.

    A cut needs its first frame and its motion: the keyframe analysis with performance beats built from it (since
    2026-11-18), or for a cut analysed before that only an older video analysis. ``pending_beats`` says a chained beats
    job will write them before the summary runs. A cut with keyframes never falls back to an older video analysis.
    """
    if (by_type.get('initial_frame') or {}).get('content') is None:
        return 'Initial frame and keyframe analysis results are required'
    if 'keyframe_analysis' in by_type:
        if pending_beats or prompt_context.beats_current(by_type):
            return None
        return beats_problem(by_type)
    video = (by_type.get('video_analysis') or {}).get('content')
    if video is None:
        return 'Initial frame and keyframe analysis results are required'
    if not prompt_context.is_direction(video) and (by_type.get('last_frame') or {}).get('content') is None:
        # A video analysis from before motion directions only describes the cut together with its last frame.
        return 'This cut has an older video analysis without a last frame; run Keyframes'
    return None


def beats_problem(by_type):
    """Which of the three beats cases holds (EP5_FIXES A3): missing, marked stale, or built from an older keyframe analysis."""
    beats = by_type.get('performance_beats')
    if not beats or not isinstance(beats.get('content'), dict):
        return 'The performance beats of this cut are missing; write them first'
    if beats.get('stale_reason'):
        return f"The performance beats of this cut are stale ({beats['stale_reason']}); write them again first"
    return 'The performance beats of this cut are older than its keyframe analysis; write them again first'


def beats_needed(conn, cut_id):
    """True when the cut has a keyframe analysis whose beats are missing, stale or older than it."""
    by_type = {item['type']: item for item in structured_results.list_results(cut_id, conn=conn)}
    return 'keyframe_analysis' in by_type and not prompt_context.beats_current(by_type)


def source_ids(results):
    """The results a consistency summary is written from: not itself, and not what a newer motion source replaced."""
    by_type = {item['type']: item for item in results}
    keyframes = 'keyframe_analysis' in by_type
    current_flow = keyframes or prompt_context.is_direction((by_type.get('video_analysis') or {}).get('content'))
    return [item['id'] for item in results if item['type'] != 'consistency_summary'
            and not (item['type'] == 'last_frame' and current_flow) and not (item['type'] == 'video_analysis' and keyframes)]


def payload_for(cut_id, config, context, results):
    by_type = {item['type']: item for item in results}
    problem = missing_evidence(by_type)
    if problem:
        raise ValueError(problem)
    evidence = consistency_summary.build_input(results, context['transcript_segments'], context['context_items'], context.get('subtitles'), prompt_context.series_context(context))
    if context.get('character_detections'):
        evidence['character_detections'] = prompt_context.slim_detections(context['character_detections'])
    identity = consistency_summary.identity_evidence(context)
    if identity:
        evidence['identity'] = identity
    return {'cut_id': cut_id, 'context': {'cut': prompt_context.slim_cut(context['cut'])}, 'config': config,
            'evidence': evidence, 'source_result_ids': source_ids(results)}


def prerequisites(conn, episode_id, cut_id, config):
    from . import performance_beats
    jobs = worker.pending_jobs(conn, episode_id,
                               ('prepare', 'hardcuts', 'analyze', 'performance_beats', 'character_detect', 'subtitles', 'transcribe'),
                               [cut_id])
    beats = performance_beats.after_visual(conn, episode_id, cut_id, config, jobs)
    if not beats and not any(conn.execute("SELECT 1 FROM jobs WHERE id=? AND pipeline='performance_beats'", (job_id,)).fetchone() for job_id in jobs) \
            and beats_needed(conn, cut_id):
        # EP5_FIXES A3: stale or missing beats are written first instead of failing the review.
        beats = performance_beats.ensure_queued(conn, episode_id, cut_id, {
            key: value for key, value in config.items() if key in ('text_provider', 'openrouter_model', 'local_thinking')})
    if beats and beats not in jobs:
        jobs.append(beats)
    return jobs


def insert(conn, episode_id, payload, *, retry_of=None):
    cut_id, config = payload['cut_id'], payload['config']
    parents = list(dict.fromkeys([*(payload.get('depends_on') or []), *prerequisites(conn, episode_id, cut_id, config)]))
    return worker.insert_job(conn, episode_id, 'consistency_summary',
                             {'cut_id': cut_id, 'config': config, 'depends_on': parents},
                             priority_class='batch' if payload.get('batch') else 'interactive', retry_of=retry_of)


def gather(conn, job):
    request = json.loads(job['payload_json'])
    cut_id, config = request['cut_id'], request['config']
    cut = db.one('SELECT * FROM cuts WHERE id=? AND active=1', (cut_id,), conn=conn)
    if not cut:
        return {'skip': 'Cut archived or removed'}
    results = structured_results.list_results(cut_id, conn=conn)
    by_type = {result['type']: result for result in results}
    if problem := missing_evidence(by_type):
        return {'missing': problem}
    context = analysis_context.selected(conn, cut_id, config)
    values = payload_for(cut_id, config, context, results)
    episode = consistency_evidence.episode_context(conn, cut)
    if episode:
        values['evidence']['episode'] = episode
    values['pictures'], values['keyframes'], values['aspect'] = consistency_evidence.gather(cut_id, by_type, conn)
    picture_cuts = list(dict.fromkeys(picture['cut_id'] for picture in values['pictures']))
    marks = ','.join('?' for _ in picture_cuts)
    values['picture_timing'] = db.all_rows(f"""SELECT id,start_time,end_time,first_frame_time,last_frame_time
        FROM cuts WHERE id IN ({marks}) ORDER BY id""", picture_cuts, conn=conn)
    values['source_transcript_ids'] = [row['id'] for row in context['transcript_segments']]
    base = by_type.get('consistency_summary')
    values['base'] = {name: base[name] for name in ('id', 'origin')} if base else {}
    return values


def inputs(conn, job):
    return job_inputs.fingerprint(job.get('gathered') or gather(conn, job))


def invalidate(conn, job):
    cut_id = json.loads(job['payload_json'])['cut_id']
    structured_results.invalidate_text(conn, cut_id, 'consistency_summary')
