"""The review agent working for the person, cut by cut over a whole episode (docs/review-agent.md, "Working with the person").

The block workflow (``review_agent.readiness``) walks a fixed order of phases over consecutive cuts. A person asks other
things: "which cuts have unknown boxes", "detect target frames on every cut whose keyframes are missing", "what is still
missing for the Cut summary of cuts 1 to 43". This module answers those over any set of cuts:

* ``table``: one compact row per active cut with what is done, missing, stale, waiting for someone, running or failed,
  and the work the person did by hand on it (``by_person``);
* ``FILTERS``/``flags``: names for the questions a person asks ("unnamed_boxes", "keyframes_missing", ...);
* ``pending``: per cut, every step still open on the way to a goal (default the Cut summary), in the app's order, with who
  does it (the app, the person or the agent, a job already running, a failure);
* ``queue``: one step for an explicit list of cuts. A cut is queued only when the step is missing or stale there (``redo``
  for current ones), never inside a sequence, and **never over the person's own work**: a hand-edited result the step
  would write again is skipped and listed under ``protected`` until the caller names the cut in ``overwrite_cuts``
  (after asking the person). Recognition and Target frames keep the person's labels, boxes and reviewed frames anyway.

Read-only except ``queue``. Cut numbers are the editor's (1-based). API process only: reload ``video-analyzer``.
"""
import json
import re
from collections import defaultdict

from . import review_agent, review_agent_lines, review_report, worker


class Refused(review_agent.Refused):
    pass


# Result titles of the steps the table follows (the app's current flow).
RESULTS = {'first_frame': 'Initial frame description', 'keyframe_analysis': 'Keyframe analysis', 'beats': 'Performance beats',
           'consistency': 'Consistency summary', 'summary': 'Cut summary'}
LEGACY_MOTION = 'Video analysis'  # cuts analysed before keyframes (2026-11-18) take their motion from it
# Job pipeline (and Target-frames workflow) -> the step name the agent and the person use.
JOB_STEP = {'keyframes': 'keyframes', 'analyze': 'visual', 'performance_beats': 'beats', 'consistency_summary': 'consistency',
            'regen': 'summary', 'review_answers': 'answers', 'review_decisions': 'answers', 'character_decisions': 'cast_rules',
            'speaker_attribution': 'voices', 'voice_resolver': 'voices', 'transcribe': 'transcription', 'subtitles': 'subtitles',
            'prepare': 'prepare', 'hardcuts': 'cut_detection', 'cutframes': 'cut_frames', 'episode_request': 'queueing'}
JOB_PIPELINES = ('character_detect', *JOB_STEP)

# filter name -> (what it means, test on a table row). ``where`` joins them: "a,b" both, "a|b" either, "!a" not.
FILTERS = {
    'analysis_off': ('analysis is switched off for the cut', lambda r: r.get('analysis_off', False)),
    'in_sequence': ('the cut belongs to a sequence (the agent leaves it alone)', lambda r: bool(r.get('sequence'))),
    'no_characters': ('the cut is marked as having no characters', lambda r: r.get('no_characters', False)),
    'boxes_missing': ('first-frame character detection never finished for these boundaries',
                      lambda r: _state(r, 'boxes') in ('missing', 'stale', 'incomplete')),
    'no_boxes': ('detection finished but the first frame has no box', lambda r: _state(r, 'boxes') == 'done' and not r['boxes'].get('count')),
    'unnamed_boxes': ('first-frame boxes without a character that the person has not settled', lambda r: (r.get('boxes') or {}).get('unnamed', 0) > 0),
    'auto_labels': ('first-frame names recognition gave that nobody confirmed', lambda r: (r.get('boxes') or {}).get('auto', 0) > 0),
    'keyframes_missing': ('no keyframe selection for the cut\'s boundaries (never selected, or selected for other boundaries)',
                          lambda r: _state(r, 'keyframes') in ('missing', 'stale')),
    'keyframes_stale': ('a keyframe selection exists, but for other boundaries', lambda r: _state(r, 'keyframes') == 'stale'),
    'target_frames_missing': ('Target frames never detected', lambda r: _state(r, 'target_frames') == 'missing'),
    'target_frames_stale': ('Target frames out of date (cut or frames changed): detect again',
                            lambda r: _state(r, 'target_frames') == 'stale'),
    'target_frames_review': ('Target frames with flagged frames or unnamed colours',
                             lambda r: bool((r.get('target_frames') or {}).get('review') or (r.get('target_frames') or {}).get('unnamed'))),
    'first_frame_missing': ('no first-frame analysis', lambda r: _result(r, 'first_frame') == 'missing'),
    'first_frame_stale': ('first-frame analysis out of date', lambda r: _result(r, 'first_frame') == 'stale'),
    'keyframe_analysis_missing': ('no keyframe analysis (a cut analysed before keyframes may still have a video analysis)',
                                  lambda r: _result(r, 'keyframe_analysis') == 'missing'),
    'keyframe_analysis_stale': ('keyframe analysis out of date', lambda r: _result(r, 'keyframe_analysis') == 'stale'),
    'beats_missing': ('no performance beats', lambda r: _result(r, 'beats') == 'missing'),
    'beats_stale': ('beats out of date or older than the keyframe analysis', lambda r: _result(r, 'beats') == 'stale'),
    'consistency_missing': ('no consistency review', lambda r: _result(r, 'consistency') == 'missing'),
    'consistency_stale': ('consistency review out of date', lambda r: _result(r, 'consistency') == 'stale'),
    'questions_open': ('consistency questions nobody answered', lambda r: (r.get('questions') or {}).get('open', 0) > 0),
    'summary_missing': ('no Cut summary', lambda r: _result(r, 'summary') == 'missing'),
    'summary_stale': ('Cut summary out of date', lambda r: _result(r, 'summary') == 'stale'),
    'summary_done': ('a current Cut summary', lambda r: _result(r, 'summary') == 'current'),
    'voices_open': ('transcript lines of the cut without a speaker', lambda r: r.get('voices_open', 0) > 0),
    'absent_speakers': ('automatic lines given to a character nobody boxed in this scene (this cut and two on each side) who does '
                        'not narrate', lambda r: r.get('absent_speakers', 0) > 0),
    'lines_to_fix': ('automatic transcript lines worth hearing again: not in the spoken language, very long, or a fragment',
                     lambda r: bool(r.get('lines_to_fix'))),
    'voice_without_line': ('voice on the voice track that no transcript line covers (a line the transcription missed, or a line '
                           'whose edges stop short of its voice)', lambda r: bool(r.get('voice_without_line'))),
    'foreign_lines': ('automatic lines written in another language than the one spoken (English or romaji in a Japanese episode)',
                      lambda r: (r.get('lines_to_fix') or {}).get('not_in_spoken_language', 0) > 0),
    'picture_contradictions': ('the review found the pictures contradicting the analysis', lambda r: bool(r.get('contradictions'))),
    'running': ('a job is queued or running on the cut', lambda r: bool(r.get('jobs'))),
    'failed': ('a job of the cut failed and nobody dismissed it', lambda r: bool(r.get('failed'))),
    'person_edited': ('the person edited something on this cut by hand (results, labels, boxes, keyframes, answers)',
                      lambda r: bool(r.get('by_person'))),
    'stale': ('any result out of date', lambda r: any(state == 'stale' for state in (r.get('results') or {}).values())
              or _state(r, 'target_frames') == 'stale'),
}
# Facts about the cut itself; every other filter is work, and a cut whose analysis the person switched off (an opening, an
# ending) has none: it never counts as missing, stale or open.
CUT_FACTS = ('analysis_off', 'in_sequence', 'no_characters', 'person_edited', 'running', 'failed')
FILTERS = {name: (meaning, test if name in CUT_FACTS else (lambda r, test=test: not r.get('analysis_off') and test(r)))
           for name, (meaning, test) in FILTERS.items()}


def _state(row, key):
    return (row.get(key) or {}).get('state')


def _result(row, key):
    return (row.get('results') or {}).get(key)


def _loads(text, default):
    try:
        value = json.loads(text) if text else default
    except (TypeError, ValueError):
        return default
    return value if isinstance(value, type(default)) else default


def parse_cuts(value):
    """``[3, 4]``, ``"1-43"``, ``"1-5, 9, 12-14"`` or ``None`` -> a sorted list of cut numbers (None means every cut)."""
    if value in (None, '', 'all'):
        return None
    items = value if isinstance(value, (list, tuple)) else re.split(r'[,\s]+', str(value).strip())
    numbers = set()
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        match = re.fullmatch(r'(\d+)\s*(?:-|–|\.\.|to)\s*(\d+)', text)
        if match:
            first, last = sorted((int(match.group(1)), int(match.group(2))))
            numbers.update(range(first, last + 1))
        elif text.isdigit():
            numbers.add(int(text))
        else:
            raise Refused(f'"{text}" is not a cut number or a range like 1-43')
    return sorted(numbers)


def ranges(numbers):
    """``[1, 2, 3, 7, 9, 10]`` -> ``"1-3, 7, 9-10"`` (how the person reads a list of cuts)."""
    parts, numbers = [], sorted(set(numbers))
    start = previous = None
    for number in numbers + [None]:
        if start is not None and number == previous + 1:
            previous = number
            continue
        if start is not None:
            parts.append(str(start) if start == previous else f'{start}-{previous}')
        start = previous = number
    return ', '.join(parts)


# --- the table ---------------------------------------------------------------------------------------------------------------

def _jobs(conn, episode_id):
    """``({cut_id: {step: status}}, {"step status": count})`` for queued and running jobs: per cut when the payload names one of
    the episode's active cuts, else episode-wide (a transcription, a dispatcher that picks its cuts when it starts)."""
    cut_ids = [row['id'] for row in conn.execute('SELECT id FROM cuts WHERE episode_id=? AND active=1', (episode_id,))]
    by_cut, episode_wide = defaultdict(dict), defaultdict(int)
    marks = ','.join('?' * len(JOB_PIPELINES))
    for row in conn.execute(f"""SELECT pipeline,status,payload_json FROM jobs WHERE episode_id=? AND status IN ('queued','running')
            AND pipeline IN ({marks})""", (episode_id, *JOB_PIPELINES)):
        payload = row['payload_json'] or ''
        step = JOB_STEP.get(row['pipeline'], row['pipeline'])
        if row['pipeline'] == 'character_detect':  # first-frame boxes and recognition, or the Target frames workflow
            step = 'target_frames' if '"target_frames_v1"' in payload else 'characters'
        touched = [cut_id for cut_id in cut_ids if cut_id in payload]
        if not touched:
            episode_wide[f"{step} {row['status']}"] += 1
        for cut_id in touched:
            if by_cut[cut_id].get(step) != 'running':
                by_cut[cut_id][step] = row['status']
    return by_cut, dict(episode_wide)


def _results(conn, episode_id):
    """``{cut_id: {title: row}}``: the current result of each followed title (and the legacy video analysis)."""
    titles = (*RESULTS.values(), LEGACY_MOTION)
    found = defaultdict(dict)
    for row in conn.execute(f"""SELECT a.id,a.cut_id,a.title,a.origin,a.stale_reason,
            CASE WHEN a.title='Performance beats' THEN json_extract(a.content,'$.based_on.keyframe_analysis') END AS based_on
            FROM analysis_results a JOIN cuts c ON c.id=a.cut_id WHERE c.episode_id=? AND c.active=1 AND a.superseded_by IS NULL
            AND a.title IN ({','.join('?' * len(titles))}) ORDER BY a.rowid""", (episode_id, *titles)):
        found[row['cut_id']][row['title']] = dict(row)
    return found


def _boxes(conn, cut):
    run = conn.execute("""SELECT id,phase,cut_start,cut_end FROM character_detection_runs WHERE cut_id=? ORDER BY rowid DESC LIMIT 1""",
                       (cut['id'],)).fetchone()
    if not run or run['cut_start'] != cut['start_time'] or run['cut_end'] != cut['end_time']:
        return {'state': 'missing' if not run else 'stale'}
    counts = conn.execute("""SELECT COUNT(*) AS boxes,
            SUM(character_context_id IS NULL AND COALESCE(label_source,'') NOT IN ('manual','left')) AS unnamed,
            SUM(character_context_id IS NOT NULL AND label_source='auto') AS auto,
            SUM(character_context_id IS NOT NULL AND label_source='agent') AS agent,
            SUM(label_source='manual') AS person FROM character_detections WHERE run_id=? AND position='first'""", (run['id'],)).fetchone()
    item = {'state': 'done' if run['phase'] == 'complete' else 'incomplete', 'count': counts['boxes']}
    for key in ('unnamed', 'auto', 'agent', 'person'):
        if counts[key]:
            item[key] = counts[key]
    return item


def _keyframes(conn, cut):
    from . import keyframes
    _cut, _source, key, result = keyframes.current_selection(cut['id'], conn)
    if key:
        item = {'state': 'current', 'frames': len((result or {}).get('selected_frames') or [])}
        if (result or {}).get('edits'):
            item['hand_picked'] = True
        return item
    older = conn.execute('SELECT 1 FROM keyframe_results WHERE cut_id=? LIMIT 1', (cut['id'],)).fetchone()
    return {'state': 'stale' if older else 'missing'}


def _target_frames(conn, cut, review):
    from . import target_characters
    if not conn.execute('SELECT 1 FROM target_detection_runs WHERE cut_id=? LIMIT 1', (cut['id'],)).fetchone():
        return {'state': 'missing'}
    run = (target_characters.state(cut['id'], conn) or {}).get('run') or {}
    item = {'state': 'stale' if run.get('stale') else 'current'}
    if run.get('stale') and run.get('stale_reason'):
        item['reason'] = run['stale_reason']
    if review and item['state'] == 'current':
        if review.get('frames'):
            item['review'] = len(review['frames'])
        if review.get('unnamed_people'):
            item['unnamed'] = review['unnamed_people']
    manual = conn.execute("""SELECT COUNT(*) FROM target_detections WHERE source='manual' AND run_id=?""", (run.get('id'),)).fetchone()[0] if run.get('id') else 0
    if manual:
        item['person_boxes'] = manual
    return item


def _result_states(results, row):
    """``({step: missing|current|stale|video}, [hand-edited titles])``."""
    states, edited = {}, []
    keyframe = results.get(RESULTS['keyframe_analysis'])
    for step, title in RESULTS.items():
        found = results.get(title)
        if not found:
            states[step] = 'video' if step == 'keyframe_analysis' and LEGACY_MOTION in results else 'missing'
            continue
        stale = bool(found['stale_reason'])
        if step == 'beats' and keyframe and found['based_on'] != keyframe['id']:
            stale = True  # written from an older keyframe analysis
        states[step] = 'stale' if stale else 'current'
        if found['origin'] not in ('model', None):
            edited.append(title)
    return states, edited


def table(conn, episode_id, numbers=None):
    """One compact row per active cut (``numbers``: only those). See the module docstring."""
    episode = review_agent.episode_row(conn, episode_id)
    cuts = review_agent.active_cuts(conn, episode_id)
    if numbers is not None:
        wanted = set(numbers)
        cuts = [cut for cut in cuts if cut['cut_index'] + 1 in wanted]
    report = review_report.report(conn, episode_id)
    targets = {item['cut_id']: item for item in report['gates']['target_frames']}
    questions = {item['cut_id']: item for item in report['gates']['decisions']}
    contradictions = {item['cut_id']: len(item['checks']) for item in report['checks']['picture_contradictions']}
    held = defaultdict(dict)
    for step, items in report['progress']['held'].items():
        for item in items:
            held[item['cut_id']][step] = item['reasons']
    sequences = review_agent.sequence_ranges(conn, episode_id)
    results = _results(conn, episode_id)
    jobs, episode_jobs = _jobs(conn, episode_id)
    failed = defaultdict(list)
    for item in review_agent.failures(conn, episode_id, cuts):
        failed[item['cut']].append({'step': JOB_STEP.get(item['pipeline'], item['pipeline']), 'error': item['error']})
    language = review_agent_lines.spoken_language(conn, episode_id)['language']
    narrating = review_agent.narrators(conn, episode_id)
    answers = {row['cut_id']: row['content'] for row in conn.execute(
        """SELECT b.cut_id,b.content FROM cut_brief_instructions b JOIN cuts c ON c.id=b.cut_id WHERE c.episode_id=? AND c.active=1""", (episode_id,))}
    rows = []
    for cut in cuts:
        number = cut['cut_index'] + 1
        row = {'cut': number, 'cut_id': cut['id'], 'start': round(cut['start_time'], 2), 'seconds': round(cut['end_time'] - cut['start_time'], 2)}
        title = next((name for first, last, _id, name in sequences if first <= cut['cut_index'] <= last), None)
        if title is not None:
            row['sequence'] = title or 'untitled'
        if not cut['analysis_enabled']:
            row['analysis_off'] = True
        if cut.get('no_characters'):
            row['no_characters'] = True
        row['boxes'] = {'state': 'none_needed'} if cut.get('no_characters') else _boxes(conn, cut)
        row['keyframes'] = _keyframes(conn, cut)
        row['target_frames'] = {'state': 'none_needed'} if cut.get('no_characters') else _target_frames(conn, cut, targets.get(cut['id']))
        states, edited = _result_states(results.get(cut['id'], {}), row)
        row['results'] = states
        open_questions = (questions.get(cut['id']) or {}).get('questions', 0)
        if open_questions:
            row['questions'] = {'open': open_questions}
        if contradictions.get(cut['id']):
            row['contradictions'] = contradictions[cut['id']]
        voices = len(review_agent._open_lines(conn, episode_id, cut['start_time'], cut['end_time']))
        if voices:
            row['voices_open'] = voices
        to_fix = {}
        absent = 0
        cast = None
        for line in review_agent.current_lines(conn, episode_id, cut['start_time'], cut['end_time']):
            if line['character_context_id'] and not review_agent_lines.by_person(line):
                if cast is None:
                    cast = review_agent.scene_cast(conn, {**cut, 'episode_id': episode_id})
                absent += review_agent.absent_speaker(conn, line, {**cut, 'episode_id': episode_id}, cast, narrating)
            if not review_agent_lines.by_person(line):
                for flag in review_agent_lines.flags(line, language):
                    to_fix[flag] = to_fix.get(flag, 0) + 1
        if to_fix:
            row['lines_to_fix'] = to_fix
        if absent:
            row['absent_speakers'] = absent
        if cut['analysis_enabled']:
            missed = review_agent_lines.voice_without_line(conn, episode_id, cut['start_time'], cut['end_time'])
            if missed:
                row['voice_without_line'] = round(sum(part['seconds'] for part in missed), 2)
        if jobs.get(cut['id']):
            row['jobs'] = jobs[cut['id']]
        if failed.get(number):
            row['failed'] = failed[number]
        if held.get(cut['id']):
            row['held'] = held[cut['id']]
        by_person = [f'{title} edited by hand' for title in edited]
        if (row['boxes'] or {}).get('person'):
            by_person.append(f"{row['boxes']['person']} first-frame label(s) set by the person")
        if (row['target_frames'] or {}).get('person_boxes'):
            by_person.append(f"{row['target_frames']['person_boxes']} Target-frame box(es) drawn or fixed by the person")
        if (row['keyframes'] or {}).get('hand_picked'):
            by_person.append('keyframes picked by hand')
        if (answers.get(cut['id']) or '').strip():
            by_person.append('answers saved in Your answers')
        if by_person:
            row['by_person'] = by_person
        row['edited_results'] = edited
        rows.append(row)
    return {'episode': {'id': episode_id, 'title': episode['title'], 'project_id': episode['project_id']},
            'cuts': rows, 'episode_jobs': episode_jobs}


def matcher(where):
    """``"a,b|c,!d"`` -> a test on a row: every comma part must hold; a part holds when any of its ``|`` names holds."""
    if not where:
        return lambda row: True
    clauses = []
    for part in str(where).split(','):
        options = []
        for name in part.split('|'):
            name = name.strip()
            negate = name.startswith('!')
            name = name.lstrip('!').strip()
            if name not in FILTERS:
                raise Refused(f'Unknown filter "{name}". Filters: {", ".join(FILTERS)}')
            options.append((negate, FILTERS[name][1]))
        if options:
            clauses.append(options)
    return lambda row: all(any(test(row) != negate for negate, test in options) for options in clauses)


def flags(row):
    return [name for name, (_meaning, test) in FILTERS.items() if test(row)]


def counts(rows):
    found = defaultdict(int)
    for row in rows:
        for name in flags(row):
            found[name] += 1
    return dict(found)


# --- what is still open on the way to a goal ---------------------------------------------------------------------------------

# The app's order to a Cut summary. by: "app" (queue the step), "person" (the person or the agent working for them).
CHAIN = (
    ('boxes', 'First-frame character detection', 'app'),
    ('names', 'Names on first-frame boxes', 'person'),
    ('keyframes', 'Keyframe selection', 'app'),
    ('target_frames', 'Target frames', 'app'),
    ('target_review', 'Target frames review (flagged frames, unnamed colours)', 'person'),
    ('voices', 'Speakers of the cut\'s lines', 'person'),
    ('first_frame', 'First-frame analysis', 'app'),
    ('keyframe_analysis', 'Keyframe analysis', 'app'),
    ('beats', 'Performance beats', 'app'),
    ('consistency', 'Consistency review', 'app'),
    ('answers', 'Answers to the review questions', 'person'),
    ('summary', 'Cut summary', 'app'),
)
CHAIN_STEPS = [step for step, _label, _by in CHAIN]
# What a running job of a step settles in the chain.
RUNNING_SETTLES = {'characters': ('boxes', 'names'), 'target_frames': ('target_frames',), 'keyframes': ('keyframes',),
                   'visual': ('first_frame', 'keyframe_analysis', 'keyframes'), 'beats': ('beats',), 'consistency': ('consistency',),
                   'summary': ('summary',), 'answers': ('answers',), 'voices': ('voices',)}
FAILED_SETTLES = RUNNING_SETTLES


def _chain_state(row, step):
    """``None`` when done, else ``(state, detail)`` with state ``missing``, ``stale`` or ``open``."""
    characters = not row.get('no_characters')
    if step == 'boxes':
        return None if not characters or _state(row, 'boxes') == 'done' else ('missing', None)
    if step == 'names':
        unnamed = (row.get('boxes') or {}).get('unnamed', 0)
        return ('open', f'{unnamed} unnamed box(es)') if characters and unnamed else None
    if step == 'keyframes':
        state = _state(row, 'keyframes')
        return None if state == 'current' else (state, None)
    if step == 'target_frames':
        state = _state(row, 'target_frames')
        if not characters or state in ('current', 'none_needed'):
            return None
        return (state, (row.get('target_frames') or {}).get('reason'))
    if step == 'target_review':
        target = row.get('target_frames') or {}
        parts = [f"{target['review']} flagged frame(s)" if target.get('review') else '', f"{target['unnamed']} unnamed colour(s)" if target.get('unnamed') else '']
        detail = ', '.join(part for part in parts if part)
        return ('open', detail) if characters and detail else None
    if step == 'voices':
        return ('open', f"{row['voices_open']} line(s) without a speaker") if row.get('voices_open') else None
    if step == 'answers':
        questions = (row.get('questions') or {}).get('open', 0)
        return ('open', f'{questions} question(s)') if questions else None
    state = _result(row, step)
    if step == 'keyframe_analysis' and state == 'video':
        return None  # an older cut's motion comes from its video analysis
    return None if state == 'current' else (state, None)


def pending(row, goal='summary'):
    """Every step still open on the way to ``goal`` for one table row, in order: ``[{step, label, state, by, detail?}]``.
    A step a queued or running job will settle is ``running``; one whose last job failed is ``failed``."""
    if goal not in CHAIN_STEPS:
        raise Refused(f'goal must be one of {", ".join(CHAIN_STEPS)}')
    running = {settled for step in (row.get('jobs') or {}) for settled in RUNNING_SETTLES.get(step, ())}
    failed = {settled: item['error'] for item in row.get('failed') or [] for settled in FAILED_SETTLES.get(item['step'], ())}
    found = []
    for step, label, by in CHAIN[:CHAIN_STEPS.index(goal) + 1]:
        state = _chain_state(row, step)
        if state is None:
            continue
        item = {'step': step, 'label': label, 'state': state[0], 'by': by}
        if state[1]:
            item['detail'] = state[1]
        if step in running:
            item['by'] = 'running'
        elif step in failed:
            item.update(by='failed', error=failed[step])
        found.append(item)
    return found


def pending_report(rows, goal='summary'):
    """Per goal: the cuts that are done, and the rest grouped by the first open step (what to do next) and by every
    open step, with the cuts left out (analysis off, in a sequence)."""
    done, left_out, first, every, per_cut = [], defaultdict(list), defaultdict(list), defaultdict(list), []
    for row in rows:
        if row.get('analysis_off'):
            left_out['analysis off'].append(row['cut'])
            continue
        items = pending(row, goal)
        if not items:
            done.append(row['cut'])
            continue
        key = lambda item: f"{item['label']} ({item['state']}, {item['by']})"
        first[key(items[0])].append(row['cut'])
        for item in items:
            every[key(item)].append(row['cut'])
        entry = {'cut': row['cut'], 'next': items[0]['label'], 'open': [f"{item['step']}:{item['state']}/{item['by']}" for item in items]}
        if row.get('sequence'):
            entry['sequence'] = row['sequence']
        if row.get('held'):
            entry['held'] = row['held']
        if row.get('edited_results'):
            entry['edited_by_person'] = row['edited_results']
        per_cut.append(entry)
    order = {label: index for index, (_step, label, _by) in enumerate(CHAIN)}

    def grouped(groups):
        return [{'what': name, 'cuts': ranges(cuts), 'count': len(cuts)}
                for name, cuts in sorted(groups.items(), key=lambda item: (order.get(item[0].split(' (')[0], 99), item[0]))]
    return {'goal': goal, 'cuts_checked': len(rows), 'done': {'cuts': ranges(done), 'count': len(done)},
            'next_step': grouped(first), 'all_open': grouped(every), 'left_out': {name: ranges(cuts) for name, cuts in left_out.items()},
            'per_cut': per_cut}


# --- queue one step for chosen cuts ------------------------------------------------------------------------------------------

STEP_HELP = {
    'boxes': 'first-frame character detection (boxes + recognition) for cuts whose detection never finished for their boundaries',
    'recognize': 'recognition again on the first-frame boxes (the editor\'s "Detect characters"): automatic names are redone, '
                 'names the person or an agent set and boxes the person drew stay; a cut without boxes gets the full detection',
    'keyframes': 'keyframe selection for cuts without a current one (hand-picked frames are kept)',
    'target_frames': 'Target frames detection ("Detect again"): the person\'s boxes and names are kept as anchors, reviewed frames stay reviewed',
    'first_frame': 'first-frame analysis (visual model)',
    'keyframe_analysis': 'keyframe analysis (DWPose + visual model); its beats follow',
    'visual': 'first-frame and keyframe analysis together',
    'beats': 'performance beats from the current keyframe analysis',
    'consistency': 'the consistency review (questions for the person)',
    'summary': 'the Cut summary (written from the analysis and the saved answers)',
}
# step -> results it writes again (a hand edit there is the person's work)
WRITES = {'first_frame': ('first_frame',), 'keyframe_analysis': ('keyframe_analysis',), 'visual': ('first_frame', 'keyframe_analysis'),
          'beats': ('beats',), 'consistency': ('consistency',), 'summary': ('summary',)}
# step -> the job step names that already cover it
COVERED_BY = {'boxes': ('characters',), 'recognize': ('characters',), 'keyframes': ('keyframes', 'visual'), 'target_frames': ('target_frames',),
              'first_frame': ('visual',), 'keyframe_analysis': ('visual',), 'visual': ('visual',), 'beats': ('beats',),
              'consistency': ('consistency',), 'summary': ('summary',)}
CHARACTER_STEPS = ('boxes', 'recognize', 'target_frames')


def _needs(row, step, redo):
    """``(needed, why)``: whether ``step`` has work on this cut, and what (missing, stale, or the redo)."""
    if step == 'boxes':  # never again on a finished detection: that would drop the person's boxes (use recognize)
        state = _state(row, 'boxes')
        return (True, f'detection {state}') if state != 'done' else (False, 'detection finished (use recognize to name boxes again)')
    if step == 'recognize':
        boxes = row.get('boxes') or {}
        if _state(row, 'boxes') != 'done':
            return True, 'no finished detection: full pass'
        if boxes.get('unnamed') or boxes.get('auto'):
            return True, ', '.join(part for part in (f"{boxes['unnamed']} unnamed" if boxes.get('unnamed') else '',
                                                      f"{boxes['auto']} automatic name(s)" if boxes.get('auto') else '') if part)
        if redo and boxes.get('count') and boxes.get('count') != boxes.get('person', 0):
            return True, 'redo'
        return False, 'every box is named by the person or an agent' if boxes.get('count') else 'no boxes'
    if step == 'keyframes':
        state = _state(row, 'keyframes')
        return (state != 'current', f'selection {state}')
    if step == 'target_frames':
        state = _state(row, 'target_frames')
        if state in ('missing', 'stale'):
            return True, f"Target frames {state}" + (f" ({row['target_frames']['reason']})" if row['target_frames'].get('reason') else '')
        if row.get('targets_behind'):
            return True, 'the first frame changed since (people added, split or removed there): detect again'
        return (True, 'redo') if redo else (False, 'Target frames current')
    states = [(name, _result(row, name)) for name in WRITES[step]]
    open_ = [f'{name} {state}' for name, state in states if state in ('missing', 'stale')]
    if open_:
        return True, ', '.join(open_)
    if step == 'keyframe_analysis' and _result(row, 'keyframe_analysis') == 'video':
        return True, 'only a video analysis (no keyframes yet)'
    return (True, 'redo') if redo else (False, 'current')


def _ready(row, step):
    """Why the step cannot run yet on this cut, or None. Queued or running producers count as ready."""
    jobs = row.get('jobs') or {}
    results = row.get('results') or {}
    if step == 'beats' and results.get('keyframe_analysis') not in ('current', 'stale') and 'visual' not in jobs:
        return 'no keyframe analysis yet: queue keyframe_analysis first (it writes the beats itself)'
    if step == 'consistency':
        if results.get('first_frame') == 'missing' and 'visual' not in jobs:
            return 'no first-frame analysis yet: queue visual first'
        motion = results.get('beats') in ('current', 'stale') or results.get('keyframe_analysis') == 'video'
        if not motion and not ({'visual', 'beats'} & set(jobs)):
            return 'no performance beats yet: queue keyframe_analysis or beats first'
    if step == 'summary' and results.get('consistency') == 'missing' and 'consistency' not in jobs:
        return 'no consistency review yet: queue consistency first'
    return None


def plan(rows, step, *, redo=False, overwrite=(), with_open_questions=False):
    """Pure: which cuts ``step`` queues and why every other cut is skipped. ``protected`` lists the cuts skipped because the
    step would write again what the person edited by hand; name them in ``overwrite`` only after the person said so."""
    if step not in STEP_HELP:
        raise Refused(f'Unknown step "{step}"; steps: {", ".join(STEP_HELP)}')
    overwrite = set(overwrite or ())
    queue, skipped, protected = [], defaultdict(list), []
    for row in rows:
        number = row['cut']
        if row.get('sequence'):
            skipped['in a sequence (left alone)'].append(number)
            continue
        if row.get('analysis_off'):
            skipped['analysis is off for the cut (switch it on in the editor first)'].append(number)
            continue
        if step in CHARACTER_STEPS and row.get('no_characters'):
            skipped['marked "no characters"'].append(number)
            continue
        if any(covered in (row.get('jobs') or {}) for covered in COVERED_BY[step]):
            skipped['already queued or running'].append(number)
            continue
        needed, why = _needs(row, step, redo)
        if not needed:
            skipped[f'nothing to do: {why}' + (' (redo=true runs it anyway)' if step not in ('boxes', 'keyframes') and why != 'no boxes' else '')].append(number)
            continue
        blocked = _ready(row, step)
        if blocked:
            skipped[blocked].append(number)
            continue
        if step == 'summary' and (row.get('questions') or {}).get('open') and not with_open_questions:
            skipped['review questions still open (answer them first, or with_open_questions=true)'].append(number)
            continue
        edited = [RESULTS[name] for name in WRITES.get(step, ()) if RESULTS[name] in (row.get('edited_results') or [])]
        if edited and number not in overwrite:
            protected.append({'cut': number, 'would_replace': edited})
            continue
        queue.append({'cut': number, 'cut_id': row['cut_id'], 'why': why, **({'replaces_person_work': edited} if edited else {})})
    return {'step': step, 'what': STEP_HELP[step], 'queue': queue,
            'skipped': {reason: ranges(numbers) for reason, numbers in skipped.items()}, 'protected': protected}


def _cut_rows(conn, ids):
    marks = ','.join('?' * len(ids))
    return [dict(row) for row in conn.execute(f"""SELECT id,cut_index,analysis_enabled,no_characters,start_time,end_time,episode_id
        FROM cuts WHERE id IN ({marks}) AND active=1 ORDER BY cut_index""", ids)]


def _queue(conn, episode_id, step, items):
    """Insert the jobs for ``items`` (from ``plan``) inside the caller's write transaction; returns the job ids."""
    from . import anime_bulk, keyframes, main, performance_beats, target_characters_api
    ids = [item['cut_id'] for item in items]
    cuts = _cut_rows(conn, ids)
    job_ids = []
    if step in ('boxes', 'recognize'):
        for cut in cuts:
            phase, rerun = ('full', False) if step == 'boxes' else ('recognize', True)
            found = anime_bulk.enqueue(conn, episode_id, phase, rerun=rerun, cut_id=cut['id'])
            if not found and step == 'recognize':
                found = anime_bulk.enqueue(conn, episode_id, 'full', cut_id=cut['id'])
            job_ids += found
    elif step == 'keyframes':
        job_ids += keyframes.ensure_selection(conn, episode_id, ids)
    elif step == 'target_frames':
        for cut in cuts:
            job_ids += target_characters_api.queue_targets(conn, episode_id, [cut], cut_id=cut['id'])['job_ids']
    elif step in ('first_frame', 'keyframe_analysis', 'visual'):
        stages = {'first_frame': ['initial_frame'], 'keyframe_analysis': ['keyframe_analysis'], 'visual': None}[step]
        job_ids.append(main.insert_visual_job(conn, episode_id, cuts, stages=stages, batch=True))
    elif step == 'beats':
        for cut in cuts:
            job_ids.append(performance_beats.pending_job(conn, cut['id']) or performance_beats.insert(conn, episode_id, cut['id']))
    elif step == 'consistency':
        job_ids += main.run_text_batch(conn, episode_id, 'consistency', {'first_index': 0}, cuts)['job_ids']
    elif step == 'summary':
        job_ids += main.run_text_batch(conn, episode_id, 'cut_summaries', {'first_index': 0, 'only_missing': False}, cuts)['job_ids']
    if job_ids:
        worker.sync_episode_status(conn, episode_id)
    return [job_id for job_id in dict.fromkeys(job_ids) if job_id]


def queue(conn, episode_id, step, numbers=None, *, where=None, redo=False, overwrite=(), with_open_questions=False, dry_run=False):
    """Plan ``step`` for the cuts ``numbers`` (None: every cut) that pass ``where``, then queue it unless ``dry_run``.
    Runs in the caller's ``BEGIN IMMEDIATE`` transaction."""
    if worker.pending_jobs(conn, episode_id, ('prepare', 'hardcuts')):
        raise Refused('Cuts are still being detected, so cut numbers can still change: wait for the cut detection to finish')
    test = matcher(where)
    found = table(conn, episode_id, numbers)['cuts']
    rows = [row for row in found if test(row)]
    if step == 'target_frames' and not redo:
        from . import review_agent_batch
        for row in rows:
            row['targets_behind'] = review_agent_batch.targets_behind(conn, row)
    missing = sorted(set(numbers) - {row['cut'] for row in found}) if numbers is not None else []
    result = plan(rows, step, redo=redo, overwrite=overwrite, with_open_questions=with_open_questions)
    result['cuts_checked'] = len(rows)
    if missing:
        result['not_active_cuts'] = ranges(missing)
    if dry_run or not result['queue']:
        result.update(dry_run=bool(dry_run), job_ids=[], queued='')
        if dry_run:
            result['would_queue'] = ranges([item['cut'] for item in result['queue']])
        return result
    result['job_ids'] = _queue(conn, episode_id, step, result['queue'])
    result['queued'] = ranges([item['cut'] for item in result['queue']])
    result['dry_run'] = False
    return result


def activity(conn, episode_id, numbers=None):
    """Light: queued/running work and failures on these cuts (for waiting), without the whole table."""
    cuts = review_agent.active_cuts(conn, episode_id)
    if numbers is not None:
        wanted = set(numbers)
        cuts = [cut for cut in cuts if cut['cut_index'] + 1 in wanted]
    jobs, episode_jobs = _jobs(conn, episode_id)
    numbers_of = {cut['id']: cut['cut_index'] + 1 for cut in cuts}
    steps = defaultdict(list)
    for cut_id, found in jobs.items():
        if cut_id not in numbers_of:  # a cut outside the ones asked about
            continue
        for step, status in found.items():
            steps[f'{step} {status}'].append(numbers_of[cut_id])
    failed = defaultdict(list)
    for item in review_agent.failures(conn, episode_id, cuts):
        failed[f"{JOB_STEP.get(item['pipeline'], item['pipeline'])}: {item['error'][:160]}"].append(item['cut'])
    return {'busy': bool(steps) or bool(episode_jobs), 'jobs': {name: ranges(found) for name, found in steps.items()},
            'episode_jobs': episode_jobs, 'failed': {name: ranges(found) for name, found in failed.items()}}
