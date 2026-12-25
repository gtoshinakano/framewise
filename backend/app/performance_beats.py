"""Performance beats: a text model compiles a cut's acting into timed beats (the ``performance_beats`` text job).

The keyframe analysis says what each character looks like at each keyframe and what changed between two of them;
the first frame says how the cut starts; the transcript says when someone speaks. This job turns that into the
timed acting plan a performance director would give: beats that tile the cut, each with the camera, every visible
character's body, face, gaze and mouth, and the beat's dramatic intent, plus how each spoken line is delivered
(``on_screen`` lip-synced, ``off_screen``, ``inner_voice``, ``narrative``). The words are never sent to the model and
never stored here: the dialogue belongs to the transcript and the sequence's dialogue step.

The app calculates and the model decides: the app gives the beat edges it may use (keyframe times and line edges),
each line's speaker, whether the speaker is in the picture and whether their mouth moves at the keyframes, and a
suggested delivery; the model chooses the beats, the acting words and the delivery. ``validate`` snaps and checks
the answer and sends its sentences back to the model.

The job is queued in the transaction that saves a keyframe analysis (``ensure_queued``), by hand
(``POST /api/cuts/{id}/performance-beats``) and as the first link of the text chain. It reads its inputs when it
starts; a change to its inputs restarts the job before it can save.
The result is the ``performance_beats`` analysis result (contract ``beats-v1``, ``based_on`` the keyframe and
first-frame results it read). It has no approval status.
"""
import re
import json
import uuid
import logging
import os
import time

from . import db, job_inputs, keyframe_view, pose_detail, prompt_context, structured_results, unregistered, worker

log = logging.getLogger('framewise.performance_beats')

CONTRACT = 'beats-v1'
PROMPT_VERSION = 'beats-v1'
DELIVERIES = ('on_screen', 'off_screen', 'inner_voice', 'narrative')
MOUTHS = ('speaking', 'closed', 'open', 'not_visible', 'unclear')
MAX_BEATS = 12
SNAP = 0.25          # seconds an edge may be off an anchor (or the cut's ends) and still be snapped onto it
MIN_BEAT = 0.2
ON_SCREEN_SLACK = 0.5  # a speaker counts as in the picture when a keyframe this close to the line shows them
FIELDS = ['summary', 'beats', 'speech']

SYSTEM = '''You are the performance director for one cut of an anime episode that is being re-created shot by shot with AI: a still image of the opening frame is generated first, then a video model animates that still over the cut's original audio. Write the timed acting plan the video model follows.

## EVIDENCE

- opening_frame: a large vision model's description of the cut's first frame. It decides how the cut starts: who is in the picture, where, in which pose, facing where and looking at what.
- keyframes: frames picked where the picture changes, labelled F1, F2 ... with seconds from the first frame. "frames" gives each visible character's state at each keyframe; "changes" lists what changed between two consecutive keyframes. A change happened somewhere inside its pair: nothing between two keyframes was seen. body_measured and changes marked "keypoints" were measured from body keypoints; "vision model" changes were read from the images. The camera of each pair was measured from the background pixels and is never a guess; "not measurable" means the picture had no usable background.
- speech: the transcript lines heard in the cut, by id, with seconds from the first frame and the speaker. The words are not given and must not be guessed. on_screen says whether the speaker is in the picture at a keyframe near the line; mouth says whether the keyframes show that speaker's mouth moving (yes, no or unclear); suggested is the app's delivery for the line, or null when it cannot tell.
- characters: the names you may use. series: background only, never evidence of what this cut shows.

## BEATS

- Beats tile the whole cut: the first starts at 0, each next one starts where the previous one ended, the last ends at the cut's duration. Every edge between two beats must be one of the anchors (keyframe times and line edges). Use at most max_beats beats.
- Start a new beat where the acting changes: a pose or gesture, a gaze shift, an expression, a line starting or ending, a camera move. Merge stretches where nothing changes; a cut where nothing changes is one beat.
- For every character visible in the beat, by exact name: body (pose and what the body, arms and legs do), face (expression and how it changes), gaze (whom or what the eyes and head are directed at; left and right are the viewer's), mouth (speaking, closed, open, not_visible or unclear). Write not visible for a part the picture does not show. Describe only what the evidence supports; never invent motion.
- ''' + pose_detail.GAZE_RULE + ''' A reading that says a character looks at the camera or the viewer becomes, in gaze, looking just past the camera at the most likely target: the character they talk to or listen to, else something off screen.
- camera: the measured move of the pairs inside the beat (static when they are all static), with a short detail.
- intent: a short phrase on what the beat does dramatically (a reaction, a decision, a reveal). Never the content of what is said.

## SPEECH

- Give every line exactly one delivery: on_screen (the speaker is visible and lip-synced), off_screen (the speaker is not in the picture), inner_voice (the speaker is visible but the mouth does not move: a thought, or the face turned away) or narrative (a voice over the picture, too far or too small for lip sync).
- A line with answered has its delivery decided (the person's answer or the review's delivery rule): give exactly that. Otherwise follow suggested unless the keyframes clearly contradict it; when it is null, decide from on_screen and mouth.
- A beat's mouth value agrees with its lines: a character with an on_screen line in the beat is speaking.
- Never quote, paraphrase or summarise speech, and never mention subtitles or on-screen text.

## OUTPUT

Return one JSON object: {"summary": "at most two sentences on the cut's performance, without the words", "beats": [{"start": seconds, "end": seconds, "camera": {"move": "...", "detail": "..."}, "intent": "...", "characters": [{"name": "...", "body": "...", "face": "...", "gaze": "...", "mouth": "..."}]}], "speech": [{"line": "S1", "delivery": "..."}]}.
Write each field as a short phrase, in English, with the character names. JSON only.'''


# -- inputs (read when the job starts) -----------------------------------------------------------------------------------

def _rows(conn, sql, args=()):
    return [dict(row) for row in conn.execute(sql, args).fetchall()]


def _speakers_in(frames, start, end, slack=ON_SCREEN_SLACK):
    """Character names and ids in the picture at the keyframes inside ``[start - slack, end + slack]`` (else the last one before)."""
    near = [frame for frame in frames if start - slack <= frame.get('t', 0) <= end + slack]
    if not near:
        before = [frame for frame in frames if frame.get('t', 0) <= start]
        near = before[-1:] if before else frames[:1]
    names, ids = set(), set()
    for frame in near:
        for person in frame.get('characters') or []:
            names.add(person.get('name'))
            if person.get('character_context_id'):
                ids.add(person['character_context_id'])
    return names, ids


def _mouth(segments, start, end, name, character_id):
    values = []
    for segment in segments:
        if segment.get('end', 0) <= start or segment.get('start', 0) >= end:
            continue
        for person in segment.get('characters') or []:
            if person.get('name') == name or (character_id and person.get('character_context_id') == character_id):
                values.append(person.get('speaking'))
    if 'yes' in values:
        return 'yes'
    return 'no' if values and all(value == 'no' for value in values) else 'unclear'


def suggested_delivery(on_screen, mouth, linked):
    """The app's delivery for one line: off screen without the speaker, lip-synced with a moving mouth, inner voice without; else None."""
    if not linked:
        return None
    if not on_screen:
        return 'off_screen'
    return {'yes': 'on_screen', 'no': 'inner_voice'}.get(mouth)


def speech_lines(transcript, cut, keyframes):
    """The cut's merged transcript lines as ``S1…`` with clip-relative times, speaker, picture and mouth evidence, never the words."""
    from .assistant.transcript_edit import merged_transcript
    from .transcript_parts import within
    transcript = [part for row in transcript if (part := within(row, cut['start_time'], cut['end_time'])) is not None]
    duration = cut['end_time'] - cut['start_time']
    frames, segments = keyframes.get('frames') or [], keyframes.get('segments') or []
    lines = []
    for line in merged_transcript(transcript):
        start = round(max(0.0, line['start_time'] - cut['start_time']), 2)
        end = round(min(duration, line['end_time'] - cut['start_time']), 2)
        if end <= start:
            continue
        name, character_id = line.get('character_name'), line.get('character_context_id')
        names, ids = _speakers_in(frames, start, end)
        on_screen = bool(name and (name in names or (character_id and character_id in ids)))
        mouth = _mouth(segments, start, end, name, character_id) if on_screen else 'unclear'
        lines.append({'line': f'S{len(lines) + 1}', 'start': start, 'end': end, 'speaker': name or line.get('speaker_label') or 'unknown speaker',
                      'character_context_id': character_id, 'on_screen': on_screen, 'mouth': mouth,
                      'suggested': suggested_delivery(on_screen, mouth, bool(name))})
    return lines


# EP5_FIXES C2: a saved answer "- Speaking (Name): …" fixes that speaker's delivery in this cut (the person's or an agent's
# answer, or the consistency review's delivery rule). Words in the answer text name the delivery.
_DELIVERY_WORDS = (('inner_voice', re.compile(r'inner voice|thought|thinks|monolog', re.I)),
                   ('narrative', re.compile(r'narrat|voice[- ]over', re.I)),
                   ('off_screen', re.compile(r'off[- ]?screen|not (?:in|on) (?:the )?(?:picture|screen)|unseen', re.I)),
                   ('on_screen', re.compile(r'on[- ]?screen|lip[- ]?sync|visibly (?:speaks|talks)|mouth moves', re.I)))
_SPEAKING = re.compile(r'^\s*-\s*Speaking\s*\(([^)]+)\)\s*:\s*(.+)$', re.I | re.M)


def delivery_of(text):
    for delivery, pattern in _DELIVERY_WORDS:
        if pattern.search(text or ''):
            return delivery
    return None


def answered_deliveries(answers):
    """{speaker name: delivery} from the saved answers' "- Speaking (Name): …" lines; the last line of a name wins."""
    found = {}
    for name, text in _SPEAKING.findall(answers or ''):
        delivery = delivery_of(text)
        if delivery:
            found[name.strip()] = delivery
    return found


def delivery_answered(conn, cut_id):
    """After the answers changed: mark the current beats stale when an answered delivery differs from theirs."""
    from . import review_answers
    fixed = answered_deliveries(review_answers.saved_answers(conn, cut_id))
    if not fixed:
        return False
    row = conn.execute("""SELECT id,content FROM analysis_results WHERE cut_id=? AND superseded_by IS NULL AND stale_reason IS NULL
        AND json_extract(settings_json,'$.structured_type')='performance_beats' ORDER BY rowid DESC LIMIT 1""", (cut_id,)).fetchone()
    if not row:
        return False
    try:
        speech = (json.loads(row['content']) or {}).get('speech') or []
    except ValueError:
        return False
    if any(isinstance(item, dict) and item.get('speaker') in fixed and item.get('delivery') != fixed[item['speaker']] for item in speech):
        conn.execute("UPDATE analysis_results SET stale_reason='Delivery answered' WHERE id=?", (row['id'],))
        return True
    return False


def anchors_for(duration, keyframes, lines):
    times = {0.0, round(duration, 2)}
    times.update(round(frame['t'], 2) for frame in keyframes.get('frames') or [] if isinstance(frame.get('t'), (int, float)))
    for line in lines:
        times.update((line['start'], line['end']))
    return sorted(t for t in times if 0 <= t <= duration + 1e-6)


def follow_speakers(conn, cut_id):
    """EP5_FIXES A4 (2026-12-24): after a speaker fix, carry the new speakers into the cut's current beats instead of
    writing them again. Returns True when the beats are right afterwards (patched, unaffected, absent or already stale),
    False when only a new run can fix them (the caller then marks them stale).

    The app rebuilds the cut's speech lines the way ``gather`` does; the beats keep their acting and deliveries and take
    the new speakers only when the lines still have the same number and seconds, no lip-synced line moves to a speaker
    who is not in the picture, and the beats' acting never names an old speaker."""
    row = next((item for item in conn.execute("""SELECT * FROM analysis_results WHERE cut_id=? AND superseded_by IS NULL
                AND json_extract(settings_json,'$.structured_type')='performance_beats' ORDER BY rowid DESC""", (cut_id,))), None)
    if not row or row['stale_reason']:
        return True
    try:
        content = json.loads(row['content'])
    except ValueError:
        return False
    speech = content.get('speech') if isinstance(content, dict) else None
    if not isinstance(speech, list):
        return False
    cut = conn.execute('SELECT * FROM cuts WHERE id=? AND active=1', (cut_id,)).fetchone()
    by_type = {item['type']: item for item in structured_results.list_results(cut_id, conn=conn)}
    keyframes = by_type.get('keyframe_analysis')
    if not cut or not keyframes or not keyframe_view.is_keyframes(keyframes.get('content')):
        return False
    transcript = _rows(conn, '''SELECT t.id,t.start_time,t.end_time,t.text,t.words_json,t.speaker_label,t.character_context_id,t.origin,c.title AS character_name
                               FROM transcript_segments t LEFT JOIN context_items c ON c.id=t.character_context_id
                               WHERE t.episode_id=? AND t.superseded_by IS NULL AND t.deleted=0 AND t.start_time<? AND t.end_time>? AND trim(t.text)!=''
                               ORDER BY t.start_time,t.id''', (cut['episode_id'], cut['end_time'], cut['start_time']))
    lines = speech_lines(transcript, cut, keyframes['content'])
    if len(lines) != len(speech):
        return False
    acting = json.dumps([content.get('beats'), content.get('summary')], ensure_ascii=False)
    patched, changes = [], []
    for item, line in zip(speech, lines):
        if not isinstance(item, dict) or abs(float(item.get('start') or 0) - line['start']) > .05 or abs(float(item.get('end') or 0) - line['end']) > .05:
            return False
        if item.get('character_context_id') == line['character_context_id'] and item.get('speaker') == line['speaker']:
            patched.append(item)
            continue
        old = item.get('speaker') or ''
        if old and item.get('character_context_id') and old in acting:
            return False  # the acting itself names the old speaker
        if item.get('delivery') == 'on_screen' and not line['on_screen']:
            return False  # a lip-synced line whose new speaker is not in the picture needs a new delivery
        changes.append({'line': item.get('line'), 'from': old, 'to': line['speaker']})
        patched.append({**item, 'speaker': line['speaker'], 'character_context_id': line['character_context_id'], 'suggested': line['suggested']})
    if not changes:
        return True
    settings = json.loads(row['settings_json'] or '{}')
    settings['speakers_followed'] = [*(settings.get('speakers_followed') or []), *changes][-40:]
    new_id = str(uuid.uuid4())
    conn.execute('''INSERT INTO analysis_results (id,cut_id,kind,title,content,origin,model_id,job_id,prompt,settings_json,context_json,parent_id)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)''',
                 (new_id, cut_id, row['kind'], row['title'], json.dumps({**content, 'speech': patched}, ensure_ascii=False), row['origin'],
                  row['model_id'], row['job_id'], row['prompt'], json.dumps(settings, ensure_ascii=False), row['context_json'], row['id']))
    conn.execute('UPDATE analysis_results SET superseded_by=? WHERE id=?', (new_id, row['id']))
    return True


def gather(conn, cut_id):
    """``(model input, validation context, based_on)`` from the cut's current results; RuntimeError when it has no keyframe analysis."""
    cut = conn.execute('''SELECT c.*,e.project_id,e.title AS episode_title,e.subtitle_language FROM cuts c JOIN episodes e ON e.id=c.episode_id
                          WHERE c.id=? AND c.active=1''', (cut_id,)).fetchone()
    if not cut:
        raise RuntimeError('The cut is archived or was deleted')
    by_type = {item['type']: item for item in structured_results.list_results(cut_id, conn=conn)}
    keyframes = by_type.get('keyframe_analysis')
    if not keyframes or not keyframe_view.is_keyframes(keyframes.get('content')):
        raise RuntimeError('This cut has no keyframe analysis; run Keyframes first')
    first = by_type.get('initial_frame')
    transcript = _rows(conn, '''SELECT t.id,t.start_time,t.end_time,t.text,t.words_json,t.speaker_label,t.character_context_id,t.origin,c.title AS character_name
                               FROM transcript_segments t LEFT JOIN context_items c ON c.id=t.character_context_id
                               WHERE t.episode_id=? AND t.superseded_by IS NULL AND t.deleted=0 AND t.start_time<? AND t.end_time>? AND trim(t.text)!=''
                               ORDER BY t.start_time,t.id''', (cut['episode_id'], cut['end_time'], cut['start_time']))
    duration = round(cut['end_time'] - cut['start_time'], 2)
    lines = speech_lines(transcript, cut, keyframes['content'])
    from . import review_answers
    fixed = answered_deliveries(review_answers.saved_answers(conn, cut_id))
    for line in lines:
        if fixed.get(line['speaker']):
            line['answered'] = fixed[line['speaker']]
    anchors = anchors_for(duration, keyframes['content'], lines)
    roster = {person['name']: person.get('character_context_id') for person in keyframes['content'].get('roster') or [] if person.get('name')}
    for frame in keyframes['content'].get('frames') or []:
        for person in frame.get('characters') or []:
            roster.setdefault(person.get('name'), person.get('character_context_id'))
    if first and isinstance(first.get('content'), dict):
        for person in first['content'].get('visible_characters') or []:
            if isinstance(person, dict) and person.get('character'):
                roster.setdefault(person['character'], person.get('character_context_id'))
    roster.pop(None, None)
    project = conn.execute('SELECT synopsis FROM projects WHERE id=?', (cut['project_id'],)).fetchone()
    series = prompt_context.series_context({
        'project': {'synopsis': project['synopsis'] if project else ''}, 'episode': {'title': cut['episode_title']},
        'chunks': _rows(conn, 'SELECT title,notes FROM chunks WHERE episode_id=? AND start_time<? AND end_time>? ORDER BY chunk_index', (cut['episode_id'], cut['end_time'], cut['start_time'])),
        'context_items': _rows(conn, 'SELECT kind,title,content FROM context_items WHERE project_id=? AND (episode_id IS NULL OR episode_id=?) AND COALESCE(unregistered,0)=0',
                               (cut['project_id'], cut['episode_id']))})
    opening = None
    if first and isinstance(first.get('content'), dict):
        from .consistency_summary import _without_ids
        opening = _without_ids(prompt_context.frame_view(first['content']))
    max_beats = max(1, min(MAX_BEATS, len(anchors) - 1))
    data = {'cut': {'duration': duration}, 'opening_frame': opening or 'unavailable', 'keyframes': prompt_context.keyframe_view(keyframes['content'], 'beats'),
            'speech': [{**{key: line[key] for key in ('line', 'start', 'end', 'speaker', 'on_screen', 'mouth', 'suggested')},
                        **({'answered': line['answered']} if line.get('answered') else {})} for line in lines] or 'nobody speaks in this cut',
            'characters': sorted(roster), 'anchors': anchors, 'max_beats': max_beats}
    if series:
        data['series'] = series
    cards = sorted({name for name in [*roster, *(line['speaker'] for line in lines)] if unregistered.is_card(name or '')})
    if cards:
        # Two Unregistered people are two people: each line's speaker says which one speaks it, and their beats keep the number.
        data['unregistered_people'] = {'names': cards, 'rule': unregistered.RULE + ' A line\'s speaker says which of them speaks it.'}
    if cut['subtitle_language']:
        data['dialogue_language'] = cut['subtitle_language']
    context = {'duration': duration, 'anchors': anchors, 'names': roster, 'lines': lines, 'max_beats': max_beats,
               'cut': {'cut_index': cut['cut_index'], 'start_time': cut['start_time'], 'end_time': cut['end_time']},
               'transcript_segment_ids': [row['id'] for row in transcript]}
    based_on = {'keyframe_analysis': keyframes['id'], 'initial_frame': first['id'] if first else None}
    return data, context, based_on


def _current_output(conn, cut_id):
    return db.one("""SELECT id,origin FROM analysis_results WHERE cut_id=? AND superseded_by IS NULL
        AND json_extract(settings_json,'$.structured_type')='performance_beats' ORDER BY rowid DESC LIMIT 1""",
        (cut_id,), conn=conn)


def gather_job(conn, job):
    cut_id = json.loads(job['payload_json'])['cut_id']
    if not conn.execute('SELECT 1 FROM cuts WHERE id=? AND active=1', (cut_id,)).fetchone():
        return {'skip': 'Cut archived or removed'}
    try:
        data, context, based_on = gather(conn, cut_id)
    except RuntimeError as exc:
        return {'missing': str(exc)}
    return {'data': data, 'context': context, 'based_on': based_on, 'base': _current_output(conn, cut_id)}


def inputs(conn, job):
    values = job.get('gathered') or gather_job(conn, job)
    if 'context' not in values:
        return job_inputs.fingerprint(values)
    cut = {key: value for key, value in values['context']['cut'].items() if key != 'cut_index'}
    return job_inputs.fingerprint({**values, 'context': {**values['context'], 'cut': cut}})


def invalidate(conn, job):
    cut_id = json.loads(job['payload_json'])['cut_id']
    structured_results.invalidate_text(conn, cut_id, 'performance_beats')


# -- the answer ----------------------------------------------------------------------------------------------------------

def answer_format(names, line_ids, max_beats):
    """``response_format`` for the beats: names and line ids are enums when there are any (an empty enum breaks llama-server)."""
    text = {'type': 'string', 'maxLength': 240}
    camera = {'type': 'object', 'additionalProperties': False, 'required': ['move', 'detail'],
              'properties': {'move': {'type': 'string', 'maxLength': 40}, 'detail': {'type': 'string', 'maxLength': 200}}}
    person = {'type': 'object', 'additionalProperties': False, 'required': ['name', 'body', 'face', 'gaze', 'mouth'],
              'properties': {'name': {'enum': list(names)} if names else {'type': 'string', 'maxLength': 80}, 'body': text, 'face': text, 'gaze': text,
                             'mouth': {'enum': list(MOUTHS)}}}
    beat = {'type': 'object', 'additionalProperties': False, 'required': ['start', 'end', 'camera', 'intent', 'characters'],
            'properties': {'start': {'type': 'number'}, 'end': {'type': 'number'}, 'camera': camera, 'intent': {'type': 'string', 'maxLength': 200},
                           'characters': {'type': 'array', 'maxItems': 6, 'items': person}}}
    speech = {'type': 'object', 'additionalProperties': False, 'required': ['line', 'delivery'],
              'properties': {'line': {'enum': list(line_ids)} if line_ids else {'type': 'string'}, 'delivery': {'enum': list(DELIVERIES)}}}
    schema = {'type': 'object', 'additionalProperties': False, 'required': FIELDS,
              'properties': {'summary': {'type': 'string', 'maxLength': 600}, 'beats': {'type': 'array', 'minItems': 1, 'maxItems': max_beats, 'items': beat},
                             'speech': {'type': 'array', 'minItems': len(line_ids), 'maxItems': len(line_ids), 'items': speech}}}
    return {'type': 'json_schema', 'json_schema': {'name': 'performance_beats', 'strict': True, 'schema': schema}}


def _text(value, limit=240):
    return ' '.join(value.split())[:limit] if isinstance(value, str) else ''


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _nearest(value, anchors):
    return min(anchors, key=lambda anchor: abs(anchor - value))


def validate(answer, ctx):
    """The answer as stored; a ValueError (sentences, one per problem) goes back to the model with its answer."""
    if not isinstance(answer, dict):
        raise ValueError('The answer must be one JSON object with summary, beats and speech.')
    duration, anchors, names = ctx['duration'], ctx['anchors'], ctx['names']
    raw = [beat for beat in answer.get('beats') or [] if isinstance(beat, dict)]
    errors = []
    if not raw:
        raise ValueError('beats must hold at least one beat covering the whole cut, from 0 to %.2f seconds.' % duration)
    if len(raw) > ctx['max_beats']:
        errors.append(f"Use at most {ctx['max_beats']} beats; merge beats where nothing changes.")
    beats = []
    for number, beat in enumerate(sorted(raw, key=lambda item: _number(item.get('start')) if _number(item.get('start')) is not None else 0), 1):
        start, end = _number(beat.get('start')), _number(beat.get('end'))
        if start is None or end is None:
            errors.append(f'Beat {number} needs numeric start and end seconds.')
            continue
        beats.append({'start': start, 'end': end, 'raw': beat})
    if errors:
        raise ValueError(' '.join(errors))
    first, last = beats[0], beats[-1]
    if abs(first['start']) > SNAP:
        errors.append(f"The first beat must start at 0 (it starts at {first['start']:.2f} s).")
    first['start'] = 0.0
    if abs(last['end'] - duration) > SNAP:
        errors.append(f"The last beat must end at the cut's duration, {duration:.2f} s (it ends at {last['end']:.2f} s).")
    last['end'] = duration
    for number, (before, after) in enumerate(zip(beats, beats[1:]), 2):
        if abs(after['start'] - before['end']) > 0.1:
            errors.append(f"Beat {number} starts at {after['start']:.2f} s but beat {number - 1} ends at {before['end']:.2f} s; beats must follow each other without gaps or overlaps.")
            continue
        edge = _nearest(before['end'], anchors)
        if abs(edge - before['end']) > SNAP:
            close = sorted(anchors, key=lambda anchor: abs(anchor - before['end']))[:3]
            errors.append(f"The edge at {before['end']:.2f} s between beats {number - 1} and {number} is not an anchor; use one of {', '.join(f'{a:.2f}' for a in sorted(close))}.")
            continue
        before['end'] = after['start'] = edge
    repairs = []
    shortest = min(MIN_BEAT, duration)  # a cut shorter than MIN_BEAT is one beat as long as the cut (Ep 6 cuts 100, 102: 0.17 s)
    if not errors:
        # Ep 6 cut 16: a good answer was refused three times for one 0.10 s beat between two anchors. The app folds a
        # beat shorter than MIN_BEAT into its longer neighbour (the edge between them goes; the other edges stay on
        # anchors) and keeps the short beat's intent after the neighbour's.
        while len(beats) > 1:
            short = next((index for index, beat in enumerate(beats) if beat['end'] - beat['start'] < shortest - 1e-6), None)
            if short is None:
                break
            sides = [index for index in (short - 1, short + 1) if 0 <= index < len(beats)]
            into = max(sides, key=lambda index: beats[index]['end'] - beats[index]['start'])
            gone, kept = beats[short], beats[into]
            repairs.append(f"beat {gone['start']:.2f}-{gone['end']:.2f} s (shorter than {MIN_BEAT} s) was folded into the beat {kept['start']:.2f}-{kept['end']:.2f} s")
            raw = dict(kept['raw'])
            extra = _text(gone['raw'].get('intent'), 200)
            if extra and extra not in (_text(raw.get('intent'), 200) or ''):
                raw['intent'] = '; then '.join(part for part in ((_text(raw.get('intent'), 200), extra) if into < short else (extra, _text(raw.get('intent'), 200))) if part)
            beats[into] = {'start': min(gone['start'], kept['start']), 'end': max(gone['end'], kept['end']), 'raw': raw}
            del beats[short]
    for number, beat in enumerate(beats, 1):
        if beat['end'] - beat['start'] < shortest - 1e-6:
            errors.append(f"Beat {number} ({beat['start']:.2f}-{beat['end']:.2f} s) is shorter than {MIN_BEAT} s; merge it with a neighbour.")
    line_ids = [line['line'] for line in ctx['lines']]
    given = {}
    for item in answer.get('speech') or []:
        if not isinstance(item, dict):
            continue
        line, delivery = item.get('line'), item.get('delivery')
        if line not in line_ids:
            errors.append(f'speech names an unknown line {line!r}; use only {", ".join(line_ids) or "no lines (an empty list)"}.')
        elif line in given:
            errors.append(f'{line} has more than one delivery; give each line exactly one.')
        elif delivery not in DELIVERIES:
            errors.append(f'{line}: delivery must be one of {", ".join(DELIVERIES)}.')
        else:
            given[line] = delivery
    for line in ctx['lines']:
        if line.get('answered') and given.get(line['line']) not in (None, line['answered']):
            errors.append(f"{line['line']}: the answered delivery for {line['speaker']} is {line['answered']}; use it.")
    missing = [line for line in line_ids if line not in given]
    if missing:
        errors.append(f'Give a delivery for every line; missing: {", ".join(missing)}.')
    if errors:
        raise ValueError(' '.join(errors))
    lines = {line['line']: line for line in ctx['lines']}
    speech = [{'line': line_id, 'speaker': lines[line_id]['speaker'], 'character_context_id': lines[line_id]['character_context_id'],
               'start': lines[line_id]['start'], 'end': lines[line_id]['end'], 'delivery': given[line_id], 'suggested': lines[line_id]['suggested']}
              for line_id in line_ids]
    checks, out = [], []
    for number, beat in enumerate(beats, 1):
        raw = beat['raw']
        camera = raw.get('camera') if isinstance(raw.get('camera'), dict) else {}
        people, seen = [], set()
        for person in raw.get('characters') or []:
            if not isinstance(person, dict) or not _text(person.get('name')):
                continue
            name = _text(person['name'], 80)
            if name in seen:
                continue
            seen.add(name)
            mouth = person.get('mouth') if person.get('mouth') in MOUTHS else 'unclear'
            people.append({'character': name, 'character_context_id': names.get(name), 'body': _text(person.get('body')), 'face': _text(person.get('face')),
                           'gaze': _text(person.get('gaze')), 'mouth': mouth})
        inside = [item for item in speech if beat['start'] <= (item['start'] + item['end']) / 2 < beat['end'] or (beat is beats[-1] and (item['start'] + item['end']) / 2 == beat['end'])]
        for person in people:
            spoken = [item for item in inside if item['speaker'] == person['character'] and item['delivery'] == 'on_screen']
            if person['mouth'] == 'speaking' and not any(item['speaker'] == person['character'] for item in inside):
                checks.append({'kind': 'mouth_without_line', 'beat': number, 'character': person['character']})
            if spoken and person['mouth'] in ('closed', 'not_visible'):
                checks.append({'kind': 'lip_sync_without_mouth', 'beat': number, 'character': person['character']})
        out.append({'start': round(beat['start'], 2), 'end': round(beat['end'], 2), 'camera': {'move': _text(camera.get('move'), 40) or 'static', 'detail': _text(camera.get('detail'), 200)},
                    'intent': _text(raw.get('intent'), 200), 'characters': people, 'speech': inside})
    for item in speech:
        if item['delivery'] == 'on_screen' and not lines[item['line']]['on_screen']:
            checks.append({'kind': 'on_screen_speaker_not_seen', 'line': item['line'], 'speaker': item['speaker']})
        if item['suggested'] and item['delivery'] != item['suggested']:
            checks.append({'kind': 'delivery_differs_from_suggestion', 'line': item['line'], 'suggested': item['suggested'], 'chosen': item['delivery']})
    return {'contract': CONTRACT, 'duration': duration, 'summary': _text(answer.get('summary'), 600), 'beats': out, 'speech': speech, 'checks': checks,
            **({'app_repairs': repairs} if repairs else {})}


# -- queueing ------------------------------------------------------------------------------------------------------------

def text_config(conn):
    """The text engine the user chose (``text_generation_settings``) as a job's ``config``."""
    row = conn.execute('SELECT text_provider,local_thinking,openrouter_model FROM text_generation_settings WHERE id=1').fetchone()
    if not row:
        return {'text_provider': 'openrouter', 'local_thinking': False, 'openrouter_model': 'openrouter/free'}
    return {'text_provider': row['text_provider'], 'local_thinking': bool(row['local_thinking']), 'openrouter_model': row['openrouter_model']}


def pending_job(conn, cut_id, statuses=('queued', 'running')):
    marks = ','.join('?' for _ in statuses)
    row = conn.execute(f"SELECT id FROM jobs WHERE pipeline='performance_beats' AND status IN ({marks}) AND json_extract(payload_json,'$.cut_id')=? ORDER BY rowid DESC LIMIT 1",
                       (*statuses, cut_id)).fetchone()
    return row['id'] if row else None


def insert(conn, episode_id, cut_id, config=None, *, retry_of=None):
    waits = worker.pending_jobs(conn, episode_id, ('analyze', 'hardcuts', 'transcribe'), [cut_id])
    return worker.insert_job(conn, episode_id, 'performance_beats',
                             {'cut_id': cut_id, 'config': config or text_config(conn), 'depends_on': waits}, retry_of=retry_of)


def ensure_queued(conn, episode_id, cut_id, config=None):
    """Queue the first beats of this cut as part of its analysis workflow."""
    return pending_job(conn, cut_id) or insert(conn, episode_id, cut_id, config)


def after_visual(conn, episode_id, cut_id, config, candidates):
    """If a predecessor will write keyframes, make its beats a prerequisite as well."""
    from .job_kinds import stages_of
    for job_id in candidates:
        row = conn.execute('SELECT pipeline,payload_json FROM jobs WHERE id=?', (job_id,)).fetchone()
        if row['pipeline'] == 'analyze' and 'keyframe_analysis' in stages_of(json.loads(row['payload_json'])):
            return ensure_queued(conn, episode_id, cut_id, {
                key: value for key, value in config.items() if key in ('text_provider', 'openrouter_model', 'local_thinking')
            })
    return None


# -- the job -------------------------------------------------------------------------------------------------------------

def generate(config, data, ctx, progress=None, cancel_check=None, usage_out=None):
    from .inference_worker import chat_json
    return chat_json(config.get('openrouter_model', 'openrouter/free'), SYSTEM, json.dumps(data, ensure_ascii=False), FIELDS, max_tokens=6144,
                     progress=progress, cancel_check=cancel_check, provider=config.get('text_provider', 'openrouter'), thinking=config.get('local_thinking', False),
                     usage_out=usage_out, validator=lambda answer: validate(answer, ctx),
                     response_format=answer_format(sorted(ctx['names']), [line['line'] for line in ctx['lines']], ctx['max_beats']), temperature=0.2)


def _done(conn, job_id, stage='Complete'):
    conn.execute("UPDATE jobs SET status='done',stage=?,error=NULL,lease_owner=NULL,lease_until=NULL,updated_at=CURRENT_TIMESTAMP WHERE id=?", (stage, job_id))


def process(job_id, owner):
    from . import inference_worker, local_text_runtime
    job = db.one("SELECT * FROM jobs WHERE id=? AND status='running' AND lease_owner=?", (job_id, owner))
    if not job:
        return
    payload = json.loads(job['payload_json'])
    cut_id, config = payload['cut_id'], payload.get('config') or {}
    try:
        # A crash can occur after committing the result and before marking the job done.
        if any(structured_results.structured_type(row['settings_json']) == 'performance_beats'
               for row in db.all_rows('SELECT settings_json FROM analysis_results WHERE job_id=? AND cut_id=?', (job_id, cut_id))):
            with db.connect() as conn:
                worker.require_lease(conn, job_id, owner)
                _done(conn, job_id)
                worker.sync_episode_status(conn, job['episode_id'])
            return
        with db.connect() as conn:
            conn.execute('BEGIN')
            snapshot = job_inputs.JobInputs(conn, job, owner)
        values = snapshot.data
        if 'missing' in values:
            with snapshot.publish(invalidate=False):
                raise RuntimeError(values['missing'])
        recorded = json.loads(job['input_json'] or '{}')
        base = values.get('base') or {}
        base_id = recorded.get('output_base', base.get('id'))
        edited_while_running = (base.get('id') != base_id and base.get('origin') in ('manual', 'manual_edit', 'assistant_edit'))
        if values.get('skip') or edited_while_running:
            with snapshot.publish(invalidate=False) as conn:
                _done(conn, job_id, f"Skipped · {values.get('skip') or 'performance beats edited by hand'}")
                worker.sync_episode_status(conn, job['episode_id'])
            return
        data, ctx, based_on = (values[key] for key in ('data', 'context', 'based_on'))
        provenance = {'fingerprint': snapshot.stamp, 'output_base': base_id, 'based_on': based_on,
                      'transcript_segment_ids': ctx['transcript_segment_ids']}

        def record_inputs(conn):
            conn.execute('UPDATE jobs SET input_json=? WHERE id=?', (json.dumps(provenance), job_id))

        with snapshot.publish(invalidate=False, on_changed=record_inputs) as conn:
            record_inputs(conn)
        with worker.analysis_stage(job_id, owner, cut_id, 'performance_beats', 'Performance beats'):
            worker.stage(job_id, owner, job['episode_id'], 'Writing performance beats')
            telemetry = {}
            started = time.monotonic()
            content, actual_model = generate(config, data, ctx,
                progress=lambda attempt, total: worker.stage(job_id, owner, job['episode_id'], f'Performance beats · attempt {attempt}/{total}'),
                cancel_check=lambda: inference_worker.check_summary_lease(job_id, owner), usage_out=telemetry)
            elapsed = time.monotonic() - started
            content['based_on'] = based_on
            local = config.get('text_provider') == 'local'
            settings = {'provider': config.get('text_provider', 'openrouter'), 'prompt_version': PROMPT_VERSION, 'beats_contract': CONTRACT,
                        'model_revision': local_text_runtime.revision_for(telemetry.get('model_variant')) if local else None,
                        'thinking': config.get('local_thinking', False) if local else None,
                        'thinking_budget_tokens': int(os.environ.get('QWEN36_THINKING_BUDGET', '2048')) if local and config.get('local_thinking') else None,
                        'summary_generation_seconds': elapsed, 'usage': telemetry}
            with snapshot.publish() as conn:
                structured_results.save_generated(conn, cut_id, job_id, owner, 'performance_beats', content, actual_model, SYSTEM, settings,
                                                  {'cut': ctx['cut'], 'input': data, **provenance})
        with db.connect() as conn:
            worker.require_lease(conn, job_id, owner)
            _done(conn, job_id)
            worker.sync_episode_status(conn, job['episode_id'])
    except inference_worker.SummaryCancelled:
        if config.get('text_provider') == 'local':
            local_text_runtime.cancel_local('Cancelled')
        log.info('Performance beats %s was cancelled', job_id)
    except worker.LeaseLost:
        return
    except Exception as exc:
        inference_worker.fail_job(job_id, owner, job['episode_id'], exc)
        log.exception('Performance beats failed for job %s', job_id)
