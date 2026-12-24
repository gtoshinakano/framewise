"""The person's manual work as batches for the review agent (docs/review-agent.md, *Batches*; 2026-12-19).

One cut at a time took the agent 10 to 20 tool turns per cut (one packet, a look, a detector, an apply), and a turn of a
remote model costs 30 to 90 s: 286 cuts of Aishiteruze Episode 4 would have taken days. Here the work of a cut range is
one ordered **worklist** of stages, and each stage hands out **batches**: up to a dozen decisions of one kind across many
cuts, each with its evidence in a few lines and one picture sheet the agent's model sees directly (a box beside the
person's own pictures of its candidates; a cut's frames). The agent answers a batch in one call (the MCP server's
``framewise_decide`` turns the answers into the surfaces' ordinary actions, so every guard and undo still applies).

Stages, in the order the work must be done (each needs the one before; ``worklist`` names the first with work):

1. ``prepare``: app steps that must exist before anyone can check a cut (first-frame detection, keyframe selection and
   Target frames, current for the cut's boundaries). The agent queues them (``framewise_run``) and waits.
2. ``names``: first-frame boxes nobody settled: unnamed boxes and names recognition gave that nobody confirmed
   (the person's "validate characters"). Per box: keep, name, remove (a background person), Unregistered.
3. ``empty``: cuts whose first frame has no box: mark *No characters* when nobody identifiable is on any frame.
4. ``targets``: Target frames with flagged frames or unnamed colours (the person's "check characters from keyframes and
   approve"). Per cut: frames fine (reviewed), name a colour, ignore a background colour, merge, or fix by hand.
5. ``lines``: automatic transcript lines to fix (not in the spoken language, fragments, very long) and voice no line
   covers (a missed line). Per cut, after hearing it.
6. ``speakers``: lines without a speaker. Per line: a character, an Unregistered card, or leave.

``done`` when every stage is empty for the range: the cuts are ready for the first-frame and keyframe analysis, the
performance beats and the consistency review. API process only: reload ``video-analyzer``.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from . import character_decisions, cut_readiness, review_agent as ra, review_agent_cuts, review_agent_lines, second_ear

STAGES = ('prepare', 'names', 'empty', 'targets', 'lines', 'speakers')
BATCH = {'names': 8, 'empty': 6, 'targets': 3, 'lines': 4, 'speakers': 16}
STAGE_HELP = {
    'prepare': ('App steps first: queue them with framewise_run on the cuts listed (missing or stale; target_frames_again: redo=true, '
                'the first frame shows people the Target frames have no colour for), then work the other stages while they run.'),
    'names': 'First-frame boxes nobody settled. framewise_batch("names"), look at the sheet, then framewise_decide.',
    'empty': 'Cuts with no first-frame box: decide whether anyone identifiable is on any frame.',
    'targets': 'Target frames with flagged frames or unnamed colours.',
    'lines': 'Automatic lines to fix and voice no line covers (missed lines); the batch hears each cut first.',
    'speakers': 'Lines without a speaker.',
}


# --- what is left --------------------------------------------------------------------------------------------------------

def _work_rows(conn, episode_id, numbers):
    rows = review_agent_cuts.table(conn, episode_id, numbers)['cuts']
    return [row for row in rows if not row.get('analysis_off') and not row.get('sequence')]


def _prepare_steps(row):
    steps = []
    boxes = row.get('boxes') or {}
    if boxes.get('state') in ('missing', 'stale', 'incomplete'):
        steps.append('boxes')
    if row.get('no_characters'):
        return steps
    if (row.get('keyframes') or {}).get('state') in ('missing', 'stale'):
        steps.append('keyframes')
    if (row.get('target_frames') or {}).get('state') in ('missing', 'stale'):
        steps.append('target_frames')
    elif row.get('targets_behind'):
        steps.append('target_frames_again')
    return steps


def targets_behind(conn, row):
    """The first frame shows more people than the Target frames have colours (a box added or split on the first frame after
    the Target frames were detected; Episode 4 cut 5: the boy added beside Kippei had no colour, so his motion was never
    tracked). Detect again follows the first frame and keeps the person's Target edits as anchors."""
    if (row.get('target_frames') or {}).get('state') != 'current' or (row.get('boxes') or {}).get('state') != 'done':
        return False
    return _behind(conn, row['cut_id'])


def _behind(conn, cut_id, packet=None):
    """The Target frames' F1 (the opening as it was when they were detected) has another number of people than the first
    frame now: boxes were added, split or removed there since (cut 6: two duplicate boxes removed, their colours stayed)."""
    packet = packet or ra.targets_packet(conn, cut_id)
    first = next((frame for frame in packet.get('frames') or [] if frame['frame'] == 'F1'), None)
    if first is None:
        return False
    ignored = {c['colour'] for c in packet.get('colours') or [] if c.get('ignored')}
    # a first-frame box whose colour is ignored (a background shopper, Ep6 cut 47) is left out on both sides
    hidden = {row[0] for row in conn.execute('SELECT first_detection_id FROM target_slots WHERE run_id=? AND ignored=1 '
                                             'AND first_detection_id IS NOT NULL', (packet.get('run_id'),))}
    boxes = len([box for box in ra.first_frame(conn, cut_id)[2] if box.get('id') not in hidden])
    return len([box for box in first['boxes'] if box['colour'] not in ignored]) != boxes


def stage_of(row):
    """The stages that still have work on this cut (``prepare`` first)."""
    found = []
    if _prepare_steps(row):
        found.append('prepare')
    boxes = row.get('boxes') or {}
    if boxes.get('state') == 'done' and (boxes.get('unnamed') or boxes.get('auto')):
        found.append('names')
    if boxes.get('state') == 'done' and not boxes.get('count') and not row.get('no_characters'):
        found.append('empty')
    targets = row.get('target_frames') or {}
    if targets.get('state') == 'current' and not row.get('targets_behind') and (targets.get('review') or targets.get('unnamed')):
        found.append('targets')
    if row.get('lines_to_fix') or row.get('voice_without_line'):
        found.append('lines')
    if row.get('voices_open'):
        found.append('speakers')
    return found


# Inbox question kind -> the stage that settles it (EP5_FIXES B1: one worklist for the inbox, the gates and the agent).
INBOX_STAGES = {'target_frame': 'targets', 'box_label': 'names', 'new_person': 'names', 'voice': 'speakers'}


def inbox_cuts(conn, episode_id, rows):
    """{stage: {cut number}} of the open inbox questions on these cuts (``cut_readiness.inbox``): they hold the cuts, so the
    agent's stages show them too, and settling the item through the agent closes the question (``agent_log.settle``)."""
    wanted = {row['cut_id'] for row in rows}
    cuts = [cut for cut in ra.active_cuts(conn, episode_id) if cut['id'] in wanted]
    number = {row['cut_id']: row['cut'] for row in rows}
    found = defaultdict(set)
    for cut_id, kinds in cut_readiness.inbox(conn, episode_id, cuts).items():
        for kind in kinds:
            if kind in INBOX_STAGES and cut_id in number:
                found[INBOX_STAGES[kind]].add(number[cut_id])
    return found


def open_target_questions(conn, episode_id):
    """{cut id: [open target_frame question evidence]} (Prepare's character resolver asks them; the agent settles them)."""
    from . import agent_log
    found = defaultdict(list)
    for item in agent_log.escalations(conn, episode_id, 'open', kind='target_frame', limit=5000):
        if character_decisions.target_settled(conn, item['evidence'] or {}):
            continue
        for cut_id in item['cut_ids']:
            found[cut_id].append(item['evidence'] or {})
    return found


def worklist(conn, episode_id, numbers=None, *, skipped=()):
    """Every stage with the cuts it still has, in order, and ``next``: the first stage with work. ``skipped`` holds item
    keys the agent chose to leave this session (they are counted, never handed out again)."""
    rows = _work_rows(conn, episode_id, numbers)
    stages = {stage: [] for stage in STAGES}
    prepare = defaultdict(list)
    running = []
    for row in rows:
        row['targets_behind'] = targets_behind(conn, row)
        if row.get('jobs'):
            running.append(row['cut'])
        for stage in stage_of(row):
            stages[stage].append(row['cut'])
        for step in _prepare_steps(row):
            prepare[step].append(row['cut'])
    for stage, found in inbox_cuts(conn, episode_id, rows).items():
        stages[stage] = sorted(set(stages[stage]) | found)
    own = {item['cut'] for item in items(conn, episode_id, 'speakers', [row['cut'] for row in rows], skipped=skipped) if item.get('check')}
    stages['speakers'] = sorted(set(stages['speakers']) | own)
    counts = {}
    for stage in ('names', 'targets', 'speakers', 'lines', 'empty'):
        counts[stage] = len(items(conn, episode_id, stage, [c for c in stages[stage]], skipped=skipped)) if stages[stage] else 0
    report = {'cuts': len(rows), 'stages': []}
    for stage in STAGES:
        cuts = stages[stage]
        entry = {'stage': stage, 'cuts': review_agent_cuts.ranges(cuts), 'cut_count': len(cuts)}
        if stage == 'prepare':
            entry['steps'] = {step: review_agent_cuts.ranges(found) for step, found in prepare.items()}
        else:
            entry['items'] = counts.get(stage, 0)
        entry['how'] = STAGE_HELP[stage]
        report['stages'].append(entry)
    pending = [entry for entry in report['stages'] if entry['cut_count'] and (entry['stage'] == 'prepare' or entry.get('items'))]
    if running:
        report['jobs_running_on'] = review_agent_cuts.ranges(running)
    report['next'] = pending[0]['stage'] if pending else 'done'
    if report['next'] == 'done':
        report['done'] = ('Every manual step is settled on these cuts: they are ready for the first-frame and keyframe analysis, the '
                          'performance beats and the consistency review (framewise_run step "visual", then "beats").')
    # Later stages can be worked while ``prepare`` jobs run on other cuts.
    report['also_ready'] = [entry['stage'] for entry in pending[1:]]
    return report


# --- items ---------------------------------------------------------------------------------------------------------------

def _cuts(conn, episode_id, numbers):
    project_id = ra.episode_row(conn, episode_id)['project_id']
    wanted = set(numbers) if numbers is not None else None
    return [dict(cut, episode_id=episode_id, project_id=project_id) for cut in ra.active_cuts(conn, episode_id)
            if (wanted is None or cut['cut_index'] + 1 in wanted) and cut['analysis_enabled']]


def items(conn, episode_id, stage, numbers=None, *, skipped=(), limit=None):
    """The open decisions of one stage, in cut order: ``[{key, cut, ...evidence}]``."""
    cuts = _cuts(conn, episode_id, numbers)
    in_sequence = {index for first, last, _id, _title in ra.sequence_ranges(conn, episode_id) for index in range(first, last + 1)}
    cuts = [cut for cut in cuts if cut['cut_index'] not in in_sequence]
    builder = {'names': _name_items, 'empty': _empty_items, 'targets': _target_items, 'lines': _line_items, 'speakers': _speaker_items}[stage]
    found = []
    skipped = set(skipped or ())
    for item in builder(conn, episode_id, cuts):
        if item['key'] in skipped:
            continue
        found.append(item)
        if limit and len(found) >= limit:
            break
    return found


def _name_items(conn, episode_id, cuts):
    episode = ra.episode_row(conn, episode_id)
    names = ra.names_by_id(conn, episode['project_id'])
    for cut in cuts:
        if cut['no_characters']:
            continue
        data, frame, boxes = ra.first_frame(conn, cut['id'])
        if not data or data.get('stale'):
            continue
        size = (frame or {}).get('image_size') or [1280, 720]
        around = None
        for number, box in enumerate(boxes, 1):
            label = box.get('label_source')
            if label in ('manual', 'left'):
                continue
            unnamed = not box.get('character_context_id')
            if not unnamed and label != 'auto':
                continue
            if around is None:
                around = ra.people_around(conn, cut)
            item = {'key': f"{cut['id']}:{box['id']}", 'cut': cut['cut_index'] + 1, 'box': f'B{number}', 'kind': 'unnamed' if unnamed else 'unconfirmed',
                    'now': box.get('character_name'), 'xyxy': [round(v) for v in box['box']], 'image_size': size, **ra._box_size(box['box'], size),
                    'others_in_frame': [f"B{n}={b.get('character_name') or '?'}" for n, b in enumerate(boxes, 1) if b['id'] != box['id']]}
            candidates = [{'character': entry.get('character_name') or names.get(entry.get('character_id'), '?'), 'score': ra._round(entry.get('score'), 2)}
                          for entry in (box.get('candidates') or []) if isinstance(entry, dict) and entry.get('character_id')][:3]
            if candidates:
                item['candidates'] = candidates
            overlap = _overlaps(box, boxes)
            if overlap:
                item['overlaps'] = overlap
            if around:
                item['around'] = around
            yield item


def _overlaps(box, boxes):
    """The other boxes of the frame this one covers or sits in: ``["inside B2 (85%)", "covers B3 (60%)"]``. Two boxes
    mostly over one area are often one person boxed twice (or a box over two people)."""
    found = []
    a = box['box']
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    for number, other in enumerate(boxes, 1):
        if other['id'] == box['id']:
            continue
        b = other['box']
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        if w <= 0 or h <= 0:
            continue
        inter = w * h
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        if inter / area_a >= 0.5:
            found.append(f'inside B{number} ({round(100 * inter / area_a)}%)')
        elif inter / area_b >= 0.5:
            found.append(f'covers B{number} ({round(100 * inter / area_b)}%)')
    return found


def _empty_items(conn, episode_id, cuts):
    for cut in cuts:
        if cut['no_characters']:
            continue
        data, frame, boxes = ra.first_frame(conn, cut['id'])
        if not data or data.get('stale') or boxes:
            continue
        later = ra.later_people(conn, cut['id'])
        if later and ra.empty_checked(conn, cut['id']):
            continue  # the first frame is right empty; the Target frames name who comes in
        yield {'key': cut['id'], 'cut': cut['cut_index'] + 1, 'seconds': ra._round(cut['end_time'] - cut['start_time']),
               'people_on_target_frames': later or 'none', 'around': ra.people_around(conn, cut)}


def _target_items(conn, episode_id, cuts):
    from . import target_characters
    questions = open_target_questions(conn, episode_id)
    for cut in cuts:
        if cut['no_characters']:
            continue
        state = target_characters.state(cut['id'], conn) or {}
        run = state.get('run') or {}
        if not run or run.get('stale'):
            continue
        packet = ra.targets_packet(conn, cut['id'])
        if _behind(conn, cut['id'], packet):
            continue  # waits for Detect again (prepare: target_frames_again)
        flagged = list(packet.get('flagged') or [])
        unnamed = packet.get('unnamed_colours') or []
        labels = {frame['ordinal']: frame['frame'] for frame in packet.get('frames') or [] if frame.get('ordinal') is not None}
        for question in questions.get(cut['id']) or []:
            for frame in question.get('frames') or []:
                label = labels.get(frame.get('ordinal')) or frame.get('frame')
                if label and label not in flagged and label != 'F1':
                    flagged.append(label)
        if not flagged and not unnamed:
            continue
        frames = [{'frame': frame['frame'], 'flags': frame['flags'],
                   'boxes': {box['colour']: [round(v) for v in box['xyxy']] for box in frame['boxes']},
                   **({'candidates': [{'candidate': c['candidate'], 'xyxy': [round(v) for v in c['xyxy']], 'suggested_colour': c.get('suggested_colour')}
                                      for c in frame['candidates']]} if frame.get('candidates') else {}),
                   **({'keyframe_states': frame['keyframe_states']} if frame.get('keyframe_states') else {})}
                  for frame in packet.get('frames') or [] if frame['frame'] in flagged or frame['frame'] == 'F1']
        item = {'key': cut['id'], 'cut': cut['cut_index'] + 1, 'frames_total': packet.get('frames_total'),
                'colours': [{'colour': c['colour'], 'character': c['character'], **({'ignored': True} if c['ignored'] else {}),
                             **({'set_by_person': True} if c.get('set_by_person') else {})} for c in packet.get('colours') or []],
                'flagged': flagged, 'unnamed_colours': unnamed, 'frames': frames}
        if questions.get(cut['id']):
            item['inbox_question'] = 'Prepare asked about these frames; marking them right (frames_ok) or fixing them closes the question'
        if packet.get('same_person_on_two_colours'):
            item['same_person_on_two_colours'] = packet['same_person_on_two_colours']
        suspects = target_suspects(packet.get('frames') or [])
        if suspects:
            item['suspects'] = suspects
        first = [f"B{n}={b.get('character_name') or '?'}" for n, b in enumerate(ra.first_frame(conn, cut['id'])[2], 1)]
        item['first_frame_boxes'] = first
        yield item


def target_suspects(frames):
    """What the tracker likely got wrong between two frames (Episode 4 cut 54: the girl of colour 2 came back as colour 3,
    and colour 3 then jumped onto a person in the foreground; the agent marked those frames right).
    ``continues``: a colour gone on Fk while a new colour appears where it was; ``jump``: a colour's box grows or shrinks
    more than 3x, or moves more than half the frame, from one frame to the next."""
    def area(b):
        return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))

    def centre(b):
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    found, last = [], {}
    width = max([b['xyxy'][2] for f in frames for b in f.get('boxes') or []] + [640])
    for before, after in zip(frames, frames[1:]):
        prev = {b['colour']: b['xyxy'] for b in before.get('boxes') or []}
        for colour, box in prev.items():
            last[colour] = (before['frame'], box)
        now = {b['colour']: b['xyxy'] for b in after.get('boxes') or []}
        for colour, box in now.items():
            if colour in prev:
                ratio = area(box) / area(prev[colour])
                (x0, _), (x1, _) = centre(prev[colour]), centre(box)
                if ratio > 3 or ratio < 1 / 3 or abs(x1 - x0) > width / 2:
                    found.append({'frame': after['frame'], 'colour': colour, 'kind': 'jump',
                                  'note': f'colour {colour} changes size {ratio:.1f}x or place from {before["frame"]}: likely another person; '
                                          'remove_box it there (or recolour it) unless it really is them'})
            elif colour not in last:
                for gone, (where, old) in last.items():
                    if gone not in now and abs(centre(old)[0] - centre(box)[0]) < (old[2] - old[0]) * 1.5:
                        found.append({'frame': after['frame'], 'colour': colour, 'kind': 'continues', 'of': gone,
                                      'note': f'new colour {colour} appears where colour {gone} was on {where}: probably the same '
                                              f'person; merge colour {colour} into {gone}'})
                        break
    return found


def _line_items(conn, episode_id, cuts):
    language = review_agent_lines.spoken_language(conn, episode_id)['language']
    for cut in cuts:
        lines = ra.current_lines(conn, episode_id, cut['start_time'], cut['end_time'])
        flagged = []
        heard = {}
        for number, line in enumerate(lines, 1):
            if review_agent_lines.by_person(line):
                continue
            found = review_agent_lines.flags(line, language)
            hearing = second_ear.hearing(conn, line)
            if hearing and hearing['heard']:  # an empty hearing: Whisper heard nothing readable there (second_ear.unreliable)
                heard[line['id']] = hearing
                if hearing['same_words'] is not None and hearing['same_words'] < second_ear.DIFFERS:
                    found.append('heard_other_words')  # EP5_FIXES B3: Whisper on the voice track heard something else
            if found:
                flagged.append({'line': f'L{number}', 'flags': found})
        missed = review_agent_lines.voice_without_line(conn, episode_id, cut['start_time'], cut['end_time'], lines)
        if not flagged and not missed:
            continue
        if review_agent_lines.is_checked(conn, episode_id, cut, lines):
            continue  # the agent listened and kept it as it is; nothing changed since
        yield {'key': cut['id'], 'cut': cut['cut_index'] + 1, 'seconds': ra._round(cut['end_time'] - cut['start_time']),
               'lines': [{'line': f'L{n}', 'id': l['id'], 'from': ra._round(l['start_time'] - cut['start_time']), 'to': ra._round(l['end_time'] - cut['start_time']),
                          'text': l['text'], **({'set_by_person': True} if review_agent_lines.by_person(l) else {}),
                          **({'heard': heard[l['id']]['heard'], 'same_words': heard[l['id']]['same_words']} if l['id'] in heard else {})}
                         for n, l in enumerate(lines, 1)],
               'flagged': flagged,
               'voice_without_line': [{'from': ra._round(p['start'] - cut['start_time']), 'to': ra._round(p['end'] - cut['start_time']),
                                       'seconds': p['seconds'], **_heard_in(conn, episode_id, p)} for p in missed]}


def _heard_in(conn, episode_id, part):
    texts = [row['heard'] for row in second_ear.heard_between(conn, episode_id, part['start'], part['end'])]
    return {'heard': ' / '.join(texts)[:200]} if texts else {}


def label_usage(conn, episode_id):
    """Per diarization label, who the settled lines (a speaker the person or an agent set, or the voice match gave with
    confidence high) of this episode belong to: ``{label: {name: count}}``. A strong hint for an open line of that label."""
    names = ra.names_by_id(conn, ra.episode_row(conn, episode_id)['project_id'])
    usage = defaultdict(Counter)
    for row in conn.execute("""SELECT speaker_label,character_context_id,speaker_source,confidence FROM transcript_segments WHERE episode_id=?
            AND superseded_by IS NULL AND deleted=0 AND character_context_id IS NOT NULL AND speaker_label<>''""", (episode_id,)):
        if row['speaker_source'] in ('manual', 'agent') or row['confidence'] == 'high':
            usage[row['speaker_label']][names.get(row['character_context_id'], '?')] += 1
    return {label: dict(counter.most_common(4)) for label, counter in usage.items()}


def _speaker_items(conn, episode_id, cuts):
    episode = ra.episode_row(conn, episode_id)
    names = ra.names_by_id(conn, episode['project_id'])
    usage = label_usage(conn, episode_id)
    everything = ra.current_lines(conn, episode_id)
    order = {line['id']: index for index, line in enumerate(everything)}
    seen = set()
    narrating = ra.narrators(conn, episode_id)
    for cut in cuts:
        lines = ra.current_lines(conn, episode_id, cut['start_time'], cut['end_time'])
        boxed = sorted({b.get('character_name') for b in ra.first_frame(conn, cut['id'])[2] if b.get('character_name')})
        cut = {**cut, 'episode_id': episode_id}
        cast = ra.scene_cast(conn, cut)
        for number, line in enumerate(lines, 1):
            if line['id'] in seen or review_agent_lines.by_person(line):
                continue
            # An automatic speaker whose own name the line says: almost always someone talking TO them (Episode 4 cut 10:
            # 「ちょっとレイコ！…」 was given to Reiko; her mother says it).
            own_name = (line['character_context_id'] and line['speaker_source'] not in ('agent', 'manual')
                        and ra.says_name(conn, line['character_context_id'], line['text']))
            absent = not own_name and ra.absent_speaker(conn, line, cut, cast, narrating)
            if not cut_readiness.speaker_open(line) and not own_name and not absent:
                continue
            seen.add(line['id'])
            evidence = ra._load(line['evidence_json'], {}) or {}
            scores = sorted(((names.get(entry[0], '?'), float(entry[1])) for entry in evidence.get('evidence') or []
                             if isinstance(entry, (list, tuple)) and len(entry) == 2), key=lambda pair: -pair[1])
            index = order.get(line['id'], 0)
            context = []
            for other in everything[max(0, index - 3):index + 3]:
                if other['id'] == line['id']:
                    continue
                context.append(f"{'before' if other['start_time'] < line['start_time'] else 'after'} "
                               f"[{names.get(other['character_context_id']) or '?'}|{other['speaker_label'] or '-'}] {other['text'][:50]}")
            item = {'key': line['id'], 'cut': cut['cut_index'] + 1, 'line': f'L{number}', 'text': line['text'],
                    'from': ra._round(line['start_time'] - cut['start_time']), 'to': ra._round(line['end_time'] - cut['start_time']),
                    'voice_label': line['speaker_label'] or None, 'boxed_in_first_frame': boxed, 'context': context}
            if line['character_context_id']:
                item['guess'] = {'character': names.get(line['character_context_id']), 'confidence': line['confidence']}
            if own_name:
                item['check'] = (f"set automatically to {names.get(line['character_context_id'])}, but the line says that name: usually "
                                 'spoken TO them. Give it to who says it (says_own_name: true only if they really name themselves).')
            if absent:
                item['check'] = (f"set automatically to {names.get(line['character_context_id'])}, who is not in this scene (not boxed on this "
                                 'cut or the two on each side): give it to who speaks here, or keep them with off_screen: true and say '
                                 'where the voice comes from (a phone, off screen, a memory)')
            if scores:
                item['voice_scores'] = {name: round(score, 2) for name, score in scores[:3]}
            if line['speaker_label'] and usage.get(line['speaker_label']):
                item['label_usually'] = usage[line['speaker_label']]
            qwen = (evidence.get('qwen') or {}).get('speaker')
            if qwen:
                item['attribution_said'] = names.get(qwen, qwen)
            yield item


# --- sheets --------------------------------------------------------------------------------------------------------------

def _tile_ref(conn, project_id, character_id, exclude_cut, cache):
    import numpy as np
    if character_id in cache:
        return cache[character_id]
    tile = None
    for ref in ra.references(conn, project_id, character_id, exclude_cut=exclude_cut, limit=1):
        cut = ra.cut_row(conn, ref['cut_id'])
        frame = ra.first_frame(conn, ref['cut_id'])[1]
        if not frame:
            continue
        try:
            image = np.array(character_decisions._frame_at(conn, cut['episode_id'], frame['time'], 640))
            tile = character_decisions._crop(image, ref['xyxy'], ref['image_size'])
        except RuntimeError:
            tile = None
        break
    cache[character_id] = tile
    return tile


def names_sheet(conn, episode_id, keys):
    """One row per box: the frame with the box in yellow, the box's crop, and a picture that surely shows each candidate
    (and the current name): the person's own boxes or saved references."""
    import cv2
    import numpy as np
    episode = ra.episode_row(conn, episode_id)
    project_id = episode['project_id']
    by_title = {title.lower(): cid for cid, title in ra.names_by_id(conn, project_id).items()}
    cache, rows = {}, []
    for number, key in enumerate(keys, 1):
        cut_id, box_id = key.split(':', 1)
        cut = ra.cut_row(conn, cut_id)
        _data, frame, boxes = ra.first_frame(conn, cut_id)
        box = next((b for b in boxes if b['id'] == box_id), None)
        if not frame or not box:
            continue
        size = frame.get('image_size') or [1280, 720]
        image = np.array(character_decisions._frame_at(conn, cut['episode_id'], frame['time'], 640))
        whole = image.copy()
        scale = whole.shape[1] / size[0]
        for other in boxes:
            b = other['box']
            colour = (0, 255, 255) if other['id'] == box_id else (90, 90, 90)
            cv2.rectangle(whole, (int(b[0] * scale), int(b[1] * scale)), (int(b[2] * scale), int(b[3] * scale)), colour, 3 if other['id'] == box_id else 1)
        whole = cv2.resize(whole, (356, 200))
        tiles = [character_decisions._label(whole, f'#{number} cut {cut["cut_index"] + 1}'),
                 character_decisions._label(character_decisions._crop(image, box['box'], size), f"#{number} {box.get('character_name') or 'unnamed'}")]
        wanted = []
        if box.get('character_context_id'):
            wanted.append(box['character_context_id'])
        for entry in box.get('candidates') or []:
            if isinstance(entry, dict) and entry.get('character_id') and entry['character_id'] not in wanted:
                wanted.append(entry['character_id'])
        names = ra.names_by_id(conn, project_id)
        for character_id in wanted[:3]:
            tile = _tile_ref(conn, project_id, character_id, cut_id, cache)
            tile = tile.copy() if tile is not None else np.zeros((200, 200, 3), dtype=np.uint8)
            tiles.append(character_decisions._label(tile, f"ref: {names.get(character_id, '?')}"))
        row = np.hstack([np.pad(tile, ((0, 0), (0, 4), (0, 0))) for tile in tiles])
        rows.append(row)
    if not rows:
        raise ValueError('Nothing to show')
    width = max(row.shape[1] for row in rows)
    return ra._encode(np.vstack([np.pad(row, ((0, 6), (0, width - row.shape[1]), (0, 0))) for row in rows]))


def references_sheet(conn, episode_id, characters):
    """A strip with one picture that surely shows each named character (the person's boxes, saved references)."""
    import numpy as np
    episode = ra.episode_row(conn, episode_id)
    project_id = episode['project_id']
    by_title = {title.lower(): cid for cid, title in ra.names_by_id(conn, project_id).items()}
    cache, tiles = {}, []
    for name in characters:
        character_id = by_title.get(str(name).lower())
        if not character_id:
            continue
        tile = _tile_ref(conn, project_id, character_id, None, cache)
        if tile is None:
            continue
        tiles.append(character_decisions._label(tile.copy(), f'ref: {name}'))
    if not tiles:
        raise ValueError('No pictures for those characters')
    return ra._encode(ra._grid(tiles, columns=min(6, len(tiles))))


def empty_sheet(conn, episode_id, keys):
    """One row per cut: four frames evenly spaced over the cut (first frame first)."""
    import numpy as np
    rows = []
    for number, cut_id in enumerate(keys, 1):
        cut = ra.cut_row(conn, cut_id)
        start, end = cut['start_time'], cut['end_time']
        tiles = []
        for share in (0.02, 0.35, 0.65, 0.95):
            moment = start + (end - start) * share
            try:
                image = np.array(character_decisions._frame_at(conn, cut['episode_id'], moment, 320))
            except RuntimeError:
                image = np.zeros((180, 320, 3), dtype=np.uint8)
            tiles.append(character_decisions._label(image, f'#{number} cut {cut["cut_index"] + 1} @{moment - start:.1f}s'))
        height = min(tile.shape[0] for tile in tiles)
        rows.append(np.hstack([np.pad(tile[:height], ((0, 0), (0, 4), (0, 0))) for tile in tiles]))
    width = max(row.shape[1] for row in rows)
    return ra._encode(np.vstack([np.pad(row, ((0, 6), (0, width - row.shape[1]), (0, 0))) for row in rows]))


def speakers_sheet(conn, episode_id, keys):
    """The picture in the middle of each line (#n as in the batch): who is on screen while it is spoken."""
    import numpy as np
    tiles = []
    for number, line_id in enumerate(keys, 1):
        row = conn.execute('SELECT start_time,end_time FROM transcript_segments WHERE id=?', (line_id,)).fetchone()
        if not row:
            continue
        moment = (row['start_time'] + row['end_time']) / 2
        try:
            image = np.array(character_decisions._frame_at(conn, episode_id, moment, 320))
        except RuntimeError:
            image = np.zeros((180, 320, 3), dtype=np.uint8)
        tiles.append(character_decisions._label(image, f'#{number}'))
    if not tiles:
        raise ValueError('Nothing to show')
    return ra._encode(ra._grid(tiles, columns=4))


def sheet(conn, episode_id, stage, keys):
    if stage == 'names':
        return names_sheet(conn, episode_id, keys)
    if stage == 'empty':
        return empty_sheet(conn, episode_id, keys)
    if stage == 'targets':
        return ra.targets_sheet(conn, keys[0])
    if stage == 'speakers':
        return speakers_sheet(conn, episode_id, keys)
    raise ValueError(f'No sheet for {stage}')
