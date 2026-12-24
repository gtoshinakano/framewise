"""The review agent's backend: the person's checks on one block of cuts, done by an agent (docs/review-agent.md).

A *block* is a run of contiguous active cuts that can become one sequence later (at most
``sequence_timeline.MAX_SEQUENCE_SECONDS``, never inside an existing sequence, preferably ending where nobody speaks).
The agent works a block step by step: characters (first-frame boxes and Target frames), voices (who speaks each line),
then the queued analysis, then the consistency review's questions and the Cut summaries, until ``readiness`` says the
block is ready to become a sequence.

Everything here is read-only except ``apply``: one list of actions on one cut, applied in one write transaction where
each action is logged as an ``agent_decisions`` row with tier ``reviewer`` (undoable while nobody changed the target).
The agent acts in the person's place, but never over the person: a box, colour or line the person set stays theirs, and
every refusal says why. Labels it gives are ``agent`` labels, never gallery examples (only the person's are). Target-frame
edits behave like the person's own (anchors on Detect again) and are logged with a snapshot so undo can put them back.

Packets name things the way the editor shows them: boxes ``B1…``, Target frames ``F1…`` with colours ``1…8``, lines
``L1…`` and the review's question ids; ids stay in the packet for the tools. Nothing here is an approval status.
"""
import json
import math
import uuid
from collections import defaultdict

from . import (agent_log, analysis_context, character_decisions, cut_needs, review_answers, review_decisions, sequence_timeline,
               structured_results, unregistered, voice_resolver, worker)

TIER = 'reviewer'
KIND_EDITS = 'reviewer_edits'      # first-frame boxes added or moved, Target-frame edits, the cut's no-characters switch
KIND_LINES = 'reviewer_voices'     # a line's speaker set or left unknown
MAX_SECONDS = sequence_timeline.MAX_SEQUENCE_SECONDS
MIN_SECONDS = 20.0                 # a block shorter than this only ends where the episode or a sequence does
EDGE_EPS = 0.05                    # a line reaching this far past a cut edge runs across it
SURFACES = ('characters', 'targets', 'voices', 'review')
# The order a block is worked in. Each phase names the needs it settles (cut_needs keys and steps).
PHASES = ('prepare', 'characters', 'voices', 'evaluate', 'answers', 'summaries', 'ready')
WAIT_PIPELINES = ('prepare', 'hardcuts', 'cutframes', 'character_detect', 'character_decisions', 'keyframes', 'analyze', 'performance_beats',
                  'consistency_summary', 'review_decisions', 'review_answers', 'regen', 'transcribe', 'speaker_attribution', 'voice_resolver',
                  'line_splits', 'missed_cuts')


class Refused(Exception):
    """An action the agent may not take, with the sentence that says why (sent back to the agent)."""


def _load(text, default=None):
    if text in (None, ''):
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def _round(value, digits=2):
    return None if value is None else round(float(value), digits)


# --- cuts, characters ------------------------------------------------------------------------------------------------------

def episode_row(conn, episode_id):
    row = conn.execute('SELECT id,project_id,title FROM episodes WHERE id=?', (episode_id,)).fetchone()
    if row is None:
        raise KeyError('episode')
    return dict(row)


def active_cuts(conn, episode_id):
    return [dict(row) for row in conn.execute("""SELECT id,cut_index,start_time,end_time,analysis_enabled,no_characters FROM cuts
        WHERE episode_id=? AND active=1 ORDER BY cut_index""", (episode_id,))]


def cut_row(conn, cut_id):
    row = conn.execute("""SELECT c.id,c.episode_id,c.cut_index,c.start_time,c.end_time,c.analysis_enabled,c.no_characters,c.active,
        e.project_id FROM cuts c JOIN episodes e ON e.id=c.episode_id WHERE c.id=?""", (cut_id,)).fetchone()
    if row is None or not row['active']:
        raise KeyError('cut')
    return dict(row)


NEAR_CUTS = 6  # how far a scene's own agent-named boxes are taken as references


def references(conn, project_id, character_id, *, exclude_cut=None, limit=4, near_cut=None, like=None):
    """Pictures that show ``character_id`` for sure, to compare a box with: saved character references, then first-frame
    boxes the **person** labelled (never the gallery's own label), largest first, one per cut.

    With ``near_cut``, one box an agent already named in this episode within ``NEAR_CUTS`` cuts comes first: the same
    scene shows the same outfit and lighting, where the person's references are often other scenes, other angles (Episode
    4 cut 12: a boy in profile matched none of Satsuki's front-facing references, the boy named Satsuki in cuts 5 and 8
    of the same scene was him)."""
    nearby = []
    if near_cut:
        here = conn.execute('SELECT episode_id,cut_index FROM cuts WHERE id=?', (near_cut,)).fetchone()
        if here:
            nearby = conn.execute("""SELECT d.id, d.box_json, r.cut_id, r.frames_json, 'named by the agent in this scene' AS source, ABS(c.cut_index-?) AS distance
                FROM character_detections d JOIN character_detection_runs r ON r.id=d.run_id JOIN cuts c ON c.id=r.cut_id
                WHERE d.character_context_id=? AND d.label_source IN ('agent','manual') AND d.position='first' AND c.active=1 AND c.episode_id=?
                AND c.id<>? AND ABS(c.cut_index-?)<=? AND r.rowid=(SELECT MAX(r2.rowid) FROM character_detection_runs r2 WHERE r2.cut_id=r.cut_id)
                ORDER BY distance LIMIT 1""", (here['cut_index'], character_id, here['episode_id'], near_cut, here['cut_index'], NEAR_CUTS)).fetchall()
    rows = conn.execute("""SELECT d.id, d.box_json, r.cut_id, r.frames_json, 'reference' AS source, 0 AS rank FROM character_image_references x
            JOIN character_detections d ON d.id=x.detection_id JOIN character_detection_runs r ON r.id=d.run_id
            WHERE x.character_context_id=?
        UNION ALL
        SELECT d.id, d.box_json, r.cut_id, r.frames_json, 'labelled by the person' AS source, 1 AS rank FROM character_detections d
            JOIN character_detection_runs r ON r.id=d.run_id JOIN cuts c ON c.id=r.cut_id JOIN episodes e ON e.id=c.episode_id
            WHERE d.character_context_id=? AND d.label_source='manual' AND d.position='first' AND c.active=1 AND e.project_id=?""",
                        (character_id, character_id, project_id)).fetchall()
    if like:
        # EP5_FIXES C1: the pictures most like the box asked about, by CCIP, with the agent's confirmed boxes of this episode
        # too (a front-facing reference says little about a boy in profile; his own confirmed profile two cuts away does)
        here = conn.execute('SELECT c.episode_id FROM character_detections d JOIN character_detection_runs r ON r.id=d.run_id '
                            'JOIN cuts c ON c.id=r.cut_id WHERE d.id=?', (like,)).fetchone()
        if here:
            rows += conn.execute("""SELECT d.id, d.box_json, r.cut_id, r.frames_json, 'confirmed by an agent in this episode' AS source, 2 AS rank
                FROM character_detections d JOIN character_detection_runs r ON r.id=d.run_id JOIN cuts c ON c.id=r.cut_id
                WHERE d.character_context_id=? AND d.label_source='agent' AND d.position='first' AND c.active=1 AND c.episode_id=?
                AND r.rowid=(SELECT MAX(r2.rowid) FROM character_detection_runs r2 WHERE r2.cut_id=r.cut_id)""",
                                 (character_id, here['episode_id'])).fetchall()
            vectors = character_decisions.stored_vectors(conn, [like] + [row['id'] for row in rows])
            target = vectors.get(like)
            if target is not None:
                score = {row['id']: character_decisions._dot(target, vectors[row['id']]) for row in rows if row['id'] in vectors}
                rows = sorted(rows, key=lambda row: -score.get(row['id'], -1.0))
                found, cuts = [], set()
                for row in list(nearby) + [row for row in rows if row['id'] in score]:
                    if row['cut_id'] in cuts or row['cut_id'] == exclude_cut:
                        continue
                    frame = next((item for item in json.loads(row['frames_json'] or '[]') if item.get('position') == 'first'), {})
                    cuts.add(row['cut_id'])
                    found.append({'cut_id': row['cut_id'], 'xyxy': json.loads(row['box_json']), 'image_size': frame.get('image_size') or [1280, 720],
                                  'source': row['source'], **({'likeness': round(score[row['id']], 2)} if row['id'] in score else {})})
                    if len(found) >= limit:
                        break
                if found:
                    return found
            rows = [row for row in rows if row['rank'] < 2]
    found, cuts = [], set()
    def area(row):
        box = json.loads(row['box_json'])
        return (box[2] - box[0]) * (box[3] - box[1])
    for row in list(nearby) + sorted(rows, key=lambda row: (row['rank'], -area(row))):
        if row['cut_id'] in cuts or row['cut_id'] == exclude_cut:
            continue
        frame = next((item for item in json.loads(row['frames_json'] or '[]') if item.get('position') == 'first'), {})
        cuts.add(row['cut_id'])
        found.append({'cut_id': row['cut_id'], 'xyxy': json.loads(row['box_json']), 'image_size': frame.get('image_size') or [1280, 720],
                      'source': row['source']})
        if len(found) >= limit:
            break
    return found


def cast(conn, project_id, episode_id):
    """``characters`` with how often each is already named in this episode (first-frame boxes of active cuts, current
    lines), most seen first: a character nobody saw in the episode is an unlikely answer for a description that fits."""
    boxes = dict(conn.execute("""SELECT d.character_context_id, COUNT(*) FROM character_detections d JOIN character_detection_runs r ON r.id=d.run_id
        JOIN cuts c ON c.id=r.cut_id WHERE c.episode_id=? AND c.active=1 AND d.position='first' AND d.character_context_id IS NOT NULL
        AND r.rowid=(SELECT MAX(r2.rowid) FROM character_detection_runs r2 WHERE r2.cut_id=r.cut_id) GROUP BY 1""", (episode_id,)).fetchall())
    lines = dict(conn.execute("""SELECT character_context_id, COUNT(*) FROM transcript_segments WHERE episode_id=? AND superseded_by IS NULL
        AND deleted=0 AND character_context_id IS NOT NULL GROUP BY 1""", (episode_id,)).fetchall())
    found = []
    for item in characters(conn, project_id, episode_id):
        item = {**item, 'boxed_in_episode': boxes.get(item['id'], 0), 'lines_in_episode': lines.get(item['id'], 0)}
        found.append(item)
    found.sort(key=lambda item: (-(item['boxed_in_episode'] + item['lines_in_episode']), item['unregistered'], item['name']))
    return found


def characters(conn, project_id, episode_id):
    """The project's characters this episode may use: ``[{id, name, main, unregistered, details}]``."""
    profile = {}
    try:
        from . import autopilot_profile
        profile = (autopilot_profile.load(conn, project_id) or {}).get('characters') or {}
    except Exception:  # the profile is optional context, never a reason to fail a packet
        profile = {}
    rows = conn.execute("""SELECT id,title,content,is_main,unregistered FROM context_items WHERE project_id=? AND kind='character'
        AND (episode_id IS NULL OR episode_id=?) ORDER BY is_main DESC,title""", (project_id, episode_id))
    found = []
    for row in rows:
        relevance = (profile.get(row['id']) or {}).get('relevance')
        item = {'id': row['id'], 'name': row['title'], 'main': bool(row['is_main']), 'unregistered': bool(row['unregistered'])}
        if relevance and relevance != 'auto':
            item['relevance'] = relevance
        if row['content'] and not row['unregistered']:
            item['details'] = ' '.join(str(row['content']).split())[:400]
        found.append(item)
    return found


NEARBY_CUTS = 3


def nearby_people(conn, cut, span=NEARBY_CUTS):
    """Registered characters named around ``cut`` (first-frame boxes and line speakers of the cuts ``span`` before and
    after, the cut itself included): the people a new card must first be compared with."""
    rows = conn.execute("""SELECT id,start_time,end_time FROM cuts WHERE episode_id=? AND active=1 AND cut_index BETWEEN ? AND ?""",
                        (cut['episode_id'], cut['cut_index'] - span, cut['cut_index'] + span)).fetchall()
    if not rows:
        return []
    ids = [row['id'] for row in rows]
    start, end = min(row['start_time'] for row in rows), max(row['end_time'] for row in rows)
    marks = ','.join('?' for _ in ids)
    found = conn.execute(f"""SELECT DISTINCT c.title FROM character_detections d JOIN character_detection_runs r ON r.id=d.run_id
        JOIN context_items c ON c.id=d.character_context_id
        WHERE r.cut_id IN ({marks}) AND d.position='first' AND NOT coalesce(c.unregistered,0)
        UNION SELECT DISTINCT c.title FROM transcript_segments t JOIN context_items c ON c.id=t.character_context_id
        WHERE t.episode_id=? AND t.superseded_by IS NULL AND t.deleted=0 AND t.end_time>? AND t.start_time<? AND NOT coalesce(c.unregistered,0)""",
                         (*ids, cut['episode_id'], start, end)).fetchall()
    return sorted({row[0] for row in found})


def people_around(conn, cut, span=3):
    """{character: [cut numbers]} named on the first frames of the cuts around (this cut excluded): a scene keeps its people."""
    found = {}
    for row in conn.execute('SELECT id,cut_index FROM cuts WHERE episode_id=? AND active=1 AND cut_index BETWEEN ? AND ? AND id<>? ORDER BY cut_index',
                            (cut['episode_id'], cut['cut_index'] - span, cut['cut_index'] + span, cut['id'])).fetchall():
        for title in sorted(first_frame_people(conn, row['id'])):
            found.setdefault(title, []).append(row['cut_index'] + 1)
    return found


CONTINUITY_CUTS = 2


def look_alikes(conn, episode_id, character_id):
    """Characters the project's Autopilot profile says this one must never be told apart from on looks alone."""
    from . import autopilot_profile
    try:
        pairs = autopilot_profile.profile_for(conn, episode_id).get('look_alikes') or []
    except Exception:
        return set()
    return {b if a == character_id else a for a, b in pairs if character_id in (a, b)}


def continuity_basis(conn, cut, character_id, action):
    """EP5_FIXES C1: a name carried from the same scene. The character must be confirmed (by the person or an agent) on a
    first frame within ``CONTINUITY_CUTS`` cuts, have no look-alike in the profile, and ``why`` must say what matches.
    Returns the evidence to log, else raises Refused."""
    if len(str(action.get('why') or '').strip()) < 12:
        raise Refused('"continuity" needs why: what matches the confirmed box in the cut next to it (outfit, hair, place in the scene)')
    if look_alikes(conn, cut['episode_id'], character_id):
        raise Refused('This character has a look-alike in the Autopilot profile: continuity is not enough, framewise_compare must say YES')
    row = conn.execute("""SELECT c.cut_index FROM character_detections d JOIN character_detection_runs r ON r.id=d.run_id JOIN cuts c ON c.id=r.cut_id
        WHERE d.character_context_id=? AND d.label_source IN ('agent','manual') AND d.position='first' AND c.active=1 AND c.episode_id=?
        AND c.id<>? AND ABS(c.cut_index-?)<=? AND r.rowid=(SELECT MAX(r2.rowid) FROM character_detection_runs r2 WHERE r2.cut_id=r.cut_id)
        ORDER BY ABS(c.cut_index-?) LIMIT 1""", (character_id, cut['episode_id'], cut['id'], cut['cut_index'], CONTINUITY_CUTS, cut['cut_index'])).fetchone()
    if not row:
        raise Refused(f'Nobody confirmed this character on the first frames within {CONTINUITY_CUTS} cuts: continuity does not apply; compare instead')
    return {'confirmed_on_cut': row['cut_index'] + 1}


def first_frame_people(conn, cut_id):
    """Titles of the characters on the cut's current first-frame boxes."""
    run = conn.execute('SELECT id FROM character_detection_runs WHERE cut_id=? ORDER BY rowid DESC LIMIT 1', (cut_id,)).fetchone()
    if run is None:
        return set()
    return {row[0] for row in conn.execute("""SELECT DISTINCT c.title FROM character_detections d JOIN context_items c ON c.id=d.character_context_id
        WHERE d.run_id=? AND d.position='first'""", (run['id'],))}


def neighbour_people(conn, cut, span=2):
    """Registered characters boxed on the first frames of the ``span`` cuts before and after (not the cut itself)."""
    found = set()
    for row in conn.execute('SELECT id FROM cuts WHERE episode_id=? AND active=1 AND cut_index BETWEEN ? AND ? AND id<>?',
                            (cut['episode_id'], cut['cut_index'] - span, cut['cut_index'] + span, cut['id'])).fetchall():
        found |= first_frame_people(conn, row['id'])
    return {title for title in found if not unregistered.TITLE.match(title)}


def scene_cast(conn, cut, span=2):
    """EP5_FIXES B2: character ids anyone can see in this scene: named first-frame boxes and named Target colours of the cut
    and the ``span`` cuts on each side (current runs of the cuts' boundaries)."""
    found = set()
    for row in conn.execute("""SELECT id,start_time,end_time FROM cuts WHERE episode_id=? AND active=1 AND cut_index BETWEEN ? AND ?""",
                            (cut['episode_id'], cut['cut_index'] - span, cut['cut_index'] + span)).fetchall():
        found |= {item[0] for item in conn.execute("""SELECT DISTINCT d.character_context_id FROM character_detections d
            WHERE d.position='first' AND d.character_context_id IS NOT NULL
              AND d.run_id=(SELECT r.id FROM character_detection_runs r WHERE r.cut_id=? ORDER BY r.rowid DESC LIMIT 1)""", (row['id'],))}
        found |= {item[0] for item in conn.execute("""SELECT DISTINCT s.character_context_id FROM target_slots s
            WHERE s.ignored=0 AND s.character_context_id IS NOT NULL
              AND s.run_id=(SELECT r.id FROM target_detection_runs r WHERE r.cut_id=? AND r.cut_start=? AND r.cut_end=? ORDER BY r.rowid DESC LIMIT 1)""",
                                                   (row['id'], row['start_time'], row['end_time']))}
    return found


def narrators(conn, episode_id):
    from . import autopilot_profile
    try:
        return set(autopilot_profile.profile_for(conn, episode_id).get('narrators') or [])
    except Exception:
        return set()


def absent_speaker(conn, line, cut, cast=None, narrating=None):
    """True when an automatic line's character is nowhere in the scene (not boxed or coloured in this cut or the two on each
    side) and does not narrate: Ep 5 gave Kyouko's confession to Reiko, who was not there. Never for a line a person or an
    agent decided, an Unregistered card or a line without a character."""
    character_id = line['character_context_id']
    if not character_id or (line['speaker_source'] or '') in ('manual', 'agent', 'left_unknown'):
        return False
    if unregistered.is_card(_name(conn, {}, character_id) or ''):
        return False
    cast = scene_cast(conn, cut) if cast is None else cast
    narrating = narrators(conn, cut['episode_id']) if narrating is None else narrating
    return character_id not in cast and character_id not in narrating


def _new_card_allowed(conn, cut, action):
    if cut is None:
        return
    nearby = nearby_people(conn, cut)
    ruled_out = {str(name).lower() for name in (action or {}).get('not_these') or []}
    missing = [name for name in nearby if name.lower() not in ruled_out]
    if missing:
        raise Refused('Before naming someone Unregistered, compare this person with the characters named around this cut: '
                      + ', '.join(missing) + '. If it is one of them, use that name. If you checked and it is none of them, send the '
                      'action again with "not_these": [' + ', '.join(f'"{name}"' for name in nearby) + '] and say in "why" what differs.')


def resolve_character(conn, project_id, episode_id, value, *, create_card=True, cut=None, action=None):
    """A character id from a name, an id, ``Unregistered N`` (made when missing) or ``unregistered`` (the next free card).
    With ``cut``, a new card is made only after the people named around the cut were ruled out (``not_these``)."""
    text = ' '.join(str(value or '').split())
    if not text:
        raise Refused('Name a character')
    row = conn.execute("""SELECT id,coalesce(unregistered,0) AS unregistered FROM context_items WHERE project_id=? AND kind='character'
        AND (episode_id IS NULL OR episode_id=?) AND (id=? OR lower(title)=lower(?))""", (project_id, episode_id, text, text)).fetchone()
    if row:
        if row['unregistered'] and create_card and not (cut and text.lower() in {t.lower() for t in first_frame_people(conn, cut['id'])}):
            # an existing card is the same choice: rule out the cast around first; one already on this cut's first frame
            # (a Target colour carrying its own first-frame name, Episode 4 cut 50) was ruled out when it was given there
            _new_card_allowed(conn, cut, action)
        return row['id']
    if create_card and text.lower() in ('unregistered', 'new unregistered'):
        _new_card_allowed(conn, cut, action)
        return unregistered.create_next(conn, project_id)['id']
    match = unregistered.TITLE.match(text.title())
    if create_card and match:
        _new_card_allowed(conn, cut, action)
        made = unregistered.create_next(conn, project_id)
        return made['id']
    names = [item['name'] for item in characters(conn, project_id, episode_id)]
    close = [name for name in names if text.lower() in name.lower() or name.lower() in text.lower()][:5]
    raise Refused(f'"{text}" is not a character of this project' + (f'; did you mean {", ".join(close)}?' if close else
                                                                       '; use a name from the packet, or "unregistered" for a minor person'))


def names_by_id(conn, project_id):
    return {row['id']: row['title'] for row in conn.execute("SELECT id,title FROM context_items WHERE project_id=? AND kind='character'", (project_id,))}


# --- blocks ------------------------------------------------------------------------------------------------------------------

def current_lines(conn, episode_id, start=None, end=None):
    clauses, args = ['episode_id=?', 'superseded_by IS NULL', 'deleted=0'], [episode_id]
    if start is not None:
        clauses.append('end_time>?')
        args.append(start)
    if end is not None:
        clauses.append('start_time<?')
        args.append(end)
    return [dict(row) for row in conn.execute(f"""SELECT id,start_time,end_time,text,speaker_label,character_context_id,origin,speaker_source,
        confidence,evidence_json,parent_id FROM transcript_segments WHERE {' AND '.join(clauses)} ORDER BY start_time,end_time,id""", args)]


def crossing(lines, moment):
    """Lines that run across ``moment`` (a cut edge), by more than ``EDGE_EPS`` on each side."""
    return [line for line in lines if line['start_time'] < moment - EDGE_EPS and line['end_time'] > moment + EDGE_EPS]


def silence_after(lines, moment):
    """Seconds of silence around ``moment``: from the last line ending before it to the first starting after it."""
    before = max((line['end_time'] for line in lines if line['end_time'] <= moment + EDGE_EPS), default=moment - 5.0)
    after = min((line['start_time'] for line in lines if line['start_time'] >= moment - EDGE_EPS), default=moment + 5.0)
    return max(0.0, min(after, moment + 5.0) - max(before, moment - 5.0))


def sequence_ranges(conn, episode_id):
    """``[(first_index, last_index, sequence_id, title)]`` of the episode's sequences (by cut index)."""
    found = []
    for row in conn.execute("""SELECT s.id,s.title,a.cut_index AS first_index,b.cut_index AS last_index FROM sequences s
            JOIN cuts a ON a.id=s.first_cut_id JOIN cuts b ON b.id=s.last_cut_id WHERE s.episode_id=?""", (episode_id,)):
        found.append((row['first_index'], row['last_index'], row['id'], row['title']))
    return found


def plan_blocks(cuts, lines, sequences=(), *, max_seconds=MAX_SECONDS, min_seconds=MIN_SECONDS):
    """Split the active cuts into blocks. Pure: ``cuts`` ordered by index, ``lines`` the current transcript lines.

    A block never holds a cut of an existing sequence (those cuts form their own ``sequenced`` blocks) and never lasts
    longer than ``max_seconds`` unless one cut does. Between ``min_seconds`` and the limit it ends after the cut whose
    end no line runs across and where the silence is longest, so a block tends to end where a scene pauses."""
    in_sequence = {}
    for first, last, sequence_id, title in sequences:
        for index in range(first, last + 1):
            in_sequence[index] = (sequence_id, title)
    blocks, current = [], []

    def close(upto):
        nonlocal current
        part, current = current[:upto], current[upto:]
        if part:
            blocks.append({'cuts': part, 'sequence': None})

    for cut in cuts:
        seq = in_sequence.get(cut['cut_index'])
        if seq:
            close(len(current))
            if blocks and blocks[-1]['sequence'] and blocks[-1]['sequence'][0] == seq[0]:
                blocks[-1]['cuts'].append(cut)
            else:
                blocks.append({'cuts': [cut], 'sequence': seq})
            continue
        current.append(cut)
        if current[-1]['end_time'] - current[0]['start_time'] <= max_seconds:
            continue
        # Over the limit: end at the best clean edge before this cut, else right before it (or after it when it is alone).
        best, best_score = None, None
        for position in range(len(current) - 1):
            edge = current[position]['end_time']
            length = edge - current[0]['start_time']
            if crossing(lines, edge):
                continue
            score = (length >= min_seconds, silence_after(lines, edge), length)
            if best_score is None or score > best_score:
                best, best_score = position + 1, score
        close(best if best else max(1, len(current) - 1))
    close(len(current))
    result = []
    for number, block in enumerate(blocks, 1):
        part = block['cuts']
        start, end = part[0]['start_time'], part[-1]['end_time']
        item = {'block': number, 'from_cut': part[0]['cut_index'] + 1, 'to_cut': part[-1]['cut_index'] + 1, 'cuts': len(part),
                'start': _round(start), 'end': _round(end), 'seconds': _round(end - start, 1),
                'analysed_cuts': sum(1 for cut in part if cut.get('analysis_enabled', 1))}
        edges = [name for name, moment in (('start', start), ('end', end)) if crossing(lines, moment)]
        if edges:
            item['speech_crosses'] = edges
        if block['sequence']:
            item['sequence'] = {'id': block['sequence'][0], 'title': block['sequence'][1]}
        result.append(item)
    return result


def blocks(conn, episode_id, *, max_seconds=MAX_SECONDS, min_seconds=MIN_SECONDS, from_cut=None, to_cut=None):
    cuts = active_cuts(conn, episode_id)
    plan = plan_blocks(cuts, current_lines(conn, episode_id), sequence_ranges(conn, episode_id),
                       max_seconds=max(10.0, min(float(max_seconds), MAX_SECONDS)), min_seconds=max(0.0, float(min_seconds)))
    if from_cut or to_cut:
        low, high = from_cut or 1, to_cut or 10 ** 9
        plan = [block for block in plan if block['to_cut'] >= low and block['from_cut'] <= high]
    return plan


# --- readiness ---------------------------------------------------------------------------------------------------------------

# A need (cut_needs people key, or a missing/stale step) -> the phase that settles it.
NEED_PHASE = {'boxes': 'prepare', 'target': 'prepare', 'box_names': 'characters', 'target_frames': 'characters', 'voice': 'voices',
              'first_frame': 'evaluate', 'keyframes': 'evaluate', 'beats': 'evaluate', 'consistency': 'evaluate', 'stale': 'evaluate',
              'decisions': 'answers', 'picture_check': 'answers', 'summary': 'summaries', 'failed_run': 'evaluate'}
STALE_PHASE = {'Cut summary': 'summaries', 'Consistency summary': 'evaluate'}
# Results the app no longer writes (the last frame since 2026-11-12, the video stage since 2026-11-18): a stale one can
# never be written again, so it is listed but never holds a block (live run 13 waited on cut 238's last frame).
LEGACY_RESULTS = {'Last frame description', 'Video analysis'}


def _open_lines(conn, episode_id, start, end):
    from . import cut_readiness
    from .review_agent_lines import person_sql
    # A line the person touched is never the agent's to settle (they left it so), so it never holds a block either.
    return [dict(row) for row in conn.execute(f"""SELECT id,start_time,end_time FROM transcript_segments WHERE episode_id=? AND superseded_by IS NULL
        AND deleted=0 AND end_time>? AND start_time<? AND {cut_readiness.open_speaker_sql()} AND NOT {person_sql()}""", (episode_id, start, end))]


def pending(conn, episode_id, cut_ids):
    """Jobs queued or running that work on these cuts (or the whole episode): ``{pipeline: count}``."""
    counts = defaultdict(int)
    for job_id in worker.pending_jobs(conn, episode_id, WAIT_PIPELINES, cut_ids):
        row = conn.execute('SELECT pipeline FROM jobs WHERE id=?', (job_id,)).fetchone()
        if row:
            counts[row['pipeline']] += 1
    return dict(counts)


def failures(conn, episode_id, cuts, *, window=1500):
    """The newest job per (pipeline, cut) of the block when it failed and nobody dismissed it: ``[{cut, pipeline, error, at}]``.
    A later queued, running or finished job of the same pipeline and cut settles it. Reads only the episode's last ``window``
    jobs of the block's pipelines (payloads are read, so keep it bounded)."""
    numbers = {cut['id']: cut['cut_index'] + 1 for cut in cuts}
    marks = ','.join('?' * len(WAIT_PIPELINES))
    rows = conn.execute(f"""SELECT pipeline,status,error,dismissed_at,payload_json FROM jobs WHERE episode_id=? AND pipeline IN ({marks})
        ORDER BY rowid DESC LIMIT ?""", (episode_id, *WAIT_PIPELINES, window)).fetchall()
    seen, found = set(), []
    for row in rows:
        payload = row['payload_json'] or ''
        touched = [cut_id for cut_id in numbers if cut_id in payload]
        for cut_id in touched:
            key = (row['pipeline'], cut_id)
            if key in seen:
                continue
            seen.add(key)
            if row['status'] == 'failed' and not row['dismissed_at']:
                found.append({'cut': numbers[cut_id], 'pipeline': row['pipeline'], 'error': (row['error'] or '')[:300]})
    return sorted(found, key=lambda item: (item['cut'], item['pipeline']))


def duplicate_colours(conn, cut_id):
    """{character title: [colour numbers]} where one character holds two or more live colours of the cut's Target-frames
    run (a re-detection carried a name onto a new colour): one person is one colour, so merge them."""
    run = conn.execute('SELECT id FROM target_detection_runs WHERE cut_id=? ORDER BY rowid DESC LIMIT 1', (cut_id,)).fetchone()
    if run is None:
        return {}
    found = {}
    for row in conn.execute("""SELECT s.slot, c.title FROM target_slots s JOIN context_items c ON c.id=s.character_context_id
            WHERE s.run_id=? AND NOT s.ignored AND EXISTS (SELECT 1 FROM target_detections d WHERE d.run_id=s.run_id AND d.slot=s.slot)
            ORDER BY s.slot""", (run['id'],)):
        found.setdefault(row['title'], []).append(row['slot'] + 1)
    return {title: colours for title, colours in found.items() if len(colours) > 1}


def _stale_target_runs(conn, cuts):
    """Cuts whose Target-frames run an edit made out of date (frames added; first-frame boxes never do, D38): detect again."""
    from . import target_characters
    found = []
    for cut in cuts:
        if not conn.execute('SELECT 1 FROM target_detection_runs WHERE cut_id=? LIMIT 1', (cut['id'],)).fetchone():
            continue
        run = (target_characters.state(cut['id'], conn) or {}).get('run') or {}
        if run.get('stale') and run.get('stale_reason'):
            found.append(cut['cut_index'] + 1)
    return found


def readiness(conn, episode_id, from_cut, to_cut):
    """What the block of cuts ``from_cut``…``to_cut`` (editor numbers) still needs before it can become a sequence, per
    cut and per phase, the jobs it waits for, and ``next``: the phase the agent works now."""
    cuts = [cut for cut in active_cuts(conn, episode_id) if from_cut - 1 <= cut['cut_index'] <= to_cut - 1]
    if not cuts:
        raise Refused(f'No active cut between {from_cut} and {to_cut}')
    needs = cut_needs.needs(conn, episode_id)['cuts']
    start, end = cuts[0]['start_time'], cuts[-1]['end_time']
    lines = current_lines(conn, episode_id, start - 30, end + 30)
    per_cut, by_phase = [], defaultdict(list)
    for cut in cuts:
        number = cut['cut_index'] + 1
        entry = needs.get(cut['id']) or {}
        item = {'cut': number, 'cut_id': cut['id']}
        if entry.get('analysis_off') or not cut['analysis_enabled']:
            item['analysis_off'] = True
            per_cut.append(item)
            continue
        wants = []
        for step in entry.get('steps') or []:
            wants.append(step)
        for person in entry.get('people') or []:
            wants.append(person['key'])
        for claude in entry.get('claude') or []:
            wants.append(cut_needs.ESCALATION_NEED.get(claude['kind'], 'decisions'))
        stale = [item_['title'] for item_ in entry.get('stale') or []]
        legacy = [title for title in stale if title in LEGACY_RESULTS]
        stale = [title for title in stale if title not in LEGACY_RESULTS]
        if legacy:
            item['stale_legacy'] = legacy
        if stale:
            item['stale'] = stale
            for title in stale:
                by_phase[STALE_PHASE.get(title, 'evaluate')].append(number)
        if _open_lines(conn, episode_id, cut['start_time'], cut['end_time']):
            wants.append('voice')
        else:
            # An episode-wide voice question (one diarization label across many cuts) stays open until every cut is done;
            # a cut whose own lines all have a speaker is settled for this block.
            wants = [want for want in wants if want != 'voice']
        wants = list(dict.fromkeys(wants))
        if wants:
            item['needs'] = wants
        for want in wants:
            phase = NEED_PHASE.get(want, 'evaluate')
            if want == 'picture_check' and 'decisions' not in wants:
                continue  # a contradiction with no open question is already answered; listed, never blocking
            by_phase[phase].append(number)
        per_cut.append(item)
    stale_targets = _stale_target_runs(conn, [cut for cut in cuts if cut['analysis_enabled']])
    by_phase['prepare'].extend(stale_targets)
    for item, cut in zip(per_cut, cuts):
        if cut['analysis_enabled'] and cut['cut_index'] + 1 not in stale_targets and (twice := duplicate_colours(conn, cut['id'])):
            item['same_person_on_two_colours'] = twice
            by_phase['characters'].append(cut['cut_index'] + 1)
    phases = {phase: sorted(set(numbers)) for phase, numbers in by_phase.items() if numbers}
    sequences = [{'from_cut': first + 1, 'to_cut': last + 1, 'title': title} for first, last, _id, title in sequence_ranges(conn, episode_id)
                 if first <= to_cut - 1 and last >= from_cut - 1]
    problems = []
    if end - start > MAX_SECONDS + 0.001:
        problems.append(f'The block lasts {end - start:.1f} s; a sequence may last at most {MAX_SECONDS:g} s')
    if sequences:
        problems.append('Cuts ' + ', '.join(f"{item['from_cut']}-{item['to_cut']}" for item in sequences) + ' already belong to a sequence')
    warnings = [f'A line runs across the block {name} ({moment:.2f}s)' for name, moment in (('start', start), ('end', end)) if crossing(lines, moment)]
    waiting = pending(conn, episode_id, [cut['id'] for cut in cuts])
    failed = failures(conn, episode_id, cuts)
    next_phase = next((phase for phase in PHASES if phase in phases), 'ready')
    if next_phase in ('prepare', 'evaluate', 'summaries') and waiting:
        next_phase = 'wait'
    ready = not phases and not problems and not waiting
    return {'from_cut': from_cut, 'to_cut': to_cut, 'start': _round(start), 'end': _round(end), 'seconds': _round(end - start, 1),
            'ready_for_sequence': ready, 'next': 'ready' if ready else next_phase, 'phases': phases, 'waiting_jobs': waiting,
            'problems': problems, 'warnings': warnings, 'failed_jobs': failed, 'stale_target_frames': stale_targets, 'cuts': per_cut}


# --- packets -----------------------------------------------------------------------------------------------------------------

def _box_size(box, size):
    width, height = (size or [1, 1])[:2]
    return {'height_share': _round((box[3] - box[1]) / max(1.0, height), 3), 'area_share': _round((box[2] - box[0]) * (box[3] - box[1]) / max(1.0, width * height), 3),
            'center_x': _round((box[0] + box[2]) / 2 / max(1.0, width), 3)}


def neighbours(conn, cut):
    """The named people of the cuts just before and after (first-frame labels), as context for a fragment."""
    found = {}
    for label, index in (('previous', cut['cut_index'] - 1), ('next', cut['cut_index'] + 1)):
        row = conn.execute('SELECT id FROM cuts WHERE episode_id=? AND active=1 AND cut_index=?', (cut['episode_id'], index)).fetchone()
        if not row:
            continue
        names = [r['title'] for r in conn.execute("""SELECT DISTINCT ci.title FROM character_detections d JOIN character_detection_runs r ON r.id=d.run_id
            JOIN context_items ci ON ci.id=d.character_context_id WHERE r.id=(SELECT id FROM character_detection_runs WHERE cut_id=? ORDER BY rowid DESC LIMIT 1)
            AND d.position='first'""", (row['id'],))]
        found[label] = {'cut': index + 1, 'people': names}
    return found


def first_frame(conn, cut_id):
    """The cut's latest first-frame detection run, its frame and its boxes in editor order (``B1…``)."""
    data = analysis_context.character_detections(conn, cut_id)
    if not data:
        return None, None, []
    frame = next((item for item in data.get('frames') or [] if item.get('position') == 'first'), None)
    boxes = [item for item in data.get('detections') or [] if item.get('position') == 'first']
    return data, frame, boxes


def later_people(conn, cut_id):
    """``{F2: n, …}``: people boxed on the cut's Target frames after the opening one. A cut that fades in from black or
    opens on a wall still has characters when these show someone."""
    run = (_target_state(cut_id, conn) or {}).get('run') or {}
    frames = run.get('frames') or []
    counts = defaultdict(int)
    for box in run.get('detections') or []:
        counts[box['frame_ordinal']] += 1
    return {f'F{index}': counts[frame['ordinal']] for index, frame in enumerate(frames, 1) if index > 1 and counts[frame['ordinal']]}


def _dropped_identities(conn, cut, before, actions):
    after = first_frame_people(conn, cut['id'])
    ruled_out = {str(name).lower() for action in actions if isinstance(action, dict) for name in action.get('not_these') or []}
    around = neighbour_people(conn, cut)
    return sorted(title for title in before - after if title in around and title.lower() not in ruled_out)


EXAMPLE = {'characters': '{"do": "add", "xyxy": [x1, y1, x2, y2], "character": "Name"}',
           'targets': '{"do": "add_box", "frame": "F2", "xyxy": [x1, y1, x2, y2], "colour": 1}',
           'voices': '{"do": "speaker", "lines": ["L1"], "character": "Name"}'}
ACTION_ALIASES = {
    'characters': {'add_box': 'add', 'new_box': 'add', 'remove_box': 'remove', 'delete': 'remove', 'delete_box': 'remove',
                   'move_box': 'resize', 'resize_box': 'resize', 'move': 'resize', 'rename': 'name', 'label': 'name'},
    'targets': {'add': 'add_box', 'remove': 'remove_box', 'delete_box': 'remove_box', 'move': 'move_box', 'resize': 'move_box',
                'resize_box': 'move_box', 'name': 'name_colour', 'rename': 'name_colour', 'ignore': 'ignore_colour'},
    'voices': {'set_speaker': 'speaker', 'assign': 'speaker', 'timing': 'retime', 'adjust': 'retime', 'move_line': 'retime', 'set_times': 'retime',
               'split_line': 'split', 'merge_lines': 'merge', 'join': 'merge', 'text': 'rewrite', 'set_text': 'rewrite', 'fix_text': 'rewrite',
               'translate': 'rewrite', 'transcribe': 'rewrite', 'delete': 'remove', 'delete_line': 'remove', 'remove_line': 'remove',
               'drop': 'remove'},
}


def flatten_action(action):
    """Accept {"add_box": {...}} and {"do": "add_box", "add_box": {...}}: the fields nested under the action's name."""
    if not isinstance(action, dict):
        return action
    nested = [key for key, value in action.items() if isinstance(value, dict) and key not in ('why',)]
    name = action.get('do') if isinstance(action.get('do'), str) else (nested[0] if len(nested) == 1 else None)
    if name and isinstance(action.get(name), dict):
        inner = action[name]
        action = {**{k: v for k, v in action.items() if k != name}, **inner, 'do': name}
    return action


def reviewer_history(conn, cut_id, limit=12):
    """What the review agent already decided on this cut (live decisions, newest first): earlier sessions' calls, so a
    new session does not reverse them without new evidence."""
    rows = conn.execute("""SELECT kind,summary,evidence_json,created_at FROM agent_decisions WHERE cut_id=? AND tier=? AND undone_at IS NULL
        AND overridden_at IS NULL ORDER BY rowid DESC LIMIT ?""", (cut_id, TIER, limit)).fetchall()
    found = []
    for row in rows:
        why = (_load(row['evidence_json'], {}) or {}).get('why')
        found.append(f"{row['summary']}" + (f" (why: {str(why)[:140]})" if why else ''))
    return found


def characters_packet(conn, cut_id):
    cut = cut_row(conn, cut_id)
    data, frame, boxes = first_frame(conn, cut_id)
    names = names_by_id(conn, cut['project_id'])
    packet = {'cut': cut['cut_index'] + 1, 'cut_id': cut_id, 'seconds': _round(cut['end_time'] - cut['start_time']),
              'no_characters': bool(cut['no_characters']), 'analysis': bool(cut['analysis_enabled']),
              'neighbours': neighbours(conn, cut), 'sheet': f'/api/cuts/{cut_id}/review-agent/characters/sheet'}
    later = later_people(conn, cut_id)
    if later:
        packet['people_on_later_frames'] = later
    around = people_around(conn, cut_row(conn, cut_id))
    if around:
        packet['named_in_cuts_around'] = around
    history = reviewer_history(conn, cut_id)
    if history:
        packet['you_decided_before'] = history
    if not data:
        packet['detection'] = 'none: the first frame was never detected (run prepare for this block)'
        return packet
    size = (frame or {}).get('image_size') or [1280, 720]
    packet.update(detection_run=data['id'], image_size=size, stale=bool(data.get('stale')))
    items = []
    for number, box in enumerate(boxes, 1):
        item = {'box': f'B{number}', 'id': box['id'], 'xyxy': [round(value, 1) for value in box['box']], **_box_size(box['box'], size),
                'character': box.get('character_name'), 'label': box.get('label_source') or 'none'}
        if box.get('label_source') == 'manual':
            item['set_by_person'] = True
        candidates = [{'character': entry.get('character_name') or names.get(entry.get('character_id'), '?'), 'score': _round(entry.get('score'), 3)}
                      for entry in (box.get('candidates') or []) if isinstance(entry, dict) and entry.get('character_id')]
        if candidates:
            item['candidates'] = candidates[:3]
        if box.get('gallery_status'):
            item['gallery'] = box['gallery_status']
        items.append(item)
    packet['boxes'] = items
    packet['unnamed'] = [item['box'] for item in items if not item['character']]
    return packet


def _target_state(cut_id, conn=None):
    from . import target_characters
    return target_characters.state(cut_id, conn)


def targets_packet(conn, cut_id, *, all_frames=False):
    cut = cut_row(conn, cut_id)
    state = _target_state(cut_id, conn) or {}
    run = state.get('run')
    packet = {'cut': cut['cut_index'] + 1, 'cut_id': cut_id, 'evaluation': state.get('evaluation'),
              'sheet': f'/api/cuts/{cut_id}/review-agent/targets/sheet'}
    if not run:
        packet['run'] = 'none: Target frames were not detected for this cut (run prepare for this block)'
        return packet
    if run.get('stale') and run.get('stale_reason'):
        packet['stale'] = run['stale_reason']
        packet['do_first'] = (f"This run is out of date ({run['stale_reason']}). Queue framewise_queue(step='detect_again', cut={cut['cut_index'] + 1}), "
                              'then framewise_wait, then read this packet again; edits on an out-of-date run are refused.')
    names = names_by_id(conn, cut['project_id'])
    states = character_decisions.keyframe_states(conn, cut_id)
    frames = run.get('frames') or []
    colours, ours = [], reviewer_named_colours(conn, run['id'])
    for slot in run.get('slots') or []:
        by = ('reviewer' if slot['slot'] + 1 in ours else 'person') if slot.get('label_source') == 'manual' and slot.get('character_context_id') else None
        colours.append({'colour': slot['slot'] + 1, 'character': slot.get('character_name'), 'ignored': bool(slot.get('ignored')),
                        'origin': slot.get('origin'), **({'set_by_person': True} if by == 'person' else {'named_by_reviewer': True} if by else {})})
    by_frame = defaultdict(list)
    for box in run.get('detections') or []:
        by_frame[box['frame_ordinal']].append(box)
    candidates = defaultdict(list)
    for candidate in run.get('candidates') or []:
        candidates[candidate.get('frame_ordinal')].append(candidate)
    shown = []
    for index, frame in enumerate(frames, 1):
        review = frame.get('review') or {}
        flags = sorted((review.get('flags') or {}).keys())
        if not all_frames and not flags and index != 1:
            continue
        size = frame.get('image_size') or [1280, 720]
        item = {'frame': f'F{index}', 'ordinal': frame['ordinal'], 'at': _round(frame.get('relative_time'), 2),
                'reviewed': bool(review.get('reviewed')), 'flags': flags,
                'boxes': [{'colour': box['slot'] + 1, 'id': box['id'], 'xyxy': [round(value, 1) for value in box['box']],
                           **_box_size(box['box'], size), 'source': box.get('source')} for box in sorted(by_frame.get(frame['ordinal'], []), key=lambda b: b['slot'])]}
        if frame.get('mirror'):
            item['mirror_of_first_frame'] = True
            item['note'] = 'Mirrors the first frame: never mark it reviewed; fix its boxes on the characters surface.'
            item['flags'] = []
        extra = [{'candidate': candidate['id'], 'tag': candidate.get('tag'), 'xyxy': [round(value, 1) for value in candidate.get('box') or []],
                  **({'suggested_colour': candidate['suggested_slot'] + 1} if candidate.get('suggested_slot') is not None else {})}
                 for candidate in candidates.get(frame['ordinal'], [])]
        if extra:
            item['candidates'] = extra
        said = states.get(frame['ordinal']) or {}
        if said:
            item['keyframe_states'] = {names.get(character_id, '?'): text[:160] for character_id, text in said.items()}
        shown.append(item)
    history = reviewer_history(conn, cut_id)
    if history:
        packet['you_decided_before'] = history
    twice = duplicate_colours(conn, cut_id)
    if twice:
        packet['same_person_on_two_colours'] = {title: {'colours': numbers, 'do': f"merge {{colour: {numbers[-1]}, into: {numbers[0]}}} "
                                                       "(or rename one if they really are two people)"} for title, numbers in twice.items()}
    packet.update(run_id=run['id'], frames_total=len(frames), colours=colours, frames=shown,
                  flagged=[item['frame'] for item in shown if item['flags'] and not item['reviewed']],
                  unnamed_colours=[item['colour'] for item in colours if not item['character'] and not item['ignored']])
    if run.get('stale'):
        packet['stale'] = run.get('stale_reason') or True
    return packet


def _subtitles(conn, episode_id, start, end):
    try:
        from . import subtitle_store
        return [{'at': _round(line['start_time']), 'text': line['text']} for line in subtitle_store.lines(episode_id, start, end, conn=conn)]
    except Exception:
        return []


def voices_packet(conn, cut_id):
    from . import cut_readiness, review_agent_lines
    cut = cut_row(conn, cut_id)
    language = review_agent_lines.spoken_language(conn, cut['episode_id'])
    names = names_by_id(conn, cut['project_id'])
    lines = current_lines(conn, cut['episode_id'], cut['start_time'], cut['end_time'])
    picture = None
    for row in conn.execute("""SELECT title,content FROM analysis_results WHERE cut_id=? AND superseded_by IS NULL
            AND title IN ('Keyframe analysis','Video analysis') ORDER BY title='Keyframe analysis'""", (cut_id,)):
        seen = voice_resolver.speaking(row['title'], row['content'])
        if seen is not None:
            picture = seen
    boxed = sorted({name for name in [names.get(row[0]) for row in conn.execute("""SELECT d.character_context_id FROM character_detections d
        WHERE d.run_id=(SELECT id FROM character_detection_runs WHERE cut_id=? ORDER BY rowid DESC LIMIT 1) AND d.position='first'
        AND d.character_context_id IS NOT NULL""", (cut_id,))] if name})
    items = []
    for number, line in enumerate(lines, 1):
        evidence = _load(line['evidence_json'], {}) or {}
        scores = sorted(((names.get(entry[0], '?'), float(entry[1])) for entry in evidence.get('evidence') or []
                         if isinstance(entry, (list, tuple)) and len(entry) == 2), key=lambda pair: -pair[1])
        item = {'line': f'L{number}', 'id': line['id'], 'from': _round(line['start_time'] - cut['start_time']), 'to': _round(line['end_time'] - cut['start_time']),
                'text': line['text'], 'speaker': names.get(line['character_context_id']) if line['character_context_id'] else None,
                'voice_label': line['speaker_label'] or None, 'source': line['speaker_source'] or line['origin']}
        if line['confidence']:
            item['confidence'] = line['confidence']
        if scores:
            item['voice_scores'] = [{'character': name, 'score': round(score, 3)} for name, score in scores[:3]]
        qwen = (evidence.get('qwen') or {}).get('speaker')
        if qwen:
            item['attribution_said'] = names.get(qwen, qwen)
        if picture:
            if 'segments' in picture:
                lo, hi = line['start_time'] - cut['start_time'], line['end_time'] - cut['start_time']
                seen = sorted({names.get(i, '?') for s, e, ids in picture['segments'] if s < hi and e > lo for i in ids})
            else:
                seen = sorted({names.get(i, '?') for i in picture.get('cut') or []})
            item['picture_shows_speaking'] = seen
        if line['start_time'] < cut['start_time'] - EDGE_EPS or line['end_time'] > cut['end_time'] + EDGE_EPS:
            item['crosses_cut'] = True
        person = review_agent_lines.by_person(line)
        if person:
            item['set_by_person'] = True  # words, times and speaker stay exactly as the person left them
        else:
            hints = review_agent_lines.flags(line, language['language'])
            if hints:
                item['flags'] = hints
            if cut_readiness.speaker_open(line):
                item['open'] = True
        items.append(item)
    escalations = [{'id': item['id'], 'question': item['question'], 'reviewer': item['reviewer'], 'label': (item['evidence'] or {}).get('label')}
                   for item in agent_log.escalations(conn, cut['episode_id'], 'open', kind='voice')
                   if any(line_id in {line['id'] for line in lines} for line_id in voice_resolver.group_lines(conn, item))]
    return {'cut': cut['cut_index'] + 1, 'cut_id': cut_id, 'seconds': _round(cut['end_time'] - cut['start_time']), 'boxed_in_first_frame': boxed,
            'starts_at': _round(cut['start_time'], 3), 'spoken_language': language['language'],
            'lines': items, 'open': [item['line'] for item in items if item.get('open')], 'voice_questions': escalations,
            **({'to_check': [item['line'] for item in items if item.get('flags')]} if any(item.get('flags') for item in items) else {}),
            **({'voice_without_line': [{'from': _round(part['start'] - cut['start_time']), 'to': _round(part['end'] - cut['start_time']),
                                        'seconds': part['seconds'], 'peak_db': part['peak_db']} for part in missed]}
               if (missed := review_agent_lines.voice_without_line(conn, cut['episode_id'], cut['start_time'], cut['end_time'], lines)) else {}),
            'subtitles': _subtitles(conn, cut['episode_id'], cut['start_time'], cut['end_time']),
            'sheet': f'/api/cuts/{cut_id}/review-agent/voices/sheet',
            **({'you_decided_before': history} if (history := [item for item in reviewer_history(conn, cut_id)
                                                                if item.startswith(('Gave', 'Retimed', 'Rewrote', 'Split', 'Merged'))]) else {})}


def review_packet(conn, cut_id):
    cut = cut_row(conn, cut_id)
    review = review_decisions._review(conn, cut_id)
    packet = {'cut': cut['cut_index'] + 1, 'cut_id': cut_id, 'sheet': f'/api/cuts/{cut_id}/review-sheet'}
    if not review:
        packet['review'] = 'none: the consistency review has not run for this cut (evaluate this block first)'
        return packet
    content = review['content']
    questions = content.get('questions') or []
    answers = review_answers.saved_answers(conn, cut_id)
    asked = []
    for question in review_decisions.asked(questions):
        chosen = review_decisions.selection(answers, question, questions)
        asked.append({'id': question['id'], 'topic': question.get('topic'), 'character': question.get('character'), 'question': question.get('question'),
                      'options': [{'id': option.get('id'), 'text': option.get('text')} for option in question.get('options') or []],
                      'recommended': question.get('recommended'), 'why': question.get('why'),
                      **({'answered': chosen} if chosen is not None else {})})
    contradictions = review_decisions.contradictions(content, ('character', 'picture', 'claim', 'seen'))
    packet.update(result_id=review['id'], summary=content.get('summary'), questions=asked, open=[item['id'] for item in asked if 'answered' not in item],
                  contradictions=contradictions, answers_saved=answers or '', **({'stale': review['stale_reason']} if review.get('stale_reason') else {}))
    summary = conn.execute("""SELECT id,stale_reason,created_at FROM analysis_results WHERE cut_id=? AND superseded_by IS NULL AND title='Cut summary'
        ORDER BY rowid DESC LIMIT 1""", (cut_id,)).fetchone()
    packet['cut_summary'] = ('stale: ' + summary['stale_reason']) if summary and summary['stale_reason'] else ('written' if summary else 'missing')
    return packet


PACKETS = {'characters': characters_packet, 'targets': targets_packet, 'voices': voices_packet, 'review': review_packet}


# --- snapshots for undo --------------------------------------------------------------------------------------------------------

def _rows(conn, sql, args):
    return [dict(row) for row in conn.execute(sql, args)]


def snapshot(conn, table, target_id):
    if table == 'target_detection_runs':
        run = conn.execute('SELECT frames_json,candidates_json FROM target_detection_runs WHERE id=?', (target_id,)).fetchone()
        if run is None:
            return None
        return {'frames_json': run['frames_json'], 'candidates_json': run['candidates_json'],
                'slots': _rows(conn, 'SELECT * FROM target_slots WHERE run_id=? ORDER BY slot', (target_id,)),
                'boxes': _rows(conn, 'SELECT * FROM target_detections WHERE run_id=? ORDER BY id', (target_id,))}
    if table == 'character_detection_runs':
        if not conn.execute('SELECT 1 FROM character_detection_runs WHERE id=?', (target_id,)).fetchone():
            return None
        return {'boxes': _rows(conn, "SELECT * FROM character_detections WHERE run_id=? AND position='first' ORDER BY id", (target_id,))}
    if table == 'cuts':
        row = conn.execute('SELECT no_characters FROM cuts WHERE id=?', (target_id,)).fetchone()
        return None if row is None else {'no_characters': row['no_characters']}
    raise ValueError(table)


def _insert(conn, table, row):
    columns = list(row)
    conn.execute(f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})", [row[key] for key in columns])


def _three_way(before, after, current, label, ignore=(), lenient=False):
    """Row-level undo: for each key the decision changed, the current value must still be what the agent left; returns the
    restored mapping. Rows the decision did not touch keep whatever they hold now (a later Detect again, the person)."""
    def same(a, b):
        if a is None or b is None or not ignore:
            return a == b
        return {k: v for k, v in a.items() if k not in ignore} == {k: v for k, v in b.items() if k not in ignore}
    restored = dict(current)
    for key in set(before) | set(after):
        was, left = before.get(key), after.get(key)
        if same(was, left):
            continue
        if not same(current.get(key), left):
            if lenient:  # advisory state (a frame's review) that re-detection rebuilds: keep what is there now
                continue
            raise agent_log.UndoConflict(f'{label} changed since the agent edited it; undo would overwrite that change')
        if was is None:
            restored.pop(key, None)
        else:  # columns a later re-detection renumbers (a box's colour) keep their current value
            restored[key] = {**was, **{k: current[key][k] for k in ignore if current.get(key) and k in current[key]}}
    return restored


def _keyed(items, key):
    return {str(item[key]): item for item in items or []}


def _restore_rows(conn, table, where, args, current, restored):
    """Write ``restored`` (key -> row) over ``current`` for one run's rows of ``table``."""
    for key, row in current.items():
        if key not in restored:
            conn.execute(f'DELETE FROM {table} WHERE {where} AND rowid=?', (*args, row['__rowid']))
    for key, row in restored.items():
        old = current.get(key)
        clean = {k: v for k, v in row.items() if k != '__rowid'}
        if old is not None and {k: v for k, v in old.items() if k != '__rowid'} == clean:
            continue
        if old is not None:
            conn.execute(f'DELETE FROM {table} WHERE {where} AND rowid=?', (*args, old['__rowid']))
        _insert(conn, table, clean)


def undo_edits(conn, decision):
    """Undo one ``reviewer_edits`` decision row by row: only what it changed goes back, and only while that is still exactly
    what it left (Target frames are detected again between edits, so a whole-run comparison would block every undo)."""
    table, target = decision['target_table'], decision['target_id']
    before, after = _load(decision['before_json'], {}) or {}, _load(decision['after_json'], {}) or {}
    if table == 'cuts':
        if snapshot(conn, table, target) != after:
            raise agent_log.UndoConflict('Changed since the agent edited it; undo would overwrite that change')
        conn.execute('UPDATE cuts SET no_characters=? WHERE id=?', (before['no_characters'], target))
        structured_results.invalidate_detections(conn, target, reason='The cut’s character setting changed', pictures=True)
        return
    if table == 'target_detection_runs':
        run = conn.execute('SELECT cut_id,frames_json,candidates_json FROM target_detection_runs WHERE id=?', (target,)).fetchone()
        if run is None:
            raise agent_log.UndoConflict('The Target frames run no longer exists')
        slots = {str(r['slot']): r for r in _rows(conn, 'SELECT rowid AS __rowid,* FROM target_slots WHERE run_id=?', (target,))}
        boxes = {str(r['id']): r for r in _rows(conn, 'SELECT rowid AS __rowid,* FROM target_detections WHERE run_id=?', (target,))}
        plain = lambda rows: {k: {c: v for c, v in r.items() if c != '__rowid'} for k, r in rows.items()}
        new_slots = _three_way(_keyed(before.get('slots'), 'slot'), _keyed(after.get('slots'), 'slot'), plain(slots), 'A colour')
        new_boxes = _three_way(_keyed(before.get('boxes'), 'id'), _keyed(after.get('boxes'), 'id'), plain(boxes), 'A box',
                               ignore=('slot', 'scores_json'))
        frames_now = json.loads(run['frames_json'] or '[]')
        new_frames = _three_way(_keyed(json.loads(before.get('frames_json') or '[]'), 'ordinal'),
                                _keyed(json.loads(after.get('frames_json') or '[]'), 'ordinal'), _keyed(frames_now, 'ordinal'), 'A frame review',
                                lenient=True)
        cands_now = json.loads(run['candidates_json'] or '[]')
        new_cands = _three_way(_keyed(json.loads(before.get('candidates_json') or '[]'), 'id'),
                               _keyed(json.loads(after.get('candidates_json') or '[]'), 'id'), _keyed(cands_now, 'id'), 'A candidate')
        _restore_rows(conn, 'target_detections', 'run_id=?', (target,), boxes, {k: {**v, '__rowid': None} for k, v in new_boxes.items()})
        _restore_rows(conn, 'target_slots', 'run_id=?', (target,), slots, {k: {**v, '__rowid': None} for k, v in new_slots.items()})
        frames = sorted(new_frames.values(), key=lambda item: item['ordinal'])
        order = [str(item['id']) for item in cands_now] + [k for k in new_cands if k not in {str(i['id']) for i in cands_now}]
        cands = [new_cands[k] for k in order if k in new_cands]
        conn.execute('UPDATE target_detection_runs SET frames_json=?,candidates_json=? WHERE id=?', (json.dumps(frames), json.dumps(cands), target))
        structured_results.invalidate_detections(conn, run['cut_id'], target=True, reason='Target frame edits changed')
        return
    if table == 'character_detection_runs':
        boxes = {str(r['id']): r for r in _rows(conn, "SELECT rowid AS __rowid,* FROM character_detections WHERE run_id=? AND position='first'", (target,))}
        plain = {k: {c: v for c, v in r.items() if c != '__rowid'} for k, r in boxes.items()}
        new_boxes = _three_way(_keyed(before.get('boxes'), 'id'), _keyed(after.get('boxes'), 'id'), plain, 'A first-frame box')
        _restore_rows(conn, 'character_detections', "run_id=? AND position='first'", (target,), boxes,
                      {k: {**v, '__rowid': None} for k, v in new_boxes.items()})
        structured_results.opening_box_edited(conn, target, 'first')
        return
    raise agent_log.UndoConflict(f'No undo for {table}')


LINE_FIELDS = ('character_context_id', 'speaker_source', 'text', 'start_time', 'end_time', 'deleted')


def _line_head(conn, row, limit=50):
    """The current revision of the line ``row`` belongs to (follows ``superseded_by``)."""
    for _ in range(limit):
        if not row['superseded_by']:
            return None if row['deleted'] else row
        found = conn.execute('SELECT * FROM transcript_segments WHERE id=?', (row['superseded_by'],)).fetchone()
        if found is None:
            return None
        row = dict(found)
    return None


def undo_lines(conn, decision):
    """Put each line back as its source revision was, while it still holds what the agent wrote."""
    after = _load(decision['after_json'], {}) or {}
    rows = after.get('rows') or []
    marks = ','.join('?' for _ in rows)
    written = {row['id']: dict(row) for row in conn.execute(f'SELECT * FROM transcript_segments WHERE id IN ({marks})', [row['id'] for row in rows])} if rows else {}
    current = {}
    for item in rows:
        row = written.get(item['id'])
        head = _line_head(conn, row) if row else None
        # The line still holds what the agent wrote when its current revision says the same (an undo of a later decision
        # writes a new revision with this content back, so revision ids alone would block every older undo).
        if head is None or any(head[key] != row[key] for key in LINE_FIELDS):
            raise agent_log.UndoConflict('A line changed since; undo would overwrite that')
        current[item['id']] = head
    for item in rows:
        row = current[item['id']]
        source = conn.execute('SELECT * FROM transcript_segments WHERE id=?', (item['source_id'],)).fetchone()
        restored = str(uuid.uuid4())
        _insert(conn, 'transcript_segments', {
            **{key: row[key] for key in voice_resolver.COLUMNS.replace(' ', '').split(',')},
            'id': restored, 'parent_id': row['id'], 'character_context_id': source['character_context_id'] if source else None,
            'speaker_source': source['speaker_source'] if source else None, 'confidence': source['confidence'] if source else None,
            'evidence_json': source['evidence_json'] if source else row['evidence_json'], 'origin': source['origin'] if source else row['origin']})
        conn.execute('UPDATE transcript_segments SET superseded_by=? WHERE id=?', (restored, row['id']))
    if rows:
        structured_results.speaker_changed(conn, decision['episode_id'], min(current[i['id']]['start_time'] for i in rows),
                                                 max(current[i['id']]['end_time'] for i in rows))


agent_log.UNDO_KINDS[KIND_EDITS] = undo_edits
agent_log.UNDO_KINDS[KIND_LINES] = undo_lines


# --- actions -----------------------------------------------------------------------------------------------------------------

def _need(action, *keys):
    missing = [key for key in keys if action.get(key) in (None, '', [])]
    if missing:
        raise Refused(f"'{action.get('do')}' needs {', '.join(missing)}")


def _box_ref(boxes, value):
    text = str(value or '').strip()
    if text.upper().startswith('B') and text[1:].isdigit():
        number = int(text[1:])
        if 1 <= number <= len(boxes):
            return boxes[number - 1]
        raise Refused(f'There is no box {text}; this cut has B1 to B{len(boxes)}' if boxes else 'This cut has no first-frame boxes')
    box = next((item for item in boxes if item['id'] == text), None)
    if box is None:
        raise Refused(f'"{text}" is not a box of this cut (use B1, B2…)')
    return box


def _xyxy(value, size):
    if not isinstance(value, (list, tuple)) or len(value) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value):
        raise Refused('A box is [x1, y1, x2, y2] in pixels of the packet\'s image_size')
    x1, y1, x2, y2 = (float(v) for v in value)
    width, height = size[:2]
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
    if not (x1 < x2 and y1 < y2) or (x2 - x1) < 4 or (y2 - y1) < 4:
        raise Refused(f'The box must lie inside the {width}x{height} frame and be at least 4 px wide and tall')
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def _log(conn, ctx, *, kind, table, target, before, after, summary, why, evidence=None):
    return agent_log.record(conn, episode_id=ctx['cut']['episode_id'], run_id=ctx['run_id'], cut_id=ctx['cut']['id'], kind=kind, tier=TIER,
                            target_table=table, target_id=target, before=before, after=after,
                            evidence={**(evidence or {}), **({'why': why} if why else {}), **({'model': ctx['model']} if ctx.get('model') else {})},
                            summary=summary[:500])


def _name(conn, names, character_id):
    """A character's title, also for a card made during this request (not yet in the cached names)."""
    if character_id not in names:
        row = conn.execute('SELECT title FROM context_items WHERE id=?', (character_id,)).fetchone()
        names[character_id] = row[0] if row else '?'
    return names[character_id]


DUPLICATE_IOU = 0.7


def _not_a_duplicate(boxes, xyxy, own_id):
    """One box per person: a box that nearly coincides with another (live run 11 added a second full-frame box beside the
    first instead of splitting) is refused."""
    from .target_tracking import iou
    for index, other in enumerate(boxes):
        if other['id'] != own_id and iou(other['box'], xyxy) >= DUPLICATE_IOU:
            raise Refused(f'B{index + 1} already covers that area (overlap {iou(other["box"], xyxy):.2f}): one box per person. Give each '
                          'person their own tight box (use the detected xyxy from framewise_detect_people) and resize or remove the big one.')


def _character_action(conn, ctx, action):
    cut = ctx['cut']
    do = action['do']
    if do == 'first_frame_empty':
        # The opening frame really shows nobody and the people come in later (Episode 4 cut 43: Kippei rises into the
        # shot): No characters stays off, the Target frames name them; this records that the empty first frame is right.
        if first_frame(conn, cut['id'])[2]:
            raise Refused('The first frame has boxes: this is for a first frame with nobody on it')
        if not later_people(conn, cut['id']):
            raise Refused('No later frame shows anyone either: mark No characters instead ({"do": "no_characters"})')
        if len(str(action.get('why') or '').strip()) < 8:
            raise Refused('Say in "why" who comes in later (e.g. "Kippei rises into the shot from F2")')
        return _log(conn, ctx, kind=KIND_EMPTY_CHECKED, table='cuts', target=cut['id'], before={}, after={'first_frame_empty': True},
                    summary=f"First frame of cut {cut['cut_index'] + 1} left empty: {str(action.get('why'))[:200]}", why=action.get('why'))
    if do == 'no_characters':
        value = bool(action.get('value', True))
        before = snapshot(conn, 'cuts', cut['id'])
        if bool(before['no_characters']) == value:
            raise Refused(f"No characters is already {'on' if value else 'off'}")
        later = later_people(conn, cut['id']) if value else {}
        # The person marks a cut No characters when no frame shows anyone identifiable: a detection of a hand, legs or a
        # faceless figure on later frames does not make a character. That needs saying so, with what is seen.
        overridden = action.get('nobody_identifiable') and len(str(action.get('why') or '').strip()) >= 12
        if later and not overridden:
            raise Refused(f"Later frames show people ({', '.join(f'{k}: {v}' for k, v in later.items())}): a dark or empty first frame is not an "
                          "empty cut. Leave No characters off and name the people on the Target frames (surface targets); if what they "
                          'show is only hands, legs or a faceless figure nobody could name, send "nobody_identifiable": true with a why '
                          'saying what is seen.')
        conn.execute('UPDATE cuts SET no_characters=? WHERE id=?', (int(value), cut['id']))
        structured_results.invalidate_detections(conn, cut['id'], reason='The cut’s character setting changed', pictures=True)
        return _log(conn, ctx, kind=KIND_EDITS, table='cuts', target=cut['id'], before=before, after=snapshot(conn, 'cuts', cut['id']),
                    summary=f"Turned No characters {'on' if value else 'off'} for cut {cut['cut_index'] + 1}", why=action.get('why'))
    data, frame, boxes = first_frame(conn, cut['id'])
    if not data:
        raise Refused('This cut has no first-frame detection yet; run prepare for the block first')
    size = (frame or {}).get('image_size') or [1280, 720]
    names = ctx['names']
    if do == 'add':
        _need(action, 'xyxy')
        box = _xyxy(action['xyxy'], size)
        _not_a_duplicate(boxes, box, None)
        character_id = resolve_character(conn, cut['project_id'], cut['episode_id'], action['character'], cut=cut, action=action) if action.get('character') else None
        before = snapshot(conn, 'character_detection_runs', data['id'])
        box_id = str(uuid.uuid4())
        conn.execute("""INSERT INTO character_detections(id,run_id,position,box_json,character_context_id,label_source,match_reason)
            VALUES (?,?,'first',?,?,?,?)""", (box_id, data['id'], json.dumps(box), character_id, agent_log.AGENT if character_id else None,
                                             f"Agent ({TIER}): {action.get('why') or 'added a missed person'}"[:2000] if character_id else None))
        structured_results.opening_box_edited(conn, data['id'], 'first')
        return _log(conn, ctx, kind=KIND_EDITS, table='character_detection_runs', target=data['id'], before=before,
                    after=snapshot(conn, 'character_detection_runs', data['id']), why=action.get('why'),
                    summary=f"Added a first-frame box{' for ' + _name(conn, names, character_id) if character_id else ''}", evidence={'box_id': box_id})
    if do == 'new_character':
        return _new_character(conn, ctx, action, boxes)
    if do == 'leave':
        return _leave_box(conn, ctx, action, boxes, data)
    if do not in ('name', 'confirm', 'remove', 'resize'):
        raise Refused(f"Unknown characters action '{do}'; use name, confirm, remove, resize (box + xyxy), add (xyxy), leave, new_character or no_characters")
    _need(action, 'box')
    box = _box_ref(boxes, action['box'])
    label = f"B{boxes.index(box) + 1}"
    if box.get('label_source') == 'manual' and do in ('name', 'remove', 'resize', 'confirm'):
        raise Refused(f'{label} was set by the person; it stays as they left it')
    row = {'id': box['id'], 'run_id': data['id'], 'character_context_id': box.get('character_context_id'), 'label_source': box.get('label_source'),
           'match_reason': box.get('match_reason')}
    if do in ('name', 'confirm'):
        character_id = box.get('character_context_id') if do == 'confirm' else resolve_character(conn, cut['project_id'], cut['episode_id'], action.get('character'), cut=cut, action=action)
        if not character_id:
            raise Refused(f'{label} has no name to confirm; use "name" with a character')
        if do == 'confirm' and box.get('label_source') == agent_log.AGENT:
            raise Refused(f'{label} is already confirmed by an agent')
        undone = conn.execute("SELECT 1 FROM agent_decisions WHERE target_table='character_detections' AND target_id=? "
                              "AND undone_at IS NOT NULL AND json_extract(after_json, '$.character_context_id')=? "
                              "AND coalesce(json_extract(after_json, '$.undone_by'),'')<>'reviewer'",
                              (box['id'], character_id)).fetchone()
        if undone:
            # the person (or the supervisor) took this name off this box: it is wrong (Episode 4 cut 188, a schoolboy named
            # after the father twice)
            raise Refused(f'{label} was named {_name(conn, names, character_id)} before and that was undone as wrong: it is '
                          'someone else. Name another character, use an Unregistered card, or leave it unnamed')
        twin = next((f"B{index + 1}" for index, other in enumerate(boxes)
                     if other['id'] != box['id'] and other.get('character_context_id') == character_id), None)
        if twin:
            # one person, one box (Episode 4 cut 63: Marika and Yuzuyu seen from behind were both named Marika)
            raise Refused(f'{twin} is already {_name(conn, names, character_id)} on this frame: one person has one box. If {label} is '
                          f'someone else, name them; if it is the same person, remove the duplicate; if {twin} is wrong, rename it first')
        names.setdefault(character_id, _name(conn, names, character_id))  # a card made in this request is not cached yet
        continuity = None
        if do == 'name' and action.get('continuity'):
            continuity = continuity_basis(conn, cut, character_id, action)
        decision = character_decisions.set_label(conn, row, character_id, agent_log.AGENT, tier=TIER, run_id=ctx['run_id'], episode_id=cut['episode_id'],
                                                 why=action.get('why') or ('looks like ' + _name(conn, names, character_id)), names=names,
                                                 evidence={'box': label, **({'model': ctx['model']} if ctx.get('model') else {}),
                                                           **({'continuity': continuity} if continuity else {})})
        if not decision:
            raise Refused(f'{label} changed while this was applied; read the packet again')
        return decision
    if do == 'remove':
        if conn.execute('SELECT 1 FROM character_image_references WHERE detection_id=?', (box['id'],)).fetchone():
            raise Refused(f'{label} is a saved character reference; it stays')
        decision = character_decisions.remove_box(conn, box['id'], tier=TIER, run_id=ctx['run_id'], episode_id=cut['episode_id'],
                                                  why=action.get('why') or 'secondary or background person', evidence={'box': label})
        if not decision:
            raise Refused(f'{label} cannot be removed')
        return decision
    if do == 'resize':
        _need(action, 'xyxy')
        new = _xyxy(action['xyxy'], size)
        _not_a_duplicate(boxes, new, box['id'])
        before = snapshot(conn, 'character_detection_runs', data['id'])
        conn.execute('UPDATE character_detections SET box_json=?,gallery_status=NULL,gallery_note=NULL WHERE id=?', (json.dumps(new), box['id']))
        conn.execute('DELETE FROM character_detection_embeddings WHERE detection_id=?', (box['id'],))
        structured_results.opening_box_edited(conn, data['id'], 'first', changed=False)  # the same person: nothing is stale
        return _log(conn, ctx, kind=KIND_EDITS, table='character_detection_runs', target=data['id'], before=before,
                    after=snapshot(conn, 'character_detection_runs', data['id']), why=action.get('why'), summary=f'Moved first-frame box {label}')
    raise Refused(f"Unknown characters action '{do}'; use name, confirm, remove, add, resize or no_characters")


def _leave_box(conn, ctx, action, boxes, data):
    """EP5_FIXES B1: the agent leaves a box unnamed on purpose (nobody nameable, and not a background person to remove).
    ``label_source='left'``: settled for every gate like the person's own unnamed box, never relabelled by recognition or a
    resolver, never a gallery example; undoable, and the person can name it any time."""
    cut = ctx['cut']
    _need(action, 'box')
    box = _box_ref(boxes, action['box'])
    label = f"B{boxes.index(box) + 1}"
    if box.get('label_source') == 'manual':
        raise Refused(f'{label} was set by the person; it stays as they left it')
    if box.get('label_source') == 'left':
        raise Refused(f'{label} is already left unnamed')
    if box.get('character_context_id') and box.get('label_source') == agent_log.AGENT:
        raise Refused(f'{label} has a confirmed name; rename it, or remove it if it is a background person')
    why = str(action.get('why') or '').strip()
    if len(why) < 12:
        raise Refused('"leave" needs why: what the picture shows and why nobody can be named (a background person is "remove" instead)')
    row = {'id': box['id'], 'run_id': data['id'],
           'character_context_id': box.get('character_context_id'), 'label_source': box.get('label_source'), 'match_reason': box.get('match_reason')}
    decision = character_decisions.set_label(conn, row, None, 'left', tier=TIER, run_id=ctx['run_id'], episode_id=cut['episode_id'],
                                             why=why, names=ctx['names'], evidence={'box': label, 'left': True})
    if not decision:
        raise Refused(f'{label} changed while this was applied; read the packet again')
    return decision


KIND_NEW_CHARACTER = 'reviewer_new_character'
KIND_EMPTY_CHECKED = 'reviewer_empty_checked'
agent_log.UNDO_KINDS[KIND_EMPTY_CHECKED] = lambda conn, decision: None  # a note only: undo puts the cut back on the list


def empty_checked(conn, cut_id):
    return conn.execute('SELECT 1 FROM agent_decisions WHERE cut_id=? AND kind=? AND undone_at IS NULL', (cut_id, KIND_EMPTY_CHECKED)).fetchone() is not None


def _new_character(conn, ctx, action, boxes):
    """A recurring person who matters and has no record yet: a project character named from what the episode says (a
    name spoken in the lines, or a role such as "Kippei's classmate"), labelled on this box (agent provenance) with its
    profile description queued, like the box row's "+ Add new character". Undoable while nothing else uses it."""
    cut = ctx['cut']
    _need(action, 'box')
    box = _box_ref(boxes, action['box'])
    label = f"B{boxes.index(box) + 1}"
    if box.get('label_source') == 'manual':
        raise Refused(f'{label} was set by the person; it stays as they left it')
    title = str(action.get('name') or action.get('character') or '').strip()
    if not title or unregistered.is_card(title) or title.lower() == 'unregistered':
        raise Refused("'new_character' needs name: the person's name as the episode says it, or a role such as \"Kippei's classmate\"")
    if len(str(action.get('why') or '').strip()) < 12:
        raise Refused('Say in "why" where the name comes from (the line that says it) and why this person needs a record '
                      '(they speak or act in several cuts); a minor person seen once is "unregistered" instead')
    before = {'box_id': box['id'], 'character_context_id': box.get('character_context_id'), 'label_source': box.get('label_source'),
              'match_reason': box.get('match_reason')}
    try:
        created = character_decisions.create_character(conn, box['id'], {'title': title, 'content': str(action.get('details') or ''),
                                                                         'is_main': False, 'episode_only': False})
    except character_decisions.Refused as exc:
        raise Refused(str(exc.args[0])) from None
    character_id = created['character']['id']
    conn.execute("UPDATE character_detections SET label_source=?,match_reason=? WHERE id=?",
                 (agent_log.AGENT, f"Agent ({TIER}): new character {title}"[:2000], box['id']))
    ctx['names'][character_id] = title
    return _log(conn, ctx, kind=KIND_NEW_CHARACTER, table='context_items', target=character_id, before=before,
                after={'character_context_id': character_id, 'title': title, 'job_id': created.get('job_id')},
                why=action.get('why'), summary=f'New character "{title}" from first-frame box {label}')


def undo_new_character(conn, decision):
    before = _load(decision['before_json'], {}) or {}
    after = _load(decision['after_json'], {}) or {}
    character_id = after.get('character_context_id')
    uses = conn.execute("""SELECT (SELECT COUNT(*) FROM character_detections WHERE character_context_id=? AND id<>?)
        + (SELECT COUNT(*) FROM transcript_segments WHERE character_context_id=?) + (SELECT COUNT(*) FROM target_slots WHERE character_context_id=?)""",
                        (character_id, before.get('box_id'), character_id, character_id)).fetchone()[0]
    if uses:
        raise agent_log.UndoConflict('The character is used elsewhere since (other boxes, lines or Target colours)')
    conn.execute('UPDATE character_detections SET character_context_id=?,label_source=?,match_reason=? WHERE id=? AND character_context_id=?',
                 (before.get('character_context_id'), before.get('label_source'), before.get('match_reason'), before.get('box_id'), character_id))
    if after.get('job_id'):
        conn.execute("UPDATE jobs SET status='cancelled',stage='Cancelled' WHERE id=? AND status='queued'", (after['job_id'],))
    conn.execute('DELETE FROM context_items WHERE id=?', (character_id,))


agent_log.UNDO_KINDS[KIND_NEW_CHARACTER] = undo_new_character


def _target_action(conn, ctx, action):
    from fastapi import HTTPException

    from . import target_characters_api as api, target_tracking
    cut = ctx['cut']
    named_id = None
    state = _target_state(cut['id'], conn) or {}
    run = state.get('run')
    if not run:
        raise Refused('This cut has no Target frames run; run prepare for the block first')
    if run.get('stale') and run.get('stale_reason') and action.get('do') != 'name_colour':
        raise Refused(f"The Target frames run is out of date ({run['stale_reason']}): framewise_queue(step='detect_again', "
                      f"cut={cut['cut_index'] + 1}), framewise_wait, then read the packet again")
    frames = run.get('frames') or []
    slots = {slot['slot']: slot for slot in run.get('slots') or []}

    def frame_of(value):
        text = str(value or '').strip()
        if text.upper().startswith('F') and text[1:].isdigit() and 1 <= int(text[1:]) <= len(frames):
            return frames[int(text[1:]) - 1]
        raise Refused(f'"{text}" is not a Target frame of this cut (F1 to F{len(frames)})')

    def slot_of(value):
        try:
            number = int(str(value).strip()) - 1
        except ValueError:
            raise Refused(f'"{value}" is not a colour number') from None
        if number not in slots:
            raise Refused(f'This cut has no colour {value}; colours: {", ".join(str(n + 1) for n in sorted(slots))}')
        return number

    def box_of(frame, colour):
        number = slot_of(colour)
        box = next((item for item in run.get('detections') or [] if item['frame_ordinal'] == frame['ordinal'] and item['slot'] == number), None)
        if box is None:
            raise Refused(f'Colour {colour} has no box on that frame')
        return box

    do = action['do']
    before = snapshot(conn, 'target_detection_runs', run['id'])
    names = ctx['names']
    try:
        if do == 'reviewed':
            _need(action, 'frame')
            frame = frame_of(action['frame'])
            if frame.get('mirror'):
                raise Refused('F1 mirrors the first frame; fix the first-frame boxes instead')
            api.review_frame_in(conn, run['id'], frame['ordinal'], api.FrameReview(reviewed=True))
            summary = f"Marked Target frame {action['frame']} right as boxed"
        elif do == 'name_colour':
            _need(action, 'colour', 'character')
            number = slot_of(action['colour'])
            if (slots[number].get('label_source') == 'manual' and slots[number].get('character_context_id')
                    and number + 1 not in reviewer_named_colours(conn, run['id'])):
                raise Refused(f"Colour {action['colour']} was named by the person")
            character_id = resolve_character(conn, cut['project_id'], cut['episode_id'], action['character'], cut=cut, action=action)
            twin = next((other for other, slot in slots.items() if other != number and not slot.get('ignored')
                         and slot.get('character_context_id') == character_id), None)
            if twin is not None:
                raise Refused(f"Colour {twin + 1} is already {_name(conn, names, character_id)}: if colour {action['colour']} is the same "
                              f"person, merge it into colour {twin + 1}; if it is someone else, name them (cut 63: two colours named Marika)")
            api.label_slot_in(conn, run['id'], number, api.TargetSlotLabel(character_context_id=character_id))
            named_id = character_id
            summary = f"Named colour {action['colour']} {_name(conn, names, character_id)}"
        elif do == 'ignore_colour':
            _need(action, 'colour')
            api.ignore_slot_in(conn, run['id'], slot_of(action['colour']), api.SlotIgnored(ignored=True))
            summary = f"Ignored colour {action['colour']} (not a person who matters)"
        elif do == 'remove_box':
            _need(action, 'frame', 'colour')
            frame = frame_of(action['frame'])
            if frame.get('mirror'):
                raise Refused('F1 mirrors the first frame; remove the first-frame box instead')
            api.delete_box_in(conn, box_of(frame, action['colour'])['id'])
            summary = f"Removed colour {action['colour']}'s box on {action['frame']}"
        elif do == 'recolour':
            _need(action, 'frame', 'colour', 'to')
            frame = frame_of(action['frame'])
            api.move_box_to_slot_in(conn, box_of(frame, action['colour'])['id'], api.TargetBoxSlot(slot=slot_of(action['to'])))
            summary = f"Moved {action['frame']}'s colour {action['colour']} box to colour {action['to']}"
        elif do == 'move_box':
            _need(action, 'frame', 'colour', 'xyxy')
            frame = frame_of(action['frame'])
            api.move_box_in(conn, box_of(frame, action['colour'])['id'], api.TargetBoxUpdate(box=tuple(_xyxy(action['xyxy'], frame.get('image_size') or [1280, 720]))))
            summary = f"Moved colour {action['colour']}'s box on {action['frame']}"
        elif do == 'add_box':
            _need(action, 'frame', 'xyxy')
            frame = frame_of(action['frame'])
            colour = str(action.get('colour') or 'new').strip().lower()
            if colour.isdigit() and 1 <= int(colour) <= target_tracking.MAX_SLOTS and int(colour) - 1 not in slots:
                colour = 'new'  # EP5_FIXES E1: an unused colour number opens that colour
                wanted = int(str(action['colour']).strip()) - 1
            else:
                wanted = None
            if colour == 'new':  # a new colour (a person no colour follows yet); the tab's own default would reuse a free colour
                slot = wanted if wanted is not None else next((number for number in range(target_tracking.MAX_SLOTS) if number not in slots), None)
                if slot is None:
                    raise Refused('Every colour is already in use; add the box to an existing colour')
                conn.execute("INSERT OR IGNORE INTO target_slots(run_id,slot,origin) VALUES (?,?,'appeared')", (run['id'], slot))
                slots[slot] = {'slot': slot, 'ignored': False}
            else:
                slot = slot_of(action['colour'])
            made = api.add_box_in(conn, run['id'], api.TargetBoxCreate(frame_ordinal=frame['ordinal'], box=tuple(_xyxy(action['xyxy'], frame.get('image_size') or [1280, 720])), slot=slot))
            summary = f"Added a box on {action['frame']} (colour {made['slot'] + 1})"
        elif do in ('promote', 'reject', 'split'):
            _need(action, 'candidate')
            raw = str(action.get('colour') or '').strip()
            if do == 'promote' and raw.isdigit() and 1 <= int(raw) <= target_tracking.MAX_SLOTS and int(raw) - 1 not in slots:
                # EP5_FIXES E1, as for add_box: an unused colour number opens that colour
                slot = int(raw) - 1
                conn.execute("INSERT OR IGNORE INTO target_slots(run_id,slot,origin) VALUES (?,?,'appeared')", (run['id'], slot))
                slots[slot] = {'slot': slot, 'ignored': False}
            else:
                slot = slot_of(action['colour']) if raw else None
            api.decide_candidate_in(conn, run['id'], str(action['candidate']), api.CandidateDecision(action=do, slot=slot))
            summary = f"{do.title()} candidate {str(action['candidate'])[:8]}"
        elif do == 'merge':
            _need(action, 'colour', 'into')
            api.merge_slot_in(conn, run['id'], slot_of(action['colour']), api.TargetSlotMerge(into=slot_of(action['into'])))
            summary = f"Merged colour {action['colour']} into colour {action['into']}"
        else:
            raise Refused(f"Unknown targets action '{do}'; use reviewed, name_colour, ignore_colour, remove_box, recolour, move_box, add_box, "
                          "promote, reject, split or merge")
    except HTTPException as exc:
        raise Refused(str(exc.detail)) from None
    return _log(conn, ctx, kind=KIND_EDITS, table='target_detection_runs', target=run['id'], before=before,
                after=snapshot(conn, 'target_detection_runs', run['id']), why=action.get('why'), summary=summary,
                evidence={'action': do, **({'colour': int(action['colour'])} if str(action.get('colour') or '').isdigit() else {}),
                          **({'character_id': named_id} if named_id else {})})


def reviewer_named_colours(conn, run_id):
    """Colours of a Target-frames run whose manual name the review agent gave (live ``name_colour`` decisions on the cut).
    Matched by character, not by colour number: Detect again renumbers colours and carries manual names onto new ones.
    Their names are stored like the person's (so Detect again keeps them) but stay the agent's to correct."""
    run = conn.execute('SELECT cut_id FROM target_detection_runs WHERE id=?', (run_id,)).fetchone()
    if not run:
        return set()
    named = set()
    for row in conn.execute("""SELECT evidence_json,summary FROM agent_decisions WHERE cut_id=? AND target_table='target_detection_runs' AND tier=?
            AND kind=? AND undone_at IS NULL AND overridden_at IS NULL""", (run['cut_id'], TIER, KIND_EDITS)):
        evidence = _load(row['evidence_json'], {}) or {}
        if evidence.get('action') != 'name_colour':
            continue
        if evidence.get('character_id'):
            named.add(evidence['character_id'])
        elif row['summary']:  # decisions written before the id was recorded: "Named colour N <title>"
            title = row['summary'].split(' ', 3)[-1]
            found = conn.execute("SELECT id FROM context_items WHERE kind='character' AND title=? AND project_id=(SELECT e.project_id FROM cuts c JOIN episodes e ON e.id=c.episode_id WHERE c.id=?)",
                                 (title, run['cut_id'])).fetchone()
            if found:
                named.add(found[0])
    if not named:
        return set()
    return {row['slot'] + 1 for row in conn.execute("""SELECT slot,character_context_id FROM target_slots WHERE run_id=? AND label_source='manual'""",
                                                     (run_id,)) if row['character_context_id'] in named}


def _current_id(conn, line_id):
    """The current revision of a line id (a rewrite or a retime makes a new row; a batch keeps the id it was given)."""
    for _ in range(50):
        row = conn.execute('SELECT superseded_by FROM transcript_segments WHERE id=?', (line_id,)).fetchone()
        if not row or not row['superseded_by']:
            return line_id
        line_id = row['superseded_by']
    return line_id


def _line_refs(lines, values, conn=None):
    """Lines by handle (L1…, as numbered now) or by id; with ``conn`` an id that was revised since resolves to its current
    revision, so a batch's ids stay valid however many lines were added, split or rewritten before (Episode 4 cut 10: a
    line added in cut 9 renumbered cut 10's lines and "rewrite L1" hit the added one)."""
    found = []
    for value in values if isinstance(values, (list, tuple)) else [values]:
        text = str(value or '').strip()
        if text.upper().startswith('L') and text[1:].isdigit() and 1 <= int(text[1:]) <= len(lines):
            found.append(lines[int(text[1:]) - 1])
            continue
        if conn is not None and not any(item["id"] == text for item in lines):
            text = _current_id(conn, text)
        line = next((item for item in lines if item['id'] == text), None)
        if line is None:
            raise Refused(f'"{text}" is not a line of this cut (L1 to L{len(lines)})')
        found.append(line)
    return list({line['id']: line for line in found}.values())


def _katakana(text):
    return ''.join(chr(ord(ch) + 0x60) if 'ぁ' <= ch <= 'ゖ' else ch for ch in text)


def says_name(conn, character_id, text):
    """True when ``text`` holds one of the character's names (glossary spelling or reading, either kana, or a part of the
    title of three letters or more)."""
    if not character_id or not text:
        return False
    names = set()
    for spelling, reading in conn.execute('SELECT spelling,reading FROM project_name_glossary WHERE character_context_id=?', (character_id,)):
        names |= {value for value in (spelling, reading, _katakana(reading or '')) if value}
    title = conn.execute('SELECT title FROM context_items WHERE id=?', (character_id,)).fetchone()
    if title and not unregistered.TITLE.match(title[0]):
        names |= {part for part in title[0].split() if len(part) >= 3}
    lowered = text.lower()
    return any(len(name) >= 2 and name.lower() in lowered for name in names)


def _voice_action(conn, ctx, action):
    from . import cut_readiness, review_agent_lines
    cut = ctx['cut']
    do = action['do']
    if do in review_agent_lines.LINE_ACTIONS:
        if 'language' not in ctx:
            ctx['language'] = review_agent_lines.spoken_language(conn, cut['episode_id'])['language']
        return review_agent_lines.line_action(conn, ctx, action, ctx['language'])
    _need(action, 'lines')
    lines = _line_refs(current_lines(conn, cut['episode_id'], cut['start_time'], cut['end_time']), action['lines'], conn)
    person = [line for line in lines if review_agent_lines.by_person(line)]
    if person:
        raise Refused('The person fixed ' + ', '.join(f'"{line["text"][:20]}"' for line in person) + ' (words, times or speaker): lines the person '
                      'touched stay exactly as they are')
    if do == 'speaker':
        _need(action, 'character')
        character_id = resolve_character(conn, cut['project_id'], cut['episode_id'], action['character'], cut=cut, action=action)
        source, confidence = agent_log.AGENT, 'high'
        if character_id not in scene_cast(conn, cut) and character_id not in narrators(conn, cut['episode_id']) \
                and not unregistered.is_card(_name(conn, ctx['names'], character_id) or ''):
            # EP5_FIXES B2: nobody sees them in this scene, so the voice comes from somewhere else (off screen, a phone, a
            # memory); attribution_said alone gave whole scenes to absent characters
            if not action.get('off_screen') or len(str(action.get('why') or '').strip()) < 12:
                raise Refused(f"{_name(conn, ctx['names'], character_id)} is not boxed on this cut or the two on each side. If the "
                              'voice really is theirs (off screen, a phone, a memory), send "off_screen": true and say in "why" where '
                              'the voice comes from; otherwise give the line to someone in the scene')
        addressed = [line for line in lines if says_name(conn, character_id, line['text'])]
        if addressed and not action.get('says_own_name'):
            raise Refused(f"{', '.join(repr(line['text'][:30]) for line in addressed)} says {_name(conn, ctx['names'], character_id)}'s name: "
                          'people rarely say their own name, so this is usually someone talking to them. Give it to the other person in the '
                          'scene, or send "says_own_name": true if you heard them say it about themselves.')
    elif do == 'leave':
        character_id, source, confidence = None, cut_readiness.LEFT_UNKNOWN, None
    else:
        raise Refused(f"Unknown voices action '{do}'; use speaker, leave, retime, split, merge or rewrite")
    made = []
    columns = voice_resolver.COLUMNS.replace(' ', '').split(',')
    for line in lines:
        row = dict(conn.execute(f'SELECT {voice_resolver.COLUMNS} FROM transcript_segments WHERE id=?', (line['id'],)).fetchone())
        keep = row['character_context_id'] if do == 'leave' else character_id
        if do == 'speaker' and row['character_context_id'] == character_id and row['speaker_source'] == source:
            continue
        evidence = _load(row['evidence_json'], {}) or {}
        evidence['reviewer'] = {'run_id': ctx['run_id'], 'why': str(action.get('why') or '')[:500], **({'model': ctx['model']} if ctx.get('model') else {})}
        if do == 'leave':
            evidence['left_unknown'] = {'note': str(action.get('why') or 'review agent')[:500]}
        new_id = str(uuid.uuid4())
        values = {**row, 'id': new_id, 'parent_id': row['id'], 'character_context_id': keep, 'speaker_source': source, 'confidence': confidence,
                  'evidence_json': json.dumps(evidence, ensure_ascii=False)}
        conn.execute(f"INSERT INTO transcript_segments ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})", [values[key] for key in columns])
        conn.execute('UPDATE transcript_segments SET superseded_by=? WHERE id=?', (new_id, row['id']))
        made.append((row, new_id))
    if not made:
        raise Refused('Those lines already say that')
    changed = [row for row, _ in made if row['character_context_id'] != (character_id if do == 'speaker' else row['character_context_id'])]
    if changed:  # the agent corrects in the person's place, so results built on the old speaker turn stale like after the person's edit
        structured_results.speaker_changed(conn, cut['episode_id'], min(row['start_time'] for row in changed), max(row['end_time'] for row in changed))
    who = _name(conn, ctx['names'], character_id) if do == 'speaker' else 'unknown (kept as it is)'
    text = ' / '.join(row['text'][:24] for row, _ in made)
    return _log(conn, ctx, kind=KIND_LINES, table='transcript_segments', target=made[0][0]['id'],
                before={'rows': [{'id': row['id'], 'character_context_id': row['character_context_id'], 'speaker_source': row['speaker_source']} for row, _ in made]},
                after={'character_context_id': character_id, 'speaker_source': source, 'rows': [{'id': new_id, 'source_id': row['id']} for row, new_id in made]},
                why=action.get('why'), summary=f'Gave {len(made)} line(s) to {who}: "{text}"'[:500])


def _review_actions(conn, ctx, actions):
    """All answers of one cut in one decision (the saved answers are one text)."""
    cut = ctx['cut']
    review = review_decisions._review(conn, cut['id'])
    if not review:
        raise Refused('This cut has no consistency review yet; evaluate the block first')
    questions = review['content'].get('questions') or []
    by_id = {question['id']: question for question in review_decisions.asked(questions)}
    answers = review_answers.saved_answers(conn, cut['id'])
    picks, refused = [], []
    for action in actions:
        do = str(action.get('do') or 'answer').lower()
        question = by_id.get(str(action.get('question') or ''))
        answered = question is not None and review_decisions.selection(answers, question, questions) is not None
        if question is None:
            refused.append((action, f"{action.get('question')} is not an open question of this cut's review ({', '.join(by_id) or 'none'})"))
        elif do not in ('answer', 'change', 'answer_text'):
            refused.append((action, f'Unknown review action "{do}"; use answer (option), change (option, for an answer an agent wrote) or answer_text (text)'))
        elif do == 'change' and not answered:
            refused.append((action, f"{question['id']} is not answered yet: use answer"))
        elif do == 'change' and not review_decisions.written_by_agent(conn, cut['id'], question, answers, questions):
            # EP5_FIXES C3: the person's answer is their last word
            refused.append((action, f"{question['id']} was answered by the person; their answer stays"))
        elif do != 'change' and answered:
            refused.append((action, f"{question['id']} is already answered" + (' (by an agent: use change to correct it)'
                                                                               if review_decisions.written_by_agent(conn, cut['id'], question, answers, questions) else '')))
        elif do == 'answer_text':
            text = ' '.join(str(action.get('text') or '').split())
            if len(text) < 3 or len(str(action.get('why') or '').strip()) < 8:
                refused.append((action, 'answer_text needs text (the answer, a complete statement) and why: no option fits'))
            else:
                picks.append({'question': question, 'option': None, 'text': text[:240], 'why': action.get('why')})
        elif not action.get('option') or review_decisions.option_text(question, action['option']) is None:
            refused.append((action, f"{question['id']} has options {', '.join(str(o.get('id')) for o in question.get('options') or [])}"))
        else:
            picks.append({'question': question, 'option': action['option'], 'why': action.get('why'), **({'replace': True} if do == 'change' else {})})
    decision = None
    if picks:
        decision = review_decisions.apply_answers(conn, episode_id=cut['episode_id'], cut_id=cut['id'], result_id=review['id'], questions=questions,
                                                  picks=picks, tier=TIER, run_id=ctx['run_id'], model=ctx.get('model'), note=ctx.get('note'))
    return decision, [pick for pick in picks], refused


LIVE_MINUTES = 10  # EP5_FIXES B4: a running review run active this recently owns its cuts


def run_cuts(policy):
    """The editor's cut numbers a run owns: ``[(first, last)]`` from a block's from/to or a session's ``cuts``; [] for the episode."""
    if policy.get('from_cut') and policy.get('to_cut'):
        return [(int(policy['from_cut']), int(policy['to_cut']))]
    return [tuple(pair) for pair in policy.get('cuts') or []]


def live_runs(conn, episode_id, exclude=None):
    """Running review agent runs of the episode active in the last ``LIVE_MINUTES`` with the cuts they own."""
    found = []
    for row in conn.execute(f"""SELECT id,agent,policy_json,COALESCE(active_at,started_at) AS active FROM agent_runs
            WHERE episode_id=? AND status='running' AND COALESCE(active_at,started_at) >= datetime('now','-{LIVE_MINUTES} minutes')""",
                            (episode_id,)).fetchall():
        policy = _load(row['policy_json'], {}) or {}
        if row['id'] == exclude or policy.get('tier') != TIER:
            continue
        found.append({'id': row['id'], 'agent': row['agent'], 'cuts': run_cuts(policy), 'active': row['active']})
    return found


def _ranges_text(pairs):
    return ', '.join(f'{a}' if a == b else f'{a}-{b}' for a, b in pairs) or 'the whole episode'


def overlapping_run(conn, episode_id, pairs, exclude=None):
    """Another live run that owns cuts overlapping ``pairs`` (empty = the whole episode), else None. A session over the whole
    episode owns nothing: it only cannot write where another owns."""
    for run in live_runs(conn, episode_id, exclude):
        if run['cuts'] and (not pairs or any(a <= d and c <= b for a, b in pairs for c, d in run['cuts'])):
            return run
    return None


def check_owner(conn, cut, run_id, seen=None):
    """EP5_FIXES B4: another agent's live run owns this cut, or changed it after this agent read it: refuse.

    Only another run's decisions count: the app's own rules (a review accepting an emotion, a settled reading) write
    decisions without a run, and each action checks what it changes itself (Ep 6 cut 3: a re-run review's accepted
    emotion refused an answer to another question as "changed by another agent")."""
    number = cut['cut_index'] + 1
    for run in live_runs(conn, cut['episode_id'], exclude=run_id):
        if run['cuts'] and any(a <= number <= b for a, b in run['cuts']):
            raise Refused(f"Cut {number} belongs to another agent's session ({run['agent'] or 'agent'}, cuts {_ranges_text(run['cuts'])}); "
                          'leave it to them and work on your own cuts')
    if seen is not None:
        changed = conn.execute("""SELECT d.created_at,r.agent FROM agent_decisions d LEFT JOIN agent_runs r ON r.id=d.run_id
            WHERE d.cut_id=? AND d.run_id IS NOT NULL AND d.run_id<>COALESCE(?,'') AND d.undone_at IS NULL
              AND d.created_at > datetime(?, 'unixepoch') ORDER BY d.created_at DESC LIMIT 1""",
                               (cut['id'], run_id, float(seen))).fetchone()
        if changed:
            raise Refused(f"Cut {number} was changed by {changed['agent'] or 'another agent'} after you read it: read it again "
                          'before deciding (your answer was about what it showed before)')


def apply(conn, cut_id, surface, actions, *, run_id=None, model=None, dry_run=False, seen=None):
    """Apply ``actions`` (``[{do, …, why}]``) on one surface of one cut in the caller's write transaction.

    Each action runs in its own savepoint: one refusal never undoes the others. Returns ``{applied, refused}``; with
    ``dry_run`` the caller rolls the transaction back (the result shows exactly what would happen)."""
    if surface not in SURFACES:
        raise Refused(f'surface must be one of {", ".join(SURFACES)}')
    if not isinstance(actions, list) or not actions:
        raise Refused('Give a list of actions')
    if len(actions) > 40:
        raise Refused('At most 40 actions per call')
    cut = cut_row(conn, cut_id)
    if run_id and not conn.execute('SELECT 1 FROM agent_runs WHERE id=? AND episode_id=?', (run_id, cut['episode_id'])).fetchone():
        raise Refused('That agent run is not one of this episode')
    if any(first <= cut['cut_index'] <= last for first, last, _id, _title in sequence_ranges(conn, cut['episode_id'])):
        raise Refused('This cut belongs to a sequence; the review agent leaves sequenced cuts alone')
    check_owner(conn, cut, run_id, seen)
    if run_id and not dry_run:
        conn.execute('UPDATE agent_runs SET active_at=CURRENT_TIMESTAMP WHERE id=?', (run_id,))
    ctx = {'cut': cut, 'run_id': run_id, 'model': model, 'names': names_by_id(conn, cut['project_id'])}
    applied, refused = [], []
    if surface == 'review':
        decision, picks, rejects = _review_actions(conn, ctx, actions)
        refused = [{'action': action, 'reason': reason} for action, reason in rejects]
        applied = [{'action': {'do': 'change' if pick.get('replace') else 'answer', 'question': pick['question']['id'],
                               **({'option': pick['option']} if pick.get('option') else {'text': pick.get('text')})}, 'decision_id': decision}
                   for pick in picks] if decision else []
    else:
        handler = {'characters': _character_action, 'targets': _target_action, 'voices': _voice_action}[surface]
        before = first_frame_people(conn, cut['id']) if surface == 'characters' else set()
        # EP5_FIXES E2: B1, B2… mean the boxes of the packet the request was written from, whatever an earlier action
        # of the same request removed or added
        handles = {f'B{index}': box['id'] for index, box in enumerate(first_frame(conn, cut['id'])[2], 1)} if surface == 'characters' else {}
        conn.execute('SAVEPOINT reviewer_request')
        for action in actions:
            action = flatten_action(action)
            if not isinstance(action, dict) or not action.get('do'):
                refused.append({'action': action, 'reason': f'Each action is an object with "do", e.g. {EXAMPLE[surface]}'})
                continue
            alias = ACTION_ALIASES[surface].get(str(action['do']).lower())
            if alias:  # the other surface's name for the same action (live run 9 sent add_box to the first frame)
                action = {**action, 'do': alias}
            for alias in ('box', 'bbox', 'rect'):  # a rectangle given under another name (a box handle B1 stays a handle)
                if 'xyxy' not in action and isinstance(action.get(alias), (list, tuple)):
                    action = {**{k: v for k, v in action.items() if k != alias}, 'xyxy': list(action[alias])}
            given = action
            if isinstance(action.get('box'), str) and action['box'].strip().upper() in handles:
                action = {**action, 'box': handles[action['box'].strip().upper()]}
            conn.execute('SAVEPOINT reviewer_action')
            try:
                decision = handler(conn, ctx, action)
            except (Refused, KeyError) as exc:
                conn.execute('ROLLBACK TO reviewer_action')
                reason = str(exc.args[0]) if exc.args else 'refused'
                if given is not action:
                    reason = reason.replace(f'"{action["box"]}" is not a box of this cut (use B1, B2…)', f'{given["box"]} was already removed by this request')
                refused.append({'action': given, 'reason': reason})
            else:
                applied.append({'action': given, 'decision_id': decision})
            conn.execute('RELEASE reviewer_action')
        dropped = _dropped_identities(conn, cut, before, actions) if surface == 'characters' and applied else []
        if dropped:
            # Continuity: a request that takes a character off this cut while the cuts around still show them is undone
            # whole (live run 8 renamed Kippei "Natsumi" in the middle of a scene from a hair-colour description).
            conn.execute('ROLLBACK TO reviewer_request')
            reason = (f"These changes take {', '.join(dropped)} off this cut, but the cuts around it show "
                      f"{'them' if len(dropped) > 1 else 'that character'} in the same scene. Keep the name on the matching box. "
                      f'If you looked and this cut really does not show them, send the same actions with "not_these": {json.dumps(dropped)} '
                      'on one of them and say in "why" what the picture shows instead. Hair colour alone never decides between cast members.')
            refused.extend({'action': item['action'], 'reason': reason} for item in applied)
            applied = []
        conn.execute('RELEASE reviewer_request')
    if applied:
        agent_log.settle(conn, cut['episode_id'])
    return {'cut': cut['cut_index'] + 1, 'surface': surface, 'dry_run': bool(dry_run), 'applied': applied, 'refused': refused}


# --- sheets ------------------------------------------------------------------------------------------------------------------

def _encode(image):
    import cv2
    ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError('could not encode the sheet')
    return encoded.tobytes()


def _grid(tiles, columns=3):
    import cv2
    import numpy as np
    height, width = tiles[0].shape[:2]
    tiles = [cv2.resize(tile, (width, height)) for tile in tiles]
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack([np.pad(tile, ((0, 4), (0, 4), (0, 0))) for tile in tiles[i:i + columns]]) for i in range(0, len(tiles), columns)]
    return np.vstack(rows)


def characters_sheet(conn, cut_id):
    """The first frame with every box numbered (B1…), each crop, and for each box the person's own example of its top
    candidates: the picture a vision model or a person compares faces on."""
    import cv2
    import numpy as np
    cut = cut_row(conn, cut_id)
    data, frame, boxes = first_frame(conn, cut_id)
    if not frame:
        raise ValueError('This cut has no first-frame detection')
    image = np.array(character_decisions._frame_at(conn, cut['episode_id'], frame['time'], 960))
    size = frame.get('image_size') or [1280, 720]
    scale = image.shape[1] / size[0]
    whole = image.copy()
    for number, box in enumerate(boxes, 1):
        b = box['box']
        colour = character_decisions.SLOT_COLOURS[(number - 1) % len(character_decisions.SLOT_COLOURS)]
        cv2.rectangle(whole, (int(b[0] * scale), int(b[1] * scale)), (int(b[2] * scale), int(b[3] * scale)), colour, 2)
        cv2.putText(whole, f'B{number}', (int(b[0] * scale) + 3, int(b[1] * scale) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(whole, f'B{number}', (int(b[0] * scale) + 3, int(b[1] * scale) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)
    rows = [whole]
    names = names_by_id(conn, cut['project_id'])
    examples = {}
    for number, box in enumerate(boxes[:character_decisions.SHEET_ROWS], 1):
        tiles = [character_decisions._label(character_decisions._crop(image, box['box'], size), f"B{number} {box.get('character_name') or '?'}")]
        for entry in [item for item in box.get('candidates') or [] if isinstance(item, dict) and item.get('character_id')][:3]:
            cid = entry['character_id']
            if cid not in examples:
                example = character_decisions._example_box(conn, cid)
                tile = None
                if example:
                    shot = next((f for f in _load(example['frames_json'], []) if f.get('position') == 'first'), None)
                    if shot:
                        try:
                            tile = character_decisions._crop(character_decisions._frame_at(conn, example['episode_id'], shot['time'], 640),
                                                             _load(example['box_json']), shot.get('image_size') or [1280, 720])
                        except RuntimeError:
                            tile = None
                examples[cid] = tile
            tile = examples[cid].copy() if examples[cid] is not None else np.zeros((200, 200, 3), dtype=np.uint8)
            tiles.append(character_decisions._label(tile, f"{names.get(cid, '?')} {float(entry.get('score') or 0):.2f}"))
        row = np.hstack([np.pad(tile, ((0, 0), (0, 4), (0, 0))) for tile in tiles])
        if row.shape[1] < whole.shape[1]:
            row = np.pad(row, ((0, 0), (0, whole.shape[1] - row.shape[1]), (0, 0)))
        rows.append(row[:, :whole.shape[1]] if row.shape[1] > whole.shape[1] else row)
    width = max(row.shape[1] for row in rows)
    return _encode(np.vstack([np.pad(row, ((0, 4), (0, width - row.shape[1]), (0, 0))) for row in rows]))


def targets_sheet(conn, cut_id, *, all_frames=False):
    """F1 (the opening) and each flagged frame (or every frame) with each colour's box numbered as in the Target frames
    tab and its name, and the unassigned crops in grey."""
    import cv2
    import numpy as np
    cut = cut_row(conn, cut_id)
    state = _target_state(cut_id, conn) or {}
    run = state.get('run')
    if not run:
        raise ValueError('This cut has no Target frames run')
    names = names_by_id(conn, cut['project_id'])
    slots = {slot['slot']: slot for slot in run.get('slots') or []}
    boxes, candidates = defaultdict(list), defaultdict(list)
    for box in run.get('detections') or []:
        boxes[box['frame_ordinal']].append(box)
    for candidate in run.get('candidates') or []:
        candidates[candidate.get('frame_ordinal')].append(candidate.get('box'))
    tiles = []
    for index, frame in enumerate(run.get('frames') or [], 1):
        flags = sorted(((frame.get('review') or {}).get('flags') or {}).keys())
        if not all_frames and index != 1 and not flags:
            continue
        if len(tiles) >= 12:
            break
        image = np.array(character_decisions._frame_at(conn, cut['episode_id'], frame['time'], 480))
        size = frame.get('image_size') or [1280, 720]
        scale = image.shape[1] / size[0]
        for box in boxes.get(frame['ordinal'], []):
            slot = slots.get(box['slot']) or {}
            if slot.get('ignored'):
                continue
            b = box['box']
            colour = character_decisions.SLOT_COLOURS[box['slot'] % len(character_decisions.SLOT_COLOURS)]
            cv2.rectangle(image, (int(b[0] * scale), int(b[1] * scale)), (int(b[2] * scale), int(b[3] * scale)), colour, 2)
            cv2.putText(image, f"{box['slot'] + 1} {names.get(slot.get('character_context_id'), '?')}"[:22],
                        (int(b[0] * scale) + 2, int(b[1] * scale) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)
        for b in candidates.get(frame['ordinal'], []):
            if b:
                cv2.rectangle(image, (int(b[0] * scale), int(b[1] * scale)), (int(b[2] * scale), int(b[3] * scale)), (160, 160, 160), 1)
        tiles.append(character_decisions._label(image, f"F{index} {','.join(flags) if flags else ('opening' if index == 1 else '')}"))
    if not tiles:
        raise ValueError('No frame to show')
    return _encode(_grid(tiles))


def voices_sheet(conn, cut_id):
    """Per line of the cut (L1…, at most 8): three frames over it (start, middle, end) with its text and speaker."""
    import numpy as np
    cut = cut_row(conn, cut_id)
    names = names_by_id(conn, cut['project_id'])
    lines = current_lines(conn, cut['episode_id'], cut['start_time'], cut['end_time'])
    if not lines:
        raise ValueError('No line overlaps this cut')
    rows = []
    for number, line in enumerate(lines[:8], 1):
        start, end = max(line['start_time'], cut['start_time']), min(line['end_time'], cut['end_time'] - 0.01)
        tiles = []
        for k, moment in enumerate((start, (start + end) / 2, end)):
            try:
                tile = np.array(character_decisions._frame_at(conn, cut['episode_id'], moment, 320))
            except RuntimeError:
                tile = np.zeros((180, 320, 3), dtype=np.uint8)
            if k == 0:
                speaker = names.get(line['character_context_id']) if line['character_context_id'] else '?'
                tile = character_decisions._label(tile, f'L{number} {speaker}')
            tiles.append(tile)
        height = max(tile.shape[0] for tile in tiles)
        rows.append(np.hstack([np.pad(tile, ((0, height - tile.shape[0]), (0, 4), (0, 0))) for tile in tiles]))
    width = max(row.shape[1] for row in rows)
    return _encode(np.vstack([np.pad(row, ((0, 4), (0, width - row.shape[1]), (0, 0))) for row in rows]))


SHEETS = {'characters': characters_sheet, 'targets': targets_sheet, 'voices': voices_sheet}


def audio_clip(conn, cut_id, start=None, end=None, pad=0.0):
    """WAV bytes (16 kHz mono) of a span of the cut, clip seconds; the episode's audio.wav, else the original's sound."""
    import subprocess
    import tempfile
    from pathlib import Path

    from . import media
    cut = cut_row(conn, cut_id)
    episode = conn.execute('SELECT project_id,original_ext FROM episodes WHERE id=?', (cut['episode_id'],)).fetchone()
    folder = media.episode_dir(episode['project_id'], cut['episode_id'])
    source = folder / 'audio.wav'
    if not source.is_file():
        source = folder / f"original{episode['original_ext']}"
    if not source.is_file():
        raise ValueError('The episode has no audio')
    begin = cut['start_time'] + (float(start) if start is not None else 0.0) - float(pad or 0)
    finish = cut['start_time'] + (float(end) if end is not None else cut['end_time'] - cut['start_time']) + float(pad or 0)
    begin, finish = max(0.0, begin), max(begin + 0.1, finish)
    if finish - begin > 60.0:
        raise ValueError('At most 60 s of audio per call')
    with tempfile.TemporaryDirectory(prefix='review-agent-audio-') as tmp:
        target = Path(tmp) / 'clip.wav'
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-ss', f'{begin:.3f}', '-t', f'{finish - begin:.3f}',
                        '-i', str(source), '-vn', '-ac', '1', '-ar', '16000', str(target)], check=True, timeout=60)
        return target.read_bytes()


from . import review_agent_lines  # noqa: E402,F401  (registers the undo of line edits and voice references)
