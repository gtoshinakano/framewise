#!/usr/bin/env python3
"""MCP server (stdio, stdlib only) for the Framewise review agent: the person's checks on a block of cuts.

Tools wrap three things:
* the Framewise API (``FRAMEWISE_URL``): blocks, block status, per-cut packets and sheets, undoable actions, queueing;
* ComfyUI on the RTX (``COMFY_URL``, ``comfy_tools.py``): people detection, face check, vocal activity;
* a vision model on OpenRouter (``FW_LOOK_MODEL``, default qwen/qwen4-35b-a3b) for ``framewise_look``, because the
  deciding model may be text-only (upstage/solar-mini-4-5 is): it asks a question about a sheet or a frame and reads
  the answer.

Run by OMP from the ``framewise-review`` profile (scripts/review-agent/setup-profile.sh). To add a tool: write a function
``tool_<name>(args)`` returning a dict, and add its entry to ``TOOLS`` (name, description, JSON schema).
Docs: docs/review-agent.md.
"""
import base64
import json
import os
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_tools  # noqa: E402

def _env_from_repo(name):
    """A value from the repo's .env when the client did not pass it (the OpenRouter key; never printed)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '.env')
    try:
        for line in open(path, encoding='utf-8'):
            if line.startswith(name + '='):
                os.environ.setdefault(name, line.split('=', 1)[1].strip().strip('"').strip("'"))
    except OSError:
        pass


_env_from_repo('OPENROUTER_API_KEY')
FRAMEWISE = os.environ.get('FRAMEWISE_URL', 'http://chopper.local:8080').rstrip('/')
LOOK_MODEL = os.environ.get('FW_LOOK_MODEL', 'qwen/qwen4-35b-a3b')
AGENT_MODEL = os.environ.get('FW_AGENT_MODEL', 'upstage/solar-mini-4-5')
OPENROUTER = 'https://openrouter.ai/api/v1/chat/completions'
PROTOCOL = '2025-06-18'
STATE = {'episode': None, 'from_cut': None, 'to_cut': None, 'run_id': None, 'cuts': {}, 'look_cost': 0.0, 'looks': 0,
         'looks_at': {}, 'refusals': {}, 'heard': set(), 'finish_refused': 0, 'compared': {}}
# Budgets that keep a stuck session from circling (live run 4: 466 looks at five frames, F1 marked reviewed 15 times).
LOOKS_PER_FRAME = int(os.environ.get('FW_LOOKS_PER_FRAME', '4'))
LOOKS_PER_BLOCK = int(os.environ.get('FW_LOOKS_PER_BLOCK', '120'))
SAME_REFUSAL = 2
GUARD_THRESHOLD = float(os.environ.get('FW_GUARD_THRESHOLD', '0.3'))  # the two-people check: lower than a look, a refusal is cheap
PLACES = {'characters': '/analysis/characters', 'targets': '/analysis/target-frames', 'voices': '/analysis', 'review': '/analysis'}


class ToolError(Exception):
    pass


# --- Framewise API ------------------------------------------------------------------------------------------------------------

def api(method, path, body=None, params=None, raw=False, timeout=120):
    query = ('?' + urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None})) if params else ''
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(FRAMEWISE + path + query, data=data, method=method, headers={'Content-Type': 'application/json'} if data else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        text = exc.read().decode('utf-8', 'replace')
        try:
            text = json.loads(text).get('detail', text)
        except ValueError:
            pass
        raise ToolError(f'Framewise {exc.code}: {text if isinstance(text, str) else json.dumps(text)[:600]}') from None
    except (urllib.error.URLError, OSError) as exc:
        raise ToolError(f'Framewise at {FRAMEWISE} is not reachable: {exc}') from None
    return payload if raw else (json.loads(payload) if payload else {})


def episode_id(args):
    value = args.get('episode') or STATE['episode']
    if not value:
        raise ToolError('Name the episode (its id from framewise_episodes), or start a block first')
    if len(str(value)) < 30:  # a title fragment such as "Episode 3"
        matches = [item for item in episodes() if str(value).lower() in item['name'].lower()]
        if len(matches) != 1:
            raise ToolError(f'"{value}" matches {len(matches)} episodes; use the id from framewise_episodes')
        return matches[0]['id']
    return value


def episodes():
    return [{'id': item['id'], 'name': f"{project.get('title')} / {item.get('title')}", 'status': item.get('status')}
            for project in api('GET', '/api/projects') for item in project.get('episodes') or []]


def cut_map(episode):
    if episode not in STATE['cuts']:
        data = api('GET', f'/api/episodes/{episode}')
        STATE['cuts'][episode] = {cut['cut_index'] + 1: cut['id'] for cut in data.get('cuts') or [] if cut.get('active', 1)}
    return STATE['cuts'][episode]


def cut_id(args):
    value = args.get('cut')
    if value in (None, ''):
        raise ToolError('Name the cut: its number in the episode (e.g. 12) or its id')
    text = str(value).strip()
    if len(text) > 30:
        return text
    if not text.isdigit():
        raise ToolError(f'"{text}" is not a cut number')
    episode = episode_id(args)
    found = cut_map(episode).get(int(text))
    if not found:
        STATE['cuts'].pop(episode, None)
        found = cut_map(episode).get(int(text))
    if not found:
        raise ToolError(f'Cut {text} is not an active cut of this episode')
    if STATE['from_cut'] and not (STATE['from_cut'] <= int(text) <= STATE['to_cut']) and not args.get('outside_block'):
        raise ToolError(f"Cut {text} is outside the block {STATE['from_cut']}-{STATE['to_cut']}; pass outside_block=true to read it anyway")
    return found


def link(episode, cut, place='analysis'):
    return f"{FRAMEWISE}/#/episode/{episode}/cut/{cut}{PLACES.get(place, '/analysis')}"


# --- vision -----------------------------------------------------------------------------------------------------------------

def look(images, question, context=''):
    key = os.environ.get('OPENROUTER_API_KEY')
    if not key:
        raise ToolError('OPENROUTER_API_KEY is not set for the MCP server, so nothing can look at pictures')
    content = [{'type': 'text', 'text': (context + '\n\n' if context else '') + question}]
    for image in images:
        content.append({'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(image).decode()}})
    system = ('You are the eyes of a reviewer who cannot see. Answer only what the picture shows, briefly and concretely: count people, '
              'say screen-left/right, hair, clothes, face visible or not, who looks at whom. Say "cannot tell" when the picture does not show it. '
              'Never guess a name you cannot confirm from the reference crops or the description you were given.')
    body = {'model': LOOK_MODEL, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}],
            'max_tokens': 700, 'temperature': 0.2, 'reasoning': {'effort': 'low'}, 'usage': {'include': True}}
    request = urllib.request.Request(OPENROUTER, data=json.dumps(body).encode(), headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                answer = json.loads(response.read())
            text = ((answer.get('choices') or [{}])[0].get('message') or {}).get('content') or ''
            if text.strip():
                cost = float((answer.get('usage') or {}).get('cost') or 0)
                STATE['look_cost'] += cost
                STATE['looks'] += 1
                return text.strip(), cost
            last = 'the vision model answered nothing'
        except urllib.error.HTTPError as exc:
            last = f'{exc.code} {exc.read()[:300].decode("utf-8", "replace")}'
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last = str(exc)
        time.sleep(1.5 * (attempt + 1))
    raise ToolError(f'The vision model ({LOOK_MODEL}) failed: {last}')


def _box_crop(box, size, pad=0.15):
    width, height = size[:2]
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    crop = [max(0.0, (x1 - dx) / width), max(0.0, (y1 - dy) / height), min(1.0, (x2 + dx) / width), min(1.0, (y2 + dy) / height)]
    if crop[2] - crop[0] < 0.06:
        middle = (crop[0] + crop[2]) / 2
        crop[0], crop[2] = max(0.0, middle - 0.03), min(1.0, middle + 0.03)
    if crop[3] - crop[1] < 0.06:
        middle = (crop[1] + crop[3]) / 2
        crop[1], crop[3] = max(0.0, middle - 0.03), min(1.0, middle + 0.03)
    return ','.join(f'{value:.4f}' for value in crop)


def _frame_and_boxes(cut, frame):
    """The picture of ``frame`` (``first`` or ``F3``) and the app's boxes on it in the packet's pixels."""
    if str(frame).lower() == 'first':
        packet = api('GET', f'/api/cuts/{cut}/review-agent/characters')
        boxes = [{'name': box['box'], 'xyxy': box['xyxy'], 'character': box.get('character')} for box in packet.get('boxes') or []]
        return api('GET', f'/api/cuts/{cut}/review-agent/picture', params={'frame': 'first'}, raw=True), boxes, packet.get('image_size') or [1280, 720], packet
    packet = api('GET', f'/api/cuts/{cut}/review-agent/targets', params={'all_frames': 'true'})
    item = next((entry for entry in packet.get('frames') or [] if entry['frame'].lower() == str(frame).lower()), None)
    if item is None:
        raise ToolError(f'{frame} is not a Target frame of this cut (F1 to F{packet.get("frames_total", "?")})')
    names = {colour['colour']: colour.get('character') for colour in packet.get('colours') or []}
    boxes = [{'name': f"colour {box['colour']}", 'xyxy': box['xyxy'], 'character': names.get(box['colour'])} for box in item['boxes']]
    size = None
    # Target frames are cut from the same video as the first frame; their image_size is the run's.
    run = api('GET', f'/api/cuts/{cut}/target-detections')
    for entry in ((run.get('run') or {}).get('frames') or []):
        if entry['ordinal'] == item['ordinal']:
            size = entry.get('image_size')
    return api('GET', f'/api/cuts/{cut}/review-agent/picture', params={'frame': item['frame']}, raw=True), boxes, size or [1280, 720], packet


# --- tools ------------------------------------------------------------------------------------------------------------------

def tool_episodes(args):
    return {'episodes': episodes()}


def tool_blocks(args):
    episode = episode_id(args)
    data = api('GET', f'/api/episodes/{episode}/review-agent/blocks', params={'max_seconds': args.get('max_seconds'), 'status': 'true' if args.get('status', True) else 'false'})
    return data


PHASE_GUIDE = {
    'prepare': ('Some cuts have no first-frame boxes or Target frames, or their Target frames are out of date after a first-frame edit '
                '(stale_target_frames). Call framewise_queue with step "prepare_cuts" once (it also detects out-of-date ones again), then framewise_wait.'),
    'characters': ('For each listed cut: framewise_cut(surface="characters"), framewise_detect_people(frame="first") and, when a name or a box is in '
                   'doubt, framewise_look(surface="characters"). Name every box of a person who matters, remove boxes of background/secondary '
                   'people and duplicates, split two people in one box (remove + add with the detector boxes). Then framewise_cut(surface="targets"): '
                   'look at flagged frames, fix boxes/colours, name colours, mark frames reviewed. Apply with framewise_apply.'),
    'voices': ('For each listed cut: framewise_cut(surface="voices"). Give each open line a speaker from voice_scores, picture_shows_speaking, '
               'boxed people, subtitle name tags and framewise_look(surface="voices"); use framewise_vocal_activity or framewise_listen when unsure. '
               'A minor person without a record is "unregistered"; if nothing can tell, use "leave". Apply with framewise_apply(surface="voices").'),
    'evaluate': 'Analysis is missing or out of date. Call framewise_queue with step "evaluate" (visual, beats, consistency), then framewise_wait.',
    'answers': ('For each listed cut: framewise_cut(surface="review"); read the questions, the contradictions and framewise_look(surface="review") '
                'when the answer depends on the picture; answer every open question with one option id. Apply with framewise_apply(surface="review").'),
    'summaries': 'Call framewise_queue with step "summaries" for the listed cuts, then framewise_wait.',
    'wait': 'Jobs are running for this block. Call framewise_wait, then framewise_block_status again.',
    'ready': 'The block is ready to become a sequence. Call framewise_finish_block with a short summary.',
}


def _status(episode, from_cut, to_cut):
    state = api('GET', f'/api/episodes/{episode}/review-agent/readiness', params={'from_cut': from_cut, 'to_cut': to_cut})
    phase = state['next']
    cuts = state['phases'].get(phase) or []
    state['do_now'] = {'phase': phase, 'cuts': cuts, 'how': PHASE_GUIDE.get(phase, '')}
    # Work the agent can do itself on other cuts never waits behind a phase that waits for the app (live run 13 never
    # answered 15 cuts' questions while one cut sat in evaluate).
    yours = {name: numbers for name, numbers in state['phases'].items() if name in ('characters', 'voices', 'answers') and name != phase}
    if yours:
        state['do_now']['also_yours'] = {name: {'cuts': numbers, 'how': PHASE_GUIDE.get(name, '')} for name, numbers in yours.items()}
    if state.get('failed_jobs'):
        state['do_now']['failures'] = ('Jobs of this block failed (failed_jobs, with their errors). Queue the step once more; if the same error comes '
                                       'back, it is not yours to fix (a worker or GPU problem): skip that work, go on with what you can, and name the '
                                       'error in the final summary.')
    state['cuts'] = [{key: value for key, value in item.items() if key != 'cut_id'} for item in state['cuts'] if item.get('needs') or item.get('stale')]
    return state


def tool_start_block(args):
    episode = episode_id(args)
    from_cut, to_cut = int(args['from_cut']), int(args['to_cut'])
    if to_cut < from_cut:
        raise ToolError('to_cut must not come before from_cut')
    run = api('POST', f'/api/episodes/{episode}/review-agent/runs', {'from_cut': from_cut, 'to_cut': to_cut, 'agent': 'omp-reviewer', 'model': AGENT_MODEL})
    STATE.update(episode=episode, from_cut=from_cut, to_cut=to_cut, run_id=run['id'])
    STATE['cuts'].pop(episode, None)
    STATE.update(looks=0, look_cost=0.0, looks_at={}, refusals={}, heard=set(), finish_refused=0, compared={})
    return {'run_id': run['id'], 'block': f'{from_cut}-{to_cut}', 'status': _status(episode, from_cut, to_cut)}


def tool_block_status(args):
    episode = episode_id(args)
    from_cut, to_cut = int(args.get('from_cut') or STATE['from_cut'] or 0), int(args.get('to_cut') or STATE['to_cut'] or 0)
    if not from_cut or not to_cut:
        raise ToolError('Start a block first (framewise_start_block) or give from_cut and to_cut')
    return _status(episode, from_cut, to_cut)


def tool_cast(args):
    episode = episode_id(args)
    limit = int(args.get('detail_chars') or 300)
    items = api('GET', f'/api/episodes/{episode}/review-agent/cast')['characters']
    cast = [{'name': item['name'], 'main': item['main'], 'unregistered': item['unregistered'],
             'seen_in_episode': {'boxes': item['boxed_in_episode'], 'lines': item['lines_in_episode']},
             **({'details': item['details'][:limit]} if item.get('details') else {})} for item in items]
    return {'characters': cast,
            'note': ('Use these exact names. Most seen in this episode first: a character with no boxes or lines in the episode is '
                     'an unlikely answer even when a description fits. "unregistered" makes the next Unregistered N card for a minor person.')}


def tool_cut(args):
    cut = cut_id(args)
    surface = args.get('surface') or 'characters'
    params = {'all_frames': 'true'} if args.get('all_frames') else None
    packet = api('GET', f'/api/cuts/{cut}/review-agent/{surface}', params=params)
    packet['open_in_app'] = link(STATE['episode'] or episode_id(args), cut, surface)
    return packet


def _budget_note():
    state = _status(STATE['episode'], STATE['from_cut'], STATE['to_cut']) if STATE['episode'] else {}
    return {'do_now': state.get('do_now'), 'phases': state.get('phases')}


def tool_look(args):
    cut = cut_id(args)
    surface = args.get('surface') or 'characters'
    question = str(args.get('question') or '').strip()
    if not question:
        raise ToolError('Ask a question about the picture')
    where = (cut, str(args.get('frame') or surface), str(args.get('box') or ''))
    seen = STATE['looks_at'].get(where, 0)
    if seen >= LOOKS_PER_FRAME or STATE['looks'] >= LOOKS_PER_BLOCK:
        return {'refused': (f'You already looked at this picture {seen} times' if seen >= LOOKS_PER_FRAME else
                            f'You used the block\'s {LOOKS_PER_BLOCK} looks') +
                ': decide from what the earlier answers said, or leave it for the person and say so in your summary. '
                'Asking again will not show anything new.', **_budget_note()}
    STATE['looks_at'][where] = seen + 1
    context = ''
    if surface == 'frame' or args.get('frame') or args.get('box'):
        frame = args.get('frame') or 'first'
        crop = args.get('crop')
        label = f'cut frame {frame}'
        if args.get('box'):
            if str(frame).lower() == 'first':
                packet = api('GET', f'/api/cuts/{cut}/review-agent/characters')
                box = next((item for item in packet.get('boxes') or [] if item['box'].lower() == str(args['box']).lower()), None)
                if not box:
                    raise ToolError(f"{args['box']} is not a first-frame box of this cut")
                crop = _box_crop(box['xyxy'], packet['image_size'])
            else:
                _image, boxes, size, _ = _frame_and_boxes(cut, frame)
                box = next((item for item in boxes if item['name'] == f"colour {args['box']}" or item['name'] == str(args['box'])), None)
                if not box:
                    raise ToolError(f"colour {args['box']} has no box on {frame}")
                crop = _box_crop(box['xyxy'], size)
            label += f" zoomed on {args['box']}"
        image = api('GET', f'/api/cuts/{cut}/review-agent/picture', params={'frame': frame, 'crop': crop}, raw=True)
        images = [image]
        if args.get('with_examples'):
            try:
                images.append(api('GET', f'/api/cuts/{cut}/review-agent/characters/sheet', raw=True))
                label += ' (second picture: the box sheet with the person\'s own example crops of the candidates)'
            except ToolError:
                pass
        context = f'Picture: {label}.'
    else:
        params = {'all_frames': 'true'} if args.get('all_frames') else None
        images = [api('GET', f'/api/cuts/{cut}/review-agent/{surface}/sheet', params=params, raw=True)]
        context = {'characters': 'Picture: the first frame with numbered boxes B1…, then one row per box: its crop and, after it, the person\'s own example crop of each candidate name with its similarity.',
                   'targets': 'Picture: Target frames of one cut. F1 is the opening; each box is numbered by colour with its name ("?" = unnamed); grey thin boxes are crops no colour took.',
                   'voices': 'Picture: one row per spoken line L1…: three frames over the line (start, middle, end), the first labelled with the current speaker.',
                   'review': 'Picture: the frames the consistency review looked at, labelled as in its questions.'}[surface]
    names = args.get('describe_characters')
    if names:
        cast = {item['name']: item.get('details', '') for item in tool_cast({'episode': args.get('episode'), 'detail_chars': 400})['characters']}
        context += '\nCharacter descriptions: ' + ' | '.join(f'{name}: {cast.get(name, "?")}' for name in names)
    answer, cost = look(images, question, context)
    return {'answer': answer, 'model': LOOK_MODEL, 'cost_usd': round(cost, 6)}


def tool_detect_people(args):
    cut = cut_id(args)
    frame = args.get('frame') or 'first'
    image, boxes, size, _packet = _frame_and_boxes(cut, frame)
    found = comfy_tools.detect_people(image, target_size=size, prompt=args.get('prompt') or 'person',
                                      sam_threshold=float(args.get('threshold') or 0.4), detr_threshold=float(args.get('threshold') or 0.4))
    union = list(found['sam'])
    for item in found['rtdetr']:
        if all(comfy_tools.iou(item['xyxy'], other['xyxy']) < 0.6 for other in union):
            union.append(item)
    report = comfy_tools.compare([{'name': box['name'], 'xyxy': box['xyxy']} for box in boxes], union)
    return {'frame': frame, 'image_size': size, 'app_boxes': boxes, 'detected': {'sam3': found['sam'], 'rtdetr': found['rtdetr']},
            'comparison': report, 'seconds': found['seconds'],
            'note': 'Detectors miss drawn people in odd poses and see people in posters; use them as a second opinion. Coordinates are in the packet image_size.'}


def tool_face_check(args):
    cut = cut_id(args)
    frame = args.get('frame') or 'first'
    _image, boxes, size, _ = _frame_and_boxes(cut, frame)
    wanted = str(args.get('box') or '').strip()
    box = next((item for item in boxes if item['name'].lower() in (wanted.lower(), f'colour {wanted}'.lower())), None)
    if not box:
        raise ToolError(f'"{wanted}" is not a box on {frame}; boxes: {", ".join(item["name"] for item in boxes) or "none"}')
    crop = api('GET', f'/api/cuts/{cut}/review-agent/picture', params={'frame': frame, 'crop': _box_crop(box['xyxy'], size, pad=0.05)}, raw=True)
    result = comfy_tools.faces(crop)
    result['box'] = box['name']
    result['note'] = 'No face found usually means a back view, a tiny or blurred person, or a face hidden by hair or an object (MediaPipe also misses some drawn faces).'
    return result


def tool_vocal_activity(args):
    STATE['heard'].add(cut_id(args))
    cut = cut_id(args)
    start, end = args.get('start'), args.get('end')
    wav = api('GET', f'/api/cuts/{cut}/review-agent/audio', params={'start': start, 'end': end}, raw=True)
    result = comfy_tools.vocal_activity(wav, offset=float(start or 0))
    packet = api('GET', f'/api/cuts/{cut}/review-agent/voices')
    lines = []
    for line in packet.get('lines') or []:
        voiced = sum(max(0.0, min(line['to'], b) - max(line['from'], a)) for a, b in result['segments'])
        lines.append({'line': line['line'], 'from': line['from'], 'to': line['to'], 'voiced_share': round(voiced / max(0.05, line['to'] - line['from']), 2)})
    uncovered = [[a, b] for a, b in result['segments'] if not any(min(b, line['to']) - max(a, line['from']) > 0.1 for line in packet.get('lines') or [])]
    return {**result, 'lines': lines, 'voice_without_line': uncovered,
            'note': 'Clip seconds. voiced_share near 0 means no voice was heard there; voice_without_line is speech no transcript line covers.'}


def tool_listen(args):
    STATE['heard'].add(cut_id(args))
    cut = cut_id(args)
    return api('POST', f'/api/cuts/{cut}/review-agent/listen', {'start': args.get('start'), 'end': args.get('end')}, timeout=240)


def _two_people_check(cut, surface, actions):
    """ComfyUI guard: a first-frame box the detectors see as two people is never named or confirmed as one person (live
    run 7 named one box over a crouching couple as "one unregistered person for the group"). The agent splits it first
    (add two boxes from the detected xyxy, remove the big one), or says "one_person": true when it looked and the
    detectors are wrong (a poster, a reflection)."""
    naming = [a for a in actions or [] if isinstance(a, dict) and a.get('do') in ('name', 'confirm') and not a.get('one_person')]
    if surface != 'characters' or not naming:
        return []
    try:
        report = tool_detect_people({'cut': cut, 'frame': 'first', 'threshold': GUARD_THRESHOLD})['comparison']
    except Exception:  # ComfyUI down: the guard is a second opinion, never a blocker
        return []
    merged = {item['box'].upper(): item['people_inside'] for item in report.get('two_people_in_one_box') or []}
    fixing = {str(a.get('box') or '').upper() for a in actions if isinstance(a, dict) and a.get('do') in ('remove', 'resize')}
    return [{'action': action, 'reason': f"The detectors see two people inside {action.get('box')} ({merged[str(action.get('box')).upper()]}): "
             "one box is one person. Split it: add one box per detected person (with their names) and remove or resize this one. "
             'If you looked and it really is one person, send the action again with "one_person": true.'}
            for action in naming if str(action.get('box') or '').upper() in merged and str(action.get('box')).upper() not in fixing]


def tool_compare(args):
    """Show the vision model a first-frame box beside pictures that surely show ``character`` and ask whether it is them."""
    cut = cut_id(args)
    character = str(args.get('character') or '').strip()
    if not character:
        raise ToolError('Name the character to compare with')
    packet = api('GET', f'/api/cuts/{cut}/review-agent/characters')
    if args.get('xyxy'):
        xyxy = [float(value) for value in args['xyxy']]
    else:
        wanted = str(args.get('box') or '').upper()
        box = next((item for item in packet.get('boxes') or [] if item['box'].upper() == wanted), None)
        if not box:
            raise ToolError(f'"{wanted}" is not a first-frame box; boxes: {", ".join(item["box"] for item in packet.get("boxes") or []) or "none"}')
        xyxy = box['xyxy']
    refs = api('GET', f"/api/episodes/{STATE['episode'] or episode_id(args)}/review-agent/references",
               params={'character': character, 'exclude_cut': cut})['references']
    key = (cut, character.lower())
    if not refs:
        STATE['compared'].setdefault(key, []).append((xyxy, 'NO_REFERENCE'))
        return {'verdict': 'NO_REFERENCE', 'character': character,
                'note': f'No picture of {character} was labelled by the person or saved as a reference in this project, so nothing can '
                        'confirm it. Leave the box unnamed: the person names it once, then later cuts can be compared with it.'}
    # A forced choice among look-alikes: a yes/no question about one name said YES for two boys in the same uniform.
    episode = STATE['episode'] or episode_id(args)
    others = [name for name in (packet.get('named_in_cuts_around') or {})]
    others += [box.get('character') for box in packet.get('boxes') or [] if box.get('character')]
    try:
        others += [item['name'] for item in api('GET', f'/api/episodes/{episode}/review-agent/cast')['characters'] if not item['unregistered']]
    except Exception:
        pass
    options = [(character, refs)]
    for name in dict.fromkeys(others):
        if len(options) >= 4:
            break
        if not name or name.lower() == character.lower():
            continue
        found = api('GET', f'/api/episodes/{episode}/review-agent/references', params={'character': name, 'exclude_cut': cut})['references']
        if found:
            options.append((name, found))
    import random
    random.Random(hash((cut, character))).shuffle(options)
    letters = 'ABCD'
    images = [api('GET', f'/api/cuts/{cut}/review-agent/picture', params={'frame': 'first', 'crop': _box_crop(xyxy, packet['image_size'], pad=0.08)}, raw=True)]
    legend = []
    for letter, (name, found) in zip(letters, options):
        for ref in found[:2]:
            images.append(api('GET', f"/api/cuts/{ref['cut_id']}/review-agent/picture",
                               params={'frame': 'first', 'crop': _box_crop(ref['xyxy'], ref['image_size'], pad=0.08)}, raw=True))
            legend.append(f'picture {len(images)}: person {letter}')
    question = ('Picture 1 is the person to identify. The other pictures show known people: ' + '; '.join(legend) + '. '
                'Which person is picture 1? Compare the face (eye shape and colour, face shape), hair style and length, glasses, age '
                'and build. Hair colour shifts with lighting and outfits change: weak hints only. Answer with one letter, or NONE if '
                'picture 1 is none of them, or UNSURE; then one sentence on what decided it.')
    answer, cost = look(images, question)
    head = answer.strip().upper()[:12]
    picked = next((letter for letter in letters[:len(options)] if head.startswith(letter) and (len(head) == 1 or not head[1].isalpha())), None)
    if not picked and not head.startswith(('NONE', 'UNSURE')):
        import re
        named = set(re.findall(r'\bperson ([A-D])\b', answer)) & set(letters[:len(options)])
        picked = named.pop() if len(named) == 1 else None  # "matches person B": one letter named, never a list of them
    picked_name = options[letters.index(picked)][0] if picked else None
    verdict = 'YES' if picked_name and picked_name.lower() == character.lower() else (
        'UNSURE' if head.startswith('UNSURE') else 'NO')
    STATE['compared'].setdefault(key, []).append((xyxy, verdict))
    return {'verdict': verdict, 'character': character, 'picked': picked_name or ('none' if head.startswith('NONE') else 'unsure'),
            'compared_with': [name for name, _ in options], 'answer': answer, 'cost_usd': round(cost, 6)}


def _identity_check(cut, surface, actions):
    """A registered character is named on a first-frame box only when something that sees the picture says so: the gallery
    shortlist, a YES from framewise_compare for that box, or the box already carrying the name. Text descriptions alone
    named the wrong people in live runs 7 to 12."""
    naming = [a for a in actions or [] if isinstance(a, dict) and a.get('do') in ('name', 'add') and a.get('character')]
    if surface != 'characters' or not naming:
        return []
    try:
        packet = api('GET', f'/api/cuts/{cut}/review-agent/characters')
        cast = {item['name'].lower(): item for item in api('GET', f"/api/episodes/{STATE['episode']}/review-agent/cast")['characters']}
    except Exception:
        return []
    boxes = {item['box'].upper(): item for item in packet.get('boxes') or []}
    refused = []
    for action in naming:
        name = str(action['character']).strip()
        info = cast.get(name.lower())
        if not info or info.get('unregistered'):
            continue  # Unregistered cards and unknown names have their own refusals in the app
        box = boxes.get(str(action.get('box') or '').upper()) if action['do'] == 'name' else None
        xyxy = box['xyxy'] if box else action.get('xyxy')
        if box and ((box.get('character') or '').lower() == name.lower() or
                    any(c['character'].lower() == name.lower() for c in box.get('candidates') or [])):
            continue
        tries = STATE['compared'].get((cut, name.lower()), [])
        matching = [verdict for seen, verdict in tries if xyxy and comfy_tools.iou(seen, [float(v) for v in xyxy]) >= 0.6]
        if 'YES' in matching:
            continue
        if 'NO_REFERENCE' in [verdict for _seen, verdict in tries]:
            reason = (f'No picture of {name} exists to compare with, so naming them here would be a guess. Leave this box unnamed '
                      '(add it without a character); the person names it.')
        elif matching:
            reason = f'framewise_compare answered {matching[-1]} for {name} on this box: do not name it {name}. Leave it unnamed if no one matches.'
        else:
            reason = (f'Compare first: framewise_compare(cut, box or xyxy, character="{name}") shows the box beside pictures that surely '
                      f'show {name}. Name it only after a YES.')
        refused.append({'action': action, 'reason': reason})
    return refused


def _split_check(cut, surface, actions):
    """ComfyUI guard: removing a first-frame box must not drop a person the detectors see inside it. Live run 10 split
    three two-person boxes by keeping one person and forgetting the other. Runs the request as a dry run and checks every
    detected person inside a removed box is still covered by some box."""
    removes = [a for a in actions or [] if isinstance(a, dict) and a.get('do') in ('remove', 'delete', 'remove_box', 'delete_box')]
    if surface != 'characters' or not removes or any(a.get('not_a_person') for a in removes):
        return []
    try:
        before = api('GET', f'/api/cuts/{cut}/review-agent/characters')
        detected = tool_detect_people({'cut': cut, 'frame': 'first', 'threshold': GUARD_THRESHOLD})['detected']
    except Exception:  # ComfyUI or the packet unavailable: the guard is a second opinion, never a blocker
        return []
    people = list(detected.get('sam3') or [])
    for item in detected.get('rtdetr') or []:
        if all(comfy_tools.iou(item['xyxy'], other['xyxy']) < 0.6 for other in people):
            people.append(item)
    handles = {str(a.get('box') or '').upper() for a in removes}
    removed = [box for box in before.get('boxes') or [] if box['box'].upper() in handles]
    inside = [person for person in people for box in removed if comfy_tools.inside(person['xyxy'], box['xyxy']) >= 0.8]
    if not inside:
        return []
    try:
        trial = api('POST', f'/api/cuts/{cut}/review-agent/characters', {'actions': actions, 'run_id': STATE['run_id'], 'dry_run': True})
    except Exception:
        return []
    after = [box['xyxy'] for box in (trial.get('would_be') or {}).get('boxes') or []]
    lost = [person for person in inside
            if not any(comfy_tools.inside(person['xyxy'], box) >= 0.6 or comfy_tools.iou(person['xyxy'], box) >= 0.3 for box in after)]
    if not lost:
        return []
    where = '; '.join(f"[{', '.join(str(round(v)) for v in person['xyxy'])}] (score {person['score']:.2f})" for person in lost)
    return [{'action': action, 'reason': f'The box you remove holds a person your new boxes do not cover: {where}. A split keeps everyone: '
             'add a box for that person too (name them, or leave the name out if unsure), in the same request. If the detection is '
             'not a person (a poster, a reflection), send the remove again with "not_a_person": true.'} for action in removes]


def tool_apply(args):
    cut = cut_id(args)
    surface = args.get('surface')
    actions = args.get('actions')
    if isinstance(actions, str):
        try:
            actions = json.loads(actions)
        except ValueError:
            raise ToolError('actions must be a list of objects') from None
    leaving = [a for a in actions or [] if isinstance(a, dict) and a.get('do') == 'leave']
    if surface == 'voices' and leaving and cut not in STATE['heard']:
        return {'refused': [{'action': action, 'reason': 'Listen first: run framewise_listen on this cut (and framewise_vocal_activity if '
                             'unsure who talks when), compare the voices with who is on screen and the lines around. Leave a line '
                             'unknown only when, after listening, the voice is nobody you can name.'} for action in leaving]}
    blocked = _two_people_check(cut, surface, actions) if not args.get('dry_run') else []
    if not blocked and not args.get('dry_run'):
        blocked = _split_check(cut, surface, actions)
    if not blocked:
        blocked = _identity_check(cut, surface, actions)
    if blocked:
        return {'refused': blocked, **_budget_note()}

    def key(action):
        return (cut, surface, json.dumps({k: v for k, v in (action or {}).items() if k != 'why'}, sort_keys=True, ensure_ascii=False))
    repeated = [action for action in actions or [] if isinstance(action, dict) and STATE['refusals'].get(key(action), 0) >= SAME_REFUSAL]
    if repeated:
        return {'refused': [{'action': action, 'reason': 'Refused twice already with the same reason: do not send it again. '
                             'Do what the earlier refusal said, or move on.'} for action in repeated], **_budget_note()}
    result = api('POST', f'/api/cuts/{cut}/review-agent/{surface}', {'actions': actions, 'run_id': STATE['run_id'], 'model': AGENT_MODEL,
                                                                      'dry_run': bool(args.get('dry_run'))})
    for item in result.get('refused') or []:
        if isinstance(item.get('action'), dict):
            STATE['refusals'][key(item['action'])] = STATE['refusals'].get(key(item['action']), 0) + 1
    now = result.pop('now', None) or {}
    keep = {'characters': ('boxes', 'unnamed', 'no_characters'), 'targets': ('colours', 'flagged', 'unnamed_colours'),
            'voices': ('open',), 'review': ('open', 'cut_summary')}[surface]
    result['now'] = {key: now.get(key) for key in keep}
    if surface == 'characters' and result['now'].get('boxes'):
        result['now']['boxes'] = [{key: box.get(key) for key in ('box', 'character', 'label', 'xyxy')} for box in result['now']['boxes']]
    if surface == 'voices':
        result['now']['lines'] = [{key: line.get(key) for key in ('line', 'speaker', 'text')} for line in now.get('lines') or []]
    return result


STEPS = {
    'boxes': ('POST', '/api/episodes/{e}/character-boxes', 'query'),
    'characters': ('POST', '/api/episodes/{e}/character-detection-all', 'query'),
    'recognize': ('POST', '/api/episodes/{e}/character-detection', 'query'),
    'target_frames': ('POST', '/api/episodes/{e}/target-detection', 'query'),
    'cast_rules': ('POST', '/api/episodes/{e}/character-decisions', 'body'),
    'visual': ('POST', '/api/episodes/{e}/visual-analysis', 'query'),
    'consistency': ('POST', '/api/episodes/{e}/consistency-summaries', 'query'),
    'summaries': ('POST', '/api/episodes/{e}/cut-summaries', 'query'),
}


def tool_queue(args):
    episode = episode_id(args)
    step = args.get('step')
    from_cut, to_cut = int(args.get('from_cut') or STATE['from_cut'] or 0) or None, int(args.get('to_cut') or STATE['to_cut'] or 0) or None
    if step == 'detect_again':
        numbers = args.get('cuts') or ([args['cut']] if args.get('cut') else [])
        if not numbers:
            raise ToolError('detect_again needs cut (or cuts): the cuts whose Target frames are out of date')
        mapping, queued = cut_map(episode), []
        for number in numbers:
            cut = mapping.get(int(number))
            if cut:
                queued.append(api('POST', f'/api/cuts/{cut}/target-detection').get('job_id'))
        return {'queued': len(queued), 'job_ids': queued}
    if step == 'prepare_cuts':
        done = {}
        for name in ('characters', 'target_frames', 'cast_rules'):
            done[name] = tool_queue({**args, 'step': name})
        return done  # target_frames with only_missing also detects out-of-date runs again
    if step == 'evaluate':
        try:
            return api('POST', f'/api/episodes/{episode}/batch-runs', {'stage': 'evaluate', 'from_cut': from_cut, 'to_cut': to_cut})
        except ToolError as exc:
            if '409' not in str(exc):
                raise
            # Run Multiple's Evaluate needs a finished Prepare; the steps themselves do not (the same order fw evaluate uses).
            state = api('GET', f'/api/episodes/{episode}/review-agent/readiness', params={'from_cut': from_cut, 'to_cut': to_cut})
            beats = [item['cut'] for item in state['cuts'] if 'beats' in (item.get('needs') or [])
                     and not {'first_frame', 'keyframes'} & set(item.get('needs') or [])]  # visual analysis queues beats after keyframes itself
            done = {'run_multiple': str(exc), 'visual': tool_queue({**args, 'step': 'visual'})}
            if beats:
                done['beats'] = tool_queue({**args, 'step': 'beats', 'cuts': beats})
            done['consistency'] = tool_queue({**args, 'step': 'consistency'})
            return done
    if step == 'beats':
        mapping = cut_map(episode)
        ids = []
        for number in (args.get('cuts') or range(from_cut, to_cut + 1)):
            if number in mapping:
                try:
                    ids += api('POST', f'/api/cuts/{mapping[number]}/performance-beats').get('job_ids') or []
                except ToolError:
                    continue
        return {'queued': len(ids)}
    if step not in STEPS:
        raise ToolError(f'Unknown step "{step}"; use prepare_cuts, evaluate, summaries, beats or one of {", ".join(STEPS)}')
    method, path, how = STEPS[step]
    path = path.format(e=episode)
    if how == 'body':
        return api(method, path, {'from_cut': from_cut, 'to_cut': to_cut, 'run_id': STATE['run_id']})
    extra = {'only_missing': 'true'} if step in ('visual', 'consistency', 'summaries', 'target_frames') else {}
    result = api(method, path, params={'from_cut': from_cut, 'to_cut': to_cut, **extra})
    stale_title = {'consistency': 'Consistency summary', 'summaries': 'Cut summary'}.get(step)
    if stale_title and not args.get('_no_stale'):
        # only_missing skips a cut whose result exists but is out of date: write those again one cut at a time.
        state = api('GET', f'/api/episodes/{episode}/review-agent/readiness', params={'from_cut': from_cut, 'to_cut': to_cut})
        again = [item['cut'] for item in state['cuts'] if stale_title in (item.get('stale') or [])]
        for number in again:
            api(method, path, params={'from_cut': number, 'to_cut': number, 'only_missing': 'false'})
        if again:
            result = {**result, 'stale_written_again': again}
    return result


def _queued_nothing(result):
    """True when a queue answer (possibly nested per step) queued no job."""
    if isinstance(result, dict):
        if result.get('stale_written_again') or result.get('job_ids') or result.get('job_id') or result.get('id') or (result.get('queued') or 0) > 0:
            return False
        nested = [value for value in result.values() if isinstance(value, dict)]
        return all(_queued_nothing(value) for value in nested) if nested else True
    return True


def tool_queue_checked(args):
    result = tool_queue(args)
    if _queued_nothing(result):
        state = _status(episode_id(args), int(args.get('from_cut') or STATE['from_cut']), int(args.get('to_cut') or STATE['to_cut']))
        return {'queued_nothing': True, 'answer': result, 'do_now': state['do_now'], 'phases': state['phases'],
                'note': ('Nothing was queued: the app has no missing or out-of-date work for this step on these cuts. Do not queue it again; '
                         'if the phase does not move, finish the block and name the cuts that stay in it.')}
    return result


def tool_wait(args):
    episode = episode_id(args)
    from_cut, to_cut = int(args.get('from_cut') or STATE['from_cut'] or 0), int(args.get('to_cut') or STATE['to_cut'] or 0)
    limit = min(1800, max(10, int(args.get('timeout_seconds') or 600)))
    started = time.time()
    while True:
        state = api('GET', f'/api/episodes/{episode}/review-agent/readiness', params={'from_cut': from_cut, 'to_cut': to_cut})
        if not state['waiting_jobs']:
            return {'waited_seconds': round(time.time() - started), 'next': state['next'], 'phases': state['phases'],
                    'failed_jobs': state.get('failed_jobs') or [], 'stale_target_frames': state.get('stale_target_frames') or []}
        if time.time() - started > limit:
            return {'waited_seconds': round(time.time() - started), 'still_running': state['waiting_jobs'], 'note': 'Call framewise_wait again'}
        time.sleep(15)


def tool_undo(args):
    if args.get('decision_id'):
        return api('POST', f"/api/agent-decisions/{args['decision_id']}/undo")
    if args.get('whole_run') and STATE['run_id']:
        return api('POST', f"/api/agent-runs/{STATE['run_id']}/undo")
    raise ToolError('Give decision_id, or whole_run=true to undo everything this block run did')


def tool_finish_block(args):
    episode = episode_id(args)
    if not STATE['run_id']:
        raise ToolError('No block was started')
    state = _status(episode, STATE['from_cut'], STATE['to_cut'])
    yours = {phase: cuts for phase, cuts in state['phases'].items() if phase in ('characters', 'voices', 'answers')}
    if yours and STATE['finish_refused'] < 2:
        STATE['finish_refused'] += 1
        return {'refused': 'Not finished: this is your work, not the person\'s: ' + ', '.join(f'{phase} on cuts {cuts}' for phase, cuts in yours.items()) +
                '. Do it (framewise_cut each cut, decide, framewise_apply). Only what you looked at and could not decide is left for the person.',
                'do_now': state.get('do_now')}
    queueable = {phase: cuts for phase, cuts in state['phases'].items() if phase in ('prepare', 'evaluate', 'summaries')}
    if queueable and not state.get('waiting_jobs') and not state.get('failed_jobs') and STATE['finish_refused'] < 2:
        STATE['finish_refused'] += 1
        return {'refused': 'Not finished: the app can still do ' + ', '.join(f'{phase} on cuts {cuts}' for phase, cuts in queueable.items()) +
                '. Queue it (framewise_queue), wait (framewise_wait), answer what it brings, then finish.', 'do_now': state.get('do_now')}
    summary = {'text': str(args.get('summary') or '')[:2000], 'ready_for_sequence': state['ready_for_sequence'], 'phases_left': state['phases'],
               'looks': STATE['looks'], 'look_cost_usd': round(STATE['look_cost'], 4), 'agent_model': AGENT_MODEL, 'look_model': LOOK_MODEL}
    api('POST', f"/api/agent-runs/{STATE['run_id']}/finish", {'summary': summary})
    decisions = {}
    for item in api('GET', f"/api/agent-runs/{STATE['run_id']}").get('decisions') or []:
        key = f"{item.get('kind')}{' (undone)' if item.get('undone_at') else ''}"
        decisions[key] = decisions.get(key, 0) + 1
    mapping = cut_map(episode)
    left = sorted({number for numbers in state['phases'].values() for number in numbers})
    return {'run_id': STATE['run_id'], 'ready_for_sequence': state['ready_for_sequence'], 'phases_left': state['phases'],
            'decisions': decisions, 'looks': STATE['looks'], 'look_cost_usd': round(STATE['look_cost'], 4),
            'links': [{'cut': number, 'url': link(episode, mapping[number])} for number in left if number in mapping][:40]}


def tool_comfy_health(args):
    return comfy_tools.health()


CUT = {'cut': {'type': ['integer', 'string'], 'description': 'Cut number in the episode (or its id)'}}
SURFACE = {'type': 'string', 'enum': ['characters', 'targets', 'voices', 'review']}
TOOLS = [
    ('framewise_episodes', tool_episodes, 'List Framewise episodes (id and name).', {}),
    ('framewise_blocks', tool_blocks, 'Split an episode into blocks of cuts (future sequences, at most 180 s) with what each still needs.',
     {'episode': {'type': 'string'}, 'max_seconds': {'type': 'number'}, 'status': {'type': 'boolean'}}),
    ('framewise_start_block', tool_start_block, 'Start working one block: opens an agent run (all changes are undoable) and returns its status and what to do now.',
     {'episode': {'type': 'string'}, 'from_cut': {'type': 'integer'}, 'to_cut': {'type': 'integer'}}, ['from_cut', 'to_cut']),
    ('framewise_block_status', tool_block_status, 'What the current block still needs, per phase and cut, and do_now: the phase to work now with how.', {}),
    ('framewise_cast', tool_cast, 'The characters of the episode\'s project: exact names and short descriptions.', {'episode': {'type': 'string'}}),
    ('framewise_cut', tool_cut, 'One cut\'s compact packet for a surface: characters (first-frame boxes B1…), targets (Target frames F1…, colours), '
     'voices (lines L1… with voice scores and who the picture shows speaking), review (consistency questions with options).',
     {**CUT, 'surface': SURFACE, 'all_frames': {'type': 'boolean', 'description': 'targets: every frame, not only flagged ones'}}, ['cut', 'surface']),
    ('framewise_look', tool_look, 'Ask a vision model a question about a cut\'s sheet (surface) or one frame (frame=first|last|F3|seconds, box=B2 or a colour number to zoom). '
     'Use it whenever a decision depends on the picture. describe_characters adds the named characters\' descriptions to the question.',
     {**CUT, 'question': {'type': 'string'}, 'surface': {'type': 'string', 'enum': ['characters', 'targets', 'voices', 'review', 'frame']},
      'frame': {'type': 'string'}, 'box': {'type': 'string'}, 'with_examples': {'type': 'boolean'},
      'describe_characters': {'type': 'array', 'items': {'type': 'string'}}}, ['cut', 'question']),
    ('framewise_detect_people', tool_detect_people, 'ComfyUI check (SAM3 + RT-DETR on the RTX): people on the first frame or a Target frame, compared with the app\'s boxes '
     '(matched, two people in one box, people not boxed, boxes no detector sees). Boxes are in packet pixels, ready for add/move actions.',
     {**CUT, 'frame': {'type': 'string', 'description': 'first or F2, F3…'}, 'prompt': {'type': 'string', 'description': 'SAM3 text prompt, default person'},
      'threshold': {'type': 'number'}}, ['cut']),
    ('framewise_face_check', tool_face_check, 'ComfyUI check (MediaPipe): is a face visible in one box (back view, tiny, hidden)?',
     {**CUT, 'box': {'type': 'string', 'description': 'B1… on the first frame, or a colour number on a Target frame'}, 'frame': {'type': 'string'}}, ['cut', 'box']),
    ('framewise_vocal_activity', tool_vocal_activity, 'ComfyUI check (MelBand RoFormer): where a voice is really heard in the cut (music removed), per line and speech no line covers.',
     {**CUT, 'start': {'type': 'number'}, 'end': {'type': 'number'}}, ['cut']),
    ('framewise_listen', tool_listen, 'Re-listen to a span of the cut with an audio model: the words and voice labels it hears (estimates).',
     {**CUT, 'start': {'type': 'number'}, 'end': {'type': 'number'}}, ['cut']),
    ('framewise_compare', tool_compare, 'Is this first-frame box a given character? Shows the vision model the box beside pictures that surely show '
     'that character (saved references, boxes the person labelled) and answers YES, NO, UNSURE or NO_REFERENCE. Required before naming '
     'a box with a registered character the gallery did not suggest.',
     {'cut': {'type': 'integer'}, 'box': {'type': 'string', 'description': 'B1…'}, 'xyxy': {'type': 'array', 'items': {'type': 'number'},
      'description': 'instead of box, for a box you are about to add'}, 'character': {'type': 'string'}}, ['cut', 'character']),
    ('framewise_apply', tool_apply, 'Apply actions on one surface of one cut. characters: name{box,character} confirm{box} remove{box} add{xyxy,character?} '
     'resize{box,xyxy} no_characters{value}. targets: reviewed{frame} name_colour{colour,character} ignore_colour{colour} remove_box{frame,colour} '
     'recolour{frame,colour,to} move_box{frame,colour,xyxy} add_box{frame,xyxy,colour?} promote|reject|split{candidate,colour?} merge{colour,into}. '
     'voices: speaker{lines:[L1..],character} leave{lines}. review: {question,option}. Every action takes "why". Refusals come back with a reason.',
     {**CUT, 'surface': SURFACE, 'actions': {'type': 'array', 'items': {'type': 'object'}}, 'dry_run': {'type': 'boolean'}}, ['cut', 'surface', 'actions']),
    ('framewise_queue', tool_queue_checked, 'Queue app work for the block: prepare_cuts (boxes, recognition, Target frames, cast rules), evaluate (visual, beats, consistency), '
     'summaries (Cut summaries), detect_again (Target frames of cut/cuts again after a first-frame edit), or one of boxes, characters, recognize, '
     'target_frames, cast_rules, visual, beats, consistency.',
     {'step': {'type': 'string'}, 'from_cut': {'type': 'integer'}, 'to_cut': {'type': 'integer'},
      'cut': {'type': 'integer', 'description': 'detect_again: one cut'}, 'cuts': {'type': 'array', 'items': {'type': 'integer'}}}, ['step']),
    ('framewise_wait', tool_wait, 'Wait until no job works on the block (checks every 15 s, up to timeout_seconds, default 600).', {'timeout_seconds': {'type': 'integer'}}),
    ('framewise_undo', tool_undo, 'Undo one decision (decision_id) or the whole block run (whole_run=true). Refused when the person changed it since.',
     {'decision_id': {'type': 'string'}, 'whole_run': {'type': 'boolean'}}),
    ('framewise_finish_block', tool_finish_block, 'Close the block run with a summary; returns what is left and one link per cut still needing work.',
     {'summary': {'type': 'string'}}, ['summary']),
    ('framewise_comfy_health', tool_comfy_health, 'Is ComfyUI up, and how much VRAM is free on the RTX.', {}),
]
def tool_list():
    tools = []
    for entry in TOOLS:
        name, _function, description, properties = entry[:4]
        required = entry[4] if len(entry) > 4 else []
        extra = {'episode': {'type': 'string', 'description': 'Episode id (default: the started block\'s)'},
                 'outside_block': {'type': 'boolean'}} if 'cut' in properties else {}
        tools.append({'name': name, 'description': description,
                      'inputSchema': {'type': 'object', 'properties': {**properties, **extra}, 'required': required}})
    return tools


LOG_DIR = os.environ.get('FW_REVIEW_LOG_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
LOG_PATH = os.path.join(LOG_DIR, f"calls-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.jsonl")


def log_call(name, args, started, ok, value):
    """One line per tool call (what the agent asked, how long, the answer cut short) to follow and audit a run."""
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        with open(LOG_PATH, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps({'at': time.strftime('%H:%M:%S'), 'tool': name, 'args': args, 'seconds': round(time.time() - started, 1),
                                     'ok': ok, 'answer': text[:1500]}, ensure_ascii=False) + '\n')
    except OSError:
        pass


def call(name, args):
    entry = next((item for item in TOOLS if item[0] == name), None)
    if entry is None:
        raise ToolError(f'Unknown tool {name}')
    started = time.time()
    try:
        value = entry[1](args or {})
    except Exception as exc:
        log_call(name, args, started, False, f'{type(exc).__name__}: {exc}')
        raise
    log_call(name, args, started, True, value)
    return value


def respond(message_id, result=None, error=None):
    payload = {'jsonrpc': '2.0', 'id': message_id}
    if error is not None:
        payload['error'] = error
    else:
        payload['result'] = result
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + '\n')
    sys.stdout.flush()


def main():
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            message = json.loads(raw)
        except ValueError:
            continue
        method, message_id = message.get('method'), message.get('id')
        if message_id is None:
            continue  # a notification
        try:
            if method == 'initialize':
                respond(message_id, {'protocolVersion': (message.get('params') or {}).get('protocolVersion') or PROTOCOL,
                                     'capabilities': {'tools': {'listChanged': False}},
                                     'serverInfo': {'name': 'framewise-review', 'version': '1.0.0'},
                                     'instructions': 'Framewise review agent tools. Start with framewise_blocks, then framewise_start_block and follow do_now.'})
            elif method == 'tools/list':
                respond(message_id, {'tools': tool_list()})
            elif method == 'tools/call':
                params = message.get('params') or {}
                try:
                    value = call(params.get('name'), params.get('arguments') or {})
                    respond(message_id, {'content': [{'type': 'text', 'text': json.dumps(value, ensure_ascii=False)}], 'isError': False})
                except (ToolError, comfy_tools.ComfyError) as exc:
                    respond(message_id, {'content': [{'type': 'text', 'text': str(exc)}], 'isError': True})
                except Exception as exc:  # a bug in a tool is reported to the agent, never kills the server
                    traceback.print_exc(file=sys.stderr)
                    respond(message_id, {'content': [{'type': 'text', 'text': f'{type(exc).__name__}: {exc}'}], 'isError': True})
            elif method == 'ping':
                respond(message_id, {})
            else:
                respond(message_id, error={'code': -32601, 'message': f'Method {method} not found'})
        except Exception as exc:
            respond(message_id, error={'code': -32603, 'message': str(exc)})


if __name__ == '__main__':
    main()
