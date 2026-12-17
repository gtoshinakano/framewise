#!/usr/bin/env python3
"""MCP server (stdio, stdlib only) for the Framewise review agent: the person's checks on a block of cuts.

Tools wrap three things:
* the Framewise API (``FRAMEWISE_URL``): blocks, block status, per-cut packets and sheets, undoable actions, queueing;
* ComfyUI on the RTX (``COMFY_URL``, ``comfy_tools.py``): people detection, tight boxes from SAM3 masks
  (``box_refine.py``), face check, vocal activity, and the ears (Whisper large-v3-turbo re-hearing each transcript line);
* original subtitles from the internet (``subtitle_refs.py``): search, fetch, align with the transcript; held in memory only
  and never logged;
* a vision model for ``framewise_look``/``framewise_compare`` (``FW_LOOK_URL``: the Magnitude Qwen4 proxy on chopper in
  omp/mcp.json, OpenRouter when unset; ``FW_LOOK_MODEL``), because the deciding model may be text-only: it asks a
  question about a sheet or a frame and reads the answer.

Run by OMP from the ``framewise-review`` profile (scripts/review-agent/setup-profile.sh). To add a tool: write a function
``tool_<name>(args)`` returning a dict, and add its entry to ``TOOLS`` (name, description, JSON schema).
Docs: docs/review-agent.md.
"""
import atexit
import base64
import difflib
import io
import json
import os
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import unicodedata
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_tools  # noqa: E402
import subtitle_refs  # noqa: E402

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
OPENROUTER = 'https://openrouter.ai/api/v1/chat/completions'
# Where framewise_look/compare send pictures: OpenRouter by default, or any llama-server-compatible /v1 endpoint
# (the Magnitude proxy on chopper, :8087). Local: FW_LOOK_KEY_FILE (or FW_LOOK_API_KEY) and thinking off; an empty
# FW_LOOK_MODEL sends no model id, so the proxy answers with the model it has loaded and never swaps.
LOOK_URL = os.environ.get('FW_LOOK_URL', '').strip().rstrip('/') or OPENROUTER
if not LOOK_URL.endswith('/chat/completions'):
    LOOK_URL += '/chat/completions'
LOOK_REMOTE = LOOK_URL.startswith('https://openrouter.ai/')
LOOK_MODEL = os.environ.get('FW_LOOK_MODEL', 'qwen/qwen4-35b-a3b' if LOOK_REMOTE else '').strip()


def _profile_default_model():
    """The profile's default role (setup-profile.sh copies it from the global omp), for provenance when OMP was started
    without run-block.sh and so without FW_AGENT_MODEL. Without the provider and a trailing thinking level."""
    path = os.path.expanduser('~/.omp/profiles/framewise-review/agent/config.yml')
    try:
        with open(path, encoding='utf-8') as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    in_roles = False
    for line in lines:
        if line.startswith('modelRoles:'):
            in_roles = True
        elif in_roles and line.startswith('  default:'):
            model = line.split(':', 1)[1].strip().strip('\'"')
            model = model.split('/', 1)[-1]
            head, _, level = model.rpartition(':')
            return head if head and level in ('off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'auto') else model
        elif in_roles and line and not line.startswith(' '):
            break
    return None


AGENT_MODEL = os.environ.get('FW_AGENT_MODEL', '').strip() or _profile_default_model()
LOOK_LABEL = LOOK_MODEL or f"the loaded model at {LOOK_URL.rsplit('/v1/', 1)[0]}"


def _look_key():
    if LOOK_REMOTE:
        return os.environ.get('OPENROUTER_API_KEY')
    path = os.path.expanduser(os.environ.get('FW_LOOK_KEY_FILE', '').strip())
    if path:
        try:
            return open(path, encoding='utf-8').read().strip()
        except OSError as exc:
            raise ToolError(f'Cannot read FW_LOOK_KEY_FILE ({exc}), so nothing can look at pictures')
    return os.environ.get('FW_LOOK_API_KEY', '').strip() or None
PROTOCOL = '2025-06-18'
# mode: None (nothing chosen), 'session' (framewise_focus: the person's episode, any cut, what they ask) or 'block'
# (framewise_start_block: one block in the fixed phase order, run-block.sh).
STATE = {'mode': None, 'episode': None, 'episode_name': None, 'from_cut': None, 'to_cut': None, 'run_id': None, 'cuts': {},
         'look_cost': 0.0, 'looks': 0, 'looks_at': {}, 'refusals': {}, 'heard': set(), 'words_heard': set(), 'finish_refused': 0, 'compared': {},
         'protected_seen': set(), 'last_queued': None, 'refs_seen': False}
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
        raise ToolError('No episode yet: call framewise_focus(project, episode) first (or name the episode id)')
    if len(str(value)) < 30:  # a title fragment such as "Episode 3"
        matches = find_episodes(value, args.get('project'))
        if len(matches) != 1:
            raise ToolError(f'"{value}" matches {len(matches)} episodes ({", ".join(m["name"] for m in matches[:8])}); '
                            'name the project too, or use the id from framewise_episodes')
        return matches[0]['id']
    return value


def episodes():
    return [{'id': item['id'], 'name': f"{project.get('title')} / {item.get('title')}", 'project': project.get('title') or '',
             'title': item.get('title') or '', 'status': item.get('status')}
            for project in api('GET', '/api/projects') for item in project.get('episodes') or []]


def _words(text):
    import re
    return re.findall(r'[a-z0-9]+', str(text or '').lower())


def _project_matches(query, title):
    """A project named in full, in part ("buta"), or by its initials ("SBY" for "Seishun Buta Yarou")."""
    words, wanted = _words(title), _words(query)
    if not wanted:
        return True
    joined = ' '.join(words)
    if ' '.join(wanted) in joined or all(any(word.startswith(part) for word in words) for part in wanted):
        return True
    initials = ''.join(word[0] for word in words)
    return len(wanted) == 1 and len(wanted[0]) >= 2 and wanted[0] == initials


def _episode_matches(query, title):
    """An episode named by its number ("3", "Episode 3", "ep3") or by words of its title."""
    import re
    numbers = re.findall(r'\d+', str(query))
    if numbers:
        return numbers[-1].lstrip('0') in [number.lstrip('0') for number in re.findall(r'\d+', str(title))]
    wanted = _words(query)
    return all(part in _words(title) for part in wanted if part not in ('episode', 'ep'))


def find_episodes(episode, project=None):
    """Episodes whose title matches ``episode`` (and whose project matches ``project``). Without a project, ``episode`` may
    hold both ("Episode 3 of Seishun Buta Yarou", "SBY 3")."""
    found = episodes()
    if project:
        return [item for item in found if _project_matches(project, item['project']) and _episode_matches(episode, item['title'])]
    text = str(episode)
    for splitter in (' of ', ' from ', ' in ', ' - ', ' / '):
        if splitter in text.lower():
            head, tail = text[:text.lower().index(splitter)], text[text.lower().index(splitter) + len(splitter):]
            for ep, proj in ((head, tail), (tail, head)):
                matches = [item for item in found if _project_matches(proj, item['project']) and _episode_matches(ep, item['title'])]
                if matches:
                    return matches
    matches = [item for item in found if _episode_matches(text, item['title'])]
    if len({item['project'] for item in matches}) > 1:  # "SBY 3": the words around the number name the project
        import re
        rest = re.sub(r'\b(episode|ep)?\s*\d+\b', ' ', text, flags=re.I).strip()
        narrowed = [item for item in matches if rest and _project_matches(rest, item['project'])]
        return narrowed or matches
    return matches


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
    if (STATE['mode'] == 'block' and STATE['from_cut'] and not (STATE['from_cut'] <= int(text) <= STATE['to_cut'])
            and not args.get('outside_block')):
        raise ToolError(f"Cut {text} is outside the block {STATE['from_cut']}-{STATE['to_cut']}; pass outside_block=true to read it anyway")
    return found


def link(episode, cut, place='analysis'):
    return f"{FRAMEWISE}/#/episode/{episode}/cut/{cut}{PLACES.get(place, '/analysis')}"


# --- vision -----------------------------------------------------------------------------------------------------------------

def look(images, question, context=''):
    key = _look_key()
    if LOOK_REMOTE and not key:
        raise ToolError('OPENROUTER_API_KEY is not set for the MCP server, so nothing can look at pictures')
    content = [{'type': 'text', 'text': (context + '\n\n' if context else '') + question}]
    for image in images:
        content.append({'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(image).decode()}})
    system = ('You are the eyes of a reviewer who cannot see. Answer only what the picture shows, briefly and concretely: count people, '
              'say screen-left/right, hair, clothes, face visible or not, who looks at whom. Say "cannot tell" when the picture does not show it. '
              'Never guess a name you cannot confirm from the reference crops or the description you were given.')
    body = {'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}], 'max_tokens': 700, 'temperature': 0.2}
    if LOOK_MODEL:
        body['model'] = LOOK_MODEL
    if LOOK_REMOTE:
        body.update(reasoning={'effort': 'low'}, usage={'include': True})
    else:  # llama-server/Magnitude: no reasoning, or it can spend max_tokens thinking and answer nothing
        body['chat_template_kwargs'] = {'enable_thinking': False}
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = f'Bearer {key}'
    request = urllib.request.Request(LOOK_URL, data=json.dumps(body).encode(), headers=headers)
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
    raise ToolError(f'The vision model ({LOOK_LABEL}) failed: {last}')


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
    query = str(args.get('query') or '').strip()
    found = find_episodes(query, args.get('project')) if query else (
        [item for item in episodes() if _project_matches(args['project'], item['project'])] if args.get('project') else episodes())
    return {'episodes': [{key: item[key] for key in ('id', 'name', 'status')} for item in found]}


def tool_blocks(args):
    episode = episode_id(args)
    data = api('GET', f'/api/episodes/{episode}/review-agent/blocks', params={'max_seconds': args.get('max_seconds'), 'status': 'true' if args.get('status', True) else 'false'})
    return data


PHASE_GUIDE = {
    'prepare': ('Some cuts have no first-frame boxes or Target frames, or their Target frames are out of date after a first-frame edit '
                '(stale_target_frames). Call framewise_queue with step "prepare_cuts" once (it also detects out-of-date ones again), then framewise_wait.'),
    'characters': ('For each listed cut: framewise_cut(surface="characters"), framewise_detect_people(frame="first") and, when a name or a box is in '
                   'doubt, framewise_look(surface="characters"). Name every box of a person who matters, remove boxes of background/secondary '
                   'people and duplicates, split two people in one box (remove + add with the detector boxes), then framewise_refine_boxes(cut) '
                   'to fit the boxes to the people (apply its actions). Then framewise_cut(surface="targets"): look at flagged frames, fix '
                   'boxes/colours (framewise_refine_boxes with frame="F3" fits a frame\'s boxes), name colours, mark frames reviewed. '
                   'Apply with framewise_apply.'),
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
    STATE.update(mode='block', episode=episode, from_cut=from_cut, to_cut=to_cut, run_id=run['id'], protected_seen=set(), last_queued=None)
    STATE['cuts'].pop(episode, None)
    STATE.update(looks=0, look_cost=0.0, looks_at={}, refusals={}, heard=set(), words_heard=set(), finish_refused=0, compared={})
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
    if STATE['mode'] != 'block':
        return {'note': 'Go on with what the person asked; when it is done, report and stop.'}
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
    return {'answer': answer, 'model': LOOK_LABEL, 'cost_usd': round(cost, 6)}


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


def _points(value, name):
    """``[x, y]`` or ``[[x, y], …]`` in packet pixels → a list of pairs."""
    if value in (None, '', []):
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ToolError(f'{name} must be [x, y] or [[x, y], …] in packet pixels') from None
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        value = [value]
    try:
        return [(float(p[0]), float(p[1])) for p in value]
    except (TypeError, ValueError, IndexError):
        raise ToolError(f'{name} must be [x, y] or [[x, y], …] in packet pixels') from None


def _refine_targets(args, boxes):
    """What to refine: every box (default), one box, or a new person from a rough ``xyxy`` and/or a ``point``."""
    point = _points(args.get('point'), 'point')
    if args.get('xyxy') or point:
        rough = [float(v) for v in args['xyxy']] if args.get('xyxy') else None
        if rough is not None and (len(rough) != 4 or rough[2] <= rough[0] or rough[3] <= rough[1]):
            raise ToolError('xyxy must be [x1, y1, x2, y2] with x2 > x1 and y2 > y1 (packet pixels)')
        return [{'name': None, 'xyxy': rough, 'point': point[0] if point else None}]
    wanted = str(args.get('box') or 'all').strip()
    if wanted.lower() == 'all':
        if not boxes:
            raise ToolError('This frame has no boxes; give xyxy (a rough box) or point (on the person) to draw a new one')
        return [{'name': box['name'], 'xyxy': box['xyxy'], 'point': None} for box in boxes]
    box = next((item for item in boxes if item['name'].lower() in (wanted.lower(), f'colour {wanted}'.lower())), None)
    if not box:
        raise ToolError(f'"{wanted}" is not a box on this frame; boxes: {", ".join(item["name"] for item in boxes) or "none"}')
    return [{'name': box['name'], 'xyxy': box['xyxy'], 'point': None}]


def _refine_action(frame, first, target, xyxy, why):
    if first:
        return ({'do': 'resize', 'box': target['name'], 'xyxy': xyxy, 'why': why} if target['name'] else
                {'do': 'add', 'xyxy': xyxy, 'why': why})
    if target['name']:
        return {'do': 'move_box', 'frame': frame, 'colour': int(target['name'].split()[-1]), 'xyxy': xyxy, 'why': why}
    return {'do': 'add_box', 'frame': frame, 'xyxy': xyxy, 'why': why}


def tool_refine_boxes(args):
    """Tight boxes from SAM3 person masks: each target box against the person detector's masks and a box-prompt mask of
    the same area (``box_refine.decide``). Returns per box the fitted ``xyxy`` with a ready ``action`` for
    framewise_apply; ``apply: true`` sends the high and medium ones through framewise_apply (every guard still runs)."""
    import box_refine
    cut = cut_id(args)
    frame = str(args.get('frame') or 'first')
    first = frame.lower() == 'first'
    image, boxes, size, packet = _frame_and_boxes(cut, frame)
    frame = 'first' if first else frame.upper()
    targets = _refine_targets(args, boxes)
    picture = comfy_tools.image_size(image)
    scale = size[0] / picture[0]  # packet pixels per picture pixel

    def to_picture(box):
        return [value / scale for value in box]
    prompts = [box_refine.grow(to_picture(t['xyxy']), 0.05, picture) for t in targets if t['xyxy'] is not None]
    negative = [to_picture(p) for p in _points(args.get('negative_points'), 'negative_points')]
    point = next((to_picture(t['point']) for t in targets if t['point'] is not None), None)
    found = comfy_tools.segment(image, prompts, prompt=args.get('prompt') or 'person', threshold=float(args.get('threshold') or 0.3),
                                positive=[point] if point else None, negative=negative or None)
    instances = []
    for item in found['instances']:
        # The person's blobs inside the detector's own box: occluders (a railing, a subtitle) split one person into parts.
        main = box_refine.main_box(item['mask'], within=box_refine.grow(item['xyxy'], 0.05, picture))
        if main:
            instances.append({'xyxy': main['xyxy'], 'area': main['area'], 'score': item['score'], 'mask': item['mask']})
    app_boxes = [to_picture(box['xyxy']) for box in boxes]
    owner_of = box_refine.owners(instances, app_boxes)
    pad = max(0.0, min(0.2, float(args.get('pad') if args.get('pad') is not None else 0.02)))
    if first:
        person_set = {box['box']: box.get('set_by_person') for box in packet.get('boxes') or []}
    else:
        entry = next((item for item in packet.get('frames') or [] if item['frame'].upper() == frame), {})
        person_set = {}
    mirror = not first and entry.get('mirror_of_first_frame')
    why = str(args.get('why') or 'fitted to the person\'s SAM3 mask')[:300]
    results, prompt_index = [], 0
    for target in targets:
        old = to_picture(target['xyxy']) if target['xyxy'] is not None else None
        mask = None
        if old is not None:
            mask = found['boxes'][prompt_index]
            prompt_index += 1
        if target['point'] is not None and found['point'] is not None:
            mask = found['point']  # a point says which person more surely than a rough box
        region = box_refine.grow(old, 0.15, picture) if old is not None and target['point'] is None else None
        prompt = box_refine.main_box(mask, within=region) if mask is not None else None
        if prompt:
            prompt['mask'] = mask
        index = next((i for i, box in enumerate(boxes) if box['name'] == target['name']), None)
        choice = box_refine.decide(old, instances, prompt, owner_of=owner_of, index=index,
                                   point=to_picture(target['point']) if target['point'] is not None else None, size=picture)
        item = {'box': target['name'] or 'new', 'old': target['xyxy'], 'confidence': choice['confidence'], 'source': choice['source']}
        if choice['xyxy'] is None:
            results.append({**item, 'xyxy': None, 'warnings': choice['warnings']})
            continue
        xyxy = box_refine.finish(choice['xyxy'], pad=pad, size=picture, scale=scale)
        item['xyxy'] = xyxy
        warnings = list(choice['warnings'])
        edges = box_refine.at_edges(choice['xyxy'], picture)
        if edges:
            item['cut_by_frame_edge'] = edges
        if old is not None:
            item['change'] = {'iou_with_old': round(box_refine.iou(xyxy, target['xyxy']), 2),
                              'area_vs_old': round(box_refine.area(xyxy) / max(1e-6, box_refine.area(target['xyxy'])), 2)}
        if choice['alternatives']:
            item['alternatives'] = [{'xyxy': box_refine.finish(alt['xyxy'], pad=pad, size=picture, scale=scale), 'from': alt['from']}
                                    for alt in choice['alternatives']]
        if choice['people_inside']:
            item['people_inside'] = [box_refine.finish(box, pad=pad, size=picture, scale=scale) for box in choice['people_inside']]
        if old is not None and item['change']['iou_with_old'] >= box_refine.TIGHT_IOU:
            item['already_fits'] = True
        elif person_set.get(target['name']):
            warnings.append('Set by the person: the app keeps it as they left it.')
        elif mirror:
            warnings.append('F1 mirrors the first frame: fit the first-frame box instead (frame="first").')
        elif choice['people_inside']:
            pass  # a split, not a resize: the agent adds one box per person and removes this one
        else:
            item['_action'] = _refine_action(frame, first, target, xyxy, why)
            if choice['confidence'] in ('high', 'medium'):
                item['action'] = item['_action']
            else:
                warnings.append('Low confidence: no action. verify=true lets the vision model check it (a FITS answer gives the action), '
                                'or use an alternative, or leave the box.')
        if warnings:
            item['warnings'] = warnings
        results.append(item)

    if args.get('verify'):
        for item in results:
            if not item.get('_action'):
                continue  # nothing it could change (fits already, set by the person, a split, nothing found): no look spent
            where = (cut, frame, f"refine {item['box']}")
            if STATE['looks_at'].get(where, 0) >= LOOKS_PER_FRAME or STATE['looks'] >= LOOKS_PER_BLOCK:
                item['verified'] = 'skipped: look budget used'
                continue
            STATE['looks_at'][where] = STATE['looks_at'].get(where, 0) + 1
            new = to_picture(item['xyxy'])
            drawn = [(new, 'lime')] + ([(to_picture(item['old']), 'yellow')] if item.get('old') else [])
            area_of_interest = box_refine.grow(box_refine.union_box([box for box, _ in drawn]), 0.35, picture)
            sheet = comfy_tools.overlay(image, drawn, crop=area_of_interest)
            answer, _cost = look([sheet], 'The green box is a proposed box for one person' + (' (the yellow box is the old one)' if item.get('old') else '') +
                                 '. Does the green box fit exactly one whole visible person, edge to edge, without cutting off the head, hair, '
                                 'hands or feet and without much empty space? Answer FITS, TOO_BIG, TOO_SMALL, OFF (misplaced), TWO_PEOPLE or '
                                 'NO_PERSON, then one short sentence.')
            verdict = next((word for word in ('FITS', 'TOO_BIG', 'TOO_SMALL', 'OFF', 'TWO_PEOPLE', 'NO_PERSON') if answer.strip().upper().startswith(word)), 'UNCLEAR')
            item['verified'] = {'verdict': verdict, 'answer': answer}
            if verdict == 'FITS' and item.get('_action') and not item.get('action'):
                item['action'] = item['_action']
                item['confidence'] = 'verified'
            elif verdict != 'FITS' and item.pop('action', None):
                item.setdefault('warnings', []).append(f'The look answered {verdict}: the action was withdrawn. Decide from the alternatives or leave the box.')

    for item in results:
        item.pop('_action', None)
    report = {'frame': frame, 'image_size': size, 'boxes': results, 'seconds': found['seconds'],
              'note': ('xyxy are packet pixels, fitted to SAM3 masks (padding %.0f%%). Send each "action" with framewise_apply as it is; '
                       'people_inside means a box holds two people: split it (add one box per person, remove the old one) in one request.') % (pad * 100)}
    if args.get('apply'):
        actions = [item['action'] for item in results if item.get('action')]
        if actions:
            report['applied'] = tool_apply({'cut': args.get('cut'), 'episode': args.get('episode'), 'outside_block': args.get('outside_block'),
                                            'surface': 'characters' if first else 'targets', 'actions': actions})
        else:
            report['applied'] = {'note': 'Nothing to apply: no box had a high or medium confidence fit that differs from the old one.'}
    return report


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
    STATE['words_heard'].add(cut_id(args))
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
    if not STATE['run_id']:  # every change belongs to an undoable run
        _open_session(episode_id(args))
    surface = args.get('surface')
    actions = args.get('actions')
    if isinstance(actions, str):
        try:
            actions = json.loads(actions)
        except ValueError:
            raise ToolError('actions must be a list of objects') from None
    editing = [a for a in actions or [] if isinstance(a, dict) and str(a.get('do') or '').lower() in LINE_EDITS]
    if surface == 'voices' and editing and cut not in STATE['words_heard'] and not args.get('dry_run'):
        return {'refused': [{'action': action, 'reason': 'Hear the cut first: framewise_hear re-hears every line with Whisper (words in the '
                             'spoken language, phrase times, speech no line covers); when the ears fail (out of memory), framewise_listen '
                             'on the cut counts too. Change words, times or line boundaries only from what you heard (and the original '
                             'subtitles, framewise_subtitles_for_cut, when you have them: they are optional).'} for action in editing]}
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
        result['now']['lines'] = [{key: line[key] for key in ('line', 'from', 'to', 'speaker', 'text', 'flags', 'set_by_person') if line.get(key) is not None}
                                  for line in now.get('lines') or []]
    return result


# --- the transcript: ears, voice references, original subtitles -------------------------------------------------------------

# The voices surface's line edits (and the names the app also accepts for them): each needs the cut heard first.
LINE_EDITS = {'retime', 'split', 'merge', 'rewrite', 'remove', 'delete', 'delete_line', 'remove_line', 'drop', 'timing', 'adjust', 'move_line', 'set_times', 'split_line', 'merge_lines', 'join', 'text',
              'set_text', 'fix_text', 'translate', 'transcribe'}
HEAR_PAD = 0.4
# Whisper gets at most this much audio per ComfyUI run. Longer audio switches transformers to long-form generation,
# whose memory blew up on the recogniser's own loops over silence (cut 214 of Aishiteruze Ep 2 failed with "out of
# memory" with 6.2 GB free, 2026-12-17); a short window decodes at most 448 tokens and peaked at about 4.9 GB.
HEAR_WINDOW = 25.0


def hear_windows(start, end, lines, window=HEAR_WINDOW):
    """Split ``[start, end]`` into consecutive windows of at most ``window`` seconds, cut in a silence between lines
    when one lies in the last 20 s of a window, and each window's turns (line handle, seconds of the window)."""
    spans = sorted((max(line['from'], start), min(line['to'], end), line['line']) for line in lines)
    spans = [(a, b, handle) for a, b, handle in spans if b - a > 0.05]
    windows, at = [], start
    while at < end - 0.05:
        limit = min(end, at + window)
        stop = limit
        if limit < end:
            gaps = [b for a, b, _ in spans if at + 5 < b <= limit and not any(x < b < y for x, y, _ in spans)]
            stop = max(gaps) + 0.05 if gaps else limit
            stop = min(stop, limit)
        turns = [{'start': round(max(a, at) - at, 3), 'end': round(min(b, stop) - at, 3), 'speaker': handle}
                 for a, b, handle in spans if min(b, stop) - max(a, at) > 0.05]
        windows.append((at, stop, turns))
        at = stop
    return windows


def _content(text):
    return [char.lower() for char in unicodedata.normalize('NFKC', text or '') if unicodedata.category(char)[0] in 'LN']


def _similar(a, b):
    a, b = _content(a), _content(b)
    if not a or not b:
        return 0.0
    return round(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), 2)


def _written_in(text, language):
    """True when ``text`` is written in ``language``'s script (Japanese: kana or kanji; Latin-script languages: letters)."""
    chars = [char for char in text or '' if char.isalpha()]
    if not chars:
        return False
    if language == 'Japanese':
        return any('\u3040' <= char <= '\u30ff' or '\u3400' <= char <= '\u9fff' for char in chars)
    if language == 'Korean':
        return any('\uac00' <= char <= '\ud7af' for char in chars)
    if language == 'Chinese':
        return any('\u3400' <= char <= '\u9fff' for char in chars)
    return sum(char.isascii() for char in chars) / len(chars) > 0.5


def tool_hear(args):
    """The ears: Whisper (RTX ComfyUI) re-hears every line of the cut on its own, in the spoken language."""
    cut = cut_id(args)
    packet = api('GET', f'/api/cuts/{cut}/review-agent/voices')
    lines = packet.get('lines') or []
    start = args.get('start')
    end = args.get('end')
    start = float(start) if start is not None else min([0.0] + [line['from'] for line in lines]) - HEAR_PAD
    end = float(end) if end is not None else max([packet['seconds']] + [line['to'] for line in lines]) + HEAR_PAD
    start = max(start, -float(packet.get('starts_at') or 0.0))
    if end - start > 120:
        raise ToolError(f'At most 120 s at a time (this span is {end - start:.0f} s): give start and end in clip seconds and hear the cut in parts')
    if end - start < 0.3:
        raise ToolError('Give a span of at least 0.3 s')
    language = args.get('language') or packet.get('spoken_language') or 'auto'
    joiner = '' if language in ('Japanese', 'Chinese') else ' '
    by_line, extra, seconds, whisper = {}, [], 0.0, None
    for a, b, turns in hear_windows(start, end, lines):
        wav = api('GET', f'/api/cuts/{cut}/review-agent/audio', params={'start': round(a, 3), 'end': round(b, 3)}, raw=True)
        heard = comfy_tools.hear(wav, turns, language=language)
        seconds += heard['seconds']
        whisper = heard['whisper']
        for item in heard['lines']:
            phrases = [{'text': word['text'], 'from': round(a + word['start'], 2), 'to': round(a + word['end'], 2)} for word in item.get('words') or []]
            if item.get('found_by'):
                if (item.get('text') or '').strip():
                    extra.append({'from': round(a + item['start'], 2), 'to': round(a + item['end'], 2), 'text': item['text'], 'near': item.get('speaker')})
                continue
            entry = by_line.setdefault(item['speaker'], {'text': '', 'phrases': []})
            entry['text'] = (entry['text'] + joiner + (item.get('text') or '')).strip()
            entry['phrases'] += phrases
    out = []
    for line in lines:
        row = {'line': line['line'], 'from': line['from'], 'to': line['to'], 'app_text': line['text']}
        for key in ('speaker', 'flags', 'set_by_person'):
            if line.get(key):
                row[key] = line[key]
        found = by_line.get(line['line'])
        if found is None:
            row['heard'] = None  # outside the span heard, or too short
            out.append(row)
            continue
        row['heard'] = found['text']
        row['phrases'] = found['phrases']
        row['same_words'] = _similar(line['text'], found['text'])
        hints = []
        if not found['text']:
            hints.append('nothing heard: maybe no voice there; if framewise_vocal_activity also finds none under it, remove the line')
        elif row['same_words'] < 0.5:
            hints.append('the words differ: decide which is right (the subtitles, framewise_listen, the scene)')
        if language not in (None, 'auto') and found['text'] and not _written_in(line['text'], language) and _written_in(found['text'], language):
            hints.append(f'the app line is not in {language} but the voice was heard in it: rewrite it as heard')
        phrases = found['phrases']
        if len(phrases) >= 2:
            cuts_at = [b['from'] for a, b in zip(phrases, phrases[1:]) if b['from'] - a['to'] >= 0.25]
            if cuts_at and ('long' in (line.get('flags') or []) or line['to'] - line['from'] > 5):
                hints.append(f"several phrases with pauses: a split candidate at {', '.join(f'{t:.2f}' for t in cuts_at)} (check who speaks each)")
        if phrases:
            edges = [phrases[0]['from'], phrases[-1]['to']]
            if abs(edges[0] - line['from']) > 0.35 or abs(edges[1] - line['to']) > 0.35:
                row['voice_edges'] = edges
                hints.append('the voice starts or ends away from the line\'s times: a retime candidate (Whisper times are rough, about ±0.3 s)')
        if hints:
            row['hints'] = hints
        out.append(row)
    STATE['heard'].add(cut)
    STATE['words_heard'].add(cut)
    return {'cut': packet['cut'], 'language': language, 'whisper': whisper, 'seconds': round(seconds, 1), 'span': [round(start, 2), round(end, 2)],
            'lines': out, **({'speech_without_line': extra} if extra else {}),
            'note': ('Clip seconds. heard is Whisper (large-v3-turbo) on the voices alone, told the spoken language: it transcribes, never '
                     'translates. Its words are strong evidence, not truth: on silence or music it can invent a stock phrase, and it never '
                     'knows who speaks (voice_scores, the picture and framewise_listen do). Lines marked set_by_person are the person\'s: '
                     'leave them exactly as they are.')}


def _wav_seconds(data):
    try:
        with wave.open(io.BytesIO(data)) as handle:
            return handle.getnframes() / float(handle.getframerate())
    except (wave.Error, EOFError):
        return None


def tool_hear_reference(args):
    """Hear one voice sample: the words in it and whether other speech is there (Whisper on the separated voices)."""
    sample = str(args.get('sample') or '').strip()
    if not sample:
        raise ToolError('Give sample: a sample id from framewise_voice_refs')
    wav = api('GET', f'/api/voice-samples/{urllib.parse.quote(sample)}/audio', raw=True)
    seconds = _wav_seconds(wav)
    if not seconds:
        raise ToolError('The sample\'s audio could not be read')
    heard = comfy_tools.hear(wav, [{'start': 0.0, 'end': round(seconds, 3), 'speaker': 'sample'}], language=args.get('language') or 'auto')
    lines = heard['lines']
    main = next((line for line in lines if not line.get('found_by')), None)
    return {'sample': sample, 'seconds': round(seconds, 1), 'heard': main['text'] if main else '',
            'phrases': [{'text': w['text'], 'from': w['start'], 'to': w['end']} for w in (main or {}).get('words') or []],
            'note': ('A good sample is one clear voice speaking most of the time, without music, effects or a second voice. Compare the words '
                     'with the character\'s lines; Whisper cannot tell voices apart, so listen for a second speaker with framewise_listen on '
                     'the sample\'s ranges in its episode when unsure.')}


def tool_transcript(args):
    episode = episode_id(args)
    params = {'cuts': _cut_list(args['cuts']) if args.get('cuts') else None}
    return api('GET', f'/api/episodes/{episode}/review-agent/transcript', params=params)


def tool_voice_refs(args):
    episode = episode_id(args)
    STATE['refs_seen'] = True
    return api('GET', f'/api/episodes/{episode}/review-agent/voice-references', params={'character': args.get('character')})


def tool_voice_refs_apply(args):
    episode = episode_id(args)
    actions = args.get('actions')
    if isinstance(actions, str):
        try:
            actions = json.loads(actions)
        except ValueError:
            raise ToolError('actions must be a list of objects') from None
    if not isinstance(actions, list) or not actions:
        raise ToolError('Give actions: [{"do": "add", "character": "Name", "lines": ["<line id>", …], "why": "…"}] or [{"do": "remove", "sample": "<id>", "why": "…"}]')
    if not STATE['refs_seen']:
        raise ToolError('Read framewise_voice_refs first: it lists the samples, how each behaves and the lines that make good new ones')
    if STATE['mode'] == 'block' and any(isinstance(a, dict) and a.get('person_agreed') for a in actions):
        raise ToolError('Block mode has no person to ask: a sample the person made is never removed here')
    if not STATE['run_id']:
        _open_session(episode)
    return api('POST', f'/api/episodes/{episode}/review-agent/voice-references',
               {'actions': actions, 'run_id': STATE['run_id'], 'model': AGENT_MODEL, 'dry_run': bool(args.get('dry_run'))})


def _subtitle_error(function, *values):
    try:
        return function(*values)
    except subtitle_refs.SubtitleError as exc:
        raise ToolError(str(exc)) from None


def tool_subtitles_search(args):
    return {**_subtitle_error(subtitle_refs.search, args.get('query')),
            'note': ('Pick the episode\'s own file in the spoken language (Japanese for a Japanese episode); kitsunekko folders list files per '
                     'episode. framewise_subtitles_fetch reads a page\'s links or parses a file; nothing downloaded is written to disk.')}


def tool_subtitles_fetch(args):
    episode = episode_id(args)
    result = _subtitle_error(subtitle_refs.fetch, str(args.get('url') or '').strip())
    STATE['subs_episode'] = episode
    if result.get('refs'):
        result['note'] = ('In memory only. Check it is this episode: framewise_subtitles_for_cut aligns it with the transcript and says how much '
                          'matched. Call framewise_subtitles_forget when done (switching episode forgets them too).')
    return result


def tool_subtitles_for_cut(args):
    episode = episode_id(args)
    cut = cut_id(args)
    ref = str(args.get('ref') or '').strip() or (next(iter(subtitle_refs.REFS), None) if len(subtitle_refs.REFS) == 1 else None)
    if not ref:
        raise ToolError(f"Give ref (one of: {', '.join(subtitle_refs.REFS) or 'none fetched yet: framewise_subtitles_fetch first'})")
    packet = api('GET', f'/api/cuts/{cut}/review-agent/voices')
    base = float(packet.get('starts_at') or 0.0)
    lines = []
    if args.get('offset') is None and (ref, episode) not in subtitle_refs.ALIGNED:
        lines = api('GET', f'/api/episodes/{episode}/transcript')
    state, cues = _subtitle_error(subtitle_refs.window, ref, episode, lines, base - 1.0, base + float(packet['seconds']) + 1.0, args.get('offset'))
    if not cues:
        return {'alignment': state, 'cues': [], 'note': state.get('note') or 'No caption falls in this cut.'}
    rows = []
    for line in packet.get('lines') or []:
        a, b = base + line['from'], base + line['to']
        over = [cue for cue in cues if min(b, cue['to']) - max(a, cue['from']) > 0.1]
        if over:
            text = ''.join(cue['text'] for cue in over)
            rows.append({'line': line['line'], 'app_text': line['text'], 'subtitles': text, 'same_words': _similar(line['text'], text),
                         **({'set_by_person': True} if line.get('set_by_person') else {})})
    return {'cut': packet['cut'], 'alignment': state,
            'cues': [{'from': round(cue['from'] - base, 2), 'to': round(cue['to'] - base, 2), 'text': cue['text'], **({'tag': cue['tag']} if cue.get('tag') else {})}
                     for cue in cues], 'by_line': rows,
            'note': ('Clip seconds. Captions are written for reading: they drop fillers and repeats, merge or split sentences, and their times '
                     'are rough, so take their words (and spellings of names), never their times. Hear the cut before you rewrite from them.')}


def tool_subtitles_forget(args):
    dropped = subtitle_refs.forget(args.get('ref') or None)
    return {'forgotten': dropped, 'still_in_memory': [item['ref'] for item in subtitle_refs.summary()]}


atexit.register(subtitle_refs.forget)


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
    if STATE['mode'] != 'block':
        raise ToolError('framewise_queue is the block workflow\'s step. Working for the person, use framewise_run(step, cuts or where): it '
                        'queues only the cuts that need it and never replaces the person\'s own work without asking.')
    result = tool_queue(args)
    if _queued_nothing(result):
        state = _status(episode_id(args), int(args.get('from_cut') or STATE['from_cut']), int(args.get('to_cut') or STATE['to_cut']))
        return {'queued_nothing': True, 'answer': result, 'do_now': state['do_now'], 'phases': state['phases'],
                'note': ('Nothing was queued: the app has no missing or out-of-date work for this step on these cuts. Do not queue it again; '
                         'if the phase does not move, finish the block and name the cuts that stay in it.')}
    return result


def tool_wait(args):
    episode = episode_id(args)
    limit = min(1800, max(10, int(args.get('timeout_seconds') or 600)))
    started = time.time()
    if STATE['mode'] != 'block' or args.get('cuts'):
        cuts = _cut_list(args.get('cuts')) or STATE['last_queued']
        params = {'cuts': cuts} if cuts else None
        while True:
            state = api('GET', f'/api/episodes/{episode}/review-agent/activity', params=params)
            if not state['jobs'] or time.time() - started > limit:
                state.update(waited_seconds=round(time.time() - started), cuts=cuts or 'all')
                if state['jobs']:
                    state['note'] = 'Still running: call framewise_wait again, or tell the person it is still working and stop.'
                return state
            time.sleep(15)
    from_cut, to_cut = int(args.get('from_cut') or STATE['from_cut'] or 0), int(args.get('to_cut') or STATE['to_cut'] or 0)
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
    if STATE['mode'] != 'block' or not STATE['run_id']:
        raise ToolError('No block was started. Working for the person there is nothing to finish: report what you did and the links.')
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
               'looks': STATE['looks'], 'look_cost_usd': round(STATE['look_cost'], 4), 'agent_model': AGENT_MODEL, 'look_model': LOOK_LABEL}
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


# --- working for the person: one episode, any cut, what they ask ------------------------------------------------------------

def _cut_list(value):
    """Cut numbers as the API takes them ("1-43, 50"), from a list or a string; None for every cut."""
    if value in (None, '', [], 'all'):
        return None
    if isinstance(value, (list, tuple)):
        return ', '.join(str(item) for item in value)
    return str(value)


def _numbers(value):
    """The same, as a list of ints (for the MCP's own checks)."""
    import re
    text = _cut_list(value)
    if text is None:
        return []
    found = set()
    for part in re.split(r'[,\s]+', text.strip()):
        match = re.fullmatch(r'(\d+)\s*(?:-|–|\.\.|to)\s*(\d+)', part)
        if match:
            first, last = sorted((int(match.group(1)), int(match.group(2))))
            found.update(range(first, last + 1))
        elif part.isdigit():
            found.add(int(part))
        elif part:
            raise ToolError(f'"{part}" is not a cut number or a range like 1-43')
    return sorted(found)


def _close_run(reason):
    if STATE['run_id']:
        try:
            api('POST', f"/api/agent-runs/{STATE['run_id']}/finish", {'summary': {'text': reason, 'looks': STATE['looks'],
                                                                              'agent_model': AGENT_MODEL, 'look_model': LOOK_LABEL}})
        except ToolError:
            pass


def _open_session(episode, name=None):
    """One undoable agent run per episode the person works on; every change the agent applies is grouped under it."""
    if STATE['mode'] == 'session' and STATE['episode'] == episode and STATE['run_id']:
        return STATE['run_id']
    _close_run('the person switched to another episode' if STATE['run_id'] else '')
    run = api('POST', f'/api/episodes/{episode}/review-agent/runs', {'agent': 'omp-reviewer', 'model': AGENT_MODEL})
    STATE['cuts'].pop(episode, None)
    STATE.update(mode='session', episode=episode, episode_name=name, from_cut=None, to_cut=None, run_id=run['id'], looks=0, look_cost=0.0,
                 looks_at={}, refusals={}, heard=set(), words_heard=set(), finish_refused=0, compared={}, protected_seen=set(), last_queued=None, refs_seen=False)
    subtitle_refs.forget()  # subtitles fetched for another episode are dropped with it
    return run['id']


def tool_focus(args):
    """Find the episode the person names and make it the one every later call works on."""
    text, project = str(args.get('episode') or '').strip(), str(args.get('project') or '').strip()
    if not text and not project:
        if STATE['episode']:
            return {'focus': STATE['episode_name'] or STATE['episode'], 'episode_id': STATE['episode'], 'mode': STATE['mode']}
        raise ToolError('Name the episode (and its project) the person wants to work on')
    import re
    if re.fullmatch(r'[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}', text.lower()):  # an episode id
        matches = [item for item in episodes() if item['id'] == text.lower()]
    elif text:
        matches = find_episodes(text, project or None)
    else:
        matches = [item for item in episodes() if _project_matches(project, item['project'])]
    if len(matches) != 1:
        return {'found': [{'id': item['id'], 'name': item['name']} for item in matches[:30]],
                'note': ('No episode matches: ' if not matches else 'More than one episode matches: ') +
                        'ask the person which one they mean (list the names), then call framewise_focus again with it.'}
    chosen = matches[0]
    _open_session(chosen['id'], chosen['name'])
    overview = api('GET', f"/api/episodes/{chosen['id']}/review-agent/cuts", params={'rows': 'false'})
    sequences = [{'cuts': f"{block['from_cut']}-{block['to_cut']}", 'title': block.get('sequence')}
                 for block in api('GET', f"/api/episodes/{chosen['id']}/review-agent/blocks").get('blocks') or [] if block.get('sequence')]
    activity = api('GET', f"/api/episodes/{chosen['id']}/review-agent/activity")
    cast = api('GET', f"/api/episodes/{chosen['id']}/review-agent/cast")['characters']
    return {'focus': chosen['name'], 'episode_id': chosen['id'], 'open_in_app': f"{FRAMEWISE}/#/episode/{chosen['id']}",
            'cuts': overview['cuts_checked'], 'cuts_with': overview['counts'], 'sequences': sequences,
            'running': activity['jobs'], 'episode_jobs': activity['episode_jobs'], 'failed': activity['failed'],
            'cast': [f"{item['name']} ({item['boxed_in_episode']} boxes, {item['lines_in_episode']} lines)" for item in cast[:12] if not item['unregistered']],
            'note': ('Every later call works on this episode until the person names another (framewise_focus again). Cut numbers are the '
                     "editor's. cuts_with counts cuts per filter (framewise_cuts(where=...) lists them). Cuts in sequences are left alone.")}


def _compact(row):
    keep = {key: value for key, value in row.items() if key not in ('cut_id', 'start', 'edited_results') and value not in (None, [], {})}
    return keep


def tool_cuts(args):
    episode = episode_id(args)
    params = {'cuts': _cut_list(args.get('cuts')), 'where': args.get('where') or None, 'rows': 'true'}
    data = api('GET', f'/api/episodes/{episode}/review-agent/cuts', params=params)
    rows = data.get('cuts') or []
    answer = {'episode': STATE['episode_name'] or episode, 'cuts_checked': data['cuts_checked'], 'where': data['where'],
              'matched': data['matched'], 'count': data['count']}
    if not args.get('where'):
        answer['cuts_with'] = data['counts']
    show = args.get('show') or 'auto'
    if show == 'rows' or (show == 'auto' and len(rows) <= 15):
        answer['rows'] = [_compact(row) for row in rows[:60]]
        if len(rows) > 60:
            answer['rows_note'] = f'First 60 of {len(rows)} rows; ask for fewer cuts to see the rest.'
    if args.get('links'):
        answer['links'] = [{'cut': row['cut'], 'url': link(episode, row['cut_id'], args.get('place') or 'analysis')} for row in rows[:60]]
    return answer


def tool_filters(args):
    return api('GET', f'/api/episodes/{episode_id(args)}/review-agent/filters')


def tool_pending(args):
    episode = episode_id(args)
    report = api('GET', f'/api/episodes/{episode}/review-agent/pending',
                 params={'goal': args.get('goal') or 'summary', 'cuts': _cut_list(args.get('cuts'))})
    per_cut = report.pop('per_cut')
    if args.get('per_cut') or len(per_cut) <= 20:
        report['per_cut'] = per_cut[:80]
    if args.get('links'):
        ids = cut_map(episode)
        report['links'] = [{'cut': item['cut'], 'next': item['next'], 'url': link(episode, ids[item['cut']])}
                           for item in per_cut[:80] if item['cut'] in ids]
    report['how_to_read'] = ('next_step: per cut, the first open step (what to do now), grouped. all_open: every open step. by: app = '
                             'queue it (framewise_run), person = the person or you on their behalf (names, Target frames review, '
                             'speakers, answers), running = a job will settle it, failed = its last job failed.')
    return report


def tool_run(args):
    """Queue one step on chosen cuts (framewise_run): only where it is missing or stale, never over the person's work."""
    episode = episode_id(args)
    step = str(args.get('step') or '').strip()
    overwrite = _numbers(args.get('overwrite_cuts'))
    if overwrite:
        if STATE['mode'] == 'block':
            return {'refused': 'No person is here to agree in a block run: never replace their work. Leave those cuts and name them in the summary.'}
        unseen = [number for number in overwrite if (step, number) not in STATE['protected_seen']]
        if unseen:
            return {'refused': f'Cuts {", ".join(map(str, unseen))} were never reported as protected for "{step}" in this session. Run the step '
                               'without overwrite_cuts first: the app lists what each cut would lose; show that to the person and ask.'}
        if not str(args.get('person_agreed') or '').strip():
            return {'refused': 'overwrite_cuts replaces work the person did by hand. Ask them first (name each cut and what would be replaced) '
                               'and put their answer in person_agreed.'}
    body = {'step': step, 'cuts': _cut_list(args.get('cuts')), 'where': args.get('where') or None, 'redo': bool(args.get('redo')),
            'overwrite_cuts': _cut_list(overwrite), 'with_open_questions': bool(args.get('with_open_questions')),
            'dry_run': bool(args.get('dry_run'))}
    result = api('POST', f'/api/episodes/{episode}/review-agent/queue', body)
    for item in result.get('protected') or []:
        STATE['protected_seen'].add((step, item['cut']))
    if result.get('queued'):
        STATE['last_queued'] = result['queued']
    queue = result.pop('queue', [])
    result['jobs_queued'] = len(result.pop('job_ids', None) or [])  # the ids mean nothing to the agent; the queue drawer shows them
    if len(queue) <= 40:
        result['per_cut'] = [{'cut': item['cut'], 'why': item['why'], **({'replaces_person_work': item['replaces_person_work']}
                                                                       if item.get('replaces_person_work') else {})} for item in queue]
    if result.get('protected'):
        result['ask_the_person'] = ('These cuts hold work the person did by hand that this step would replace (would_replace). They were '
                                    'left out. Tell the person which cuts and what, and ask whether to replace it. Only after a yes, send '
                                    'the same call with overwrite_cuts=[those cuts] and person_agreed=their words.')
    if result.get('queued'):
        result['next'] = (f"Queued on cuts {result['queued']}. framewise_wait(cuts=\"{result['queued']}\") follows the jobs; or tell the "
                          'person they are queued if they did not ask you to wait.')
    elif not result.get('dry_run') and not result.get('protected'):
        result['next'] = 'Nothing was queued: every cut was skipped for the reason given. Tell the person; do not try another step to force it.'
    return result


def tool_comfy_health(args):
    return comfy_tools.health()


CUT = {'cut': {'type': ['integer', 'string'], 'description': 'Cut number in the episode (or its id)'}}
SURFACE = {'type': 'string', 'enum': ['characters', 'targets', 'voices', 'review']}
CUTS = {'type': ['string', 'array'], 'items': {'type': 'integer'},
        'description': 'Cut numbers or ranges: [3, 4] or "1-43, 50". Omit for every cut of the episode.'}
TOOLS = [
    ('framewise_focus', tool_focus, 'Make one episode the one you work on from now on: finds it by project and episode (names, parts of names, '
     'initials like "SBY", an episode number), opens an undoable session for your changes, and returns an overview: cuts, how many cuts '
     'have each open item, sequences, running and failed jobs, the cast. Call it first whenever the person names an episode. Without '
     'arguments it says which episode is in focus.',
     {'episode': {'type': 'string', 'description': 'e.g. "Episode 3", "3", or "Episode 3 of Seishun Buta Yarou"'},
      'project': {'type': 'string', 'description': 'the project (story) name, part of it, or its initials'}}),
    ('framewise_cuts', tool_cuts, 'Check cuts across the episode: which cuts match a filter (where="unnamed_boxes", "keyframes_missing|target_frames_stale", '
     '"summary_missing,!questions_open"; framewise_filters lists them all) and, for up to 15 cuts (or show="rows"), each cut\'s state: '
     'boxes, keyframes, Target frames, results (missing/current/stale), open questions and speakers, running and failed jobs, what the '
     'person edited by hand (by_person), and "open": the steps still open on the way to its Cut summary.',
     {'cuts': CUTS, 'where': {'type': 'string'}, 'show': {'type': 'string', 'enum': ['auto', 'numbers', 'rows']},
      'links': {'type': 'boolean', 'description': 'one app link per matched cut'},
      'place': {'type': 'string', 'enum': ['analysis', 'characters', 'targets'], 'description': 'where the links open'}}),
    ('framewise_filters', tool_filters, 'The filter names framewise_cuts and framewise_run accept (with meanings), the steps framewise_run queues and the goals of framewise_pending.', {}),
    ('framewise_pending', tool_pending, 'What is still open on the way to a goal (default the Cut summary) for these cuts: the cuts already done, '
     'the cuts grouped by their next step and by every open step, with who does each (app, person, running, failed). Use it for "what '
     'is still missing / pending for ... of cuts X to Y".',
     {'cuts': CUTS, 'goal': {'type': 'string', 'description': 'summary (default), consistency, beats, keyframe_analysis, first_frame, target_frames, ...'},
      'per_cut': {'type': 'boolean', 'description': 'also each cut\'s own list (always when 20 cuts or fewer)'}, 'links': {'type': 'boolean'}}),
    ('framewise_run', tool_run, 'Queue one app step on chosen cuts: boxes, recognize (the editor\'s "Detect characters": names first-frame boxes '
     'again, keeps every name the person or an agent set), keyframes, target_frames (detect / detect again; keeps the person\'s boxes, names and '
     'reviewed frames), first_frame, keyframe_analysis, visual, beats, consistency, summary. Give cuts and/or where. It queues only cuts '
     'where the step is missing or stale (redo=true: also current ones), skips sequences, switched-off cuts and cuts already running, '
     'with a reason each, and NEVER writes over a result the person edited by hand: those cuts come back under "protected" until you '
     'asked the person and send overwrite_cuts with person_agreed. dry_run=true only plans.',
     {'step': {'type': 'string'}, 'cuts': CUTS, 'where': {'type': 'string'}, 'redo': {'type': 'boolean'},
      'overwrite_cuts': {'type': ['string', 'array'], 'items': {'type': 'integer'}}, 'person_agreed': {'type': 'string'},
      'with_open_questions': {'type': 'boolean', 'description': 'summary: also where review questions are still open'},
      'dry_run': {'type': 'boolean'}}, ['step']),
    ('framewise_episodes', tool_episodes, 'List Framewise episodes (id and name), optionally only those matching query/project.',
     {'query': {'type': 'string'}, 'project': {'type': 'string'}}),
    ('framewise_blocks', tool_blocks, 'Block mode: split an episode into blocks of cuts (future sequences, at most 180 s) with what each still needs.',
     {'episode': {'type': 'string'}, 'max_seconds': {'type': 'number'}, 'status': {'type': 'boolean'}}),
    ('framewise_start_block', tool_start_block, 'Block mode only (run-block.sh, or when the person asks you to make a block ready for a sequence): '
     'opens a block run (all changes are undoable) and returns its status and what to do now.',
     {'episode': {'type': 'string'}, 'from_cut': {'type': 'integer'}, 'to_cut': {'type': 'integer'}}, ['from_cut', 'to_cut']),
    ('framewise_block_status', tool_block_status, 'Block mode: what the current block still needs, per phase and cut, and do_now: the phase to work now with how.', {}),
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
    ('framewise_refine_boxes', tool_refine_boxes, 'Fit boxes tightly to the person (SAM3 masks on the RTX): the app\'s boxes are often too big '
     'or off the person. For each box of a frame (box="all", default) or one box (B2, or a colour number on a Target frame) it returns the fitted '
     'xyxy, a confidence (high: the person detector and a box prompt agree; medium: one of them; low: they disagree), people_inside when the '
     'box holds two people, and a ready "action" (resize / move_box, or add / add_box for a new person) to send with framewise_apply. For a '
     'person with no box give point=[x, y] on them (best) and/or a rough xyxy. apply=true applies the high and medium fits at once; '
     'verify=true has the vision model check each fit first (costs a look).',
     {**CUT, 'frame': {'type': 'string', 'description': 'first (default) or a Target frame F2, F3…'},
      'box': {'type': 'string', 'description': 'all (default), B1…, or a colour number on a Target frame'},
      'xyxy': {'type': 'array', 'items': {'type': 'number'}, 'description': 'a rough box for a person who has none (packet pixels)'},
      'point': {'type': 'array', 'items': {'type': 'number'}, 'description': '[x, y] on a person who has no box (packet pixels)'},
      'negative_points': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}, 'description': 'with point: [[x, y]] on what is NOT that person'},
      'pad': {'type': 'number', 'description': 'margin as a share of the box size, default 0.02'},
      'verify': {'type': 'boolean'}, 'apply': {'type': 'boolean'}, 'why': {'type': 'string'}}, ['cut']),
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
     'voices: speaker{lines:[L1..],character} leave{lines} retime{line,from,to} split{line,at:[s..],texts:[..],speakers?:[..],rewritten?} '
     'merge{lines,text?,character?} rewrite{line,text} remove{lines,why: what you heard} for lines that are not speech (loops over '
     'silence or music, song words) (times in clip seconds; these need framewise_hear, or framewise_listen, on the cut first; lines marked '
     'set_by_person are refused). review: {question,option}. Every action takes "why". Refusals come back with a reason.',
     {**CUT, 'surface': SURFACE, 'actions': {'type': 'array', 'items': {'type': 'object'}}, 'dry_run': {'type': 'boolean'}}, ['cut', 'surface', 'actions']),
    ('framewise_queue', tool_queue_checked, 'Block mode only (use framewise_run otherwise). Queue app work for the block: prepare_cuts (boxes, recognition, Target frames, cast rules), evaluate (visual, beats, consistency), '
     'summaries (Cut summaries), detect_again (Target frames of cut/cuts again after a first-frame edit), or one of boxes, characters, recognize, '
     'target_frames, cast_rules, visual, beats, consistency.',
     {'step': {'type': 'string'}, 'from_cut': {'type': 'integer'}, 'to_cut': {'type': 'integer'},
      'cut': {'type': 'integer', 'description': 'detect_again: one cut'}, 'cuts': {'type': 'array', 'items': {'type': 'integer'}}}, ['step']),
    ('framewise_wait', tool_wait, 'Wait until no job works on these cuts (default: the cuts framewise_run queued last; in block mode the block). '
     'Checks every 15 s, up to timeout_seconds (default 600). Returns what still runs and what failed.',
     {'cuts': CUTS, 'timeout_seconds': {'type': 'integer'}}),
    ('framewise_undo', tool_undo, 'Undo one decision (decision_id) or everything this session or block run applied (whole_run=true). Refused when the person changed it since.',
     {'decision_id': {'type': 'string'}, 'whole_run': {'type': 'boolean'}}),
    ('framewise_finish_block', tool_finish_block, 'Block mode: close the block run with a summary; returns what is left and one link per cut still needing work.',
     {'summary': {'type': 'string'}}, ['summary']),
    ('framewise_comfy_health', tool_comfy_health, 'Is ComfyUI up, and how much VRAM is free on the RTX.', {}),
    ('framewise_transcript', tool_transcript, 'The episode\'s automatic transcript lines worth hearing again, per cut, with handles as in the cut\'s '
     'voices packet: not_in_spoken_language (English or romaji in a Japanese episode), long (often several sentences or speakers), fragment, '
     'crosses_cut. The person\'s lines are only counted: never touch them. Use it for "fix the transcript of episode N".',
     {'cuts': CUTS}),
    ('framewise_hear', tool_hear, 'Your ears (Whisper large-v3-turbo on the RTX, voices separated from music first): re-hears every transcript '
     'line of the cut on its own, in the spoken language, and returns per line what was heard, its phrases with times, how alike the words '
     'are, hints (rewrite, split candidate with times, retime candidate with the voice edges, remove when nothing is heard) and speech '
     'no line covers. Required (or framewise_listen) before retime, split, merge, rewrite or remove on that cut. Hears in windows of 25 s; '
     'at most 120 s per call (start/end in clip seconds).',
     {**CUT, 'start': {'type': 'number'}, 'end': {'type': 'number'},
      'language': {'type': 'string', 'description': 'default the episode\'s spoken language (Japanese, English, …)'}}, ['cut']),
    ('framewise_voice_refs', tool_voice_refs, 'The characters\' voice samples (the references the next transcription matches every line '
     'against): per sample its ranges, who made it (person or reviewer), how alike it is to the character\'s other samples and to the nearest '
     'other character (a warning when it may make the transcription swap two voices); per character how many of this episode\'s lines the '
     'voice match settled and how many it gave wrongly (a later decision changed them), and candidate_lines for a new sample.',
     {'character': {'type': 'string', 'description': 'only this character'}}),
    ('framewise_hear_reference', tool_hear_reference, 'Hear one voice sample (Whisper on its separated voices): the words in it, to check it is '
     'speech of the right line and not music or noise.', {'sample': {'type': 'string'}, 'language': {'type': 'string'}}, ['sample']),
    ('framewise_voice_refs_apply', tool_voice_refs_apply, 'Keep voice samples useful: add{character, lines:[line ids of their own clean lines] or '
     'ranges:[[from,to] episode seconds], why} queues a sample (2-60 s of one clear voice; the audio worker embeds it and fails on none or two '
     'voices); remove{sample, why} removes one that holds another voice or sounds like another character (a sample the PERSON made needs '
     'person_agreed with their words; the last sample of a character needs last_one). Undoable. dry_run checks only.',
     {'actions': {'type': 'array', 'items': {'type': 'object'}}, 'dry_run': {'type': 'boolean'}}, ['actions']),
    ('framewise_subtitles_search', tool_subtitles_search, 'Search the internet for the episode\'s original subtitles (a web search and '
     'kitsunekko\'s Japanese subtitle folders). Query with the series title in romaji or English, the episode number and the language.',
     {'query': {'type': 'string'}}, ['query']),
    ('framewise_subtitles_fetch', tool_subtitles_fetch, 'Read a URL (from the search, or one the person gives): a page returns its links to '
     'subtitle files; a .srt/.ass/.vtt file or a .zip of them is parsed into references (ref ids). Held in memory only, never written to disk.',
     {'url': {'type': 'string'}}, ['url']),
    ('framewise_subtitles_for_cut', tool_subtitles_for_cut, 'The fetched subtitles over one cut, aligned with the transcript automatically '
     '(alignment says how much matched: a low share means the wrong file), per line beside the app\'s text. offset (seconds to add to the '
     'file\'s times) overrides the alignment.',
     {**CUT, 'ref': {'type': 'string'}, 'offset': {'type': 'number'}}, ['cut']),
    ('framewise_subtitles_forget', tool_subtitles_forget, 'Drop fetched subtitles from memory (all without ref). Call it when the transcript work '
     'with them is done.', {'ref': {'type': 'string'}}),
]
def tool_list():
    tools = []
    for entry in TOOLS:
        name, _function, description, properties = entry[:4]
        required = entry[4] if len(entry) > 4 else []
        extra = {}
        if name not in ('framewise_focus', 'framewise_episodes', 'framewise_comfy_health') and 'episode' not in properties:
            extra['episode'] = {'type': 'string', 'description': 'Episode id (default: the one in focus)'}
        if 'cut' in properties:
            extra['outside_block'] = {'type': 'boolean', 'description': 'block mode: read a cut outside the block'}
        tools.append({'name': name, 'description': description,
                      'inputSchema': {'type': 'object', 'properties': {**properties, **extra}, 'required': required}})
    return tools


UNLOGGED = ('framewise_subtitles_fetch', 'framewise_subtitles_for_cut', 'framewise_subtitles_search')
LOG_DIR = os.environ.get('FW_REVIEW_LOG_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
LOG_PATH = os.path.join(LOG_DIR, f"calls-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.jsonl")


def log_call(name, args, started, ok, value):
    """One line per tool call (what the agent asked, how long, the answer cut short) to follow and audit a run."""
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        if name in UNLOGGED and ok:  # downloaded subtitle text stays out of files (it lives only in memory)
            value = {'not_logged': 'subtitle text', 'keys': sorted(value) if isinstance(value, dict) else None}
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
                                     'instructions': ('Framewise review agent tools. When the person names an episode, call framewise_focus first; '
                                                      'then framewise_cuts / framewise_pending to check, framewise_run to queue a step on chosen '
                                                      'cuts, framewise_cut + framewise_apply for one cut\'s boxes, Target frames, speakers, '
                                                      'transcript lines (framewise_transcript, framewise_hear first) and answers; '
                                                      'framewise_voice_refs for voice samples; framewise_subtitles_* for original subtitles. '
                                                      'Block mode (framewise_start_block) only when asked to make a block ready.')})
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
