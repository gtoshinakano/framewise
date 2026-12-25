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
import socket
import os
import re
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
AGENT_NAME = os.environ.get('FW_AGENT_NAME', '').strip() or 'omp-reviewer'  # which agent owns a session's cuts (EP5_FIXES B4)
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
         'protected_seen': set(), 'last_queued': None, 'refs_seen': False, 'seen': {}, 'own_cuts': None}
# Budgets that keep a stuck session from circling (live run 4: 466 looks at five frames, F1 marked reviewed 15 times).
LOOKS_PER_FRAME = int(os.environ.get('FW_LOOKS_PER_FRAME', '4'))
LOOKS_PER_BLOCK = int(os.environ.get('FW_LOOKS_PER_BLOCK', '120'))
LOOKS_PER_CUT = int(os.environ.get('FW_LOOKS_PER_CUT', '3'))  # a session over many cuts (Ep 6: 246 cuts ran out of looks at cut 100)
SAME_REFUSAL = 2
GUARD_THRESHOLD = float(os.environ.get('FW_GUARD_THRESHOLD', '0.3'))  # the two-people check: lower than a look, a refusal is cheap
PLACES = {'characters': '/analysis/characters', 'targets': '/analysis/target-frames', 'voices': '/analysis', 'review': '/analysis'}


class ToolError(Exception):
    pass


# --- Framewise API ------------------------------------------------------------------------------------------------------------

RESTART_WAIT = 60  # seconds a refused connection is retried: the app restarts in about 15


def api(method, path, body=None, params=None, raw=False, timeout=120):
    query = ('?' + urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None})) if params else ''
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(FRAMEWISE + path + query, data=data, method=method, headers={'Content-Type': 'application/json'} if data else {})
    waited = 0
    while True:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
            return payload if raw else (json.loads(payload) if payload else {})
        except urllib.error.HTTPError as exc:
            text = exc.read().decode('utf-8', 'replace')
            try:
                text = json.loads(text).get('detail', text)
            except ValueError:
                pass
            raise ToolError(f'Framewise {exc.code}: {text if isinstance(text, str) else json.dumps(text)[:600]}') from None
        except (urllib.error.URLError, OSError) as exc:
            # the app is being recreated (Ep 6: an API redeploy refused connections for ~15 s and Hermes gave up its
            # session): a refused connection never reached the app, so it is waited out for a minute and sent again
            # a failed name lookup (chopper.local over mDNS, Ep 6) never reached the app either
            if isinstance(getattr(exc, 'reason', exc), (ConnectionRefusedError, socket.gaierror)) and waited < RESTART_WAIT:
                time.sleep(5)
                waited += 5
                continue
            raise ToolError(f'Framewise at {FRAMEWISE} is not reachable: {exc}') from None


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
    STATE['seen'][cut] = time.time()  # reading it again is what the refusal asks for (Ep 6 cut 3: setdefault kept the first read)
    packet = api('GET', f'/api/cuts/{cut}/review-agent/{surface}', params=params)
    packet['open_in_app'] = link(STATE['episode'] or episode_id(args), cut, surface)
    return packet


def look_budget():
    """The looks this run may spend: a block's fixed budget, or for a session that owns cuts, LOOKS_PER_CUT per cut (never less)."""
    if STATE.get('mode') == 'session' and STATE.get('own_cuts'):
        return max(LOOKS_PER_BLOCK, LOOKS_PER_CUT * len(_numbers(STATE['own_cuts'])))
    return LOOKS_PER_BLOCK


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
    if seen >= LOOKS_PER_FRAME or STATE['looks'] >= look_budget():
        return {'refused': (f'You already looked at this picture {seen} times' if seen >= LOOKS_PER_FRAME else
                            f'You used this run\'s {look_budget()} looks') +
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
            if STATE['looks_at'].get(where, 0) >= LOOKS_PER_FRAME or STATE['looks'] >= look_budget():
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
             "one box is one person. Split it: in a batch answer {\"do\": \"split\"} for this item; otherwise add one box per detected person and remove this one. "
             'If you looked and it really is one person, send the action again with "one_person": true.'}
            for action in naming if str(action.get('box') or '').upper() in merged and str(action.get('box')).upper() not in fixing]


def tool_compare(args):
    """Show the vision model a first-frame box beside pictures that surely show ``character`` and ask whether it is them."""
    cut = cut_id(args)
    character = str(args.get('character') or '').strip()
    if not character:
        raise ToolError('Name the character to compare with')
    packet = api('GET', f'/api/cuts/{cut}/review-agent/characters')
    frame = 'first'
    like = None  # the first-frame box compared: its references are chosen by likeness (EP5_FIXES C1)
    colour = args.get('colour')
    if colour is None and str(args.get('box') or '').strip().isdigit():
        colour = int(str(args['box']).strip())  # "2": a Target-frames colour, not a first-frame box
    if not args.get('xyxy') and not args.get('box') and colour is None and STATE.get('batch'):
        # the open batch asks about a person with no box yet on this cut (a not_boxed item): compare that person
        # (cut 188: the agent compared without xyxy four times and always got B1, Kippei)
        here = [item for item in (STATE['batch'].get('items') or {}).values()
                if isinstance(item, dict) and str(item.get('cut')) == str(args.get('cut'))]
        unboxed = [item['xyxy'] for item in here if item.get('xyxy') and not item.get('box')]
        if len(unboxed) == 1 and len(here) == 1:
            args = {**args, 'xyxy': unboxed[0]}
    if args.get('xyxy'):
        xyxy = [float(value) for value in args['xyxy']]
    elif colour is not None:
        # a Target-frames colour: its largest box on the frame asked (else on any frame)
        targets = api('GET', f'/api/cuts/{cut}/review-agent/targets')
        wanted_frame = str(args.get('frame') or '').upper()
        found = [(f['frame'], box) for f in targets.get('frames') or [] for box in f.get('boxes') or []
                 if box.get('colour') == int(colour) and (not wanted_frame or f['frame'].upper() == wanted_frame)]
        if not found:
            raise ToolError(f'Colour {colour} has no box' + (f' on {wanted_frame}' if wanted_frame else '') +
                            f"; colours: {', '.join(str(c['colour']) for c in targets.get('colours') or [])}")
        frame, box = max(found, key=lambda pair: pair[1].get('area_share') or 0)
        xyxy = box['xyxy']
    else:
        wanted = str(args.get('box') or '').upper()
        boxes = packet.get('boxes') or []
        unnamed = [item for item in boxes if not item.get('character')]
        if not wanted and STATE.get('batch'):
            # the box the open batch asks about on this cut (the agent compares the item it is deciding)
            asked = [item.get('box') for item in (STATE['batch'].get('items') or {}).values()
                     if isinstance(item, dict) and item.get('box') and str(item.get('cut')) == str(args.get('cut'))]
            if len(asked) == 1:
                wanted = asked[0].upper()
        if not wanted and len(boxes) == 1:
            wanted = boxes[0]['box']
        elif not wanted and len(unnamed) == 1:
            wanted = unnamed[0]['box']  # the one box without a name is the one in question
        box = next((item for item in boxes if item['box'].upper() == wanted), None)
        if not box:
            raise ToolError(f'"{wanted}" is not a first-frame box (give box, e.g. "B2"); boxes: {", ".join(item["box"] for item in packet.get("boxes") or []) or "none"}')
        xyxy = box['xyxy']
        like = box.get('id')
    refs = api('GET', f"/api/episodes/{STATE['episode'] or episode_id(args)}/review-agent/references",
               params={'character': character, 'exclude_cut': cut, 'near_cut': cut, **({'like': like} if like else {})})['references']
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
        found = api('GET', f'/api/episodes/{episode}/review-agent/references', params={'character': name, 'exclude_cut': cut, 'near_cut': cut})['references']
        if found:
            options.append((name, found))
    import random
    random.Random(hash((cut, character))).shuffle(options)
    letters = 'ABCD'
    images = [api('GET', f'/api/cuts/{cut}/review-agent/picture', params={'frame': frame, 'crop': _box_crop(xyxy, packet['image_size'], pad=0.08)}, raw=True)]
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
        if action.get('carried_name'):
            continue  # a split keeps the old box's name on its largest person
        around = {key.lower(): value for key, value in (packet.get('named_in_cuts_around') or {}).items()}
        here = packet.get('cut') or 0
        if (action.get('continuity') and len(str(action.get('why') or '').strip()) >= 12
                and any(abs(int(number) - int(here)) <= 2 for number in around.get(name.lower()) or [])):
            # EP5_FIXES C1: the same person confirmed in the cut next to it; the app checks the rest (look-alikes, who confirmed)
            continue
        box = boxes.get(str(action.get('box') or '').upper()) if action['do'] == 'name' else None
        xyxy = box['xyxy'] if box else action.get('xyxy')
        # the same request may move the box first (refine, then name): the compared rectangle is the new one (EP5_FIXES E7)
        moved = [a.get('xyxy') for a in actions if isinstance(a, dict) and a.get('do') in ('resize', 'move_box') and a.get('xyxy')
                 and str(a.get('box') or '').upper() == str(action.get('box') or '').upper()]
        candidates = (box or {}).get('candidates') or []
        top = max([c.get('score') or 0 for c in candidates] + [0])
        # a gallery candidate counts only when it leads (cut 244: a third-place 0.6 "Grandfather Sasano" named the bookshop keeper)
        strong = any(c['character'].lower() == name.lower() and (c.get('score') or 0) >= max(0.8, top - 0.05) for c in candidates)
        if box and ((box.get('character') or '').lower() == name.lower() or strong):
            continue
        tries = STATE['compared'].get((cut, name.lower()), [])
        matching = [verdict for seen, verdict in tries if (xyxy and comfy_tools.iou(seen, [float(v) for v in xyxy]) >= 0.6)
                    or any(comfy_tools.iou(seen, [float(v) for v in other]) >= 0.9 for other in moved)]
        if 'YES' in matching:
            continue
        if 'NO_REFERENCE' in [verdict for _seen, verdict in tries]:
            reason = (f'No picture of {name} exists to compare with, so naming them here would be a guess. Leave this box unnamed '
                      '(add it without a character); the person names it.')
        elif matching:
            reason = f'framewise_compare answered {matching[-1]} for {name} on this box: do not name it {name}. Leave it unnamed if no one matches.'
        else:
            reason = (f'Compare first: framewise_compare(cut, box or xyxy, character="{name}") shows the box beside pictures that surely '
                      f'show {name}. Name it only after a YES. If {name} is named on a cut at most two away in the same scene and this '
                      'is clearly the same person (no face to compare, same outfit and place), send "continuity": true with a why.')
        refused.append({'action': action, 'reason': reason})
    return refused


PER_CUT_CALLS = int(os.environ.get('FW_PER_CUT_CALLS', '8'))
BATCH_TOOLS = {'framewise_batch', 'framewise_decide', 'framewise_worklist', 'framewise_run', 'framewise_undo', 'framewise_focus'}


def _per_cut_budget(name, args, value):
    """In batch work, extra looks at one cut cost minutes each (run 8 spent 25 minutes and 12 calls on cut 40's Target
    frames). After ``PER_CUT_CALLS`` of them a note says to decide with what is known or leave the item."""
    if name in BATCH_TOOLS or not STATE.get('batch') or args.get('cut') is None or not isinstance(value, dict):
        if name == 'framewise_batch':
            STATE['per_cut'] = {}
        return value
    counts = STATE.setdefault('per_cut', {})
    key = str(args.get('cut'))
    counts[key] = counts.get(key, 0) + 1
    if counts[key] >= PER_CUT_CALLS:
        value = {**value, 'budget_note': (f'{counts[key]} extra calls on cut {key} in this batch: decide now with what you know '
                                          '(frames_ok for frames whose boxes are right, ignore_colours for background people), '
                                          'or leave this item for the person, and go on with the batch.')}
    return value


DUPLICATE_WORDS = ('duplicate', 'same person', 'twice', 'double')


def _duplicate_check(cut, surface, actions):
    """ComfyUI guard: a box removed as "a duplicate" must not be a second person. Run 7 unboxed Yuzuyu (cut 89) as "a
    duplicate inside B1 (Onda Kyouko)" because the two boxes overlapped. Refused when the detectors find a person in the
    removed box that is not the person of the box it is said to repeat."""
    removes = [a for a in actions or [] if isinstance(a, dict) and a.get('do') in ('remove', 'delete', 'remove_box', 'delete_box')
               and any(word in str(a.get('why') or '').lower() for word in DUPLICATE_WORDS)]
    if surface != 'characters' or not removes:
        return []
    try:
        packet = api('GET', f'/api/cuts/{cut}/review-agent/characters')
        seen = tool_detect_people({'cut': cut, 'frame': 'first', 'threshold': GUARD_THRESHOLD})
        report = seen['comparison']
    except Exception:
        return []
    own = {str(entry['box']).upper(): entry['detection'] for entry in report.get('matched') or []}
    # a person the matching left out because the box is loose (cut 54: the schoolgirl's box was twice her width, IoU 0.39)
    detections = [d['xyxy'] for model in ('sam3', 'rtdetr') for d in (seen.get('detected') or {}).get(model) or []]
    boxes_by = {str(b['box']).upper(): b['xyxy'] for b in packet.get('boxes') or []}

    def inside(det, box):
        w = max(0.0, min(det[2], box[2]) - max(det[0], box[0])) * max(0.0, min(det[3], box[3]) - max(det[1], box[1]))
        return w / max(1.0, (det[2] - det[0]) * (det[3] - det[1]))
    for handle, xyxy in boxes_by.items():
        if handle in own:
            continue
        others = [b for h, b in boxes_by.items() if h != handle]
        for det in detections:
            if inside(det, xyxy) >= 0.8 and all(comfy_tools.iou(det, other) < 0.5 and inside(det, other) < 0.8 for other in others):
                own[handle] = det
                break
    refused = []
    for action in removes:
        handle = str(action.get('box') or '').upper()
        mine = own.get(handle)
        others = [xyxy for box, xyxy in own.items() if box != handle]
        if mine and all(comfy_tools.iou(mine, other) < 0.5 for other in others):
            box = next((b for b in packet.get('boxes') or [] if b['box'].upper() == handle), {})
            wide = [b['box'] for b in packet.get('boxes') or [] if b['box'].upper() != handle and b['box'].upper() not in own
                    and comfy_tools.iou(b['xyxy'], box.get('xyxy') or mine) > 0.3]
            if wide:  # cut 250: the named B1 spanned two people and B2 was the tight box on one of them
                refused.append({'action': action, 'reason': f'{handle} is the tight box on a person the detectors see; '
                                f'{", ".join(wide)} matches nobody on its own and is the box too large. Keep {handle} (name it), '
                                f'and resize {", ".join(wide)} onto the other person inside it, or remove it if nobody else is there.'})
                continue
            refused.append({'action': action, 'reason': f'{handle} is not a duplicate: the detectors find a person of its own there '
                            f'([{", ".join(str(round(v)) for v in mine)}]){", named " + box["character"] if box.get("character") else ""}, '
                            'not the person of the box it overlaps. Boxes overlap when people stand close. Keep or name it; remove it '
                            'only as a background person (why without "duplicate").'})
    return refused


def _unboxed_people(cut, frame, touched):
    """A sentence when both detectors see a real-size person on a Target frame that no box covers (Episode 4 cuts 144 and
    208: frames marked right while Yuzuyu, and Misako hugging Eiichi, had no box), else None. Frames the answer itself
    edits are left to the edit."""
    if any(f == frame.upper() for f, _colour in touched):
        return None
    try:
        seen = tool_detect_people({'cut': cut, 'frame': frame, 'threshold': 0.5})
    except Exception:
        return None
    height = ((seen.get('image_size') or [640, 480])[1]) or 480
    boxes = [b['xyxy'] for b in seen.get('app_boxes') or []]
    rtdetr = [r['xyxy'] for r in (seen.get('detected') or {}).get('rtdetr') or [] if r.get('score', 0) >= 0.5]
    for person in (seen.get('detected') or {}).get('sam3') or []:
        xyxy = person['xyxy']
        if (person.get('score', 0) >= 0.6 and (xyxy[3] - xyxy[1]) / height >= MISSED_MIN_HEIGHT
                and any(comfy_tools.iou(xyxy, r) >= 0.5 for r in rtdetr)
                and all(comfy_tools.iou(xyxy, b) < 0.4 for b in boxes)):
            return (f'both detectors see a person at [{", ".join(str(round(v)) for v in xyxy)}] that no box covers: add_box for '
                    'them (their colour, or "new"), or fit a box that holds two people onto one of them; if it is nobody who '
                    'matters, send "suspects_checked": true with a why')
    return None


def _target_remove_check(cut, surface, actions):
    """ComfyUI guard on Target frames: a box taken off a frame must not hold a person the detectors see filling it.
    Episode 4 cut 114: Yuzuyu's close-up filled the frame and the agent removed her box on F2-F6 as "the whole frame".
    A box moved to another colour (recolour), or a removal that says it is someone else (``not_this_person``), passes."""
    removes = [a for a in actions or [] if isinstance(a, dict) and a.get('do') in ('remove_box', 'remove', 'delete_box')
               and a.get('frame') and not a.get('not_this_person')]
    if surface != 'targets' or not removes:
        return []
    try:
        packet = api('GET', f'/api/cuts/{cut}/review-agent/targets')
    except Exception:
        return []
    frames = {f['frame'].upper(): f for f in packet.get('frames') or []}
    refused, seen = [], {}
    for action in removes:
        frame = str(action['frame']).upper()
        box = next((b['xyxy'] for b in (frames.get(frame) or {}).get('boxes') or []
                    if str(b['colour']) == str(action.get('colour'))), None)
        if not box:
            continue
        if frame not in seen:
            try:
                seen[frame] = [d['xyxy'] for d in (tool_detect_people({'cut': cut, 'frame': frame, 'threshold': 0.5})
                                                   .get('detected') or {}).get('sam3') or []]
            except Exception:
                seen[frame] = []
        hit = [d for d in seen[frame] if comfy_tools.iou(d, box) >= 0.5]
        if hit:
            refused.append({'action': action, 'reason': f'SAM3 sees a person filling colour {action.get("colour")}\'s box on {frame} '
                            f'([{", ".join(str(round(v)) for v in hit[0])}]): a close-up fills the whole frame. Keep the box (name '
                            'the colour). If it is a different person from that colour, recolour it (or send "not_this_person": true '
                            'with a why).'})
    return refused


def _split_check(cut, surface, actions):
    """ComfyUI guard: removing a first-frame box must not drop a person the detectors see inside it. Live run 10 split
    three two-person boxes by keeping one person and forgetting the other. Runs the request as a dry run and checks every
    detected person inside a removed box is still covered by some box."""
    removes = [a for a in actions or [] if isinstance(a, dict) and a.get('do') in ('remove', 'delete', 'remove_box', 'delete_box')]
    if surface != 'characters' or not removes or any(a.get('not_a_person') or a.get('background') for a in removes):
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
    # a tiny far figure is nobody the person boxes either (cut 195: a 52 px passer-by blocked a split)
    height = (before.get('image_size') or [0, 480])[1] or 480
    people = [p for p in people if (p['xyxy'][3] - p['xyxy'][1]) / height >= MISSED_MIN_HEIGHT]
    handles = {str(a.get('box') or '').upper() for a in removes}
    removed = [box for box in before.get('boxes') or [] if box['box'].upper() in handles]
    inside = [person for person in people for box in removed if comfy_tools.inside(person['xyxy'], box['xyxy']) >= 0.8]
    if not inside:
        return []
    adds = any(isinstance(a, dict) and a.get('do') in ('add', 'add_box', 'resize', 'move_box') for a in actions or [])
    # a named box over two people loses a character's person; an unnamed one over a group is background going away
    crowded = any(box.get('character') and sum(1 for person in people if comfy_tools.inside(person['xyxy'], box['xyxy']) >= 0.8) >= 2
                  for box in removed)
    if not adds and not crowded:
        return []  # unboxing one person who does not matter (a passer-by) is not a split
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
             'not a person (a poster, a reflection), send the remove again with "not_a_person": true; a cropped or far background '
             'person nobody names is "background": true.'} for action in removes]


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
    if not blocked and not args.get('dry_run'):
        blocked = _duplicate_check(cut, surface, actions)
    if not blocked and not args.get('dry_run'):
        blocked = _target_remove_check(cut, surface, actions)
    if not blocked:
        blocked = _identity_check(cut, surface, actions)
    if blocked:
        # EP5_FIXES E3: the other actions still go through; every refusal comes back with the cut as it is after
        held = [item['action'] for item in blocked]
        rest = [a for a in actions or [] if not any(a is h for h in held)]
        if surface == 'characters':
            # a split (boxes added and one removed in the same request) goes whole or not at all: holding either side holds both
            # (Ep 6 cut 3: the new boxes were refused by the identity check and the removal alone dropped two people)
            kinds = {'add': ('add', 'add_box'), 'remove': ('remove', 'delete', 'remove_box', 'delete_box')}
            has = lambda actions, kind: any(isinstance(a, dict) and a.get('do') in kinds[kind] for a in actions)
            if has(actions or [], 'add') and has(actions or [], 'remove') and (has(held, 'add') or has(held, 'remove')):
                rest = [a for a in rest if not (isinstance(a, dict) and a.get('do') in kinds['add'] + kinds['remove'])]
        if not rest:
            return {'refused': blocked, **_budget_note()}
        result = tool_apply({**args, 'actions': rest})
        result['refused'] = [*blocked, *(result.get('refused') or [])]
        return {**result, **_budget_note()}

    def key(action):
        return (cut, surface, json.dumps({k: v for k, v in (action or {}).items() if k != 'why'}, sort_keys=True, ensure_ascii=False))
    repeated = [action for action in actions or [] if isinstance(action, dict) and STATE['refusals'].get(key(action), 0) >= SAME_REFUSAL]
    if repeated:
        return {'refused': [{'action': action, 'reason': 'Refused twice already with the same reason: do not send it again. '
                             'Do what the earlier refusal said, or move on.'} for action in repeated], **_budget_note()}
    seen = args.get('seen') or STATE['seen'].get(cut) or ((STATE.get('batch') or {}).get('served'))
    result = api('POST', f'/api/cuts/{cut}/review-agent/{surface}', {'actions': actions, 'run_id': STATE['run_id'], 'model': AGENT_MODEL,
                                                                      'dry_run': bool(args.get('dry_run')), **({'seen': seen} if seen else {})})
    if not args.get('dry_run'):
        STATE['seen'][cut] = time.time()  # its own change is what it saw last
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
            phrases = [{'text': _tame(word['text'])[0], 'from': round(a + word['start'], 2), 'to': round(a + word['end'], 2)} for word in item.get('words') or []]
            item['text'], looped = _tame(item.get('text'))
            if item.get('found_by'):
                if item['text'].strip():
                    extra.append({'from': round(a + item['start'], 2), 'to': round(a + item['end'], 2), 'text': item['text'], 'near': item.get('speaker'),
                                  **({'whisper_looped': 'a sustained sound (a sigh, a scream, music), not words'} if looped else {})})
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
    """Undo one decision, one item of the current batch (item=N), the whole last framewise_decide (decision_id="last"),
    or everything this run did."""
    ids = []
    if args.get('item') not in (None, ''):
        ids = (STATE.get('decided') or {}).get(int(str(args['item']).lstrip('#')), [])
        if not ids:
            raise ToolError(f"Item {args['item']} of the current batch has no applied decision to undo")
    elif str(args.get('decision_id') or '').lower() == 'last':
        ids = STATE.get('last_decided') or []
        if not ids:
            raise ToolError('The last framewise_decide applied nothing')
    if ids:
        results = []
        for ident in reversed(ids):  # later actions of an item first (a split's adds before its removal)
            try:
                results.append(api('POST', f'/api/agent-decisions/{ident}/undo?by=reviewer'))
            except ToolError as exc:
                results.append({'decision_id': ident, 'error': str(exc)})
        return {'undone': sum(1 for r in results if r.get('undone')), 'results': results,
                'note': 'Undone items come back in the next framewise_batch.'}
    if args.get('decision_id'):
        return api('POST', f"/api/agent-decisions/{args['decision_id']}/undo?by=reviewer")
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


def _open_session(episode, name=None, cuts=None):
    """One undoable agent run per episode the person works on; every change the agent applies is grouped under it.
    With ``cuts`` the session owns only those cuts: another agent's live session cannot write there (EP5_FIXES B4)."""
    cuts = cuts if cuts is not None else (STATE.get('own_cuts') if STATE['episode'] == episode else None)
    if STATE['mode'] == 'session' and STATE['episode'] == episode and STATE['run_id'] and STATE.get('own_cuts') == cuts:
        STATE['alive_at'] = 0
        _keep_alive()
        return STATE['run_id']
    _close_run('the person switched to another episode' if STATE['run_id'] else '')
    run = api('POST', f'/api/episodes/{episode}/review-agent/runs', {'agent': AGENT_NAME, 'model': AGENT_MODEL, **({'cuts': cuts} if cuts else {})})
    STATE['cuts'].pop(episode, None)
    STATE.update(mode='session', episode=episode, episode_name=name, from_cut=None, to_cut=None, run_id=run['id'], looks=0, look_cost=0.0,
                 looks_at={}, refusals={}, heard=set(), words_heard=set(), finish_refused=0, compared={}, protected_seen=set(), last_queued=None, refs_seen=False,
                 seen={}, own_cuts=cuts)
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
    _open_session(chosen['id'], chosen['name'], str(args['cuts']) if args.get('cuts') else None)
    overview = api('GET', f"/api/episodes/{chosen['id']}/review-agent/cuts", params={'rows': 'false'})
    sequences = [{'cuts': f"{block['from_cut']}-{block['to_cut']}", 'title': block.get('sequence')}
                 for block in api('GET', f"/api/episodes/{chosen['id']}/review-agent/blocks").get('blocks') or [] if block.get('sequence')]
    activity = api('GET', f"/api/episodes/{chosen['id']}/review-agent/activity")
    cast = api('GET', f"/api/episodes/{chosen['id']}/review-agent/cast")['characters']
    return {'focus': chosen['name'], 'episode_id': chosen['id'], 'open_in_app': f"{FRAMEWISE}/#/episode/{chosen['id']}",
            'cuts': overview['cuts_checked'], 'cuts_with': overview['counts'], 'sequences': sequences,
            'running': activity['jobs'], 'episode_jobs': activity['episode_jobs'], 'failed': activity['failed'],
            'cast': [f"{item['name']} ({item['boxed_in_episode']} boxes, {item['lines_in_episode']} lines)" for item in cast[:12] if not item['unregistered']],
            **({'own_cuts': STATE['own_cuts']} if STATE.get('own_cuts') else {}),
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
# --- batches: the person's manual work across many cuts at once (review_agent_batch.py) -----------------------------------

SEE_IMAGES = os.environ.get('FW_SEE_IMAGES', '1') != '0'  # the deciding model sees the sheets itself (Inkling, Qwen4)
DECIDE_HELP = {
    'names': ('Per item: {"item": 1, "do": "keep"} (the name shown is right), {"item": 2, "do": "name", "character": "Name"} (a '
              'candidate or a character whose reference you saw), {"item": 3, "do": "remove", "why": "background passer-by"} '
              '(secondary, tiny, cut by the frame with no face, a duplicate), {"item": 4, "do": "unregistered", "not_these": [names '
              'ruled out], "why": "..."} (a minor person who matters but has no record; same person in the episode = same card: '
              'give "character": "Unregistered N" to reuse one), {"item": 8, "do": "add"} or {"do": "ignore"} for a kind "not_boxed" item (a person the detectors see that has no box: add it when they matter, ignore background, posters, reflections), {"item": 7, "do": "split", "names": ["Left person", "Right person"]} (one box over two or more people: the detectors box each; names left to right, or none: the old name stays with the largest person and the others come back unnamed), {"item": 6, "do": "new_character", "name": "Kippei\'s classmate", '
              '"why": "..."} (a recurring person who speaks or acts in several cuts and has no record: the name the lines say, or '
              'a role), {"item": 5, "do": "leave", "why": "what the picture shows"} (an unnamed box nobody can name and that is not a '
              'background person: written to the app as left unnamed, so the cut is no longer held; undoable). Every item needs an answer.'),
    'empty': ('Per item: {"item": 1, "do": "none"} (nobody identifiable on any of its frames: marks No characters), '
              '{"item": 2, "do": "people", "why": "..."} (someone you could name is on the FIRST frame: boxes are added for the name '
              'stage) or {"item": 3, "do": "later", "why": "Kippei rises into the shot from F2"} (the first frame is really empty and '
              'someone identifiable comes in later: the Target frames name them). A hand, an arm, legs, feet, a back of the head or '
              'a silhouette with no face is nobody identifiable.'),
    'targets': ('Per item (one cut): {"item": 1, "frames_ok": ["F2", "F3"]} (the boxes on those flagged frames are right: marks them '
                'reviewed; "all" for every flagged frame), "name_colour": {"2": "Name"}, "ignore_colours": [3] (a background '
                'person), "merge": [[3, 1]] (colour 3 is the same person as colour 1), "actions": [raw targets actions '
                '(remove_box, add_box, move_box, recolour, promote, reject, split) for what is wrong], "why": "...". Fix the '
                'boxes first (actions), then frames_ok. An item\'s "suspects" say where the tracker likely doubled or swapped '
                'someone: fix them (merge, remove_box) before calling that frame right, or, when you looked and it is really the same '
                'person (someone walking up to the camera), send "suspects_checked": true with a why saying so.'),
    'lines': ('Per item (one cut): {"item": 1, "ok": true} (the lines are right as they are) or {"item": 1, "actions": [voices '
              'actions: rewrite {line, text}, split {line, at, texts, speakers?}, merge {lines, text?}, retime {line, from, to}, '
              'remove {lines, why}, add {from, to, text, character?} for voice no line covers, speaker {lines, character}], '
              '"why": "..."}. Words in the spoken language as heard; times in clip seconds.'),
    'speakers': ('Per item (one line): {"item": 1, "character": "Name"}, {"item": 2, "character": "unregistered", "not_these": '
                 '[...]}, or {"item": 3, "do": "leave", "why": "..."} (nobody you can name). A line that says a name is usually '
                 'spoken TO that person.'),
}


def _box_at(cut_number, xyxy):
    """The handle (B2) of the first-frame box at ``xyxy`` (within 3 px), or None."""
    try:
        boxes = api('GET', f"/api/cuts/{cut_id({'cut': cut_number})}/review-agent/characters").get('boxes') or []
    except Exception:
        return None
    for box in boxes:
        if box.get('xyxy') and all(abs(a - b) <= 3 for a, b in zip(box['xyxy'], xyxy)):
            return box['box']
    return None


def _skipped(episode):
    return STATE.setdefault('skipped', {}).setdefault(episode, set())


def _cuts_arg(args):
    """The cuts named, else the range of the last worklist (a batch without cuts once handed out the whole episode).
    "all" asks for the whole episode."""
    value = args.get('cuts')
    if isinstance(value, list):
        value = ','.join(str(v) for v in value)
    if value and str(value).strip().lower() in ('all', 'episode', '*'):
        return None
    if value:
        STATE['work_cuts'] = value
        return value
    return STATE.get('work_cuts')


def tool_worklist(args):
    """The ordered manual stages for these cuts and the next one."""
    episode = episode_id(args)
    if not STATE['run_id']:
        _open_session(episode)
    report = api('GET', f'/api/episodes/{episode}/review-agent/worklist',
                 params={'cuts': _cuts_arg(args), 'skipped': ','.join(sorted(_skipped(episode)))})
    report['stages'] = [{k: v for k, v in entry.items() if v not in ('', {}, None)} for entry in report['stages']]
    nxt = report.get('next')
    if nxt == 'prepare':
        steps = next(entry for entry in report['stages'] if entry['stage'] == 'prepare').get('steps') or {}
        def call(step, cuts):
            if step == 'target_frames_again':  # the first frame now shows people the Target frames have no colour for
                return f'framewise_run(step="target_frames", cuts="{cuts}", redo=true)'
            return f'framewise_run(step="{step}", cuts="{cuts}")'
        report['do_now'] = ('Queue the app steps: ' + '; '.join(call(step, cuts) for step, cuts in steps.items())
                            + '. Then work the other stages (also_ready) while they run, and call framewise_worklist again.')
    elif nxt != 'done':
        report['do_now'] = f'framewise_batch(stage="{nxt}"' + (f', cuts="{_cuts_arg(args)}"' if _cuts_arg(args) else '') + ')'
    if _skipped(episode):
        report['left_this_session'] = len(_skipped(episode))
    return report


STOCK = re.compile(r'ご視聴ありがとうございました|ご覧いただきありがとうございま|チャンネル登録|高評価|字幕|'
                   r'(?i:thank(?:s| you) for watching|subscribe|subtitles? by|amara\.org)')


def _stock(text):
    """Whisper's stock phrases (backend second_ear.STOCK: keep both in step)."""
    return bool(STOCK.search(text or ''))


LOOP = re.compile(r'(.{1,6}?)\1{4,}', re.S)


def _tame(text):
    """Whisper's loops shortened: ``(text, looped)``. A run of one sound or a short phrase repeated more than four times
    keeps three copies and an ellipsis (Ep 6 cut 65: about 1,000 「ぁ」 in a reply threw Hermes's model into a repetition
    loop that ended the run)."""
    text = text or ''
    shorter = LOOP.sub(lambda match: match.group(1) * 3 + '…', text)
    return shorter, shorter != text


def _hear_for_batch(cut_number, cut):
    """framewise_hear on one cut, reduced to what a decision needs."""
    try:
        heard = tool_hear({'cut': cut_number})
    except Exception as exc:
        return {'hear_failed': str(exc)[:200]}
    lines = []
    for row in heard.get('lines') or []:
        item = {'line': row['line'], 'heard': _collapse(row.get('heard'))}
        if _stock(row.get('heard')):
            # Whisper's closing-credits phrase over a cheer, music or silence (Ep 6 cuts 2-5): never what was said
            item = {'line': row['line'], 'heard': '', 'heard_note': "Whisper's stock phrase over a sound it could not read: not what was said"}
            lines.append(item)
            continue
        if _repetitive(row.get('heard')):
            item['heard_note'] = 'one sound held or repeated: a yell, a cry, a laugh, or Whisper looping over music'
        if row.get('same_words') is not None:
            item['same_words'] = row['same_words']
        if row.get('hints'):
            item['hints'] = row['hints']
        if row.get('voice_edges'):
            item['voice_edges'] = row['voice_edges']
        lines.append(item)
    gaps = []
    for gap in heard.get('speech_without_line') or []:
        if _stock(gap.get('text')):
            continue  # Whisper's stock phrase over a sound it could not read (Ep 6 cut 43): nothing was said there
        if _repetitive(gap.get('text')):
            # Whisper loops one sound (「うおおお…」 hundreds of times) over a yell, a cry, a laugh, or music: never words
            gaps.append({**{k: v for k, v in gap.items() if k != 'text'}, 'text': _collapse(gap.get('text')), 'sound_only': True,
                         'note': 'one sound held or repeated: a yell or a cry (a short line such as 「うおおっ！」 when a character makes '
                                 'it), or Whisper looping over music or a sigh (no line)'})
        else:
            gaps.append(gap)
    return {'heard_lines': lines, **({'speech_without_line': gaps} if gaps else {})}


def _collapse(text):
    """Whisper's loops shortened: a character held 5+ times kept 3 times, a short unit repeated 5+ times kept 3 times."""
    import re
    if not text:
        return text
    text = re.sub(r'(.)\1{4,}', r'\1\1\1', text)
    text = re.sub(r'((?:.{1,3}?))(?:\1){4,}', r'\1\1\1', text)
    return text[:120]


def _repetitive(text):
    import re
    core = re.sub(r'[\s、。,.!?！？ー〜~…・]', '', text or '')
    if len(core) >= 4 and len(set(core)) == 1:
        return True
    if len(core) < 6:
        return False
    if len(set(core)) <= 2:
        return True
    for size in (1, 2, 3):  # one short unit repeated for most of the text
        unit = core[:size]
        if core.count(unit) * size >= 0.7 * len(core) and core.count(unit) >= 4:
            return True
    return False


def tool_batch(args):
    """The next items of one stage, numbered #1…, with one sheet (or one per cut for targets) the model looks at."""
    episode = episode_id(args)
    if not STATE['run_id']:
        _open_session(episode)
    stage = args.get('stage')
    served = time.time()  # EP5_FIXES B4: what another agent changes after this is refused until the cut is read again
    found = api('GET', f'/api/episodes/{episode}/review-agent/batch',
                params={'stage': stage, 'cuts': _cuts_arg(args), 'size': args.get('size'), 'skipped': ','.join(sorted(_skipped(episode)))})
    items = found.get('items') or []
    if not items:
        STATE['batch'] = None
        return {'stage': stage, 'remaining': 0, 'note': 'Nothing left in this stage: call framewise_worklist for the next one.'}
    if stage == 'names' and not args.get('no_detectors'):
        items = items + _not_boxed_items(episode, items)
    numbered = {}
    shown = []
    for number, item in enumerate(items, 1):
        numbered[number] = item
        row = {'item': number, **{k: v for k, v in item.items() if k != 'key'}}
        if stage == 'lines':
            row['lines'] = [{k: v for k, v in line.items() if k != 'id'} for line in item.get('lines') or []]
            row.update(_hear_for_batch(item['cut'], item['key']))
        shown.append(row)
    if stage in VISION and not args.get('no_vision'):
        seen = _parallel(lambda item: VISION[stage](episode, item), items)
        for row, item, extra in zip(shown, items, seen):
            row.update(extra)
            item.update({k: v for k, v in extra.items() if k.startswith('vision')})  # framewise_decide reads them too
    for row in shown:
        row.pop('xyxy', None)
        row.pop('image_size', None)
    suggested = {}
    for row in shown:
        hint = _suggest(stage, row)
        if hint:
            row['suggested'] = hint
            suggested[row['item']] = hint
    STATE['batch'] = {'stage': stage, 'items': numbered, 'episode': episode, 'suggested': suggested, 'served': served}
    images = []
    if SEE_IMAGES:
        keys = [item['key'] for item in items if item.get('kind') != 'not_boxed']
        try:
            if stage == 'targets':
                for item in items:
                    images.append(api('GET', f"/api/cuts/{item['key']}/review-agent/targets/sheet", raw=True, params={'all_frames': 'true'}))
            elif stage != 'lines':
                images.append(api('GET', f'/api/episodes/{episode}/review-agent/batch/sheet', params={'stage': stage, 'keys': ','.join(keys)}, raw=True))
        except ToolError as exc:
            shown.append({'sheet': f'not available: {exc}'})
    answer = {'stage': stage, 'remaining_in_stage': found.get('remaining'), 'items': shown, 'how_to_answer': DECIDE_HELP[stage],
              'then': ('framewise_decide(accept_suggested=true, decisions=[...]): every item with a "suggested" answer you agree with '
                       'is taken as suggested; write a decision only for the items without one and those you disagree with.'
                       if suggested else 'framewise_decide(decisions=[...]) with one decision per item, all items in one call.')}
    if stage == 'names':
        answer['sheet'] = ('One row per item: the frame (the box in yellow), the box crop with its current name, then a picture that surely '
                           'shows each candidate (ref: Name). Compare face, eyes, hair style, age and build; outfits change, hair colour '
                           'shifts with light. around = who the nearby cuts show (scenes are continuous).')
        answer['vision_note'] = ('vision is the local vision model\'s answer for each item: WHO (a forced choice among the pictures of the '
                                 'current name, the candidates and the people around: vision_picked), COUNT (TWO_OR_MORE: one box over '
                                 'two people: answer split, never name it), ROLE (BACKGROUND: usually remove). '
                                 'Strong agreement (vision_picked = the current name, ONE, MAIN) is a keep. A name vision_picked may be '
                                 'given directly. A disagreement needs your judgement: the sheet, around, the candidates\' scores.')
    if stage == 'targets':
        answer['sheet'] = ('One sheet per item: every Target frame, each colour\'s box numbered and named ("1 Name"), unassigned crops in '
                           'grey. F1 mirrors the first frame (fixed in the names stage).')
    if stage == 'empty':
        answer['sheet'] = 'One row per item: four frames spread over the cut.'
    if stage == 'speakers':
        answer['sheet'] = 'The picture in the middle of each line (#item): who is on screen while it is spoken.'
        answer['cast_in_episode'] = found.get('cast_in_episode')
    if images:
        answer['_images'] = images
    return answer


MISSED_MIN_HEIGHT = float(os.environ.get('FW_MISSED_MIN_HEIGHT', '0.25'))  # a person the app missed, as a share of the frame height


def _not_boxed_items(episode, items):
    """People the detectors see on the first frame of the batch's cuts that no app box covers (cut 5 of Episode 4: a boy
    beside Kippei had no box). Only people of a real size (``MISSED_MIN_HEIGHT``) become items; the agent adds them
    (``add``, optionally with a name) or ignores them. Skipped ones never come back this session."""
    skipped = _skipped(episode)
    extra, seen = [], set()
    for item in items:
        cut = item['key'].split(':', 1)[0]
        if cut in seen:
            continue
        seen.add(cut)
        try:
            found = tool_detect_people({'cut': cut, 'frame': 'first', 'threshold': GUARD_THRESHOLD})
        except Exception:  # ComfyUI down: a second opinion, never a blocker
            continue
        size = found['image_size'] or [1280, 720]
        merged = {entry['box'].upper() for entry in found['comparison'].get('two_people_in_one_box') or []}
        for other in items:
            if other['key'].split(':', 1)[0] == cut and str(other.get('box') or '').upper() in merged:
                other['detectors'] = 'two people inside this box'
        for entry in found['comparison'].get('not_boxed') or []:
            x1, y1, x2, y2 = entry['xyxy']
            share = (y2 - y1) / max(1.0, size[1])
            key = f'{cut}:missing:{round(x1)},{round(y1)}'
            if share < MISSED_MIN_HEIGHT or key in skipped:
                continue
            # a box that mostly lies in this detection is the same person boxed smaller (or a part of them)
            if any(comfy_tools.inside(box['xyxy'], entry['xyxy']) >= 0.6 or comfy_tools.iou(box['xyxy'], entry['xyxy']) >= 0.3
                   for box in found['app_boxes']):
                continue
            extra.append({'key': key, 'cut': item['cut'], 'box': None, 'kind': 'not_boxed', 'now': None, 'xyxy': [round(v, 1) for v in entry['xyxy']],
                          'image_size': size, 'height_share': round(share, 3), 'center_x': round((x1 + x2) / 2 / max(1.0, size[0]), 3),
                          'detector_score': entry['score'], 'around': item.get('around')})
    return extra


# The deciding model may not see pictures (a text model, or a provider whose image screening is down), so each batch
# item also carries what the local vision model (FW_LOOK_URL) answered about it. Several looks run at once (Magnitude has
# four slots).
VISION_PARALLEL = int(os.environ.get('FW_VISION_PARALLEL', '4'))


def _parallel(function, values):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, VISION_PARALLEL)) as pool:
        return list(pool.map(function, values))


VISION_CROP = 320   # px wide: a box or a reference for a batch's vision check (the model reads 6 pictures ~3x faster)
VISION_FRAME = 512  # px wide: the whole frame beside it


def _crop_picture(cut, xyxy, size, frame='first', pad=0.08, width=VISION_CROP):
    return api('GET', f'/api/cuts/{cut}/review-agent/picture', params={'frame': frame, 'crop': _box_crop(xyxy, size, pad=pad),
                                                                        **({'width': width} if width else {})}, raw=True)


def _first_ref(episode, name, exclude_cut):
    try:
        refs = api('GET', f'/api/episodes/{episode}/review-agent/references', params={'character': name, 'exclude_cut': exclude_cut, 'near_cut': exclude_cut})['references']
    except ToolError:
        return None
    for ref in refs[:1]:
        try:
            return _crop_picture(ref['cut_id'], ref['xyxy'], ref['image_size'])
        except ToolError:
            return None
    return None


def _episode_cast(episode):
    cached = STATE.setdefault('cast_order', {})
    if episode not in cached:
        try:
            rows = api('GET', f'/api/episodes/{episode}/review-agent/cast')['characters']
        except ToolError:
            rows = []
        cached[episode] = [row['name'] for row in rows if not row['unregistered'] and (row['boxed_in_episode'] or row['lines_in_episode'])][:8]
    return cached[episode]


def _names_vision(episode, item):
    cut, _box = item['key'].split(':', 1)
    options = []
    for name in [item.get('now')] + [c['character'] for c in item.get('candidates') or []] + list((item.get('around') or {}).keys()):
        if name and name not in options and not str(name).lower().startswith('unregistered'):
            options.append(name)
    if len(options) < 4:
        # an unnamed box with no gallery shortlist: the episode's most seen characters fill the choice
        for name in _episode_cast(episode):
            if len(options) >= 4:
                break
            if name not in options:
                options.append(name)
    options = options[:4]
    try:
        images = [_crop_picture(cut, item['xyxy'], item.get('image_size') or [1280, 720]),
                  api('GET', f'/api/cuts/{cut}/review-agent/picture', params={'frame': 'first', 'width': VISION_FRAME}, raw=True)]
    except ToolError as exc:
        return {'vision': f'no picture: {exc}'}
    legend, letters, shown = [], 'ABCD', []
    for name in options:
        ref = _first_ref(episode, name, cut)
        if ref is None:
            continue
        letter = letters[len(shown)]
        images.append(ref)
        shown.append(name)
        legend.append(f'picture {len(images)}: person {letter}')
    question = ('Picture 1 is one box of picture 2 (the whole frame). ' + ('Pictures ' + '; '.join(legend) + ' show known people. '
                if legend else '') + 'Answer in four parts separated by " ; ": (1) WHO: ' + ('the letter of the known person picture 1 shows, '
                'or NONE if none of them, or UNSURE' if legend else 'NONE') + '; (2) COUNT: ONE person, TWO_OR_MORE people, or '
                'NOT_A_PERSON (an object, an empty area, or a person printed in a newspaper, a poster, a photo or on a screen); (3) ROLE: MAIN if the person is a subject of the shot (large, face or '
                'body clearly shown, acting), BACKGROUND if a passer-by, a crowd member, tiny, blurred or only a sliver cut by the '
                'frame edge; (4) one short sentence on the face, hair, age and clothes you see. Compare face shape, eyes, hair style '
                'and length, age and build; hair colour shifts with light, outfits change. Example: "B ; ONE ; MAIN ; a little girl '
                'with long hair in a yellow dress".')
    try:
        answer, _cost = look(images, question)
    except ToolError as exc:
        return {'vision': f'failed: {exc}'}
    parts = [part.strip() for part in answer.split(';')]
    head = (parts[0] if parts else '').upper()
    picked = next((shown[letters.index(ch)] for ch in letters[:len(shown)] if head.startswith(ch) and (len(head) == 1 or not head[1].isalpha())), None)
    result = {'vision': answer[:240]}
    if picked:
        result['vision_picked'] = picked
        # A forced choice the vision model made counts like framewise_compare's YES for that box (the identity guard).
        STATE['compared'].setdefault((cut, picked.lower()), []).append((item['xyxy'], 'YES'))
    elif shown:
        result['vision_picked'] = 'none of ' + ', '.join(shown) if head.startswith('NONE') else 'unsure'
    if len(parts) > 1:
        result['vision_count'] = parts[1].split()[0].upper() if parts[1] else ''
    if len(parts) > 2:
        result['vision_role'] = parts[2].split()[0].upper() if parts[2] else ''
    return result


def _empty_vision(episode, item):
    cut = item['key']
    seconds = float(item.get('seconds') or 1)
    images = []
    for share in (0.02, 0.35, 0.65, 0.95):
        try:
            images.append(api('GET', f'/api/cuts/{cut}/review-agent/picture', params={'frame': f'{seconds * share:.2f}', 'width': VISION_FRAME}, raw=True))
        except ToolError:
            pass
    if not images:
        return {'vision': 'no picture'}
    question = ('These pictures are frames of one shot of an anime. A hand, an arm, legs, feet, the back of a head or a faceless '
                'silhouette does not count. Is any person (or character) shown clearly enough to recognise who '
                'it is: a face or a whole body of a real size, not only a hand, a tiny far figure, a silhouette or a blur? Answer '
                'PEOPLE or NOBODY first, then one sentence on what the frames show.')
    try:
        answer, _cost = look(images, question)
    except ToolError as exc:
        return {'vision': f'failed: {exc}'}
    return {'vision': answer[:240], 'vision_says': 'people' if answer.strip().upper().startswith('PEOPLE') else 'nobody' if answer.strip().upper().startswith('NOBODY') else 'unsure'}


def _targets_vision(episode, item):
    cut = item['key']
    try:
        image = api('GET', f'/api/cuts/{cut}/review-agent/targets/sheet', params={'all_frames': 'true'}, raw=True)
    except ToolError as exc:
        return {'vision': f'no sheet: {exc}'}
    colours = '; '.join(f"colour {c['colour']} = {c.get('character') or 'unnamed'}{' (ignored)' if c.get('ignored') else ''}" for c in item.get('colours') or [])
    flagged = ', '.join(item.get('flagged') or []) or 'none'
    question = (f'This sheet shows the frames F1, F2… of one anime shot. Each coloured box is numbered with its colour and the name it '
                f'carries ({colours}); grey boxes are unassigned detections. Flagged frames: {flagged}. For each frame say OK when every '
                'box sits on one whole person, each colour stays the same person as in F1, and every person who matters (large, '
                'acting) has a box; otherwise PROBLEM and what is wrong (a box on the wrong person, two people in one box, a box on '
                'nothing, a person without a box, a background person boxed). One line per frame: "F2 OK" or "F3 PROBLEM: ...".')
    try:
        answer, _cost = look([image], question)
    except ToolError as exc:
        return {'vision': f'failed: {exc}'}
    return {'vision': answer[:600]}


VISION = {'names': _names_vision, 'empty': _empty_vision, 'targets': _targets_vision}


def _suggest(stage, row):
    """A suggested answer from the vision model's answer and the evidence, or None. The model accepts them all with
    accept_suggested and writes only the items it disagrees with (NIM decodes ~5 tokens/s: every answer it writes costs)."""
    if stage == 'names':
        count, role, picked = row.get('vision_count'), row.get('vision_role'), row.get('vision_picked')
        named = picked if picked and not picked.startswith(('none', 'unsure')) else None
        if row.get('kind') == 'not_boxed':
            if count == 'NOT_A_PERSON' or role == 'BACKGROUND' or (row.get('height_share') or 0) < 0.35:
                return {'do': 'ignore', 'why': 'vision: background or not a person'}
            return {'do': 'add', **({'character': named} if named else {}), 'why': 'vision: a person who matters without a box'}
        if row.get('detectors') == 'two people inside this box':
            return {'do': 'split'}  # only when the detectors see the two people: a split boxes what they see
        top = (row.get('candidates') or [{}])[0]
        if row.get('now') and top.get('character') == row['now'] and (top.get('score') or 0) >= 0.9 and count != 'TWO_OR_MORE':
            return {'do': 'keep', 'why': f"gallery {top['score']} for {row['now']}"}  # cut 133: the vision model misread a sure match
        if count == 'TWO_OR_MORE':
            return None  # the vision model alone: often a person and a held object or a reflection; the agent decides
        if count == 'NOT_A_PERSON':
            return {'do': 'remove', 'why': 'vision: not a person', 'not_a_person': True}
        if role == 'BACKGROUND' and (row.get('height_share') or 0) < 0.3:
            return {'do': 'remove', 'why': 'vision: background person, small'}
        if count == 'ONE' and named:
            if row.get('now') == named:
                return {'do': 'keep'}
            candidates = [c['character'] for c in row.get('candidates') or []]
            # only the gallery's own first choice (cuts 220/221: vision picks among weaker candidates named the mother "Satsuki"
            # and a newspaper hand "Misako"); otherwise the agent compares first
            if candidates and named == candidates[0]:
                return {'do': 'name', 'character': named, 'why': 'vision picked this person among the references'}
        return None
    if stage == 'empty':
        if row.get('vision_says') == 'nobody' and row.get('people_on_target_frames') in ('none', None, {}):
            return {'do': 'none', 'why': 'vision: nobody identifiable'}
        if row.get('vision_says') == 'people':
            return {'do': 'people', 'why': 'vision: people on screen'}
        return None
    if stage == 'speakers':
        usual = row.get('label_usually') or {}
        total = sum(usual.values())
        if usual:
            top, count = max(usual.items(), key=lambda kv: kv[1])
            if count >= 5 and count / total >= 0.85:
                return {'character': top, 'why': f'the voice label is {top} on {count} of {total} settled lines'}
        scores = list((row.get('voice_scores') or {}).items())
        if scores and scores[0][1] >= 0.45 and (len(scores) == 1 or scores[0][1] - scores[1][1] >= 0.06):
            return {'character': scores[0][0], 'why': f'voice score {scores[0][1]}'}
        return None
    if stage == 'lines':
        return _suggest_lines(row)
    if stage == 'targets':
        text = row.get('vision') or ''
        if text and 'PROBLEM' not in text.upper() and not row.get('unnamed_colours'):
            return {'frames_ok': 'all', 'why': 'vision: every frame OK'}
        return None
    return None


def _japanese(text):
    import re
    return bool(re.search(r'[\u3040-\u30ff\u4e00-\u9fff]', text or ''))


def _suggest_lines(row):
    """Whisper's reading turned into actions when it is unambiguous: a line not in the spoken language rewritten as heard
    (one phrase only: a split needs the agent's ear), a fragment nothing was heard in removed, heard speech no line covers
    added. Anything else (a long line, a split hint, words that merely differ) is the agent's."""
    heard = {entry['line']: entry for entry in row.get('heard_lines') or []}
    actions = []
    for flagged in row.get('flagged') or []:
        line, flags = flagged['line'], set(flagged['flags'])
        entry = heard.get(line) or {}
        hints = ' '.join(entry.get('hints') or [])
        if 'several phrases' in hints:
            return None
        if 'fragment' in flags and not (entry.get('heard') or '').strip(' 、。のあ'):
            actions.append({'do': 'remove', 'lines': [line], 'why': 'a fragment Whisper heard nothing (or a stray sound) in'})
        elif 'not_in_spoken_language' in flags and _japanese(entry.get('heard')) and not entry.get('heard_note'):
            actions.append({'do': 'rewrite', 'line': line, 'text': entry['heard'], 'heard_by': 'whisper',
                            'why': f"not written in the spoken language; Whisper heard 「{entry['heard']}」"})
        else:
            return None
    for gap in row.get('speech_without_line') or []:
        text = (gap.get('text') or '').strip()
        if gap.get('sound_only'):
            return None  # a yell or music: the agent decides
        if not _japanese(text):
            continue
        actions.append({'do': 'add', 'from': gap['from'], 'to': gap['to'], 'text': text,
                        'why': f"voice without a line, Whisper heard 「{text}」"})
    if not actions:
        return {'ok': True} if not row.get('flagged') and not row.get('voice_without_line') else None
    return {'actions': actions, 'why': 'as Whisper heard it'}


def _decisions_by_cut(decisions, numbered):
    for decision in decisions:
        if not isinstance(decision, dict):
            raise ToolError('decisions is a list of objects with "item"')
        try:
            number = int(str(decision.get('item')).lstrip('#'))
        except (TypeError, ValueError):
            raise ToolError(f'Every decision needs "item" (a number from the batch): {json.dumps(decision)[:120]}') from None
        if number not in numbered:
            raise ToolError(f'There is no item {number} in the current batch (items 1 to {len(numbered)}); call framewise_batch again')
        yield number, numbered[number], decision


def _apply_on(cut_number, surface, actions):
    try:
        return tool_apply({'cut': cut_number, 'surface': surface, 'actions': actions})
    except ToolError as exc:
        return {'refused': [{'action': a, 'reason': str(exc)} for a in actions]}


def tool_decide(args):
    """Apply one answer per item of the current batch through the surfaces' ordinary actions (every guard and undo applies)."""
    batch = STATE.get('batch')
    if not batch:
        raise ToolError('No batch open: call framewise_batch first')
    decisions = args.get('decisions')
    if isinstance(decisions, str):
        try:
            decisions = json.loads(decisions)
        except ValueError:
            raise ToolError('decisions must be a list of objects') from None
    stage, numbered, episode = batch['stage'], batch['items'], batch['episode']
    decisions = list(decisions or [])
    # a whole answer wrapped once more ({"decisions": [{"accept_suggested": ..., "decisions": [...]}]}, run of 12-20)
    if len(decisions) == 1 and isinstance(decisions[0], dict) and isinstance(decisions[0].get('decisions'), list):
        inner = decisions[0]
        args = {**args, 'accept_suggested': args.get('accept_suggested') or inner.get('accept_suggested')}
        decisions = list(inner['decisions'])
    # {"accept": true} beside accept_suggested says nothing more (run of 12-20)
    decisions = [d for d in decisions if not (isinstance(d, dict) and 'item' not in d and set(d) <= {'accept', 'accept_suggested', 'ok'})]
    if args.get('accept_suggested'):
        written = set()
        for decision in decisions:
            try:
                written.add(int(str(decision.get('item')).lstrip('#')))
            except (TypeError, ValueError, AttributeError):
                pass
        decisions += [{'item': number, **hint} for number, hint in (batch.get('suggested') or {}).items() if number not in written]
    plan = {}  # (cut, surface) -> [(item, action)]
    results, left = [], []
    answered = set()

    def add(item, cut_number, surface, action):
        plan.setdefault((cut_number, surface), []).append((item, action))

    for number, item, decision in _decisions_by_cut(decisions or [], numbered):
        answered.add(number)
        do = str(decision.get('do') or '').lower()
        why = decision.get('why') or ''
        cut_number = item['cut']
        if stage == 'names' and item.get('kind') == 'not_boxed':
            if number in set(batch.get('answered') or ()) and (STATE.get('decided') or {}).get(number):
                # already added (by a suggestion or an earlier answer): a name now goes onto that box, never a second box
                box = _box_at(cut_number, item['xyxy'])
                if decision.get('character') and box:
                    add(number, cut_number, 'characters', {'do': 'name', 'box': box, 'character': decision['character'],
                                                           'why': why or 'the person added from this item'})
                else:
                    left.append({'item': number, 'left': f'already added as {box or "a box"}' + ('' if box else ' (moved since)')})
                continue
            if do in ('add', 'box', 'keep', 'name') or (not do and decision.get('character')):
                action = {'do': 'add', 'xyxy': item['xyxy'], 'why': why or 'a person the app had not boxed'}
                if decision.get('character'):
                    action['character'] = decision['character']
                add(number, cut_number, 'characters', action)
            else:
                _skipped(episode).add(item['key'])
                left.append({'item': number, 'left': why or 'not boxed: not a person who matters'})
            continue
        if stage == 'names':
            box = item['box']
            if do in ('keep', 'confirm', 'ok', 'right'):
                if item.get('now'):
                    add(number, cut_number, 'characters', {'do': 'confirm', 'box': box, 'why': why or 'the name matches the picture',
                                                          **({'one_person': True} if decision.get('one_person') else {})})
                else:
                    left.append({'item': number, 'note': 'unnamed: "keep" has no name to keep; name it, remove it, or leave it'})
            elif do in ('name', 'rename') or (not do and decision.get('character')):
                character = decision.get('character')
                if str(character or '').lower().startswith('unregistered'):
                    add(number, cut_number, 'characters', {'do': 'name', 'box': box, 'character': character, 'not_these': decision.get('not_these') or [], 'why': why})
                else:
                    add(number, cut_number, 'characters', {'do': 'name', 'box': box, 'character': character, 'why': why,
                                                          **({'one_person': True} if decision.get('one_person') else {}),
                                                          **({'continuity': True} if decision.get('continuity') else {})})
            elif do in ('remove', 'delete', 'background'):
                add(number, cut_number, 'characters', {'do': 'remove', 'box': box, 'why': why or 'background person',
                                                      **({'not_a_person': True} if decision.get('not_a_person') else {}),
                                                      **({'background': True} if do == 'background' or decision.get('background') else {})})
            elif do == 'split':
                # One box over two or more people: the detectors give each person's box; they are added unnamed (the
                # next names batch names them) and the big box is removed.
                try:
                    seen_people = tool_detect_people({'cut': cut_number, 'frame': 'first', 'threshold': GUARD_THRESHOLD})
                    report = seen_people['comparison']
                except Exception as exc:
                    left.append({'item': number, 'note': f'split: the detectors are not available ({exc}); leave it'})
                    continue
                inside = {entry['box'].upper(): entry['people_inside'] for entry in report.get('two_people_in_one_box') or []}.get(box.upper())
                if not inside:
                    left.append({'item': number, 'note': f'split: the detectors see one person or none in {box}; keep, name or remove it'})
                    continue
                # a person inside the big box who already has a box of their own (cut 69: Yuzuyu inside Kippei's box and
                # boxed as B2) gets no second one
                others = [entry['detection'] for entry in report.get('matched') or [] if str(entry.get('box')).upper() != box.upper()]
                inside = [xyxy for xyxy in inside if not any(comfy_tools.iou(xyxy, other) >= 0.6 for other in others)]
                # a person who lies inside another loose box (one no detection matches) is that box's person, not a new one
                # (Ep 6 cut 34: Yuzuyu's loose box held her detection, the split boxed her again and the names given left to
                # right landed one person off)
                loose = [b['xyxy'] for b in seen_people.get('app_boxes') or []
                         if str(b.get('name')).upper() != box.upper() and b.get('name') in (report.get('no_detection') or [])]
                inside = [xyxy for xyxy in inside if not any(comfy_tools.inside(xyxy, other) >= 0.8 for other in loose)]
                ordered = sorted(inside, key=lambda b: b[0])
                names = decision.get('names') if isinstance(decision.get('names'), list) else []
                if not ordered:
                    left.append({'item': number, 'note': f'nothing to split: the people the detectors see inside {box} already have '
                                 'boxes of their own; keep it, rename it or remove it as a duplicate'})
                    continue
                for index, xyxy in enumerate(ordered):
                    # names left to right when given; else the old name stays with the largest person (the subject)
                    # no name is carried over: the largest person is not always the one the old name meant (Episode 4 cut
                    # 202: Reiko's name landed on Kippei's back); unnamed boxes come back in the names stage with a vision check
                    name = names[index] if index < len(names) else None
                    carried = False
                    add(number, cut_number, 'characters', {'do': 'add', 'xyxy': [round(v, 1) for v in xyxy], 'why': why or f'split {box}: one box per person',
                                                          **({'character': name} if name else {}), **({'carried_name': True} if carried else {}),
                                                          # the names a split gives pass the same identity check as any name: a
                                                          # continuity answer is carried to the new boxes (Ep 6 cut 21 lost it)
                                                          **({'continuity': True} if name and decision.get('continuity') else {})})
                # the old name leaves with the big box for now: the new boxes come back in the names batch (cut 198: the
                # continuity guard refused a right split because "Misako" left the cut)
                add(number, cut_number, 'characters', {'do': 'remove', 'box': box, 'why': why or 'replaced by one box per person',
                                                      **({'not_these': [item['now']]} if item.get('now') else {})})
            elif do == 'new_character':
                add(number, cut_number, 'characters', {'do': 'new_character', 'box': box, 'name': decision.get('name') or decision.get('character'),
                                                      'details': decision.get('details') or '', 'why': why})
            elif do == 'unregistered':
                add(number, cut_number, 'characters', {'do': 'name', 'box': box, 'character': decision.get('character') or 'unregistered',
                                                      'not_these': decision.get('not_these') or [], 'why': why})
            elif do == 'leave' and len(str(why).strip()) >= 12 and not item.get('now'):
                # EP5_FIXES B1: an unnamed box left on purpose is written to the app ('left'), so the gate settles too
                add(number, cut_number, 'characters', {'do': 'leave', 'box': box, 'why': why})
            elif do in ('leave', 'skip', 'unsure'):
                _skipped(episode).add(item['key'])
                left.append({'item': number, 'left': why, **({'note': 'only skipped this session: the cut stays held; give "why" '
                                                                       '(what the picture shows) to leave it unnamed for good'}
                                                                    if do == 'leave' and not item.get('now') else {})})
            elif decision.get('actions'):
                for action in decision['actions']:
                    add(number, cut_number, 'characters', action)
            else:
                left.append({'item': number, 'note': f'unknown do "{do}": use keep, name, remove, unregistered or leave'})
        elif stage == 'empty':
            if do in ('none', 'no_characters', 'empty', 'nobody'):
                sure = decision.get('nobody_identifiable') or item.get('vision_says') == 'nobody'
                add(number, cut_number, 'characters', {'do': 'no_characters', 'value': True,
                                                       'why': why or ('the vision check: ' + str(item.get('vision') or '')[:160] if item.get('vision_says') == 'nobody'
                                                                      else 'nobody identifiable on any frame'),
                                                       **({'nobody_identifiable': True} if sure else {})})
            elif do in ('later', 'first_frame_empty'):
                add(number, cut_number, 'characters', {'do': 'first_frame_empty', 'why': why or 'the first frame shows nobody; people come in on later frames'})
            elif do in ('people', 'someone', 'person'):
                try:
                    detected = tool_detect_people({'cut': cut_number, 'frame': 'first'})
                except Exception as exc:
                    detected = {'detected': {}, 'error': str(exc)}
                height = ((detected.get('image_size') or [640, 480])[1]) or 480
                # a real person, not a logo or a hand: at least a quarter of the frame high (cut 43: "people" boxed a watermark)
                # both detectors must agree (cuts 216/219: SAM3 alone boxed a door edge and a sofa cushion)
                rtdetr = [r['xyxy'] for r in (detected.get('detected') or {}).get('rtdetr') or [] if r.get('score', 0) >= 0.5]
                people = [p for p in (detected.get('detected') or {}).get('sam3') or []
                          if p.get('score', 0) >= 0.4 and (p['xyxy'][3] - p['xyxy'][1]) / height >= MISSED_MIN_HEIGHT
                          and any(comfy_tools.iou(p['xyxy'], r) >= 0.5 for r in rtdetr)]
                if people:
                    for person in people[:4]:
                        add(number, cut_number, 'characters', {'do': 'add', 'xyxy': person['xyxy'], 'why': why or 'a person the detection missed'})
                elif item.get('people_on_target_frames') not in (None, 'none', {}):
                    add(number, cut_number, 'characters', {'do': 'first_frame_empty', 'why': (why or '') + ' (nobody of real size on the first frame: they come in later)'})
                else:
                    _skipped(episode).add(item['key'])
                    left.append({'item': number, 'note': 'the detectors found nobody on any frame: if nobody can be named, answer "none"'})
            else:
                left.append({'item': number, 'note': 'use "none" or "people"'})
        elif stage == 'targets':
            actions = list(decision.get('actions') or [])
            # ignores and merges before names: naming colour 3 Satsuki is refused while colour 2, ignored in the same
            # answer, still carries the name (Ep6 cuts 56, 59)
            for colour in decision.get('ignore_colours') or []:
                actions.append({'do': 'ignore_colour', 'colour': int(colour), 'why': why or 'background person'})
            for pair in decision.get('merge') or []:
                if isinstance(pair, dict):
                    pair = [pair.get('colour') or pair.get('from'), pair.get('into') or pair.get('to')]
                try:
                    colour, into = int(pair[0]), int(pair[1])
                except (TypeError, ValueError, IndexError, KeyError):
                    left.append({'item': number, 'note': f'merge {json.dumps(pair)[:60]} not understood: give "merge": [[colour, into], ...], '
                                                         'e.g. [[3, 1]] puts colour 3 into colour 1'})
                    continue
                actions.append({'do': 'merge', 'colour': colour, 'into': into, 'why': why or 'same person'})
            for colour, name in (decision.get('name_colour') or {}).items():
                extra = {}
                if isinstance(name, dict):  # {"2": {"character": "...", "not_these": [...], "why": "..."}}
                    extra = {k: v for k, v in name.items() if k in ('not_these', 'why')}
                    name = name.get('character') or name.get('name')
                not_these = extra.get('not_these') or decision.get('not_these')
                actions.append({'do': 'name_colour', 'colour': int(colour), 'character': name, 'why': extra.get('why') or why,
                                **({'not_these': not_these} if not_these else {})})
            ok = decision.get('frames_ok')
            said_all = ok == 'all' or ok is True or do in ('ok', 'all_ok') or (isinstance(ok, list) and 'all' in [str(x).lower() for x in ok])
            if said_all:
                ok = [frame for frame in item.get('flagged') or []]
                if any(isinstance(a, dict) and a.get('do') not in (None, 'reviewed') for a in actions):
                    # the fixes can flag frames again (Ep6 cut 47: a merge cleared the reviews Detect again had kept, so the
                    # item had no flagged frame and "all" marked none): the frames flagged after the fixes are marked too
                    actions.append({'do': 'reviewed', 'frame': '*', 'why': why or 'boxes and names checked'})
            touched = {(str(a.get('frame') or '*').upper(), int(a.get('colour') or 0)) for a in actions if isinstance(a, dict)}
            touched |= {('*', int(a.get('colour') or 0)) for a in actions if isinstance(a, dict) and a.get('do') in ('merge', 'ignore_colour')}
            held_open = False
            for frame in ok or []:
                if frame == 'F1':
                    continue
                checked = decision.get('suspects_checked') and len(str(why or '')) >= 12  # looked: a person really comes close
                open_suspects = [] if checked else [sus for sus in item.get('suspects') or [] if sus['frame'] == frame
                                                    and (frame.upper(), int(sus['colour'])) not in touched and ('*', int(sus['colour'])) not in touched]
                if open_suspects:
                    # the tracker likely swapped or doubled someone there (cut 54); "right" would hide it
                    left.append({'item': number, 'note': f'{frame} not marked right: ' + '; '.join(sus['note'] for sus in open_suspects)})
                    held_open = True
                    continue
                missing = None if checked else _unboxed_people(cut_number, frame, touched)
                if missing:
                    left.append({'item': number, 'note': f'{frame} not marked right: {missing}'})
                    held_open = True
                    continue
                actions.append({'do': 'reviewed', 'frame': frame, 'why': why or 'boxes and names checked'})
            # answered once this session: what is still flagged afterwards is the person's (cut 47 came back three batches in a row).
            # A frame held open by a suspect stays an item (EP5_FIXES B1): the gate still holds the cut, so the worklist must too.
            if not held_open:
                _skipped(episode).add(item['key'])
            if not actions:
                left.append({'item': number, 'left': why or 'left for the person'})
            for action in actions:
                add(number, cut_number, 'targets', action)
        elif stage == 'lines':
            if decision.get('ok') or do in ('ok', 'right'):
                _skipped(episode).add(item['key'])
                add(number, cut_number, 'voices', {'do': 'checked', 'why': why or 'listened: the flagged lines and voice stretches are right as they are'})
                continue
            handles = {line['line'].upper(): line['id'] for line in item.get('lines') or [] if line.get('id')}

            def stable(value):
                # L3 as the batch numbered it, whatever an earlier action added or split since (the app follows revisions)
                if isinstance(value, list):
                    return [stable(v) for v in value]
                return handles.get(str(value).upper(), value) if isinstance(value, str) else value
            for action in decision.get('actions') or []:
                if not isinstance(action, dict):
                    add(number, cut_number, 'voices', action)
                    continue
                if why and not action.get('why'):
                    action = {**action, 'why': why}  # the item's reason covers its actions
                if not action.get('do'):
                    # the model often leaves "do" out; the fields say which action it meant (cut 43: at + texts = split)
                    guess = ('split' if 'texts' in action or ('at' in action and 'text' not in action) else
                             'speaker' if 'character' in action else 'rewrite' if 'text' in action and 'line' in action else
                             'retime' if 'start' in action or 'end' in action else None)
                    if guess:
                        action = {**action, 'do': guess}
                texts_of = {line['line'].upper(): line.get('text') or '' for line in item.get('lines') or []}
                if (action.get('do') == 'split' and isinstance(action.get('texts'), list) and isinstance(action.get('line'), str)
                        and action['line'].upper() in texts_of):
                    joined = ''.join(str(t) for t in action['texts'])
                    squash = lambda text: re.sub(r'[\s、。,.!?！？]', '', text)
                    if squash(joined) != squash(texts_of[action['line'].upper()]):
                        # a split that also corrects words (cut 43: "Yosh," → "よし、"): rewrite the line first, then split it
                        add(number, cut_number, 'voices', {'do': 'rewrite', 'line': stable(action['line']), 'text': joined,
                                                           'why': action.get('why') or 'the words as heard, before splitting'})
                for key in ('line', 'lines'):
                    if key in action:
                        action = {**action, key: stable(action[key])}
                add(number, cut_number, 'voices', action)
            _skipped(episode).add(item['key'])  # looked at once this session; what is still flagged is the person's
        elif stage == 'speakers':
            if do in ('leave', 'unknown'):
                STATE['heard'].add(cut_id({'cut': cut_number}))  # its context (voices, labels, picture) was read in the batch
                add(number, cut_number, 'voices', {'do': 'leave', 'lines': [item['key']], 'why': why or 'nobody nameable'})
            elif decision.get('character'):
                add(number, cut_number, 'voices', {'do': 'speaker', 'lines': [item['key']], 'character': decision['character'],
                                                   **({'not_these': decision['not_these']} if decision.get('not_these') else {}),
                                                   **({'says_own_name': True} if decision.get('says_own_name') else {}),
                                                   **({'off_screen': True} if decision.get('off_screen') else {}), 'why': why})
            else:
                left.append({'item': number, 'note': 'give "character" or do "leave"'})
    if not batch.get('answered'):
        STATE['decided'] = {}  # the first framewise_decide on this batch
    answered |= set(batch.get('answered') or ())  # answered in an earlier framewise_decide on this batch
    batch['answered'] = answered
    missing = sorted(set(numbered) - answered)
    applied = refused = 0
    last_ids = []
    for (cut_number, surface), entries in plan.items():
        if surface == 'characters':
            # A removal renumbers the boxes after it (B3 becomes B2), so the other answers go first and removals last,
            # highest box first.
            def order(entry):
                action = entry[1]
                box = str(action.get('box') or '')
                number = int(box[1:]) if box[:1].upper() == 'B' and box[1:].isdigit() else 0
                if action.get('do') == 'remove':
                    return (1, -number)
                return (2, 0) if action.get('do') == 'add' else (0, 0)  # a split's new boxes once the big one is gone
            entries = sorted(entries, key=order)
        actions = [action for _item, action in entries]
        if surface == 'voices' and stage == 'lines':
            STATE['words_heard'].add(cut_id({'cut': cut_number}))
        held_reviewed = []
        if surface == 'targets' and any(a.get('do') == 'reviewed' for a in actions) and any(a.get('do') != 'reviewed' for a in actions):
            # the fixes go first; a refused fix keeps its frames open (Ep6 cut 40: Marika's promotes were refused,
            # yet the frames were marked right and the item left the worklist without her)
            fixes = [a for a in actions if a.get('do') != 'reviewed']
            result = _apply_on(cut_number, surface, fixes)
            reviewed = [a for a in actions if a.get('do') == 'reviewed' and a.get('frame') != '*']
            later = next((a for a in actions if a.get('do') == 'reviewed' and a.get('frame') == '*'), None)
            if later and not result.get('refused'):
                try:
                    now = api('GET', f"/api/cuts/{cut_id({'cut': cut_number})}/review-agent/targets").get('flagged') or []
                except ToolError:
                    now = []
                marked = {a.get('frame') for a in reviewed}
                reviewed += [{**later, 'frame': frame} for frame in now if frame not in marked and frame != 'F1']
            if result.get('refused'):
                held_reviewed = reviewed
                for number_of in dict.fromkeys(n for n, _a in entries):
                    _skipped(batch['episode']).discard((numbered.get(number_of) or {}).get('key'))
                    left.append({'item': number_of, 'note': 'frames not marked right: a fix of this cut was refused; '
                                                            'fix it (the reason says how), then mark the frames'})
            else:
                more = _apply_on(cut_number, surface, reviewed) if reviewed else {}
                result = {'applied': (result.get('applied') or []) + (more.get('applied') or []),
                          'refused': more.get('refused') or []}
        else:
            result = _apply_on(cut_number, surface, actions)
        if stage == 'lines' and surface == 'voices' and not result.get('refused') and not any(a.get('do') == 'checked' for a in actions):
            # remembered by the app: the cut leaves the worklist until its lines or its voice track change
            reason = '; '.join(dict.fromkeys(str(a.get('why') or '') for a in actions if a.get('why')))[:300] or 'lines fixed as heard'
            extra = _apply_on(cut_number, surface, [{'do': 'checked', 'why': 'after the fixes: ' + reason}])
            for entry in extra.get('applied') or []:
                ident = entry.get('decision_id')
                if ident:
                    STATE.setdefault('decided', {}).setdefault(entries[0][0], []).append(ident)
        done = result.get('applied') or []
        applied += len(done)
        for entry in done:
            number_of = next((n for n, action in entries if action == entry.get('action')), None)
            ident = entry.get('decision_id')
            ident = ident.get('id') if isinstance(ident, dict) else ident
            if number_of is not None and ident:
                STATE.setdefault('decided', {}).setdefault(number_of, []).append(ident)
                last_ids.append(ident)
        for entry in result.get('refused') or []:
            refused += 1
            item = next((n for n, action in entries if action == entry.get('action')), entries[0][0])
            results.append({'item': item, 'cut': cut_number, 'refused': entry.get('reason'), 'action': entry.get('action')})
    # The batch stays open while items are unanswered or refused, so the agent can answer them again; suggestions
    # were taken once and are never applied a second time.
    STATE['batch'] = None if not missing and not refused else {**batch, 'suggested': {}}
    STATE['last_decided'] = last_ids
    answer = {'applied': applied, 'refused': refused, 'details': [r for r in results if r.get('refused')], 'left': left}
    if missing:
        answer['unanswered'] = missing
        answer['note'] = 'Answer the unanswered items too (framewise_decide again with just those), then framewise_batch for the next ones.'
    else:
        answer['next'] = (f'framewise_batch(stage="{stage}") for the next items' if refused == 0 else
                          'Fix the refused items (the reason says how) with framewise_decide on the same items, or leave them; then framewise_batch.')
    return answer


def tool_references(args):
    """A strip with one picture that surely shows each named character (to compare a person with)."""
    episode = episode_id(args)
    names = args.get('characters') or []
    if isinstance(names, str):
        names = [name.strip() for name in names.split(',')]
    image = api('GET', f'/api/episodes/{episode}/review-agent/reference-sheet', params={'characters': ','.join(names)}, raw=True)
    for name in names:
        STATE.setdefault('refs_shown', set()).add(str(name).lower())
    if not SEE_IMAGES:
        # the deciding model cannot take pictures (NIM's screening refused them and ended run A9): words instead
        try:
            text, _cost = look([image], 'This strip shows one labelled picture per character ("ref: Name"). For each, one line: the '
                                        'name, then face, hair (style, length, colour), eyes, age, build and the clothes shown.')
        except ToolError as exc:
            text = f'no description: {exc}'
        return {'characters': names, 'described': text,
                'note': 'Described by the vision model. To check a box against one of them, use framewise_compare (it shows the pictures to the vision model).'}
    return {'characters': names, 'note': 'One picture per character (labelled ref: Name).', '_images': [image]}


TOOLS = [
    ('framewise_worklist', tool_worklist, 'START HERE for manual work on a cut range: the person\'s manual work as ordered stages (prepare = app '
     'steps to queue; names = first-frame boxes to name or confirm; empty = cuts with no box; targets = Target frames to approve; lines = '
     'transcript lines to fix and missed lines; speakers = lines without a speaker), with cuts and item counts, and do_now: the next call.',
     {'cuts': {'type': 'string', 'description': 'cut numbers or ranges, e.g. "2-60"; default every cut'}}),
    ('framewise_batch', tool_batch, 'The next decisions of one stage across many cuts (up to a dozen), numbered #1…, each with its evidence, '
     'and the picture sheet(s) you look at. Answer them all with one framewise_decide call.',
     {'stage': {'type': 'string', 'enum': ['names', 'empty', 'targets', 'lines', 'speakers']},
      'cuts': {'type': 'string', 'description': 'limit to these cuts, e.g. "2-60"'}, 'size': {'type': 'integer', 'description': 'items per batch'}},
     ['stage']),
    ('framewise_decide', tool_decide, 'Answer every item of the current batch at once: decisions=[{"item": 1, ...}, ...] in the form the batch '
     'gave (how_to_answer). Applied through the same undoable actions and guards as framewise_apply; refused items come back with the reason.',
     {'decisions': {'type': 'array', 'items': {'type': 'object'}},
      'accept_suggested': {'type': 'boolean', 'description': 'take every item\'s "suggested" answer unless decisions names that item'}}, []),
    ('framewise_references', tool_references, 'A picture that surely shows each named character (the person\'s boxes and saved references), to '
     'compare someone with characters the batch did not offer.', {'characters': {'type': 'array', 'items': {'type': 'string'}}}, ['characters']),
    ('framewise_focus', tool_focus, 'Make one episode the one you work on from now on: finds it by project and episode (names, parts of names, '
     'initials like "SBY", an episode number), opens an undoable session for your changes, and returns an overview: cuts, how many cuts '
     'have each open item, sequences, running and failed jobs, the cast. Call it first whenever the person names an episode. Without '
     'arguments it says which episode is in focus.',
     {'episode': {'type': 'string', 'description': 'e.g. "Episode 3", "3", or "Episode 3 of Seishun Buta Yarou"'},
      'project': {'type': 'string', 'description': 'the project (story) name, part of it, or its initials'},
      'cuts': {'type': 'string', 'description': 'only when the person gives you a cut range ("2-60"): your session owns those cuts and '
               'another agent cannot write there; you cannot write outside them while another agent owns them'}}),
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
    ('framewise_compare', tool_compare, 'Is this first-frame box (or Target-frames colour) a given character? Shows the vision model the box beside pictures that surely show '
     'that character (saved references, boxes the person labelled) and answers YES, NO, UNSURE or NO_REFERENCE. Required before naming '
     'a box with a registered character the gallery did not suggest.',
     {'cut': {'type': 'integer'}, 'box': {'type': 'string', 'description': 'B1… (first frame)'}, 'xyxy': {'type': 'array', 'items': {'type': 'number'},
      'description': 'instead of box, for a box you are about to add'}, 'colour': {'type': 'integer', 'description': 'a Target-frames colour instead of box'},
      'frame': {'type': 'string', 'description': 'with colour: F3 (default: the frame where it is largest)'}, 'character': {'type': 'string'}}, ['cut', 'character']),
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
    ('framewise_undo', tool_undo, 'Undo what you applied: item=N (that item of the current batch), decision_id="last" (the whole last framewise_decide), one decision_id, or whole_run=true. Refused when the person changed it since.',
     {'item': {'type': 'integer'}, 'decision_id': {'type': 'string'}, 'whole_run': {'type': 'boolean'}}),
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


ALIVE_EVERY = 60  # seconds between "still working" marks of the session's run


def _keep_alive():
    """A session's run stays live (owning its cuts, EP5_FIXES B4) while the agent works, not only when it writes: a slow
    agent reading for ten minutes lost its cuts, and a repeated focus reused a run that had already gone quiet (Ep 6)."""
    if STATE.get('mode') != 'session' or not STATE.get('run_id') or time.time() - STATE.get('alive_at', 0) < ALIVE_EVERY:
        return
    STATE['alive_at'] = time.time()
    try:
        api('POST', f"/api/agent-runs/{STATE['run_id']}/active")
    except Exception:  # noqa: BLE001 - a missed mark must never fail the tool the agent called
        pass


def call(name, args):
    entry = next((item for item in TOOLS if item[0] == name), None)
    if entry is None:
        raise ToolError(f'Unknown tool {name}')
    _keep_alive()
    started = time.time()
    try:
        value = entry[1](args or {})
    except Exception as exc:
        log_call(name, args, started, False, f'{type(exc).__name__}: {exc}')
        raise
    log_call(name, args, started, True, {k: v for k, v in value.items() if k != '_images'} if isinstance(value, dict) else value)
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
                    value = _per_cut_budget(params.get('name'), params.get('arguments') or {}, value)
                    images = value.pop('_images', None) if isinstance(value, dict) else None
                    content = [{'type': 'text', 'text': json.dumps(value, ensure_ascii=False)}]
                    for image in images or []:
                        mime = 'image/png' if image[:4] == b'\x89PNG' else 'image/jpeg'
                        content.append({'type': 'image', 'data': base64.b64encode(image).decode(), 'mimeType': mime})
                    respond(message_id, {'content': content, 'isError': False})
                except (ToolError, comfy_tools.ComfyError) as exc:
                    # a model that sends the same refused call again and again (run 4: framewise_compare without box, three
                    # times) is told plainly that only different arguments help
                    key = (params.get('name'), json.dumps(params.get('arguments') or {}, sort_keys=True), str(exc))
                    repeats = STATE.setdefault('repeats', {})
                    repeats[key] = repeats.get(key, 0) + 1
                    text = str(exc)
                    if repeats[key] >= 2:
                        text += (f' — You sent exactly this call {repeats[key]} times and got this answer each time. Change the '
                                 'arguments as the message says, use another tool, or leave the item and go on.')
                    respond(message_id, {'content': [{'type': 'text', 'text': text}], 'isError': True})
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
