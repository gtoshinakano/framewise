"""ComfyUI checks for the Framewise review agent (stdlib only; ffmpeg on PATH for the vocal check).

The ComfyUI stack on the RTX 4060 Ti (``COMFY_URL``, default http://192.168.0.6:8189) runs the detectors the agent uses
to check what it is told, never to decide alone:

* ``detect_people``: SAM3.1 with a text prompt (default "person") and RT-DETR v4 (COCO person) on one frame;
* ``segment``: SAM3.1 person masks plus one box-prompt (and optional point-prompt) mask per target, for tight boxes
  (``box_refine.py`` turns the masks into boxes);
* ``faces``: MediaPipe face landmarker on a crop (is a face visible at all, how many);
* ``vocal_activity``: MelBand RoFormer separates the voices from music and effects, then the vocal level is measured
  every 50 ms (where somebody speaks);
* ``hear``: the agent's ears, Whisper large-v3-turbo (``models/whisper``, about 1.6 GB on the GPU, freed after each call)
  on the separated voices, one pass per transcript line in the spoken language, with phrase times.

Each workflow is a JSON file in ``workflows/`` (ComfyUI API format, ``{{name}}`` placeholders), so a new check is one more
file and one more function. Inputs are uploaded with ``/upload/image`` under one name per process and kind, so a run
leaves at most a few small files in ComfyUI's ``input/``.
"""
import json
import math
import os
import struct
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

URL = os.environ.get('COMFY_URL', 'http://192.168.0.6:8189').rstrip('/')
HERE = Path(__file__).resolve().parent
WORKFLOWS = HERE / 'workflows'
TIMEOUT = float(os.environ.get('COMFY_TIMEOUT', '300'))


class ComfyError(Exception):
    pass


def _request(path, data=None, headers=None, timeout=60):
    request = urllib.request.Request(URL + path, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise ComfyError(f'ComfyUI answered {exc.code} on {path}: {exc.read()[:400].decode("utf-8", "replace")}') from None
    except (urllib.error.URLError, OSError) as exc:
        raise ComfyError(f'ComfyUI at {URL} is not reachable ({exc}); is comfyui-cuda.service running?') from None


def upload(data, name, kind='image/jpeg'):
    """Upload bytes into ComfyUI's input folder under ``name`` (overwritten); returns the name a loader node takes."""
    boundary = '----framewise' + uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: {kind}\r\n\r\n').encode()
    body += data + f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{boundary}--\r\n'.encode()
    answer = json.loads(_request('/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={boundary}'}))
    return answer['name'] if not answer.get('subfolder') else f"{answer['subfolder']}/{answer['name']}"


def workflow(name, **values):
    """The workflow ``name`` with its ``{{placeholders}}`` filled (numbers stay numbers)."""
    graph = json.loads((WORKFLOWS / f'{name}.json').read_text())
    graph.pop('_about', None)

    def fill(value):
        if isinstance(value, str) and value.startswith('{{') and value.endswith('}}'):
            key = value[2:-2]
            if key not in values:
                raise ComfyError(f'workflow {name} needs {key}')
            return values[key]
        if isinstance(value, dict):
            return {key: fill(item) for key, item in value.items()}
        if isinstance(value, list):
            return [fill(item) for item in value]
        return value
    return fill(graph)


OOM_MARKERS = ('out of memory', 'outofmemory', 'allocation on device', 'cuda error: out of memory')
# Free VRAM a workflow needs on the RTX beside the aux worker's models (MB). Measured 2026-12-17: a hear (MelBand fp32 +
# Whisper large-v3-turbo fp16) took ComfyUI from 4.1 to 9.0 GB on a 15 s cut. Below it ComfyUI drops its cached models
# first (the hear had failed with "out of memory" while ComfyUI held 10.5 GB of cached models and the aux worker 5.2 GB).
NEEDS_MB = {'hear': 5500, 'vocals': 2500}


def vram_free_mb():
    try:
        device = json.loads(_request('/system_stats', timeout=10))['devices'][0]
        return int(device.get('vram_free', 0)) // 2 ** 20
    except (ComfyError, KeyError, IndexError, ValueError, TypeError):
        return None


def free_memory(wait=4.0):
    """Ask ComfyUI to unload every cached model and node output (``POST /free``). Its prompt worker does it at once when
    idle, else right after the running prompt; the models load again on their next use (a few seconds each)."""
    _request('/free', json.dumps({'unload_models': True, 'free_memory': True}).encode(), {'Content-Type': 'application/json'}, timeout=10)
    time.sleep(wait)
    return vram_free_mb()


def make_room(name):
    """Before a heavy workflow: free ComfyUI's cached models when the RTX has less room than the workflow needs."""
    needed = NEEDS_MB.get(name)
    if not needed:
        return None
    free = vram_free_mb()
    if free is not None and free < needed:
        return {'free_before_mb': free, 'free_after_mb': free_memory()}
    return None


def _out_of_memory(error):
    text = str(error).lower()
    return any(marker in text for marker in OOM_MARKERS)


def run(graph, timeout=TIMEOUT, *, retry_oom=True):
    """Queue a graph and wait for it; returns ``(outputs, seconds)``. Out of GPU memory, ComfyUI's cached models are
    freed and the graph runs once more; a second failure says so plainly (the RTX also holds the aux worker's models)."""
    try:
        return _run(graph, timeout)
    except ComfyError as exc:
        if not retry_oom or not _out_of_memory(exc):
            raise
    free = free_memory()
    try:
        return _run(graph, timeout)
    except ComfyError as exc:
        if not _out_of_memory(exc):
            raise
        raise ComfyError(f'The RTX 4060 Ti is out of memory even after ComfyUI unloaded its models ({free} MB free): the aux '
                         'worker or another ComfyUI user holds the rest. Do not retry now: go on with other work (framewise_listen '
                         'also re-hears a span, on OpenRouter) and try this cut again later.') from None


def _run(graph, timeout=TIMEOUT):
    started = time.time()
    queued = json.loads(_request('/prompt', json.dumps({'prompt': graph, 'client_id': 'framewise-review'}).encode(), {'Content-Type': 'application/json'}))
    if queued.get('node_errors'):
        raise ComfyError(f"ComfyUI refused the workflow: {json.dumps(queued['node_errors'])[:600]}")
    prompt_id = queued['prompt_id']
    while time.time() - started < timeout:
        history = json.loads(_request(f'/history/{prompt_id}'))
        if prompt_id in history:
            status = history[prompt_id].get('status') or {}
            if status.get('status_str') == 'error':
                errors = [message[1] for message in status.get('messages') or [] if message[0] == 'execution_error']
                detail = errors[-1] if errors else status
                raise ComfyError(f"ComfyUI failed: {json.dumps(detail)[:600]}")
            return history[prompt_id].get('outputs') or {}, round(time.time() - started, 1)
        time.sleep(0.4)
    raise ComfyError(f'ComfyUI did not finish within {timeout:.0f} s (prompt {prompt_id}); the GPU may be busy')


def _text(outputs, node):
    texts = (outputs.get(node) or {}).get('text') or []
    if not texts:
        return []
    try:
        value = json.loads(texts[0])
    except ValueError:
        return []
    while isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]  # one image: the batch list holds one list of boxes
    return value if isinstance(value, list) else []


def _xyxy(item, scale=1.0):
    x, y, width, height = (float(item.get(key, 0)) for key in ('x', 'y', 'width', 'height'))
    return [round(x * scale, 1), round(y * scale, 1), round((x + width) * scale, 1), round((y + height) * scale, 1)]


def iou(a, b):
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def inside(inner, outer):
    """Share of ``inner``'s area that lies inside ``outer``."""
    width, height = min(inner[2], outer[2]) - max(inner[0], outer[0]), min(inner[3], outer[3]) - max(inner[1], outer[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def image_size(jpeg):
    """``(width, height)`` of a baseline or progressive JPEG (SOF marker)."""
    index = 2
    while index < len(jpeg) - 9:
        if jpeg[index] != 0xFF:
            index += 1
            continue
        marker = jpeg[index + 1]
        length = struct.unpack('>H', jpeg[index + 2:index + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3):
            height, width = struct.unpack('>HH', jpeg[index + 5:index + 9])
            return width, height
        index += 2 + length
    raise ComfyError('Not a JPEG the checker can read')


def detect_people(jpeg, *, target_size=None, prompt='person', sam_threshold=0.4, detr_threshold=0.4):
    """People in one frame, in ``target_size`` pixels (the packet's ``image_size``) when given.

    Returns ``{sam: [{xyxy, score}], rtdetr: [{xyxy, score}], seconds}``; SAM3 follows the text prompt, RT-DETR only knows
    COCO people (it often misses drawn people seen from far away or from the back, SAM3 less so)."""
    width, height = image_size(jpeg)
    scale = (target_size[0] / width) if target_size else 1.0
    name = upload(jpeg, f'fwrev_{os.getpid()}_people.jpg')
    outputs, seconds = run(workflow('detect_people', image=name, prompt=str(prompt or 'person')[:200],
                                    sam_threshold=float(sam_threshold), detr_threshold=float(detr_threshold)))
    found = {}
    for key, node in (('sam', 'sam_boxes'), ('rtdetr', 'detr_boxes')):
        found[key] = sorted(({'xyxy': _xyxy(item, scale), 'score': round(float(item.get('score') or 0), 3)} for item in _text(outputs, node)
                             if isinstance(item, dict)), key=lambda item: -item['score'])
    return {**found, 'seconds': seconds, 'size': list(target_size) if target_size else [width, height]}


def compare(app_boxes, detected, *, match_iou=0.45):
    """Match the app's boxes (``[{name, xyxy}]``) with detections (``[{xyxy, score}]``): which app box is confirmed, which
    detection no app box covers (a person the app missed), which app box holds two detections (two people in one box)
    and which app box no detector sees (maybe not a person, or a fragment)."""
    matched, used = [], set()
    pairs = sorted(((iou(box['xyxy'], item['xyxy']), b, d) for b, box in enumerate(app_boxes) for d, item in enumerate(detected)), reverse=True)
    taken_boxes = set()
    for overlap, b, d in pairs:
        if overlap < match_iou or b in taken_boxes or d in used:
            continue
        taken_boxes.add(b)
        used.add(d)
        matched.append({'box': app_boxes[b]['name'], 'detection': detected[d]['xyxy'], 'iou': round(overlap, 2), 'score': detected[d]['score']})
    merged = []
    for b, box in enumerate(app_boxes):
        inner = [item for item in detected if inside(item['xyxy'], box['xyxy']) >= 0.8 and iou(item['xyxy'], box['xyxy']) < 0.7]
        if len(inner) >= 2:
            merged.append({'box': box['name'], 'people_inside': [item['xyxy'] for item in inner]})
    missing = [{'xyxy': item['xyxy'], 'score': item['score']} for d, item in enumerate(detected)
               if d not in used and not any(inside(item['xyxy'], box['xyxy']) >= 0.8 for box in app_boxes)]
    unseen = [box['name'] for b, box in enumerate(app_boxes) if b not in taken_boxes and not any(m['box'] == box['name'] for m in merged)]
    return {'matched': matched, 'two_people_in_one_box': merged, 'not_boxed': missing, 'no_detection': unseen}


def _mask(png):
    """A PNG mask (MaskToImage, 0/255) as a ``box_refine.Mask``; ffmpeg decodes it, so no imaging library is needed."""
    import box_refine
    width, height = _png_size(png)
    raw = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', 'pipe:0', '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1'],
                         input=png, capture_output=True, check=True, timeout=60).stdout
    return box_refine.Mask(raw, width, height)


def _png_size(png):
    if png[:8] != b'\x89PNG\r\n\x1a\n':
        raise ComfyError('ComfyUI sent a mask that is not a PNG')
    return struct.unpack('>II', png[16:24])


def segment(jpeg, boxes, *, prompt='person', threshold=0.3, positive=None, negative=None):
    """SAM3 masks of one frame, in the picture's own pixels, for tight boxes (``box_refine``).

    ``boxes``: ``[[x1, y1, x2, y2]]`` to segment one each with SAM's box prompt; ``positive``/``negative``: points
    ``[[x, y]]`` for one point-prompt mask. Returns ``{size, instances: [{xyxy, score, mask}], boxes: [Mask|None],
    point: Mask|None, seconds}``; ``instances`` are the person detector's (text ``prompt``), one mask per person."""
    width, height = image_size(jpeg)
    name = upload(jpeg, f'fwrev_{os.getpid()}_refine.jpg')
    graph = workflow('refine_boxes', image=name, prompt=str(prompt or 'person')[:200], threshold=float(threshold))
    for index, box in enumerate(boxes):
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(width, int(math.ceil(box[2]))), min(height, int(math.ceil(box[3])))
        graph[f'box_{index}_area'] = {'class_type': 'PrimitiveBoundingBox', 'inputs': {'x': x1, 'y': y1, 'width': max(1, x2 - x1), 'height': max(1, y2 - y1)}}
        graph[f'box_{index}'] = {'class_type': 'SAM3_Detect', 'inputs': {'model': ['sam', 0], 'image': ['img', 0], 'threshold': float(threshold),
                                                                         'refine_iterations': 2, 'individual_masks': True, 'bboxes': [f'box_{index}_area', 0]}}
        graph[f'box_{index}_image'] = {'class_type': 'MaskToImage', 'inputs': {'mask': [f'box_{index}', 0]}}
        graph[f'box_{index}_masks'] = {'class_type': 'PreviewImage', 'inputs': {'images': [f'box_{index}_image', 0]}}
    if positive:
        graph['points_positive'] = {'class_type': 'PrimitiveString', 'inputs': {'value': json.dumps([{'x': int(x), 'y': int(y)} for x, y in positive])}}
        inputs = {'model': ['sam', 0], 'image': ['img', 0], 'threshold': float(threshold), 'refine_iterations': 2, 'individual_masks': True,
                  'positive_coords': ['points_positive', 0]}
        if negative:
            graph['points_negative'] = {'class_type': 'PrimitiveString', 'inputs': {'value': json.dumps([{'x': int(x), 'y': int(y)} for x, y in negative])}}
            inputs['negative_coords'] = ['points_negative', 0]
        graph['points'] = {'class_type': 'SAM3_Detect', 'inputs': inputs}
        graph['points_image'] = {'class_type': 'MaskToImage', 'inputs': {'mask': ['points', 0]}}
        graph['points_masks'] = {'class_type': 'PreviewImage', 'inputs': {'images': ['points_image', 0]}}
    outputs, seconds = run(graph)

    def masks(node):
        return [_mask(_view(entry)) for entry in (outputs.get(node) or {}).get('images') or []]
    found = [item for item in _text(outputs, 'detect_boxes') if isinstance(item, dict)]
    instance_masks = masks('detect_masks')
    instances = [{'xyxy': _xyxy(item), 'score': round(float(item.get('score') or 0), 3), 'mask': mask}
                 for item, mask in zip(found, instance_masks)]  # the node keeps masks and boxes in one order
    per_box = []
    for index in range(len(boxes)):
        got = masks(f'box_{index}_masks')
        per_box.append(got[0] if got else None)
    point = masks('points_masks') if positive else []
    return {'size': [width, height], 'instances': instances, 'boxes': per_box, 'point': point[0] if point else None, 'seconds': seconds}


def overlay(jpeg, boxes, crop=None, scale_to=640):
    """The picture with outlined boxes (``[(xyxy, colour)]``, ffmpeg colour names), cropped to ``crop`` and scaled so its
    width is ``scale_to``: what a vision model checks a refined box on."""
    width, height = image_size(jpeg)
    filters = [f"drawbox=x={int(b[0])}:y={int(b[1])}:w={max(1, int(b[2] - b[0]))}:h={max(1, int(b[3] - b[1]))}:color={colour}:t={max(1, width // 400)}"
               for b, colour in boxes]
    if crop:
        x1, y1 = max(0, int(crop[0])), max(0, int(crop[1]))
        x2, y2 = min(width, int(crop[2])), min(height, int(crop[3]))
        filters.append(f'crop={max(2, x2 - x1)}:{max(2, y2 - y1)}:{x1}:{y1}')
    filters.append(f'scale={scale_to}:-2')
    return subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', 'pipe:0', '-vf', ','.join(filters), '-frames:v', '1',
                           '-f', 'image2pipe', '-c:v', 'mjpeg', '-q:v', '3', 'pipe:1'], input=jpeg, capture_output=True, check=True, timeout=60).stdout


def faces(jpeg, *, min_confidence=0.4):
    """Faces MediaPipe finds in a picture (a crop of one person): ``{faces: n, boxes: [...], seconds}``. Drawn faces in
    profile or from behind are often not found: no face is a hint (back view, too small), never proof."""
    name = upload(jpeg, f'fwrev_{os.getpid()}_face.jpg')
    outputs, seconds = run(workflow('face_check', image=name, min_confidence=float(min_confidence)))
    boxes = [_xyxy(item) for item in _text(outputs, 'face_boxes') if isinstance(item, dict)]
    width, height = image_size(jpeg)
    return {'faces': len(boxes), 'boxes': boxes, 'size': [width, height], 'seconds': seconds}


def _view(entry):
    query = urllib.parse.urlencode({'filename': entry['filename'], 'subfolder': entry.get('subfolder', ''), 'type': entry.get('type', 'output')})
    return _request(f'/view?{query}', timeout=120)


def vocal_activity(wav, *, offset=0.0, step=0.05, threshold_db=-38.0, min_seconds=0.15):
    """Where somebody speaks in a WAV span, after separating the voices: ``{segments: [[from, to]], speech_share, peak_db}``
    in the caller's seconds (``offset`` is added). Music and effects are removed first, so a loud score does not count."""
    name = upload(wav, f'fwrev_{os.getpid()}_voice.wav', 'audio/wav')
    prefix = f'framewise-review/{os.getpid()}-{uuid.uuid4().hex[:8]}'
    make_room('vocals')
    outputs, seconds = run(workflow('vocals', audio=name, prefix=prefix))
    entry = next((item for node in outputs.values() for item in node.get('audio') or []), None)
    if not entry:
        raise ComfyError('ComfyUI saved no vocal track')
    flac = _view(entry)
    pcm = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', 'pipe:0', '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1'],
                         input=flac, capture_output=True, check=True, timeout=120).stdout
    samples = struct.unpack(f'<{len(pcm) // 2}h', pcm[:len(pcm) // 2 * 2])
    window = max(1, int(16000 * step))
    levels = []
    for start in range(0, len(samples), window):
        chunk = samples[start:start + window]
        rms = math.sqrt(sum(value * value for value in chunk) / max(1, len(chunk))) / 32768.0
        levels.append(20 * math.log10(max(rms, 1e-6)))
    segments, current = [], None
    for index, level in enumerate(levels):
        moment = index * step
        if level >= threshold_db:
            current = [moment, moment + step] if current is None else [current[0], moment + step]
        elif current is not None:
            segments.append(current)
            current = None
    if current is not None:
        segments.append(current)
    merged = []
    for segment in segments:
        if merged and segment[0] - merged[-1][1] <= 0.2:
            merged[-1][1] = segment[1]
        else:
            merged.append(segment)
    merged = [[round(offset + a, 2), round(offset + b, 2)] for a, b in merged if b - a >= min_seconds]
    voiced = sum(b - a for a, b in merged)
    total = len(levels) * step
    return {'segments': merged, 'speech_share': round(voiced / total, 2) if total else 0.0,
            'peak_db': round(max(levels), 1) if levels else None, 'seconds': seconds}


WHISPER_LANGUAGES = ('English', 'Portuguese', 'Spanish', 'French', 'German', 'Korean', 'Chinese', 'Japanese', 'Italian', 'Russian', 'Arabic')


def hear(wav, turns, *, language='auto', pad=0.12):
    """The ears: Whisper large-v3-turbo on the voices of ``wav`` (music and effects removed first), one pass per turn
    ``[{start, end, speaker}]`` (seconds of the WAV) plus one over the whole span for speech no turn covers.

    Returns ``{lines: [{speaker, start, end, text, words: [{text, start, end}], found_by?}], whisper, seconds}``. For
    Japanese and Chinese the "words" are phrases. Whisper is told the language, so it transcribes and never translates;
    on silence or music it can invent a stock phrase (ご視聴ありがとうございました, "Thank you for watching"): a heard text
    with no voice under it is not speech."""
    if language not in WHISPER_LANGUAGES:
        language = 'auto'
    name = upload(wav, f'fwrev_{os.getpid()}_hear.wav', 'audio/wav')
    make_room('hear')
    outputs, seconds = run(workflow('hear', audio=name, turns=json.dumps({'turns': turns}), language=language, pad=float(pad)))
    texts = (outputs.get('out') or {}).get('text') or []
    if not texts:
        raise ComfyError('ComfyUI returned no transcription')
    result = json.loads(texts[0])
    return {'lines': result.get('lines') or [], 'whisper': result.get('whisper'), 'language': language, 'seconds': seconds}


def health():
    try:
        stats = json.loads(_request('/system_stats', timeout=5))
    except ComfyError as exc:
        return {'ok': False, 'error': str(exc)}
    devices = [{'name': item.get('name'), 'vram_free_mb': round((item.get('vram_free') or 0) / 2 ** 20)} for item in stats.get('devices') or []]
    return {'ok': True, 'url': URL, 'devices': devices}
