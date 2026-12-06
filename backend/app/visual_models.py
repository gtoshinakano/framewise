"""Which model runs each visual analysis role, and which models exist.

A *role* is one step that reads pictures: the first-frame description, the keyframe analysis (what changes
between the keyframes of a cut) and the character profile of a new character. Each role can run on any model that lists it in ``roles``.
The user picks one per role (``visual_model_settings``); every queued job snapshots the choice in
``payload.models`` so changing it never affects queued or running work, and a job without the key
(queued before the choice existed) runs on ``DEFAULTS``. A saved choice or snapshot that names a model that is no longer
registered (Qwen3.5-27B, removed 2026-11-21) falls back to the default through ``supports``/``for_job``.

To add a model: add its download to ``model_manifest.json`` (used by ``scripts/install-model.py``),
add a ``VisualModel`` here and mount its folder in the inference compose file. Nothing else names a model.
A model without roles is a *helper* (DWPose, the CPU pose model the keyframe analysis merges in): it is never
chosen, only installed, and its status tells the keyframe stage whether it can run the hybrid.

The Qwen3-VL-8B video model and its ``video_analysis`` role were removed on 2026-11-18 (keyframe analysis replaced
them); a saved choice or a job snapshot for that role is ignored.

**Qwen3.6-35B-A3B with its vision projector is the default of every role since 2026-11-18** (``qwen_experiment/``: the same first
frames took a median 6.7 s against 17.5 s on Qwen3.5-27B). It is the text model's own GGUF plus a projector, so it needs nothing
else on disk, and the same projector lets the chat model of Cut Assistance look at frames (``local_text_runtime``). **Inkling 2 Mini**
(added 2026-11-21) and **SenseNova Loop 9B** (added 2026-11-30) are the alternatives: they take the same roles, each with its own
llama.cpp build. The keyframe prompt was measured on Qwen3.5 and checked on Qwen3.6 only: re-run ``multiframe_experiment/`` before
trusting either one's quality.
Callers that are not a role (subtitle reading, the older character matcher) use ``general()``.

A model that is also a text engine (``VisualModel.variants``) is *resident* while that engine is selected in the text engine dialog:
the server that answers text and chat answers its pictures too. With another engine selected it runs on a private server.

The API container cannot see the model folders (they are mounted into the inference worker only), so
the worker publishes ``status()`` of every model to ``visual_model_state`` and the API reads that.
"""
import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from . import db, frame_model, local_text_runtime

ROLES = ('initial_frame', 'keyframe_analysis', 'character_profile')
ROLE_LABELS = {'initial_frame': 'First frame', 'keyframe_analysis': 'Keyframes (motion)', 'character_profile': 'Character profile'}
MANIFEST = json.loads((Path(__file__).with_name('model_manifest.json')).read_text())
PUBLISH_SECONDS = 30
STALE_SECONDS = 180


@dataclass(frozen=True)
class VisualModel:
    key: str
    label: str
    short_name: str  # written into text the model produces, e.g. the character profile's heading
    model_id: str
    revision: str
    runtime: str  # 'llama-server' (GGUF + projector) or 'onnx' (CPU helper files)
    roles: tuple
    files: dict  # file role -> (environment variable, default path inside the worker), or (folder variable, default folder, file name)
    server_args: tuple = ()
    manifest: str | None = None  # model_manifest.json entry the installer downloads
    note: str = ''
    external: str = ''  # how to install the files the manifest does not list (another installer owns them)
    # ``local_text_runtime`` variants whose model file this is. The model the text server keeps loaded answers visual stages itself
    # (``frame_model.model_server``): nothing is unloaded between text and pictures. That holds while the text engine selected in the
    # text engine dialog is one of ``variants`` (``resident``, set by ``resolve``); with another engine selected the model runs on a
    # private server for the stage, like any other model. Its files and identity are those of the variant (``variant()``).
    variants: tuple = ()
    projector_file: tuple = ()  # (manifest key, file name) of the projector whose checksum goes into a result's revision
    resident: bool = False

    def variant(self):
        """The text-server variant this model runs as: the selected engine when it is one of ``variants``, else the first installed one."""
        selected = local_text_runtime.selected_variant()
        if selected in self.variants:
            return selected
        return next((name for name in self.variants if local_text_runtime.variant_path(name).is_file()), self.variants[0])

    def path(self, name):
        if self.variants and name == 'model':
            return local_text_runtime.variant_path(self.variant())
        if self.variants and name == 'projector':
            return local_text_runtime.projector_path(self.variant())
        env, default, *file_name = self.files[name]
        found = Path(os.environ.get(env) or default)
        return found / file_name[0] if file_name else found

    def server_files(self):
        """(llama-server, model, projector) for ``frame_model.frame_server``."""
        if self.variants:
            return local_text_runtime.server_path(self.variant()), self.path('model'), self.path('projector')
        return local_text_runtime._configured(local_text_runtime.QWEN_SERVER), self.path('model'), self.path('projector')  # LFM3 runs on the Qwen runtime build

    def private_args(self):
        """Arguments of the private server of a model that is not resident (everything beyond the model, projector, slots and context)."""
        if self.variants:
            variant = self.variant()
            return tuple(a for a in local_text_runtime.server_flags(variant) if a != '--jinja') + tuple(local_text_runtime.variant_args(variant))
        return self.server_args


def _lfm3():
    entry = MANIFEST['lfm3-omni-2b']
    return VisualModel(
        key='lfm3-omni-2b', label='LFM3-Omni 2B · BF16', short_name='LFM3-Omni-2B',
        model_id='LiquidAI/LFM3-Omni-2B-GGUF:BF16', revision=entry['revision'], runtime='llama-server',
        roles=('initial_frame', 'character_profile'),  # describing changes between keyframes failed in the experiment (multiframe_experiment/FINDINGS.md)
        files={'model': ('LFM3_OMNI_MODEL_PATH', '/models/lfm3-omni-2b/LFM3-Omni-2B-BF16.gguf'),
               'projector': ('LFM3_OMNI_PROJECTOR_PATH', '/models/lfm3-omni-2b/mmproj-LFM3-Omni-2B-BF16.gguf')},
        server_args=('--reasoning', 'off'), manifest='lfm3-omni-2b',
        note='2.2B omni model: much faster, less detailed.')


def _identity(model, variant):
    """(model id, revision) saved with a result made by ``model`` running as the text-server ``variant``."""
    if not model.projector_file:
        info = local_text_runtime.VARIANTS[variant]
        return info['id'], info['revision']
    key, name = model.projector_file
    projector = next(item for item in MANIFEST[key]['files'] if item['name'] == name)
    info = local_text_runtime.VARIANTS[variant]
    return info['id'], f"{info['revision']}+mmproj-sha256:{projector['sha256'][:12]}"


def _label(model, variant):
    info = local_text_runtime.VARIANTS[variant]
    return f"{model.short_name} · {info['label'].split('·', 1)[-1].strip()} + vision"


def _qwen36():
    return VisualModel(
        key='qwen36-35b', label='Qwen3.6-35B-A3B', short_name='Qwen3.6 35B-A3B', model_id='', revision='', runtime='llama-server',
        roles=('initial_frame', 'keyframe_analysis', 'character_profile'), files={},
        variants=('mtp', 'standard'), projector_file=('qwen36-vision', 'mmproj-Qwen3.6-35B-A3B-BF16.gguf'),
        manifest='qwen36-vision', external='the text model comes from scripts/download-qwen36-mtp.sh or scripts/download-qwen36.sh',
        note='The text model of Cut Assistance (MTP by default) with its vision projector, kept loaded for text and pictures alike.')


def _inkling():
    return VisualModel(
        key='inkling2-mini', label='Inkling 2 Mini', short_name='Inkling 2 Mini', model_id='', revision='', runtime='llama-server',
        roles=('initial_frame', 'keyframe_analysis', 'character_profile'), files={},
        variants=('inkling',), projector_file=('inkling2-mini', 'mmproj-F16.gguf'), manifest='inkling2-mini',
        note='Thinking Machines Lab, 26B looped mixture of experts (3.4B active) with its vision projector. Needs its own newer llama.cpp. '
             'Resident (no model switch between text and pictures) while Inkling is also the text engine.')


def _sensenova():
    return VisualModel(
        key='sensenova-loop-9b', label='SenseNova Loop 9B', short_name='SenseNova Loop 9B', model_id='', revision='', runtime='llama-server',
        roles=('initial_frame', 'keyframe_analysis', 'character_profile'), files={},
        variants=('sensenova',), projector_file=('sensenova-loop-9b', 'mmproj-SenseNova-Loop-9B-F16.gguf'), manifest='sensenova-loop-9b',
        external='its llama.cpp build comes from scripts/build-llamacpp-sensenova.sh',
        note='SenseNova, dense 9B whose middle layers run twice, with its vision projector, in a community ROCmFPX 8-bit quant. Runs on '
             'its own build of the ROCmFPX llama.cpp fork; quality against Qwen 3.6 is not measured. Resident while SenseNova is also the '
             'text engine.')


def resolve(model):
    """The model as the worker runs it now: a model of the text server carries the identity of its variant and knows whether it is resident."""
    if not model.variants:
        return model
    variant = model.variant()
    model_id, revision = _identity(model, variant)
    return dataclasses.replace(model, model_id=model_id, revision=revision, label=_label(model, variant),
                               resident=local_text_runtime.selected_variant() in model.variants)


def _seed(model):
    """The registry copy of a text-server model carries its first variant's identity; ``resolve`` gives the one that is running."""
    if not model.variants:
        return model
    model_id, revision = _identity(model, model.variants[0])
    return dataclasses.replace(model, model_id=model_id, revision=revision, label=_label(model, model.variants[0]))


MODELS = {model.key: _seed(model) for model in (
    _qwen36(),
    VisualModel(key='qwen4-35b', label='Qwen4 35B A3B', short_name='Qwen4 35B A3B', model_id='', revision='', runtime='llama-server', roles=ROLES, files={}, variants=('qwen4',), note='Qwen4 with vision; quality has not yet been evaluated.'),
    _inkling(),
    _sensenova(),
    _lfm3(),
    VisualModel(key='dwpose', label='DWPose · ONNX (CPU)', short_name='DWPose', model_id='yzd-v/DWPose',
                revision=MANIFEST['dwpose']['revision'], runtime='onnx', roles=(),
                files={'detector': ('DWPOSE_DIR', '/models/dwpose', 'yolox_l.onnx'), 'pose': ('DWPOSE_DIR', '/models/dwpose', 'dw-ll_ucoco_384.onnx')},
                manifest='dwpose',
                note='Body keypoints on the CPU, merged into the keyframe analysis (arms, legs, position, walking). Without it the keyframe analysis runs on the vision model alone.'),
)}
DEFAULTS = {'initial_frame': 'qwen36-35b', 'keyframe_analysis': 'qwen36-35b', 'character_profile': 'qwen36-35b'}
GENERAL = 'qwen36-35b'  # for the callers that are not a role: subtitle reading and the older character matcher


def general():
    """The image model of everything that has no role of its own."""
    return resolve(MODELS[GENERAL])


def runs_resident(payload, roles):
    """Whether a job's snapshotted models for ``roles`` all run on the resident server (nothing to unload for them)."""
    return all(for_job(payload, role).resident for role in roles)


def supports(key, role):
    return key in MODELS and role in MODELS[key].roles


# -- files on disk (inference worker only) ---------------------------------------------------------

def status(key):
    """{'available', 'detail'} for one model as the worker sees its files."""
    model = MODELS[key]
    if key == 'qwen4-35b':
        return local_text_runtime.variant_status('qwen4')
    if model.runtime == 'onnx':
        server, files = None, [model.path(name) for name in model.files]
    else:
        server, *files = model.server_files()
    if all(path.is_file() for path in files):
        if server is None:
            return {'available': True, 'detail': 'Installed'}
        return {'available': server.is_file(), 'detail': 'Installed' if server.is_file() else 'llama-server runtime is missing'}
    entry = MANIFEST.get(model.manifest or '')
    if entry:
        sizes = {item['name']: item['size'] for item in entry['files']}
        # A file the manifest does not list belongs to another installer; it is never download progress.
        done = 0
        partial = False
        for path in files:
            if path.name not in sizes:
                continue
            if path.is_file():
                done += sizes[path.name]
            elif path.with_name(path.name + '.partial').is_file():
                partial = True
                done += path.with_name(path.name + '.partial').stat().st_size
        total = sum(sizes.values())
        if partial or 0 < done < total:
            return {'available': False, 'detail': f'Downloading {min(100.0, 100 * done / max(1, total)):.0f}%'}
        missing = [path.name for path in files if path.name not in sizes and not path.is_file()]
        if missing and done == total:  # everything this installer owns is here; what is left comes from another installer
            return {'available': False, 'detail': f"{', '.join(missing)} is missing" + (f' ({model.external})' if model.external else '')}
    return {'available': False, 'detail': 'Not installed'}


def require(key):
    """Raise the error a job shows when its model is missing."""
    info = status(key)
    if not info['available']:
        raise RuntimeError(f"{MODELS[key].label} is not available ({info['detail']})" +
                           (f'; install it with: python3 scripts/install-model.py {MODELS[key].manifest}' if MODELS[key].manifest else ''))


_published = 0.0


def publish(force=False):
    """Write every model's status for the API; at most every PUBLISH_SECONDS unless forced."""
    global _published
    now = time.time()
    if not force and now - _published < PUBLISH_SECONDS:
        return
    _published = now
    try:
        report = {}
        for key in MODELS:
            try:
                report[key] = status(key)
            except OSError as exc:
                report[key] = {'available': False, 'detail': f'Unreadable: {exc}'}
        with db.connect() as conn:
            conn.execute('UPDATE visual_model_state SET models_json=?,updated_at=? WHERE id=1', (json.dumps(report), now))
    except Exception:
        pass  # a locked database must not stop the worker loop


# -- the user's choice and job snapshots -----------------------------------------------------------

def selected(conn=None):
    """{role: model key} the user chose, with the defaults where nothing (or something unknown) is saved."""
    rows = (conn.execute('SELECT role,model FROM visual_model_settings').fetchall() if conn is not None
            else db.all_rows('SELECT role,model FROM visual_model_settings'))
    chosen = {row['role']: row['model'] for row in rows}
    return {role: chosen[role] if supports(chosen.get(role), role) else DEFAULTS[role] for role in ROLES}


def snapshot(conn, roles):
    """The ``payload.models`` a job carries for the roles it runs."""
    choice = selected(conn)
    return {role: choice[role] for role in roles}


def for_job(payload, role):
    """The model a job runs for ``role``: its snapshot, else the default (jobs queued before the choice existed)."""
    models = payload.get('models') if isinstance(payload, dict) else None
    key = models.get(role) if isinstance(models, dict) else None
    return resolve(MODELS[key if supports(key, role) else DEFAULTS[role]])


def reported():
    """The worker's last report: ({key: status}, seconds since it was written or None)."""
    row = db.one('SELECT models_json,updated_at FROM visual_model_state WHERE id=1')
    try:
        report = json.loads(row['models_json']) if row else {}
    except (TypeError, ValueError):
        report = {}
    age = time.time() - row['updated_at'] if row and row['updated_at'] else None
    return (report if isinstance(report, dict) else {}), age


def overview():
    """What the Visual engine dialog shows."""
    report, age = reported()
    stale = age is None or age > STALE_SECONDS
    models = []
    for key, model in MODELS.items():
        model = resolve(model)
        info = report.get(key) or {}
        models.append({'key': key, 'label': model.label, 'model_id': model.model_id, 'roles': list(model.roles), 'note': model.note,
                       'helper': not model.roles, 'install': f'python3 scripts/install-model.py {model.manifest}' if model.manifest else None,
                       'available': bool(info.get('available')), 'detail': info.get('detail') or 'The inference worker has not reported it'})
    return {'roles': [{'role': role, 'label': ROLE_LABELS[role], 'default': DEFAULTS[role]} for role in ROLES],
            'models': models, 'selected': selected(), 'worker_reported': not stale}
