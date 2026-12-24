"""What the user tells the autopilot once per project (docs/autopilot/HARNESS.md, decision D14).

The profile is small on purpose and every field is optional; the defaults are the harness's decisions:

- ``modes``: per kind of decision, ``apply`` (the agent applies it and logs it), ``ask`` (it opens an escalation
  with its proposal) or ``off`` (it leaves that work alone).
- ``claude``: whether Claude may be asked as the second reviewer, and how many items one run may send it.
- ``topics``: per consistency-question topic (``consistency_summary.TOPICS``), a standing rule written by the user and
  what to do when the evidence does not settle a question: follow the evidence, take the recommended option, or ask.
- ``characters``: per character, whether it always matters (box it even as a fragment), is background (never box
  it), or is decided by the relevance rule (the default, left out of the stored profile).
- ``look_alikes``: pairs of characters the agent must never tell apart on its own.
- ``narrators``: characters who narrate this project (a voice over the picture): a line of theirs is never "absent from
  the scene" (EP5_FIXES B2).
- ``topics.<topic>.accept_recommended``: the review's recommended option is saved as the answer in the review's own
  transaction instead of asking (EP5_FIXES D1; on for ``emotion`` by default since 2026-12-24, which replaces D35's
  "emotions are always asked"), unless it contradicts the beats or the dialogue.
- ``notes``: anything else the agent should know when it decides for this project.

Jobs that use it snapshot it in their payload, like ``visual_models.snapshot``; a run stores it in ``agent_runs.policy_json``.
"""
import json

from . import consistency_summary

VERSION = 1
MODES = ('apply', 'ask', 'off')
# The kinds of decision the autopilot makes, in the order of an episode's flow (HARNESS.md section 7).
DECISIONS = {
    'failed_runs': 'Fix failed runs whose cause has a rule (retry, queue the missing step first)',
    'missed_cuts': 'Split cuts the hard-cut detection missed',
    'line_splits': 'Split lines that run across a hard cut, at a pause',
    'voices': 'Assign unknown voices to characters',
    'box_names': 'Box and name the characters that matter',
    'target_frames': 'Settle flagged target frames',
    'review_answers': 'Answer the consistency review questions ("Your answers")',
    'cut_summaries': 'Write the Cut summary once the answers are saved',
    'stale_reruns': 'Re-run stale results (visual analysis, beats, consistency; the Cut summary only when it is on)',
}
# Off unless the user turns them on (D27): both build on the consistency review, which the person's fixes after the
# analysis phase usually make stale, so running them during that phase wastes GPU time. For these two, ``ask`` acts as off.
OFF_BY_DEFAULT = ('review_answers', 'cut_summaries')
# Never asked (HARNESS.md D37): the missed-cut checker splits only what it is sure of and the line splitter applies or
# leaves each line, so these two are Apply or Off; a stored or sent "ask" reads as apply.
NEVER_ASK = ('missed_cuts', 'line_splits')
TOPICS = consistency_summary.TOPICS
ACCEPT_BY_DEFAULT = ('emotion',)  # EP5_FIXES D1: Ep 5 kept the recommended opening emotion 209 times of 266
WHEN_UNSURE = ('evidence', 'recommended', 'ask')
RELEVANCE = ('auto', 'always', 'background')
MAX_RULE = 600
MAX_NOTES = 4000
MAX_CLAUDE_ITEMS = 500
DEFAULT_CLAUDE_ITEMS = 40


def defaults():
    return {
        'version': VERSION,
        'modes': {key: 'off' if key in OFF_BY_DEFAULT else 'apply' for key in DECISIONS},
        'claude': {'enabled': True, 'max_items_per_run': DEFAULT_CLAUDE_ITEMS},
        'topics': {topic: {'rule': '', 'when_unsure': 'evidence', 'accept_recommended': topic in ACCEPT_BY_DEFAULT} for topic in TOPICS},
        'characters': {},
        'look_alikes': [],
        'narrators': [],
        'notes': '',
    }


class ProfileError(ValueError):
    pass


def _text(value, limit, name):
    text = str(value or '').strip()
    if len(text) > limit:
        raise ProfileError(f'{name} is longer than {limit} characters')
    return text


def normalize(raw, character_ids):
    """A complete, valid profile from what the client sent. Unknown keys are dropped; bad values are errors."""
    raw = raw if isinstance(raw, dict) else {}
    profile = defaults()
    for key, mode in (raw.get('modes') or {}).items():
        if key in DECISIONS:
            if mode not in MODES:
                raise ProfileError(f'{DECISIONS[key]}: choose one of {", ".join(MODES)}')
            profile['modes'][key] = 'apply' if mode == 'ask' and key in NEVER_ASK else mode
    claude = raw.get('claude') or {}
    if 'enabled' in claude:
        profile['claude']['enabled'] = bool(claude['enabled'])
    if 'max_items_per_run' in claude:
        try:
            items = int(claude['max_items_per_run'])
        except (TypeError, ValueError):
            raise ProfileError('Claude items per run must be a whole number') from None
        if not 0 <= items <= MAX_CLAUDE_ITEMS:
            raise ProfileError(f'Claude items per run must be between 0 and {MAX_CLAUDE_ITEMS}')
        profile['claude']['max_items_per_run'] = items
    for topic, entry in (raw.get('topics') or {}).items():
        if topic not in TOPICS or not isinstance(entry, dict):
            continue
        when = entry.get('when_unsure', 'evidence')
        if when not in WHEN_UNSURE:
            raise ProfileError(f'{topic}: "when unsure" must be one of {", ".join(WHEN_UNSURE)}')
        accept = entry.get('accept_recommended', topic in ACCEPT_BY_DEFAULT)
        profile['topics'][topic] = {'rule': _text(entry.get('rule'), MAX_RULE, f'The {topic} rule'), 'when_unsure': when,
                                    'accept_recommended': bool(accept)}
    known = set(character_ids)
    for character_id, entry in (raw.get('characters') or {}).items():
        relevance = (entry or {}).get('relevance', 'auto') if isinstance(entry, dict) else entry
        if relevance not in RELEVANCE:
            raise ProfileError('Character relevance must be auto, always or background')
        if character_id in known and relevance != 'auto':
            profile['characters'][character_id] = {'relevance': relevance}
    pairs = set()
    for pair in raw.get('look_alikes') or []:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ProfileError('A look-alike pair names exactly two characters')
        first, second = (str(item) for item in pair)
        if first == second:
            raise ProfileError('A look-alike pair needs two different characters')
        if first in known and second in known:
            pairs.add(tuple(sorted((first, second))))
    profile['look_alikes'] = [list(pair) for pair in sorted(pairs)]
    narrators = raw.get('narrators') or []
    if not isinstance(narrators, (list, tuple)):
        raise ProfileError('Narrators are a list of characters')
    profile['narrators'] = sorted({str(item) for item in narrators if str(item) in known})
    profile['notes'] = _text(raw.get('notes'), MAX_NOTES, 'Notes')
    return profile


def profile_for(conn, episode_id, run_id=None, kind=None):
    """The whole profile that applies: the run's snapshot when there is a run (and it knows ``kind``), else the project's.

    Raises KeyError for an unknown run and ValueError for a run of another episode."""
    profile = None
    if run_id:
        row = conn.execute('SELECT policy_json,episode_id FROM agent_runs WHERE id=?', (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        if row['episode_id'] != episode_id:
            raise ValueError('The agent run belongs to another episode')
        profile = json.loads(row['policy_json'] or '{}') or None
    if not profile or (kind and kind not in (profile.get('modes') or {})):
        project = conn.execute('SELECT project_id FROM episodes WHERE id=?', (episode_id,)).fetchone()
        profile, _ = load(conn, project['project_id'])
    return profile


def policy(conn, episode_id, kind, run_id=None):
    """``{mode, claude}`` for one decision kind: from the run's profile snapshot when there is a run, else the project's profile.

    Raises KeyError for an unknown run and ValueError for a run of another episode."""
    profile = profile_for(conn, episode_id, run_id, kind)
    claude = profile.get('claude') or {}
    return {'mode': profile['modes'][kind], 'claude': bool(claude.get('enabled', True))}


def character_ids(conn, project_id):
    # Unregistered cards are many minor people: they have no relevance of their own.
    return [row[0] for row in conn.execute("SELECT id FROM context_items WHERE project_id=? AND kind='character' AND COALESCE(unregistered,0)=0", (project_id,))]


def load(conn, project_id):
    """The project's profile, completed with defaults; characters that no longer exist are dropped."""
    row = conn.execute('SELECT profile_json,updated_at FROM autopilot_profiles WHERE project_id=?', (project_id,)).fetchone()
    stored = json.loads(row['profile_json']) if row else {}
    profile = normalize(stored, character_ids(conn, project_id))
    return profile, (row['updated_at'] if row else None)


def save(conn, project_id, raw):
    profile = normalize(raw, character_ids(conn, project_id))
    conn.execute("""INSERT INTO autopilot_profiles(project_id,profile_json) VALUES (?,?)
        ON CONFLICT(project_id) DO UPDATE SET profile_json=excluded.profile_json,updated_at=CURRENT_TIMESTAMP""",
                 (project_id, json.dumps(profile, ensure_ascii=False, sort_keys=True)))
    return profile


def answers_and_summaries_off(conn):
    """One-time change (D27): stored profiles held the old defaults saved from the dialog, which had review answers on."""
    for row in conn.execute('SELECT project_id,profile_json FROM autopilot_profiles').fetchall():
        try:
            profile = json.loads(row['profile_json'] or '{}')
        except (TypeError, ValueError):
            continue
        modes = profile.setdefault('modes', {})
        for key in OFF_BY_DEFAULT:
            modes[key] = 'off'
        conn.execute('UPDATE autopilot_profiles SET profile_json=?,updated_at=CURRENT_TIMESTAMP WHERE project_id=?',
                     (json.dumps(profile, ensure_ascii=False, sort_keys=True), row['project_id']))


def _answered(answers, question):
    """The option ids of ``question`` whose text appears in the saved answers (the format of ``consistencyView.setAnswer``)."""
    text = answers.casefold()
    return [option.get('id') for option in question.get('options') or [] if str(option.get('text') or '').strip() and str(option['text']).strip().casefold() in text]


def topic_stats(conn, project_id):
    """Per topic, from the current consistency reviews of the project: questions asked, answered, and answered with the recommended option."""
    stats = {topic: {'asked': 0, 'answered': 0, 'recommended': 0} for topic in TOPICS}
    rows = conn.execute("""SELECT r.content,b.content AS answers FROM analysis_results r
        JOIN cuts c ON c.id=r.cut_id JOIN episodes e ON e.id=c.episode_id
        LEFT JOIN cut_brief_instructions b ON b.cut_id=r.cut_id
        WHERE e.project_id=? AND r.title='Consistency summary' AND r.superseded_by IS NULL AND c.active=1""", (project_id,)).fetchall()
    for row in rows:
        try:
            content = json.loads(row['content'])
        except (TypeError, ValueError):
            continue
        for question in (content.get('questions') if isinstance(content, dict) else None) or []:
            topic = question.get('topic') if question.get('topic') in stats else 'other'
            entry = stats[topic]
            entry['asked'] += 1
            picked = _answered(row['answers'] or '', question)
            if picked:
                entry['answered'] += 1
                entry['recommended'] += question.get('recommended') in picked
    return stats
