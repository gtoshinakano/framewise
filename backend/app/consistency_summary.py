"""Build the detached summary's evidence without confusing audio with video."""
import functools
import json
import re

from . import pose_detail, prompt_context, unregistered

INTRO = '''You are an evidence reviewer for a pipeline that re-creates an anime episode shot by shot with AI. Each cut becomes one generated shot, made in three steps: (1) a still image of the opening frame, (2) the dialogue audio, (3) a video that animates the still.

Your task: for ONE cut, find the few points where the supplied evidence is unsure, contradicts itself or {doubt} in a way that would make the still, the audio or the motion come out wrong. You settle the body yourself: pose, gaze, body state and position are never questions; you correct them (SETTLING) or leave the evidence as it is. A person answers multiple-choice questions only about expressions and emotions, voices (who speaks each line, and whether it is lip-synced, an inner voice, off screen or narration), and the few other points you cannot settle. {looking} Every observation, detection, transcript line, speaker link and subtitle reading was produced by another system and may contain errors.'''
DOUBT = {False: 'does not fit the scene', True: 'is contradicted by the pictures'}
LOOKING = {False: 'You are not looking at the video or the audio. No pictures were supplied for this review, so judge from the text evidence alone.',
           True: 'You see pictures of the cut (described under PICTURES), not the video, and you do not hear the audio.'}

EVIDENCE = '''## EVIDENCE

- First frame: a large vision model's description of the opening still at full resolution: composition, setting, lighting, mood, props, and for each marked character the appearance, position, pose, expression, emotion, gaze and action, plus pose_detail: state (standing, sitting ...), torso and head facing (as a view of the camera with the image side it turns toward), eyes, looking_at (a character, the camera, off screen, an object or none) and check, a list of disagreements the app calculated inside that block. It is the best source for everything static at the start of the cut.
- Keyframes: the same large vision model looked at the cut's keyframes (frames picked where the picture changes, labelled F1, F2 ... with seconds from the first frame) and wrote each visible character's state at each keyframe; "changes" lists what changed between two consecutive keyframes, per character (walking, speaking and blinking when visible, then each changed part) plus other changes in the picture. A frame's body_measured and the body changes marked "keypoints" were measured from body keypoints (DWPose); the others ("vision model") were read from the images. The camera of each pair was measured from the background pixels and is not a guess. A change happened somewhere inside its pair: nothing between two keyframes was seen. It is the source for change over time.
- Performance beats: a text model's timed acting plan built from the first frame, the keyframes and the transcript timing (it never saw the words): beats that tile the cut with the camera, each visible character's body, face, gaze and mouth, and the beat's intent; and each transcript line's delivery: on_screen (lip-synced), off_screen, inner_voice (visible, mouth still) or narrative. Where the beats disagree with the keyframes, the keyframes win.
- End of cut: each character's state at the last keyframe, or "leaves the frame" in its changes. Cuts analysed before keyframes report it in their video analysis; older saved motion directions may also mark "in last frame: True" when a last-frame character box confirmed presence; that historical flag is positive evidence, while its absence proves nothing.
- app_checks: leads the app calculated (readings that have a character look into the camera, pose flags, state differences, transcript lines against visible speaking, deliveries against the mouth, beats older than the keyframes). They are leads, not verdicts: settle or ask about one only when the rules below say it matters.
- series: background (synopsis, scene notes, world and object notes) for context only. It is not evidence of what is visible in this cut.
- episode: the rest of the episode around this cut. neighbours are the previous and next cut (their own review's summary and what it found clear, or how their opening frame read each character's expression and emotion; for the previous cut also each character's state at its end). dialogue_around is the transcript just before and after this cut, with episode times. voices lists, for each voice label heard in this cut, how many lines of the whole episode are linked to each character and how many are unlinked; a label linked mostly to one character is probably that character here too. All of it tells what is plausible (a character who has just been scolded is unlikely to grin; an emotion rarely flips between two cuts without a cause). None of it shows what this cut looks like, and a neighbour's review is a model's reading, not a confirmation.
- Character names: every marked character was labelled in the user's detection workflow. In character_detections, label_source manual is the user's own label; other labels are recognition results. Names in the first frame and the keyframes come from those boxes; "unknown person N" in the keyframes is someone nobody named.
- Transcript segments contain supplied words, timestamps, speaker labels and optional character links. They do not by themselves establish visible speaking.
- Subtitles are burned-in captions that a model read from the whole episode, independent of any cut. The evidence lists only the lines whose time range overlaps this cut, with episode-relative times; a line with crosses_cut true starts before or ends after the cut. Every subtitle in the episode is in the one language given as subtitles.language, so a language difference between a subtitle and the transcript is expected and never a contradiction. If subtitles.extracted is false, subtitles were not extracted for this episode: treat them as unavailable, not as absent from the video. Subtitle lines are unverified reference text and may be a translation or paraphrase of speech.
- Cuts analysed before 2026-11-18 have no keyframes or beats; they carry a video analysis instead: a smaller video model's motion direction for the whole clip (summary, camera, per-character activity, travel, motion, gaze, objects, speaking, emotion and end, timestamped events; state_correction means the clip's first state differs from the still). It plays the keyframes' part and is weaker than them. Even older cuts carry a looser video analysis (overview and events per window) and a separate "Last frame" description, and their first frame may lack pose_detail. Review them the same way.'''

PICTURES = '''## PICTURES

The pictures follow the evidence, each introduced by "Picture <label>: <what it shows>".
- "First frame" and the keyframes "F1", "F2" ...: the frames the first-frame description and the keyframe analysis were written from, at the same moments ("Last frame" for a cut without keyframes).
- "Line <start>-<end>s": four frames spread evenly over one transcript line (episode times, like the transcript), in reading order with its seconds into the cut printed on each tile (like the keyframe times), cropped around the speaker when the speaker has a box. It shows whether that mouth moves during the line.
- "Reference: <name>": the character at another moment, cropped around their box: their usual face and build. Judge an expression against it, so a resting face is not read as an emotion.
- "Previous cut, last frame" and "Next cut, first frame": for continuity only.
A picture is what the other models looked at, so for what is visible at its moment (expression, eyes, mouth open or closed, pose, facing, gaze, who is in the picture) it outranks every description of it. It cannot show what happens between two pictures or what is heard: change over time still comes from the keyframes, timing from the transcript and the beats.

## LOOKING AT THE PICTURES

Fill visual_check before anything else, from the pictures:
- For each character visible in the first frame, and in every keyframe whose expression, eyes, mouth or head the evidence describes or changes, compare the stored reading (first-frame expression, emotion and pose_detail, the keyframe state, the beat's face, gaze and mouth) with the picture of that moment.
- Write what you see as visible cues first (brows, eyelids and eye shape, mouth shape and whether the teeth show, head tilt, tears, sweat, blush, shading over the eyes, hands), then the expression they add up to.
- Read anime faces from all their cues together, never from one feature. An open mouth is a smile only with raised cheeks or upward-curved eyes; raised brows with widened eyes and an open mouth are surprise or shock; lowered, drawn-together brows are anger, effort or worry depending on the mouth; closed, upward-curved eyes are a smile; shading over the eyes with a flat mouth is tension. A character's resting face, as their reference shows it, is not an emotion.
- Pose and gaze: compare the body state, which way the torso and the head face, and where the eyes look with pose_detail and the keyframe states. A difference that matters becomes a settled entry (SETTLING), never a question.
- Mouths and voices: in a line strip, a mouth whose shape changes between tiles is speaking; the same shape in all four is not. on_screen needs the speaker in the picture with a moving mouth, inner_voice the speaker in the picture with a still mouth, off_screen a speaker who is not in the picture, narrative a face too small or too far for lip sync. A face turned away or hidden cannot be lip-synced. A moving mouth that belongs to someone else than the line's speaker is a speaker lead.
- verdict is agrees, contradicts or unclear (too small, blurred, hidden or turned away). Up to 12 checks, contradictions first. Never check colours, outfits or small accessories.'''

RULES = '''## RULES

- Never reproduce subtitle text, OCR readings, or other on-screen text in the output.
- Emotion comes from the visual evidence and from the meaning of the spoken words. No acoustic analysis was made: do not describe vocal tone or delivery as observed.
- Do not invent actions, dialogue, timestamps, character identities, or other missing details.
- Treat user-confirmed corrections as authoritative workflow constraints.
- Do not treat repeated model predictions or previous model summaries as independent confirmation.'''

MATTERS = '''## WHAT MATTERS, IN THIS ORDER

1. Expression and emotion: each character's emotion at the first frame and wherever the keyframes or the beats change it (EMOTION QUESTIONS). It has to fit the meaning of the words spoken in and around the cut and what the neighbouring cuts show. A reading that does not fit (a broad smile while the character is being scolded, joy right after a shock in the previous cut with nothing in between){fit}.
2. Voices: who speaks each turn and how it is delivered. Who: the transcript's character link, the voice label's links across the episode, and the one visible character whose mouth moves. A turn with an unlinked speaker label while exactly one visible character's mouth moves is a likely link. A turn whose speaker is a named character with no box in this cut, while an unknown or unmarked person's mouth moves, probably means that person is that character and is missing a box. How: each turn's delivery in the beats against the mouth its character shows{mouth}. on_screen with a mouth that never moves (it is probably an inner voice or narration, or the keyframes missed the mouth), or inner_voice with a moving mouth, is a lead. A turn whose speaker is not in frame is an off-screen voice and not a problem. For older cuts, the video analysis' speaking value plays this part.
3. The opening still: each character's state, which way the torso and head face, where the eyes look and at whom or what{seen}, position in the frame, who is in the picture at all, and an object a character holds or uses. Pose, gaze, state and position are settled (SETTLING); who is in the picture and a held object can be questions.
4. The motion: the states and changes the keyframes report, gaze shifts, travel, objects handled, the end state, and whether the beats follow the keyframes (a beat that has a character walk where no keyframe pair shows it, or a character who leaves the frame and is still acting in a later beat, is a real problem). Settle it like the still. A character who is absent from the historical end-of-cut confirmation is not thereby gone.'''
MATTERS_TEXT = {'seen': '', 'fit': ' is a reason to offer the fitting reading as an option', 'mouth': ' at the keyframes'}
MATTERS_SEEN = {'seen': ' as the pictures show them', 'fit': ' is a reason to look at that picture again and to offer the fitting reading as an option', 'mouth': ' in its line strip and at the keyframes'}

SETTLING = '''## SETTLING POSE, GAZE, STATE AND POSITION

Pose (body state, torso and head facing at the start), gaze, state (what the body does during the clip) and position are never questions for the person. For each of them:
- When a stored reading (first frame, keyframes, beats) is wrong in a way that changes the still or the motion, and something below settles it, write one settled entry: the stored reading, the corrected reading and what settled it. The corrected reading is a complete statement in the evidence's words that could be pasted into the production brief as a fact.
- What settles it, strongest first: keypoints (body_measured in the keyframe states and changes marked "keypoints" were measured from body keypoints: for the body state, such as standing, sitting, crouching, lying or walking, and for which arm or leg does what, they outrank every description{over_pictures}); {by_picture}the gaze rule below.
- When nothing settles it, the source rule stands (the first frame decides the start, the keyframes decide what changes afterwards) and you write nothing: no settled entry and no question.
- Never settle which side (left or right) an arm, a leg or a hand is on from a picture alone: pictures are easily read mirrored. Only keypoints settle a side.
- At most 4 settled entries, the ones that change the still first. A difference listed under NOT A QUESTION is not settled either: leave it.

## THE GAZE RULE

''' + pose_detail.GAZE_RULE + ''' A point-of-view shot shows itself: the camera moves like a person's head (handheld sway, following someone's attention), or a speaker addresses the character whose view we share and that character is never shown. When a stored reading (pose_detail looking_at or eye direction, the keyframe states, the beats' gaze) says a character looks at the camera, at the viewer, into the lens or straight out of the picture, and the cut is not such a shot, it is wrong: settle it (basis gaze_rule) as looking just past the camera at the most likely target, which is the character they speak with or listen to (the transcript, dialogue_around and the neighbouring cuts tell who), else something off screen on the side the eyes point to, else nothing in particular. In a point-of-view shot it is the other way round: eyes aimed straight out of the picture look into the camera, and a reading that says otherwise is settled. Never ask about it.'''
SETTLING_TEXT = {'over_pictures': '', 'by_picture': ''}
SETTLING_SEEN = {'over_pictures': ' and your reading of a picture',
                 'by_picture': 'the picture of that moment (for which way the torso and the head face, where the eyes look, what the hands hold and who is in the picture; it outranks the descriptions, but not keypoints); '}

EMOTION = '''## EMOTION QUESTIONS

Expressions and emotions are the person's decision, because every description of a face comes from a vision model{emotion_source}.
- Ask about the emotion at the opening still of each named character who speaks in the cut or, when no visible character speaks, of the largest visible character: at most two characters, the speakers first. Ask even when the evidence agrees with itself{agree}.
- Ask also where the keyframes or the beats change a character's emotion during the cut and the change matters to the acting. At most three emotion questions in all.
- Skip a face that cannot be read: turned away, hidden, cut off or too small{unclear}. Skip a person the evidence calls unknown or Unregistered.
- Options: 3 or 4 readings a person can tell apart, each naming the visible cues and the emotion they add up to (brows, eyes, mouth, then the feeling and its strength): the reading the evidence supports, a milder one, a stronger one, and a different emotion that the words or the neighbouring cuts make plausible. recommended is the one the evidence supports. topic is emotion.'''
EMOTION_TEXT = {'emotion_source': ' and you only have its words', 'agree': '', 'unclear': ''}
EMOTION_SEEN = {'emotion_source': '. Your own reading of a picture is the same kind of reading, so a picture that agrees confirms nothing', 'agree': ' and when the pictures agree with it',
                'unclear': ' (your visual check of it says unclear)'}

NOT_A_QUESTION = '''## NOT A QUESTION

- Pose, gaze, body state and position: settle them or leave them (SETTLING).
- Colour shades or tones of hair, eyes or clothes, small accessories, and any difference of wording or of detail between two sources.
- Angles that differ by less than a quarter turn, or a gaze that differs by one sector.
- A state or gaze that the keyframes show changing after the first frame. The first frame decides how the cut starts, the keyframes (for older cuts, the video analysis) decide what changes afterwards, so a difference between them is movement, not a contradiction. For older cuts, state_correction means the still caught a mid-motion pose and read it as static: the video's activity is the character's state during the clip, decided by this rule.
- A transcript line from someone who is not in frame; characters who speak while stationary; a change dated to its pair of keyframes rather than to an exact second; a delivery that differs from the app's suggestion when the keyframes support it.{pictures}
- Anything that would not change the generated picture, motion or lip sync. When in doubt, leave it out. Apart from the emotion questions, an empty questions list is the right answer for a cut whose evidence agrees.'''
NOT_A_QUESTION_SEEN = '\n- A reading the pictures confirm (except an emotion: EMOTION QUESTIONS), and a difference no picture can settle (too small, blurred, hidden).'

QUESTIONS = '''## QUESTIONS

- Ask at most 5, most important first: expression and emotion, then voices, then anything else you cannot settle. Merge points about the same decision. Fewer is better, but never leave out an emotion question EMOTION QUESTIONS asks for.
- One decision per question, written as one sentence that names the character. Give 2 to 4 options. Each option is a complete statement that could be pasted into the production brief as a fact, in the same words the evidence uses, and each option is something the evidence supports or at least allows. Never offer "unknown", "other" or "not sure": the person can always type their own answer.{seen}
- recommended is the id of the option the evidence favours (the source rule above decides ties), or null when it is really open. why is one short sentence naming the sources that disagree (first frame, keyframes, performance beats, video analysis, transcript, app check, episode{why}).
- topic is one of: emotion, speaking, identity (who a person is, who is in the picture), camera, objects, other. Never pose, gaze, state or position: those are settled entries. character is the exact name, or an empty string when the question is about the whole shot.'''
QUESTIONS_SEEN = {'seen': ' A contradiction you saw in a picture about an emotion, a voice or who is in the picture is a question: one option states what the picture shows, in the evidence\'s words, and is the recommended one; another states the stored reading. One about pose, gaze, state or position is a settled entry instead.', 'why': ', and the picture label such as F3 or the line strip'}

OUTPUT = '''## OUTPUT FIELDS

Return exactly one JSON object with these fields:
{check}
**summary:** What the cut shows, in at most three sentences: who is on screen and where, what happens (motion and camera), and who speaks. Use the character names.

**clear:** What can be used for generation as it is. Three short parts in this order: "Still:" (the opening image, with each character's expression and emotion), "Motion:" (camera, each character's state, travel, gaze, objects, emotion change and end state, beat by beat when the beats hold), "Speech:" (each turn's speaker, whether they are on screen and its delivery). Use the character names, and the corrected reading wherever you settled one.

**confusing:** Only material contradictions or evidence gaps that would change the still, the audio or the motion, naming the sources, claims and timestamps. If none exist, return "None identified."

**settled:** The entries described under SETTLING, [] when nothing needs correcting. Each is {{"topic": "pose|gaze|state|position", "character": "...", "stored": "the stored reading, in a few words", "corrected": "the corrected reading, a complete statement", "basis": "{bases}", "why": "one short sentence naming the sources{why}"}}.

**questions:** The array described above, [] when nothing needs a decision. Each question is {{"id": "q1", "topic": "...", "character": "...", "question": "...", "options": [{{"id": "a", "text": "..."}}, {{"id": "b", "text": "..."}}], "recommended": "a", "why": "..."}}.

Before returning, check that every question concerns a genuine disagreement or gap that affects generation, or is an emotion question EMOTION QUESTIONS asks for; that no question is about pose, gaze, state or position; that no option merely restates another; and that the JSON is syntactically valid.

Return JSON only. No Markdown, explanations, or additional fields.'''
OUTPUT_CHECK = '''
**visual_check:** Written first. The checks described under LOOKING AT THE PICTURES, [] when no picture shows a face, pose or mouth the evidence describes. Each is {"character": "...", "picture": "<picture label>", "source": "first_frame|keyframes|beats|transcript", "claim": "the stored reading, in a few words", "seen": "the visible cues, then what they add up to", "verdict": "agrees|contradicts|unclear"}.
'''


def system(vision=False):
    """The reviewer's instructions; ``vision`` adds the pictures and the visual checks."""
    words = MATTERS_SEEN if vision else MATTERS_TEXT
    parts = [INTRO.format(doubt=DOUBT[vision], looking=LOOKING[vision]), EVIDENCE]
    if vision:
        parts.append(PICTURES)
    seen = QUESTIONS_SEEN if vision else {'seen': '', 'why': ''}
    parts += [RULES, MATTERS.format(**words), SETTLING.format(**(SETTLING_SEEN if vision else SETTLING_TEXT)), EMOTION.format(**(EMOTION_SEEN if vision else EMOTION_TEXT)),
              NOT_A_QUESTION.format(pictures=NOT_A_QUESTION_SEEN if vision else ''), QUESTIONS.format(**seen),
              OUTPUT.format(check=OUTPUT_CHECK if vision else '', bases='|'.join(bases(vision)), why=seen['why'])]
    return '\n\n'.join(parts)


FIELDS = ['summary', 'clear', 'confusing', 'settled', 'questions']
CHECK_FIELDS = ['visual_check', *FIELDS]
LEGACY_FIELDS = ['summary', 'clear', 'confusing', 'human_review', 'recommended_checks']
TOPICS = ('pose', 'gaze', 'state', 'speaking', 'emotion', 'position', 'identity', 'camera', 'objects', 'other')
# The reviewer settles these itself (the user's rule, 2026-11-24): they are stored as answered questions, never asked.
SETTLED_TOPICS = ('pose', 'gaze', 'state', 'position')
ASKED_TOPICS = tuple(topic for topic in TOPICS if topic not in SETTLED_TOPICS)
MAX_QUESTIONS = 5
MAX_SETTLED = 4
BASES = ('keypoints', 'picture', 'gaze_rule')  # what the reviewer may settle an entry with, strongest first
# 'rule': the app's own delivery rule (EP5_FIXES C2), never offered to the model
SETTLED_BY = {'keypoints': 'the measured keypoints', 'picture': 'the pictures', 'gaze_rule': 'the gaze rule', 'rule': 'the delivery rule'}
FACING = 60  # |head yaw| at most this: the face is turned toward the camera


def bases(vision=False):
    """What may settle an entry: a review without pictures has only the keypoints and the gaze rule."""
    return BASES if vision else tuple(basis for basis in BASES if basis != 'picture')


SYSTEM = system(False)
MAX_CHECKS = 12
CHECK_SOURCES = ('first_frame', 'keyframes', 'beats', 'transcript')
VERDICTS = ('contradicts', 'unclear', 'agrees')  # the stored order
CHECKED_PICTURES = ('first', 'keyframe', 'line')  # pictures of the cut itself, which a visual check may name
MAX_OPTIONS = 4
OPTION_IDS = 'abcd'
_TOPIC_ALIASES = {'facing': 'pose', 'orientation': 'pose', 'head': 'pose', 'torso': 'pose', 'posture': 'state', 'activity': 'state', 'action': 'state', 'look': 'gaze', 'eyes': 'gaze',
                  'speech': 'speaking', 'dialogue': 'speaking', 'voice': 'speaking', 'expression': 'emotion', 'face': 'emotion', 'prop': 'objects', 'object': 'objects',
                  'character': 'identity', 'who': 'identity', 'framing': 'camera', 'location': 'position', 'placement': 'position'}


def question_format(labels=None):
    """``response_format`` (a llama.cpp grammar) for the consistency summary: three strings, at most four settled
    corrections and at most five questions for the person.

    With picture ``labels`` the answer starts with ``visual_check``, so the model writes what it sees before it
    summarizes or asks; each check names one of those pictures.
    """
    string = {'type': 'string'}
    option = {'type': 'object', 'additionalProperties': False, 'required': ['id', 'text'], 'properties': {'id': {'enum': list(OPTION_IDS)}, 'text': string}}
    question = {'type': 'object', 'additionalProperties': False, 'required': ['id', 'topic', 'character', 'question', 'options', 'recommended', 'why'],
                'properties': {'id': string, 'topic': {'enum': list(ASKED_TOPICS)}, 'character': string, 'question': string,
                               'options': {'type': 'array', 'items': option, 'minItems': 2, 'maxItems': MAX_OPTIONS},
                               'recommended': {'type': ['string', 'null'], 'enum': [*OPTION_IDS, None]}, 'why': string}}
    settled = {'type': 'object', 'additionalProperties': False, 'required': ['topic', 'character', 'stored', 'corrected', 'basis', 'why'],
               'properties': {'topic': {'enum': list(SETTLED_TOPICS)}, 'character': string, 'stored': string, 'corrected': string,
                              'basis': {'enum': list(bases(bool(labels)))}, 'why': string}}
    properties = {'summary': string, 'clear': string, 'confusing': string, 'settled': {'type': 'array', 'items': settled, 'maxItems': MAX_SETTLED},
                  'questions': {'type': 'array', 'items': question, 'maxItems': MAX_QUESTIONS}}
    required = FIELDS
    if labels:
        check = {'type': 'object', 'additionalProperties': False, 'required': ['character', 'picture', 'source', 'claim', 'seen', 'verdict'],
                 'properties': {'character': string, 'picture': {'enum': list(labels)}, 'source': {'enum': list(CHECK_SOURCES)}, 'claim': string, 'seen': string,
                                'verdict': {'enum': list(VERDICTS)}}}
        properties, required = {'visual_check': {'type': 'array', 'items': check, 'maxItems': MAX_CHECKS}, **properties}, CHECK_FIELDS
    schema = {'type': 'object', 'additionalProperties': False, 'required': required, 'properties': properties}
    return {'type': 'json_schema', 'json_schema': {'name': 'consistency_summary', 'strict': True, 'schema': schema}}


def _clean(value, limit):
    return ' '.join(value.split())[:limit] if isinstance(value, str) else ''


def normalize_questions(items, topics=TOPICS):
    """The model's questions as stored: at most five, each with two to four distinct options and ids that follow the order.

    Never raises for a malformed entry; it is dropped (a question with fewer than two usable options cannot be answered
    by choosing). ``recommended`` may be an option id, its position or its text, and becomes an id or None. A question
    whose topic is not in ``topics`` is dropped too (the reviewer settles pose, gaze, state and position itself).
    """
    found = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or len(found) >= MAX_QUESTIONS:
            continue
        topic = _clean(item.get('topic'), 30).lower()
        topic = topic if topic in TOPICS else _TOPIC_ALIASES.get(topic, 'other')
        if topic not in topics:
            continue
        text = _clean(item.get('question'), 300)
        raw = item.get('options') if isinstance(item.get('options'), list) else []
        options, originals = [], []
        for index, option in enumerate(raw):
            label = _clean(option.get('text') or option.get('label') or option.get('option') if isinstance(option, dict) else option, 240)
            if not label or label.casefold() in (existing['text'].casefold() for existing in options) or len(options) >= MAX_OPTIONS:
                continue
            options.append({'id': OPTION_IDS[len(options)], 'text': label})
            originals.append((index, option.get('id') if isinstance(option, dict) else None, label))
        if not text or len(options) < 2:
            continue
        wanted = item.get('recommended')
        recommended = None
        for new, (index, old_id, label) in zip(options, originals):
            if wanted is not None and (wanted == old_id or wanted == index or (isinstance(wanted, str) and (wanted.strip().casefold() == label.casefold() or wanted.strip().lower() == new['id']))):
                recommended = new['id']
                break
        found.append({'id': f'q{len(found) + 1}', 'topic': topic, 'character': _clean(item.get('character'), 80), 'question': text, 'options': options,
                      'recommended': recommended, 'why': _clean(item.get('why'), 240)})
    return found


def normalize_settled(items, allowed=BASES, first=1):
    """The reviewer's own corrections as stored: answered questions (``settled``: what settled it), numbered from ``first``.

    Each becomes a question whose recommended option ``a`` is the corrected reading and ``b`` the stored one, so the app
    writes it into the saved answers like any agent answer (``review_decisions.apply_settled``) and the person sees it,
    and can change it, among the questions. An entry that corrects nothing, or names no character, is dropped.
    """
    found, covered = [], set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or len(found) >= MAX_SETTLED:
            continue
        topic, basis = _clean(item.get('topic'), 30).lower(), _clean(item.get('basis'), 30).lower()
        topic = topic if topic in TOPICS else _TOPIC_ALIASES.get(topic, '')
        character, stored, corrected = _clean(item.get('character'), 80), _clean(item.get('stored'), 240), _clean(item.get('corrected'), 240)
        if (topic not in SETTLED_TOPICS or basis not in allowed or not character or not corrected or corrected.casefold() == stored.casefold()
                or (topic, character.casefold()) in covered):  # one answer line per topic and character
            continue
        covered.add((topic, character.casefold()))
        options = [{'id': 'a', 'text': corrected}, *([{'id': 'b', 'text': stored}] if stored else [])]
        if len(options) < 2:
            continue
        found.append({'id': f'q{first + len(found)}', 'topic': topic, 'character': character,
                      'question': f"{topic.capitalize()} of {character}, settled by {SETTLED_BY[basis]}.", 'options': options, 'recommended': 'a',
                      'why': _clean(item.get('why'), 240), 'settled': basis})
    return found


def normalize_checks(items, labels):
    """The visual checks as stored: each names an offered picture and a known verdict, contradictions first, at most twelve."""
    known = {label.casefold(): label for label in labels or []}
    found = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        picture = known.get(_clean(item.get('picture'), 80).casefold())
        verdict = _clean(item.get('verdict'), 20).lower()
        claim, seen = _clean(item.get('claim'), 300), _clean(item.get('seen'), 400)
        if not picture or verdict not in VERDICTS or not (claim or seen):
            continue
        source = _clean(item.get('source'), 20).lower()
        found.append({'character': _clean(item.get('character'), 80), 'picture': picture, 'source': source if source in CHECK_SOURCES else 'first_frame',
                      'claim': claim, 'seen': seen, 'verdict': verdict})
    found.sort(key=lambda item: VERDICTS.index(item['verdict']))
    return found[:MAX_CHECKS]


def validate(output, labels=None):
    """The parsed answer as stored. A ValueError goes back to the model with its answer.

    With picture ``labels`` (the review looked at pictures) the result keeps ``visual_check``; without, it has none.
    """
    summary = _clean(output.get('summary'), 4000)
    if not summary:
        raise ValueError('summary must be a non-empty string')
    if not isinstance(output.get('questions'), list):
        raise ValueError('questions must be an array of questions (use [] when nothing needs a decision)')
    questions = normalize_questions(output['questions'], ASKED_TOPICS)
    questions += normalize_settled(output.get('settled'), bases(bool(labels)), len(questions) + 1)
    stored = {'summary': summary, 'clear': _clean(output.get('clear'), 6000), 'confusing': _clean(output.get('confusing'), 6000) or 'None identified.',
              'questions': questions}
    if labels:
        if not isinstance(output.get('visual_check'), list):
            raise ValueError('visual_check must be an array of checks (use [] when no picture shows what the evidence describes)')
        stored = {'visual_check': normalize_checks(output['visual_check'], labels), **stored}
    return stored


def _as_text(value, indent=0):
    if isinstance(value, dict):
        return '\n'.join('  ' * indent + str(key).replace('_', ' ') + ': ' + (_as_text(child, indent + 1).lstrip() if not isinstance(child, (dict, list)) else '\n' + _as_text(child, indent + 1)) for key, child in value.items())
    if isinstance(value, list):
        return '\n'.join('  ' * indent + '- ' + (_as_text(child, indent + 1).lstrip() if not isinstance(child, (dict, list)) else '\n' + _as_text(child, indent + 1)) for child in value) or '  ' * indent + '(none)'
    return str(value) if value is not None else 'unknown'


def subtitle_evidence(subtitles):
    """Subtitle lines overlapping the cut, in the form the reviewer is told about."""
    subtitles = subtitles if isinstance(subtitles, dict) else {}
    lines = [{key: line.get(key) for key in ('start_time', 'end_time', 'text', 'confidence', 'crosses_cut')}
             for line in subtitles.get('lines') or [] if isinstance(line, dict)]
    return {'extracted': bool(subtitles.get('extracted')), 'language': subtitles.get('language'), 'lines': lines}


def _without_ids(frame):
    """A frame description with the characters named only: database ids mean nothing to a reviewer."""
    if not isinstance(frame, dict) or not isinstance(frame.get('visible_characters'), list):
        return frame
    return {**frame, 'visible_characters': [{key: value for key, value in person.items() if key != 'character_context_id'} if isinstance(person, dict) else person
                                            for person in frame['visible_characters']]}


def app_checks(result_map, segments):
    """Leads the app calculates from the evidence, so the reviewer does not have to find them: ``[{kind, ...}]``.

    Pose flags come from the first-frame geometry checks; a state difference is the video disagreeing with
    what the still read (already decided by the source rule); a transcript line is set against the visible
    speaking of its character (from the keyframes, else the video analysis); a beat line's delivery is set
    against the mouth the keyframes show. Nothing here is a verdict.
    """
    frame = (result_map.get('initial_frame') or {}).get('content')
    checks = camera_gaze(frame, (result_map.get('keyframe_analysis') or {}).get('content'),
                         (result_map.get('performance_beats') or {}).get('content') if prompt_context.beats_current(result_map) else None)
    source = prompt_context.motion_source(result_map)
    video = source['content'] if source else None
    for person in (frame.get('visible_characters') if isinstance(frame, dict) else None) or []:
        pose = person.get('pose_detail') if isinstance(person, dict) else None
        for flag in (pose.get('flags') if isinstance(pose, dict) else None) or []:
            if isinstance(flag, dict) and flag.get('code') == 'camera_gaze':
                continue  # the camera_gaze lead below already names it
            if isinstance(flag, dict) and flag.get('text'):
                checks.append({'kind': 'pose_' + str(flag.get('code')), 'detail': flag['text']})
    beats = (result_map.get('performance_beats') or {}).get('content')
    if 'keyframe_analysis' in result_map and not prompt_context.beats_current(result_map):
        checks.append({'kind': 'beats_stale', 'detail': 'the performance beats are missing or were written from an older keyframe analysis'})
    elif isinstance(beats, dict):
        for line in beats.get('speech') or []:
            checks.extend(delivery_checks(line, video))
        for item in beats.get('checks') or []:
            if isinstance(item, dict) and item.get('kind') in ('mouth_without_line', 'lip_sync_without_mouth', 'on_screen_speaker_not_seen'):
                checks.append({key: value for key, value in item.items() if key in ('kind', 'beat', 'line', 'character', 'speaker')})
    if not prompt_context.is_direction(video):
        return checks[:8]
    people = [person for person in video['direction'].get('characters') or [] if isinstance(person, dict)]
    for person in people:
        fix = person.get('state_correction')
        if isinstance(fix, dict):
            checks.append({'kind': 'state_differs', 'character': person.get('character'), 'first_frame': fix.get('first_frame'), 'video': fix.get('clip'),
                           'rule': 'the video decides the state during the clip; not a question'})
    speaking = {person.get('character'): person.get('speaking') for person in people if person.get('character')}
    speaking_yes = [name for name, value in speaking.items() if value == 'yes']
    reported = set()
    for segment in prompt_context.slim_transcript(segments):
        who, at = segment.get('character_name'), f"{segment['start_time']:.1f}-{segment['end_time']:.1f}s"
        if who and speaking.get(who) == 'no' and ('quiet', who) not in reported:
            reported.add(('quiet', who))
            checks.append({'kind': 'line_without_visible_speaking', 'character': who, 'at': at})
        elif not who and len(speaking_yes) == 1 and ('unlinked', at) not in reported:
            reported.add(('unlinked', at))
            checks.append({'kind': 'unlinked_speaker_may_be', 'character': speaking_yes[0], 'at': at})
    return checks[:8]


_AT_CAMERA = re.compile(r'\b(?:at|into|toward|towards|to)\s+(?:the\s+)?(?:camera|viewer|lens|audience)\b|\bdirectly\s+out\s+of\s+the\s+(?:screen|picture|frame)\b', re.I)
CAMERA_GAZE_RULE = 'the gaze rule: unless this is a point-of-view shot, settle it as looking just past the camera at the likely target; never a question'


def camera_gaze(frame, keyframes=None, beats=None):
    """Leads for every stored reading that has a character look into the camera (the gaze rule decides them)."""
    found, seen = [], set()

    def lead(name, where, said):
        if name and (name, where) not in seen and len(found) < 4:
            seen.add((name, where))
            found.append({'kind': 'camera_gaze', 'character': name, 'where': where, 'reading': said[:160], 'rule': CAMERA_GAZE_RULE})
    for person in (frame.get('visible_characters') if isinstance(frame, dict) else None) or []:
        if not isinstance(person, dict):
            continue
        pose = person.get('pose_detail') if isinstance(person.get('pose_detail'), dict) else {}
        gaze = person.get('gaze') if isinstance(person.get('gaze'), str) else ''
        if pose.get('gaze_target') == 'camera' or _AT_CAMERA.search(gaze):
            lead(person.get('character'), 'first frame', gaze or 'looking at the camera')
    for item in (keyframes.get('frames') if isinstance(keyframes, dict) else None) or []:
        for person in (item.get('characters') if isinstance(item, dict) else None) or []:
            state = person.get('state') if isinstance(person, dict) and isinstance(person.get('state'), str) else ''
            if _AT_CAMERA.search(state):
                lead(person.get('name'), f"keyframe {item.get('label')}", state)
    for beat in (beats.get('beats') if isinstance(beats, dict) else None) or []:
        for person in (beat.get('characters') if isinstance(beat, dict) else None) or []:
            gaze = person.get('gaze') if isinstance(person, dict) and isinstance(person.get('gaze'), str) else ''
            if _AT_CAMERA.search(gaze):
                lead(person.get('character'), 'beats', gaze)
    return found


def delivery_checks(line, motion):
    """A beat line whose delivery disagrees with the mouth its speaker shows at the keyframes."""
    if not isinstance(line, dict) or not prompt_context.is_direction(motion):
        return []
    speaking = {person.get('character'): person.get('speaking') for person in motion['direction'].get('characters') or [] if isinstance(person, dict)}
    mouth = speaking.get(line.get('speaker'))
    if (line.get('delivery') == 'on_screen' and mouth == 'no') or (line.get('delivery') == 'inner_voice' and mouth == 'yes'):
        return [{'kind': 'delivery_against_mouth', 'character': line.get('speaker'), 'line_at': f"{line.get('start', 0):.1f}-{line.get('end', 0):.1f}s",
                 'delivery': line.get('delivery'), 'mouth_moves': mouth}]
    return []


def _names_in(result):
    """The character names of a first-frame or keyframe result."""
    content = (result or {}).get('content') if isinstance(result, dict) else None
    if not isinstance(content, dict):
        return set()
    people = [*(content.get('visible_characters') or []), *(content.get('roster') or [])]
    return {_text_name(person) for person in people if isinstance(person, dict) and _text_name(person)}


def _text_name(person):
    value = person.get('character') or person.get('name')
    return value.strip() if isinstance(value, str) else ''


def build_input(results, transcripts, context_items, subtitles=None, series=None, episode=None):
    result_map = {item['type']: item for item in results}
    parts = []
    video = (result_map.get('video_analysis') or {}).get('content')
    keyframes = result_map.get('keyframe_analysis')
    if keyframes and keyframes.get('content') is not None:
        # Current analyses: the opening still, what changes between the keyframes, and the beats built from them.
        first = result_map.get('initial_frame')
        beats = result_map.get('performance_beats')
        parts.append('First frame:\n' + (_as_text(_without_ids(prompt_context.frame_view(first['content']))) if first and first.get('content') is not None else 'Unavailable.'))
        parts.append('Keyframes:\n' + _as_text(prompt_context.keyframe_view(keyframes['content'], 'review')))
        parts.append('Performance beats:\n' + (_as_text(prompt_context.beats_view(beats['content'])) if prompt_context.beats_current(result_map) else 'Not written yet.'))
    elif prompt_context.is_direction(video):
        # Current analyses: the opening still and one motion direction for the cut. A last-frame
        # description left over from an older analysis is not evidence about this run.
        first = result_map.get('initial_frame')
        parts.append('First frame:\n' + (_as_text(_without_ids(prompt_context.frame_view(first['content']))) if first and first.get('content') is not None else 'Unavailable.'))
        parts.append('Video analysis:\n' + _as_text(prompt_context.video_view(video)))
    else:
        for kind, label in (('initial_frame', 'Initial frame'), ('video_analysis', 'Video analysis'), ('last_frame', 'Last frame')):
            result = result_map.get(kind)
            parts.append(label + ':\n' + (_as_text(result['content']) if result and result.get('content') is not None else 'Unavailable.'))
    names = {item['id']: item['title'] for item in context_items if item.get('kind') == 'character'}
    named = [{**segment, 'character_name': segment.get('character_name') or names.get(segment.get('character_context_id'))} for segment in transcripts]
    turns = [prompt_context.transcript_line(segment) for segment in prompt_context.slim_transcript(named)]
    evidence = {'visual_evidence_text': '\n\n'.join(parts),
                'transcript_text': '\n'.join(turns) if turns else 'No transcript segments available.',
                'subtitles': subtitle_evidence(subtitles)}
    checks = app_checks(result_map, named)
    if checks:
        evidence['app_checks'] = checks
    cards = sorted({segment.get('character_name') for segment in named if unregistered.is_card(segment.get('character_name') or '')}
                   | {name for name in (_names_in(result_map.get('initial_frame')) | _names_in(keyframes)) if unregistered.is_card(name)})
    if cards:
        evidence['unregistered_people'] = {'names': cards, 'rule': unregistered.RULE + ' Never ask who an Unregistered person really is or whether they need a record.'}
    if series:
        evidence['series'] = series
    if episode:
        evidence['episode'] = episode
    return evidence


CONFIRMED_BY = {'manual': 'the person', 'agent': 'an agent'}
GENERIC_IDENTITY = re.compile(r'someone else|another person|unknown|nobody|no one|unregistered|background|stranger|a (?:boy|girl|man|woman|person|student)', re.I)


def identity_evidence(context):
    """EP5_FIXES C3: who the first-frame boxes are and who confirmed it, and the project's cast, so an identity question
    is about a real doubt and names only real characters."""
    confirmed = []
    for box in ((context.get('character_detections') or {}).get('detections') or []):
        name = box.get('character_name')
        if name and box.get('position') == 'first' and not unregistered.is_card(name):
            confirmed.append({'name': name, 'confirmed_by': CONFIRMED_BY.get(box.get('label_source'), 'recognition only (unconfirmed)')})
    cast = sorted({item['title'] for item in context.get('context_items') or [] if item.get('kind') == 'character'
                   and not unregistered.is_card(item.get('title') or '')})
    if not confirmed and not cast:
        return None
    return {'first_frame': confirmed, 'cast': cast,
            'rule': ('A name confirmed by the person or an agent is who that box is: never ask who they are. An identity question '
                     'offers only names from cast (or "someone else").')}


def ground_identity(questions, identity):
    """Drop identity questions about a box the person confirmed, and options that name nobody in the project."""
    if not identity:
        return questions
    cast = [name.casefold() for name in identity.get('cast') or []]
    sure = {item['name'].casefold() for item in identity.get('first_frame') or [] if item.get('confirmed_by') == 'the person'}
    out = []
    for question in questions:
        if question.get('topic') != 'identity' or question.get('settled'):
            out.append(question)
            continue
        if str(question.get('character') or '').casefold() in sure:
            continue
        options = [option for option in question.get('options') or []
                   if any(name in option['text'].casefold() for name in cast) or GENERIC_IDENTITY.search(option['text'])]
        if len(options) < 2:
            continue
        ids = {option['id'] for option in options}
        renamed = [{'id': OPTION_IDS[index], 'text': option['text']} for index, option in enumerate(options)]
        old = {option['id']: OPTION_IDS[index] for index, option in enumerate(options)}
        out.append({**question, 'options': renamed, 'recommended': old.get(question.get('recommended')) if question.get('recommended') in ids else None})
    return [{**question, 'id': f'q{index}'} for index, question in enumerate(out, 1)]


def generate(config, evidence, progress=None, cancel_check=None, usage_out=None, pictures=None):
    """``(output, model)``. ``pictures`` are ``(picture, jpeg bytes)`` pairs (``consistency_evidence.render``); with them the
    reviewer gets the picture instructions and writes ``visual_check``. Without a picture of the cut itself (only
    references or neighbours could be cut) nothing is attached."""
    from .inference_worker import chat_json
    labels = [picture['label'] for picture, _ in pictures or [] if picture['kind'] in CHECKED_PICTURES]
    images = [(f"{picture['label']}: {picture['caption']}", data) for picture, data in pictures or []] if labels else []
    result, model = chat_json(config['openrouter_model'], system(bool(images)), json.dumps(evidence, ensure_ascii=False), CHECK_FIELDS if images else FIELDS, progress=progress,
                              cancel_check=cancel_check, provider=config.get('text_provider', 'openrouter'), thinking=config.get('local_thinking', False), usage_out=usage_out,
                              validator=functools.partial(validate, labels=labels or None), response_format=question_format(labels or None), images=images or None)
    if isinstance(result, dict) and isinstance(result.get('questions'), list):
        result['questions'] = ground_identity(result['questions'], evidence.get('identity'))
    return result, model


def delivery_rule(conn, cut_id, questions):
    """EP5_FIXES C2: a speaker who is in the picture with the face toward the camera (first-frame head yaw within
    ``FACING`` degrees) and whose voice is on the voice track over each of their lines speaks on screen, lip-synced: a
    settled answer (basis ``rule``), and the review's speaking questions about them are dropped. Only a hidden face, a
    silent track or a speaker outside the picture is left to the questions. Returns the new list of questions."""
    from . import line_padding, line_reading
    beats = conn.execute("""SELECT content FROM analysis_results WHERE cut_id=? AND superseded_by IS NULL AND stale_reason IS NULL
        AND json_extract(settings_json,'$.structured_type')='performance_beats' ORDER BY rowid DESC LIMIT 1""", (cut_id,)).fetchone()
    first = conn.execute("""SELECT content FROM analysis_results WHERE cut_id=? AND superseded_by IS NULL
        AND json_extract(settings_json,'$.structured_type')='initial_frame' ORDER BY rowid DESC LIMIT 1""", (cut_id,)).fetchone()
    cut = conn.execute('SELECT episode_id,start_time FROM cuts WHERE id=?', (cut_id,)).fetchone()
    if not beats or not first or not cut:
        return questions
    try:
        speech = (json.loads(beats['content']) or {}).get('speech') or []
        people = (json.loads(first['content']) or {}).get('visible_characters') or []
    except (TypeError, ValueError):
        return questions
    yaw = {}
    for person in people:
        pose = person.get('pose_detail') if isinstance(person, dict) and isinstance(person.get('pose_detail'), dict) else {}
        if person.get('character') and isinstance(pose.get('head_yaw'), (int, float)):
            yaw[person['character']] = pose['head_yaw']
    track = line_padding.track_for(conn, cut['episode_id'])
    by_speaker = {}
    for line in speech:
        if isinstance(line, dict) and line.get('speaker'):
            by_speaker.setdefault(line['speaker'], []).append(line)
    settled = []
    for name, lines in by_speaker.items():
        if name not in yaw or abs(yaw[name]) > FACING or track is None:
            continue
        voiced = True
        for line in lines:
            start, end = cut['start_time'] + float(line.get('start') or 0), cut['start_time'] + float(line.get('end') or 0)
            level = line_padding.envelope(track, start, end) if end > start else []
            if not len(level) or float(max(level)) <= line_reading.MISSED_DB:
                voiced = False
                break
        if not voiced:
            continue
        stored = sorted({line.get('delivery') for line in lines if line.get('delivery')})
        settled.append((name, stored))
    if not settled:
        return questions
    names = {name.casefold() for name, _ in settled}
    kept = [q for q in questions if not (isinstance(q, dict) and q.get('topic') == 'speaking' and str(q.get('character') or '').casefold() in names
                                         and not q.get('settled'))]
    for name, stored in settled:
        other = next((item for item in stored if item != 'on_screen'), None)
        options = [{'id': 'a', 'text': 'on screen, lip-synced'},
                   {'id': 'b', 'text': (other or 'off screen').replace('_', ' ')}]
        kept.append({'id': f'q{len(kept) + 1}', 'topic': 'speaking', 'character': name,
                     'question': f'Speaking of {name}, settled by {SETTLED_BY["rule"]}.', 'options': options, 'recommended': 'a',
                     'why': 'in the picture facing the camera, and the voice is on the voice track over each line', 'settled': 'rule'})
    return kept

