# Review agent (OMP, OpenRouter, ComfyUI)

The review agent does the checks a person did by eye: character boxes (name the people who matter, remove secondary
people and duplicates, split two people in one box, fix Target frames), speakers of the transcript lines, the
consistency review's questions, and queueing the app's steps. It works in two ways:

- **For the person** (default, `chat.sh`, since 2026-12-15): the person names an episode and asks things in their own
  words; the agent checks any cuts of the episode, queues one step on exactly the cuts that need it, does the manual work
  on the cuts it is asked about, and never replaces the person's own work without asking. See *Working with the person*.
- **Block mode** (`run-block.sh`): one **block** of cuts at a time, in a fixed phase order, until the block is ready to
  become a sequence.

It runs in OMP. Since 2026-12-14 (afternoon) no
OpenRouter credit is spent by default: the deciding model is the global omp's default model (since 2026-12-14 evening
the profile has exactly the global omp's providers and models; today `qwen4-chopper`, LuceQwen4 on chopper's Magnitude
proxy) and `framewise_look`/`framewise_compare` ask the Magnitude proxy on chopper (`:8087`, the model it has loaded). The first live runs below used `upstage/solar-mini-4-5` and
`qwen/qwen4-35b-a3b` on OpenRouter; both still work (see *Providers*).

Built 2026-12-14. Parts:

| Part | Where | Runs in |
|---|---|---|
| Blocks, readiness, per-cut packets, sheets, undoable actions | `backend/app/review_agent.py` | API (`video-analyzer`) |
| Episode-wide cut table, filters, pending-for-a-goal, step queueing for chosen cuts | `backend/app/review_agent_cuts.py` | API |
| HTTP routes | `backend/app/review_agent_api.py` | API |
| MCP server (24 tools, stdlib, stdio) | `scripts/review-agent/framewise_review_mcp.py` | the OMP host |
| Tight boxes from SAM3 masks (stdlib) | `scripts/review-agent/box_refine.py` | the OMP host |
| ComfyUI checks + workflows | `scripts/review-agent/comfy_tools.py`, `workflows/*.json` | ComfyUI on the RTX 4060 Ti |
| OMP profile template, instructions | `scripts/review-agent/omp/` (`config.yml`, `mcp.json`, `REVIEWER.md`) | `~/.omp/profiles/framewise-review/` |
| Install, talk to it, run one block | `scripts/review-agent/setup-profile.sh`, `chat.sh`, `run-block.sh` | host |

## Run it

```sh
scripts/review-agent/chat.sh                                # interactive: "work on Episode 3 of Seishun Buta Yarou", then ask
scripts/review-agent/chat.sh "Work on SBY episode 3"        # the same, with a first message
scripts/review-agent/run-block.sh <episode id> 12 30        # block mode, headless; transcript in scripts/review-agent/runs/
```

Both run `setup-profile.sh` first (it refreshes the profile from the global omp).

Environment: `FW_AGENT_MODEL` (default the global omp's `modelRoles.default`), `FW_MAX_TIME` (45m), `FW_THINKING` (off);
the MCP server's `FRAMEWISE_URL`, `COMFY_URL` and `FW_LOOK_*` are set in `omp/mcp.json`.

### Providers

| Role | Default | Change it |
|---|---|---|
| Deciding model (OMP) | the global omp's default model (`omp config get modelRoles`) | choose it in the global omp (`/model`), or for the agent only `FW_AGENT_MODEL=qwen4-lan/local:qwen4-35b-a3b-mtp run-block.sh …` or a `modelRoles` entry in `omp/config.yml` (an `openrouter/…` model takes `OPENROUTER_API_KEY` from env or `.env`) |
| Looks and compares (MCP) | Magnitude proxy `FW_LOOK_URL=http://127.0.0.1:8087/v1`, key `FW_LOOK_KEY_FILE=~/.config/llama-server/api-key`, `FW_LOOK_MODEL` empty | remove `FW_LOOK_URL` from `omp/mcp.json` (OpenRouter, `FW_LOOK_MODEL` default `qwen/qwen4-35b-a3b`) |
| `framewise_listen` (API) | `text_generation_settings.openrouter_audio_model`, default the free `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | Text engine dialog; the key is the API container's. Magnitude has no audio input |

An OMP profile has its own directory and does **not** read `~/.omp/agent/models.yml` or the global settings;
`setup-profile.sh` links `models.yml` into `~/.omp/profiles/framewise-review/agent/` and writes the profile's
`config.yml` from the global model settings (`omp config list --scope global`: `modelRoles`, `modelPresets`, `modelTags`,
`enabledModels`, `disabledProviders`, `modelProviderOrder`, `retry.fallbackChains`) with `omp/config.yml` on top, so
providers, keys and the model choice live in one place (`omp --profile framewise-review models ls` lists what
`omp models ls` does). Stored logins (`omp login`) stay per profile; the global omp has none. The MCP server records
`FW_AGENT_MODEL` (exported by `run-block.sh`), else the profile's default role. Looks on Magnitude send no model id on purpose: only one model fits on the
R9700 and Magnitude swaps on demand (a cold swap took ~2 min), so a look always uses what Framewise's jobs have loaded;
locally it sends `chat_template_kwargs.enable_thinking: false` (Magnitude refuses `reasoning_effort` beside it). Measured
warm: 0.3–0.5 s per look. The looks share Magnitude's 4 slots with Framewise's own jobs.
Every MCP tool call is logged to `scripts/review-agent/runs/calls-*.jsonl` (args, seconds, the answer cut short).

Pick blocks with `GET /api/episodes/{id}/review-agent/blocks?status=true` or the `framewise_blocks` tool. Never run it
on cuts of a sequence: the API refuses them, and `plan_blocks` gives each sequence its own block.

## Why a vision tool

`upstage/solar-mini-4-5` is **text only** on OpenRouter (an image request answers 404 "No endpoints found that support
image input"). The agent therefore never receives a picture: `framewise_look` sends a sheet or a frame (zoomed on a
box when asked) with the question to `FW_LOOK_MODEL` and returns its words (measured 2026-12-14: about 1.5 s and
$0.0001 per look on `qwen/qwen4-35b-a3b`, which counted the two people of a merged box correctly where
`google/gemma-4-26b-a4b-it` got the hair colours wrong). A model that can see could get the sheets directly later
(the routes already serve them).

## Working with the person (2026-12-15)

Block mode made the agent walk a fixed phase order over consecutive cuts; asked anything else it had to bend the block
workflow to reach it (queue whole ranges, re-run steps that were done), and in doing so it once wrote over work the
person had done by hand. Working for the person replaces that with an episode in focus and tools over any cuts:

| Person says | Agent calls |
|---|---|
| "From now on work on Episode 3 of Seishun Buta Yarou" | `framewise_focus(episode, project)` (names, parts, initials such as "SBY", numbers; it asks when several match): an undoable session run for the episode and an overview (cuts, `cuts_with` per filter, sequences, running and failed jobs, cast) |
| "Check all first frames; trigger character detection where boxes are unknown" | `framewise_cuts(where="unnamed_boxes")`, then `framewise_run(step="recognize", where="unnamed_boxes")` |
| "Cuts without keyframes, or stale: trigger target frames and character detection" | `framewise_cuts(where="keyframes_missing\|keyframe_analysis_missing\|keyframe_analysis_stale")` (it says which filter found which cuts), then `framewise_run("recognize", cuts)` and `framewise_run("target_frames", cuts)` in that order (a Target-frames job waits for the cut's queued recognition) |
| "What is still pending for the Cut summary of cuts 1 to 43" | `framewise_pending(cuts="1-43")`: done cuts, the rest grouped by next step and by every open step, with who does each (`app`, `person`, `running`, `failed`) |

**The cut table** (`review_agent_cuts.table`, `GET /api/episodes/{id}/review-agent/cuts?cuts=&where=&rows=`): one row per
active cut with `boxes` (`state` done/incomplete/missing/stale, `count`, `unnamed`, `auto`, `agent`, `person`), `keyframes`
(selection `current`/`stale` (other boundaries)/`missing`, `hand_picked`), `target_frames` (`current`/`stale` + `reason`/`missing`,
`review` flagged frames, `unnamed` colours, `person_boxes`), `results` per step (`first_frame`, `keyframe_analysis` (or `video`
for a cut analysed before keyframes), `beats` (stale when older than the keyframe analysis), `consistency`, `summary`: `missing`,
`current`, `stale`), `questions.open`, `voices_open`, `contradictions`, `jobs` (step → queued/running), `failed`, `held`
(cut_readiness reasons), `sequence`, `analysis_off`, `by_person` (hand-edited results, labels and boxes the person set,
hand-picked keyframes, saved answers) and `open` (the steps still open on the way to the Cut summary). About 3 s for 369
cuts on the live data. **Filters** (`FILTERS`, `GET .../review-agent/filters`): `unnamed_boxes`, `auto_labels`,
`boxes_missing`, `no_boxes`, `keyframes_missing`, `keyframes_stale`, `target_frames_missing|stale|review`,
`first_frame_missing|stale`, `keyframe_analysis_missing|stale`, `beats_missing|stale`, `consistency_missing|stale`,
`questions_open`, `summary_missing|stale|done`, `voices_open`, `picture_contradictions`, `stale`, and the cut facts
`analysis_off`, `in_sequence`, `no_characters`, `person_edited`, `running`, `failed`; `"a,b"` both, `"a|b"` either, `"!a"`
not. A cut whose analysis is switched off never matches a work filter.

**Pending** (`pending`, `pending_report`, `GET .../review-agent/pending?goal=summary&cuts=`): the chain boxes → names →
keyframe selection → Target frames → Target frames review → speakers → first frame → keyframe analysis → beats →
consistency → answers → Cut summary, cut at the goal; each open step with `by` (`app`, `person`, `running` when a queued job
will settle it, `failed` with the error).

**Queueing** (`queue`, `POST .../review-agent/queue {step, cuts, where, redo, overwrite_cuts, with_open_questions,
dry_run}`): steps `boxes` (only cuts whose detection never finished: never again over finished boxes), `recognize` (the
per-cut *Detect characters*: `anime_bulk.enqueue(recognize, rerun)`, manual and agent labels stay), `keyframes`
(`keyframes.ensure_selection`), `target_frames` (`queue_targets` per cut: the person's boxes are anchors, reviewed frames stay
reviewed), `first_frame`, `keyframe_analysis`, `visual` (one `insert_visual_job` for the chosen cuts), `beats`,
`consistency`, `summary` (`main.run_text_batch` with exactly those cuts). A cut is queued only when the step is missing or
stale there (`redo` also current), never in a sequence, with analysis off, while a job of that step is queued or running,
or before its input exists (beats without keyframe analysis, a review without first frame and motion, a summary without a
review); a summary waits for open review questions unless `with_open_questions`. **A result the person edited by hand
(origin other than `model`) is never written again**: the cut is listed in `protected` with `would_replace` until the
request names it in `overwrite_cuts`. The MCP's `framewise_run` adds the person's side: it refuses an `overwrite_cuts` cut it
has not first seen listed as protected in this session, refuses without `person_agreed` (their words), and refuses every
overwrite in block mode (no person to ask). Live data: 26 Cut summaries are hand edits today. 409 while cuts are still being
detected (numbers can change). `GET .../review-agent/activity?cuts=` is the light poll `framewise_wait` uses.

**Session run**: `POST .../review-agent/runs` without `from_cut`/`to_cut` opens a session run (purpose "review session");
`framewise_focus` opens one per episode and finishes the previous one on a switch; every `framewise_apply` lands in it, so
`framewise_undo(whole_run=true)` reverses the session. Block tools refuse in a session (`framewise_queue` points at
`framewise_run`, `framewise_finish_block` has nothing to finish) and the block's cut-range limit does not apply.

Tests: `tests/test_review_agent_cuts.py` (backend), `tests/test_review_agent_mcp.py` (stdlib: episode matching, session
guards; `python3 -m unittest tests.test_review_agent_mcp`). Not yet run by the agent in a live chat.

## Blocks and phases

`review_agent.plan_blocks` (pure): consecutive active cuts, at most 180 s (`sequence_timeline.MAX_SEQUENCE_SECONDS`).
Past the limit a block ends after the cut whose end no transcript line runs across, preferring at least `MIN_SECONDS`
(20) and the most silence within ±5 s, then the longest block. Cuts of an existing sequence form their own block.

`readiness(episode, from_cut, to_cut)` (`GET .../review-agent/readiness`) maps `cut_needs`, open speaker lines, stale
results and pending jobs to the phases `prepare → characters → voices → evaluate → answers → summaries → ready`, and
`next` is the first with cuts in it (`wait` while a job of the block's pipelines is queued or running in a phase that
waits on it). `ready_for_sequence` is true when no phase has cuts and the block has no problem (inside a sequence,
longer than 180 s). A `picture_check` without an open question does not block. It also lists `failed_jobs` (the newest
job per pipeline and cut when it failed and was not dismissed, with its error) and `stale_target_frames` (cuts whose
Target-frames run an edit made out of date, e.g. the agent's own first-frame fix; they count in `prepare`, and the
MCP `prepare_cuts` step detects them again: `target_frames` with `only_missing` includes out-of-date runs). Without `failed_jobs` the first live run read "no job running"
as "nothing happened" and re-queued the same failing detection six times.

## Packets (what the agent reads)

`GET /api/cuts/{id}/review-agent/{characters|targets|voices|review}`, compact and with short handles:

- **characters**: first-frame boxes `B1…` (xyxy in `image_size` pixels, size shares, character, `label`
  `manual|auto|agent|none`, `set_by_person`, top-3 candidates with similarity and the gallery status), `unnamed`, the
  neighbouring cuts' people.
- **targets**: colours (1-based, name, ignored, origin, `set_by_person` or `named_by_reviewer`), flagged frames `F…`
  with flags, boxes by colour, tracker candidates, the keyframe states; `all_frames=true` for every frame.
- **voices**: lines `L…` in clip seconds with text, speaker, voice label, source, confidence, top-3 voice scores,
  what speaker attribution said, who the keyframes show speaking, `crosses_cut`, `set_by_person`, `open`; the people
  boxed in the first frame, the open voice questions and the subtitles.
- **review**: the consistency review's open questions with options, recommended and why, contradictions with the
  pictures, the saved answers, the Cut summary's state.

Sheets: `GET .../{surface}/sheet` (JPEG; review uses `review_decisions.review_sheet`), one frame
`GET .../review-agent/picture?frame=first|last|F3|seconds&crop=x1,y1,x2,y2` (fractions), a sound span
`GET .../review-agent/audio?start&end` (16 kHz WAV), and `POST .../review-agent/listen {start,end}` (OpenRouter audio
model, words and voice labels, like Cut Assistance's `transcribe_cut_audio`).

## Actions (what the agent changes)

`POST /api/cuts/{id}/review-agent/{surface} {actions, run_id, model, dry_run}`: each action runs in its own savepoint;
the answer lists `applied` (with the decision id) and `refused` (with the reason, phrased as what to do instead) and
`now`, the packet after the change. `dry_run` rolls everything back. A cut in a sequence answers 409.

- characters: `name {box, character}`, `confirm {box}`, `remove {box}`, `add {xyxy, character?}`, `resize {box, xyxy}`,
  `no_characters {value}`. Names go through `character_decisions.set_label` (label source `agent`: never a gallery
  example, a recognition re-run leaves it). A box the person labelled (`manual`) is refused.
- targets: `reviewed {frame}`, `name_colour {colour, character}`, `ignore_colour`, `remove_box {frame, colour}`,
  `recolour {frame, colour, to}`, `move_box`, `add_box {frame, xyxy, colour?}` (no colour or `new` opens a new colour;
  the tab's own default reuses the first colour free on that frame, which put an adult on the child's colour in the
  first live run), `promote|reject|split {candidate}`, `merge {colour, into}`. On an out-of-date run every action but
  `name_colour` is refused with the instruction to detect again; the packet says so in `stale` and `do_first`. They call the same functions as the Target frames tab (`target_characters_api.*_in`, the
  route bodies split out so they run inside the agent's transaction). A colour the person named is refused; a colour
  the reviewer named stays the reviewer's (`reviewer_named_colours`, from its decisions).
- voices: `speaker {lines, character}` (`speaker_source='agent'`, confidence `high`), `leave {lines}`
  (`left_unknown`: never asked again). A line the person set (`speaker_source='manual'`) is refused.
- review: `{question, option}` per open question, through `review_decisions.apply_answers(tier='reviewer')`.

Characters may be a name (case ignored), an id, `Unregistered N`, or `unregistered` (makes the next card).

### Provenance and undo

Every change is an `agent_decisions` row of tier **`reviewer`** (new, `db.add_reviewer_tier` rebuilt the table once to
widen its CHECK) under the block's `agent_runs` row (agent `omp-reviewer`). Kinds: `box_names` (character_decisions'
own undo), `reviewer_edits` (a snapshot of the first-frame run, Target-frames run or the cut's switch; undo is
**row by row**: each box, colour, frame review and candidate the decision changed goes back while it still holds what
the agent left, and rows it did not touch keep their later changes, because Detect again rewrites a run between edits), `reviewer_voices` (undo re-inserts the source revision's
speaker), `review_answers`. Undo one decision or the run with the existing `POST /api/agent-decisions/{id}/undo` and
`POST /api/agent-runs/{id}/undo` (409 when the person changed it since). `agent_log.settle` runs after each apply, so
inbox items the agent settled close.

The reviewer acts **in the person's place**: its answers count as the person's for the review gate
(`review_decisions.agent_wrote` is false for tier `reviewer`), so the Cut summary can follow, while the trust table
(`agent_held`) still leaves them out because it measures the person's own answers.

## ComfyUI checks

ComfyUI on the RTX 4060 Ti (`http://192.168.0.6:8189`, ComfyUI 0.47.3). Each workflow is a JSON file in API format with
`{{placeholders}}`, uploaded inputs go to `input/fwrev_<pid>_*`:

| Tool | Workflow | Nodes | Measured 2026-12-14 |
|---|---|---|---|
| `framewise_detect_people` | `detect_people.json` | SAM3.1 (text prompt, default "person") + RT-DETR v4 (COCO person) | 1.3 s warm, 9 s with load; found the two people of Aishiteruze cut 9's merged box |
| `framewise_refine_boxes` | `refine_boxes.json` + one box-prompt `SAM3_Detect` per box (and one point prompt) added by `comfy_tools.segment`, masks back as temp PNGs | SAM3.1 person instances (text "person", one mask each) + SAM3.1 box/point prompt masks | 1.8–2.7 s per frame (2026-12-15, 1–4 boxes) |
| `framewise_face_check` | `face_check.json` | MediaPipe face landmarker (`both` ranges) on a box crop | 0.8 s |
| `framewise_vocal_activity` | `vocals.json` | MelBand RoFormer vocals, saved FLAC, level every 50 ms on the host (ffmpeg) | 3–9 s for a 6 s cut |
| `framewise_hear`, `framewise_hear_reference` | `hear.json` | MelBand RoFormer vocals → `DirectorDubLines` (director_dub custom nodes: Whisper large-v3-turbo from `/models/comfyui/whisper/large-v3-turbo`, transformers, about 1.6 GB, freed after the call) | 14 s warm, 64 s with both loads, for a 15 s cut (2026-12-17) |

**GPU memory (2026-12-17).** The RTX holds the aux worker's models (5.2 GB, `AUX_KEEP_MODELS`) and whatever ComfyUI
keeps cached (10.5 GB was seen), so a hear failed with "out of memory". `comfy_tools.make_room` asks ComfyUI to unload
its cached models (`POST /free`) before a hear or vocals run when less than `NEEDS_MB` is free (hear 5500: it took
ComfyUI from 4.1 to 9.0 GB on a 15 s cut), and `run` frees and retries once on an out-of-memory error, then tells the
agent to move on instead of retrying. About 4.1 GB stays allocated in ComfyUI after `/free` (models outside its model
manager); the models it unloads reload on their next use.

`comfy_tools.compare` matches app boxes with detections (IoU ≥ 0.45) and reports `two_people_in_one_box` (≥ 2
detections mostly inside one box), `not_boxed` and `no_detection`. Detectors are a second opinion: they miss drawn
people in odd poses and find people on posters.

### Tight boxes (`framewise_refine_boxes`, 2026-12-15)

The app's boxes (AniRef on the first frame, the tracker and optical flow on Target frames) are often too big or off the
person. The tool fits each box to its person's **pixels**: one ComfyUI run per frame gives SAM3's person instances
(text prompt, a mask each) and, per target box, a box-prompt mask of the box grown by 5 %; `box_refine.py` (stdlib, masks
decoded by ffmpeg, blobs from row runs) turns masks into boxes and decides:

- **Blobs:** a person split by an occluder (a railing, the subtitle) is several blobs; an instance keeps every blob over
  1 % of its largest inside its detector box, a box-prompt mask the blobs touching the old box grown by 15 %.
- **Whose instance:** each instance belongs to the app box it overlaps most (`owners`), so an arm reaching into the
  neighbour's box never moves the neighbour's box; with a `point`, the instance whose mask holds the point.
- **Confidence:** `high` when the instance and the box prompt agree (IoU ≥ 0.6, or the prompt's pixels lie ≥ 85 % inside
  the instance's: the old box was too small; by pixels, so a child in front of an adult is never swallowed); `medium` when
  one reading found the person (or the prompt also took background: the instance wins); `low` when they found different
  people (the other is an `alternative`), when the fit is under 8 % of the old box, or when only one reading found the
  person and the fit stops well short of a frame edge the old box reached (SAM took only the hair of a boy seen from
  behind, SBY Ep 3 cut 154).
- **Output:** per box `xyxy` (packet pixels, 2 % padding), `change` (IoU and area against the old box), `already_fits`
  (IoU ≥ 0.9), `people_inside` (≥ 2 instances inside: split instead), `cut_by_frame_edge`, and an `action` (`resize`/
  `move_box`, or `add`/`add_box` for a `point` or rough `xyxy`) only for `high`/`medium`, never for a box the person set
  or for F1 (it mirrors the first frame). `apply: true` sends the actions through `framewise_apply`, so every guard
  runs. `verify: true` draws the old (yellow) and new (green) box on a crop and asks the look model FITS / TOO_BIG /
  TOO_SMALL / OFF / TWO_PEOPLE / NO_PERSON (one look per box, in the look budget): anything but FITS withdraws the
  action, FITS gives a `low` fit its action.

Measured on SBY Ep 3 (16 Target frames, 2026-12-15, no change applied): 23 high, 12 medium, 3 low; the high and medium
fits checked on overlays were tighter than the old boxes (a squatting boy, a reaching arm now inside its owner's box),
the three lows were a back view (hair only), a blurred close-up and a box prompt that took the wall. Not yet run by the
agent in a live block. Tests: `tests/test_box_refine.py` (stdlib, `python3 -m unittest tests.test_box_refine`).

## Queue steps (MCP `framewise_queue`)

`prepare_cuts` (Detect All Characters, Target frames with `only_missing`, which includes out-of-date runs, cast rules),
`evaluate` (Run Multiple's Evaluate; when it answers 409 "Run Prepare first", the visual, beats and consistency
endpoints), `summaries`, `detect_again {cut|cuts}`, and the single steps. The episode endpoints' `only_missing` skips a
cut whose result exists but is **stale**, so `consistency` and `summaries` also queue each stale cut alone with
`only_missing=false` (`stale_written_again`). A step that queued nothing answers `queued_nothing: true` with the current
`do_now`: run 3 looped for 9 minutes queueing evaluate on stale consistency reviews that `only_missing` skipped.

## First live runs (2026-12-14, Aishiteruze Baby Episode 1, cuts 2–7)

Run 1 (`6974021f`, 9 min): cut 2 marked no characters (black frame); cuts 3 and 4 had one box over two people, split
into the child (named Yuzuyu, correct) and the adult (made `Unregistered 1`/`2`; probably Kippei cropped by the frame:
`REVIEWER.md` now says to check the cast and the neighbouring cuts before making a card); cut 6 named Yuzuyu. Every
Target-frames re-detection failed because the aux and audio worker containers had lost the GPU ("Failed to initialize
NVML: Unknown Error", up 3 days, last good detection 2026-12-10; `docker restart` of both fixed it), and Run Multiple's
Evaluate refused with "Run Prepare first" (the episode's Prepare was cancelled on 2026-12-06): the MCP `evaluate` step
now falls back to the visual, beats and consistency endpoints. The agent stopped and reported both instead of
forcing anything.

Run 2 (`056fe0b1`, 8 min) reached `ready_for_sequence`, with three mistakes: it took cut 2's black first frame for an
empty cut and then removed Yuzuyu from F2–F5 (undone by hand; now refused: `people_on_later_frames`), it dropped an
`add_box` after a format refusal (`box`/`bbox` are now accepted as `xyxy`), and it called its own earlier colour name
"set by the person" (reviewer names are now matched by character, so they survive Detect again). Run 3 looped for
9 minutes queueing evaluate, which `only_missing` skipped because the consistency reviews existed but were stale (the
queue step now writes stale ones again and answers `queued_nothing`). Run 4 hit the 45-minute limit after 466 looks at
five frames and 15 tries at marking the mirrored F1 reviewed: the MCP server now caps looks (4 per picture, 120 per
block), refuses an action already refused twice, the packets drop F1's flags with a note and list
`you_decided_before`. Runs 3 and 4 were undone. Run 5 (17 min) reached ready but moved cut 2's boxes from a
description (cropping the child) and left one person on two colours on cut 4; run 6 (4 min) merged the colours and
used detector boxes. On block 8–14, run 7 named one box over a crouching couple "one unregistered person for the
group" and made two new cards; run 8 split every merged box but renamed Kippei "Natsumi" on cut 11 in the middle of
the scene, from the cast's hair-colour descriptions. Both were undone and the guards above added.

Runs 9–12 on the same block, each undone, each answered with a guard rather than a prose rule:
run 9 was confused by a refusal example that named another surface's action (per-surface examples and aliases);
run 10 "split" cuts 10, 11 and 14 by keeping Kokoro and dropping Kippei, named cut 9's teenager Yuzuyu, and gave the
line that says 「きっぺい」 to Kippei (split keeps everyone, `named_in_cuts_around`, addressed name); run 11 split by
duplicating full-frame boxes, left every line without listening, and finished with evaluate and summaries left
(duplicate box, listen first, not finished); run 12 hit the 45-minute deadline and still named cuts 9 and 10's people
Yuzuyu and two new Unregistered cards. That project has **no** references or boxes the person labelled, so no tool
could confirm a name: the identity guard and `framewise_compare` came out of it (see *Identity needs references*).
Undo of run 12 met boxes that Detect again had recoloured: box undo now ignores `slot`/`scores_json` renumbering and
frame reviews (advisory, rebuilt by Detect again) keep their current value instead of blocking.

## SBY Episode 3, block 214–242 (29 cuts, 56 s)

Run 13 (11 min) reviewed cut 238's Target frames and wrote its summary, then stopped with 15 cuts of unanswered
questions because cut 238 held the block in `evaluate` on a stale **Last frame description**, a result the app no
longer writes (now listed as `stale_legacy`, never a phase). The status also gives `do_now.also_yours` (characters,
voices or answers on other cuts) so the agent's own work never waits behind a phase the app owns, and finishing is
refused while those phases list cuts. Run 14 (12 min, 33 decisions, 29 looks for $0.005) answered all 16 questions
after looking at each picture (checked by hand on cuts 217 and 240: the chosen emotions match the frames), split cut
214's one box over three background students into four unnamed boxes (the split guard refused three attempts that
dropped a person), marked wrong `suspected_merge` flags reviewed on 235, 236 and 240, re-ran evaluate and summaries
for 214, and reached `ready_for_sequence`.

## Batches: the person's manual work over a cut range (2026-12-19)

Working cut by cut cost about 1–2 minutes per model turn and 11 minutes for one cut (Inkling 2 Small on NIM, Episode 4
cut 2). The batch tools hand the agent **one kind of decision over many cuts at once**, with the evidence already
gathered, and apply its answers in one call.

- `backend/app/review_agent_batch.py` (API, read-only): `worklist(conn, episode, numbers)` gives the stages in their order
  `prepare → names → empty → targets → lines → speakers` with cut and item counts and `next`; `items(stage, …)` the
  numbered items of one stage; `sheet(stage, keys)` a picture sheet. Routes `GET /api/episodes/{id}/review-agent/worklist`,
  `…/batch?stage&cuts&size&skipped`, `…/batch/sheet?stage&keys`, `…/reference-sheet?characters`.
  - `prepare`: boxes, keyframe selection or Target frames missing or stale (queued with `framewise_run`).
  - `names`: first-frame boxes without a name or with an automatic name nobody confirmed (never the person's), with
    size, the others in the frame, the gallery shortlist and who the cuts around show.
  - `empty`: cuts whose first frame has no box and no `no_characters`, with the people the Target frames saw.
  - `targets`: current Target frames runs with flagged frames or unnamed colours (one item per cut).
  - `lines`: flagged automatic lines and voice no line covers (`review_agent_lines.voice_without_line`: the voice
    track above −40 dB for 0.35 s or more outside every line ± 0.15 s and outside OP/ED ranges).
  - `speakers`: open lines (`cut_readiness.speaker_open`) with the conversation around, voice scores, who the voice
    label's settled lines are (`label_usually`), speaker attribution's guess and who is boxed.
- MCP (`framewise_worklist`, `framewise_batch`, `framewise_decide`, `framewise_references`): `framewise_batch` numbers the
  items, hears the lines stage with Whisper first, attaches the sheets as MCP image content only when `FW_SEE_IMAGES=1`
  (NIM's image screening answered 503 for Inkling 2 Small on 2026-12-19), and adds the **local vision model's answer**
  to each item (`vision`, Magnitude Qwen4, four at once): names a forced choice among reference crops of the current
  name, the candidates and the people around (`vision_picked`, `vision_count`, `vision_role`; a pick counts as a
  `framewise_compare` YES for the identity guard), empty PEOPLE/NOBODY over four frames, targets per frame OK/PROBLEM.
  `framewise_decide` maps short answers (`keep`, `name`, `remove`, `unregistered`, `new_character`, `none`, `people`,
  `frames_ok`, `name_colour`, `ok`, a character) onto the surface actions, applies them per cut through the usual
  guards, and marks left items skipped for the session so the next batch moves on.
- New actions: voices `add` (a missed line: text in the spoken language, clip seconds, wrapped in its voice unless
  `exact`), `pad` (wrap the cut's automatic lines, `line_padding`); characters `new_character` (a recurring person with
  no record: creates the project character from the box, queues its profile; undo deletes it while nothing else uses it).
- **Suggestions** (`_suggest` in the MCP): an item the evidence settles carries `suggested` (names: keep/name/remove/split
  from the vision answer and the detectors; empty: none/people; targets: `frames_ok` when every frame is OK; speakers: the
  name `label_usually` gives at ≥ 5 lines and 85 %, or a voice score ≥ 0.45 with a 0.06 lead; lines: a foreign line
  rewritten as heard, a fragment nobody heard removed, heard Japanese with no line added), taken with
  `framewise_decide(accept_suggested=true)`.
- **Names extras:** `not_boxed` items (SAM3/RT-DETR people of at least a quarter of the frame height that no app box
  covers: `add` or `ignore`); `split` boxes each person the detectors see inside and carries the old name to the largest;
  reference crops come first from boxes named within ±6 cuts of the same episode (`references(near_cut=)`), because a
  profile was matched only against front-facing references and named a new Unregistered card (cut 12).
- **Target frames again:** a Target run whose F1 box count no longer equals the first frame's (excluding ignored
  colours) is `target_frames_again` in `prepare` (`targets_behind`), its cut leaves the `targets` stage, and
  `review_agent_cuts.queue` runs it without `redo` (reason "the first frame changed since").
- **Lines extras:** a cut the agent answered is saved as `reviewer_lines_checked` (a fingerprint of its current line ids
  and uncovered voice stretches; undo only puts it back on the list); while the fingerprint holds the cut leaves the
  stage. The batch's `L1…` are sent as line ids and `_line_refs(conn=)` follows revisions, so an `add` earlier in the same
  answer never shifts a later handle (cut 9's add made cut 10's "rewrite L1" hit the wrong line). `add` is refused when a
  line within 8 s already says the same (≥ 60 % similar): retime it instead. Whisper's loops (one sound repeated, often
  hundreds of times over a yell or music) are shortened and marked `sound_only`, never suggested.
- **Speakers extras:** a line whose automatic speaker (not agent, not person) is named in its own text comes back with
  `check` (cut 10: 「ちょっとレイコ！…」 was Reiko's; her mother says it).
- `framewise_undo(item=N)` / `decision_id="last"` undo the decisions of one item of the last batch.
- `scripts/review-agent/run-session.sh EPISODE CUTS` runs it headless (`FW_AGENT_MODEL`, `FW_THINKING`, `FW_MAX_TIME`).
- **Measured on Episode 4 cuts 2–30 (Inkling 2 Small, NIM, 2026-12-19):** about 70 min for 29 cuts. Tools: names batch
  16–31 s (detectors + vision), lines batch 38–55 s (Whisper), decide 0.1–13 s; the model's thinking per turn (1–8 min)
  is most of it. Errors found in the audit: one wrong Unregistered card (fixed by the near-scene references), one line
  rewritten in the wrong cut (fixed by stable handles), one Whisper loop added as a line.
- **Later the same day (cuts 31–311):**
  - *Empty cuts:* `no_characters` with `nobody_identifiable: true` and a why passes the "later frames show people" guard
    (those detections were hands, legs, a phone); the MCP sends it when the empty vision check said nobody. `first_frame_empty`
    (MCP answer `later`) records a first frame that is really empty before someone walks in (cut 43), and the cut leaves
    the empty stage (`reviewer_empty_checked`). `people` adds only detections at least `MISSED_MIN_HEIGHT` tall.
  - *Splits:* a box split carries no old name any more (cut 202: Reiko's name landed on Kippei's back); the new boxes come
    back in `names`. Splitting a line whose speaker was an automatic guess leaves the pieces without a named speaker open
    (cut 43: Kippei, Yuzuyu and the teacher had all become Misako); a split whose pieces change the words is sent as a
    rewrite first. A voices action without `do` is read from its fields.
  - *Compare:* with no box it takes the open batch's item on that cut (a boxed one, or the not-boxed person's xyxy).
    `framewise_references` describes the strip in words when the model cannot take pictures (NIM's screening returned 503
    on images and ended a run).
  - *Provider limits:* NIM answered 429 to every request with three agents running (and then even to one); `run-session.sh`
    starts the agent again after a provider error, waiting 2, 4, 8, then 15 min (`FW_RESTARTS`, default 10). Run at most
    two agents at once on one NIM key.
  - Audit fixes by hand (supervisor): cut 163 (father and Kippei inside one "Tsuchiya" box), 172 (Kippei and Yuzuyu in one
    box), 202, the speakers of cut 43's exchange.

## Line padding (2026-12-19)

Lines wrap the whole spoken phrase: `backend/app/line_padding.py` reads the voice track (`vocals.wav`) at 10 ms, follows
the voice outward from the line (across gaps up to 0.12 s, at most 0.8 s), and sets the edges 0.05 s before the voice
starts and 0.08 s after it ends (Episode 3's hand-timed lines: voice starts a median 0.046 s after the line, ends
0.023 s before). Neighbours share the silence between them; a line the person touched is never changed and bounds its
neighbours; overlapping fragments and lines under 0.3 s stay. It runs after transcription (`audio_worker.pad_new_lines`),
after a voice track is made (`vocal_track.process`), from `POST /api/episodes/{id}/transcript/pad {start,end,dry_run}`
and the agent's `pad`; revisions keep `origin` and words, record `evidence_json.padded`, and stale nothing.
Tests: `tests/test_line_padding.py`, `tests/test_review_agent_batch.py`.

## Guards (what the app and the MCP server refuse)

Each guard comes from a mistake a live run made; the refusal says what to do instead.

| Guard | Where | Refuses |
|---|---|---|
| Later people | `review_agent._character_action` | `no_characters` while Target frames after F1 show people |
| Stale run | `_target_action` | Target edits (except naming a colour) on an out-of-date run; `do_first` says detect again |
| New card | `resolve_character` (`nearby_people`, ±3 cuts) | any Unregistered card (new or existing) until the characters named around the cut are listed in `not_these` |
| Continuity | `apply` (`_dropped_identities`, ±2 cuts) | a request that takes a character off a cut while the neighbouring cuts' first frames show them; rolled back whole unless `not_these` names them |
| Two people | MCP `_two_people_check` (ComfyUI SAM3 + RT-DETR at 0.3) | naming or confirming a first-frame box the detectors see as two people, unless `one_person: true` |
| Split keeps everyone | MCP `_split_check` (ComfyUI + the dry run's `would_be`) | removing a first-frame box while a person the detectors see inside it has no box afterwards (unless `not_a_person`) |
| Addressed name | `_voice_action` (`says_name`: glossary spelling/reading, both kana, title parts) | giving a line to the character whose name it says (unless `says_own_name`) |
| Duplicate box | `_not_a_duplicate` (IoU ≥ 0.7) | adding or resizing a first-frame box onto another box's area |
| Listen first | MCP | `leave` on a cut the session has not listened to (`framewise_listen` / `framewise_vocal_activity`) |
| Hear before editing | MCP `tool_apply` | `retime`/`split`/`merge`/`rewrite` on a cut the session has not heard (`framewise_hear` / `framewise_listen`) |
| The person's lines | `review_agent_lines._editable` (`by_person`: origin other than `model`, or `speaker_source='manual'`) | any action on a line the person edited (words, times or speaker); such lines are never open |
| Spoken language | `_rewrite`, `_split(rewritten)` | a text in another script than the episode's spoken language (unless `spoken_in_other_language`) |
| Same words | `_split`, `_merge` | split pieces that do not spell the line (unless `rewritten`); merging lines more than 1.5 s apart, over 15 s, not neighbours, or of two speakers without `character` |
| Retime limits | `_retime` | moving an edge more than 5 s (`far`), over most of another line (`overlap_ok`), or past the episode |
| Voice samples | `review_agent_lines._add_reference` / `_remove_reference`, MCP | adding 2–60 s that are not the character's own clean lines or overlap other speech; removing without `why`, a sample the person made without `person_agreed` (never in block mode), the last one without `last_one`; changing samples before reading `framewise_voice_refs` |
| Not finished | MCP `framewise_finish_block` | finishing (twice at most) while prepare, evaluate or summaries can still be queued |
| Identity from pictures | MCP `_identity_check` + `framewise_compare` | naming a first-frame box with a registered character unless the gallery shortlist offers it, the box already has it, or a forced-choice compare (the box beside references of the character and up to three look-alikes: people around the cut, the most-seen cast; `GET …/review-agent/references`, saved references then boxes the **person** labelled) picked it |
| Look budget | MCP | a 5th look at one picture, the 121st in a block |
| Repeat | MCP | an action already refused twice for the same reason |
| Empty queue | MCP `framewise_queue` | answers `queued_nothing` with `do_now` instead of a silent success |
| Absent speaker | `_voice_action` (`scene_cast`: named boxes and colours of the cut ±2; profile `narrators`) | a line given to a character not in the scene, unless `off_screen: true` with a `why` (EP5_FIXES B2) |
| Two agents | `apply` (`check_owner`, `agent_runs.active_at`, 10 min; the MCP marks its run active on any tool call, at most once a minute) | writing a cut another live run owns, or a cut another agent's run changed after this one read it (`seen`; the app's own rules do not count) (B4) |
| Leave a box | `_leave_box` | `leave` on the person's box, an already-left box or one with a confirmed name; a `why` under 12 characters (B1) |
| Continuity name | `continuity_basis` | `continuity: true` without a confirmed box of that character within 2 cuts, a short `why`, or for a profile look-alike (C1) |
| Review answers | `_review_actions` | `change` on the person's answer; `answer_text` without text and why (C3) |
| Split goes whole | MCP `tool_apply` | the removal of a split when any of its new boxes is held (Ep6 cut 3: the remove applied while the adds were refused, dropping people) |
| Loose box | MCP split (`_detect_people` `no_detection`) | a split box over a person whose detection lies ≥ 0.8 inside another, looser box (Ep6 cut 34: Yuzuyu added twice, names one person off) |
| Frames stay open | MCP `tool_decide` (targets) | marking a cut's frames right when one of its fixes in the same answer was refused (Ep6 cut 40: Marika's promotes refused, frames marked right) |

Packets also carry `you_decided_before` (live reviewer decisions on the cut), `people_on_later_frames`,
`same_person_on_two_colours` (with the merge to send), `named_in_cuts_around` and a mirror note on F1; the cast
(`GET /api/episodes/{id}/review-agent/cast`) is ordered by boxes and lines already in the episode. A dry run returns
`would_be`, the packet the actions would leave. Readiness counts a cut's voice need only
while one of its own lines is open (the episode-wide voice questions cover many cuts each). Nested actions
(`{"add_box": {...}}`) and `box`/`bbox` rectangles are accepted.

**EP5_FIXES (2026-12-24).** Box handles `B1`… mean the packet the request was written from for the whole request (a
removal does not renumber the later handles). `add_box` with an unused colour number opens that colour. The MCP
applies what passes its own checks and returns every refusal with `now`. The worklist (`review_agent_batch.worklist`)
also yields the open `target_frame`, `box_label`/`new_person` and `voice` escalations, so every gate has an item. The
lines stage shows the **second ear** (`second_ear.py`, `line_hearings`: Whisper large-v3-turbo on the voice track, run
in Prepare on the aux worker) beside each automatic line: `heard_other_words` when it heard different words, and what
it heard in voice stretches no line covers.

**Episode 6 live run (2026-12-24).** Fixes made while Claude (cuts 2–60) and Hermes (61–130) worked the episode:
`promote` with an unused colour number opens it, like `add_box`; `framewise_decide` sends a cut's ignores and merges
before its names (naming colour 3 was refused while colour 2, ignored in the same answer, still had the name); a deleted
first-frame box leaves the Target F1 mirror (trigger `target_mirror_follows_opening_delete`, beside the A1 ones);
`targets_behind` leaves out first-frame boxes whose colour is ignored; the lines check (`checked_print`) is the lines'
words and times, not their revision ids, so giving a speaker later does not put the cut back in the lines stage (older
checks still count, `is_checked`); a lines check also covers the other cuts whose lines are all among the checked ones;
a restarted agent (same `agent` name) takes its range back from its own earlier live run; the MCP waits out a refused
connection for up to 60 s (an API redeploy ended Hermes's first run); the second ear drops Whisper's stock phrases
(ご視聴ありがとうございました…), loops and impossibly fast text (`second_ear.unreliable`), and its FastAPI-free helpers
are in `line_reading.py` (the aux worker has no FastAPI). A session's looks scale with its cuts: `FW_LOOKS_PER_CUT` (3) per owned cut, at least the block's 120.

Undo is row by row for boxes, colours, frame reviews and candidates, and follows the revision chain for lines, so
decisions undo newest first even when a later decision or Detect again touched the same run.

## Transcript and voices (2026-12-17)

The agent fixes the **automatic** transcript (Qwen3-ASR lines nobody touched) and keeps the characters' voice samples
useful for the next transcription. Backend: `backend/app/review_agent_lines.py` (no FastAPI), dispatched from the voices
surface of `review_agent.apply`; MCP tools in `framewise_review_mcp.py`; subtitles in `scripts/review-agent/subtitle_refs.py`.

- **What it finds** (`GET /api/episodes/{id}/review-agent/transcript?cuts=`, MCP `framewise_transcript`; cut filters
  `lines_to_fix`, `foreign_lines`): per cut the automatic lines with `not_in_spoken_language` (the episode's spoken
  language is the script most of its lines use, `spoken_language`: Qwen3-ASR runs with no language and sometimes writes
  Japanese speech in English or romaji; 81 such lines on the live data), `long` (> 8 s), `fragment` (< 0.35 s) and
  `crosses_cut`. The voices packet carries the same `flags` and `starts_at`.
- **Its ears** (`framewise_hear`): the WAV span of the lines (≤ 120 s) goes to ComfyUI `hear.json` in windows of at most 25 s cut in silences (`hear_windows`; on 2026-12-17 Whisper's word timestamps ran out of memory on a loop of 448 tokens while the aux worker held 5.2 GB: see `docs/aux-gpu.md` Idle release); every line is one
  Whisper turn, so each line is heard on its own (with phrase times), plus a whole-span pass for speech no line covers
  (`speech_without_line`). The MCP compares the words (`same_words`, a character-level ratio), and hints at a rewrite
  (the app line is not in the spoken language, the voice is), a split (pauses ≥ 0.25 s inside a long line) and a retime
  (voice edges > 0.35 s off). Whisper is told the language, so it transcribes and never translates. pyannote is not in
  that ComfyUI, so the app's lines are the turns; who speaks stays with the voice scores and the picture.
- **Actions** (voices surface, clip seconds): `remove {lines, why}` (a deletion revision for lines that are not speech: loops over silence, song words; `why` must say what was heard), `rewrite {line, text}`, `split {line, at[], texts[], speakers?, rewritten?}`
  (`line_edit.split` once per point), `merge {lines, text?, character?}` (`line_edit.merge`, which now takes `origin`,
  `speaker_source`, `confidence`), `retime {line, from, to}`. New revisions keep `origin='model'` (the agent's provenance
  is the `agent_decisions` row of kind `reviewer_line_edits` and `evidence_json.reviewer`), so a later transcription may
  still replace them and they never count as the person's. Words are kept only while the text is unchanged. Undo
  (`agent_log.UNDO_KINDS['reviewer_line_edits']`) restores the source lines while every line the action created is
  still current, else 409.
- **Voice samples** (`GET|POST /api/episodes/{id}/review-agent/voice-references`, MCP `framewise_voice_refs`,
  `framewise_voice_refs_apply`, `framewise_hear_reference`): per character each sample's seconds and ranges, who made it
  (the person, or the reviewer from its decisions), the mean cosine to the character's other samples and the nearest other
  character's (Community-1 embeddings already stored; `warning` at ≥ 0.65 or when the other is closer), this episode's
  lines the voice match settled and those a later decision changed (`voice_picked_wrongly`), and `candidate_lines`. `add`
  queues the audio worker's `voice_sample` job over the chosen lines' ranges (the sample id is the job id; the worker
  embeds it and fails on silence or two voices); `remove` moves the WAV to `voice-references/.retired/` and deletes the
  row. Both are `agent_decisions` of kind `reviewer_voice_refs`, undoable (add: cancel the job or delete the sample and
  its file; remove: put the row and file back).
- **Original subtitles** (`framewise_subtitles_search|fetch|for_cut|forget`): a DuckDuckGo HTML search plus kitsunekko's
  Japanese folder list (DuckDuckGo sometimes answers automated requests with a bot check; the tool says so and the
  kitsunekko results and the person's URL still work), a page's subtitle links, `.srt/.ass/.ssa/.vtt` or a `.zip` of them
  parsed in memory (`.7z`/`.rar` are listed as not openable: no archive tool on the host). Alignment uses the srt-fix
  skill's piecewise offset estimate against `GET /api/episodes/{id}/transcript` (SBY Episode 3 from kitsunekko: 70% of
  captions matched, offset +0.38 s). **Nothing downloaded is written to disk**: the bytes are parsed and dropped, the
  cues live in the MCP process until `framewise_subtitles_forget`, a focus on another episode, or the process exits
  (`atexit`), and the call log replaces these tools' answers with `not_logged`.

## Identity needs references

Runs 7–12 on Aishiteruze Baby, a project with **no** references and no boxes the person labelled, named people from
written descriptions and got them wrong (a teenager as the preschool child, Kippei as Natsumi, Kippei and Kokoro
swapped). Since then a registered name needs a picture match, so on such a project the agent splits, boxes and
leaves people unnamed, and the block waits for the person to name a few boxes per main character (or save references).
After that, recognition and `framewise_compare` have something to match. A yes/no compare said YES for two boys in the
same uniform; the forced choice among look-alikes picked correctly in 6 of 6 checks on SBY Episode 3 and caught a swapped
pair of labels the person had set on cut 65 (B1 is Rio, B2 is Sakuta from behind).

## Extending

- A new MCP tool: `tool_<name>(args)` returning a dict, plus an entry in `TOOLS`.
- A new ComfyUI check: a workflow JSON in `workflows/` and a function in `comfy_tools.py`.
- A new action: a branch in the surface's `_…_action` in `review_agent.py` that logs one decision with an undo.
- A new phase or need: `NEED_PHASE`/`STALE_PHASE` and `PHASE_GUIDE` (MCP server) for its instructions.
- A new filter: an entry in `review_agent_cuts.FILTERS` (a work filter is false on cuts with analysis off unless it is in
  `CUT_FACTS`). A new step for `framewise_run`: `STEP_HELP`, `WRITES` (the results it writes again, for protection),
  `COVERED_BY`, a branch in `_needs`, `_ready` and `_queue`.

Tests: `tests/test_review_agent.py`, `tests/test_review_agent_cuts.py`, `tests/test_review_agent_mcp.py`. API changes:
reload `video-analyzer`. Script changes need no reload.
