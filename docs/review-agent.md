# Review agent (OMP, OpenRouter, ComfyUI)

The review agent does the checks a person did by eye, one **block** of cuts at a time, until the block is ready to
become a sequence: character boxes (name the people who matter, remove secondary people and duplicates, split two
people in one box, fix Target frames), speakers of the transcript lines, the consistency review's questions, and
queueing the stages between them (prepare cuts, evaluate, Cut summaries). It runs in OMP. Since 2026-12-14 (afternoon) no
OpenRouter credit is spent by default: the deciding model is the global omp's default model (since 2026-12-14 evening
the profile has exactly the global omp's providers and models; today `qwen4-chopper`, LuceQwen4 on chopper's Magnitude
proxy) and `framewise_look`/`framewise_compare` ask the Magnitude proxy on chopper (`:8087`, the model it has loaded). The first live runs below used `upstage/solar-mini-4-5` and
`qwen/qwen4-35b-a3b` on OpenRouter; both still work (see *Providers*).

Built 2026-12-14. Parts:

| Part | Where | Runs in |
|---|---|---|
| Blocks, readiness, per-cut packets, sheets, undoable actions | `backend/app/review_agent.py` | API (`video-analyzer`) |
| HTTP routes | `backend/app/review_agent_api.py` | API |
| MCP server (19 tools, stdlib, stdio) | `scripts/review-agent/framewise_review_mcp.py` | the OMP host |
| Tight boxes from SAM3 masks (stdlib) | `scripts/review-agent/box_refine.py` | the OMP host |
| ComfyUI checks + workflows | `scripts/review-agent/comfy_tools.py`, `workflows/*.json` | ComfyUI on the RTX 4060 Ti |
| OMP profile template, instructions | `scripts/review-agent/omp/` (`config.yml`, `mcp.json`, `REVIEWER.md`) | `~/.omp/profiles/framewise-review/` |
| Install, run one block | `scripts/review-agent/setup-profile.sh`, `run-block.sh` | host |

## Run it

```sh
scripts/review-agent/setup-profile.sh                       # run-block.sh runs it every time; by hand before interactive use
scripts/review-agent/run-block.sh <episode id> 12 30        # headless; transcript in scripts/review-agent/runs/
omp --profile framewise-review --append-system-prompt scripts/review-agent/omp/REVIEWER.md   # interactive
```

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
| Not finished | MCP `framewise_finish_block` | finishing (twice at most) while prepare, evaluate or summaries can still be queued |
| Identity from pictures | MCP `_identity_check` + `framewise_compare` | naming a first-frame box with a registered character unless the gallery shortlist offers it, the box already has it, or a forced-choice compare (the box beside references of the character and up to three look-alikes: people around the cut, the most-seen cast; `GET …/review-agent/references`, saved references then boxes the **person** labelled) picked it |
| Look budget | MCP | a 5th look at one picture, the 121st in a block |
| Repeat | MCP | an action already refused twice for the same reason |
| Empty queue | MCP `framewise_queue` | answers `queued_nothing` with `do_now` instead of a silent success |

Packets also carry `you_decided_before` (live reviewer decisions on the cut), `people_on_later_frames`,
`same_person_on_two_colours` (with the merge to send), `named_in_cuts_around` and a mirror note on F1; the cast
(`GET /api/episodes/{id}/review-agent/cast`) is ordered by boxes and lines already in the episode. A dry run returns
`would_be`, the packet the actions would leave. Readiness counts a cut's voice need only
while one of its own lines is open (the episode-wide voice questions cover many cuts each). Nested actions
(`{"add_box": {...}}`) and `box`/`bbox` rectangles are accepted.

Undo is row by row for boxes, colours, frame reviews and candidates, and follows the revision chain for lines, so
decisions undo newest first even when a later decision or Detect again touched the same run.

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

Tests: `tests/test_review_agent.py`. API changes: reload `video-analyzer`. Script changes need no reload.
