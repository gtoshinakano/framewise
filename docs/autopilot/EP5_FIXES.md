# Fixes from the Episode 5 agent run (implementation plan)

Written 2026-12-24 after agents took all 267 analysed cuts of Aishiteruze Baby, Episode 5
(episode `d584f3a3-d037-4183-9543-b72e247d6541`) to Cut summaries. Claude did every check a person would do
through the review-agent MCP, and a Hermes agent worked cuts 200-267.
The full report (effort, inaccuracies, numbers) is the doc
https://claude.ai/artifact/Fm1c6bxoKPzXWNKecbNkr5. The raw findings are summarised in each fix below.

The person will ask for **all of this in one task**. Work in the phase order below: later fixes build on
earlier ones, and phase A alone removes most of the repeat work. Line numbers were right on 2026-12-24;
search for the function name if they moved.

Rules that still bind (AGENTS.md):
- Add a guard in code, not a prose rule (`docs/review-agent.md`).
- Nothing gets an approval status.
- The person's edits are never overwritten.
- Picture work goes stale only when who is on the frame changes (D34, D38).
- Rebuild and recreate the services you touched, after checking that no job is running.

---

## Phase A: stop the repeat work (small, high value)

### A1. A first-frame name follows to the Target-frames colour it mirrors

**Problem:** naming or renaming a first-frame box leaves the mirrored Target colour with the old name or none.
About 40% of all Target-frame items in Ep 5 were only this. A Kokoro colour also survived on cut 267 after the
box became Kippei.

**Where:** `target_slots.first_detection_id` already links a slot to its first-frame detection
(`target_characters.py` ~186-204, `_save` ~550). First-frame labels are written in:
- `main.py:1870` `label_character_detection`
- `review_agent.py:1202` (agent name action)
- `character_decisions.py:421`, `:950`, `:1136`
- `anime_bulk.py:382/386` and `inference_worker.py:1149` (automatic recognition)

**Change:**
1. Add `target_characters.follow_opening_label(conn, detection_id, character_id)`. On the cut's current Target
   run (same boundaries), it updates every `target_slots` row with `first_detection_id = detection_id` whose
   `label_source` is not `manual`, unless the person set that slot. It copies the character and a
   `label_source` mirroring the detection's (`manual` → `manual`, `agent` → `agent`, `auto` → `auto`).
2. Call it from every writer above, in the same transaction.
3. Staling is unchanged: `opening_box_edited(changed=...)` already decides it, so add no second invalidation.
4. Do the same for a resized first-frame box: move the mirrored `initial_state` box
   (`main.py:2128`, `review_agent.py:1144`). A moved box stales nothing.

**Tests:** extend `tests/test_target_characters.py`. Cover: rename a box → its slot follows; a manual slot
label is never overwritten; another run's slots are untouched; nothing extra is staled.

### A2. Text jobs run while a visual job runs (standalone Qwen4)

**Problem:** `inference_worker.py:1429` calls `runtime.begin_gpu_work()` for every GPU job, and `text_lane`
(`inference_worker.py:1232`) claims nothing while `runtime.device_busy()`. With the standalone Qwen4/Radiance
server (`local_text_runtime.external_url()` set), no local server needs the device. Still, 124 consistency
and 62 beats jobs waited behind one visual batch.

**Change:**
1. In the main loop, call `begin_gpu_work()` only when `kind_entry.needs_device(payload)` is true, or when no
   external server is configured. When the job runs on the external server, the device is not involved.
2. Keep `gpu_device.audio_requested()` in `device_busy()`.
3. Slot budget: the server has `QWEN4_SLOTS=8`, and a visual job asks for `FRAME_PARALLEL=8` /
   `KEYFRAME_PARALLEL=4`. Cap a visual stage at `QWEN4_SLOTS - TEXT_JOB_CONCURRENCY` when text lanes are busy,
   or simply let the proxy queue. Measure one Episode batch before and after, and write the numbers into
   `docs/qwen4-setup.md`.
4. Check the chat gateway and Cut Assistance, which use `chat_session`. They must keep working during visual
   jobs.

**Tests:** `tests/test_standalone_qwen4.py`. With an external URL, a visual job does not set `gpu_busy`, and a
text lane still claims. Without one, the old behaviour holds.

### A3. Consistency queues its stale beats first

**Problem:** 49 consistency jobs failed with "beats missing or older than keyframe analysis"
(`summary_queue.py:18`). The beats were only stale: a speaker or line edit marks them stale, and
`prompt_context.beats_current` (`:214`) then returns false. `summary_queue.prerequisites` (`:49`) adds only a
beats job that is already pending.

**Change:**
1. In `summary_queue.prerequisites`, when the cut has a keyframe analysis and `beats_current` is false and no
   beats job is pending, insert one (`performance_beats.insert`) and depend on it.
2. Do the same in `review_agent_cuts._ready` (`:530`). Report "beats stale: queued first" instead of failing.
3. Reword the failure message to say which case it is (missing, stale, older than keyframes).

**Tests:** `tests/test_review_agent_cuts.py` and a summary_queue test. Stale beats plus a consistency request
gives a beats job, and the consistency job depends on it.

### A4. Stale less after edits that change nobody on screen (extends D38)

**Problem:** these edits re-ran keyframes, beats and the review although nothing anyone will read changed:
- Ignoring an unnamed colour that is a hand, legs, a far figure or a photo staled keyframes, beats and the
  review on 17 cuts (`target_characters_api.ignore_slot_in` `:227` → `_people_changed`).
- A speaker fix stales beats and the review (`invalidate_transcript(... 'Speaker changed')` in
  `review_agent.py:974/1455`, `voice_resolver.py:530/622`; `structured_results.invalidate_notes` marks
  `TEXT_DERIVATIVES`).

**Change:**
1. Ignoring a slot that has no character (`character_context_id IS NULL`) and no manual box: mark only the
   consistency review and Cut summary stale, with `invalidate_detections(..., pictures=False)`, or nothing when
   the keyframe roster never named that slot. Ignoring a named slot keeps today's behaviour.
2. Speaker change: beats hold each line's speaker and delivery, so they must follow. Instead of marking them
   stale and re-running the model, patch `speech[].speaker` in the current beats revision. Do it in the same
   transaction as a new revision with origin `app_edit` and `based_on` unchanged. Then stale only the consistency
   review and the Cut summary. If the beats text names the old speaker outside `speech[]`, fall back to stale.
3. Line text or timing change: keep staling (the beats' anchors depend on it).

**Tests:** `tests/test_stale_rules.py` gets one case per rule above.

---

## Phase B: make the agent see all the work, and only once

### B1. One worklist: inbox escalations, review gates and the agent agree

**Problem:**
- 21 open `target_frame` escalations from Prepare (`character_decisions`) held cuts
  (`cut_readiness.INBOX_HOLDS`) but never appeared in the agent's targets stage
  (`review_agent_batch._target_items` `:249`).
- The names stage `leave` (`framewise_review_mcp.py:2359`) only skips the item for the session, so the
  first-frame gate (`review_report.py:21`, label not `manual`) still holds the cut (76, 179).
- `frames_ok: "all"` leaves frames with open suspects unreviewed (`framewise_review_mcp.py:2412-2425`). They
  appear only in `left` notes, so the gate keeps them while the worklist shows 0 items.

**Change:**
1. `review_agent_batch.stage_of` and `_target_items`/`_name_items`/`_speaker_items` also yield every cut with
   an open escalation of the matching kind (`target_frame`, `box_label`/`new_person`, `voice`). Settling it
   through the agent closes the escalation (`character_decisions.close_settled`, `agent_log.settle`).
   Alternatively, stop opening `target_frame` escalations in Prepare at all when a review agent session exists.
   Pick one and say so in `docs/review-agent.md`.
2. Names `leave` with a reason becomes an app action (`review_agent.apply`, characters surface `do: 'leave'`).
   It writes `label_source = 'left'` with no character, as an `agent_decisions` row that can be undone. The
   gates (`review_report.py:21-24,166`, `cut_readiness.target_review`) treat `left` like `manual`. The
   gallery, recognition re-run and `character_decisions` never use or overwrite it. Add `left` to the
   `label_source` values in AGENTS.md.
3. Worklist and gate must agree. Add a test that builds an episode with each case (open escalation, left box,
   flagged frame with a suspect) and asserts that `/review` gates ⊆ worklist items. A frame left open because
   of a suspect stays a targets item with the suspect note, not a session skip.

### B2. Scene-level speaker check

**Problem:** Qwen speaker attribution gave whole scenes to characters who were not there:
- Kyouko's confession (cuts 201-225) to Reiko.
- Classroom girls to Kiyoko.
- Girls' answers to Kippei (165-167).

`_speaker_items` (`review_agent_batch.py:357`) shows only open or low lines (`cut_readiness.speaker_open`) and
lines that say their own speaker's name. Hermes also followed `attribution_said` into an absent character.

**Change:**
1. Add `absent_speaker`. The line is automatic (`speaker_source` not `manual`/`agent`/`left_unknown`). Its
   character is not boxed on the first frame or a Target colour of this cut or the 2 cuts on each side, and it
   is not the episode's narrator. A per-project flag says which characters narrate; add it to
   `autopilot_profile`.
2. Yield such lines as speakers items with a `check` sentence ("X is not in this scene").
3. Count them in `review_agent_cuts` (`voices_open` neighbour, a new filter `absent_speakers`) and in
   `stage_of`.
4. Guard in `review_agent._voice_action` (~1406): setting a speaker who is not on screen in that window needs
   `off_screen: true` and a `why` naming where the voice comes from. That way the agent cannot copy
   `attribution_said` blindly.
5. In `speaker_attribution.py`, add the cut's boxed characters to the prompt as the people on screen (it gets
   first-frame boxes already). Tell it that a character absent from the scene speaks only as an off-screen or
   phone voice.

**Tests:** `tests/test_review_agent.py` (items and guard) and a speaker_attribution prompt test.

### B3. The lines stage sees the whole transcript

**Problem:** these lines survived the lines stage:
- English or Chinese ASR lines: 72 "You're kind, you. Sorry,", 131 "啊。", 187 "Anta, da lei" ×3.
- Missing lines (74: three spoken lines with no transcript line).

Causes:
- `review_agent_lines.foreign` (`:114`) accepts any all-hanzi text in a Japanese episode.
- `checked_print` marks a whole cut checked.
- Nothing compares every line with a second hearing.

**Change:**
1. `foreign`: in a Japanese episode, also flag text whose CJK characters include ones that are not used in
   Japanese, such as `啊吗呢吧们这么` or simplified-only characters. Keep a small set in the module.
2. A `second_ear` job kind (aux lane, `aux_gpu`, CPU fallback none). It runs the review agent's Whisper hearing
   (MelBand vocals + Whisper large-v3-turbo, `workflows/hear.json` logic moved into the aux worker or called
   through ComfyUI) over the episode in ≤25 s windows. It stores per line `heard` and `same_words` in a new
   table `line_hearings` (line id, text hash, heard, score, model). Queue it in Prepare after transcription.
3. The lines stage yields every automatic line with `same_words < 0.6` and every heard stretch with no line,
   whatever the flags. The `checked` print then includes the hearing hash.
4. Fragment auto-accept (see the removals): a fragment whose `same_words` is 1.0 is no longer an item.

**Tests:** `tests/test_review_agent_lines.py` (foreign hanzi; items from hearings).
**Measure:** run time and VRAM of one episode's second-ear pass on the RTX next to the aux worker
(`aux_room.NEEDS_MB`).

### B4. Agents do not overwrite each other

**Problem:** Hermes re-applied "Katakura Reiko" on 201/202/212/214 after Claude's corrections. There was no
warning on either side.

**Change:**
1. Session runs (`agent_runs`, `POST …/review-agent/runs`) take an optional `cuts` range. A live run with a
   heartbeat younger than 10 min owns its range. `review_agent.apply` refuses another run's write on those cuts
   with "cuts N-M belong to another agent session".
2. Every batch item already carries the current revision id or print. Make apply refuse an action when its
   target changed after that batch was served by **another** run (compare the target's `agent_decisions`/revision
   rowid with a `seen` value the MCP sends back automatically). The agent's own later edits stay allowed.
3. MCP `framewise_focus` takes `cuts`. `chat.sh` and the Hermes setup pass the range they were given.

**Tests:** `tests/test_review_agent.py` with two runs, overlapping and disjoint ranges.

---

## Phase C: accuracy of what the agent and the reviewer decide

### C1. Look-alike compare with several references and scene continuity

**Problem:** `framewise_compare` answers NO for Yuzuyu with her hair down, for back views (Kyouko on 201/223)
and on dissolves (267). The agent then cannot name, and a person had to.

**Change:**
1. In `framewise_review_mcp.py` (compare tool ~780-870, `references_sheet` in `review_agent_batch.py:473`),
   choose up to 4 references per character by CCIP similarity to the box. Take them from saved references, the
   person's boxes and the agent's confirmed boxes in this episode, so a hair-down or back-view reference is used
   when one exists.
2. Continuity path in the names guard (`framewise_review_mcp.py:840-870`): naming is allowed without a compare
   YES when all of these hold:
   - the same character is a confirmed box in a cut within 2 of this one;
   - the name is in this box's gallery shortlist, or the box shows no face;
   - the action carries `continuity: "<cut>"` and a `why`.

   Log it as tier `reviewer` with `evidence.continuity`.
3. Keep refusing look-alike pairs from the profile (`autopilot_profile` look-alikes) without a YES.

**Tests:** `tests/test_review_agent_mcp.py` (guard paths).

### C2. Speaking delivery from audio and face, not from the 4-tile strip

**Problem:**
- The line strip (2×2 tiles) misses anime mouth flaps, so the reviewer recommends `inner_voice` for ordinary
  spoken lines. I overrode 10 of 45 speaking questions (9, 16-18, 38, 55, 136, 163, 183, 223).
- The answer then did not reach the Cut summary: on 167 the beats still say inner voice.

**Change:**
1. In `consistency_summary.app_checks`/`delivery_checks` (`:418`), add the voice track: the line's speaker is
   visible with face toward the camera (keyframe state or `head_yaw` within ±60°) and `vocals.wav` has voice
   over the line. That is `on_screen` by rule: no question, stored as a settled entry with basis `rule`. Add
   `rule` to `BASES`, `normalize_settled`, `review_decisions.apply_settled` and the UI label.
2. Ask a speaking question only when the speaker is not visible or the face is hidden.
3. A saved speaking answer pins the delivery. `performance_beats.gather` (`:145`) reads the cut's saved answers
   (`cut_brief_instructions`, `- Speaking (Name): …` lines) and passes them as fixed deliveries the validator
   enforces. Saving such an answer marks the beats stale with reason "Delivery answered". A3 then queues the
   beats before the next consistency or summary run.

**Tests:** `tests/test_consistency_summary*.py`, a beats gather test.

### C3. Identity questions grounded in the boxes, and answers that can change

**Problem:**
- The reviewer recommended the transcript speaker over the box label (123: Kyouko for Yuzuyu's close-up).
- It offered invented names ("Sasano Reiko", 74).
- The agent could not change an answer it had just saved (`review_agent.py:1479` "already answered").
- No answer can say "none of these".

**Change:**
1. In the consistency prompt input (`build_input`), give identity questions the confirmed box names and their
   source (person/agent/gallery). In `normalize_questions`, drop identity options naming a character that is
   not in the project, so invented names never reach the person.
2. Review surface actions `change` (replace the option of an answered question, keeping one undoable decision)
   and `answer_text` (free text, saved as `- Topic (Character): <text>` like the UI's own answer line). Refuse
   both when the person wrote that answer.

**Tests:** `tests/test_review_agent.py`, `tests/test_consistency_summary*.py`.

### C4. "Pictures contradict" clears once answered

**Problem:** `fw analysis` lists "pictures contradict the stored analysis" on 142 of 267 cuts after every
question was answered (`review_report.py:89-92,192`).

**Change:** list a contradiction only when no question about it (same character and topic) is open or
answered. `review_agent.py:483` already reasons this way; share one helper.

---

## Phase D: remove or automate checks that never changed a result

Each removal needs the person's confirmation before shipping, because some reverse earlier user rules. Ask once
at the start of the task, listing D1-D5.

| # | Check | Ep 5 volume | Change |
|---|---|---|---|
| D1 | Opening-emotion questions | 266 of 318 asked; recommendation kept 209× | An `autopilot_profile` topic rule `emotion: accept_recommended`. `review_decisions.resolve` applies it in the review's publish transaction like `apply_settled`. Ask only when the recommended emotion contradicts the beats or the dialogue. Today the D35 user rule says "emotions are always asked", so confirm. |
| D2 | "Empty" stage (nobody identifiable) | 20 cuts, all landscapes, hands or legs | `character_decisions` sets `no_characters` when no first-frame box and no Target colour has a face (CCIP score or face detector), as an undoable `agent_decisions` row. |
| D3 | Target colours on hands, legs, far figures, photos | 21 inbox questions, 17 ignores | At Target-frames detection (`target_characters._save`), a new unnamed slot whose boxes never reach a size or face threshold is saved `ignored=1` with `label_source='rule'`. Nothing goes stale because it is written in the publish transaction. Restore stays possible. |
| D4 | Confirming real short lines (え, はい, ん) | 33 lines marked checked | With B3, a fragment the second ear heard identically is not an item. |
| D5 | Separate Prepare inbox for Target frames | 21 open escalations | Fold into the worklist (B1). |

Keep the identity, speaking and "who is speaking" questions: they caught real errors.

---

## Phase E: MCP ergonomics (small)

All in `scripts/review-agent/framewise_review_mcp.py` and `backend/app/review_agent.py`:
1. `add_box` with an unused colour number creates that colour in one action. Today it is refused, and the
   agent needs `add_box` without a colour first.
2. Box handles (`B1`, `B2`) stay stable within one `apply`. Resolve every handle against the packet the request
   was based on, not after each action.
3. A refused action no longer rolls back the whole request silently. Apply the others (one savepoint per action
   already exists) and return every refusal plus the cut's state after (`now`).
4. `decide` refusals on one action must not drop the cut's other decisions (seen on cut 40).
5. Wrong `merge` format: refuse with the expected shape instead of `KeyError: 0`.
6. A `background: true` flag on a names `remove` for a cropped classmate, so the split guard does not demand
   `not_a_person`.
7. Compare by `xyxy` is remembered for a box later resized onto the same rectangle (IoU ≥ 0.9).

Tests: `tests/test_review_agent_mcp.py`, `tests/test_review_agent.py`.

---

## Docs to update with the code

- `docs/review-agent.md`: guard table (B2 guard, C1 continuity, B4 ownership), the `left` label, the worklist
  sources.
- `scripts/review-agent/omp/REVIEWER.md` and the Hermes/OMP instructions: scene check before following
  `attribution_said`; `focus` with a cut range.
- AGENTS.md: the review-agent bullet (new label source, new job kind `second_ear`, new topic rule), and the
  inference-deployment note for A2.
- `docs/autopilot/HARNESS.md`: decision log entries for A4, B1, D1-D3, and a progress-log line.

## Reload after the change (on chopper)

- `video-analyzer`: API, MCP-facing routes, gates, worklist.
- `inference-worker`: A2, A3, A4, B2 prompt, C2, C3, D1. This is a shared-module change (`job_kinds.py` for
  `second_ear`, `db.py` for `line_hearings`), so rebuild `aux-worker` and `audio-worker` too.
- `aux-worker`: B3 `second_ear`.
- Check `jobs` for `running` rows before recreating a worker.

## Acceptance

1. All test suites pass: the backend tests in Docker (see the memory note on the test setup) and
   `frontend` `tsc`.
2. Live check on an episode that is **not** in a sequence (never test on sequenced cuts). Prepare it, then run
   the review agent session on 60 cuts. Compare with Ep 5 cuts 2-60:
   - tool calls per cut: Ep 5 ≈ 5;
   - Target-frame items that were only a rename: Ep 5 ≈ 40%; expect 0;
   - consistency jobs failed on stale beats: expect 0;
   - text jobs waiting behind a visual batch: expect none;
   - speakers given to an absent character that reach the review: expect 0;
   - gate vs worklist differences: expect 0.

   Write the numbers into the HARNESS progress log.
