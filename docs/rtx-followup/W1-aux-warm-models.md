# W1: keep the aux worker's detection models loaded between jobs

**Goal:** the aux worker (RTX) loads AniRef, CCIP, DWPose and the gallery once and reuses them for every
`character_detect` job. Today `inference_worker.run_character_detection` makes a new `BulkRuntime` per job and closes
it, so each ~7 s job spends ~4 s reloading models. The inference worker keeps its old behaviour.
**Model note:** you are a local model. Follow the steps in order. Do not redesign anything. Change only the files named.

## Read first (only these)
- `backend/app/anime_bulk.py:68-110`: `BulkRuntime` (models, gallery cache, per-job dicts `prepared_frames`, `inputs`, `close`).
- `backend/app/inference_worker.py:1179-1191`: `run_character_detection`.
- `backend/app/aux_worker.py`: the whole file (about 70 lines).
- `backend/app/target_characters.py:299-309`: `_pose_model` stores DWPose on the runtime as `runtime.target_pose`.
- `tests/test_aux_worker.py`: existing tests; copy their style.

## Steps
1. In `backend/app/anime_bulk.py`, class `BulkRuntime`, add a method below `get_gallery`:
   ```python
   def release_job(self):
       """Forget per-job state but keep the loaded models and the gallery cache (the aux worker reuses them)."""
       self.prepared_frames.clear()
       self.inputs.clear()
   ```
2. In the same class, in `close()`, add `self.__dict__.pop('target_pose', None)` right after the line
   `self.detector = self.embedder = self.gallery = None`, and add `self.gallery_project = None` on the next line.
3. In `backend/app/inference_worker.py`, change `run_character_detection` to:
   ```python
   def run_character_detection(job_id, owner, payload, episode_id, runtime=None):
       """First-frame boxes and recognition (anime_bulk) or Target frames (target_characters) for one claimed job.

       With ``runtime`` (the aux worker's long-lived BulkRuntime) the models stay loaded after the job; without it a
       runtime is made for this job and closed afterwards.
       """
       from . import anime_bulk
       anime_runtime = runtime or anime_bulk.BulkRuntime()
       try:
           ...unchanged body...
       finally:
           if runtime is None:
               anime_runtime.close()
           else:
               anime_runtime.release_job()
           worker.sweep_character_frames({episode_id}, include_stopping=False)
   ```
   Keep the body inside `try` exactly as it is now.
4. In `backend/app/aux_worker.py`:
   - add `import os` and `from . import anime_bulk` (with the other imports, same style);
   - add a module constant under `log = ...`:
     `KEEP_MODELS = os.environ.get('AUX_KEEP_MODELS', '1') != '0'`
   - change `def run(job_id, owner):` to `def run(job_id, owner, runtime=None):` and pass `runtime` on as the last
     argument of `inference_worker.run_character_detection(...)`;
   - in `main()`, before `while True:`, add
     `runtime = anime_bulk.BulkRuntime() if KEEP_MODELS else None` and a log line
     `log.info('Aux worker keeps its models loaded between jobs: %s', KEEP_MODELS)`;
   - in `main()` call `run(job_id, owner, runtime)`;
   - in `main()`, in the inner `try` around `run(...)`, add after the existing
     `except (inference_worker.SummaryCancelled, worker.LeaseLost):` block a new block:
     ```python
     except Exception:
         if runtime is not None:
             runtime.close()  # a failure may leave a model in a bad state: load fresh models for the next job
         raise
     ```
   - update the module docstring with one sentence: the models stay loaded between jobs (`AUX_KEEP_MODELS=0` turns it off).
5. In `compose.aux.cuda.yml`, under `aux-worker` → `environment`, add `AUX_KEEP_MODELS: ${AUX_KEEP_MODELS:-1}` after the
   `POINT_DETECT_DEVICE` line.
6. In `docs/aux-gpu.md`, add a short paragraph (3–4 lines) "Models stay loaded": the aux worker keeps one `BulkRuntime`
   for its whole life (AniRef, CCIP, DWPose, gallery cached by its evidence fingerprint); after each job only per-job
   state is cleared (`release_job`); after an unexpected error the models are closed and reloaded; `AUX_KEEP_MODELS=0`
   restores one runtime per job. Measured before the change: ~7 s per Target-frames job, of which ~4 s model loading.
   Add `AUX_KEEP_MODELS` to its configuration table if it has one.
7. Add tests to `tests/test_aux_worker.py` (same class, same style as the existing tests, use `unittest.mock`):
   - `test_release_job_keeps_models_and_forgets_job_state`: a `BulkRuntime()` with `detector`, `embedder`, `gallery`
     set to sentinel `object()`s and `prepared_frames={'j': 1}`, `inputs={'j': 2}`; after `release_job()` the three
     models are the same objects and both dicts are empty.
   - `test_close_forgets_the_pose_model`: `runtime.target_pose = object()`; after `close()`, `hasattr(runtime, 'target_pose')` is False and `runtime.detector` is None.
   - `test_given_runtime_is_reused_not_closed`: patch `app.target_characters.process` and
     `app.worker.sweep_character_frames` with mocks; `runtime = Mock()`; call
     `inference_worker.run_character_detection('j', 'o', {'workflow': 'target_frames_v1'}, 'e', runtime)`; assert
     `process` was called with `('j', 'o', runtime)`, `runtime.release_job` called once, `runtime.close` not called.
   - `test_without_runtime_a_fresh_one_is_closed`: patch `app.anime_bulk.BulkRuntime` with a Mock class and the same
     two functions; call without `runtime`; assert the instance's `close` was called once and `release_job` was not.
   - `test_aux_run_passes_the_runtime_on`: follow the existing `test_dispatch_runs_bulk_workflows_and_fails_the_older_matcher`;
     check `aux_worker.run(job_id, owner, runtime)` calls `inference_worker.run_character_detection` with `runtime` as last argument.
   Import paths: look at how the existing tests import (`from app import ...`) and do the same.
8. Run the tests (from the worktree root):
   `R=$PWD bash /tmp/claude-1000/s/609015729901/scratchpad/runtests.sh tests.test_aux_worker tests.test_anime_bulk tests.test_target_characters`
   Fix every failure before the next step.

## Do not
- Do not edit `backend/app/inference_worker.py` outside `run_character_detection`. Another agent (W2) edits `chat_json` in the same file.
- Do not edit `AGENTS.md`, `job_kinds.py`, `gpu_device.py` or any Dockerfile.
- Do not run `docker compose` build/up/restart, and do not touch the running services or the GPU.
- Do not commit to any branch other than the current one. Do not push. Do not merge. Do not install packages.

## Done when (check every line)
- [ ] The test command in step 8 passes.
- [ ] `run_character_detection` without `runtime` behaves exactly as before (closes its runtime).
- [ ] The aux worker creates one `BulkRuntime` and reuses it; `AUX_KEEP_MODELS=0` gives `None`.
- [ ] `compose.aux.cuda.yml` and `docs/aux-gpu.md` updated.

## Report
Write `.orch/reports/w1.md` (create the folder), at most 30 lines: what you built (files), what you could not do and
why, the commands you ran and their result (pass/fail), anything the reviewer must look at.
Then commit your work on the current branch with the message `W1: keep aux detection models loaded`
(never `git add` the report or anything under `.orch/`, not even with `-f`).
