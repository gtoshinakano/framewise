# The auxiliary GPU (RTX 4060 Ti)

Chopper has two GPUs. The **R9700** runs Qwen4 alone through its standalone service (`docs/qwen4-setup.md`). The **RTX 4060 Ti** (16 GB, CUDA) runs the small models that used to run on the CPU while Qwen4 stayed resident:

| worker | image (`Dockerfile.cuda` stage) | models on the RTX |
|---|---|---|
| `audio-worker` (`compose.audio.cuda.yml`) | `framewise-audio-cuda:local` (`audio`) | Qwen3-ASR with forced alignment, pyannote Community-1, voice embeddings (transcription, voice samples, voice resolver) |
| `aux-worker` (`compose.aux.cuda.yml`, `app/aux_worker.py`) | `framewise-aux-cuda:local` (`aux`) | AniRef boxes, CCIP recognition, DWPose on Target frames (all `character_detect` jobs), point detection on double-click, keyframe DWPose and frame scoring, WeVisOne finding the subtitle strip (`subtitle_locate`) |

Only Qwen4 image analysis and text inference stay off this device (on the R9700). What still runs on the CPUs is model-free: ffmpeg decode and encode (prepare, hard cuts, previews, missed cuts, the subtitle strip scan), the ORB camera fit and the keyframe rules.

## Subtitle strip on the RTX (2026-12-15)

Stage 1 of the `subtitles` job used to run WeVisOne-4B in float32 on the inference worker's CPU: about 11 of the 12 threads and 19 GB of RAM for a few minutes, which froze the desktop. Now:

- A subtitle request also queues a `subtitle_locate` job (lane `aux`, resource `aux_gpu`, `app/subtitle_locate.py`), **only while an aux worker serves it** (`aux_state.serves`, the aux worker's heartbeat in `aux_worker_state`), and the `subtitles` job depends on it.
- The aux worker loads WeVisOne in bf16 on CUDA (`WEVISONE_DEVICE=cuda`, about 9 GB of VRAM), probes the 16 frames, saves the strip in `subtitle_bands` (input fingerprint and the video files' identity) and **releases the model** after the job, so it never sits beside the audio models. `aux_gpu` keeps it apart from audio and character detection; ComfyUI on the same card is not coordinated.
- The `subtitles` job takes the strip for its exact inputs, else the newest strip of the same video files (the transcript only picks the probe frames), and only scans and reads (Qwen4). Its run records `timings.located_on`.
- Graceful fallbacks: with no live aux worker no locate job is queued and the subtitle job locates in place on the CPU as before; a locate job left queued when the aux worker stops is claimed by the inference worker (`inference_worker.aux_pipelines`); a subtitle job queued without the step (before this change, or while the aux worker was down) hands it off when it starts and an aux worker serves (`Run.hand_off`: queues the locate job, waits for it, continues its run), and locates in place only once it has already waited for one. A failed locate cancels the subtitle job that waited for it (the Subtitle panel shows why).
- Verified live 2026-12-15 (Episode `26a4cfc0…`): the subtitle job that had frozen chopper handed off, WeVisOne found the strip on the RTX in 24.6 s (top 0.765, bottom 0.989, outlined), VRAM was back at 863 MiB afterwards, and reading went on with Qwen4 at ~92% CPU idle. No earlier CPU strip existed to compare.
- Turn it off: `AUX_WEVISONE_DEVICE=cpu` still runs the step in the aux worker, on its CPU.

## CPU safety net (2026-12-15)

Every Framewise container has a CPU ceiling and a lower scheduling weight than the desktop, so a CPU fallback can never take every core again: `video-analyzer` `cpus: ${API_CPUS:-8}`, `inference-worker` `${INFERENCE_CPUS:-6}` with `OMP_NUM_THREADS`/`MKL_NUM_THREADS` `${INFERENCE_CPU_THREADS:-4}`, `aux-worker` `${AUX_CPUS:-6}`, `audio-worker` `${AUDIO_CPUS:-6}` (chopper has 12 threads). `cpu_shares` is 512 for the inference worker and 768 for the others (the default is 1024).

## Scheduling

- `character_detect` is lane `aux`, and its resource is `aux_gpu`. The audio kinds (`transcribe`, `voice_sample`, `voice_resolver`) have `aux_gpu` and `audio`. None of them holds `gpu` any more, so they run beside Qwen4 visual and text work. Before this change they blocked all of it, because `job_scopes.conflict` treats `gpu` as exclusive.
- Two `aux_gpu` jobs never run together (`job_scopes.conflict`): the RTX holds one model set at a time. Both workers also take the `aux` device lock (`gpu_device.hold(device='aux')`, file `.aux-gpu.lock`), which is separate from the R9700's `.gpu.lock`.
- `gpu_device.audio_requested()` counts only audio kinds that need the main device, so none today. Audio no longer makes the text server yield.
- `compose.aux.cuda.yml` sets `CLAIM_AUX_LANE=0` and `POINT_DETECT_WORKER=0` on the inference worker. Without the aux worker the inference worker claims the lane itself, and the models run where its PyTorch can reach them (the CPU on chopper).

## Models stay loaded

The aux worker keeps one `BulkRuntime` for its whole life: AniRef, CCIP, DWPose and the gallery (cached by its evidence fingerprint) are loaded once and reused for every `character_detect` job. After each job only the per-job state is cleared (`BulkRuntime.release_job`); after an unexpected error the models are closed and reloaded for the next job. `AUX_KEEP_MODELS=0` restores one runtime per job. Measured before the change: a ~7 s Target-frames job spent ~4 s loading models.

## Configuration

`COMPOSE_FILE=compose.yml:compose.inference.rocm.yml:compose.aux.cuda.yml:compose.audio.cuda.yml`. `compose.audio.cuda.yml` replaces `compose.audio.rocm.yml`, because both define `audio-worker`. Also set `COMPOSE_PROFILES=inference,audio`.

| variable | default | meaning |
|---|---|---|
| `AUX_GPU_DEVICE` | `0` | NVIDIA device index or UUID (`nvidia-smi -L`) for both services |
| `AUX_CCIP_PROVIDER` | `torch-gpu` | CCIP's ONNX graph through PyTorch on CUDA (`torch-rocm` is the older name). onnxruntime's `CUDAExecutionProvider` refuses CCIP: a few shape nodes are placed on the CPU and the app disables CPU fallback |
| `AUX_DWPOSE_PROVIDER` | `CUDAExecutionProvider` | DWPose provider in the aux worker; the CPU stays as fallback for unsupported operators |
| `AUX_KEEP_MODELS` | `1` | The aux worker keeps one `BulkRuntime` (AniRef, CCIP, DWPose, gallery) loaded between jobs; `0` makes a fresh runtime per job |

onnxruntime-gpu 1.23.2 is the CUDA 12 / cuDNN 9 build. It loads the CUDA and cuDNN libraries installed by the CUDA 12.8 PyTorch wheels (`anime_models.preload_cuda`). DWPose provenance records the provider it really used.

Rebuild after changing an aux or audio module: `docker compose build aux-worker audio-worker && docker compose up -d aux-worker audio-worker`. These images do not need `/dev/kfd` and never touch the R9700.

## Keyframes on the RTX (2026-12-15)

Three pieces of the keyframe work run on this device instead of the CPUs:

| What | Where | How |
|---|---|---|
| DWPose of the keyframe analysis | `pose_service.py` thread of the aux worker | The inference worker (ROCm image, CPU onnxruntime) writes a `pose_requests` row and a lossless PNG in `/data/tmp`; the aux worker answers with the people. `RemotePose` falls back to the CPU model when the heartbeat is stale, the service runs on the CPU, or one request fails. About 0.15 s per frame including the PNG round trip against 0.53 s on the CPU; keypoints with a score over 0.3 agree to under 1 px. |
| Frame scoring of the keyframe selection | `keyframes.compare_torch` (`KEYFRAME_DEVICE=cuda`) | Same arithmetic as numpy, float64 sums of integers; 1,500 frames 31.7 s on the CPU, 8.9 s with the one-off torch start-up; the selected frames, reasons, events and score were identical on 6 of 6 real cuts. |
| Decode start | `keyframes.decoded(..., start)` | Seeks near the first wanted cut. Before, one job for a cut at minute 20 decoded 36,000 frames first (about 18 s, the same for every job of an episode). Verified frame by frame (ordinal, time, pixels) against a full decode. |

`keyframes` jobs are claimed by the aux worker's `keyframe-lane` thread; the API's media worker keeps them only while the
aux worker's heartbeat is stale. Not moved: the ffmpeg decode itself (no `video` capability in the container, so no NVDEC;
480p decodes at about 2,400 frames/s on the CPU), the ORB camera fit and the rules. Turn the pieces off with
`POSE_SERVICE_WORKER=0` or `KEYFRAME_DEVICE=cpu` on the aux worker.

## Checked on the RTX (2026-12-07)

The checks ran in a throwaway container with `--gpus device=0` and no `/dev/kfd`, on the real model files:
- CCIP (b36) loads in 5.2 s and embeds 16 crops in 0.68 s. Its embeddings match the CPU's: minimum cosine 1.0, largest difference 9e-5. The recognition thresholds therefore still apply.
- DWPose loads on `CUDAExecutionProvider` in 1.0 s, and one YOLOX detection on a 1080p frame takes 18 ms.
- AniRef loads on `cuda:0`.
- All three together hold about 380 MB of VRAM.

## Idle release (2026-12-17)

The RTX is shared with the script-writer project's ComfyUI (`~/app-projects/script-writer/services/comfyui`, port 8189),
where the review agent's ears (Whisper) and checks run. The aux worker kept AniRef, CCIP, the gallery and the Target
frames pose model loaded for its whole life: 5.2 GB idle against 0.7 GB freshly started, and Whisper ran out of memory
beside it. Now `aux_worker.release_when_idle` closes the kept `BulkRuntime` (which also empties PyTorch's CUDA cache)
after `AUX_IDLE_RELEASE_SECONDS` (default 300) without an aux job, and `point_detect.Detector` drops its AniRef after the
same time without a double-click. Batches keep the speed-up; the first job after a pause loads the models again (a few
seconds). `0` keeps them for the worker's life. Tests: `tests/test_aux_worker.py` (`IdleReleaseTest`).

## Room before an audio job (2026-12-17)

A transcription failed with "CUDA out of memory" while ComfyUI held 6.2 GB of cached models and the aux worker 9 GB.
Now the audio worker calls `aux_room.make_room(pipeline)` under the `aux` lock before every job: when the card has less
free memory than the job wants (`aux_room.NEEDS_MB`: transcription 8000 MB, the other audio kinds 3000; `AUX_ROOM_MB`
overrides), it asks each ComfyUI in `AUX_FREE_COMFYUI_URLS` (default the script-writer one, `http://192.168.0.6:8189`)
to unload its models (`POST /free`; they load again on next use) and writes `DATA_DIR/.aux-release-request`, which the
idle aux worker reads within 2 s to drop its kept models and PyTorch's cache (`aux_worker.release_on_request`, also
when no model is loaded). It then waits up to `AUX_ROOM_WAIT_SECONDS` (20) for the memory. It never fails a job: a card
still short is logged and the job runs. A ComfyUI prompt that is running keeps its memory until it ends. Tests:
`tests/test_aux_room.py`.

**The aux worker's own jobs (2026-12-23).** The aux worker never made room for itself: a `subtitle_locate` job failed
with "CUDA out of memory" while ComfyUI held 6.1 GB and WeVisOne had reached 9.1 GB during its load (a
`character_detect` failed the same way on 2026-12-22 beside ComfyUI's 13.8 GB). Now `aux_worker.make_room_for(pipeline,
runtime)` calls `aux_room.make_room` under the `aux` lock before every aux job, dropping the worker's own kept models in
place instead of writing the request file. `NEEDS_MB` has `subtitle_locate` 10500 and `character_detect` 3000. Because
ComfyUI can load a model between the check and WeVisOne's load, `subtitle_locate.process` makes room once more and
retries once after an out-of-memory error. Verified live: 8920 MB free → 10808 MB after ComfyUI's `/free`, strip
located on CUDA in 22.5 s.

## Voice track (2026-12-17)

The audio worker also runs the `vocals` job (`backend/app/vocal_track.py`): Mel-Band RoFormer fp32 (about 0.9 GB of weights) separates an episode's voices from its music and effects for the line editor's waveform. It holds `aux_gpu` like transcription, loads the model for the job and frees it after (`release_gpu`). On the CPU one 8 s window takes about 19 s, so it is only practical on the RTX; `VOCALS_DEVICE` overrides the device.
