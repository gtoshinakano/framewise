# The auxiliary GPU (RTX 4060 Ti)

Chopper has two GPUs. The **R9700** runs Qwen4 alone through its standalone service (`docs/qwen4-setup.md`). The **RTX 4060 Ti** (16 GB, CUDA) runs the small models that used to run on the CPU while Qwen4 stayed resident:

| worker | image (`Dockerfile.cuda` stage) | models on the RTX |
|---|---|---|
| `audio-worker` (`compose.audio.cuda.yml`) | `framewise-audio-cuda:local` (`audio`) | Qwen3-ASR with forced alignment, pyannote Community-1, voice embeddings (transcription, voice samples, voice resolver) |
| `aux-worker` (`compose.aux.cuda.yml`, `app/aux_worker.py`) | `framewise-aux-cuda:local` (`aux`) | AniRef boxes, CCIP recognition, DWPose on Target frames (all `character_detect` jobs), point detection on double-click |

The keyframe stage's DWPose still runs on the inference worker's CPU (about 3 s per cut). Subtitle locating (WeVisOne) also stays on the inference worker.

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

## Checked on the RTX (2026-12-07)

The checks ran in a throwaway container with `--gpus device=0` and no `/dev/kfd`, on the real model files:
- CCIP (b36) loads in 5.2 s and embeds 16 crops in 0.68 s. Its embeddings match the CPU's: minimum cosine 1.0, largest difference 9e-5. The recognition thresholds therefore still apply.
- DWPose loads on `CUDAExecutionProvider` in 1.0 s, and one YOLOX detection on a 1080p frame takes 18 ms.
- AniRef loads on `cuda:0`.
- All three together hold about 380 MB of VRAM.
