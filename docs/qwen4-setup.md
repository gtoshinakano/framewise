# Standalone Qwen4

Framewise uses the persistent Qwen4 llama.cpp service for text, chat, first frames, keyframes, character profiles and subtitle reading. The service owns the model lifecycle. Framewise connects over HTTP and cancels individual requests through their connections.

On chopper the server at `http://127.0.0.1:8087` is, since 2026-12-10, Magnitude behind a llama-server-compatible proxy (see Magnitude below); before that it was the user service `qwen4-vulkan.service`, now disabled and kept for rollback. The inference worker uses host networking to reach it. Its image support is checked through authenticated `/props` requests.

Set these values in the ignored local `.env` file, then recreate the inference worker.

```dotenv
QWEN4_BASE_URL=http://127.0.0.1:8087
QWEN4_API_KEY=<the standalone service's API key>
QWEN4_SLOTS=4
QWEN4_CONTEXT_SIZE=131072
```

The slot count and context size must match the standalone server (see Four slots below). Framewise clamps visual parallelism to that slot count. The API key is supplied only to the inference worker. Runtime code also accepts `QWEN4_API_KEY_FILE` when the worker can read a mounted credential file.

Sequence prompts and chat budget the standalone context per server slot (`QWEN4_CONTEXT_SIZE / QWEN4_SLOTS`). With 131072 tokens over 4 slots each still gets 32768 tokens, including instructions and the answer. `TEXT_JOB_CONCURRENCY` controls worker threads and does not divide that slot's context a second time. Changing the worker setting alone does not require enlarging the model's context.

Qwen4 is the default text and visual engine. Earlier saved Qwen 3.6 selections and queued visual snapshots resolve to Qwen4. Existing analysis revisions retain their original model provenance. Qwen 3.6 is absent from the selectable engines and its model directories are no longer mounted into the worker.

Character detection uses AniRef on CPU and CCIP with ONNX Runtime's CPU provider. The inference and audio workers hide the GPU from PyTorch so auxiliary models can run while Qwen4 stays resident. CPU audio processing can take longer.

The Text engine panel shows the standalone connection status. Its unload button is disabled because systemd manages this service. A connection failure is reported as an error and retried on a later probe.

Verified on chopper on 2026-12-06. A live cut saved both visual stages in 32 seconds with the server already loaded. AniRef and CCIP ran on CPU. The standalone service required one restart after removing Qwen 3.6 so its automatic GPU placement could use the freed memory.

## GPU placement (2026-12-07)

The service lives outside this repository: the user unit `~/.config/systemd/user/qwen4-vulkan.service` runs `/models/video-analyzer/llamacpp-vulkan/llama-server` with only the RADV ICD (`VK_ICD_FILENAMES=.../radeon_icd.json`), so it sees the R9700 alone. Its placement flags are `--device Vulkan0 -ngl 999`; `-ngl auto --fit on` is no longer used. `--fit` chooses the layers from the VRAM that is free when the server starts. Started at boot, it put the whole model in pinned host memory: about 57 MB of VRAM was used and 32.8 GB of GTT, which also pushed the host into swap. The unit also waits for `network-online.target` and sleeps 10 s before starting.

With the fixed flags, all 42 layers load on `Vulkan0` (a 23.3 GB model buffer, plus about 3.5 GB of KV and compute buffers at `-c 262144`, about 31 GB in total). Only the 11 GB engram shard stays memory-mapped on the host (`--lazy-mode on`, `CPU_Mapped`). GTT falls to about 0.6 GB, and used host RAM drops from 42 GB to 5 GB.

To check the placement, compare VRAM with GTT:

```sh
cat /sys/class/drm/card1/device/mem_info_vram_used /sys/class/drm/card1/device/mem_info_gtt_used
```

VRAM should be around 30 GB and GTT under 1 GB. If GTT is large and VRAM nearly empty, the weights are on the host: restart the service. Start it once with `-lv 4` to see `load_tensors: ... Vulkan0 model buffer size` in `journalctl --user -u qwen4-vulkan.service`.

Measured after the change, with one slot and thinking off: about 1600 tokens/s on 2.6k-token prompts, 2600 tokens/s on 6k-token prompts, and 50–55 tokens/s decoding with MTP. The GPU is 75–90% busy and the server uses about 20% of one CPU core. That is about the same speed as from host memory (about 1500 and 58), so a single request is limited by the Vulkan compute, not by where the weights sit. More throughput comes from slots, since batched decoding shares the weight reads. The KV of this hybrid model is small: 262144 tokens take about 3.4 GB.

**Four slots (2026-12-07).** The unit now runs `-c 131072 --parallel 4 --kv-unified`, and `.env` has `QWEN4_SLOTS=4` and `QWEN4_CONTEXT_SIZE=131072`, so each text job still budgets 32768 tokens. `/props` and the log report `n_slots = 4, kv_unified = 'true'`. VRAM is 29.3 GB: 23.3 GB model, 3.5 GB context and 0.6 GB compute, with about 3 GB free. On 2.6k-token prompts with 400-token answers, one request took 9.3 s at 50 tokens/s. Four at once took 20.0 s, each generating at 21–24 tokens/s, 66 tokens/s in total. That gets the same work done about 1.85× faster, and `FRAME_PARALLEL`, `KEYFRAME_PARALLEL` and `TEXT_JOB_CONCURRENCY` take effect again (up to 4). Change the slot values in the unit and in `.env` together, then recreate the inference worker.

## Thinking that never answers

With thinking on, Qwen4 can spend more than 12k tokens reasoning and return an empty answer (`finish_reason=length`); a bigger token budget does not help. `inference_worker.chat_json` then retries the request with thinking off (the grammar still constrains the JSON) and records `usage.thinking_fallback`. Seen on Episode 4 speaker attribution, 2026-12-07.

## Magnitude (2026-12-10)

Qwen4 is now served by Magnitude (`magnitude serve`, user unit `magnitude.service`, loopback port 10100, API under `/inference/v1`) with a small proxy on `:8087` (`qwen4-proxy.service`). Both live outside this repository in `~/server-setup/magnitude/`, whose README has the details, the measurements and the rollback (`systemctl --user disable --now qwen4-proxy magnitude && systemctl --user enable --now qwen4-vulkan`). Framewise's settings did not change: same URL, key, `QWEN4_SLOTS=4` and `QWEN4_CONTEXT_SIZE=131072`.

What the proxy does for Framewise: it checks the same Bearer key, answers `/props` itself (Magnitude has none) with `modalities.vision`, fills in the `model` field Magnitude requires, turns `chat_template_kwargs.reasoning_effort: none` into `off` (Qwen4's template rejects `none`; Framewise already sends `off` for Qwen4) and a top-level `off` into `none`, streams answers through, and closes the upstream request when a client disconnects (Magnitude then stops generating). Magnitude reads the GGUF and `mmproj` in `/models/video-analyzer/qwen4-unsloth` in place.

Configuration (`~/.magnitude/config.json`): the R9700 only (automatic mode picked the RTX 4060 Ti), context 128K (its default of 512K put about 11 GB in system RAM), automatic updates off, model store `/models/magnitude`, and **no drafter**. Measured on 2026-12-10: no drafter gives about 97 tok/s for one request and about 197 tok/s total for four at once. Magnitude's own DFlash2 drafter gave 41-85 tok/s alone and no gain from four requests, and the built-in MTP heads gave about 80 tok/s. The old llama-server decoded about 63 tok/s alone (its logs) and about 66 tok/s total for four (2026-12-07 bench with 2.6k-token prompts; Magnitude was measured with short prompts). Placement is about 24.5 GB VRAM and 2 GB GTT.

Verified with Framewise's own `chat_json` inside the inference worker: a JSON schema with thinking off and on, and a picture, through `:8087`. Results record `model_variant: qwen4`, and the llama.cpp-style `timings` statistics arrive as before. The worker reported "Standalone Qwen4 connected". No full visual job has run on Magnitude yet.

Magnitude loads the model on the first request after it starts (about 20 s) and unloads it after an hour without requests. Never run another LLM server beside it: on 2026-12-10 its background speed measurement, together with the old server (which had fallen back to about 28 GB of GTT), ran the host out of memory and the kernel killed the old server.

## Radiance and eight slots (2026-12-23)

Radiance now serves Qwen4 behind the same proxy on `:8087` (`~/server-setup/radiance/README.md`: `SEQS=8`, `CTX=262144`, about 957K tokens of shared i8 KV; Magnitude stays the rollback). Framewise was raised to match it in `.env`, and the inference worker was recreated:

```
QWEN4_SLOTS=8              # cap for every stage below (frame_model.workers / clamp_parallel)
QWEN4_CONTEXT_SIZE=262144  # / slots = 32768 tokens per text request, as before
FRAME_PARALLEL=8           # first frames at once, across cuts
KEYFRAME_PARALLEL=4        # keyframe windows at once inside one cut (a 15-frame cut has 4 windows)
SUBTITLE_READ_PARALLEL=8
TEXT_JOB_CONCURRENCY=4     # one slot stays reserved for chat, so 3 text jobs at once
```

Raise `QWEN4_CONTEXT_SIZE` together with `QWEN4_SLOTS`, because `text_context_limit` divides one by the other. Radiance measured 340 tok/s for one request and 665 tok/s in total for four. Eight at once was **not measured**, and no full visual job has run with these values yet. The keyframe stage still works on one cut at a time (`keyframe_analysis.stage`), so `KEYFRAME_PARALLEL` above 4 gains nothing. **When rolling back to Magnitude**, set `QWEN4_SLOTS=4`, `QWEN4_CONTEXT_SIZE=131072`, `FRAME_PARALLEL=4`, `KEYFRAME_PARALLEL=2`, `SUBTITLE_READ_PARALLEL=4`, `TEXT_JOB_CONCURRENCY=2` and recreate the inference worker.

## Text beside picture work (2026-12-24, EP5_FIXES A2)

On the standalone server a visual job no longer keeps text off it: `local_text_runtime.gpu_work_needed` holds the
device only for a job whose kind really needs it (`Kind.needs_device`), so text lanes and chat keep running while a
visual batch runs. A visual stage then leaves one slot per running or queued text job (`text_reserve`, at most
`TEXT_JOB_CONCURRENCY`, so 4 of Radiance's 8) and never drops below two picture requests (`clamp_parallel`). On Ep 5 a
visual batch held text jobs (beats, reviews, Cut summaries) for its whole length; with these settings they run beside it.
Throughput on Ep 6 is to be measured in the live run (HARNESS.md progress log).
