# Standalone Qwen4

Framewise uses the persistent Qwen4 llama.cpp service for text, chat, first frames, keyframes, character profiles and subtitle reading. The service owns the model lifecycle. Framewise connects over HTTP and cancels individual requests through their connections.

On chopper the enabled user service is `qwen4-vulkan.service`, listening at `http://127.0.0.1:8087`. The inference worker uses host networking to reach it. Its image support is checked through authenticated `/props` requests.

Set these values in the ignored local `.env` file, then recreate the inference worker.

```dotenv
QWEN4_BASE_URL=http://127.0.0.1:8087
QWEN4_API_KEY=<the standalone service's API key>
QWEN4_SLOTS=1
QWEN4_CONTEXT_SIZE=32768
```

The slot count and context size must match the standalone server. The current service has one slot, so requests are serialized by llama.cpp. Framewise clamps visual parallelism to that slot count. The API key is supplied only to the inference worker. Runtime code also accepts `QWEN4_API_KEY_FILE` when the worker can read a mounted credential file.

Sequence prompts and chat budget the standalone context per server slot (`QWEN4_CONTEXT_SIZE / QWEN4_SLOTS`). With the current single slot they can use all 32768 tokens, including instructions and the answer. `TEXT_JOB_CONCURRENCY` controls worker threads and does not divide that slot's context a second time. Changing the worker setting alone does not require enlarging the model's context.

Qwen4 is the default text and visual engine. Earlier saved Qwen 3.6 selections and queued visual snapshots resolve to Qwen4. Existing analysis revisions retain their original model provenance. Qwen 3.6 is absent from the selectable engines and its model directories are no longer mounted into the worker.

Character detection uses AniRef on CPU and CCIP with ONNX Runtime's CPU provider. The inference and audio workers hide the GPU from PyTorch so auxiliary models can run while Qwen4 stays resident. CPU audio processing can take longer.

The Text engine panel shows the standalone connection status. Its unload button is disabled because systemd manages this service. A connection failure is reported as an error and retried on a later probe.

Verified on chopper on 2026-12-06. A live cut saved both visual stages in 32 seconds with the server already loaded. AniRef and CCIP ran on CPU. The standalone service required one restart after removing Qwen 3.6 so its automatic GPU placement could use the freed memory.
