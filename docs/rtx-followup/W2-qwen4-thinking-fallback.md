# W2: retry without thinking when the reasoning used the whole token budget

**Goal:** when the local model (Qwen4) answers with empty content and `finish_reason == 'length'` while thinking is on,
`inference_worker.chat_json` asks again **with thinking off** instead of repeating the same request. Live evidence
(2026-12-07, Episode 4 speaker attribution): 7 of 13 windows failed 3 times with
`Rejected local response (attempt n/3, finish_reason=length): response was empty`; the job took 108 min instead of ~6.
Doubling `max_tokens` to 12288 (already done on retry) did not help: the reasoning is longer than that.
**Model note:** you are a local model. Follow the steps in order. Do not redesign anything. Change only the files named.

## Read first (only these)
- `backend/app/inference_worker.py:291-480`: `chat_json`. Note `payload['chat_template_kwargs'] = local_text_runtime.thinking_kwargs(thinking)` (about line 328) and the `except (KeyError, IndexError, ...)` retry branch (about lines 462-480).
- `backend/app/local_text_runtime.py:125-137`: `thinking_kwargs(enabled)`.
- `tests/test_local_text.py:140-175`: how a test fakes the local server (`patch.object(local_text_runtime, 'runtime', model)`, `patch.object(inference_worker, 'request_json', side_effect=respond)`). Copy this pattern.

## Steps
1. In `chat_json`, inside the `except (KeyError, IndexError, TypeError, json.JSONDecodeError, ValueError) as exc:` branch,
   right after the existing `log.warning("Rejected %s response ...")` call and **before** `if attempt < attempts - 1:`, add:
   ```python
   finish = locals().get('choice', {}).get('finish_reason') if isinstance(locals().get('choice'), dict) else None
   if (provider == 'local' and thinking and last_error == 'response was empty' and finish == 'length'
           and (payload.get('chat_template_kwargs') or {}).get('enable_thinking')):
       # The reasoning used the whole budget and no answer was written (Qwen4 does this on long inputs): a bigger
       # budget did not help, so the next attempts answer without thinking. The grammar still constrains the JSON.
       log.warning('%s: the reasoning used all %s tokens without an answer; asking again without thinking', provider, payload.get('max_tokens'))
       payload['chat_template_kwargs'] = local_text_runtime.thinking_kwargs(False)
       if usage_out is not None:
           usage_out['thinking_fallback'] = True
   ```
   Do not change anything else in `chat_json`.
2. Add a test class `ThinkingFallbackTest(unittest.TestCase)` in a **new file** `tests/test_thinking_fallback.py`. Look at the
   top of `tests/test_local_text.py` for the imports and any setup it needs (database setup is not needed if you call
   `chat_json` directly). Tests:
   - `test_empty_length_answer_with_thinking_retries_without_thinking`: replies = first
     `{'choices': [{'message': {'content': ''}, 'finish_reason': 'length'}], 'usage': {}}`, then
     `{'choices': [{'message': {'content': '{"a": "x"}'}, 'finish_reason': 'stop'}], 'usage': {}}`. Call
     `inference_worker.chat_json('', 'system', {'e': 1}, (), provider='local', thinking=True, usage_out=usage, validator=lambda o: o)`.
     Assert the result's first element is `{'a': 'x'}`, the first request had `chat_template_kwargs['enable_thinking']` True,
     the second False, and `usage['thinking_fallback']` is True.
   - `test_empty_length_answer_without_thinking_keeps_the_settings`: same replies, `thinking=False`; both requests have
     `enable_thinking` False and `'thinking_fallback' not in usage`.
   - `test_truncated_json_with_thinking_keeps_thinking`: first reply content `'{"a": '` with `finish_reason` `'length'`
     (not empty: truncated), then a good reply; with `thinking=True` the second request still has `enable_thinking` True.
   For the fake runtime copy `tests/test_local_text.py:153-154` (`model = Mock(); model.ensure...; model.variant = ...; model.request.side_effect = ...`).
   Use `patch.object(local_text_runtime, 'selected_variant', return_value='qwen4')` so `thinking_kwargs` takes the Qwen4 branch, and
   `patch.object(inference_worker, 'retry_delay')` only if a retry sleeps (check the code; the JSON retry path does not sleep).
3. Run (from the worktree root):
   `R=$PWD bash /tmp/claude-1000/s/609015729901/scratchpad/runtests.sh tests.test_thinking_fallback tests.test_local_text tests.test_speaker_attribution`
   Fix every failure before the next step.
4. In `docs/qwen4-setup.md`, add a short paragraph (3–4 lines) "Thinking that never answers": with thinking on, Qwen4 can
   spend more than 12k tokens reasoning and return an empty answer (`finish_reason=length`); `chat_json` then retries with
   thinking off and records `usage.thinking_fallback`. Seen on Episode 4 speaker attribution, 2026-12-07.

## Do not
- Do not edit `backend/app/inference_worker.py` outside `chat_json`. Another agent (W1) edits `run_character_detection` in the same file.
- Do not edit `speaker_attribution.py`, `local_text_runtime.py`, `AGENTS.md`, compose files or Dockerfiles.
- Do not send requests to the real Qwen4 server, do not run `docker compose` build/up/restart, do not queue jobs.
- Do not commit to any branch other than the current one. Do not push. Do not merge. Do not install packages.

## Done when (check every line)
- [ ] The test command in step 3 passes.
- [ ] Only an empty answer with `finish_reason == 'length'` and thinking on turns thinking off; a truncated non-empty answer does not.
- [ ] `docs/qwen4-setup.md` has the paragraph.

## Report
Write `.orch/reports/w2.md` (create the folder), at most 30 lines: what you built (files), what you could not do and
why, the commands you ran and their result (pass/fail), anything the reviewer must look at.
Then commit your work on the current branch with the message `W2: retry without thinking when reasoning eats the budget`
(never `git add` the report or anything under `.orch/`, not even with `-f`).
