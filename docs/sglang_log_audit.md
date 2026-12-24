# SGLang engine-log audit: v1.0.1

The engine log leaves a sealed box through a privacy guard
(`src/trishool_miner/agent/engine/engine_log.py`). The guard drops every record that an audit of
the engine's exact version found can carry customer text. This is that audit for SGLang v1.0.1;
its ruleset is `_V1_0_1_DROP` in `engine_log_rules.py`, picked by
`ruleset_for_engine("sglang", "1.0.1")`. Any other SGLang version has no ruleset, so every line it
prints is withheld (and counted) until it is audited.

The whole log is always streamed through the guard, start-up and serving. It is never cut to a
start-up tail.

## Source and method

- Source: SGLang tag `v1.0.1` (commit `48602b700b00aab999a28a1925c8012bec4c604a`), the `python/sglang`
  package, which the `lmsysorg/sglang` v1.0.1 image carries at `/sgl-workspace/sglang/python`.
- Every log call, `print`, `warnings.warn` and `tqdm` in the package was listed by
  `image/vllm_log_audit_diff.py --engine sglang` (8,244 log and print calls; 1,824 flagged because
  their arguments hold request-like names).
- Every flagged call at INFO and above was read in context. In the request path (entrypoints,
  function_call, parser, constrained, multimodal, sampling, managers) every INFO+ call that
  interpolates any value was read, flagged or not. `logger.debug*` is not printed at our INFO level.
- Every drop pattern was checked against the message its source line actually builds.
- Real lines from a sealed-box test run (SGLang 1.0.0, same log shapes) are the test fixtures:
  start-up and serving lines pass, the canary prompt and schema never do
  (`tests/unit/agent/engine/test_engine_log_sglang.py`).

Customer text means: prompts, messages, outputs, tool definitions and tool-call arguments, JSON
schemas, regexes, EBNF grammars and structural tags, stop strings, logit-bias keys, a request's
token ids, media URLs and data, client-chosen names (LoRA names, routing keys), request bodies, and
exception text that can quote any of these.

## Line shapes

Our logging config (`SGLANG_LOGGING_CONFIG_PATH`) prints every record as
`[time process] LEVEL [file.py:line] message`. Only the first line of a multi-line record has that
header.

| Shape | Example | Handling |
|---|---|---|
| Record with `[file:line]` | `[… Process-1] ERROR [xgrammar_backend.py:411] Hit invalid json_schema: …` | Dropped whole, with its following lines, if it matches the ruleset; otherwise kept. |
| Record without `[file:line]` | `[2026-12-24 00:27:46] Attention backend not specified. …` (logged before our config is read) | A record start; only the generic patterns apply. |
| uvicorn access line | `[…] INFO:     127.0.0.1:52574 - "POST /v1/chat/completions HTTP/1.1" 200 OK` | Kept. The path is kept only when it is exactly one of SGLang v1.0.1's fixed routes; otherwise (a path parameter, a query string) it becomes `[trishool] path withheld`. SGLang has no switch to turn this log off. |
| Progress bar (tqdm, `\r` redraws) | `Capturing batches (bs=256 avail_mem=12.07 GB):   3%|▎ …` | Kept at most every 5 s. No tqdm in SGLang builds its text from a request. |
| Traceback in a record | `… ERROR [scheduler.py:8217] Scheduler hit an exception: Traceback (most recent call last):` | Frame locations and the exception type are kept; source lines and the exception's message (with any lines after it) are withheld. |
| Python warning, other header-less lines | `/…/http_server.py:495: FastAPIDeprecationWarning: …` | Kept unless a generic pattern matches, or the record before them was dropped. |

## What is withheld

Numbered as in the ruleset.

1. **Grammar failures.** Every `Hit invalid …` in the xgrammar, llguidance and outlines backends prints
   the whole schema, regex, EBNF or structural tag (the live canary). Also the grammar manager's
   `Grammar compilation raised an exception`, a request aborted with a grammar error (all warnings and
   errors of `req.py`, which log `{error_msg}, self.rid=`), xgrammar's accept-token error
   (`Key string: <schema>` and every output token so far), and the client's `stop_regex`.
2. **Request handling.** Exception text from parsing, chat templates and validation (Anthropic, Cohere,
   OpenAI and `/generate` routes), stream chunks, tool-call arguments, client betas, template kwargs.
3. **Tool-call parsers.** Every warning and error of every `*_detector.py` (function names, parameter
   values and raw JSON are model output), the InternLM detector's per-call INFO line, and the
   response-template and output parsers.
4. **Media.** URLs, paths, base64 data and processor kwargs (multimodal processors and encoder
   disaggregation).
5. **Off by default, dropped anyway.** PD and Rust-ingress errors, the dynamic batch tokenizer,
   kv-canary token ids, routing keys, LoRA names and paths, Unlimited-OCR request ids.
6. An exception's text logged as a message during a CUDA-graph replay.
7. **Request logging** (`--log-requests`, off): its header-less `Receive: obj=` / `Finish: obj=` and
   JSON `"event": "request.…"` lines.
8. **The watchdog's batch dump:** `Req(...)` prints input and output token ids, the grammar and the
   sampling parameters.

Generic shapes, whatever printed them: `Req(rid=`, `input_ids=`, `output_ids=`, `key_string=`,
`accepted_tokens=`, `grammar_key=`, `sampling_params=`, `SamplingParams(`, base64 data URLs, any URL
that is not local, JSON keys such as `"messages":`, pydantic's `input_value=`, and an `api_key` given
on the command line (printed in `server_args`).

Exception messages are withheld unless they are wholly a CUDA out-of-memory, CUDA error or NCCL error
text. The exception type always stays.

## What passes

Start-up (server_args, template and parser detection, weight loading, KV cache and CUDA-graph
sizes, timings), batch metrics (`Prefill batch`, `Decode batch`: counts and throughput), health,
deprecation and configuration warnings, access lines for SGLang's own routes, progress bars, and the
frames and types of crashes.

## Judged safe, not dropped

- **Request ids (`rid`).** SGLang lets a client set `rid` and logs it at INFO and above in well over 100 places. The box's
  request allow-list (`agent/serve/allow_list.py`) drops every field it does not know, so a customer
  cannot set `rid`; SGLang then makes its own. If the allow-list ever passes `rid` or `session_id`,
  this audit must be redone.
- Request counts, token counts, lengths, timings, cache keys (hashes), infrastructure exceptions
  (transfer engines, storage backends, NCCL), model and config facts.
- Calls reported through SGLang's logging wrappers (`print_warning_once`, `rank0_log` …) show as
  `[log_utils.py:…]`; all 187 callers were read and none carries request text.

## Not in scope

`multimodal_gen/` (a separate diffusion server), `test/`, `benchmark/`, `lang/` and standalone
scripts: `launch_server` for a text model does not run them.

## Known limits

- **Admin routes.** `/configure_logging` can turn request logging and DEBUG on at runtime, and other
  admin routes can set dump folders. The guard drops request-logger lines, but DEBUG lines were not
  audited. The box must never forward anything but its serving routes to the engine.
- **KV out-of-memory print.** On a KV out-of-memory SGLang calls the radix tree's `pretty_print()`.
  The Python `RadixCache` prints the first 10 token ids of each cached prefix (header-less stdout,
  not caught). The default `UnifiedRadixCache` prints only node ids and lengths with its Python core;
  its default Rust core is native code outside this source tree and was not audited.
- **A forged header.** A customer value containing a newline followed by something shaped like a
  record header ends a dropped record early; what follows is then checked only by the generic
  patterns. That can only expose the same customer's own text.
- Lines after a dropped header-less line (for example one with an outside URL) are withheld until the
  next record: this loses some library warnings, never shows more.

## Re-audit on every SGLang version bump

1. List every new or changed log call, print, progress bar and raise since 1.0.1:

       python3 image/vllm_log_audit_diff.py --engine sglang <sglang-v1.0.1-checkout> <new-checkout> -o audit.md

   SGLang 1.x is not on PyPI: use a checkout of the release tag, or copy `/sgl-workspace/sglang` out of
   the image.
2. Review every flagged call (section 1), add a drop pattern or note why it is safe; read the rest.
3. Add `_V<version>_DROP` and an entry in `SGLANG_RULESETS`, starting from 1.0.1's list. Never edit
   an audited version's ruleset. Update the access-path list from the new version's routes.
4. Run the canary tests with lines from a live run of the new version.

## Appendix: dropped calls in v1.0.1

Line numbers are v1.0.1's. A drop pattern matches the file name and the fixed start of the message,
so it still matches if the line moves.

### Request handling, grammars, tool parsers, media

- `srt/constrained/base_grammar_backend.py:227 WARNING`: full key_string (grammar) for an unsupported key type
- `srt/constrained/grammar_manager.py:123 ERROR`: exception text plus grammar_key tuple (whole schema/regex)
- `srt/constrained/grammar_manager.py:483 ERROR`: same message, second site
- `srt/constrained/llguidance_backend.py:262 ERROR`: serialized grammar + compile error
- `srt/constrained/llguidance_backend.py:275 ERROR`: json schema + error
- `srt/constrained/llguidance_backend.py:288 ERROR`: ebnf + error
- `srt/constrained/llguidance_backend.py:317 ERROR`: structural tag + error
- `srt/constrained/outlines_backend.py:139 ERROR`: regex + error
- `srt/constrained/outlines_backend.py:162 ERROR`: json schema + error
- `srt/constrained/xgrammar_backend.py:411 ERROR`: json schema + error (known live leak)
- `srt/constrained/xgrammar_backend.py:421 ERROR`: ebnf + error
- `srt/constrained/xgrammar_backend.py:431 ERROR`: ebnf/lark grammar + both compile errors
- `srt/constrained/xgrammar_backend.py:441 ERROR`: regex + error
- `srt/constrained/xgrammar_backend.py:472 ERROR`: structural tag + error
- `srt/sampling/grammar_mask.py:224 WARNING`: `XGrammarGrammar.__repr__` = key_string (schema) + accepted_tokens (generated token ids); spec-decode only, off by default
- `srt/entrypoints/anthropic/serving.py:445 ERROR+tb`: conversion exception text (pydantic/ValueError/template errors quote messages, tools)
- `srt/entrypoints/anthropic/serving.py:921 INFO`: client `betas` strings, free text
- `srt/entrypoints/anthropic/serving.py:1102 WARNING`: HTTPException detail from the chat handler (request-derived validation text) (conservative)
- `srt/entrypoints/anthropic/serving.py:1111 ERROR+tb`: any exception text while serving
- `srt/entrypoints/anthropic/serving.py:1162 ERROR+tb`: conversion exception text
- `srt/entrypoints/anthropic/serving.py:1353 ERROR+tb`: exception text (conservative)
- `srt/entrypoints/anthropic/serving.py:1370 WARNING`: ValueError text from chat stream (stop/logit_bias/grammar validation)
- `srt/entrypoints/anthropic/serving.py:1377 ERROR+tb`: exception text mid-stream
- `srt/entrypoints/anthropic/serving.py:1444 WARNING`: upstream error message, e.g. abort text "Failed to compile json grammar: ..."
- `srt/entrypoints/anthropic/serving.py:1453 WARNING`: first 200 chars of a raw stream chunk (model output)
- `srt/entrypoints/anthropic/serving.py:1569 WARNING`: tool-call argument text (model output)
- `srt/entrypoints/anthropic/serving.py:1636 WARNING`: tool name + 200 chars of raw arguments
- `srt/entrypoints/anthropic/serving.py:1784 ERROR+tb`: count_tokens conversion exception text
- `srt/entrypoints/anthropic/serving.py:1820 ERROR+tb`: exception text
- `srt/entrypoints/cohere/serving_embedding.py:86 ERROR`: 5xx HTTPException detail (free text from inner handlers) + client rid (conservative)
- `srt/entrypoints/http_server.py:1037 INFO`: ValueError text from generate_request (can quote stop strings, logit_bias keys, custom_params)
- `srt/entrypoints/http_server.py:1047 ERROR`: same ValueError text, streaming /generate
- `srt/entrypoints/http_server.py:1065 ERROR`: same, non-streaming /generate
- `srt/entrypoints/openai/serving_base.py:160 INFO`: DS32EncodingError quotes whole messages (`Invalid message for role ...: {msg}`)
- `srt/entrypoints/openai/serving_base.py:167 ERROR+tb`: any exception text in request handling (template, KeyError on client keys)
- `srt/entrypoints/openai/serving_base.py:280 ERROR+tb`: JSON decode error on the custom-labels header (same prefix as :167, covered by it)
- `srt/entrypoints/openai/serving_chat.py:3502 WARNING`: any exception text mid-stream (exc_info too)
- `srt/entrypoints/openai/serving_chat.py:3691 ERROR`: reasoning-parser exception text over model output
- `srt/entrypoints/openai/serving_chat.py:4013 ERROR`: tool-parser exception text (detectors raise e.g. `invalid boolean: {value}`)
- `srt/entrypoints/openai/serving_chat.py:4071 ERROR`: required-tool JSON/parse exception text
- `srt/entrypoints/openai/serving_responses.py:1489 ERROR`: tool-parser exception text
- `srt/entrypoints/openai/serving_responses.py:1590 ERROR`: required-tool parse exception text
- `srt/entrypoints/openai/serving_ernie55.py:130 WARNING`: client chat_template_kwargs key name (free text, once per key)
- `srt/entrypoints/openai/realtime/session.py:397 INFO`: client `include[]` strings; realtime ASR, off for a text LLM
- `srt/entrypoints/openai/realtime/session.py:403 INFO`: client `language` free string; realtime ASR
- `srt/function_call/apertus2509_detector.py:154 WARNING`: model-emitted function name
- `srt/function_call/apertus2509_detector.py:239 WARNING`: same
- `srt/function_call/base_format_detector.py:90 WARNING`: model-emitted function name
- `srt/function_call/base_format_detector.py:347 ERROR`: parser exception text
- `srt/function_call/cohere_command4_detector.py:77 WARNING`: partial_json_parser MalformedJSON/ValueError text (conservative)
- `srt/function_call/deepseekv31_detector.py:86 ERROR`: parser exception text
- `srt/function_call/deepseekv31_detector.py:196 ERROR`: parser exception text
- `srt/function_call/deepseekv32_detector.py:226 WARNING`: model-emitted function name
- `srt/function_call/deepseekv32_detector.py:233 WARNING`: ValueError quoting a JSON constant from output
- `srt/function_call/deepseekv32_detector.py:244 ERROR`: parser exception text
- `srt/function_call/deepseekv32_detector.py:327 WARNING`: same as :233
- `srt/function_call/deepseekv32_detector.py:362 ERROR`: parser exception text
- `srt/function_call/deepseekv3_detector.py:84 ERROR`: parser exception text
- `srt/function_call/deepseekv3_detector.py:199 ERROR`: parser exception text
- `srt/function_call/dots_detector.py:194 WARNING`: JSON/Value/TypeError over output
- `srt/function_call/dots_detector.py:281 WARNING`: same, streaming
- `srt/function_call/ernie55_detector.py:252 ERROR`: parser exception text
- `srt/function_call/ernie55_detector.py:274 WARNING`: model-emitted function name
- `srt/function_call/ernie55_detector.py:445 WARNING`: function name
- `srt/function_call/function_call_parser.py:502 ERROR`: structural-tag build error quoting client tool/param names (`tool name {name!r} cannot be encoded`)
- `srt/function_call/gemma4_detector.py:314 ERROR`: parser exception text
- `srt/function_call/gemma4_detector.py:429 ERROR`: parser exception text
- `srt/function_call/gigachat35_detector.py:122 WARNING`: function name
- `srt/function_call/gigachat3_detector.py:171 WARNING`: 50 chars of previous/current arguments
- `srt/function_call/glm47_moe_detector.py:411 ERROR`: parser exception text
- `srt/function_call/glm47_moe_detector.py:853 ERROR`: parser exception text
- `srt/function_call/glm4_moe_detector.py:412 ERROR`: parser exception text
- `srt/function_call/glm4_moe_detector.py:493 WARNING`: argument value
- `srt/function_call/glm4_moe_detector.py:806 ERROR`: parser exception text
- `srt/function_call/granite_toolcall_detector.py:108 WARNING`: function name
- `srt/function_call/granite_toolcall_detector.py:132 WARNING`: param + function name
- `srt/function_call/granite_toolcall_detector.py:149 WARNING`: param value
- `srt/function_call/granite_toolcall_detector.py:163 WARNING`: param value
- `srt/function_call/granite_toolcall_detector.py:172 WARNING`: param value
- `srt/function_call/granite_toolcall_detector.py:181 WARNING`: param value
- `srt/function_call/granite_toolcall_detector.py:188 WARNING`: param value
- `srt/function_call/granite_toolcall_detector.py:259 ERROR`: parser exception text
- `srt/function_call/hermes_detector.py:56 ERROR`: parser exception text
- `srt/function_call/hunyuan_detector.py:323 WARNING`: function name
- `srt/function_call/hunyuan_detector.py:342 ERROR`: parser exception text
- `srt/function_call/hunyuan_detector.py:360 ERROR`: parser exception text
- `srt/function_call/hunyuan_detector.py:427 WARNING`: function name
- `srt/function_call/inkling_detector.py:303 WARNING`: whole tool-call payload
- `srt/function_call/inkling_detector.py:313 WARNING`: function name
- `srt/function_call/internlm_detector.py:114 INFO`: every parsed call's name + full arguments JSON (fires on every InternLM tool call)
- `srt/function_call/internlm_detector.py:121 WARNING`: model function name + all client tool names
- `srt/function_call/internlm_detector.py:149 ERROR`: parser exception text
- `srt/function_call/k2_v3_detector.py:449 WARNING`: function name
- `srt/function_call/kimik2_detector.py:109 WARNING`: model tool_call_id (contains function name)
- `srt/function_call/kimik2_detector.py:204 ERROR`: parser exception text
- `srt/function_call/kimik2_detector.py:279 WARNING`: model tool_call_id
- `srt/function_call/kimik2_detector.py:346 ERROR`: parser exception text
- `srt/function_call/kimik3_detector.py:181 ERROR`: parser exception text
- `srt/function_call/kimik3_detector.py:199 ERROR`: parser exception text
- `srt/function_call/lfm2_detector.py:559 WARNING`: function name
- `srt/function_call/lfm2_detector.py:570 WARNING`: function name
- `srt/function_call/lfm2_detector.py:584 WARNING`: exception quoting output (`Unsupported name reference: ...`)
- `srt/function_call/lfm2_detector.py:594 WARNING`: argument name + exception text
- `srt/function_call/lfm2_detector.py:608 WARNING`: function name + error
- `srt/function_call/lfm2_detector.py:756 WARNING`: exception text
- `srt/function_call/mimo_detector.py:71 WARNING`: param value/name/function
- `srt/function_call/mimo_detector.py:88 WARNING`: same
- `srt/function_call/mimo_detector.py:99 WARNING`: same
- `srt/function_call/mimo_detector.py:118 WARNING`: same
- `srt/function_call/mimo_detector.py:129 WARNING`: same
- `srt/function_call/mimo_detector.py:186 WARNING`: function name
- `srt/function_call/minicpm5_detector.py:163 WARNING`: param + function name
- `srt/function_call/minicpm5_detector.py:171 WARNING`: param + function name
- `srt/function_call/minicpm5_detector.py:183 WARNING`: function name
- `srt/function_call/minicpm5_detector.py:196 WARNING`: function name
- `srt/function_call/minicpm5_detector.py:264 ERROR`: parser exception text
- `srt/function_call/minimax_m2.py:222 WARNING`: function name
- `srt/function_call/minimax_m2.py:421 WARNING`: function name
- `srt/function_call/minimax_m3.py:81 WARNING`: exception quoting tags (`unexpected closing tag: {tag}`)
- `srt/function_call/minimax_m3.py:160 WARNING`: function name
- `srt/function_call/mistral_detector.py:90 WARNING`: raw JSON tool-call text
- `srt/function_call/muse_glimmer_detector.py:96 WARNING`: function name
- `srt/function_call/pythonic_detector.py:92 WARNING`: function name
- `srt/function_call/pythonic_detector.py:114 WARNING`: function name + exception text
- `srt/function_call/qwen25_detector.py:69 WARNING`: raw JSON tool-call text
- `srt/function_call/qwen3_coder_detector.py:92 WARNING`: function name
- `srt/function_call/qwen3_coder_detector.py:117 WARNING`: param + function name
- `srt/function_call/qwen3_coder_detector.py:140 WARNING`: param value
- `srt/function_call/qwen3_coder_detector.py:154 WARNING`: param value
- `srt/function_call/qwen3_coder_detector.py:162 WARNING`: param value
- `srt/function_call/qwen3_coder_detector.py:176 WARNING`: param value
- `srt/function_call/qwen3_coder_detector.py:183 WARNING`: param value
- `srt/function_call/qwen3_coder_detector.py:255 ERROR`: parser exception text
- `srt/function_call/step3_detector.py:168 ERROR`: parser exception text
- `srt/function_call/step3_detector.py:310 WARNING`: function name
- `srt/function_call/xing4_0_detector.py:203 WARNING`: function name
- `srt/function_call/zyphra_xml_detector.py:421 WARNING`: function name
- `srt/parser/deepseek_recipe_output.py:250 WARNING`: model-emitted function name
- `srt/parser/inkling_output.py:307 WARNING`: external TML ParseError text over output (conservative)
- `srt/parser/response_template.py:543 WARNING`: raw tool-call value
- `srt/parser/response_template.py:555 WARNING`: raw tool-call member
- `srt/parser/response_template.py:845 WARNING`: raw tool-call value
- `srt/parser/response_template.py:849 WARNING`: tool name
- `srt/parser/response_template.py:853 WARNING`: function name
- `srt/multimodal/media_io.py:1193 ERROR`: client video path
- `srt/multimodal/multimodal_processor_mixin.py:550 INFO`: ValueError quoting media URL / host / path / image_file (`Invalid media URL: {url!r}`, `Invalid image: {image_file}`)
- `srt/multimodal/processors/mimo_audio.py:197 WARNING`: audio URL
- `srt/multimodal/processors/mimo_audio.py:204 ERROR`: audio URL + error
- `srt/multimodal/processors/mimo_audio.py:228 ERROR`: audio source (URL/path) + error
- `srt/multimodal/processors/mimo_v2.py:1654 ERROR`: video decoder error, may quote source (conservative)
- `srt/multimodal/processors/mimo_v2.py:1804 ERROR`: processor RuntimeError text (conservative)
- `srt/multimodal/processors/mimo_v2_asr.py:240 ERROR`: processor error text (conservative)
- `srt/multimodal/processors/minicpmv4_7.py:264 WARNING`: client mm_processor_kwargs value
- `srt/multimodal/processors/minicpmv4_7.py:272 WARNING`: client mm_processor_kwargs value
- `srt/multimodal/processors/unlimited_ocr.py:36 ERROR`: client images_config.image_mode string

### Scheduler, managers, LoRA, utilities

- `srt/managers/req.py:1698 ERROR`: `set_finish_with_abort` logs `{error_msg}, self.rid=`; producers in constrained/grammar_manager.py put the grammar compile error (`Failed to compile json grammar: <xgrammar error quoting schema>`, lines 281/498/522) and `Grammar preprocessing timed out: req.grammar_key=('json', '<full customer schema>')` (line 524) in it; scheduler.py also feeds client session ids (built at 3992, aborted at 4004) and multimodal error text
- `srt/managers/req.py:1399 WARNING`: prints the client's `stop_regex` string (`%r`) plus the re.error
- `srt/managers/scheduler_components/batch_result_processor.py:971 ERROR`: output token id, and `e` is xgrammar_backend's `ValueError("Tokens not accepted: <id>\nAccepted tokens: <all output ids so far>\nKey string: <full schema/regex/ebnf>")`
- `srt/managers/scheduler_components/batch_result_processor.py:1092 ERROR`: same as above (spec/multi-token path), also the list of draft output tokens
- `srt/utils/watchdog.py:162 ERROR`: scheduler watchdog timeout dumps `scheduler.cur_batch_for_debug.reqs=`; `Req.__repr__` (req.py:1776) prints `input_ids=<prompt ids>, output_ids=<output ids>, grammar=..., sampling_params=<stop strings, json_schema, regex, ebnf, logit_bias...>`. Multi-line record. Default `--watchdog-timeout` is on, so any >timeout stall triggers it
- `srt/managers/scheduler.py:4621 ERROR`: `_reject_bad_request` logs `{error_msg}, req.rid=`. Defensive: all 6 current producers (scheduler.py 4071/4093/4107/4122/4138/4144: uocr, PD, top_logprobs, sampling-mask) are static or numeric, but it is the same shape as req.py:1698
- `srt/managers/async_dynamic_batch_tokenizer.py:112 ERROR`: tokenizer exception text on client prompts (slow tokenizers raise `Input <text> is not valid`); needs `--enable-dynamic-batch-tokenizer`
- `srt/managers/async_dynamic_batch_tokenizer.py:160 ERROR`: same
- `srt/kv_canary/canary_info/tokenizer_manager_hook.py:78 ERROR`: rid + request token ids (token_id/expected/actual); needs kv-canary
- `srt/kv_canary/perturb/detokenizer_swap.py:129 INFO`: rid + output token ids; kv-canary perturb
- `srt/kv_canary/runner/violation_reporter.py:65 WARNING`: stored/expected token ids of cached prompt/output; kv-canary log mode
- `srt/managers/schedule_policies/rankers/cache_agnostic.py:101 INFO`: client-set `routing_key` strings (free text); routing-key policy + debug env
- `srt/managers/schedule_policies/rankers/cache_agnostic.py:121 INFO`: same
- `srt/managers/tokenizer_control_mixin.py:807 INFO`: LoRA name
- `srt/managers/tokenizer_control_mixin.py:834 INFO`: LoRA name + path
- `srt/managers/tokenizer_control_mixin.py:859 INFO`: LoRA name
- `srt/managers/tokenizer_control_mixin.py:888 INFO`: LoRA name
- `srt/managers/tokenizer_manager.py:5451 INFO`: request's `lora_path` (only if previously loaded)
- `srt/lora/lora_manager.py:317 INFO`: LoRARef repr (name, path)
- `srt/lora/lora_manager.py:322 INFO`: same
- `srt/lora/lora_manager.py:399 WARNING`: path + two names (message starts with the path)
- `srt/lora/lora_manager.py:424 INFO`: same
- `srt/lora/lora_manager.py:429 INFO`: same
- `srt/lora/lora_manager.py:887 INFO`: LoRA name
- `srt/lora/lora_manager.py:1023 INFO`: LoRARef
- `srt/lora/lora_manager.py:1027 INFO`: LoRARef
- `srt/lora/mem_pool.py:930 INFO`: LoRA uid
- `srt/lora/mem_pool.py:947 WARNING`: LoRA uid

### Caches, disaggregation, distributed

- `srt/disaggregation/common/conn.py:1886 ERROR`: prefill `/generate` error body (up to 512 chars); the request body sent was the customer's input_ids, and the prefill's 4xx text can quote validation or grammar errors. PD only, off by default
- `srt/disaggregation/encoder/runtime.py:330 ERROR`: exception from batch_encode, e.g. `load_image` raises `Invalid image: <image URL or base64 data>` (multimodal/media_io.py:1079). Encoder disagg, off by default
- `srt/disaggregation/encoder/runtime.py:397 ERROR`: per-request encode exception, same `Invalid image: <url/data>` text
- `srt/disaggregation/encoder/runtime.py:1512 ERROR`: a DP worker exception on any dp_type, including encode (image URL/data)
- `srt/disaggregation/encoder/server.py:2213 ERROR`: `str(exc)` of an encode failure (MMError / load errors quoting the image URL or data)
- `srt/disaggregation/encoder/http_server.py:318 ERROR`: `_error` (str of the DP worker's encode exception)
- `srt/disaggregation/encoder/http_server.py:366 ERROR`: `str(e)` of an encode-pipeline exception
- `srt/disaggregation/encoder/http_server.py:395 ERROR`: `_error` from a DP worker on /send (conservative: mostly transfer errors, but it shares the generic handler at runtime.py:1512)
- `srt/disaggregation/encoder/grpc_server.py:192 ERROR`: encode exception text (image URL/data)
- `srt/disaggregation/encoder/receiver.py:999 WARNING`: the encoder's error_msg relayed to the scheduler (it carries the encode exception text)
- `srt/disaggregation/encoder/receiver.py:1677 ERROR`: the encoder HTTP error body's `message`, which is `str(e)` of the encode failure
- `srt/disaggregation/encoder/receiver.py:2295 WARNING`: the encoder's error_msg (encode exception text)
- `srt/disaggregation/encoder/receiver.py:2590 ERROR`: waiting_req.error_msg, filled from the encoder error above
- `srt/disaggregation/encoder/receiver.py:2651 ERROR`: exception from the encode dispatch (can carry encoder error text / mm data errors)
- `srt/rust_server/server.py:985 WARNING`: msgspec decode reason for a client request; msgspec enum/literal errors quote the bad value (`Invalid enum value 'x'`). Needs SGLANG_RUST_SERVER, off by default
- `srt/rust_server/server.py:997 WARNING`: exception from attaching a request's buffers or ext (multimodal) payload, e.g. image-load errors quoting the URL. Off by default

### Models, layers, model executor

- `srt/models/unlimited_ocr_v2_support/document_reuse.py:886,1080,1087,1291,1310,1321,1334,1349,1510 INFO`: client-settable free-text `rid` (`rid: Optional[str]` in io_struct, no format check) at INFO; only when serving the Unlimited-OCR v2 model (off for a normal text LLM); low risk
