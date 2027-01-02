# Model Providers & Adapter Framework

OpenBench AI provides a unified adapter architecture in `openbench.adapters` so local inference servers, local Python functions, Hugging Face pipelines, and deterministic test mocks share a single contract.

---

## 1. Registered Providers

| Provider Identifier | Class | Type | Dependencies | Description |
| :--- | :--- | :--- | :--- | :--- |
| `ollama` | `OllamaAdapter` | Local HTTP API | None (`urllib.request` stdlib) | Connects to a local Ollama server (`http://localhost:11434`). |
| `openai_compatible` (`openai`, `openai-compatible`) | `OpenAICompatibleAdapter` | HTTP API (v0.5.0) | None (`urllib.request` stdlib) | Any server exposing `/v1/chat/completions`: vLLM, LM Studio, llama.cpp server, Ollama's OpenAI endpoint and hosted APIs. |
| `anthropic` | `AnthropicAdapter` | Hosted HTTP API (v0.6.0) | None (`urllib.request` stdlib) | Native Anthropic Messages API (`POST /v1/messages`). |
| `gemini` | `GeminiAdapter` | Hosted HTTP API (v0.6.0) | None (`urllib.request` stdlib) | Native Google Gemini `generateContent` API. |
| `huggingface_transformers` (`huggingface`, `hf`) | `HuggingFaceAdapter` | Local Pipeline (Experimental) | `transformers`, `torch` (optional) | Runs local Hugging Face `text-generation` pipelines with `local_files_only=True` by default. |
| `local_callable` | `LocalCallableAdapter` | In-Process Python Callable | None | Wraps any Python function `fn(prompt: str) -> str \| dict`. |
| `mock` | `MockModelProvider` | Deterministic Test Mock | None | Offline mock provider (`is_mock=True`) for tests, CI, and failure simulation. Never represents a real model. |
| `local_lookup` | `DeterministicLookupAdapter` | In-Memory Dictionary Lookup | None | Returns canned responses mapped by record ID (`is_mock=True`). |

Plugins can add more providers; see [plugins.md](plugins.md).

---

## OpenAI-compatible servers (v0.5.0)

`openai_compatible` sends each prompt as a single user message to `POST {endpoint}/chat/completions` and reads `choices[0].message.content`. It works with any server that follows that format.

```bash
# vLLM / llama.cpp server / LM Studio on this machine (no key needed)
openbench run --dataset datasets/reasoning/sample.jsonl --provider openai_compatible \
  --endpoint http://localhost:8000/v1 --model my-model --seed 7

# A hosted API: the key is read from an environment variable at request time
export OPENAI_API_KEY=...            # or any variable, named with --api-key-env
openbench run --dataset datasets/reasoning/sample.jsonl --provider openai_compatible \
  --endpoint https://api.example.com/v1 --model some-model --max-requests-per-minute 60
```

| Profile key (`provider:`) | CLI flag | Default | Meaning |
| --- | --- | --- | --- |
| `endpoint` | `--endpoint` | `http://localhost:8000/v1` | Base URL, including the `/v1` prefix if the server uses one. |
| `api_key_env` | `--api-key-env` | `OPENAI_API_KEY` | Name of the environment variable holding the key. If it is unset, no `Authorization` header is sent. |
| `system_prompt` | `--system-prompt`, `--system-prompt-file` | none | Optional system message sent before every prompt. The file is read as UTF-8 and one trailing newline is dropped; give only one of the two flags. |
| `allow_remote_http` | - | `false` | Plain `http://` is only allowed for `localhost`/`127.0.0.1` unless this is `true`. |

Behaviour:
- **Seeds.** `generation.seed` (or `--seed`) is sent as `seed`, and lineage records `seed_status = passed_to_provider`. Servers may ignore it.
- **Reasoning effort (v0.6.0).** `--reasoning-effort low|medium|high` sends `reasoning_effort` with every request, and the run stores it with its settings. Without the flag nothing is sent. See [below](#reasoning-effort-v060).
- **Tokens.** `usage.prompt_tokens` and `usage.completion_tokens` are recorded when the server returns them, so `performance.pricing` cost estimates work.
- **Rate limits.** HTTP 429 is classified as `rate_limit` and retried; a `Retry-After` header is honoured (capped by `execution.max_retry_after_seconds`). Use `--max-requests-per-minute` to stay under a provider's limit. See [reliability.md](reliability.md).
- **Security.** The key is read from the environment for each request and is never written to configs, caches, run directories, logs or reports. Error messages are scrubbed of credentials. The name of the key variable is not stored with a run. `openbench runs resume` reads `OPENAI_API_KEY` for local endpoints and for `api.openai.com`; for any other remote endpoint it stops and asks for `--api-key-env NAME`, so a key is never sent to a provider it was not meant for.
- `openbench providers check openai_compatible --endpoint ... --model ...` calls `GET {endpoint}/models` and reports whether the model is listed.

### Which key goes where (v0.6.0)

A key is sent only to the address it belongs to. This holds for every judge model, in every command, and for `checklist draft`:

- A provider's usual variable is used by itself only at the provider's own address or on this computer (`localhost`, `127.0.0.1`), where a gateway may ask for it. The own addresses are `https://api.openai.com` for `OPENAI_API_KEY`, `https://api.anthropic.com` for `ANTHROPIC_API_KEY`, and `https://generativelanguage.googleapis.com` for `GEMINI_API_KEY`.
- Any other address gets a key only when you name its variable, with `--judge-api-key-env NAME` or with `api_key_env` in the judge's `metric_options`. `openbench judge` and `checklist draft` call the option `--api-key-env`.
- Without a named variable, no key is sent there, and a note says so before the first request:

```text
Note: the judge my-judge-model at api.example.com gets no API key. If it needs one, name its variable with --judge-api-key-env, or with api_key_env in its metric_options.
```

- `--judge-endpoint` with another address than the profile's leaves out the profile's `api_key_env`, because that key was meant for the old address.
- When a server redirects to another address, the key doesn't go along. This holds for the models you test as well.

The model you test with `run` still gets `OPENAI_API_KEY` by default wherever `--endpoint` points, as in v0.5. If you keep an OpenAI key in that variable and test a model somewhere else, name the right variable with `--api-key-env`.

An address in a profile (`run --config`) follows the rule above, because the profile may come from someone else. **This is new:** up to v0.5.1, a profile with its own `endpoint` and no `api_key_env` sent the key in `OPENAI_API_KEY` there. Now name the variable in the profile, or with `--api-key-env`. Without it no key is sent, and a note says so.

`run` says before its first request who gets the tasks and which variable holds the key, and `run --dry-run` says the same without sending anything. If a profile names both an address that isn't the provider's own and a key for it, `run` asks "Go on? (y/n)" at a terminal. `--yes` skips the question. A script is never asked. `evaluate` does the same for a judge, which gets the tasks and your
stored answers.

### Reasoning effort (v0.6.0)

`--reasoning-effort` compares one model at two effort levels like any other setting. A [variant name](model_comparison.md#comparing-two-prompts-or-settings-of-one-model-v060) keeps the runs apart in the reports:

```bash
openbench run --dataset questions.jsonl --provider openai_compatible --endpoint http://localhost:11434/v1 \
  --model gpt-oss:20b --max-tokens 4096 --reasoning-effort low --variant effort-low
openbench run --dataset questions.jsonl --provider openai_compatible --endpoint http://localhost:11434/v1 \
  --model gpt-oss:20b --max-tokens 4096 --reasoning-effort high --variant effort-high
```

- The flag wins over `reasoning_effort` in a profile's `generation.extra_options`. Use the profile for a level that the flag doesn't have, such as `none` or `xhigh`, if your server takes it.
- Every other provider refuses the flag with exit code 2 before any request. So does `https://api.anthropic.com/v1`, because its OpenAI-compatible endpoint ignores the field.
- **A server can ignore a level without saying so.** What a level does depends on the server and the model: see the documentation of [OpenAI](https://developers.openai.com/api/docs/guides/reasoning), [vLLM](https://docs.vllm.ai/en/latest/features/reasoning_outputs/), [Ollama](https://docs.ollama.com/api/openai-compatibility), [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) and [Gemini's OpenAI endpoint](https://ai.google.dev/gemini-api/docs/openai). Compare the completion tokens of the two runs in `runs show`: if they hardly differ, the setting probably did nothing.
- Most providers count the thinking in the limit of `--max-tokens`. `pick` and `suite` allow 2,048 tokens and `run` 256, so raise it for `run`. See [answers that reach the limit](#answers-that-reach-the-limit).
- `openai_compatible` sends `max_tokens`. If a model takes the limit only as `max_completion_tokens`, as OpenAI's reasoning models do, the same limit is sent under that name.

### Models that don't take a temperature

OpenBench asks for a temperature of 0, so that answers differ as little as possible from one time to the next. Many newer models refuse that, for example [Anthropic's from version 4.7 on](https://platform.claude.com/docs/en/about-claude/model-deprecations) and [OpenAI's reasoning models](https://developers.openai.com/api/docs/guides/reasoning).

- When a model refuses the 0, OpenBench asks once more without it, and leaves it out from then on. The refused request costs nothing. The same goes for OpenBench's top-p of 1, and for a judge.
- A note says so, and the run stores `"temperature": null`, with what was wanted in `left_out`. Comparisons name the difference.
- Such a model uses its own temperature, so the same question can get another answer the next time. `--repetitions` shows how much that matters. A judge like that repeats itself less, too.
- A temperature that you set yourself, other than 0, is never left out. If the model refuses it, the request fails with the provider's message.

### Answers that reach the limit

- **Nothing written yet:** if a model uses up its tokens before it writes anything, usually by thinking, the answer counts as missing, not as wrong. Within one run it isn't asked again, because that would only cost the same once more. The same command later does ask again, so raise the limit first. The message says to raise `--max-tokens`, or for a judge `--judge-max-tokens` (`--max-tokens` in `openbench judge`).
- **Cut off in the middle:** the answer is kept and scored as it is. `run`, `pick`, `suite` and the reports say how many answers were cut off, because what is missing can count against the model.

### Answers that are refused or empty

If a model refuses, if the provider blocks the prompt, or if a reply has no text, the answer counts as not solved. This is the same with every provider. The model is asked once, and not again. `run`, `pick`, `suite` and the reports say how many answers that were, and how many of each kind, as far as the provider says it:

| Shown as | What the provider sent |
| --- | --- |
| blocked by the provider's safety check | Anthropic: `refusal`. Gemini: `SAFETY`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`. OpenAI and Azure: `content_filter` |
| blocked by OpenAI's safety check | HTTP 400 with the code `invalid_prompt`, if the message says that the prompt was flagged or limited for safety |
| declined by the model | OpenAI: a text in the field `refusal` |
| ended for another reason | Any other code, which is named, such as `RECITATION` |
| empty without a reason | No text, and an ordinary or unknown end |

- **A safety check isn't the model.** It stands in front of the model or watches it, and it can block a harmless question. So it's shown apart from what the model declined.
- **Another message with `invalid_prompt`** stays a failed request, because OpenAI uses that code for faulty requests too.
- **A refusal in words** is an answer like any other, and the metric scores what it says. Anthropic's models decline that way.
- **Where refusing is right,** the task can say so, and then a block or a refusal counts as solved. See
  [tasks where refusing is right](dataset_catalog.md#tasks-where-refusing-is-right).
- **An answer that a safety check cut off halfway** counts as not solved too, also when its first half holds the right
  answer. Nobody may use that half: Anthropic says to throw it away. It's stored and shown, but no metric and no judge
  reads it. It's counted as blocked, and the sentence says how many were blocked halfway through.
- **Stored answers from before v0.6.1** don't say where a check cut one off, so those are still scored on their first
  half. A comparison with newer answers says so if a check cut off any of the newer ones. `pick --fresh` asks both anew.

Since v0.6.1, `analyze`, `rank` and the results page count such answers as not solved too, as `verdict`, `pick` and `suite` do. Before, they left those tasks out for every model, so a model that refused a lot could look better than it was. In JSON, `refused_answers` says it: reports without that field left them out.

Before v0.6.1, `anthropic` and `gemini` were asked up to three times when an answer came back refused or empty. Such stored answers can make a model look better than one with a single try, so a comparison of the two says it. And a refusal was stored as a missing answer, so it isn't counted as not solved there; the comparison says that too. `pick --fresh` asks both anew.

For a judge, such a reply holds no mark, so the answer it was about stays without one. An answer that ran out of tokens before its first word is something else: it counts as missing, see [above](#answers-that-reach-the-limit).

### Hosted APIs and routers

The same `openai_compatible` provider works with hosted APIs and routers that expose an OpenAI-style `/v1/chat/completions` endpoint. Point `--endpoint` at the provider's base URL, name the key variable with `--api-key-env`, and pass a model id from that provider's own catalogue.

```bash
# OpenRouter — https://openrouter.ai/docs/quickstart
export OPENROUTER_API_KEY=...        # named with --api-key-env
openbench run --dataset datasets/reasoning/sample.jsonl --provider openai_compatible \
  --endpoint https://openrouter.ai/api/v1 --model openai/gpt-4o-mini \
  --api-key-env OPENROUTER_API_KEY --max-requests-per-minute 60

# Groq — https://console.groq.com/docs/openai
export GROQ_API_KEY=...
openbench run --dataset datasets/reasoning/sample.jsonl --provider openai_compatible \
  --endpoint https://api.groq.com/openai/v1 --model openai/gpt-oss-120b \
  --api-key-env GROQ_API_KEY --max-requests-per-minute 60

# Together AI — https://docs.together.ai/docs/openai-api-compatibility
export TOGETHER_API_KEY=...
openbench run --dataset datasets/reasoning/sample.jsonl --provider openai_compatible \
  --endpoint https://api.together.ai/v1 --model openai/gpt-oss-120b \
  --api-key-env TOGETHER_API_KEY --max-requests-per-minute 60
```

`--max-requests-per-minute` caps the request rate; set it to or below the selected provider or model's quota (the `60` above is only an example, and lower free tiers need a lower value). See [reliability.md](reliability.md). Model ids change over time, so check the provider's model list before a run.

---

## Native Anthropic Messages API (`anthropic`, v0.6.0)

`anthropic` sends text prompts directly to Anthropic's Messages endpoint (`POST {endpoint}/messages`, default `https://api.anthropic.com/v1`) using only the Python standard library.

```bash
export ANTHROPIC_API_KEY=...         # or another env var named with --api-key-env
openbench run --dataset datasets/reasoning/sample.jsonl --provider anthropic \
  --model MODEL --system-prompt "Answer concisely." --max-requests-per-minute 60
```

- **Authentication:** Reads the key at request time from the variable named by `--api-key-env` (default `ANTHROPIC_API_KEY`) and sends it in the `x-api-key` header along with `anthropic-version: 2023-06-01`.
- **System prompt & generation config:** Sends `--system-prompt` / `--system-prompt-file` in the top-level `system` field, passes `max_tokens` and, [if the model takes one](#models-that-dont-take-a-temperature), `temperature`, joins all returned text blocks, and records `input_tokens` and `output_tokens` for cost estimation.
- **Rate limits & retries:** Honours `--max-requests-per-minute` and `Retry-After` on HTTP 429 just like `openai_compatible`. Only text prompts and responses are supported (no streaming, tools, or images).

---

## Native Google Gemini API (`gemini`, v0.6.0)

`gemini` sends text prompts directly to Gemini's `generateContent` endpoint (`POST {endpoint}/models/{model}:generateContent`, default `https://generativelanguage.googleapis.com/v1beta`) using only the Python standard library.

```bash
export GEMINI_API_KEY=...            # or another env var named with --api-key-env
openbench run --dataset datasets/reasoning/sample.jsonl --provider gemini \
  --model MODEL --system-prompt "Answer concisely." --max-requests-per-minute 60
```

- **Authentication:** Reads the key at request time from the variable named by `--api-key-env` (default `GEMINI_API_KEY`) and sends it in the `x-goog-api-key` header (never in the URL).
- **System instruction & generation config:** Sends `--system-prompt` / `--system-prompt-file` in `systemInstruction`, passes `maxOutputTokens` and, [if the model takes one](#models-that-dont-take-a-temperature), `temperature` in `generationConfig`, joins the text parts of the first candidate, and records `promptTokenCount` / `candidatesTokenCount` for cost estimation.
- **Rate limits & retries:** Honours `--max-requests-per-minute` and `Retry-After` on HTTP 429 just like `openai_compatible`. Only text prompts and responses are supported (no streaming, tools, or images).

---

## 2. CLI Provider Inspection

```bash
# List all registered model providers
openbench providers list

# Check connectivity and readiness of a provider
openbench providers check mock
openbench providers check ollama --endpoint http://localhost:11434 --model llama3.2
openbench providers check huggingface --model gpt2
```

Example text output of `openbench providers list` (from a current install):

```
Registered Model Providers (8):
  - anthropic: Native Anthropic Messages API (/v1/messages, standard library only).
  - gemini: Native Google Gemini generateContent API (standard library only).
  - huggingface_transformers (aliases: hf, huggingface) [experimental]: Local Hugging Face transformers text-generation pipeline adapter (Experimental).
  - local_callable: Wraps a user-supplied Python callable `fn(prompt) -> str | dict`.
  - local_lookup [mock]: Deterministic in-memory ID lookup adapter for testing.
  - mock [mock]: Deterministic mock provider for offline tests, CLI examples, and retry/failure simulation. Never represents a real language model.
  - ollama: Local Ollama HTTP API adapter (/api/generate and /api/tags).
  - openai_compatible (aliases: openai, openai-compatible): OpenAI-compatible chat completions API (vLLM, LM Studio, llama.cpp server, hosted APIs).
```

Providers that have short names show them after the primary identifier (for example `openai_compatible (aliases: openai, openai-compatible)`). The `--format json` form includes an `aliases` list for every provider; the list is empty when a provider has no aliases.
