# Troubleshooting

Common errors, what causes them and how to fix them. Every message below was copied from a real
run of OpenBench AI v0.5.0 (paths shortened). If your problem is not here, please open an issue
or ask in [Discussions](https://github.com/lakshaychhaba0001-sys/openbench-ai/discussions).

## `openbench doctor` reports a missing item

`openbench doctor` checks the local environment without network access: the Python version
against the 3.10 minimum, the optional extras that change what OpenBench can do,
whether the API key variable selected by `--provider` or `--api-key-env`
is set, and whether the experiments directory specified by `--experiments-dir`
is writable or can be created. It prints only
"set" or "not set" for the key, never its value.

```text
OpenBench doctor — offline environment checks (no network calls)

[ok] Python 3.13.3: supported (requires >= 3.10)
[ok] Optional extra 'config': installed (YAML profiles)
[ok] Optional extra 'metrics': installed (JSON Schema checks in dataset audits)
[info] Optional extra 'huggingface': missing transformers, torch (the Hugging Face adapter)
       fix: python -m pip install "openbench-ai[huggingface]"
[info] Optional extra 'semantic': missing sentence_transformers (semantic near-duplicate checks)
       fix: python -m pip install "openbench-ai[semantic]"
[info] API key variable OPENAI_API_KEY: not set (only needed for hosted providers)
       fix: export OPENAI_API_KEY=... for a hosted provider, or pass --api-key-env NAME to check another variable.
[ok] Experiments directory experiments can be created.

Provider connectivity is not checked offline. To test one, run:
  openbench providers check PROVIDER --model MODEL
```

**Fix:** install the extra named in the message only if you need that feature. A missing optional
extra is information, not a failure. Local providers such as `ollama` and `mock` need no key, so
by default a missing `OPENAI_API_KEY` is reported as information too. When you name a variable
with `--api-key-env` (for example `openbench doctor --api-key-env MY_PROVIDER_KEY`), a missing key
fails the check. `--provider anthropic` checks `ANTHROPIC_API_KEY`; `--provider gemini` checks
`GEMINI_API_KEY`; OpenAI-compatible provider names check `OPENAI_API_KEY`. A missing key for
these hosted providers also fails.
`--api-key-env` always overrides the provider default. Other registered provider names preserve the
informational default check. Without either option, the default remains `OPENAI_API_KEY`.
An unknown `--provider` name makes the command list the registered providers and exit with
code 2 before running its checks.
The command exits 1 when Python is too old, a required key is missing, the experiments
directory is not writable, or a pricing file check fails, and 0 otherwise; missing extras do
not change the exit code. Pass
`--format json` (for example `openbench doctor --format json`) for machine-readable output in
scripts and CI. For a real connectivity test, run `openbench providers check ollama --model llama3.2`
(or your provider and model); that online step is never run by `doctor`.

## Doctor reports that a pricing file is invalid

Check every entry in a pricing file before starting a run:

```bash
openbench doctor --pricing-file prices.json
```

The `pricing_file` check says how many entries are valid and names each invalid entry with its
error. Add `--model my-model` to check only that model's entry, as before. A missing or invalid
file, a file with no entries, or a file without the named model adds a failed `pricing_file` check
and makes `doctor` exit 1. The same check appears with `--format json`.

**Fix:** correct the file and model name using the
[pricing file format](performance_monitoring.md#prices-for-several-models-in-one-file), then run
`doctor` again. The check is offline and uses the same validation as `openbench run`.

## Doctor reports that the experiments directory is not writable

`openbench doctor` checks whether the experiments directory specified by
`--experiments-dir` is writable.

If the directory already exists, doctor checks whether it is a directory
and whether the current process can write to it.

If the directory does not exist, doctor checks whether its nearest existing
parent directory is writable so that the experiments directory can be created.

Example:

```text
[fail] Experiments directory experiments is not writable.
       fix: Choose another folder with --experiments-dir.
```

**Fix:** Choose another writable directory using `--experiments-dir`:

```bash
openbench doctor --experiments-dir ./my-experiments
```

On systems with directory permission controls, ensure the current user has
write permission to the directory or its parent.

## Ollama is not running

```text
Provider Check [ollama]: UNAVAILABLE — Could not connect to Ollama server at http://localhost:11434 ([Errno 111] Connection refused). Ensure Ollama is installed and running (`ollama serve`) or verify the --endpoint URL.
```

During `openbench run` the same problem shows as a failed run:

```text
Run 'run_26ee47d2ac7e' [failed]: 0/20 completed (provider=ollama, model=llama3.2, ...)
  20 item(s) failed. First error: [connection_error] Could not connect to Ollama server at http://localhost:11434 ([Errno 111] Connection refused). ...
```

**Fix:** start Ollama (`ollama serve`), pull the model (`ollama pull llama3.2`), and check with
`openbench providers check ollama --model llama3.2`. If Ollama runs elsewhere, pass
`--endpoint http://host:11434`. Then finish the run with `openbench runs resume run_<id>`.

## An OpenAI-compatible server cannot be reached

```text
[connection_error] Could not connect to the OpenAI-compatible server at http://127.0.0.1:9/v1 ([Errno 111] Connection refused). Check that the server is running and that --endpoint includes the /v1 prefix if the server needs it.
```

**Fix:** check the server is running and the port is right. Most servers (vLLM, llama.cpp,
LM Studio) expect the `/v1` prefix in `--endpoint`. `openbench providers check openai_compatible
--endpoint ... --model ...` lists the models the server reports.

## Plain HTTP to a remote host is refused

```text
Validation/Evaluation Error: Plain HTTP is only allowed for loopback hosts (localhost / 127.0.0.1). Use 'https://' for remote host 'example.com' or explicitly enable allow_remote_http=True.
```

**Fix:** use `https://`. If the server is on a network you trust and has no TLS, set
`allow_remote_http: true` in the `provider:` section of a profile.

## The API key is rejected (HTTP 401 or 403)

OpenBench reads the key from an environment variable for each request; it never stores it.
The error names the variable it read.

**Fix:** set it (`export OPENAI_API_KEY=...`) or name another one with `--api-key-env MY_VAR`.

## A dataset does not load

```text
Validation/Evaluation Error: Missing required field 'id' (file=.../noid.jsonl, line=2)
Validation/Evaluation Error: Duplicate record ID 'a' found on line 2 (first defined on line 1) (file=.../dup.jsonl, line=2, id=a)
Validation/Evaluation Error: Malformed JSON on line 1: Expecting ',' delimiter (file=.../bad.jsonl, line=1)
```

**Fix:** every line must be one JSON object with `id`, `category`, `prompt` and
`expected_answer`, and every `id` must be unique. A task with a [checklist](checklists.md) can
leave out `expected_answer`. The message gives the file and line.
`openbench validate-dataset PATH --quality-checks` reports every problem at once, including
duplicates, placeholders and broken keywords. See [dataset_catalog.md](dataset_catalog.md).

## A provider name is not recognised

```text
Validation/Evaluation Error: Unknown model provider 'nosuch'. Registered providers: anthropic, gemini, huggingface_transformers (aliases: hf, huggingface), local_callable, local_lookup, mock, ollama, openai_compatible (aliases: openai, openai-compatible)
```

**Fix:** use one of the listed names (`openbench providers list`). If the provider comes from a
plugin, check that the plugin is installed (`openbench plugins list`); see [plugins.md](plugins.md).

## A run or group ID is not found

```text
Error: "Experiment run 'run_doesnotexist' does not exist in .../experiments"
```

**Fix:** list what exists with `openbench runs list`. Commands look in `./experiments` unless
you pass `--experiments-dir`. Use the same directory you used for `openbench run`.

## `analyze` refuses to compare

```text
Validation/Evaluation Error: Inputs are incompatible for inferential comparison:
alphabaseline-7b#1 vs alphabaseline-7b#2:
- [metric_not_in_arm] Metric 'exact_match' was not computed for challenger.
Use exploratory mode with a stated reason for a descriptive-only comparison.
```

**Fix:** compare like with like: the same dataset content, metrics, metric versions and
normalization. The message lists every problem. Re-run or re-evaluate one side so they match.
`--exploratory --exploratory-reason "..."` gives a descriptive-only comparison when you
knowingly compare different setups. See [model_comparison.md](model_comparison.md).

## The response cache is busy

If another OpenBench process holds the cache for more than 30 seconds, a run stops with a
message naming `cache_entries.lock`.

**Fix:** wait for the other run, or give each process its own `--cache-dir`. See
[reliability.md](reliability.md).

## A plugin fails to load

The error names the plugin, its entry point and its package. **Fix:** reinstall or update the
plugin, or set `OPENBENCH_DISABLE_PLUGINS=1` to run without plugins.

## Equivalence is "not established"

That is not an error. With few items, intervals are wide, so equivalence usually cannot be
shown. It is never evidence that the models differ. Use `openbench plan` to see how many items
you need. See [ranking_and_planning.md](ranking_and_planning.md) and
[reading_a_report.md](reading_a_report.md).
