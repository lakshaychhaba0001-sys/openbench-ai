# Reliable Execution, Retries, Recovery & Caching

This page says what happens when a model server is slow, busy or fails, and how a long run goes on without paying twice.

---

## 1. Retry Policies & Exponential Backoff (`RetryPolicy`)

When a request fails with a transient error (`connection_error`, `rate_limit`, or `timeout` when `retry_on_timeouts=True`), `ExecutionEngine` retries up to `max_attempts` using exponential backoff:

$$\text{delay}(k) = \min\left(\text{max\_backoff}, \; \text{initial\_backoff} \times \text{multiplier}^{k - 1}\right)$$

Validation and configuration errors (`validation_error`) fail immediately without wasting retries.

### Rate limits (v0.5.0)

- **Requests per minute.** `--max-requests-per-minute N` (profile: `execution.max_requests_per_minute`) spaces requests evenly, one every `60 / N` seconds, across all concurrent workers, so the limit holds over any one-minute window. The time spent waiting is recorded as `failure_info.rate_limit_wait_seconds`.
- **HTTP 429 and `Retry-After`.** When a provider rejects a request with HTTP 429 and sends `Retry-After` (seconds or an HTTP date), the engine waits that long before the next attempt, capped at `execution.max_retry_after_seconds` (default 60). Without the header it uses the normal backoff. Such retries are counted in `failure_info.rate_limited_retries`.
- Both are off by default, and runs without them record exactly the same fields as v0.4.0.

---

## 2. Failure Classification

Every failed request is classified into one of five diagnostic categories in `performance.json` and `logs.jsonl`:
- `timeout`
- `connection_error`
- `rate_limit`
- `validation_error`
- `provider_error`

---

## 3. Interrupted Run Recovery (`openbench runs resume`)

**Ctrl+C keeps what was answered (v0.6.0).** Press it once during `run`, `pick`, `suite run` or `runs resume`. No more requests are sent, the answers on their way are waited for, and the run is stored. Two lines say how many answers are stored and which command goes on. The exit code is 130. A second Ctrl+C doesn't wait. Before v0.6.0, Ctrl+C stored nothing.

If an execution run is interrupted or experiences partial provider failures (`status = "partial"`):
- Completed responses are saved in `experiments/run_<id>/responses.json`.
- Running `openbench runs resume run_<id>` reloads all previously completed items and dispatches only the remaining failed/missing dataset records.
- The resumed run keeps the stored settings: timeout, concurrency, retries, cache use, token prices, the request-rate limit and the `Retry-After` cap. `--timeout SECONDS` (v0.6.0) gives the model and the judge another time for each reply. The run doesn't store it, so give it again the next time.
- It also sends the same model settings, including the profile's `extra_options` and the reasoning effort (v0.6.0; earlier versions left `extra_options` out). A run never stores a value that could be a secret, such as an option called `user_token` or a key inside the system prompt. A run with such a setting is not continued: the command names the setting and stops with exit code 2, before any request. The same holds for a metric option, such as a judge's rubric with a password in it. Start a new run instead. It asks for every answer again, because such a run isn't cached either (see [section 4](#4-configuration-aware-deterministic-response-cache-responsecache)).
- A run with a cost limit keeps that too, and what it already used counts. Give a higher one with `--max-cost` (see [performance_monitoring.md](performance_monitoring.md#the-limit-also-holds-during-the-run)).
- **Who gets the tasks is said first (v0.6.1).** If anything leaves your computer, the command lists the file with the tasks and every address. If the run may be from somebody else, it asks "Go on? (y/n)" (see [security_and_privacy.md](security_and_privacy.md#before-you-resume-a-run)).
- **After a full disk (v0.6.1),** a run whose answers were stored without their scores is scored, and nothing is asked again. `run` prints the command. `pick` and `suite run` do it when you use the same command again.
- **Another `--cache-dir` (v0.6.1).** A run remembers which folder of stored answers it used. If another one holds answers that would go into the run, the command stops with exit code 2 and names the right folder, because those answers can be from another day or from before a setting changed. Runs from older versions don't have that note and go on as before.
- For an `openai_compatible` run against a remote endpoint, pass `--api-key-env NAME`: the name of the key variable is not stored with a run (see [providers.md](providers.md)).
- If all answers are there and only marks of a judge are missing, `openbench runs resume run_<id> --missing-marks` asks the judge again for those marks, and nothing else (see [verdict.md](verdict.md#when-marks-are-missing)).

---

## 4. Configuration-Aware Deterministic Response Cache (`ResponseCache`)

- Cached entries are keyed by the SHA-256 digest of `(provider_name, model_name, model_version, dataset_name, dataset_version, record_id, prompt_sha256, generation_config_sha256)`.
- Responses are **never** reused across different models, model revisions, prompts, dataset versions, or generation parameters (such as a changed `temperature` or `seed`).
- **Settings with a possible secret aren't cached (v0.6.0).** The key is made from settings with secrets blanked, so two system prompts that differ only in a password would have the same key, and one would get the answers of the other. When something was blanked in the system prompt, an option or the endpoint, OpenBench AI neither reads nor writes the cache for that model and says so once, before the first request. Earlier versions did reuse such answers. If you compared settings that differ only in text that looks like a secret, run them again. Entries stored by earlier versions are no longer read for such settings; all other entries stay valid.
- Disable caching at any time with `--no-cache` or `use_cache: false`, or clear the cache with `openbench cache clear`.
- **v0.4.0:**
  - Runs in a repeat group add `(repeat_group_id, repetition_index)` to the key. Repetitions and independent groups therefore never share cached responses, and a resumed repetition reuses only its own entries. Single-run keys are unchanged.
  - A malformed cache file is reported with the offending line and can always be removed with `openbench cache clear`.
  - The cache is safe for concurrent threads in one process.
- **v0.5.0: several processes.** Loads, appends and clears take an advisory file lock (`cache_entries.lock` next to the cache file; `fcntl.flock` on Linux and macOS, `msvcrt.locking` on Windows). Several OpenBench processes can therefore share one cache directory without losing or corrupting entries. If the lock cannot be taken within 30 seconds, the run stops with a message naming the lock file. Two processes may still both generate and store the same entry; the cache is not a distributed exactly-once store.

  See [repeated_runs.md](repeated_runs.md).
- **Important**: In-flight duplicate protection prevents concurrent workers within the same run from dispatching duplicate requests for the same record ID, but OpenBench AI does not claim distributed exactly-once execution when an external HTTP provider times out mid-generation.
