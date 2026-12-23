# Security and Privacy Architecture

OpenBench AI `v0.3.1` provides layered security and privacy protections in `openbench.security`.

---

## 1. Key-Level and Value-Level Credential Redaction

`redact_sensitive_data()` and `sanitize_error_message()` protect sensitive credentials across both dictionary keys and string values:

1. **Key-Name Redaction**: Dictionary keys matching `api_key`, `access_token`, `auth_token`, `client_secret`, `private_key`, `secret`, `password`, `credential`, `authorization`, `bearer`, `token`, or `key` (while allowlisting legitimate metric/telemetry keys like `keyword_coverage`, `required_keys`, `cache_key`, and `token_usage`) are replaced with `"[REDACTED]"`.
2. **Value-Level String Redaction**: Even when a dictionary key is harmless (such as `{"endpoint": "https://example.com/api?token=abc123"}`), string values are scanned and redacted for:
   - URL query secrets: `?token=abc123`, `&api_key=abc123`, `&client_secret=...`, `&password=...`, `&sig=...`
   - Authorization headers: `Authorization: Bearer abc123`, `Basic ...`
   - Inline credential assignments: `password=example`, `client_secret=example`, `api_key=...`
   - Standard token prefixes: `sk-...`, `hf_...`, `ghp_...`, `github_pat_...`, `AKIA...`
   - URL-embedded credentials: `https://user:password@host`

### Runtime Execution vs. Stored Artifacts
- `redact_sensitive_data()` returns a new sanitized structure without mutating the caller's runtime dictionary in place, so live model providers continue to receive their valid runtime credentials during request execution.
- `ResponseCache` hashes and stores only the redacted generation configuration, ensuring raw credentials are never written to `.openbench_cache/`. Since v0.6.0, settings from which something was redacted are not cached at all, because two that differ only there would look the same (see [reliability.md](reliability.md#4-configuration-aware-deterministic-response-cache-responsecache)). The built-in adapters keep API keys out of the settings, so changing a key still doesn't invalidate cached responses. A custom adapter that puts its key in `inference_config` is no longer cached; leave the key out of there.
- **Limitation**: Pattern-based redaction covers common credential formats and key names, but cannot guarantee detection of arbitrary custom unformatted secret strings embedded in free-form text.


## v0.5.0 additions

- **API keys for hosted models.** The `openai_compatible` adapter reads the key from an
  environment variable (`--api-key-env`, default `OPENAI_API_KEY`) for each request. The key and
  the variable's name are never written to configs, caches, run directories, logs or reports.
  Since v0.6.0, a judge gets a provider's usual key only at that provider's own address or on
  this computer, and no key follows a redirect to another address. See
  [which key goes where](providers.md#which-key-goes-where-v060).
- **Plugins are trusted code.** Installing an OpenBench plugin runs its code with your
  permissions. Set `OPENBENCH_DISABLE_PLUGINS=1` to turn plugin discovery off. See
  [plugins.md](plugins.md).
- **HTML reports** contain no scripts or external assets, escape every value, and set a
  Content-Security-Policy that blocks scripts.
- **The dashboard** (`openbench serve`) is read-only, listens on `127.0.0.1` unless
  `--allow-remote` is given, answers only `GET`/`HEAD`, escapes all prompts and outputs, sends a
  script-blocking Content-Security-Policy, and validates names to prevent path traversal.
- **The cache lock** (`cache_entries.lock`) is advisory and local; it coordinates OpenBench
  processes on one machine.

## v0.6.0 additions

- **No full paths in what is saved.** Run folders, reports and the history file name a file by its
  name only, without the folders above it, since those can hold your name or a client's. So that
  `openbench runs resume` finds the tasks again, a run keeps the way to them from your home folder
  (`~/tests/refunds.jsonl`) or from the folder with the runs (`<experiments>/../refunds.jsonl`).
  Three things to know:
    - A path that you typed without its first folders (`clients/acme/tasks.jsonl`) is kept as typed,
      and so is a full path that shares no folder with your home folder or with the runs.
    - A dataset is named after its file and the one folder that it is in: `acme/tasks`.
    - Runs made before v0.6.0 keep the full paths that they were stored with. They still open,
      resume and compare.
- **A run folder isn't made for sharing.** It holds your tasks, the sample answers and everything the
  models wrote. To show somebody a result, send a report (`openbench verdict`, `openbench suite
  report`, `openbench results-page`), and look through it first: a report can quote tasks too.
- **Limits for files from somebody else.** A suite file, a file in a task folder and a file of
  answers or marks can have 50 MB, and `openbench init --from` takes up to 10,000 questions. JSON
  nested thousands deep, or with a number of thousands of digits, is refused with the file's name.
