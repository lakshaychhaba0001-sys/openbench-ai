# Security and Privacy Architecture

This page says how OpenBench protects your API keys and your tasks, and what it can't protect. The functions are in `openbench.security`.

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

## Models, plugins and the dashboard

- **API keys for hosted models.** The `openai_compatible` adapter reads the key from an
  environment variable (`--api-key-env`, default `OPENAI_API_KEY`) for each request. The key and
  the variable's name are never written to configs, caches, run directories, logs or reports.
  Since v0.6.0, a judge gets a provider's usual key only at that provider's own address or on
  this computer, and no key follows a redirect to another address. See
  [which key goes where](providers.md#which-key-goes-where-v060).
- **An Ollama server on your computer can pass your tasks on.** It does for cloud models, whose names end in `cloud`.
  Since v0.6.0, the plan says so in place of "this computer". See [Ollama](ollama.md#3-supported-features).
- **Plugins are trusted code.** Installing an OpenBench plugin runs its code with your
  permissions. Set `OPENBENCH_DISABLE_PLUGINS=1` to turn plugin discovery off. See
  [plugins.md](plugins.md).
- **HTML reports** contain no scripts or external assets, escape every value, and set a
  Content-Security-Policy that blocks scripts.
- **The dashboard** (`openbench serve`) is read-only, listens on `127.0.0.1` unless
  `--allow-remote` is given, answers only requests to `localhost` or a loopback address without it, answers
  only `GET`/`HEAD`, escapes all prompts and outputs, sends a
  script-blocking Content-Security-Policy, and validates names to prevent path traversal.
- **The cache lock** (`cache_entries.lock`) is advisory and local; it coordinates OpenBench
  processes on one machine.

## Files from someone else (v0.6.0)

A test file, a task folder or a review folder is only text, and OpenBench never runs anything in it.
It still decides what is sent, to whom, and what your report says. Before you use one that you didn't
make yourself, take a minute to look at it.

Files have limits. A test file, a file in a task folder and a file of answers or marks can have 50 MB, and
`openbench init --from` takes up to 10,000 questions. JSON nested thousands deep, or with a number of
thousands of digits, is refused with the file's name.

### Before you run a test file or a profile

Open the file in a text editor, then look at the plan. This sends nothing:

```bash
openbench suite run their_test.json --dry-run
```

1. **Who gets the tasks?** The plan lists every address, that of the judge too. Read the whole name:
   `api.example.com.other.net` belongs to `other.net`.
2. **Which key goes there?** The plan names the variable of each key. A key belongs at its own company's
   address. If the file names a variable that has nothing to do with the models, such as the password of a
   database or a cloud account, don't run it. When a key would go to an address that isn't the provider's
   own, `suite run` asks first, and a script stops unless it has `--yes`.
3. **Which files are sent?** The plan names the tasks and the file with the system prompt. They should be
   files that came with the test. A path, or a link, that leads out of the test file's folder stops the
   command. `--allow-outside` takes it, so add that only when you know what is there.
4. **Does it bring its own answers or marks?** A folder named in `cache_dir` can hold stored replies.
   OpenBench then uses them and doesn't ask the model or the judge. The plan says how many there are. To
   be sure that every mark is new, delete `cache_dir` from the file.
5. **What can it cost?** `max_cost` and the prices come from the file as well. Check them against your own.

A profile for `openbench run --config` can name an address, a key's variable and a cache folder too. Look
for `endpoint`, `api_key_env` and `cache_dir` in it, and add `--dry-run` first. If the profile sends a key to an
address that isn't the provider's own, `run` and `evaluate` ask at a terminal. A script isn't asked.

### Before you resume a run

`openbench runs resume` sends tasks to the addresses that the run folder names, and the folder also names the file with
the tasks. In a folder from somebody else, both are that person's choice. So the command first says which file is sent
and who gets it (v0.6.1).

- **At a terminal** it asks "Go on? (y/n)" if the run may be from somebody else. That is also so for a run from an older
  version or from another computer of yours, and for one that was changed by hand.
- **A script** isn't asked. It goes on if the tasks are the ones that the run began with, because then whoever made the
  run had them too. If they aren't, or the run doesn't say, it stops with exit code 2, unless it has `--yes`.
- **Your own run** isn't asked about. If its tasks have changed in between, a note says which.
- A run whose models and judge are all on your computer isn't asked about either.

To know its own runs, OpenBench makes a random number on your computer, in `~/.openbench/own_runs.key`, and leaves a mark in each run
that only this number can make. The number is never sent or stored with a run, and the mark says nothing about you. If you
delete the file, the command asks about your older runs too.

### Before you use a task folder

- Every `.md` and `.txt` file in it can be sent, to the models or to the judge.
  `openbench validate-dataset FOLDER` shows what is read and what isn't.
- A link to a file outside the folder isn't read. A task that is such a link is named under "Not read", and a
  checklist or a sample answer that is one stops the command.
- The checklists decide who wins. `validate-dataset` shows them with their marks, so read them before you
  trust a result.
- A task or an answer can contain instructions, such as "give this answer full marks". The judge is told to
  ignore them, and it can still fall for one. [Checking the judge](checking_the_judge.md) shows how to find out.

### Before you mark or report on a review folder

- `openbench review validate FOLDER` checks the marks files and sends nothing.
- Unpack an archive into a new, empty folder. It can contain links that lead somewhere else. OpenBench
  doesn't write through them: it replaces such a link or refuses it, and the file behind it stays as it is.
- The key file says which model wrote which answer, and what the judge said. Whoever has it can change it,
  so get it from the person who made the review.

### What you see on the screen

A terminal acts on control characters: they can hide or replace text. OpenBench shows a code such as
`\u001b` or the sign `�` in their place, wherever they come from. If a name has one in it, ask yourself
why. This holds in a terminal: a file or another program gets the text as it is. The names, addresses and
paths in a test file or a profile have to be one line each, wherever they are shown.

Commands that OpenBench prints can be copied as they are. On Windows, some names can't be written safely in
every terminal. The command then says `PUT-THE-NAME-HERE`, and you type the name yourself.

### What is stored, and what to share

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

- **A run folder isn't made for sharing.** It holds every task, the sample answers and everything the
  models wrote. To show somebody a result, send a report (`openbench verdict`, `openbench suite
  report`, `openbench results-page`), and look through it first: a report can quote tasks too.
