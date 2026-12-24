# Human preference evaluation

A local-first workflow for blinded pairwise judgements of two models' responses. No hosted service is involved, and annotations and responses never leave your machine.

## 1. Create blind tasks

```bash
openbench preferences create --runs run_<a> run_<b> \
  --output tasks/ --key-output private/tasks.key.json [--rubric rubric.json] [--show-reference] [--csv]
```

You can also use `--results a.json b.json` with evaluation files.

- Eligible items are records with a valid response from both sources and an identical prompt, in sorted record-ID order. Excluded counts are recorded in the key.
- Each task's display order (A/B or B/A) is random. Since v0.6.0 its seed is random too, and only the key holds it.
  Before, the seed was 0 unless you named one, and anyone who knows the seed can work out the order. `--seed N` still
  gives the same order every time. Name one only if nobody who annotates can see it.
- **`tasks.jsonl` is the blind file** given to annotators. It holds the task ID, prompt, `response_1`, `response_2`, instructions, an optional rubric and, only with `--show-reference`, the reference answer. It contains no model name, version, provider, run ID, latency, token count, seed, record ID or display order. The task ID is a hash that does not reveal the order.
- **`tasks.key.json` is the unblinded key**: model identities, record IDs, categories, difficulties and display orders. Keep it away from annotators; `--key-output` lets you store it elsewhere. It records the SHA-256 of `tasks.jsonl`.
- A **leakage audit** warns, listing task IDs, if a model name, provider, run ID or non-trivial version appears in task text, for example a response saying "As model X...". Outputs are never edited.
- Existing task files are never overwritten unless you pass `--overwrite`. It keeps the seed of the key that it replaces,
  so the same runs give the same tasks again. If someone has made choices with `preferences mark` and the tasks would
  change, it refuses, because those choices would then point at the wrong model.

Example `rubric.json`:

```json
{"criteria": [{"name": "helpfulness", "min": 1, "max": 5, "description": "How useful is the answer?"}],
 "instructions": "Prefer the more accurate answer; length alone is not a reason."}
```

## 2. Annotate

### One pair at a time in the terminal (v0.6.0)

Each person runs this, with a short name of their own:

```bash
openbench preferences mark tasks/ --annotator ana
```

It shows the task and the two answers, without the names of the models, and asks which one is better:

```text
========================================================================
Pair 3 of 20
========================================================================
The task:
  | I was charged twice for my order. When do I get the second payment back?

Answer 1:
  | We're sorry. You'll have it back in 5 to 7 working days.

Answer 2:
  | Refunds are handled by the payments team.
------------------------------------------------------------------------
Which answer is better?
   1, 2, t for a tie or n for neither: 1
Saved. 3 of 20 pairs have a choice.
```

- Type `1` or `2` for the better answer, `t` if they are equally good, and `n` if neither is good enough. `left` and
  `right` work too.
- **Every choice is saved at once.** Type `s` or press Ctrl+C to stop. The same command goes on where you stopped.
- **`k` skips a pair.** The next time you run the command, it asks for it again.
- **To correct a choice,** type `b` to go back one pair, or start the command with `--redo 7` to see pair 7 again. Enter
  keeps a choice as it is.
- `/note` and some text keeps the reason for a choice, as its `rationale`. `?` lists everything you can type.
- Instructions and criteria from a rubric are shown at the start. The command doesn't ask for `rubric_scores`. You can
  add them to the file by hand, and later choices keep them.

The choices are in `annotations-ana.jsonl`, in the folder with the tasks. The command never reads the key, so you can
send people a folder without it. At the end it prints the command for the result, or asks them to send you that file.

### By hand, or with another tool

Annotators write one record per judgement, as JSONL or CSV:

```json
{"annotation_id": "r1-0001", "task_id": "3f2a...", "annotator_id": "rater_01", "outcome": "response_1",
 "rubric_scores": {"helpfulness": 4}, "rationale": "More precise.", "confidence": 0.8,
 "timestamp": "2026-11-10T10:00:00Z"}
```

| Field | Required | Values |
| --- | --- | --- |
| `annotation_id`, `task_id`, `annotator_id`, `outcome` | yes | `outcome` is one of `response_1`, `response_2`, `tie` or `neither` (both unacceptable). |
| `rubric_scores` | no | Numbers within each criterion's range. In CSV, use `rubric:<criterion>` columns. |
| `rationale` | no | Plain text, at most 5,000 characters. |
| `confidence` | no | A number in [0, 1]. |
| `timestamp` | no | ISO 8601. |
| `metadata` | no | A small object of scalar values. |
| `schema_version` | no | If present, must be `0.4.0`. |

Annotator IDs must be **pseudonymous** (`[A-Za-z0-9_.-]`, up to 64 characters). Email-like IDs are rejected or warned about.

## 3. Validate

```bash
openbench preferences validate --key private/tasks.key.json --annotations annotations.jsonl [--annotators roster.txt]
```

Imported files are treated as untrusted. The following are **errors**:

- unknown fields;
- an unknown task ID;
- a missing required field or an invalid outcome;
- a duplicate annotation ID, or the same annotator judging the same task twice;
- an out-of-range rubric score or an unknown rubric criterion;
- an over-long rationale, or an invalid timestamp, confidence or metadata value;
- malformed JSON, or a line that is not an object;
- an annotator missing from the roster (with `--annotators`);
- a schema-version mismatch.

Files over 50 MB are refused. Parsing uses only `json` and `csv`, and imported text is never executed.

## 4. Analyse

```bash
openbench preferences analyze --key private/tasks.key.json --annotations annotations.jsonl --elo --format markdown --output prefs.md
```

Without `--format`, `preferences analyze` uses the `--output` extension (`.md`, `.markdown`, `.csv`,
`.json`, `.html` or `.htm`) and defaults to JSON for stdout or filenames without a recognized
extension. An explicit `--format` takes precedence. Use `--format html` for a self-contained
page that opens offline.

**Win rates**

- The **headline** win rate of A over B is **task-weighted**. Each task's value is the mean of its annotations (A win = 1, tie = 0.5, B win = 0), so every task counts once even if it has more annotators.
- The CI comes from a **bootstrap over tasks**. Annotations stay clustered within their task, so they are never treated as independent.
- The annotation-weighted rate is also reported.
- `neither` outcomes are counted but excluded from win rates. Tasks with only `neither` judgements, and unannotated tasks, are counted.

**Breakdowns and checks**

- Win rates are broken down by category and difficulty.
- Per-annotator counts and win rates are reported, with an `annotator_imbalance` warning when one annotator contributes more than half of the annotations.
- **Position bias**: the share of decisive choices that went to `response_1`, with a CI. A warning is given if the CI excludes 0.5.

**Agreement**

| Measure | Requirements and behaviour |
| --- | --- |
| Percent agreement | Over annotator pairs within each task. |
| Cohen's κ | Per annotator pair, over shared tasks. Needs at least 2 shared tasks; `null` if expected agreement is 1. |
| Fleiss' κ | Over tasks with the modal number of ratings (at least 2). Tasks with other counts are excluded and counted. |

- All measures are computed in **display space** (`response_1`/`response_2`) and **model space** (A/B).
- Observed agreement is identical in both spaces, because all annotators of a task see the same order. κ can differ, because relabelling changes the category marginals.
- κ is unstable with few shared tasks and is affected by imbalanced categories (the prevalence paradox).

**Elo (optional, `--elo`)**

- K = 32, initial rating 1,000, ties count 0.5, and `neither` is skipped.
- Ratings are updated in a deterministic order: by timestamp, then by annotation ID.
- *Elo ratings are relative to this pool of models, prompts and annotators, depend on update order, and are not absolute measures of answer quality.* They do not replace the win-rate statistics above.

Analyse several model pairs at once by passing several keys, for example `--key k_ab.json k_bc.json`; Elo then covers every model involved.

**Bradley-Terry ratings (optional, `--ratings bradley-terry`, v0.6.0)**

- A Bradley-Terry model is fitted to all comparisons at once by maximum likelihood (the MM algorithm, no extra dependencies), so unlike Elo it does not depend on update order.
- Ties count as half a win for each model. `neither` annotations are excluded from the fit but remain in the win-rate summary and counts above.
- Each model gets a strength, a log strength centred on the pool mean, and a rank. Exponentiating the difference between two log strengths gives their fitted odds. Models within `1e-9` of the highest log strength in a rank share that rank (for example, 1, 1, 3).
- Bradley-Terry ratings are included in JSON, Markdown and HTML reports. CSV output keeps its
  fixed preference table and does not include them.
- The report includes the convergence tolerance and iteration count. If the comparison graph is disconnected, no finite fit exists, or the algorithm reaches its limit without converging, the report explains why ratings and ranks are unavailable.
- *Assumptions and limits.* Log strengths are relative to this pool of models, prompts and annotators. The fit treats comparisons as independent and omits task clustering and annotator effects. It provides point estimates only.

The analysis output is **unblinded**, because it joins annotations with the key. Do not share it with annotators who are still working.

## 5. Does a metric or a judge agree with people? (v0.5.0)

`--compare-metric NAME` adds a section to the analysis: for every task, the metric prefers the
response with the higher score, and that preference is compared with the human majority.

```bash
openbench preferences analyze --key prefs/tasks.key.json --annotations annotations.jsonl \
  --compare-metric exact_match --experiments-dir experiments
# Key built with --results instead of --runs: give the same two evaluation files
openbench preferences analyze --key prefs/tasks.key.json --annotations annotations.jsonl \
  --compare-metric f1 --metric-results eval_a.json eval_b.json
```

It reports percent agreement (with a bootstrap CI over tasks), Cohen's kappa against the human
majority, agreement on decisive tasks, a confusion table and a breakdown by category. Tasks
without a strict human majority are excluded and counted. For an LLM judge, see
[llm_judge.md](llm_judge.md).
