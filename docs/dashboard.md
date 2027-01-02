# Results anyone can read: HTML reports and the local dashboard

## Self-contained HTML reports

`openbench analyze` and `openbench rank` can write a single HTML file that opens in any browser,
with no internet connection and nothing to install:

```bash
openbench analyze --runs run_<a> grp_<b> --format html --output comparison.html
openbench rank --runs run_<a> run_<b> run_<c> --metric exact_match --format html --output ranking.html
```

`openbench analyze --runs grp_<id> --output variability.html` shows how scores vary across
repetitions, how often responses stay identical, and each repetition's failures and mean latency
when available.

- It is rendered from the same payload as the JSON and Markdown reports, so the numbers match.
- Differences and means are drawn with their confidence intervals as inline SVG.
- There are no scripts or external files. Every value, including model names, is HTML-escaped,
  and the page sets a Content-Security-Policy that blocks scripts.

`openbench preferences analyze` with `--format html` or `--output prefs.html` creates an
unblinded page, so wait until annotators finish rating before sharing it with them.

## A results page to share

`openbench results-page` turns your own stored runs into a small website: one table for each
dataset and metric, and a page for each model.

```bash
openbench results-page --runs run_<a> run_<b> grp_<c> --output site/
```

Open `site/index.html` in a browser. The runs may come from several datasets. Runs share a table
when they answered the same tasks and were scored in the same way; the others get a table of their
own, with the reason. Every metric that the runs have is shown, unless you choose some with
`--metric exact_match accuracy`.

A table never shows one bare order, because that would claim more than the runs can support:

| Column | Meaning |
| --- | --- |
| **Possible place** | Where a model may stand once luck is taken into account. "1st to 3rd" means that these runs can't tell whether it comes first, second or third. |
| **Score**, **95% interval** | The mean score, and how far it could move with other tasks like these. |
| **Not settled yet against** | Models it couldn't be told apart from. That doesn't make them equal: often there are too few tasks. To show a tie, use [`openbench verdict`](verdict.md). |

Above each table, a sentence says which models did better than others by more than luck would
explain, and whose order isn't settled yet.

The numbers are those of `openbench rank`, and the command that gives them stands under each table.
Each score leads to its run, with the run ID, date, settings, metric versions and the SHA-256 of the
dataset. Tasks for which some model has no score are left out for all of them, and the page says how
many and why. If those tasks could turn a result around, a warning says so under the sentence and on
the models' own pages, in the words of `openbench rank`. A refused or empty answer counts as not solved (v0.6.1), and the page says how many there were and why.

The page is about these runs on these tasks. It doesn't say which model is best in general.

**Answers that people marked:** their marks aren't stored in the runs, so this page can't show them.
If none of the runs has a score, the command stops and prints the line that makes a page from
people's marks: `openbench verdict` with `--people`.

### Publish it

The folder holds plain HTML files. They have no scripts and load nothing from elsewhere, so any web
host can serve them. Building them sends nothing: the page is public only once you upload it.

For GitHub Pages, build into the folder that your repository publishes, for example `docs/`:

```bash
openbench results-page --runs run_<a> run_<b> --output docs/
git add docs && git commit -m "Update results" && git push
```

Then choose that branch and folder under **Settings > Pages** in the repository. Building again
replaces the earlier pages and removes those of models that are gone. Other files in the folder stay
as they are, and a page that this command didn't make is never replaced.

**Before you publish,** look at the names. The page shows names of models, providers and datasets,
run IDs and dates. A dataset is named after its file and the folder it is in. Prompts, answers,
system prompts, endpoints and full file paths are not shown.

## `openbench serve`: a read-only local dashboard

Run evaluations in the terminal and use the browser to inspect their results. From the
repository root, install OpenBench in a Python 3.10+ environment with
`python -m pip install -e .`. Skip the first command below if you already have saved runs.

```bash
openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model demo --repetitions 3 --no-cache
openbench serve --open
```

The command above uses the default mock provider, which gives the same answers on
all three runs. To see scores change, try the offline example below. It gives each
answer from `example-model-a` a 25% chance of a simulated error. The seed is fixed,
so rerunning the example reproduces the same pattern of errors. Both examples run offline.

```bash
python examples/v040_workflow.py results/demo
openbench serve --experiments-dir results/demo/experiments --reports-dir results/demo --port 0 --open
```

The default address is `http://127.0.0.1:8765/`. Use `--port 0` to pick a free port.
Keep the terminal open while browsing. Press Ctrl+C to stop the server.

**Empty overview?** Check where you ran `openbench run`. By default the server looks for
`experiments/` in its working directory. Pass `--experiments-dir` the directory containing
the `run_*` folders. Use `--reports-dir` for saved analysis reports. Refresh the page
after a new run. The dashboard never starts a model or changes a saved run.

### Navigation

The dashboard reads saved results on each request. It works offline without JavaScript,
third-party fonts or a frontend build step. Use the language menu in the header to choose
**EN** (English), **中文** (Chinese) or **Português (Brasil)** (Brazilian Portuguese)
without losing your filters. You can also open `/?lang=zh` or `/?lang=pt-BR` directly.
Unknown language codes and missing translations fall back to English. Saved answers,
references and report text keep their original language.

![The offline example shows exact match rising from 70% to 75% to 80% across three runs.](assets/dashboard.jpg)

| Page | Shows |
| --- | --- |
| `/` | Search runs by model, provider, run ID, group or dataset. Filter by status or dataset, sort by time and change the chart metric. Each row includes scores, tokens, cost and links to details. |
| `/runs/<run_id>` | Inspect prompts, responses, references and scores. Search the entire run or filter to items that failed any metric or have missing or invalid answers. |
| `/compare` | Select two runs, swap the baseline and inspect paired answers by score change. |
| `/groups` and `/groups/<grp_id>` | Browse repeat groups, look up individual repetitions, compare the first and last, or check how much of the variation comes from re-running. |
| `/reports` and `/reports/<file>` | View saved JSON analyses in the dashboard or open an unchanged HTML snapshot. A repeated-run JSON report shows the scores recorded in the file, even if the original runs are no longer available. |

For a JSON analysis, select **Standalone report** to open the same layout as the CLI
HTML export. **View current group** appears only when the group is still available.
The dashboard keeps the scores saved in the report even if the live group has changed.

### Follow a score change to the answers

In the offline example, open **Repeat groups**, select **example-model-a** and choose
**Compare first & last**. The first run answered 14 of 20 questions correctly. The last
answered 16 correctly. Six answers improved, four got worse and ten kept the same score.

Select **Lower** and find `reasoning_002`. The question asks how many cupcakes go into
each box. Run A returned `12`, the reference answer. Run B returned a simulated error.

![Four answers lost points despite the overall gain. The first pair shows the two cupcake answers.](assets/dashboard-compare.jpg)

To compare a different pair of runs, start from **Overview**.

1. Filter the overview to one dataset. The chart shows up to four groups or runs in the
   current order. Only consecutive repetitions in one group are connected. Select a point
   to inspect its run. The table also lists independent runs and runs without scores.
2. Check two rows, then select **Compare**. The earlier run is the baseline A. You can
   also open `/compare?base=run_<a>&candidate=run_<b>&metric=exact_match` directly.
3. Select **Lower** to see where B scored less than A. **Higher** and **Lower** refer
   to the sign of B minus A. Whether a higher score is better depends on the metric.
   Search by ID, prompt, response or reference to narrow the sample set.

The runs must have the same known dataset checksum. Only unique item IDs with matching
prompts and references and valid scores on both sides contribute to the paired means.
Other items are marked **Unpaired**. If normalization, metric options or metric versions
differ, the answers are displayed without score changes. Searching changes the set used
for the means. Filtering by direction only changes the list below. The paired mean can
differ from a headline score that counts missing responses as zero. For confidence
intervals and statistical tests, run `openbench analyze --runs run_<a> run_<b>`.

The **Tokens** column shows the run total, with `(est.)` for locally estimated or mixed
counts. A dash means usage or cost data is unavailable, for example when pricing or
`performance.json` is missing.

A run's page also shows the median and 95th-percentile request latency in ms next to the
estimated cost, or `unavailable` when the run has no usable latency data.

If a run was marked with a [checklist](checklists.md), a line under each answer says whether it is
solved and why. Open it to see every point: kept, missed, broken (a must-pass point) or not marked,
with its marks and the words in the answer that the judge quoted. A point that isn't marked says why.
`openbench runs show RUN_ID --item TASK_ID` prints the same in the terminal.

### See how a score moved

Open **Filters** and choose one model and one dataset. When at least two completed runs match, a
**Trend** table appears above the runs, with the oldest run first. It shows each score, the change
from the run before, and the estimated cost.

Runs with another system prompt, temperature or other settings stand in the same table, so a
change can come from the settings and not from the model. The provider is shown beside each run when
there is more than one, and so is a [variant name](model_comparison.md) if the run has one.

A dash in place of a change means that the two runs can't be compared: they answered other tasks,
one belongs to a test that stopped early, or the metric's version, its options or the text
normalization changed. A new price for a judge model doesn't matter. A change can also be luck: `openbench analyze` tells you how sure it is.

### Safety

- **Read-only.** It only reads files; it answers `GET` and `HEAD` and refuses everything else.
  It never writes to the experiments or reports directory.
- **Local by default.** It listens on `127.0.0.1`. Listening on another address needs
  `--allow-remote`. Do that only on a network you trust, because anyone who can reach it can read
  your prompts and model outputs.
- **Only under this computer's own name.** Without `--allow-remote` it answers requests to `localhost`,
  `127.0.0.1` and `[::1]`, and to no other name. So a website that you visit can't read your runs through
  your browser. A tunnel such as `ssh -L 8765:localhost:8765` works as before. If you reach the dashboard
  under a name of your own, for example through a proxy, start it with `--allow-remote`.
- **Escaped.** Prompts and model outputs are untrusted text and are always escaped. Pages carry a
  Content-Security-Policy that blocks scripts.
- Only the standard library is used (`http.server`).

With `--host 0.0.0.0 --allow-remote --open`, the browser opens `127.0.0.1` at the
server's actual port. The terminal still prints the wildcard bind address and the local URL.
Wildcard IPv6 bind addresses use `[::1]` for the browser. Other hosts stay unchanged.
