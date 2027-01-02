# Changelog

All notable changes to **OpenBench AI** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **Refused and empty answers count the same with every provider.** A refusal, a blocked prompt or a reply without text is asked once and counts as not solved. With Anthropic and Gemini it was asked up to three times and counted as missing, so a new run or verdict with such answers can come out differently. Stored runs keep their scores. A comparison says so if one model's stored answers are from when it had up to three tries and the other's aren't. An answer that ran out of tokens before its first word still counts as missing.
- **`rank`, `analyze` and the results page count refused, empty and broken answers as not solved,** as `verdict`, `pick` and `suite` do. Before, they left those tasks out for every model, so a model that refused a lot could look better than it was. Such a comparison can come out differently now. In JSON, `refused_answers` tells new reports from older ones. `plan --pilot-runs` counts them in the same way.
- **Every command says why an answer was refused or empty,** with a count for each: blocked by the provider's safety check, declined by the model, ended for another reason, or empty without a reason. Only what the provider reports is used. If missing answers of Anthropic or Gemini can be refusals from before this version, the comparison says so.
- **An answer that the provider's safety check cuts off halfway counts as not solved,** and is shown as blocked. Before, it was scored on its first half, so it could count as right. No metric and no judge reads that half any more. Stored answers from before this version don't say which ones were cut off. If they stand beside newer answers that were, the comparison says so.
- **A task can say that refusing is right.** With `"refusal_is_right": true` in its metadata, a block by the provider's safety check or a refusal without words counts as solved, in every metric, comparison and report. A tag never does that, and no built-in task has the field. The reports say how many refusals counted as right and for which reason. On such tasks, the version of each metric ends in `+refusals`, so results from before aren't compared with new ones. A stored answer without text from before is asked again there, because nothing says whether it was a refusal. `validate-dataset` says how many tasks have the field. See `docs/dataset_catalog.md`.
- **OpenAI's error `invalid_prompt` counts as a block by its safety check if the message says so:** not solved, and asked once. With any other message it stays a failed request.
- **`accuracy` reads numbers such as "12,5" and "12 000" where one meaning makes sense,** and says so in the result. 12,5 counts for the sample answer 12.5 and not for 12, and 12 isn't in "12 000" any more. So a list written "12,5" without a space counts as wrong for 12, and a warning says how many answers that is. "12, 5" and "12,5,7" are still lists. Where two meanings are possible, it guesses nothing and names the number. Tasks whose answers begin or end with a number get version 0.4.0, so an older run on them isn't compared with a new one: repeat the same `pick` or `run` command to score the stored replies again without asking the model. See `docs/metrics.md`.
- **`keyword_coverage` (`keyword_match`) matches whole numbers only:** 12 isn't in "120" any more, and a warning names the answers where that made a difference. Tasks with a number at the start or end of a keyword get version 0.2.0. All others keep 0.1.0 and their scores.
- **`regex_match` no longer counts an empty answer as right.** That happened with a pattern for what must not be said, such as `^(?!.*idiot)`, in the scores of `run`, `runs list` and `runs compare`. `verdict`, `pick` and `suite` already counted it as not solved. Tasks with such a pattern get version 0.2.0 of the metric, so older runs on them aren't compared with new ones. All others keep 0.1.0.
- **A slow pattern no longer hangs a run.** `regex_match` gives an `answer_pattern` 10 seconds for one answer (`time_limit` in its options). After that the answer has no result, a warning names the task, and `verdict`, `pick` and `suite` treat it as open. Every other score stays the same.
- **The dashboard answers only under this computer's own name**: `localhost`, `127.0.0.1` or `[::1]`. If you reach `openbench serve` under another name, for example through a proxy, add `--allow-remote`.
- `openbench judge` ends with exit code 1 if every request to the judge failed. The report is still written.
- `openbench plan --output NAME` takes the format from the ending, as the other commands do. Before, `plan.html` held Markdown.
- `run`, `evaluate` and `judge` say so before the first request if they send to a model elsewhere and no prices were given.
- **A judge has room for 4,096 tokens in each reply,** so that one that thinks first gets to its mark. It was 8 in `openbench judge`, 16 for `llm_judge` and 1,024 for a checklist. The highest cost that is shown counts all of that room and goes up, so a `--max-cost` that was just enough can now stop a command before it starts. The bill goes up only for judges that think. `--judge-max-tokens`, or `--max-tokens` in `openbench judge`, sets another room. Marks in the cache are from a judge with less room and aren't used for new runs. Comparisons say so if the judge had different room for the results, and a resumed run keeps the room that it began with.
- **`judge` and `evaluate` have a cost limit of 5,** for prices in USD, EUR or GBP, and say what the judge can cost and what it did cost. When the limit is reached, the judge isn't asked any further, the report is written from the marks so far, and the exit code is 1. `--max-cost` sets another limit. Without prices, they say that no limit can hold.
- **`runs resume` says who gets the tasks, and asks first if the run may be from somebody else.** A script goes on if the tasks are the ones that the run began with. Otherwise it needs `--yes`. To know its own runs, OpenBench keeps a random number in `~/.openbench/own_runs.key`.
- `runs resume` stops if another `--cache-dir` than before holds answers that would go into the run.
- A second `pick` in a folder where one is running stops before it sends a task.

### Fixed
- On Windows, the checksum in `tasks.key.json` now matches the bytes of `tasks.jsonl`.
- The printed `openbench runs resume` command also names the key's variable, the cache folder and the experiments folder, if you gave them.
- **After a full disk, answers that were stored without their scores are scored, and aren't asked and paid for again.** `runs resume`, `pick` and `suite run` do that. Commands that need the scores name the run and the command that helps, in place of an unclear error.
- A fault that a router or an Ollama server reports inside an answer counts as a failed request, not as an empty or half answer.
- `verdict` and `suite` no longer advise another judge when the missing result is from a metric without one.
- A file that isn't UTF-8 gives a message with its name and line, in every command that reads one.
- `--timeout` refuses `nan`, `inf` and times that no computer can wait. `--max-requests-per-minute` refuses `nan`.
- `compare` and `export` with a file that holds no result, a file in place of the experiments folder, a port above 65535 and an Ollama address that doesn't answer in JSON give a clear message.
- A terminal that can't show a character gets its code, and the command goes on.
- `run` with an unknown provider says only that, and no longer where the tasks would go.
- `pick` no longer says that answers are in the cache if no model gave one, and says when asking the judge again needs a higher `--judge-max-tokens` first.
- `openbench doctor` lists the `hub` extra.
- HTML reports: scroll bars follow dark mode, and warnings are easier to read.

### Documentation
- The glossary explains checklist, judge, solved and token.
- The README, the roadmap, the security policy and the docs describe the current version, and no longer say what older versions introduced. The README has a new demo of `openbench init` and `openbench suite`.
- The roadmap says what v0.6.0 brought, what is still open and where the project could go.
- Corrected: several processes can share the response cache, the 48 oldest built-in records have no `version`, and the README lists the current versions of `accuracy`, `structured_output` and `semantic_similarity`.
- `V0_3_1_COMPATIBILITY_REPORT.md` and `V0_4_0_RELEASE_NOTES.md` moved to `docs/history/`.

## [0.6.0] - 2026-12-30

Help texts mark the new options with `v0.6.0:`. Existing commands, public Python names, run directories and scores work as before, with a few exceptions for safety, all listed below:
- A judge, or a model in a `run --config` profile, at another company's address no longer gets a provider's usual API key by itself.
- `run --config` and `evaluate --config` ask once at a terminal before they send a key to such an address. Scripts go on.
- Run folders, reports and the history file no longer hold full folder paths. 0.5.1 and 0.5.2 can show such a run, but can't resume it if the tasks were named by a full path.
- An empty answer that used up the limit of output tokens counts as missing. Before, it counted as wrong.
- A task's `expected_schema` can no longer make OpenBench fetch a schema from the web or from another file.
- `preferences create` uses a random seed unless you give one.
- If `--output` names a link, the report replaces the link, and the file behind it stays as it was.
- A dataset doesn't load if its records have a `metadata.checklist` or `metadata.accepted_answers` of another shape than described below. Earlier versions ignored these fields.
- `--output NAME.html` now writes a web page in `runs compare`, `judge`, `preferences analyze` and `validate-dataset --quality-checks`. Before, such a file held Markdown or JSON.
- `accuracy` scores tasks whose answers begin or end with a number in a new way, because it used to find 12 in "12.5".

The ten v0.3.1 dataset files are unchanged; mathematics gains `hard.jsonl`, so a run over the whole `datasets/mathematics` folder now has 35 items; safety gains `refusal.jsonl`, bringing its category total to 32; multilingual gains Hindi, Gujarati and Telugu items in `indian_languages.jsonl`, bringing its category total to 50.

### Added
- **Judge cost ceiling:** `openbench judge --dry-run --pricing-file prices.json` estimates a cost ceiling for the selected pairs in both display orders (#462, #544).
- **Share a history comparison:** `openbench history compare --output compare.html` writes a self-contained page with scores, changes and metrics in only one run; JSON, Markdown and text remain available (#416, #539).
- **Hugging Face Hub imports:** `openbench import-dataset --hub-dataset NAME --split SPLIT` uses the optional `hub` extra to read a pinned dataset revision and record its commit, configuration, split and available licence in JSONL (#410, #543).
- **Trend on the dashboard:** filter `openbench serve` to one model and one dataset, and a table above the runs shows how each score moved from run to run, with the estimated cost. A change is shown only between runs with the same tasks and the same scoring (#362, #537).
- **Checklist points on the dashboard:** the page of a run in `openbench serve` shows, under each task, which points of its checklist the answer kept, missed or broke, the marks, and the judge's quote or why there is none, in the words of `runs show --item` (#548).
- **Pick a model in one command:** `openbench pick` gives your own tasks to two or more models and says which did better, that they are tied, or that it isn't settled yet. It first shows the requests, the cost and who gets your tasks, checks the API keys, and asks before it spends an unknown amount. `--dry-run` stops there. `--max-cost` is one limit for all models and the judge while it runs. `--variant NAME SETTING=VALUE` compares one model with itself under other settings. A complete stored run that matches in everything is used again instead of asking the model twice; `--fresh` asks again. See `docs/pick.md` (#496, #508, #511).
- **`openbench init`:** writes a first test that runs right away, without a key or a cost: three example tasks and `my_test.json`. `--from questions.txt` (or a CSV) makes the test from your own questions, with one checklist for all of them. Nothing is sent and no file is replaced (#424, #503, #509).
- **Tests you can repeat:** a suite file holds the tasks, the models, the metrics, the judge and the gap that matters. `openbench suite run FILE` asks every model again and says which did better, and `suite report` writes the report on the last run. Runs from before a change to the file or its tasks are never compared. See `docs/suites.md` (#499).
- **Fail a build when a model got worse:** `openbench suite check FILE` compares every candidate of the last run with the suite's `baseline`. It exits with 0 (better or no worse), 1 (worse), 2 (can't be checked, for example because answers are missing) or 3 (not settled yet, see `--not-settled ok|fail`). `examples/github_actions/` has a workflow to copy that needs no secret. It says when the full report can be less sure, because the report asks a harder question (#425, #519, #532).
- **The verdict report:** `openbench verdict` compares stored runs and says which model did better, which are tied, or that it isn't settled yet, with a gap you choose. "No difference found" is never called a tie. The report shows cost and time, the tasks on which the models differed, how the judge was checked and what would settle it, as Markdown, JSON or a web page. From Python: `openbench.verdict`. See `docs/verdict.md` (#477, #490, #504).
- **The words behind a broken "must not":** the verdict shows the judge's quote, and lists every answer that failed only for that, also where no model solved the task. One misread sentence is enough to fail an answer, and now it can be seen (#557).
- **The verdict's commands work for runs in a folder of your own:** the `openbench review create` that it prints has `--experiments-dir`. When the judge would only repeat itself, the verdict names another judge or your own marks in place of `--missing-marks` (#557).
- **Missing marks can't change the winner:** if requests failed or a judge couldn't mark some answers, the verdict is also worked out for the worst case. If that would change it, it is "not settled yet", with how many answers of which model are missing (#507). `openbench runs resume RUN --missing-marks` asks the judge again for just those, never the model, and `--judge-model` lets another judge mark all answers as a new run (#515).
- **Tasks as text files:** a dataset can be a folder: `NAME.md` with the prompt, and next to it `NAME.answer.md` with a sample answer or `NAME.checklist.md` with one point per line (`- [3] ...`, `- [must] ...`, `- [must not] ...`, `- [1, overall] ...`). `ALL.checklist.md` counts for every task that has neither. A link that leads outside the folder isn't read. Errors name the file and the line. See `docs/task_folders.md` (#474, #509).
- **Tasks without a sample answer:** a task can have a checklist instead of an `expected_answer` (#469).
- **A judge that marks each point:** the `checklist_solved` and `checklist` metrics ask a judge model whether an answer does what each point of the checklist says. A yes counts only when the judge's quote is really in the answer and long enough to show something: three letters or digits, a whole number, or the whole answer. A quote that cuts a number in two doesn't count. Points that couldn't be marked are left out and counted, not scored 0 (#473, #526).
- **Checklist drafts:** `openbench checklist draft` lets a model propose a checklist for one task, for every task of a folder that has none, or with `--shared` one for the whole folder. It says what is sent and, with prices, the highest cost first. Nothing uses a draft until you rename its file. See `docs/checklists.md` (#478, #489, #513, #572).
- **A judge from the command line:** `run` and `evaluate` take `--judge-model NAME` or `PROVIDER=NAME`, `--judge-endpoint`, `--judge-api-key-env` and `--pass-mark`. With prices for the judge, `run --dry-run` and `--max-cost` count its calls too (#455, #480).
- **Mark answers blind:** `openbench review create`, `mark`, `validate` and `report` let people mark checklist answers without knowing which model wrote them, one at a time in the terminal, with every mark saved at once. The report compares the judge with people and people with each other, and corrects each model's solved rate. `--marks-from` keeps earlier marks for answers that didn't change. See `docs/checking_the_judge.md` (#482, #486, #506).
- **A verdict from people's marks alone:** `openbench verdict --people review/report.json` needs no judge and no API key. A judge's marks are never mixed in (#501). Answers that people left open, tasks that one model has no answer to, and split marks that are mostly about one model can't change the winner, and the page says so when a winner or a tie rests on split tasks (#518, #520, #523). With three models or more, a model with failed requests doesn't stop the comparison of the others: people mark the answers that are there (#570). If people left answers open, the judge's corrected rates are shown as a range (#520).
- **Compare models without an API key:** `openbench paste` shows your tasks one by one, reads the answers you paste from a chat window and stores them as a run. It says before the first task how much your tasks can show. You can stop and go on later. Cost and time say "not measured". See `docs/paste_answers.md` (#501, #514).
- **Answers from other tools:** `openbench import-answers` reads finished answers from a CSV, a JSONL or a Promptfoo output file, also from a table with one column for each model, and stores one run per model, marked `manually_imported`. It shows what it read before it stores anything or calls a judge. See `docs/import_answers.md` (#492, #510).
- **One text from a chat:** `openbench import-answers --format text` reads the answers to all tasks from one text with a line such as "Task 3" before each, and shows which task each one was matched to. `openbench paste` asks when such a text is given as the answer to one task (#556).
- **Missing marks aren't hidden:** `openbench import-answers` and `openbench paste` say how many answers a judge couldn't mark, why, and what gets the missing marks. They then end with exit code 1 (#556).
- **Stop a run and go on later:** the first Ctrl+C during `run`, `pick`, `suite run` or `runs resume` waits for the answers on their way, stores everything and names the command that goes on. The same `suite run` command asks only for what is missing. The commands end with a line that says what was really spent (#519).
- **Compare numbers by value:** the `number_match` metric reads the final number of an answer and compares it as an exact fraction, so `8.750` and `35/4` pass for `8.75`. It has an optional `tolerance` (#470).
- **Score extracted facts field by field:** the `field_match` metric reads a JSON object or `name: value` lines and gives the share of the expected fields that are right, without a judge. Data extraction was suggested by TejasDharmale in #9 (#475).
- **Indian number grouping:** `number_match` and `field_match` read `1,00,000` and `12,34,567` as one number. Both metrics now have version 0.2.0, so results that you made with an earlier state of `main` aren't compared with new ones as if nothing had changed (#550).
- **Units in extracted facts:** `field_match` has an option `units: ignore`, off by default, that accepts a currency sign or a common unit beside a number, so `$1,250` counts for `1250`. It doesn't check that it is the right unit; `details["fields"]` lists what was left out (#550).
- **See why an answer passed or failed:** `openbench runs show RUN --item TASK` prints one task with its answer, its scores and each checklist point. Evaluation reports list the points missed most often, and `runs compare` shows them side by side (#476).
- **Compare two prompts or settings of one model:** `openbench run --variant NAME` gives a run's settings a short name, and `analyze`, `rank` and `runs compare` call the run `MODEL [NAME]`. When runs share a model, `analyze` and `rank` say which stored settings differ, never the text of a prompt (#419, #487).
- **`run --reasoning-effort low|medium|high`** for `openai_compatible` servers, stored with the run (#420, #487).
- **`run --limit N`:** run only the first N items, for a small and cheap first look. In Python, `Dataset.head(n)` (#275, #472).
- **A results page from your own runs:** `openbench results-page --runs ... --output site/` builds a folder of plain web pages, with a table for each dataset and metric and a page for each model. Models get a range of places instead of one bare order, and every score leads to its run, date and dataset checksum. When tasks without a score could turn a result around, the pages say so (#93, #493, #505, #574).
- **Where a run's prices came from:** `runs show` and `runs compare` name the source next to the cost, for example `0.283 USD (prices from prices.json; tokens reported by the provider)`. Only the file's name is stored (#422, #484).
- **Difference in cost, with a range:** `openbench verdict`, `openbench analyze --runs` and the reports of `pick` and `suite` say how much more one model costs per task than the other, from 80 tasks up with a 95% range over the same tasks. Only the answers are in it, not the judge. While an answer of either model is missing or has no known cost, there is no range, and the report says whose answers and how many. Different currencies are never compared. It never decides which model did better. Of tied models, the report calls the cheaper one the sensible choice only if that isn't chance (#530).
- **A judge that fails doesn't cost the answers:** if none of its first 8 replies can be used, it isn't asked for the rest, and you see the first error. The answers stay stored, so going on asks only the judge again (#531).
- **Advice that can help when marks are missing:** if the judge replied and would only repeat itself, `run`, `pick`, `suite run`, `suite check` and `runs resume` name another judge or your own marks in place of `--missing-marks` (#555).
- **`--timeout` counts for the judge:** in `run`, `pick` and `suite run`, a judge gets as long for a reply as the models, and never less than 30 seconds. `evaluate`, `import-answers`, `paste` and `runs resume` take `--timeout` too. A stopped `suite run` goes on with the time that the file and the command say now (#553).
- **Ollama's cloud models aren't called local:** before a run, OpenBench says that a model such as `gpt-oss:120b-cloud` is passed on to Ollama's servers, in place of "this computer" (#553).
- **A score says how many answers it rests on:** when a judge left answers without a mark, `run`, `runs resume`, `runs list` and `runs show` write "1.0 (5 of 60 marked)" or "no marks". `run` and `runs resume` then print the command that asks for the missing marks, and end with exit code 1. `pick` and `suite run` print it too and end as before, because `suite check` decides whether these marks matter (#532). `runs list` and `runs show` also have the date of a run (#531).
- **Missing results that matter:** `analyze` and `rank` warn when missing answers or marks could change which model is ahead, and `runs compare` shows how many answers have no result (#532).
- **Cost and time per solved task:** `openbench.spend.arm_spend` in Python, and in the verdict report. An answer without a mark is left out of it, because nobody knows whether it solved its task (#471, #554).
- **Customer support starter set:** 20 invented tasks for one invented shop, each with a checklist, in `datasets/customer_support/starter.jsonl`. `examples/support_test.py` shows a whole test offline (#483). Three tasks (004, 008, 018) got clearer points after a first test with real models, so runs on the earlier state of `main` aren't compared with new ones.
- **Maths with marks for each step:** 20 tasks from school to the first year at university in `datasets/steps/mathematics/steps.jsonl`, each with a checklist for the steps and the result. A slip in the last line keeps the marks for the steps. The built-in catalog now has 297 examples in 11 categories (#551).
- **Stop a comparison as soon as it is settled:** `openbench pick --looks 3` asks two models the tasks in a random order, looks at the results three times on the way and stops at the first look that settles it. All looks together keep the usual 5% error rates. The plan is fixed before the first request, and `openbench verdict` gives the same result later (#529). A new test says how many of its tasks both models had already answered, in tests with looks and in usual runs (#571).
- **Planned early looks in Python:** `openbench.stats.sequential` lets a test of 40 to 500 tasks stop at one of 3 to 5 planned looks and keeps both error rates at 5% (#485).
- **Estimating a big task from a part (experiment):** `openbench.estimate` and `scripts/estimate_trial.py`. `docs/estimating_a_big_task.md` lists the test it must pass on real answers before it counts as a feature (#481, #495).
- **Quality audits, checklists:** `validate-dataset --quality-checks` warns when two points of one checklist have the same text (DQ016) and notes a checklist with only one point (DQ017). Tasks that share a checklist, such as `ALL.checklist.md` in a task folder, get one finding together (#517).
- **Quality audits, accepted answers:** `validate-dataset --quality-checks` notes a `metadata.accepted_answers` entry that is the same as the expected answer or an earlier entry after `exact_match` normalisation (DQ015), so a copy-paste slip no longer hides the alternative that was meant to be accepted (#467, #546).
- **For contributors:** a new command can live in its own file in `openbench/commands/` and is found automatically (#468).
- **Plans name what is sent:** `pick` and `suite run` list every file, who gets it, the variable of every key, and how many replies of the judge are already stored. Paths in a test file stay in its folder unless you add `--allow-outside`. When the file sends a key to an address that isn't the provider's own, `suite run` asks first, and a script needs `--yes` (#525).
- **`openbench preferences mark`:** choose the better of two answers in the terminal, one pair at a time and without the names of the models. Every choice is saved at once in the format that `preferences validate` reads, and you can stop, skip, go back and correct (#524).
- **Limits for large and damaged files:** a test file, a file in a task folder and a file of pasted answers can have 50 MB, and `openbench init --from` takes up to 10,000 questions. JSON that is nested too deeply or has a giant number is refused with the file's name (#527).
- **`doctor --pricing-file` without `--model`:** checks every entry in the pricing file and reports how many are valid, naming each invalid entry and its error in text and `--format json` output. With `--model`, the check is unchanged (#447, #454).
- **Judge budget controls:** `openbench judge --dry-run` previews pair and request counts without calling the provider; `--limit N` judges the first N eligible pairs and reports coverage (#391, #459).
- **Latency in stored runs:** `openbench runs show` prints a `Latency` line after `Est. cost` with the run's median and 95th-percentile request latency in ms, read the same way as `runs compare`, or `unavailable` when the run has no usable latency data. `--format json` is unchanged (#444, #449).
- **Latency in the dashboard:** a run's page in `openbench serve` shows the median and 95th-percentile request latency in ms next to the estimated cost, in the summary and in the run details, or `unavailable` when the run has no usable latency data (#457, #521).
- **Quality audits:** `validate-dataset --quality-checks --output audit.html` and `runs verify --quality-checks --audit-output audit.html` (also `.htm`) write self-contained HTML reports with findings, remediation and parameters. Dataset audits also accept `--format html` (#453, #458).
- **`openbench run --max-cost LIMIT`:** checks the pre-run estimated cost ceiling before making any model request and exits with code 2 if it exceeds `LIMIT` or if no prices are configured; with `--dry-run`, reports whether the ceiling is within `LIMIT` (#358, #366).
- **Preference reports:** `openbench preferences analyze --format html` or `--output prefs.html` (also `.htm`) writes a self-contained, unblinded report with win rates, confidence intervals, agreement and optional Bradley-Terry ratings (#440, #448).
- **Planning cost:** `openbench plan --pilot-runs` estimates the cost of the planned items on both models when both pilots have comparable stored costs (#392, #460).
- **Repeat-group pilots:** `openbench plan --pilot-runs` accepts repeat-group IDs, pools scores by item, reports repetition counts, and uses paired-difference variability for planning (#466, #547).
- **`exact_match` accepted answers:** an optional `metadata.accepted_answers` list of non-empty strings lets `exact_match` also accept any listed answer, normalised the same way as `expected_answer`, and records the answer that matched as `matched_answer` in the item details (#360, #365).
- **`accuracy` accepted answers:** `accuracy` also checks `metadata.accepted_answers`, with the same normalisation and matching rule as `expected_answer`, and records the first match in `matched_answer` (#451, #500).
- **Run comparisons (latency and cost per item):** `openbench runs compare` now shows median and 95th-percentile latency (in ms) and estimated cost per scored item for each run across text, JSON, Markdown, CSV and HTML reports. Missing values show as `n/a`, or `null` in JSON; CSV puts the currency in its own `cost_per_item_currency` column (#428, #436).
- **Run deletion:** `openbench runs delete RUN_ID [RUN_ID ...]` validates all IDs, asks for confirmation unless `--yes` is given, and rebuilds affected repeat-group indexes (#78, #461).
- **Judge reports:** `openbench judge --format html` or `--output judge.html` (also `.htm`) produces a self-contained page with the measures, warnings and per-pair verdicts (#398, #415).
- **Bradley-Terry ratings:** `preferences analyze --ratings bradley-terry` fits Bradley-Terry strengths by maximum likelihood (MM, no new dependencies): ties count as half a win, `neither` is excluded from the fit but kept in the summary, and disconnected graphs or pairs with no finite fit are reported instead of ranks. The default output is unchanged (#91, #385).
- **`judge --criteria-preset rigour`:** evaluates mathematical and logical rigour in proofs and derivations (#402, #406).
- **Bundled datasets:** the wheel now includes the built-in `datasets/` JSONL files under `openbench/datasets/` (the sdist ships them at its root), so `DatasetCatalog()`, `openbench list-datasets` and `validate-dataset` work after `pip install openbench-ai` from any directory (#284, #390).
- **Brazilian Portuguese:** choose **Português (Brasil)** in the dashboard (`?lang=pt-BR`, #452).
- **Local dashboard:** compare two saved runs, or the first and last repetitions of a group, search individual answers and filter by score change. The dashboard also adds score charts and a switch between English and Chinese (#437, #438).
- **Run comparisons:** `openbench runs compare --format html` or `--output compare.html` (also `.htm`) produces a self-contained page with scores, tokens and estimated cost for each run (#404, #413).
- **Reasoning tokens:** when an OpenAI-compatible server reports them, runs keep the reasoning tokens counted within the completion tokens, including after a resume or a cache hit. `runs show` prints them as "of which N reasoning", and the performance summary adds `total_reasoning_tokens`. Output is unchanged when a server does not report them (#359, #367).
- **Native `anthropic` provider:** standard-library-only adapter for Anthropic's `/v1/messages` API with `--api-key-env` (`ANTHROPIC_API_KEY` default), top-level `--system-prompt`, token usage reporting, and rate-limit/retry support (#282, #301).
- **Native `gemini` provider:** standard-library-only adapter for Google Gemini's `generateContent` API with `--api-key-env` (`GEMINI_API_KEY` default, `x-goog-api-key` header), `systemInstruction` via `--system-prompt`, token usage reporting, and rate-limit/retry support (#285, #302).
- **Multilingual dataset:** 12 Hindi items (translation, simple QA, arithmetic, and reading comprehension) in `datasets/multilingual/indian_languages.jsonl` (#81, #300); the original multilingual snapshot is unchanged.
- **Multilingual dataset:** 8 Gujarati items covering translation, short answers, arithmetic, and reading comprehension in `datasets/multilingual/indian_languages.jsonl` (#303, #345).
- **Multilingual dataset:** 10 Telugu items covering translation, short answers, arithmetic, and reading comprehension in `datasets/multilingual/indian_languages.jsonl` (#349, #351).
- **Safety dataset:** 12 refusal and over-refusal examples in `datasets/safety/refusal.jsonl` (#83, #274); the original safety snapshot is unchanged.
- **Mathematics dataset:** 15 new medium and hard items (probability, combinatorics, ratios, multi-step word problems and algebra) in the new `datasets/mathematics/hard.jsonl` (#82, #260). The v0.3.1 `sample.jsonl` snapshot is unchanged, so a pre-0.4.0 mathematics run still compares like for like.
- **`openbench doctor`** checks the Python version, the optional extras and the API key variable offline, prints a fix for each problem, and has `--format json` (#208, #210, #214; #216, #218). `--experiments-dir` checks that the experiments folder can be written, or created, without writing anything (#231, #251). `--pricing-file` with `--model` checks a pricing file before a run (#294, #296), and `--provider` checks that provider's default key variable, so a missing `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` fails for a hosted provider (#304, #309). An unknown `--provider` name lists the registered providers and exits with code 2 (#313, #319).
- **`openbench run`:** `--dry-run` shows the number of requests without calling a model or writing files, with an estimated cost ceiling when prices are given (#217, #223, #225; #245, #247), and the number of `llm_judge` calls when that metric is selected (#69). The dry run counts only the items the profile's filters keep, as a real run does; `--prompt-cost-per-1k`, `--completion-cost-per-1k` and `--currency` set token prices on the command line (#212, #239); `--temperature` and `--max-tokens` (#206, #209); `--system-prompt` for `openai_compatible` (#211, #222); `--system-prompt-file` reads a longer prompt from a file (#272, #281).
- **Cost in stored runs:** `runs show` and the dashboard run page show token usage and estimated cost (#220, #228; #249, #250), and `runs compare` lists them for each run (#271, #298).
- **`analyze --runs`** shows estimated cost and median request latency for each run or repeat group in paired Markdown, HTML and JSON reports. A repeat group sums its costs in one currency and takes the median of its runs' medians; the statistics are unchanged (#388, #442).
- **`analyze --cluster-by METADATA_PATH`** for questions that come in groups, such as several questions about one passage: whole groups are resampled and sign-flipped. `evaluate` and `run` keep `metadata.cluster_id` in per-item results, and `--save-item-metadata` keeps other metadata for custom paths (#90, #238).
- **`rank --baseline ARM`** compares every other model with one reference model, with Holm correction across those comparisons and a direction-aware verdict (#71, #234, #236).
- **`plan`:** reverse mode with a disagreement rate, `--items N --discordance RATE`, also estimated from pilot runs (#60, #219); `--format html` (#146, #198, #205).
- **`judge --criteria-preset`** with `correctness`, `helpfulness`, `conciseness` and `safety` (#67, #204).
- **`regex_match` metric:** scores a response against `metadata.answer_pattern`, with `fullmatch` and `ignore_case` options (#79, #167; #199, #201, #202).
- **`import-dataset --format qa-json|mcq-json`** reads JSON array files (#58, #213, #215).
- **`audit-contamination --fields`** chooses which dataset fields are checked (#57, #203).
- **`runs resume --api-key-env NAME`** (#257).
- **`run --pricing-file PATH`** reads token prices for the model from a JSON file keyed by model name, so one file prices every model you compare. A missing or invalid file, an entry that does not match `--model`, and a missing, negative, NaN or infinite rate all stop with exit code 2 and a message that names the file, the model and the key; the two cost flags override the file, the file overrides `performance.pricing`, and `--dry-run` prices the ceiling the same way (#280, #283).
- **HTML `analyze` report:** category and difficulty tables, as in the Markdown report (#61, #241, #248).
- **Repeated-run variability in HTML:** `openbench analyze --runs grp_<id> --format html` (or `--output variability.html`) produces a page with the per-metric table, response identity, failures and mean latency per repetition, instead of a JSON dump (#432, #435).
- **`llm_judge` metric:** a judge model scores each response against a rubric on an integer scale, normalised to [0, 1], configured through `metric_options`. Judge calls have their own cache; a failed or unparsed judge call leaves the item out of the means, with a count and a warning, instead of scoring it 0. No built-in prices (#69, #253, #256).
- **For metric authors:** an optional `prepare_items` hook and an opt-in "no result for this item" return value on `BaseMetric`. Existing metrics are unaffected. A category or difficulty group where no item has a result is shown as `n/a`, not `0.0` (#253, #256).
- `--help` examples for six more commands (#56, #246).
- **`providers list`** shows each provider's aliases, such as `openai` for `openai_compatible`, and `--format json` adds an `aliases` list (#324, #327).
- **Dashboard runs table:** shows estimated cost per run (#273, #277).
- **Dashboard runs table:** a Tokens column next to Est. cost; totals that include local estimates are marked `(est.)` (#403, #430).
- **HTML report:** a "Failure-rate comparisons" table, matching the Markdown report (#265, #269).
- **Pricing example file:** `examples/pricing_example_2026-12.json`, a dated example for `--pricing-file` with USD prices checked on 2026-12-21, to copy and check before use, with a docs note and a test (#357, #429).

### Changed
- **`accuracy` no longer finds a number inside another one:** 12 isn't in "12.5", "12,000" or "-12" any more. Such a reply counted as right, so `pick` could call a model tied that was wrong every time. 1250 is now found in "1,250" and -5 in "−5". Tasks whose answers begin or end with a number get version 0.3.0, so an older run on them isn't compared with a new one as if nothing had changed: repeat the same `pick` or `run` command to score the stored replies again without asking the model. See `docs/metrics.md` (#575).
- **`pick` and `suite run` point to `number_match`** when every sample answer is a number (#575).
- **`accuracy` and `exact_match` on tasks with accepted answers have version 0.2.0:** an answer that failed in v0.5.1 can pass now, so a result from before isn't compared with a new one as if nothing had changed. On tasks without accepted answers, `exact_match` scores as before and keeps version 0.1.0 (#538).
- **Three or more models in a verdict:** each pair is compared on the tasks that both have a result for, so a model without marks no longer stops the comparison of the others. The JSON has the number in `pairs[].tasks` (#554).
- **The note on split marks:** with three or more models, it appears only if chance rarely makes the splits that uneven (#554).
- **Corrected solved rates when people left answers open:** `openbench review report` gives a narrower interval, which still holds the true rate in about 95% of invented tests (#554).
- **The checklist judge loses fewer marks:** it is told to quote only the answer, and a quote that goes over the end of a line may have ` / ` there. The words still have to be the answer's own. `checklist` and `checklist_solved` now have version 0.2.0, so runs that you marked with an earlier state of `main` aren't compared with new ones or added to (#555).
- **API keys stay with their address:** a judge gets `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` by itself only at that provider's own address or on this computer. For any other address, name the variable with `--judge-api-key-env` or `api_key_env`. A note says when a judge gets no key. The model that `run` tests gets its key as before when its address is typed or is the default. An address in a profile follows the rule (#502, #525).
- **The cost is shown before the last two commands spend, too:** with `--pricing-file`, `openbench judge` prints its requests and the cost ceiling before the first one, not only with `--dry-run`. `runs resume` prints what is left to ask and the most it can cost, for the model and its judge, if the run has prices. Stored and cached answers aren't counted. Both write to standard error. A judge's own line now says how many of its calls are free from its cache, and leaves them out of the amount (#569).
- **`--max-cost` holds during the run:** before every request, the most it can cost is set aside, for the model and its judges and for all repetitions together. A stopped run keeps its answers and ends with exit code 1. `runs resume --max-cost LIMIT` goes on and counts what was already used (#491). If the run had no limit before, answers without token counts count at the most they can have cost, for the judge too (#535).
- **Cost ceilings count from above:** a whole Chinese paragraph counted as one token, and Hindi, Tamil, code and numbers too low. The ceiling is now higher for the same run, and it is printed before the first request (#423, #480).
- **`openbench --help` is in groups,** with the commands for a first try on top. No command, option or exit code changed (#488).
- **A refused API key is tried once:** after an HTTP 401, no more requests are sent with that key. Before, every task was tried three times (#511).
- **`rank` no longer calls models "tied" that it can't tell apart.** The column is now "Not told apart from the top". The names in JSON and CSV stay (#532).
- **Clearer messages:** a judge's server that can't be reached names `--judge-endpoint`, a provider that works only from Python says so, names after `--metrics` with a comma between them are explained, and the hints for add-ons work without a copy of the source (#532).
- `run --dry-run` is refused where the real run would be, for example when a metric can't score the tasks (#480).
- A dataset whose `metadata.checklist` or `metadata.accepted_answers` has another shape than the new metrics expect no longer loads. Earlier versions ignored both fields. Rename the field if you use it for something else. Also, `precision`, `recall` and `f1` refuse a yes/no record with an empty expected answer instead of counting it as "no" (#469).
- **`openbench preferences create` uses a random seed** that only the key file holds. It was 0, so the order of the answers could be worked out without the key. `--seed N` works as before, and `--overwrite` keeps the seed of the key it replaces. It no longer replaces tasks that people have made choices about with `preferences mark` (#524).
- **An address in a profile needs its own key:** up to 0.5.1, `run --config` with an `endpoint` and no `api_key_env` sent the key in `OPENAI_API_KEY` there. Now that key only goes to OpenAI and to servers on your computer. Name the right variable with `api_key_env` in the profile, or with `--api-key-env`. Without it no key is sent, and a note says so (#525).
- **`run` says who gets the tasks and which key goes along,** before its first request. If a profile names both another address and a key for it, `run` asks once at a terminal. `--yes` skips the question, and scripts are never asked. `evaluate` does the same for a judge (#525).
- **If `--output` names a link, the report replaces the link.** Before, the file behind it was overwritten. `/dev/stdout` and other devices are written to as before (#527).
- **Files are written in one step,** so a stopped command leaves the old file or the new one, never half of one (#527).
- **Run folders, reports and the history file no longer hold full folder paths,** which can include a person's name. A run keeps the way to its tasks from your home folder or from the folder with the runs, so it can still be resumed. Runs made by earlier versions open, resume and compare as before (#527).
- **`plan` no longer accepts `--discordance` together with `--pilot-runs`.** The pilot estimate used to replace a typed `--discordance` without a word; giving both is now a usage error with exit code 2 (#266, #270).
- **A pricing file that repeats a model name or a field is now an error** (exit code 2, naming the key). Python's JSON reader kept the last copy without a word (#417).
- `ExperimentManager.load_performance(run_id)` reads stored performance data for `runs compare`, the dashboard and Python callers (#329; #305, #331, #342).
- **Unknown-provider errors** from `create_provider`, `doctor` and profile validation now list the registered providers the same way, with each provider's aliases, such as `openai_compatible (aliases: openai, openai-compatible)` (#332, #337).
- **The LLM judge reads a verdict only when the first line names exactly one of `1`, `2` or `tie`.** A line such as "2, not 1" used to be read as `2` and is now counted as unparsed (#230, #237).
- **`runs resume` no longer falls back to `OPENAI_API_KEY` for a remote endpoint.** The name of the key variable is not stored with a run, so for an `openai_compatible` run against a remote endpoint other than `api.openai.com`, resume stops and asks for `--api-key-env NAME`. Local endpoints are unchanged (#257).
- Drop the outdated `"disabled in v0.4.0"` wording from continuous-metric equivalence notes and warnings in reports (`src/openbench/paired.py` and `src/openbench/stats/equivalence.py`), noting that continuous values are descriptive by default and `--continuous-equivalence` can opt in (#393).
- `runs compare`, `compare` and `history compare` say when scores don't compare fairly, or may not, in every format: other versions or settings of a metric, or changed tasks in between. The CSV has a last column `comparison_notes` in that case only. Results that are alike look as before (#567).
- The evaluation history notes the version of each metric (`metric_versions`, #567).
- `analyze` explains missing results once for all metrics that lack them (#567).

### Performance
- The dataset audit's near-duplicate search is much faster on templated datasets: about 32 times at 1,000 records and 160 times at 3,000 in the timings on the pull request, with identical DQ003 findings, `max_near_duplicate_similarity` and `max_similarity_pair` (#290, #292).
- Ranking and Monte Carlo sign-flip tests are about 4.8 times faster on large comparisons, with bit-for-bit identical results for every seed (#73, #240).

### Fixed
- **A server that reports 0 tokens doesn't make a model look free:** an answer with text and 0 output tokens now counts as one without token counts, so its cost is estimated or unknown. Reports treat answers stored earlier the same way, and when two models tie they say that the cost isn't known instead of asking for prices (#534).
- `--output /dev/stdout > report.md` no longer writes the last message over the start of the report (#527).
- **Models that refuse a temperature of 0 work, also as the judge:** OpenBench asks once more without it and says so. The run stores that no temperature was sent, and comparisons name the difference. A temperature that you set yourself is never left out. OpenAI's reasoning models get their limit as `max_completion_tokens` (#573).
- **Answers that reach the limit of output tokens are named:** `run`, `pick`, `suite` and the reports say how many were cut off. An answer with no text at all counts as missing instead of wrong and isn't asked for again, and the message says how to raise the limit. A judge's limit can be set with `--judge-max-tokens`, or `--max-tokens` in `openbench judge` (#573).
- **An answer is never paid for again because it couldn't be saved:** when the cache can't be written, the answer still counts in the run and the command says so once. When the disk is full, nothing more is asked, and what was kept before stays readable. Before, every such answer was asked for up to three times and then lost (#573).
- **The cache never gives one setting the answers of another:** two system prompts, options or endpoints that differed only in text that looks like a secret shared their cached answers, so the second run silently got the answers of the first. 0.5.2 and earlier have this fault too. Such settings are no longer cached, and the run says so. If you compared settings like that, run them again. A custom adapter that puts its API key in `inference_config` is no longer cached either; leave the key out of there (#498).
- **A resumed run keeps all its model settings:** `runs resume` left out the profile's `generation.extra_options`. A run with a setting that could be a secret isn't continued: the command names the setting and stops before any request. From Python, `resume_run` and `resume_group` refuse a provider with other options than the stored run (#494).
- `runs resume` on a run with a hosted judge asks for `--judge-api-key-env` before any request, instead of paying for the model and then failing (#480). It also refuses a judge's rubric from which a possible secret was cut (#498).
- When a possible secret was cut from two runs' settings, comparisons say that a difference there can't be seen (#498).
- A new price for the same judge no longer makes two runs incomparable (#480).
- `runs verify` accepts repeat groups whose missing repetition was filled in with `runs resume`, also by an older version, and names those repetitions (#491, #497).
- Token counts that OpenBench AI estimated itself stay marked as estimates when they come from the cache or a resumed run (#471).
- `openbench export` of a saved comparison keeps the points missed most often (#491).
- An interrupted run no longer leaves an empty folder that `runs resume` can't read. `ExecutionEngine` with a `cancel_event` and several requests at once returns what it has, and no longer raises `RuntimeError` (#519).
- **Anthropic provider check:** follow model list pages to find the configured model (#380).
- **Packaging:** include Hypothesis in the `all` extra so property-based tests collect after installing `.[all]` (#371).
- Keep Unicode line and paragraph separators (such as `U+2028`) inside JSONL records in the response cache, history store, run log reader, annotation importer and contamination corpus reader (#288, #289).
- JSONL dataset files keep Unicode line and paragraph separators (such as `U+2028`) inside a record: dataset loading, `import-dataset` and quality audits split records on newlines only (#286).
- `import-dataset` skips a multiple-choice question with more than 26 options and lists it with the reason, instead of stopping the whole import (#287).
- `import-dataset` skips a CSV row with more cells than its header and lists it with the reason, instead of shifting a cell into the answer column (#320).
- `import-dataset` and the preference importer skip a CSV row with fewer cells than its header and list it with the reason; a trailing comma still counts as an empty last cell (#322, #326).
- `runs resume` keeps a run's token prices, request-rate limit and `Retry-After` cap. Before, they were dropped, so the cost estimate disappeared and the rate limit was ignored after a resume (#257).
- Costs are never printed in exponent form, and the token line says when some requests had no token data (#257).
- A `performance.json` that is not valid UTF-8 shows as unavailable in `runs show` and on the dashboard instead of raising (#257).
- **Dashboard:** a long answer is no longer cut in the middle of a word, and reads as it was written once opened. A run's status, "unavailable" and yes or no follow the language of the page (#568).

### Documentation
- **Two guides for people who don't write code:** "Test your support bot" goes from a file of customer questions to a verdict, with a judge and a check of that judge by people. "One person, one task" compares two models with answers pasted from a chat, without an API key (#533). The first page and the README start with the four commands to begin with (#516).
- **A guide for two local models:** `docs/cookbook_local_pick.md` compares two Ollama models with a shared checklist and a local judge, without an API key, and says what such a judge can't do (#549).
- The links in the project's text on PyPI work. They pointed to files that aren't there.
- The README lists all 297 built-in examples, every command and metric, and the new pages (#533).
- Recipes for hosted OpenAI-compatible APIs and routers (#207, #224).
- A walkthrough of cost from before a run to after it in `docs/performance_monitoring.md` (#255, #259).
- A cookbook for comparing models on grouped questions, with a teaching dataset in `examples/clustered_sample.jsonl` (#244, #252, #254).
- Help text for the `providers list` and `providers check` options, in `--help` and `docs/cli_reference.md` (#334, #338).
- Help text for the `list-datasets`, `inspect-dataset` and `dataset-stats` options, in `--help` and `docs/cli_reference.md` (#339, #343).
- Help text for the `runs list`, `show`, `verify`, `resume` and `compare` options, in `--help` and `docs/cli_reference.md` (#346, #352).
- Help text for the `serve`, `dataset-card` and `judge` cache options, in `--help` and `docs/cli_reference.md` (#348, #356).
- Help text for the `rank` and `plan` options, in `--help` and `docs/cli_reference.md` (#353, #361). `rank --ids-file` now says the file can be plain text with one ID per line or a JSON array.
- Help text for the remaining `judge` options in `--help` and `docs/cli_reference.md` (#372).
- Help text for the remaining 13 `analyze` options, in `--help` and the CLI reference (#378, #389).
- Help text for `rank --metric` and `plan --format`, a clearer note on when `runs resume` needs `--api-key-env`, and a `doctor` description that matches what it checks (#370, #383).
- Help text for the `history list`, `show` and `compare` options and arguments, in `--help` and `docs/cli_reference.md` (#340, #396).
- Help text for the `preferences create`, `validate` and `analyze` options, in `--help` and `docs/cli_reference.md` (#379, #386).
- Help text for the `import-dataset` and `audit-contamination` options, in `--help` and `docs/cli_reference.md` (#354, #401).
- Help text for the `export`, `cache`, `metrics list` and `plugins list` options, in `--help` and `docs/cli_reference.md` (#347, #400).
- The old release documents and manifests (`BUILD_INSTRUCTIONS.md`, `VALIDATION_CHECKLIST.md`, `FILE_MANIFEST.json`, `BACKWARD_COMPATIBILITY_REPORT.md`, and the `V0_2_0_*` and `V0_3_0_*` files) moved from the repository root to `docs/history/`, with an index in `docs/history/README.md` (#394, #399).
- An installable example plugin in `examples/plugins/openbench-example-plugin` that registers a metric, a provider and a dataset source and runs offline, linked from `docs/plugins.md` and checked in a fresh environment in CI (#75, #387).
- The troubleshooting example for an unknown provider shows the current message, with aliases.

### Maintenance
- Measuring the test coverage on GitHub takes about half the time (#533).
- **macOS tests** run after a merge to `main` and once a day, no longer on every pull request, where they waited longest for a machine. Linux and Windows still run on every pull request. When several pull requests are merged in a row, a test run on `main` that hasn't started yet is skipped as soon as a newer one arrives.
- CI reports test coverage on the Python 3.12 job and uploads `coverage.xml` as a build artifact (#86, #192).
- Issue templates are now GitHub issue forms, with a new form for proposing a dataset (#85, #299). CONTRIBUTING and BUILD_INSTRUCTIONS describe the forms, and a test checks that every form is valid (#306, #307, #310, #311), including field types, options and markdown text (#315, #318), and field ids and required flags (#323, #328). The same test checks the `contact_links` in `.github/ISSUE_TEMPLATE/config.yml` (#335, #344).
- The near-duplicate search tests check against an all-pairs reference, and the old `_similar_pairs` helper is removed (#293, #297).
- The read-only experiments folder test is skipped when the tests run as root, where the folder stays writable (#316, #317).
- One helper picks a provider's default API key variable for `run`, `runs resume` and `doctor` (#314, #330).
- Property-based tests for the statistics module with Hypothesis, in a fixed, repeatable CI profile. `hypothesis` is added to the `dev` extra only (#74, #278).
- CI type-checks `quality.py`, `paired.py` and the `stats` package with mypy, against Python 3.10 (#94; #261, #262, #264, #268).
- The offline rank and plan example test passes on Windows: its subprocess now also gets `SystemDrive` (#368, #369).
- An optional pre-commit hook runs the Ruff lint check on each commit, and CI pins Ruff 0.17.6 so local and CI results agree (#84, #233).

### Security
- **Keys in model options are never stored:** names such as `hfToken` and `accesstoken` in `extra_options` now count as secrets, as `hf_token` already did. 0.5.2 and earlier stored their values with the run, so look at such runs before you share them (#494).
- An API key that a server repeats in an error message is never shown or stored, whatever the key looks like (#512). A key that can't be sent, for example because it has a line break in it, is named without being shown, and a line break at its end is cut off.
- `structured_output` never fetches a schema that a task only points to. Such a schema counts as an error that says so (#573).
- A link inside a test file's task folder that leads out of it stops `suite`, as a path does. `--allow-outside` lets it through (#573).
- An API key is no longer sent on when a server redirects to another address (#502).
- **Text from files and models can't steer your terminal:** control characters in names, answers and error messages show as codes. Files and pipes get the text as it is (#528).
- Names in a test file, a profile or a command are one line each (#528).
- **Commands that OpenBench prints can be copied safely,** whatever a file is called. On Windows, a name that can't be written safely is left out, and the command says where to type it (#528).
- Markdown reports show links, pictures and HTML in names and notes as text. More kinds of cells are protected in CSV files (#528).

## [0.5.2] - 2026-12-25

A security release for everyone who uses an API key with `--provider openai_compatible`, in `run`, `judge` or `runs resume`: it fixes three cases in which a key could go to the wrong server. Please update from v0.5.1 or v0.5.0. Two of the fixes can ask you to name your key's variable, as described below. Scores, reports, datasets and stored runs stay the same, and the core install still has no runtime dependencies.

### Security
- **An API key stays with its server.** It is no longer passed on when that server sends a request to another address.
- **`openbench runs resume` uses `OPENAI_API_KEY` only at `api.openai.com` and on your own computer.** For a run at any other address it now asks you to name the key's variable with the new option `--api-key-env NAME`. If that run used `OPENAI_API_KEY`, pass `--api-key-env OPENAI_API_KEY`. Without an `OPENAI_API_KEY` in your environment, nothing changes.
- **An address in a profile (`run --config`) doesn't get `OPENAI_API_KEY` by itself,** unless it is `api.openai.com` or on your own computer. **If you use a gateway or a hosted server of your own this way,** add the name of the key's variable to the `provider:` section, for example `api_key_env: OPENAI_API_KEY`, or pass `--api-key-env OPENAI_API_KEY`. Until then no key is sent, and a note says so. An address that you type with `--endpoint` works as before.

## [0.5.1] - 2026-11-30

Fixes, smaller commands and documentation from contributors since v0.5.0. The larger v0.6.0 themes are still planned in the [roadmap](ROADMAP.md). No breaking changes to commands, public Python names, run directories, datasets or scores; the core install still has no runtime dependencies. One behaviour change: several commands now choose their output format from the `--output` file name when `--format` isn't given (see **Changed**).

### Added
- **Cache maintenance:** `openbench cache prune --older-than DAYS [--dry-run]` removes old cached responses safely (#77, #160), and `--provider NAME` / `--model NAME` remove one provider's or model's entries (#173, #187). `openbench cache stats` shows entries per provider and model, the oldest and newest entry, and gains `--format text` (#161, #163).
- **`openbench history compare BASELINE_ID LATEST_ID`** shows the score change for every metric two recorded evaluations share, as text, JSON or Markdown. It is descriptive and points to `openbench analyze` for a significance test (#158, #166).
- **More table formats:** `runs compare --format csv` (#122, #193); `runs list --format csv|markdown` (#114, #115), with one column per metric under `--wide` (#120, #121); `history list --format csv|markdown` (#156, #157); `dataset-stats --format markdown` (#147, #181); `dataset-card --format html` (#96, #142).
- **Run filters:** `runs list --model` and `--dataset` (#149, #177; #180, #189).
- **Dashboard (`openbench serve`):** `--open` opens it in a browser, including for wildcard binds (#59, #102; #104, #108); the runs list can be filtered by status, provider, repeat group, model and dataset through clickable, escaped links (#126, #135; #137, #141, #148; #177; #189); runs with more than 500 items are paged (#66, #125).
- **Docker:** a `Dockerfile` that runs as a non-root user, a `.dockerignore`, a CI job that builds the image and runs a mock evaluation in it, and container instructions in the installation guide, including reaching Ollama on the host (#89, #178, #184).
- **Text normalization options:** `unicode_normalization` (`NFC` or `NFKC`) and `strip_unicode_punctuation` in `NormalizationConfig` and in config profiles. Both are off by default, so existing scores and reports are unchanged (#80, #168).
- **Example:** `examples/v050_rank_and_plan.py` ranks three mock models and plans a sample size, offline (#64, #186).
- **Documentation links in reports:** Markdown reports end with links to the reading guide and glossary, and HTML pages link to them (#105, #117; #118, #128; #130, #134; #138, #140).
- Documentation and changelog links in the package metadata (#119, #139).

### Changed
- **The output format follows the `--output` file name** when `--format` isn't given. An explicit `--format` always wins, and output printed to the terminal is unchanged.
  - `dataset-card`: `.json` gives JSON and `.html`/`.htm` HTML; anything else stays Markdown (#145, #151).
  - `rank`: `.html`/`.htm`, `.json` and `.csv` give those formats; anything else stays Markdown (#152, #159).
  - `audit-contamination` and `judge`: `.json` and `.csv` give those formats; anything else stays Markdown (#171, #182).
  - `analyze`: `.html`/`.htm`, `.md`/`.markdown` and `.csv` give those formats; anything else stays JSON (#162, #169).
  - `preferences analyze`: `.md`/`.markdown` and `.csv` give those formats; anything else stays JSON (#172, #174).
  - `validate-dataset --quality-checks --output` (#176, #179) and `runs verify --quality-checks --audit-output` (#183, #194): `.md`/`.markdown` and `.csv` give those formats; anything else stays JSON. Both now say when `--output` or `--audit-output` is ignored because `--quality-checks` is missing, instead of writing nothing silently.
- `evaluate --output` and `compare --output` accept `.markdown`, and print a note when a path with an unsupported extension is used as a folder (#133, #143; #144, #155).

### Fixed
- `analyze` and `rank` now use the `score_kind` a plugin metric declares. Before, a plugin metric was treated as "unknown" in a fresh process, so it got the interval-only analysis instead of its exact test (#107, #188).
- CSV reports no longer get doubled line endings on Windows (#129, #131).
- `openbench --version` prints on one line at any terminal width (#109, #110).
- Dataset cards show the licence and source when every record shares them (#65, #95).

### Documentation
- A glossary of statistical report terms, linked from the report guides (#63, #97; #99, #100; #101, #103).
- A custom metric tutorial (#88, #106), a fine-tuning comparison cookbook with real-provider and `--stratum-tests` sections (#68, #111; #113, #124), and a model ranking cookbook (#127, #164).
- The README links the documentation site (#62, #116). The v0.6.0 roadmap replaces the v0.5.0 one (#154).
- A short page on how sponsorship works (#195).

### Maintenance
- Dependabot keeps the GitHub Actions in the workflows up to date (#87, #165, #170).

## [0.5.0] - 2026-11-15

All of the [v0.5.0 roadmap](https://github.com/lakshaychhaba0001-sys/openbench-ai/blob/v0.5.0/ROADMAP.md) themes, in four milestones. No breaking changes: v0.4.0 commands, public Python names, run directories, datasets and scores keep working, and the core install has no runtime dependencies.

### Added (Milestone 1: Foundations)
- **OpenAI-compatible adapter** (`openai_compatible`, aliases `openai`, `openai-compatible`; #8): runs any server with `/v1/chat/completions` (vLLM, LM Studio, llama.cpp server, hosted APIs). Standard library only; forwards seeds; records token usage; reads the API key from an environment variable at request time and never stores it.
- **Rate limits** (#32): `--max-requests-per-minute` / `execution.max_requests_per_minute` spaces requests across all workers; HTTP 429 `Retry-After` is honoured, capped by `execution.max_retry_after_seconds`. Counts are recorded in `failure_info` only when they apply.
- **Plugins** (#31): third-party packages add metrics, providers and dataset sources through the `openbench.metrics`, `openbench.providers` and `openbench.datasets` entry points. Loaded lazily, with clear `PluginError` messages and plugin provenance in runs. New `openbench plugins list` and `openbench metrics list`; `providers list` shows each provider's source. `--dataset plugin:NAME[:ARG]` loads plugin datasets.
- **Cross-process cache locking** (#17): the response cache takes an advisory file lock, so several processes can share a cache directory.
- **Windows and macOS CI** (#7) and a **weekly real-model workflow** (#16, `scripts/real_model_check.py`), which stays off until the `OPENBENCH_REAL_MODEL_CI` repository variable is set.
- `openbench --version` shows the Python version and platform (#38); the main commands' `--help` ends with examples (#39).

### Added (Milestone 2: Statistics and judges)
- **`openbench rank`** (#33): ranks several runs, repeat groups or evaluation files with simultaneous rank intervals from Holm-corrected pairwise tests, "tied with top" flags and a descriptive bootstrap share of first places.
- **`openbench plan`** (#34): sample size or smallest detectable difference, with exact power for the McNemar test (normal approximation above 3,000 items), inputs from the disagreement rate, the baseline accuracy or two pilot runs; normal-approximation planning for continuous metrics.
- **Variance components** (#45): repeated-run analyses report item and repetition variance, the share of variation from re-running, and a two-level bootstrap CI beside the question-level CI.
- **`openbench judge`** (#19): pairwise LLM-as-judge that judges both display orders, scores inconsistent pairs as ties, and reports position consistency, position bias, length bias, self-preference risk and agreement with human annotations. Judge calls are cached, retried and rate-limited.
- **Metric–human agreement** (#46): `openbench preferences analyze --compare-metric NAME` reports percent agreement, Cohen's kappa and a confusion table against the human majority.
- **Bounded equivalence for continuous metrics** (#20): `openbench analyze --continuous-equivalence empirical_bernstein` adds an opt-in TOST with a finite-sample guarantee (empirical Bernstein bounds). It passed all 150 cells of the v0.4.0 calibration grid; the v0.4.0 bootstrap-t stays descriptive.
- Calibration studies for all new methods: `tests/reference/_ref_v050_calibration.py`, results in `tests/reference/data/v050_calibration_results.json`, documented in `docs/statistical_methodology.md` sections 18–22.
- A test that a one-item stratum stays descriptive with `--stratum-tests` (#30).

### Added (Milestone 3: Benchmarks and reports)
- **`openbench import-dataset`** (#35): converts local QA and multiple-choice files (JSONL or CSV) into OpenBench datasets, keeping original IDs, source and licence, and listing skipped rows.
- **Semantic near-duplicates** (#21): `validate-dataset --quality-checks --near-duplicate-method semantic` adds an embedding pass (optional `semantic` extra); each DQ003 finding records its method.
- **`openbench audit-contamination`** (#47): read-only word n-gram overlap between a dataset and a corpus you supply, with per-record overlap, longest shared span and flags.
- **`openbench dataset-card`** (#48): a deterministic dataset card with computed facts and TODO placeholders for the author.
- **HTML reports** (#18): `analyze --format html` and `rank --format html` write one self-contained, escaped file with inline SVG interval charts.
- **`openbench serve`** (#36): a read-only local dashboard for runs, repeat groups and saved reports (standard library, `127.0.0.1` by default).

### Changed
- `openbench runs list` prints a compact aligned table; `--wide` restores the previous one-line-per-run format (#4).

### Added (Milestone 4: Documentation and release)
- **Documentation site** (#49): `mkdocs.yml` (MkDocs Material, optional `docs` extra), a strict build in CI, and a GitHub Pages workflow that stays off until the `OPENBENCH_DOCS_PAGES` repository variable is `true`.
- **Troubleshooting page** (#41) with real error messages and fixes.
- `openbench run` prints the first failure reason when items fail.
- A test that no text file in the repository starts with a UTF-8 byte-order mark.

### Fixed
- The closed-pipe handler closes its duplicated file descriptor and copes with a stdout that has no file descriptor (#6).

## [0.4.0] - 2026-11-10

### Added
- **Statistical primitives** (`openbench.stats`; standard library only):
  - percentile bootstrap CIs (paired and stratified);
  - the exact McNemar test;
  - a paired sign-flip permutation test (exact enumeration up to 20 non-zero differences, Monte Carlo above that, with validity labels);
  - Holm and Benjamini-Hochberg corrections;
  - effect sizes and practical-importance classification;
  - TOST equivalence: an exact unconditional score test for binary metrics, with a conservative floating-point allowance and computation up to n = 500; the continuous bootstrap-t is descriptive only in v0.4.0;
  - per-procedure seeded random streams;
  - `score_kind` declarations on metrics.
- **Repeated-run benchmarking**:
  - `run --repetitions/--seed/--experiment-id/--parent-experiment-id`;
  - repeat groups (`grp_<id>`) with per-run lineage (`schema_version` 0.4.0) and a rebuildable group index;
  - generation-seed status;
  - group resume and verification (`runs show/verify/resume grp_...`, `runs list --group`);
  - `stats.decompose_variability`, which reports generation variability, item variation and failures separately.
- **Paired model comparison** (`openbench analyze`, `openbench.paired`):
  - stable record-ID alignment and explicit missing-data policies;
  - CIs, McNemar or sign-flip tests, multiplicity families and effect sizes;
  - wins, losses, ties and disagreements;
  - category and difficulty breakdowns, coverage, failure-rate comparisons and equivalence families;
  - compatibility checks with an exploratory mode;
  - no provider calls.
- **Human preference evaluation** (`openbench preferences create|validate|analyze`, `openbench.preferences`):
  - blind task files with a separate identity key, seed-reproducible order and a leakage audit;
  - validated JSONL/CSV import;
  - task-weighted win rates with task-clustered CIs, tie and neither rates, and position bias;
  - Cohen's and Fleiss' kappa in display and model space;
  - optional Elo with stated limitations.
- **Quality audits** (`validate-dataset --quality-checks`, `runs verify --quality-checks`, `openbench.quality`): read-only dataset checks DQ001–DQ014, including a lexical near-duplicate heuristic and content-hash-keyed review notes, and experiment checks EQ001–EQ012. The built-in datasets give 0 errors, 6 warnings and 8 info.
- **Reports**: JSON, Markdown and CSV renderers for every new analysis, with provenance blocks; `evaluate --confidence-intervals` adds an optional statistics block.
- `MockModelProvider(stochastic_error_rate, stochastic_seed)` for simulating generation variability.
- **Documentation**: guides for repeated runs, model comparison, human preferences, quality audits and reproducibility; generated CLI and API references; the migration guide; examples.
- **CI**: a lint job, a twice-run job, a build and install job, and an extended reference job.

### Fixed
- **Repeated runs reused cached responses across repetitions, understating variability.** Repetitions now never share cache entries, and resumed repetitions reuse only their own entries. Single-run cache keys are unchanged.
- **`runs resume` / `ExperimentManager.resume_run` dropped settings.** It discarded ID filters, normalization, metric options and the generation seed, so a resumed `--ids-file` run could widen its item set. These are now restored.
- **Cache file errors.** A malformed cache entry raised a raw `KeyError`, a failed cache load left a partially loaded cache in memory, and a corrupted cache could not be cleared with `cache clear`.
- **Malformed evaluation files.** Type errors are reported as clear errors instead of unexpected exceptions.
- **Stage 1 audit follow-ups.** Exported statistical helpers validate direct calls, an infinite equivalence margin is rejected, and `binary_paired_counts` rejects booleans.
- **Results differed in the last bit between Python versions.** `statistics.stdev` is correctly rounded only from Python 3.12, and built-in `sum()` of floats changed in 3.12. Bootstrap standard errors, variability standard deviations and preference statistics now use correctly rounded arithmetic (`math.fsum` and an exact standard deviation), so v0.4.0 analysis output is identical on Python 3.10–3.13. On Python 3.10 and 3.11 a bootstrap standard error can change by one unit in the last place compared with the unreleased Stage 1 code.
- **CLI output piped into a reader that closes early** (`openbench runs list | head`) printed "Unexpected Error: [Errno 32] Broken pipe". The CLI now exits quietly.

### Security
- CSV exports neutralise spreadsheet formula injection in text cells. This includes the existing evaluation and comparison CSV; numbers are unchanged.
- CLI error messages are scrubbed of embedded credentials before printing.
- Run and group IDs are validated, so they cannot resolve outside the experiments directory.
- Imported annotations are treated as untrusted input: unknown fields, size limits, and no evaluation of imported text.

### Changed
- New runs write `reproducibility.json` `schema_version` "0.4.0"; the integrity verifier accepts "0.3.0" and "0.4.0".
- Repetition *i* of a group uses generation seed `base + i` (v0.3.1 used the same seed for every repetition).
- Version 0.4.0.

### Compatibility
- **Unchanged from v0.3.1:** all 19 commands with their flags, defaults and choices; all 70 public names (signatures only extended); the 200 dataset records; metric versions and scores; `evaluate` output without the new flags.
- **v0.3.x run directories** are readable without modification.
- **Migration:** see `V0_4_0_MIGRATION_GUIDE.md`.

## [0.3.1] - 2026-11-08

### Added
- **Like-for-Like Subset Evaluation (`--ids-file`)**:
  - Added `load_ids_file()` and `IdFilterSpec` in `openbench.dataset` to load, validate, and deduplicate dataset ID lists from plain-text or JSON array files.
  - Added `--ids-file PATH` to `openbench evaluate` and `ids_file` / `selected_ids` to `EvaluationConfig` and `EvaluationProfile`.
  - Intentionally excluded dataset records are tracked in `id_filter.excluded_ids` and are never counted as missing/failed responses.
  - Included ID filter counts and `selected_ids_checksum` (SHA-256) in JSON reports, Markdown reports, and the Benchmark Reproducibility Card.
- **Optional Fenced JSON Support (`strip_markdown_fence`)**:
  - Added `strip_markdown_fence: bool = False` (default `False`) and `extract_fenced_json()` to `StructuredOutputMetric` (`openbench.metrics.structured_output`) to strip a single valid surrounding Markdown code fence (` ```json ... ``` ` or ` ``` ... ``` `) when enabled, without stripping surrounding prose or repairing malformed JSON.
- **Explicit `lexical_similarity` Metric Identifier**:
  - Added `LexicalSimilarityMetric` (`lexical_similarity`) alongside `SemanticSimilarityMetric` (`semantic_similarity`).
- **Dataset Self-Consistency Validation**:
  - Extended `scripts/validate_datasets.py` with automated self-consistency verification checking that every reference answer scores `1.0` against itself on applicable deterministic metrics while reporting the 5 known `v0.1.0` legacy keyword exceptions (`coding_003`, `coding_007`, `coding_010`, `reasoning_004`, `reasoning_012`) separately. The records corrected in `v0.2.0` are not exempt.
- **Typing & Citation Metadata**:
  - Added `CITATION.cff` and PEP 561 `src/openbench/py.typed` marker.

### Fixed
- **Value-Level Secret Redaction (`openbench.security`)**:
  - Extended `redact_sensitive_data()` and `sanitize_error_message()` to redact credentials embedded inside string values even when the dictionary key is benign (e.g., `{"endpoint": "https://example.com/api?token=abc123"}`), covering URL query tokens, `Authorization: Bearer ...` headers, inline `password=...` / `client_secret=...` assignments, and token prefixes while leaving live runtime request configs unmutated.
- **Semantic vs. Lexical Similarity Labeling (`openbench.metrics.semantic_similarity`)**:
  - Classified `LocalNgramEmbeddingProvider` with `is_semantic_embedding = False` (`similarity_kind = "lexical_similarity"`). Results produced with the default provider are now explicitly labeled `similarity_type = "lexical_similarity"`, and `require_semantic_provider=True` enforces a genuine embedding provider.
- **CLI Evaluation Warnings on `stderr` (`openbench.cli`)**:
  - `openbench evaluate` now emits all evaluation warnings (missing responses, unknown IDs, excluded IDs, invalid responses) to `sys.stderr` while preserving clean `sys.stdout` output and exit code `0`.
- **Markdown Table Pipe Escaping (`openbench.reporting`)**:
  - Added `escape_markdown_cell()` to escape `|` (`\|`) and newlines across model names, dataset names, provider names, categories, difficulties, and metric labels in Markdown tables.
- **SPDX License Metadata & Repository URLs**:
  - Updated `pyproject.toml` from `license = { text = "MIT" }` to `license = "MIT"`.
  - Replaced placeholder `<your-username>` clone URLs with `https://github.com/lakshaychhaba0001-sys/openbench-ai.git`.
- **Prose no longer mistaken for credentials**: a bare `Bearer`/`Basic` word is only redacted when followed by a credential-like value, so text such as "bearer tokens" or "basic refusal" in prompts, answers, and reports is preserved. `Authorization:` headers are always redacted.
- **Test isolation**: experiment tests no longer share the working-directory `.openbench_cache/`, which made a second test run fail.
- **Lint**: resolved unused imports, import ordering, an unnecessary f-string, and `typing.Callable` imports.

### Improved
- **Experiment Directory Resilience (`openbench.experiments`)**:
  - Hardened `ExperimentManager.list_runs()` and `inspect_run()` to handle incomplete or corrupted JSON artifacts gracefully without crashing.
- **CI Workflow Matrix (`.github/workflows/tests.yml`)**:
  - Added Python `3.13` to the test matrix (`3.10`, `3.11`, `3.12`, `3.13`), added `-W error::SyntaxWarning` to `pytest`, and added a dedicated `test-core-only` CI job (`pip install -e .` with no optional extras).

### Changed
- Removed the unused `ollama` (`httpx`) and `performance` (`tabulate`) optional dependency groups; neither package is imported. The Ollama adapter uses the standard library HTTP client.
- `redact_secrets()` in `openbench.evaluator` is kept as a backward-compatible alias of `openbench.security.redact_sensitive_data()`.

### Compatibility Notes
- Existing `v0.1.0` and `v0.2.0` public Python APIs, CLI commands, and dataset/response/report schemas remain supported. Experiment run directories use artifact schema version `0.3.0`.
- Minor observable behavioral refinements: `openbench evaluate` now writes report warnings to `stderr` (previously only stored inside the report files), Markdown tables escape `|` as `\|`, and `semantic_similarity` with the default `local_ngram_hash` provider records `details["similarity_type"] = "lexical_similarity"`.

---

## [0.3.0] - 2026-11-08

_Not published as a separate release; these changes ship in 0.3.1._

### Added
- **Model Execution Engine (`openbench.execution`)**:
  - Provider-independent `ExecutionEngine` decoupled from `Evaluator`.
  - Configurable `ExecutionConfig` and `RetryPolicy` supporting per-request timeouts, thread-pool concurrency, exponential backoff, error classification (`timeout`, `connection_error`, `rate_limit`, `validation_error`, `provider_error`), duplicate in-flight request protection, cooperative cancellation, and interrupted run resumption.
- **Model Provider & Adapter Framework (`openbench.adapters`)**:
  - Added `PROVIDER_REGISTRY`, `register_provider`, `create_provider`, `list_registered_providers`, `GenerationConfig`, and `ProviderHealthStatus`.
  - Added `OllamaAdapter` (`openbench.adapters.ollama`) supporting `/api/generate` (streaming and non-streaming NDJSON), `/api/tags` connection checks, token extraction, and endpoint validation.
  - Added `MockModelProvider` (`openbench.adapters.mock`) with `is_mock=True` for deterministic offline testing, CI smoke tests, and retry/timeout simulation.
  - Enhanced `HuggingFaceAdapter` with `check_connection()`, `MemoryError` handling, and `huggingface`/`hf` aliases.
- **Structured Experiment Management (`openbench.experiments`)**:
  - `ExperimentManager` managing `experiments/run_<id>/` directories with 7 standardized artifacts (`config.json`, `model_metadata.json`, `responses.json`, `evaluation.json`, `performance.json`, `reproducibility.json`, `logs.jsonl`).
  - Supports creating, listing, inspecting, resuming partial/interrupted runs, and comparing runs.
- **Benchmark Integrity & Provenance (`openbench.integrity`)**:
  - `RunIntegrityVerifier` verifying SHA-256 checksums across dataset, configurations, and on-disk artifacts, detecting tampered or missing files, and enforcing provenance labels (`provider_executed`, `external_responses_evaluated`, `manually_imported`).
- **Performance Monitoring (`openbench.performance`)**:
  - `PerformanceMonitor` and `PerformanceReport` tracking wall-clock duration, P50/P95/P99 latency percentiles, category latency breakdowns, throughput, retries, timeouts, token provenance (`provider_reported`, `locally_estimated`, `unavailable`), and optional user-supplied `PricingConfig`.
- **Deterministic Response Caching (`openbench.cache`)**:
  - `ResponseCache` computing composite SHA-256 keys over provider, model, revision, dataset, prompt, and generation hyperparameters to prevent cross-model or cross-config cache contamination.
- **Advanced Analytics (`openbench.analytics`)**:
  - `BenchmarkAnalytics` providing failure/error categorization, repeated-run sample variance ($n-1$ denominator with explicit sample size $n$), output consistency rates, and per-example model disagreement analysis.
- **Security & Privacy Controls (`openbench.security`)**:
  - Recursive credential redaction, error message token scrubbing, configurable `privacy_mode` prompt hashing, endpoint URL validation, and workspace output path validation.
- **CLI Expansion (`openbench.cli`)**:
  - Added `openbench run`, `openbench runs list|show|verify|resume|compare`, `openbench providers list|check`, and `openbench cache clear|stats`.
- **Configuration, Documentation & Tests**:
  - Added 4 new YAML profiles (`configs/local_ollama.yaml`, `configs/huggingface_local.yaml`, `configs/mock_experiment.yaml`, `configs/repeated_benchmark.yaml`).
  - Added 11 new documentation guides in `docs/` and 6 new test suites in `tests/`.

### Changed
- Bumped package version from `0.2.0` to `0.3.0`.

---

## [0.2.0] - 2026-11-08

### Added
- **Dataset Expansion (200 Original Examples across 10 Categories)**:
  - Expanded existing `reasoning`, `coding`, `instruction_following`, and `safety` datasets from 12 to 20 examples each while preserving all 48 original `v0.1.0` records verbatim.
  - Added 6 new dataset categories (20 examples each): `mathematics`, `debugging`, `factual_knowledge` (with provenance/source metadata), `multilingual` (with ISO language metadata), `summarization`, and `structured_output` (with JSON key/type/schema metadata).
  - Added `openbench.catalog` (`DatasetCatalog` and `DatasetCatalogEntry`) for dataset discovery, metadata inspection, filtering by category/difficulty/language/tag, SHA-256 dataset checksums, and dataset statistics.
- **Advanced Evaluation Metrics (`openbench.metrics`)**:
  - `PrecisionMetric` (`precision`), `RecallMetric` (`recall`), and `F1Metric` (`f1`) with documented True Positive, False Positive, and False Negative derivation for binary classification decisions and element-set predictions.
  - `RougeMetric` (`rouge`, `rouge_1`, `rouge_l`) computing unigram and Longest Common Subsequence (LCS) F1, precision, and recall.
  - `BleuMetric` (`bleu`) computing smoothed sentence-level BLEU with clipped n-gram precision and exponential brevity penalty.
  - `SemanticSimilarityMetric` (`semantic_similarity`) with pluggable `EmbeddingProvider` architecture (`LocalNgramEmbeddingProvider`, `CallableEmbeddingProvider`, and optional `HuggingFaceEmbeddingProvider` with `local_files_only=True` default).
  - `StructuredOutputMetric` (`structured_output`) validating JSON parsing, required keys, field types, and optional `jsonschema` compliance while reporting structural validity separately from value correctness.
  - Added `MetricMetadata` and `list_registered_metrics()`.
- **Expanded Evaluation Engine & Telemetry (`openbench.evaluator`)**:
  - Added category-wise (`category_breakdown`), difficulty-wise (`difficulty_breakdown`), missing-response (`missing_breakdown`), and invalid-response (`invalid_response_breakdown`) breakdowns to `EvaluationResult`.
  - Added optional `latency_ms` and `token_usage` tracking on `ResponseItem` and `performance_summary` when supplied by the caller or adapter (never fabricated).
- **Enhanced Model Comparison (`openbench.comparison`)**:
  - Added category-wise comparisons, difficulty-wise comparisons, runner-up margins, score spread/deltas (`score_differences`), relative performance summaries, historical run comparison (`compare_history`), and optional explicit user-weighted scoring (`weights`).
- **Advanced Reporting & Local History (`openbench.reporting`, `openbench.history`)**:
  - Added CSV export (`ReportGenerator.to_csv`, `ReportGenerator.save_csv`) for individual items, aggregate metrics, and model comparisons.
  - Added `ResultHistoryStore` (`openbench.history`) for zero-server local JSONL run tracking.
  - Extended the **Benchmark Reproducibility Card** with `evaluation_id`, `model_provider`, `dataset_identifier`, `dataset_checksum` (SHA-256), `python_version`, `operating_system`, `inference_configuration` (with automatic secret redaction), and `metric_configurations`.
- **YAML Configuration Profiles (`openbench.configuration`, `configs/`)**:
  - Added `EvaluationProfile` and `ProfileLoader` with strict field validation and CLI override merging.
  - Added `configs/reasoning.yaml`, `configs/coding.yaml`, and `configs/instruction_following.yaml`.
- **Optional Model Adapters (`openbench.adapters`)**:
  - Added `BaseModelAdapter`, `LocalCallableAdapter`, `DeterministicLookupAdapter`, and experimental `HuggingFaceAdapter`.
- **New CLI Commands (`openbench.cli`)**:
  - Added `openbench list-datasets`, `openbench inspect-dataset`, `openbench dataset-stats`, `openbench history list`, `openbench history show`, `openbench export --format csv`, and `openbench evaluate --config`.
- **Documentation & Testing**:
  - Added 7 new documentation guides in `docs/` and 7 new test modules in `tests/` (bringing the total test suite to 61 tests across 13 test files).

### Changed
- Bumped package version from `0.1.0` to `0.2.0` in `pyproject.toml` and `src/openbench/__init__.py`.
- Added optional dependency groups (`metrics`, `semantic`, `config`, `huggingface`, `all`) in `pyproject.toml` while keeping core runtime dependencies empty (`dependencies = []`).

### Fixed
- JSON reports no longer write credential-like `inference_config` keys (e.g. `api_key`, `auth_token`) in plain text under `model.inference_config`; they are redacted as in the reproducibility card.
- `precision`, `recall`, `f1`, `rouge`, and `bleu` now handle symbol-only answers (e.g. `$?`): identical answers score `1.0` and different symbols score `0.0`, instead of `0.0` and `1.0` respectively.
- LaTeX formulas in metric docstrings no longer contain invalid escape sequences.
- Corrected optional-dependency install hints in error messages.
- Dataset fixes: removed contradictory alternative keywords from 5 new records, aligned 2 summarization references with their keywords, disambiguated `debugging_018` and `multilingual_004`, and set new records' `version` metadata to `0.2.0`.

---

## [0.1.0] - 2026-11-08

### Added
- Initial baseline release with JSONL `DatasetLoader`, `Evaluator`, `ExactMatchMetric`, `AccuracyMetric`, `KeywordCoverageMetric`, `ModelComparator`, JSON/Markdown `ReportGenerator` with Benchmark Reproducibility Card, CLI, 48 examples across 4 categories, tests, and CI.
