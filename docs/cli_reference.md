# CLI reference

Generated from the argument parser by `scripts/generate_reference_docs.py`; do not edit by hand.
Commands and flags marked *(v0.4.0)* were added in v0.4.0, and help text starting with `v0.5.0:` or `v0.6.0:` marks what those versions added. Every v0.3.1 command and flag is kept.

## `openbench analyze` *(v0.4.0)*

v0.4.0: statistically compare stored runs, repeat groups or evaluation files (no provider calls), or analyse one repeat group's variability.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--runs` |  |  |  | Run IDs (run_...) or repeat group IDs (grp_...). |
| `--results` |  |  |  | Evaluation result JSON files. |
| `--experiments-dir` |  |  |  | Directory holding the stored runs (default: experiments). |
| `--metrics` |  |  |  | Metric names to compare (default: all metrics shared by the inputs). |
| `--baseline` |  |  |  | Arm ID or model name of the baseline. |
| `--ids-file` |  |  |  | Restrict the analysis to these record IDs. |
| `--confidence-level` |  | `0.95` |  | Confidence level for bootstrap intervals (default: 0.95). |
| `--resamples` |  | `10000` |  | Number of bootstrap resamples (default: 10000). |
| `--permutations` |  | `9999` |  | Number of random sign flips to sample for permutation tests (default: 9999). |
| `--seed` |  | `0` |  | Statistical analysis seed (default 0). |
| `--missing-policy` |  | `complete_case` | `complete_case`, `missing_as_failure` | Use items that both arms have an answer for (complete_case, default) or score missing ones as zero (missing_as_failure). Refused and empty answers count as zero in both. |
| `--correction` |  | `holm` | `holm`, `bh`, `none` | Adjust difference-test p-values with holm for family-wise error, bh for false discovery rate, or none for no adjustment (default: holm). |
| `--min-practical-difference` |  |  |  | Threshold in metric units for interpreting practical importance (default: unset). |
| `--equivalence-margin` |  |  |  | Pre-specified TOST margin (metric units). |
| `--alpha` |  | `0.05` |  | Significance level for hypothesis tests (default: 0.05). |
| `--continuous-equivalence` |  | `descriptive` | `descriptive`, `empirical_bernstein` | v0.5.0: equivalence method for continuous metrics. 'empirical_bernstein' can establish equivalence (finite-sample guarantee, needs many items); 'descriptive' reports v0.4.0 values only. |
| `--stratified-bootstrap` |  |  |  | Resample items within each category during bootstrap (default: off). |
| `--cluster-by` |  |  |  | Resample and sign-flip whole groups in paired comparisons (e.g. metadata.cluster_id). Items without an ID each form their own group. Incompatible with --stratified-bootstrap, --stratum-tests and --equivalence-margin. |
| `--stratum-tests` |  |  |  | Run tests by category and difficulty instead of only reporting summaries (default: off). |
| `--exploratory` |  |  |  | Descriptive-only comparison of incompatible inputs. |
| `--exploratory-reason` |  |  |  | Explain why incompatible inputs are being compared (required with --exploratory). |
| `--output` |  |  |  | Write the analysis report to this path (default: stdout). |
| `--format` |  |  | `json`, `markdown`, `csv`, `html` | Report format. If omitted, infer it from --output (.html, .htm, .md, .markdown, .csv, or .json). Other extensions and stdout default to JSON. |

## `openbench audit-contamination`

v0.5.0: read-only check of word n-gram overlap between a dataset and a reference corpus.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `dataset_path` | yes |  |  | Dataset file or directory to audit. |
| `--corpus` | yes |  |  | A text, Markdown, JSON, JSONL or CSV file, or a directory of them. |
| `--ngram` |  | `13` |  | Length in words of the n-grams compared with the corpus (default: 13; at least 2). |
| `--threshold` |  | `0.5` |  | Flag a record when the share of a field's n-grams found in the corpus reaches this value, in (0, 1] (default: 0.5). |
| `--min-words` |  | `8` |  | Fields with fewer words than this are skipped; shorter than --ngram but at least this long are checked with n-grams of their own length (default: 8). |
| `--fields` |  | `['prompt', 'expected_answer']` | `prompt`, `expected_answer` | Dataset fields to check for n-gram overlap (default: prompt expected_answer). |
| `--output` |  |  |  | Write the audit report to this file instead of printing it; without --format, a .json or .csv name picks that format. |
| `--format` |  |  | `json`, `markdown`, `csv` | Audit report format. Defaults to Markdown unless --output ends in .json or .csv. |

## `openbench cache`

Manage or clear the deterministic response cache.

## `openbench cache clear`

Clear all cached responses.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--cache-dir` |  |  |  | Response cache directory (default: .openbench_cache in the current directory). |

## `openbench cache prune`

Remove cached responses matching an age, provider, and/or model filter.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--older-than` |  |  |  | Remove entries cached more than DAYS days ago (a positive integer). |
| `--provider` |  |  |  | Remove entries belonging to provider NAME. |
| `--model` |  |  |  | Remove entries belonging to model NAME. |
| `--dry-run` |  |  |  | Only report what would be removed. |
| `--cache-dir` |  |  |  | Response cache directory (default: .openbench_cache in the current directory). |

## `openbench cache stats`

Show what is in the cache: entries per provider and model, and how old they are.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--cache-dir` |  |  |  | Response cache directory (default: .openbench_cache in the current directory). |
| `--format` |  | `json` | `json`, `text` | Output format (default: json). |

## `openbench checklist`

v0.6.0: draft checklists for your tasks, for you to change and approve.

## `openbench checklist draft`

v0.6.0: let a model propose checklists. Nothing uses them until you rename the files.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `target` | yes |  |  | v0.6.0: the file of one task (NAME.md or NAME.txt), or a folder, for every task in it that has no checklist. The drafts go next to the tasks. |
| `--shared` |  |  |  | v0.6.0: with a folder, draft one checklist for all its tasks in one request, instead of one for each. |
| `--redraft` |  |  |  | v0.6.0: ask also for a task that has a checklist. The checklist stays as it is, and the draft goes next to it. |
| `--provider` | yes |  |  | v0.6.0: provider of the model that writes the draft. 'openai' is OpenAI itself, unless --endpoint says otherwise. |
| `--model` | yes |  |  | v0.6.0: model that writes the draft. Take one that you won't compare. |
| `--reference` |  |  |  | v0.6.0: text file that shows what a good answer needs, such as a policy, a sample answer or your own notes. It's sent to the model too, with every request. |
| `--compared-models` |  | `[]` |  | v0.6.0: models you will compare with this checklist; warns if the drafting model is one of them. |
| `--endpoint` |  |  |  | v0.6.0: override the provider's default endpoint URL. |
| `--api-key-env` |  |  |  | v0.6.0: environment variable that holds the provider's API key (default: the provider's own variable, at the provider's own address or on this computer). |
| `--max-tokens` |  | `4096` |  | v0.6.0: longest reply, with the model's reasoning included (default: 4096). |
| `--timeout` |  | `120.0` |  | v0.6.0: timeout in seconds for each request (default: 120). |
| `--pricing-file` |  |  |  | v0.6.0: JSON file with token prices by model name, to show the highest cost before the first request. |
| `--max-cost` |  |  |  | v0.6.0: send nothing if all requests together could cost more than this; needs --pricing-file. |
| `--dry-run` |  |  |  | v0.6.0: show what would be sent and what it could cost, without a request or a file. |

## `openbench compare`

Compare two or more JSON evaluation result files.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--results` | yes |  |  | Paths to evaluation result JSON files (provide at least two files). |
| `--output` | yes |  |  | Output path for comparison reports. .json and .csv write one report. .md and .markdown write a Markdown report and a JSON companion. Other paths are directories. A note is printed when a path with an extension is used as a directory. |

## `openbench dataset-card`

v0.5.0: generate a dataset card (facts computed from the data, author sections left as TODO).

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `dataset_path` | yes |  |  | Dataset file to describe, for example a .jsonl or .csv task file. |
| `--format` |  |  | `markdown`, `json`, `html` | Card format. Default: chosen from the --output extension (.html/.htm, .json), otherwise markdown. |
| `--output` |  |  |  | Write the card to this file instead of stdout (default: stdout). |

## `openbench dataset-stats`

Display detailed statistics for a dataset file or directory.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `dataset_path` | yes |  |  | Dataset file or directory. |
| `--category` |  |  |  | Include only records in this category. |
| `--difficulty` |  |  |  | Include only records with this difficulty. |
| `--format` |  | `text` | `text`, `json`, `markdown` | Output format (default: text). |

## `openbench doctor`

v0.6.0: check Python, optional extras, the API key variable, the experiments folder and an optional pricing file offline; print fixes.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--provider` |  |  |  | v0.6.0: provider whose default API key variable should be checked. Hosted providers require a key; --api-key-env overrides the provider default. |
| `--api-key-env` |  |  |  | v0.6.0: environment variable that should hold the provider API key (default: provider-specific, or OPENAI_API_KEY without --provider). Only its presence is reported, never its value. A missing key fails the check when this option or a hosted --provider is given. |
| `--experiments-dir` |  | `experiments` |  | v0.6.0: directory where experiment runs are stored (default: experiments). |
| `--pricing-file` |  |  |  | v0.6.0: validate a JSON pricing file offline; without --model, every entry in the file is checked. |
| `--model` |  |  |  | v0.6.0: model entry to validate in --pricing-file (default: every entry). |
| `--format` |  | `text` | `text`, `json` | v0.6.0: output format (default: text). |

## `openbench evaluate`

Evaluate one or more pre-generated model response files against a dataset or YAML profile.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--dataset` |  |  |  | Path to a JSONL dataset file or directory (required unless --config specifies dataset.path). |
| `--config` |  |  |  | Path to a YAML evaluation configuration profile. |
| `--save-item-metadata` |  |  |  | Retain additional dataset metadata in per-item results for custom --cluster-by paths. |
| `--responses` | yes |  |  | Path to a JSON file containing model responses. |
| `--metrics` |  |  |  | Space-separated list of metrics to compute (default: exact_match accuracy keyword_coverage, or checklist_solved checklist when every task has a checklist). |
| `--judge-model` |  |  |  | v0.6.0: judge model for llm_judge, checklist_solved and checklist; overrides metric_options. The provider is openai_compatible, or the profile's, unless you write PROVIDER=NAME. |
| `--judge-endpoint` |  |  |  | v0.6.0: endpoint of the judge model (default: the provider's own; for openai=NAME, OpenAI itself). |
| `--judge-api-key-env` |  |  |  | v0.6.0: environment variable holding the judge's API key (default: the provider's own variable, at the provider's own address or on this computer). The key itself is never stored. |
| `--judge-max-tokens` |  |  |  | v0.6.0: longest reply of the judge, in tokens (default: 4096). A judge that thinks before it answers can need more, and the highest cost shown goes down with less. |
| `--pass-mark` |  |  |  | v0.6.0: share of a checklist's marks, from 0 to 1, that an answer needs to be solved (default: 0.7). |
| `--timeout` |  |  |  | v0.6.0: seconds to wait for each reply of the judge (default: 30). |
| `--yes` |  |  |  | v0.6.0: don't ask "Go on?" when the profile sends a key to an address that isn't the provider's own. Only a person at a terminal is asked. |
| `--pricing-file` |  |  |  | v0.6.0: read the judge model's token prices from a JSON file keyed by model name, for the estimate printed before the judge is called. |
| `--max-cost` |  |  |  | v0.6.1: the most that the judge may cost, in the currency of its prices (default: 5, for prices in USD, EUR or GBP). It is not asked any further when the limit is reached, and the marks so far are kept. It needs the judge's prices. |
| `--category` |  |  |  | Optional category filter(s) to apply to the dataset. |
| `--difficulty` |  |  |  | Optional difficulty filter(s) (easy, medium, hard). |
| `--ids-file` |  |  |  | Optional path to a file listing dataset record IDs to evaluate (like-for-like subset evaluation). |
| `--history-file` |  |  |  | Optional path to local JSONL history file to record evaluation summary. |
| `--output` | yes |  |  | Output path for evaluation reports. With one model, .json, .md, .markdown, or .csv writes a report and its companion. Other paths are directories. A note is printed when a path with an extension is used as a directory. |
| `--confidence-intervals` |  |  |  | *(v0.4.0)* add a 'statistics' block with percentile bootstrap CIs over items (output is unchanged without this flag). |
| `--confidence-level` |  | `0.95` |  | *(v0.4.0)* CI level for --confidence-intervals (default 0.95). |
| `--resamples` |  | `10000` |  | *(v0.4.0)* bootstrap resamples for --confidence-intervals (default 10000). |
| `--seed` |  | `0` |  | *(v0.4.0)* statistical analysis seed for --confidence-intervals (default 0). |

## `openbench export`

Export an existing JSON evaluation or comparison result into CSV or Markdown.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--input` | yes |  |  | JSON evaluation or comparison result file to export. |
| `--format` | yes |  | `csv`, `markdown`, `json` | Format of the exported report. |
| `--mode` |  | `individual` | `individual`, `aggregate` | CSV rows of an evaluation result: one per item (individual) or one per metric (aggregate) (default: individual). Not used for other formats or comparisons. |
| `--output` | yes |  |  | Path of the report file to write. |

## `openbench history`

List or inspect local historical evaluation runs.

## `openbench history list`

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--store` |  |  |  | Path to the history JSONL store (default: results/history.jsonl). |
| `--model` |  |  |  | List only the runs that used this model. |
| `--dataset` |  |  |  | List only the runs that used this dataset. |
| `--format` |  | `text` | `text`, `json`, `csv`, `markdown` | Output format (default: text). |

## `openbench history show`

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `evaluation_id` | yes |  |  | Evaluation ID to inspect (from 'openbench history list'). |
| `--store` |  |  |  | Path to the history JSONL store (default: results/history.jsonl). |
| `--format` |  | `text` | `text`, `json` | Output format (default: text). |

## `openbench history compare`

Show score changes between two recorded evaluations.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `baseline_id` | yes |  |  | Baseline evaluation ID (from 'openbench history list'). |
| `latest_id` | yes |  |  | Latest evaluation ID (from 'openbench history list'). |
| `--store` |  |  |  | Path to the history JSONL store (default: results/history.jsonl). |
| `--format` |  |  | `text`, `json`, `markdown`, `html` | Output format (v0.6.0: inferred from --output if omitted; default: text). |
| `--output` |  |  |  | v0.6.0: Write the comparison to this file instead of stdout. |

## `openbench import-answers`

v0.6.0: Read finished answers from a CSV, a JSONL, a text or a Promptfoo output file and store a run per model.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `file` | yes |  |  | v0.6.0: The file with the answers. It is only read. |
| `--format` | yes |  | `csv`, `jsonl`, `text`, `promptfoo` | v0.6.0: What the file is. text is one text with a line such as "Task 3" before each answer, for example from one chat. promptfoo is Promptfoo's .json or .jsonl output. |
| `--tasks` | yes |  |  | v0.6.0: Your tasks: a folder of text files, or a JSONL file. |
| `--id-field` |  |  |  | v0.6.0: The column with the task's ID (default: task_id or id). For Promptfoo, the variable or metadata field with it. |
| `--question-field` |  |  |  | v0.6.0: The column with the task's text, for a file without IDs (default: question or prompt). It has to be the text word for word. |
| `--model-field` |  |  |  | v0.6.0: The column with the model's name (default: model or model_name). |
| `--answer-field` |  | `[]` |  | v0.6.0: The column with the answer (default: answer, response or output). For a table with one column for each model, name them all. |
| `--model-name` |  | `[]` |  | v0.6.0: Name of the model, when all answers in the file come from one, or a name for each --answer-field, in the same order (default: the names of the columns). |
| `--prompt` |  |  |  | v0.6.0: For Promptfoo: read only the results of the prompt with this label or ID. |
| `--metrics` |  |  |  | v0.6.0: Metrics to score with (default: checklist_solved checklist when every task has a checklist and a judge is named, exact_match accuracy keyword_coverage when every task has a sample answer and no checklist, otherwise none: the answers are stored for people to mark). |
| `--judge-model` |  |  |  | v0.6.0: judge model for llm_judge, checklist_solved and checklist; overrides metric_options. The provider is openai_compatible, or the profile's, unless you write PROVIDER=NAME. |
| `--judge-endpoint` |  |  |  | v0.6.0: endpoint of the judge model (default: the provider's own; for openai=NAME, OpenAI itself). |
| `--judge-api-key-env` |  |  |  | v0.6.0: environment variable holding the judge's API key (default: the provider's own variable, at the provider's own address or on this computer). The key itself is never stored. |
| `--judge-max-tokens` |  |  |  | v0.6.0: longest reply of the judge, in tokens (default: 4096). A judge that thinks before it answers can need more, and the highest cost shown goes down with less. |
| `--pass-mark` |  |  |  | v0.6.0: share of a checklist's marks, from 0 to 1, that an answer needs to be solved (default: 0.7). |
| `--timeout` |  |  |  | v0.6.0: seconds to wait for each reply of the judge (default: 30). |
| `--pricing-file` |  |  |  | v0.6.0: JSON file with token prices, for the cost estimate of the judge. |
| `--max-cost` |  |  |  | v0.6.0: Stop before the first judge call if the judge could cost more than this, in the currency of its prices. |
| `--dry-run` |  |  |  | v0.6.0: Read and match the answers and count the judge calls, but call and store nothing. |
| `--experiments-dir` |  |  |  | v0.6.0: Directory of the stored runs (default: experiments). |

## `openbench import-dataset`

v0.5.0: convert a local file or a Hugging Face Hub split to OpenBench JSONL.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `input` |  |  |  | Local JSONL, CSV or JSON file. Give either this file or --hub-dataset. |
| `--hub-dataset` |  |  |  | v0.6.0: Hugging Face dataset ID. Requires --split and openbench-ai[hub]. |
| `--split` |  |  |  | v0.6.0: Split to read from --hub-dataset, for example test. |
| `--config` |  |  |  | v0.6.0: Named configuration if the Hub dataset has several. |
| `--revision` |  |  |  | v0.6.0: Branch, tag or commit of --hub-dataset (default: main). |
| `--format` | yes |  | `qa-jsonl`, `qa-csv`, `qa-json`, `mcq-jsonl`, `mcq-csv`, `mcq-json` | Layout of the input: question/answer pairs (qa-*) or multiple choice (mcq-*), as JSON lines, CSV with a header row, or one JSON file. |
| `--category` | yes |  |  | Category written on every record; also the ID prefix unless --id-prefix is set. |
| `--output` | yes |  |  | Path of the JSONL dataset to write (an existing file needs --overwrite). |
| `--id-prefix` |  |  |  | Prefix of the record IDs (default: the category). |
| `--source` |  |  |  | Where the benchmark comes from (recorded in metadata). |
| `--license` |  |  |  | The benchmark's licence (recorded in metadata). |
| `--difficulty` |  |  | `easy`, `medium`, `hard` | Difficulty recorded in every record's metadata (default: none). |
| `--question-field` |  | `question` |  | Input field or column that holds the question (default: question). |
| `--answer-field` |  | `answer` |  | Input field or column that holds the answer; for multiple choice a letter, a 0-based index or the text of the right choice (default: answer). |
| `--id-field` |  | `id` |  | Input field or column with each row's own ID, used after the prefix; rows without one are numbered by position (default: id). |
| `--overwrite` |  |  |  | Replace the --output file if it already exists. |

## `openbench init`

v0.6.0: Write a small test that runs right away: three example tasks, or a task for each of your questions.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--dir` |  | `.` |  | v0.6.0: Folder to write into (default: the current folder). |
| `--from` |  |  |  | v0.6.0: Make the tasks from this file of questions: a text file, or a CSV file with a column 'question'. Shows what was read before it writes. |
| `--split` |  |  | `line`, `empty-line` | v0.6.0: How the questions in a text file are told apart, if the guess is wrong: every line is one, or there is an empty line between them. |
| `--yes` |  |  |  | v0.6.0: Write the tasks from --from without asking first. |
| `--provider` |  |  |  | v0.6.0: Provider of the models that name none (default: mock, which stands in for a real model). |
| `--model, --models` |  |  |  | v0.6.0: The two or more models to compare. A NAME alone uses --provider. |
| `--endpoint` |  |  |  | v0.6.0: Address of the models, if they all use one provider. openai=NAME goes to OpenAI itself without it, and openai_compatible=NAME to a server on this computer. |
| `--api-key-env` |  |  |  | v0.6.0: Name of the environment variable with the models' API key, if they all use one provider. Never the key itself. |
| `--judge-model` |  |  |  | v0.6.0: A model that marks the answers by checklist. Needed with --from and --model. A NAME alone uses --provider. |
| `--judge-endpoint` |  |  |  | v0.6.0: Address of the judge (default: that of the models, if it has the same provider. openai=NAME goes to OpenAI itself). |
| `--judge-api-key-env` |  |  |  | v0.6.0: Name of the environment variable with the judge's API key. |

## `openbench inspect-dataset`

Inspect metadata, schema breakdown, and sample records of a dataset.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `dataset_path` | yes |  |  | Dataset file or directory. |
| `--category` |  |  |  | Include only records in this category. |
| `--difficulty` |  |  |  | Include only records with this difficulty. |
| `--samples` |  | `2` |  | Maximum sample records to show (default: 2). |
| `--format` |  | `text` | `text`, `json` | Output format (default: text). |

## `openbench judge`

v0.5.0: pairwise LLM-as-judge with order swapping and bias checks.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--runs` |  |  |  | Two stored run IDs to compare. |
| `--results` |  |  |  | Two evaluation JSON files to compare. |
| `--judge-provider` | yes |  |  | Provider for the judge model. |
| `--judge-model` | yes |  |  | Model name to use for judging. |
| `--judge-endpoint` |  |  |  | Override the judge provider's default endpoint URL. |
| `--api-key-env` |  |  |  | Environment variable that holds the judge's API key (default: the provider's own variable, at the provider's own address or on this computer). |
| `--criteria` |  |  |  | Text file with judging criteria (replaces the default). |
| `--criteria-preset` |  |  | `conciseness`, `correctness`, `helpfulness`, `rigour`, `safety` | Built-in criteria preset: conciseness, correctness, helpfulness, rigour, safety. |
| `--show-reference` |  |  |  | Show the reference answer to the judge. |
| `--dry-run` |  |  |  | v0.6.0: show pair and request counts without calling the judge or writing a report. |
| `--pricing-file` |  |  |  | v0.6.0: use the judge model's prices from this JSON file to estimate a cost ceiling before the first request, or only that with --dry-run. |
| `--max-cost` |  |  |  | v0.6.1: the most that the judge may cost, in the currency of its prices (default: 5, for prices in USD, EUR or GBP). It is not asked any further when the limit is reached, and the marks so far are kept. It needs the judge's prices. |
| `--limit` |  |  |  | v0.6.0: judge at most N matched pairs in record ID order. |
| `--experiments-dir` |  |  |  | Directory holding the runs named by --runs (default: experiments). |
| `--cache-dir` |  |  |  | Directory of cached judge responses (default: .openbench_cache in the current directory). |
| `--no-cache` |  |  |  | Do not read or write the judge response cache. |
| `--concurrency` |  | `1` |  | Maximum concurrent judge requests (default: 1). |
| `--max-requests-per-minute` |  |  |  | Rate limit for judge requests per minute (default: no limit). |
| `--timeout` |  | `60.0` |  | Timeout in seconds for each judge request (default: 60). |
| `--max-tokens` |  | `4096` |  | v0.6.0: longest reply of the judge, in tokens (default: %(default)s). A judge that thinks before it answers can need more, and the highest cost shown goes down with less. |
| `--key` |  |  |  | Preference task key for agreement with people. |
| `--annotations` |  |  |  | Validated human annotation files for that key. |
| `--seed` |  | `0` |  | Random seed for the analysis (default: 0). |
| `--resamples` |  | `10000` |  | Number of bootstrap resamples for confidence intervals (default: 10000). |
| `--output` |  |  |  | Write the report to this file instead of stdout. |
| `--format` |  |  | `json`, `markdown`, `csv`, `html` | Judge report format. Defaults to Markdown unless --output ends in .json, .csv, .html or .htm. |

## `openbench list-datasets`

List all built-in or directory JSONL datasets in the catalog.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--path` |  |  |  | JSONL dataset file or directory to search (default: the datasets directory). |
| `--category` |  |  |  | List datasets containing this category. |
| `--difficulty` |  |  |  | List datasets containing this difficulty. |
| `--format` |  | `text` | `text`, `json` | Output format (default: text). |

## `openbench metrics`

v0.5.0: list built-in and plugin metrics.

## `openbench metrics list`

List registered metrics and where they come from.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--format` |  | `text` | `text`, `json` | Output format (default: text). |

## `openbench paste`

v0.6.0: Paste a model's answers from a chat window and store them as a run. Needs no API key.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--tasks` | yes |  |  | v0.6.0: Your tasks: a folder of text files, or a JSONL file. |
| `--model-name` | yes |  |  | v0.6.0: The name of the model whose answers you paste, as you want to see it in reports. |
| `--model-version` |  |  |  | v0.6.0: Its version, if the chat tells you (default: unspecified). |
| `--answers` |  |  |  | v0.6.0: The file that keeps the answers while you work (default: pasted_answers/TASKS/MODEL.json, with a number after TASKS if another test has a folder of that name). |
| `--redo` |  | `[]` |  | v0.6.0: Ask for these tasks again, for example after a wrong paste. |
| `--note` |  |  |  | v0.6.0: A remark about what this took, such as "a tenth of my weekly limit". Reports show it as your own words. Without it you are asked once at the end. |
| `--end-line` |  |  |  | v0.6.0: The line that ends an answer (default: /end). Change it if an answer has such a line. |
| `--metrics` |  |  |  | v0.6.0: Metrics to score with (default: accuracy when every task has a sample answer; for tasks with a checklist, checklist_solved and checklist if you name a judge model, otherwise none, so that people can mark them). |
| `--judge-model` |  |  |  | v0.6.0: judge model for llm_judge, checklist_solved and checklist; overrides metric_options. The provider is openai_compatible, or the profile's, unless you write PROVIDER=NAME. |
| `--judge-endpoint` |  |  |  | v0.6.0: endpoint of the judge model (default: the provider's own; for openai=NAME, OpenAI itself). |
| `--judge-api-key-env` |  |  |  | v0.6.0: environment variable holding the judge's API key (default: the provider's own variable, at the provider's own address or on this computer). The key itself is never stored. |
| `--judge-max-tokens` |  |  |  | v0.6.0: longest reply of the judge, in tokens (default: 4096). A judge that thinks before it answers can need more, and the highest cost shown goes down with less. |
| `--pass-mark` |  |  |  | v0.6.0: share of a checklist's marks, from 0 to 1, that an answer needs to be solved (default: 0.7). |
| `--timeout` |  |  |  | v0.6.0: seconds to wait for each reply of the judge (default: 30). |
| `--pricing-file` |  |  |  | v0.6.0: Read the judge model's token prices from a JSON file keyed by model name. |
| `--max-cost` |  |  |  | v0.6.0: Stop before the first judge call if the judge could cost more than this, in the currency of its prices. Your answers stay saved. |
| `--experiments-dir` |  |  |  | v0.6.0: Directory of the stored runs (default: experiments). |

## `openbench pick`

v0.6.0: Ask two or more models your own tasks and say which one did better, in one go.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--tasks` | yes |  |  | v0.6.0: Your tasks: a folder of text files, a JSONL file or a folder of JSONL files. |
| `--models` | yes |  |  | v0.6.0: Two or more models, or one with two --variant. A NAME alone uses --provider. Split at the first '='. |
| `--variant` |  |  |  | v0.6.0: Ask every model with these settings, under a short name, for example --variant brief system-prompt-file=brief.txt. Repeat it for each variant. Settings: system-prompt-file, temperature, max-tokens, reasoning-effort (openai_compatible only). What it doesn't set is as for every model. |
| `--looks` |  |  |  | v0.6.0: Look at the results N times (3, 4 or 5) while the test runs, and stop as soon as a look settles it. For two models and 40 to 500 tasks. The tasks are asked in a random order. |
| `--go-on` |  |  |  | v0.6.0: Finish a test with --looks that didn't say how it ended, for example because the computer went off. Make sure that it isn't still running in another window: both would then be paid for. |
| `--provider` |  |  |  | v0.6.0: Provider of the models that name none. |
| `--gap` |  |  |  | v0.6.0: The smallest difference in solved tasks that matters to you, between 0 and 1. 0.1 is 10 percentage points. Needed, except with --dry-run; there is no default. |
| `--metric` |  |  |  | v0.6.0: The metric that says solved or not solved (default: checklist_solved when every task has a checklist, accuracy when none has). |
| `--judge-model` |  |  |  | v0.6.0: judge model for llm_judge, checklist_solved and checklist; overrides metric_options. The provider is openai_compatible, or the profile's, unless you write PROVIDER=NAME. |
| `--judge-endpoint` |  |  |  | v0.6.0: endpoint of the judge model (default: the provider's own; for openai=NAME, OpenAI itself). |
| `--judge-api-key-env` |  |  |  | v0.6.0: environment variable holding the judge's API key (default: the provider's own variable, at the provider's own address or on this computer). The key itself is never stored. |
| `--judge-max-tokens` |  |  |  | v0.6.0: longest reply of the judge, in tokens (default: 4096). A judge that thinks before it answers can need more, and the highest cost shown goes down with less. |
| `--pass-mark` |  |  |  | v0.6.0: share of a checklist's marks, from 0 to 1, that an answer needs to be solved (default: 0.7). |
| `--pricing-file` |  |  |  | v0.6.0: JSON file with the token prices of every model, and of the judge, keyed by model name. |
| `--max-cost` |  |  |  | v0.6.0: Start nothing if all models and the judge together could cost more than this, and stop before they would spend more. Needs prices. |
| `--yes` |  |  |  | v0.6.0: Don't ask "Go on?" when the cost isn't known. |
| `--dry-run` |  |  |  | v0.6.0: Show the plan and stop. Nothing is sent and no file is written. |
| `--repetitions` |  | `1` |  | v0.6.0: How often each model gets each task (default: 1). More tasks teach more than more repetitions. |
| `--temperature` |  |  |  | v0.6.0: Generation temperature for every model (default: 0). |
| `--max-tokens` |  |  |  | v0.6.0: Longest reply of every model, in tokens (default: 2048). Longer replies are cut off. |
| `--system-prompt-file` |  |  |  | v0.6.0: UTF-8 file with a system prompt for every model (openai_compatible, anthropic and gemini only). |
| `--endpoint` |  |  |  | v0.6.0: Endpoint of the models, if they all use one provider. openai=NAME goes to OpenAI itself without it, and openai_compatible=NAME to a server on this computer. |
| `--api-key-env` |  |  |  | v0.6.0: Environment variable with the models' API key, if they all use one provider. The key itself is never stored. |
| `--concurrency` |  | `1` |  | v0.6.0: Requests at the same time (default: 1). |
| `--max-requests-per-minute` |  |  |  | v0.6.0: Limit on the requests to each model. |
| `--timeout` |  |  |  | v0.6.0: Seconds to wait for a reply (default: 30). The judge gets as long, and never less than 30. |
| `--generation-seed` |  |  |  | v0.6.0: Seed sent to models that accept one (repetition i uses seed + i). |
| `--fresh, --no-cache` |  |  |  | v0.6.0: Ask every model again. Without it, complete stored answers to exactly the same test are used, and answers in the cache aren't asked for again. With --looks, it starts a new test. |
| `--cache-dir` |  |  |  | v0.6.0: Directory of the answer cache (default: .openbench_cache). |
| `--experiments-dir` |  |  |  | v0.6.0: Directory for the stored runs (default: experiments). |
| `--alpha` |  | `0.05` |  | v0.6.0: Error rate of the verdict's tests (default: 0.05). |
| `--resamples` |  | `10000` |  | v0.6.0: Bootstrap resamples for the verdict's intervals (default: 10000). |
| `--seed` |  | `0` |  | v0.6.0: Seed for the resampling (default: 0). |
| `--output` |  |  |  | v0.6.0: Write the whole report to this file. Without it, the result is printed in a few lines. |
| `--overwrite` |  |  |  | v0.6.0: Replace the --output file even if this command didn't make it. Files that the command reads are never replaced. |
| `--format` |  |  | `markdown`, `json`, `html` | v0.6.0: Format of the report. Default: chosen from the --output extension. Without --output, the whole report is printed in this format. With --dry-run, json gives the plan as data. |

## `openbench plan`

v0.5.0: how many questions are needed to detect a difference (or what n can detect).

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--difference` |  |  |  | Smallest difference worth detecting (metric units). |
| `--items` |  |  |  | Reverse mode: report the smallest detectable difference at this n. |
| `--baseline-accuracy` |  |  |  | Accuracy of the baseline model as a share, for example 0.7. |
| `--discordance` |  |  |  | Share of items where the two models disagree. Cannot be combined with --pilot-runs. |
| `--continuous` |  |  |  | Plan for a continuous metric (sign-flip test). |
| `--sd-difference` |  |  |  | SD of per-item differences (continuous). |
| `--pilot-runs` |  |  |  | v0.6.0: estimate inputs from two stored runs or repeat groups. |
| `--metric` |  | `exact_match` |  | Metric for --pilot-runs (default exact_match). |
| `--experiments-dir` |  |  |  | Directory the --pilot-runs are read from (default: experiments). |
| `--alpha` |  | `0.05` |  | Significance level of the planned test (default: 0.05). |
| `--power` |  | `0.8` |  | Power the plan must reach (default: 0.8). |
| `--output` |  |  |  | Write the plan to this file instead of stdout. |
| `--format` |  |  | `json`, `markdown`, `csv`, `html` | Output format (default: by the ending of --output, else markdown). |

## `openbench plugins`

v0.5.0: list installed OpenBench plugins.

## `openbench plugins list`

Discover and list installed plugins (this imports them).

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--format` |  | `text` | `text`, `json` | Output format (default: text). |

## `openbench preferences`

v0.4.0: local blinded pairwise human preference evaluation.

## `openbench preferences create` *(v0.4.0)*

Create blind A/B tasks (tasks.jsonl) and a separate key file.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--runs` |  |  |  | Two run IDs to pair, looked up under --experiments-dir. |
| `--results` |  |  |  | Two evaluation result files to compare. |
| `--experiments-dir` |  |  |  | Directory holding the runs named by --runs (default: experiments). |
| `--seed` |  |  |  | Seed for the order of the two answers (default: a random one that only the key file holds, or the seed of the key that --overwrite replaces). Anyone who knows the seed can work out the order. |
| `--output` | yes |  |  | Output directory for tasks.jsonl. |
| `--key-output` |  |  |  | Key file path (default OUTPUT/tasks.key.json). |
| `--rubric` |  |  |  | JSON rubric file. |
| `--show-reference` |  |  |  | Include reference answers in tasks. |
| `--csv` |  |  |  | Also write tasks.csv. |
| `--overwrite` |  |  |  | Allow overwriting existing task files. |

## `openbench preferences mark`

v0.6.0: choose the better of two answers, one pair at a time in the terminal. Every choice is saved at once.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `folder` | yes |  |  | v0.6.0: folder with the tasks.jsonl that 'preferences create' wrote. |
| `--annotator` |  |  |  | v0.6.0: a short name for the person who chooses. Not needed again while the folder has the choices of one person only. |
| `--redo` |  | `[]` |  | v0.6.0: ask for these pairs again, by their number, to correct a choice. |
| `--only` |  |  |  | v0.6.0: ask only for these pairs, by their number. |

## `openbench preferences validate` *(v0.4.0)*

Validate completed annotation files against a task key.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--key` | yes |  |  | Preference task key for agreement with people. |
| `--annotations` | yes |  |  | Annotation files to check against the key. |
| `--annotators` |  |  |  | Optional roster file (one annotator ID per line). |
| `--format` |  | `text` | `text`, `json` | Output format (default: text). |

## `openbench preferences analyze` *(v0.4.0)*

Analyse validated annotations (win rates, agreement, optional Elo).

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--key` | yes |  |  | One or more preference task key files; several pairs are analysed together. |
| `--annotations` | yes |  |  | Validated human annotation files for that key. |
| `--annotators` |  |  |  | Optional roster file (one annotator ID per line). |
| `--seed` |  | `0` |  | Bootstrap resampling seed (default: 0). |
| `--confidence-level` |  | `0.95` |  | Confidence interval level between 0.5 and 0.999 (default: 0.95). |
| `--resamples` |  | `10000` |  | Number of bootstrap resamples (default: 10000). |
| `--elo` |  |  |  | Also report Elo ratings (relative; see limitations). |
| `--ratings` |  |  | `bradley-terry` | v0.6.0: include maximum-likelihood Bradley-Terry ratings in JSON, Markdown and HTML (not CSV). Ties count as half a win. |
| `--compare-metric` |  |  |  | v0.5.0: report how often this metric picks the same winner as the human majority. |
| `--experiments-dir` |  |  |  | v0.5.0: where the key's runs are stored. |
| `--metric-results` |  |  |  | v0.5.0: evaluation files for models A and B when the key was built from --results. |
| `--output` |  |  |  | Write the report to this file instead of stdout. |
| `--format` |  |  | `json`, `markdown`, `csv`, `html` | Report format. If omitted, infer it from --output (.md, .markdown, .csv, .json, .html or .htm). Stdout and filenames without a recognized extension default to JSON. v0.6.0: HTML writes a self-contained, unblinded report. |

## `openbench providers`

List registered model providers or check provider connectivity.

## `openbench providers list`

List all registered model provider adapters.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--format` |  | `text` | `text`, `json` | Output format (default: text). |

## `openbench providers check`

Check connectivity/availability of a provider.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `provider_name` | yes |  |  | Provider name (e.g. ollama, huggingface, mock). |
| `--model` |  |  |  | Model identifier to check (default: provider-specific). |
| `--endpoint` |  |  |  | Optional provider HTTP endpoint (e.g. http://localhost:11434 for Ollama). |
| `--format` |  | `text` | `text`, `json` | Output format (default: text). |

## `openbench rank`

v0.5.0: rank several stored runs, repeat groups or evaluation files with uncertainty.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--runs` |  |  |  | Run IDs (run_...) or repeat group IDs (grp_...). |
| `--results` |  |  |  | Evaluation result JSON files. |
| `--metric` | yes |  |  | Metric name to rank runs by (e.g., exact_match). |
| `--baseline` |  |  |  | Compare every other arm against this arm (ID or label); Holm correction over the k-1 comparisons. |
| `--experiments-dir` |  |  |  | Directory of runs to rank (default: experiments). |
| `--ids-file` |  |  |  | Rank only the item IDs listed in this file: one ID per line, or a JSON array (default: every item). |
| `--alpha` |  | `0.05` |  | Significance level of the pairwise tests (default: 0.05). |
| `--confidence-level` |  | `0.95` |  | Confidence level of the intervals (default: 0.95). |
| `--resamples` |  | `10000` |  | Bootstrap resamples for the intervals (default: 10000). |
| `--permutations` |  | `9999` |  | Permutation draws for the pairwise tests (default: 9999). |
| `--seed` |  | `0` |  | Seed for the resampling (default: 0). |
| `--exploratory` |  |  |  | Rank inputs that fail hard compatibility checks (descriptive only). |
| `--output` |  |  |  | Write the ranking to this file instead of stdout. |
| `--format` |  |  | `json`, `markdown`, `csv`, `html` | Report format. Default: chosen from the --output extension (.html/.htm, .json, .csv), otherwise markdown. |

## `openbench results-page`

v0.6.0: Build a folder of web pages with what your stored runs showed, ready to share.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--runs` | yes |  |  | v0.6.0: Run IDs (run_...) or repeat group IDs (grp_...), on one or more datasets. |
| `--output, --out` | yes |  |  | v0.6.0: Folder for the pages. Open index.html in it. Building again replaces the pages. |
| `--metric` |  |  |  | v0.6.0: Show only these metrics (default: every metric that the runs have). |
| `--alpha` |  | `0.05` |  | v0.6.0: Error rate of the tests in each table (default: 0.05). |
| `--resamples` |  | `10000` |  | v0.6.0: Bootstrap resamples for the intervals (default: 10000). |
| `--seed` |  | `0` |  | v0.6.0: Seed for the resampling (default: 0). |
| `--experiments-dir` |  |  |  | v0.6.0: Directory of the stored runs (default: experiments). |

## `openbench review`

v0.6.0: let people mark checklist answers without knowing which model wrote them, and check the judge against them.

## `openbench review create`

v0.6.0: draw tasks at random from stored runs and write blind marking files.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--runs` | yes |  |  | v0.6.0: stored runs or repeat groups, one per model. |
| `--experiments-dir` |  |  |  | v0.6.0: directory holding the runs (default: experiments). |
| `--sample` |  |  |  | v0.6.0: how many tasks to draw; people mark every model's answer to each (default: the number advised for the size of the test, from 50 to 300, or all if there are fewer). |
| `--seed` |  |  |  | v0.6.0: seed for the draw and the order, to make the same files again (default: a secret random one, stored in the key). |
| `--output` | yes |  |  | v0.6.0: folder for the files. |
| `--reviewers` |  |  |  | v0.6.0: a short name for each person, not an email address (default: reviewer_1 reviewer_2, or the people of --marks-from). |
| `--marks-from` |  |  |  | v0.6.0: an earlier review. Its marks are taken over where the task, the points and the answer are exactly the same. |
| `--dataset` |  |  |  | v0.6.0: the tasks with the checklists, if they aren't where the run found them. |
| `--key-output` |  |  |  | v0.6.0: where to write the key that names the models (default: OUTPUT/tasks.key.json). |
| `--overwrite` |  |  |  | v0.6.0: replace existing files. Files with marks in them are never replaced. |

## `openbench review mark`

v0.6.0: mark the answers one at a time in the terminal. Every mark is saved at once.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `folder` | yes |  |  | v0.6.0: folder that 'review create' wrote. |
| `--reviewer` |  |  |  | v0.6.0: whose marks these are. Not needed when the folder is for one person. |
| `--redo` |  | `[]` |  | v0.6.0: ask for these answers again, by their number, to correct a mark. |
| `--only` |  |  |  | v0.6.0: mark only these answers, by their number, for example those that two people disagreed about. |

## `openbench review validate`

v0.6.0: check filled-in marks files. Needs no key, so people can check their own.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `folder` | yes |  |  | v0.6.0: folder with tasks.jsonl and the marks files. |
| `--marks` |  |  |  | v0.6.0: marks files to check (default: every marks-*.jsonl in the folder). |
| `--format` |  | `text` | `text`, `json` | v0.6.0: output format (default: text). |

## `openbench review report`

v0.6.0: compare people with the judge and with each other, and correct the judge's solved rates.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `folder` | yes |  |  | v0.6.0: folder with the marks files and the key. |
| `--marks` |  |  |  | v0.6.0: marks files to use (default: every marks-*.jsonl in the folder). |
| `--key` |  |  |  | v0.6.0: the key file (default: FOLDER/tasks.key.json). |
| `--output` |  |  |  | v0.6.0: folder for report.md and report.json (default: FOLDER). |
| `--seed` |  | `0` |  | v0.6.0: seed for the intervals (default: 0). |
| `--confidence-level` |  | `0.95` |  | v0.6.0: confidence level between 0.5 and 0.999 (default: 0.95). |
| `--resamples` |  | `10000` |  | v0.6.0: number of bootstrap resamples (default: 10000). |
| `--overwrite` |  |  |  | v0.6.0: replace report.md and report.json even if this command didn't write them. |

## `openbench run`

Execute a model provider against a dataset, evaluate metrics, and create a verifiable experiment run.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--config` |  |  |  | Path to a YAML experiment configuration profile. |
| `--dataset` |  |  |  | Path to a JSONL dataset file or directory. |
| `--save-item-metadata` |  |  |  | Retain additional dataset metadata in per-item results for custom --cluster-by paths. |
| `--provider` |  |  |  | Model provider identifier (e.g. ollama, huggingface, mock). |
| `--model` |  |  |  | Model identifier (e.g. llama3.2, gpt2, mock-deterministic-v1). |
| `--model-version` |  |  |  | Model version or revision (default: latest or profile setting). |
| `--temperature` |  |  |  | v0.6.0: generation temperature (>= 0); overrides generation.temperature. |
| `--max-tokens` |  |  |  | v0.6.0: maximum generated tokens (>= 1); overrides generation.max_tokens. |
| `--reasoning-effort` |  |  | `low`, `medium`, `high` | v0.6.0: how much a reasoning model should think, sent as reasoning_effort; openai_compatible only. Overrides reasoning_effort in generation.extra_options. |
| `--endpoint` |  |  |  | Optional provider HTTP endpoint (e.g. http://localhost:11434 for Ollama). |
| `--metrics` |  |  |  | Metrics to evaluate (default: exact_match accuracy keyword_coverage, or checklist_solved checklist when every task has a checklist, or profile setting). |
| `--judge-model` |  |  |  | v0.6.0: judge model for llm_judge, checklist_solved and checklist; overrides metric_options. The provider is openai_compatible, or the profile's, unless you write PROVIDER=NAME. |
| `--judge-endpoint` |  |  |  | v0.6.0: endpoint of the judge model (default: the provider's own; for openai=NAME, OpenAI itself). |
| `--judge-api-key-env` |  |  |  | v0.6.0: environment variable holding the judge's API key (default: the provider's own variable, at the provider's own address or on this computer). The key itself is never stored. |
| `--judge-max-tokens` |  |  |  | v0.6.0: longest reply of the judge, in tokens (default: 4096). A judge that thinks before it answers can need more, and the highest cost shown goes down with less. |
| `--pass-mark` |  |  |  | v0.6.0: share of a checklist's marks, from 0 to 1, that an answer needs to be solved (default: 0.7). |
| `--concurrency` |  |  |  | Number of concurrent model requests (default: 1). |
| `--max-requests-per-minute` |  |  |  | v0.5.0: limit provider requests per minute across all workers (for hosted APIs). |
| `--api-key-env` |  |  |  | v0.5.0: environment variable holding the API key for hosted HTTP providers (default: OPENAI_API_KEY for openai_compatible, ANTHROPIC_API_KEY for anthropic, GEMINI_API_KEY for gemini). The key itself is never stored. |
| `--system-prompt` |  |  |  | v0.6.0: system prompt for openai_compatible, anthropic, or gemini; overrides provider.system_prompt. |
| `--system-prompt-file` |  |  |  | v0.6.0: read the system prompt from a UTF-8 file for openai_compatible, anthropic, or gemini; cannot be combined with --system-prompt. |
| `--timeout` |  |  |  | Per-request timeout in seconds (default: 30.0). |
| `--max-attempts` |  |  |  | Maximum retry attempts per item (default: 3). |
| `--no-cache` |  |  |  | Disable deterministic response caching for this run. |
| `--cache-dir` |  |  |  | Directory for response cache (default: .openbench_cache). |
| `--experiments-dir` |  |  |  | Directory for storing experiment runs (default: experiments). |
| `--prompt-cost-per-1k` |  |  |  | v0.6.0: prompt token price per 1,000 tokens (>= 0); overrides performance.pricing. |
| `--completion-cost-per-1k` |  |  |  | v0.6.0: completion token price per 1,000 tokens (>= 0); overrides performance.pricing. |
| `--currency` |  |  |  | v0.6.0: currency code for CLI token pricing (default: USD); requires both cost flags. |
| `--pricing-file` |  |  |  | v0.6.0: read token prices for the model, and for a judge model, from a JSON file keyed by model name; the two cost flags override it for the model, and it overrides the profile's prices. |
| `--max-cost` |  |  |  | v0.6.0: refuse to start the run if the estimated cost ceiling of the model and its judge together exceeds this limit (in the run's pricing currency), and stop it before it would spend more; requires pricing. |
| `--output` |  |  |  | Optional output directory to also write top-level .json/.md/.csv reports. |
| `--repetitions` |  |  |  | *(v0.4.0)* number of independent repetitions (>= 2 creates a repeat group; overrides options.repeat_count). |
| `--limit` |  |  |  | v0.6.0: run only the first N items (>= 1), in dataset order, after the profile's filters; all of them if fewer than N are left. |
| `--dry-run` |  |  |  | v0.6.0: load the dataset and print the planned requests, judge calls, cost ceiling, and who gets the tasks and which key, without calling a model or writing files. |
| `--yes` |  |  |  | v0.6.0: don't ask "Go on?" when the profile sends a key to an address that isn't the provider's own. Only a person at a terminal is asked. |
| `--seed` |  |  |  | *(v0.4.0)* generation base seed (repetition i uses seed + i); overrides generation.seed. |
| `--variant` |  |  |  | v0.6.0: short name for this run's settings, for example terse-prompt or temp-0.7 (1 to 40 letters, digits, '.', '_' or '-'); comparisons show the run as MODEL [NAME]. It changes no request. |
| `--experiment-id` |  |  |  | *(v0.4.0)* optional experiment ID recorded in run lineage. |
| `--parent-experiment-id` |  |  |  | *(v0.4.0)* optional parent experiment ID recorded in run lineage. |

## `openbench runs`

Manage, inspect, verify, resume, and compare experiment runs.

## `openbench runs delete`

Delete stored experiment runs.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `run_ids` | yes |  |  | Run IDs to delete. |
| `--yes` |  |  |  | Delete without interactive confirmation. |
| `--experiments-dir` |  |  |  | Directory holding the experiment runs (default: experiments). |

## `openbench runs list`

List stored experiment runs.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--experiments-dir` |  |  |  | Directory holding the experiment runs (default: experiments). |
| `--status` |  |  |  | List only the runs with this status (for example completed or failed). |
| `--provider` |  |  |  | List only the runs made with this provider. |
| `--model` |  |  |  | List only the runs that used this model. |
| `--dataset` |  |  |  | List only the runs that used this dataset. |
| `--format` |  | `text` | `text`, `json`, `csv`, `markdown` | Output format (default: text). |
| `--group` |  |  |  | *(v0.4.0)* list only the runs of this repeat group. |
| `--wide` |  |  |  | v0.5.0: print the full one-line-per-run format (all scores, origin, dataset). |

## `openbench runs show`

Inspect a specific experiment run.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `run_id` | yes |  |  | Run ID to inspect (run_... or grp_...). |
| `--experiments-dir` |  |  |  | Directory holding the experiment runs (default: experiments). |
| `--format` |  | `text` | `text`, `json` | Output format (default: text). |
| `--item` |  |  |  | v0.6.0: show one task of the run: its prompt, answer and scores, and why each checklist point was kept or missed. |

## `openbench runs verify`

Verify cryptographic SHA-256 artifact checksums and provenance of a run.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `run_id` | yes |  |  | Run ID to verify (run_... or grp_...). |
| `--experiments-dir` |  |  |  | Directory holding the experiment runs (default: experiments). |
| `--format` |  | `text` | `text`, `json` | Output format (default: text). |
| `--quality-checks` |  |  |  | *(v0.4.0)* also run the experiment quality audit (EQ checks). |
| `--audit-output` |  |  |  | *(v0.4.0)* with --quality-checks, write the audit report here (.md or .markdown, .csv, .html or .htm, otherwise JSON). v0.6.0: HTML writes a self-contained audit. |

## `openbench runs resume`

Resume an interrupted or partial provider-executed experiment run.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `run_id` | yes |  |  | Run ID (run_...) or repeat group ID (grp_...) to resume. |
| `--experiments-dir` |  |  |  | Directory holding the experiment runs (default: experiments). |
| `--cache-dir` |  |  |  | Directory for the response cache (default: .openbench_cache). |
| `--api-key-env` |  |  |  | v0.6.0: environment variable holding the API key for an openai_compatible or anthropic run. The name is not stored with a run, so it is required only when the stored endpoint is neither local nor the provider's own API host (default: OPENAI_API_KEY for openai_compatible, ANTHROPIC_API_KEY for anthropic). |
| `--judge-api-key-env` |  |  |  | v0.6.0: environment variable holding the API key of the run's judge model. The name is not stored with a run, so it is required when the judge had a variable of its own and is not local. |
| `--max-cost` |  |  |  | v0.6.0: new cost limit for the run, counting what it has already used (default: the limit it was started with, if any). |
| `--timeout` |  |  |  | v0.6.0: seconds to wait for each reply, of the model and of the judge (default: as the run was started). |
| `--missing-marks` |  |  |  | v0.6.0: ask the run's judge again, but only about answers without a mark. The model isn't asked, and marks that are there stay. Also works for imported and pasted answers. |
| `--judge-model` |  |  |  | v0.6.0: let another judge (NAME or PROVIDER=NAME) mark all answers of the run, and store that as a new run. The model isn't asked, and the first run stays. With --max-cost, the limit is for this judge. |
| `--judge-endpoint` |  |  |  | v0.6.0: with --judge-model, the endpoint of that judge. |
| `--pricing-file` |  |  |  | v0.6.0: with --judge-model, read that judge's token prices from this JSON file. |
| `--yes` |  |  |  | v0.6.1: don't ask "Go on?" when the run may be from somebody else. A script needs this only if the tasks aren't the ones that the run began with, or can't be checked. |

## `openbench runs compare`

Compare two or more experiment runs by their RUN_IDs.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `run_ids` | yes |  |  | Two or more experiment run IDs. |
| `--experiments-dir` |  |  |  | Directory holding the experiment runs (default: experiments). |
| `--output` |  |  |  | Write the comparison to this file (.json, .csv, .md, .html or .htm); default: print it. |
| `--format` |  | `text` | `text`, `json`, `markdown`, `csv`, `html` | Output format (default: infer from --output, otherwise text). v0.6.0: html writes a self-contained report with tokens and estimated cost. |

## `openbench serve`

v0.5.0: read-only local web dashboard for runs, repeat groups and saved reports.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--experiments-dir` |  | `experiments` |  | Directory of runs to read (default: experiments). |
| `--reports-dir` |  |  |  | Directory of saved .json/.html analysis reports. |
| `--host` |  | `127.0.0.1` |  | Address to listen on (default: 127.0.0.1, loopback only). |
| `--port` |  | `8765` |  | Port to listen on (default: 8765; 0 picks a free port). |
| `--allow-remote` |  |  |  | Allow listening on a non-loopback address (exposes your results), and answer under any name. Without it, only localhost and 127.0.0.1 or ::1 get an answer. |
| `--open` |  |  |  | Open the dashboard in your default browser. |

## `openbench suite`

v0.6.0: Keep a test in a file, run it the same way every time and compare its models.

## `openbench suite run`

v0.6.0: Ask every model of the test all of its tasks, and say which did better.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `suite_file` | yes |  |  | v0.6.0: The test file (JSON, or YAML with the config extra). |
| `--dry-run` |  |  |  | v0.6.0: Show the requests, the judge calls, the highest cost and who gets the tasks, then stop. Nothing is sent. |
| `--yes` |  |  |  | v0.6.0: Don't ask "Go on?" when the cost isn't known. Also says that a key may go where the test file sends it. A script needs it for that when the address isn't the provider's own. |
| `--allow-outside` |  |  |  | v0.6.0: Take paths in the test file that lead out of its folder. Without it, the command stops and names the path. Look at the file first if someone else made it. |
| `--go-on` |  |  |  | v0.6.0: Finish a run that didn't say how it ended, for example because the computer went off. Make sure that it isn't still running in another window: both would then be paid for. |
| `--restart` |  |  |  | v0.6.0: Ask every model everything again, also if the last run was stopped. Without it, a stopped run is finished, and its answers aren't asked for again. |
| `--concurrency` |  | `1` |  | v0.6.0: Requests at the same time (default: 1). |
| `--timeout` |  |  |  | v0.6.0: Seconds to wait for one reply (default: 30). The judge gets as long, and never less than 30, unless the test file gives it a timeout_seconds of its own. |
| `--max-requests-per-minute` |  |  |  | v0.6.0: Upper limit on requests per minute, for each model. |
| `--use-cache` |  |  |  | v0.6.0: Take stored answers where there are any. By default the models are asked again, because a stored answer can't show that a model changed. |
| `--cache-dir` |  |  |  | v0.6.0: Directory of the stored answers, for --use-cache. |
| `--experiments-dir` |  |  |  | v0.6.0: Directory for the stored runs (default: experiments). |

## `openbench suite report`

v0.6.0: Compare the models of the test's last run. Calls no model.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `suite_file` | yes |  |  | v0.6.0: The test file. |
| `--allow-outside` |  |  |  | v0.6.0: Take paths in the test file that lead out of its folder. Without it, the command stops and names the path. Look at the file first if someone else made it. |
| `--experiments-dir` |  |  |  | v0.6.0: Directory of the stored runs (default: experiments). |
| `--output` |  |  |  | v0.6.0: Write the report to this file instead of stdout. |
| `--overwrite` |  |  |  | v0.6.0: Replace the --output file even if this command didn't make it. Files that the command reads are never replaced. |
| `--format` |  |  | `markdown`, `json`, `html` | v0.6.0: Report format. Default: chosen from the --output extension (.html/.htm, .json), otherwise markdown. |

## `openbench suite check`

v0.6.0: Fail if a model of the last run is worse than the baseline. Calls no model.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `suite_file` | yes |  |  | v0.6.0: The test file. It has to name a baseline. |
| `--not-settled` |  |  | `ok`, `fail` | v0.6.0: What to do when the tasks don't settle it: 'ok' exits with 0, 'fail' with 1. Default: exit code 3. Missing answers, or marks that matter, never count as ok. |
| `--allow-outside` |  |  |  | v0.6.0: Take paths in the test file that lead out of its folder. Without it, the command stops and names the path. Look at the file first if someone else made it. |
| `--experiments-dir` |  |  |  | v0.6.0: Directory of the stored runs (default: experiments). |
| `--format` |  | `text` | `text`, `json` | v0.6.0: Output format. |

## `openbench validate-dataset`

Validate a JSONL dataset file or directory of JSONL files.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `dataset_path` | yes |  |  | Path to a JSONL dataset file or directory. |
| `--quality-checks` |  |  |  | *(v0.4.0)* also run the read-only dataset quality audit (exit 1 only for error findings). |
| `--output` |  |  |  | *(v0.4.0)* with --quality-checks, write the audit report to this file. |
| `--format` |  |  | `json`, `markdown`, `csv`, `html` | *(v0.4.0)* with --quality-checks, override the format inferred from --output (.md or .markdown for Markdown, .csv for CSV, .html or .htm for HTML, otherwise JSON). v0.6.0: HTML writes a self-contained audit. |
| `--near-duplicate-threshold` |  | `0.85` |  | *(v0.4.0)* DQ003 Jaccard threshold. |
| `--metrics` |  |  |  | *(v0.4.0)* metric names to check (DQ008). |
| `--near-duplicate-method` |  | `lexical` | `lexical`, `semantic` | v0.5.0: 'semantic' adds an embedding pass that finds paraphrases (needs the 'semantic' extra). |
| `--embedding-model` |  | `sentence-transformers/all-MiniLM-L6-v2` |  | v0.5.0: local sentence-transformers model for --near-duplicate-method semantic. |
| `--semantic-threshold` |  | `0.9` |  | v0.5.0: cosine threshold for semantic DQ003. |

## `openbench verdict`

v0.6.0: Say which model did better on your tasks, which are tied, or that it isn't settled yet.

| Argument | Required | Default | Choices | Help |
| :--- | :---: | :--- | :--- | :--- |
| `--runs` | yes |  |  | v0.6.0: Two or more run IDs (run_...) or repeat group IDs (grp_...). |
| `--gap` |  |  |  | v0.6.0: The smallest difference in solved tasks that matters to you, between 0 and 1. 0.1 is 10 percentage points. Needed; there is no default. |
| `--metric` |  | `checklist_solved` |  | v0.6.0: The metric that says solved or not solved (default: checklist_solved). |
| `--review` |  |  |  | v0.6.0: The report.json that `openbench review report` wrote for these runs, to show how people checked the judge and the corrected rates. |
| `--people` |  |  |  | v0.6.0: The same report.json, to decide by people's marks alone, without a judge. A judge's marks on these runs aren't used then. |
| `--pricing-file` |  |  |  | v0.6.0: JSON file with token prices keyed by model name, to use in place of the prices stored with the runs. It needs an entry for every model. |
| `--alpha` |  | `0.05` |  | v0.6.0: Error rate of the tests (default: 0.05). |
| `--resamples` |  | `10000` |  | v0.6.0: Bootstrap resamples for the intervals (default: 10000). |
| `--seed` |  | `0` |  | v0.6.0: Seed for the resampling (default: 0). |
| `--experiments-dir` |  |  |  | v0.6.0: Directory of the stored runs (default: experiments). |
| `--output` |  |  |  | v0.6.0: Write the report to this file instead of stdout. |
| `--overwrite` |  |  |  | v0.6.0: Replace the --output file even if this command didn't make it. Files that the command reads are never replaced. |
| `--format` |  |  | `markdown`, `json`, `html` | v0.6.0: Report format. Default: chosen from the --output extension (.html/.htm, .json), otherwise markdown. |
