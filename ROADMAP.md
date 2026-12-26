# OpenBench AI roadmap: v0.6.0

> **Status: in progress.** v0.5.2 is the current release. Most v0.6.0 pieces are on `main` and listed under "Unreleased" in the [changelog](CHANGELOG.md); the progress table below shows what has landed. This page describes what v0.6.0 will do at least; more can still be added as the work goes on. There are no dates: work lands when it meets its gate. Tell us what you would use in the [v0.6.0 ideas discussion](https://github.com/lakshaychhaba0001-sys/openbench-ai/discussions/153).

**Goal:** OpenBench AI should tell you which model gets your real task done, at what cost and in how much time. You bring examples of your own work and say what a good answer must do. OpenBench runs the models, marks the answers, checks the marks against people, and tells you when it doesn't know yet.

v0.5.0 answers the questions a team with a benchmark faces: which model to ship, how many questions are enough, and whether a judge or a dataset can be trusted. v0.6.0 adds the questions that come next:

- Which model should I use for *my* kind of work, and is the more expensive one worth it?
- What did this comparison cost in tokens, money and time?
- How do I evaluate work that has no answer key?
- Can I get the same answer while paying for fewer model calls?
- Which prompt or setting is better, not only which model?
- Did the model get worse since last week?

These principles stay fixed:
- The core install has no runtime dependencies.
- Every number carries its provenance.
- The tool never claims more than the statistics support.
- Prices are never built in. Cost is computed only from prices you supply.

Six are new for v0.6.0:
- **Judged by the goal, not the wording.** An answer counts when it does what the task needs, even when it is worded differently from an example.
- **An AI judge is checked against people** before its marks are relied on.
- **"Not settled yet" is an answer.** The tool never calls two models equal only because it found no difference.
- **Spend the least that answers the question.** Anything that calls a model shows the expected cost first and reuses stored answers.
- **Honest with small numbers.** With three tasks, the report says what three tasks can and cannot show.
- **Private by default.** Your own tasks stay on your machine and go only to the provider you chose.

Everything new is opt-in, and v0.5.0 commands, runs, reports and APIs keep working.

## Themes

| # | Theme | What users get | Related issues |
| --- | --- | --- | --- |
| 1 | **Which model for my work?** | One command that runs your tasks on several models and gives a verdict: better, tied, or not settled yet, with cost and time beside it, and how many more tasks would settle it | |
| 2 | **Count the cost** | Tokens, cost and time in every comparison and on the dashboard; budget caps, sampling, and a dry run that shows the estimate before anything is spent | |
| 3 | **Tasks without an answer key** | Checklists with marks for each point, must-pass points and a quote for each mark; marking in the terminal or in files that hide which model wrote an answer; a check of the judge against those people; records that accept any of several answers | [#69](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/69), [#67](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/67), [#79](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/79), [#92](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/92) |
| 4 | **Spend less to learn the same** | Small pilots that feed the sample-size planner; stopping early once the answer is clear; stored answers reused everywhere | |
| 5 | **Compare more than models** | Prompts, settings and reasoning effort compared with the same statistics as models; multi-turn tasks | [#70](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/70) |
| 6 | **Evaluation as a routine** | One suite file; a baseline check that fails CI when a model gets worse; trends over time; native Anthropic and Gemini adapters; import from the Hugging Face Hub; clustered intervals, Bradley–Terry ratings and ranking against a baseline; HTML for every report; a leaderboard page | [#71](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/71), [#72](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/72), [#73](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/73), [#89](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/89), [#90](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/90), [#91](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/91), [#93](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/93) |
| 7 | **First five minutes** | The built-in datasets and examples shipped inside the package; setup and self-check commands | [#84](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/84), [#85](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/85), [#86](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/86), [#87](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/87), [#94](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/94) |

Themes 1–3 are the core of the release. Two items are conditional:

- Stopping early ships only if its method passes a calibration study, like every statistical method in v0.5.0.
- Agent and tool-use tasks follow the multi-turn design and may move to a later release.

**Out of scope:**
- a hosted service;
- training or fine-tuning;
- model serving;
- a built-in price list;
- any required dependency in the core install.

## Order of work

The stages run in order, and each one ends with something usable. There are no fixed dates.

| Stage | Main work | Ends when |
| --- | --- | --- |
| **1. Cost foundations** | Pricing input, reasoning tokens, sampling, dry run, budget cap, cost columns in comparisons and rankings | A two-model comparison shows quality and cost with intervals |
| **2. Open-ended tasks** | Tasks without a sample answer, checklists, rubric judge, blind marking, any-of references | A task set with no answer key can be scored three ways |
| **3. Which model for my work?** | The guided workflow and its recommendation report | A person with three tasks and three models gets an honest recommendation |
| **4. Smarter spending and variants** | Pilot-then-plan, early stopping, prompts and settings as named variants | A comparison stops early with a valid result |
| **5. Routine for a lab** | Suite file, baseline check, trends, new adapters, Hub import, multi-turn tasks | A lab can run one command in CI |
| **6. Harden and release** | Independent review of the new statistics, documentation, release candidate | Every release gate is green on GitHub Actions |

## Progress

On `main` so far (not yet released). The [changelog](CHANGELOG.md) has every piece with its details:

| Theme | Landed |
| --- | --- |
| 1. Which model for my work? | `openbench pick` with a plan and a cost limit, a verdict report that says "better", "tied" or "not settled yet", tasks as plain text files, and `openbench paste` for people without an API key |
| 2. Count the cost | Token prices on the command line or from a `--pricing-file`, a dry run and a cost limit that also count the judge ([#423](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/423), [#455](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/455)), cost for each solved task, the difference in cost between two models with a range, where prices came from ([#422](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/422)), reasoning tokens, `run --limit` ([#275](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/275)), and tokens, cost and time in `runs show`, `runs compare`, `analyze`, the verdict and the dashboard ([#403](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/403)) |
| 3. Tasks without an answer key | Tasks with a checklist and no sample answer, a judge that marks each point and quotes the answer, checklist drafts, blind marking by people in the terminal, choosing the better of two answers the same way (`preferences mark`), a check of the judge against them, a verdict from people's marks alone, `number_match` and `field_match`, the rubric judge `llm_judge` ([#69](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/69)), judge criteria presets ([#67](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/67), [#402](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/402)), the `regex_match` metric ([#79](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/79)), and accepted answers for `exact_match` and `accuracy` |
| 4. Spend less to learn the same | Stored answers reused when a model is added, runs that stop and go on without paying twice, also when a judge fails, `pick --looks` that stops a comparison as soon as a planned look settles it, and `plan` that takes the disagreement rate from pilot runs ([#60](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/60)) and shows what they cost |
| 5. Compare more than models | Named variants of one model ([#419](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/419)), `--reasoning-effort` ([#420](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/420)), `--system-prompt`, `--system-prompt-file`, `--temperature` and `--max-tokens` |
| 6. Evaluation as a routine | A suite file with `suite run`, `suite report` and `suite check`, which fails a build when a model got worse, with a GitHub Actions example ([#425](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/425)); a results page from your own runs ([#93](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/93)); a trend of one model's score and cost on the dashboard ([#362](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/362)); answers from other tools; import from the Hugging Face Hub ([#410](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/410)); clustered intervals ([#90](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/90)); ranking against a baseline ([#71](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/71)); faster ranking ([#73](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/73)); native Anthropic and Gemini adapters ([#282](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/282), [#285](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/285)); Bradley–Terry ratings for blind preferences ([#91](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/91)); HTML for more reports ([#404](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/404), [#398](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/398), [#432](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/432)); a Docker image ([#89](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/89), released in v0.5.1) |
| 7. First five minutes | `openbench init` with a first test that runs without a key ([#424](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/424)), `openbench doctor`, the built-in datasets inside the installed package ([#284](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/284)), commands listed in groups, two step-by-step guides, a guide for two models on your own computer, an installable example plugin ([#75](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/75)), help text for the options of every command, issue forms ([#85](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/85)), test coverage in CI ([#86](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/86)), type checks (in progress, [#94](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/94)), and Dependabot for the workflows ([#87](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/87), released in v0.5.1) |

The built-in catalog has also grown from 200 to 297 records: harder mathematics, refusal and over-refusal examples, Hindi, Gujarati and Telugu items, a customer support starter set with checklists, and a maths set with marks for each step ([#81](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/81), [#82](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/82), [#83](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/83)).

Still open: whole conversations ([#70](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/70), design first), random samples with `run --sample` ([#279](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/279)), and an opt-in metric that runs the code a model wrote ([#92](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/92)).

## Release gates

v0.6.0 ships only when all of these pass on GitHub Actions:

- **No breaking changes:** v0.5.0 commands, public Python names, run directories, datasets and scores keep working. The few exceptions are safety fixes, and the changelog names each one.
- **Dependencies:** the core install stays dependency-free; new libraries live in optional extras.
- **Checked statistics:** every new statistical method has reference tests, a committed calibration or coverage study, and a methodology section.
- **Determinism:** analysis output is identical across Python 3.10–3.13 and across Linux, Windows and macOS.
- **Security:** the whole program has had a security read and its findings are fixed; secrets are scrubbed everywhere, HTML output is escaped, local pages listen on localhost only, and plugins are documented as trusted code.
- **Real models:** the weekly real-model workflow has passed three times in a row.
- **Cost honesty:** every cost figure names its price source and says whether tokens were reported by the provider or estimated.
- **Spending safety:** when prices are known, nothing calls a paid provider without showing the estimate first, and a budget cap is never exceeded.

## How to help

The base of this release was built by the maintainer, because its formats and statistics need one owner. Claimed issues stay with the people who claimed them. There is plenty to do:

- [`good first issue`](https://github.com/lakshaychhaba0001-sys/openbench-ai/labels/good%20first%20issue): small, well-scoped tasks with pointers to the code. Comment on the issue to claim it before you start.
- [`help wanted`](https://github.com/lakshaychhaba0001-sys/openbench-ai/labels/help%20wanted): larger features. Please comment with your plan before starting, so we can agree on the design.
- The [v0.6.0 ideas discussion](https://github.com/lakshaychhaba0001-sys/openbench-ai/discussions/153): say which themes you would use and what is missing.

Other questions and ideas are welcome in [Discussions](https://github.com/lakshaychhaba0001-sys/openbench-ai/discussions). This roadmap is updated as stages close.

## Later

These come after the pieces above are in use, in small steps and without dates: whole conversations and agents; one line of work at a time, such as maths, explaining, pulling out facts and writing; estimating a large task from a tested part, if our own trial shows that it works; then images, 3D and video.

## Earlier releases

v0.5.0 delivered all six of its themes: any model through one OpenAI-compatible adapter, ranking and sample-size planning, a measurable LLM judge, benchmark import and audits, HTML reports with a local dashboard, and plugins. The [changelog](CHANGELOG.md) has the details.
