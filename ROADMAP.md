# OpenBench AI roadmap

> v0.6.0 is out. This page says what it can do, what is still open, and where OpenBench AI could go from here. The last part is a vision, not a promise: it has no dates and no version numbers, and what people ask for changes it. Tell us what you would use in the [ideas discussion](https://github.com/lakshaychhaba0001-sys/openbench-ai/discussions/153).

**Goal:** OpenBench AI tells you which model gets your real task done, at what cost and in how much time. You bring examples of your own work and say what a good answer must do. OpenBench runs the models, marks the answers, checks the marks against people, and tells you when it doesn't know yet.

## Principles

- **Judged by the goal, not the wording.** An answer counts when it does what the task needs, even when it is worded differently from an example.
- **"Not settled yet" is an answer.** The tool never claims more than the statistics support, and never calls two models equal only because it found no difference.
- **An AI judge is checked against people** before its marks are relied on.
- **Spend the least that answers the question.** Anything that calls a model shows the expected cost first and reuses stored answers. Prices are never built in: cost is computed only from prices you supply.
- **Honest with small numbers.** With three tasks, the report says what three tasks can and cannot show.
- **Private by default.** Your own tasks stay on your machine and go only to the provider you chose.
- **Every number says where it comes from.**
- **The core install has no runtime dependencies.**

## What v0.6.0 brought

The [changelog](CHANGELOG.md) has every piece with its details.

| Question | What is there |
| --- | --- |
| Which model for my work? | `openbench pick` with a plan and a cost limit, a verdict report that says "better", "tied" or "not settled yet", tasks as plain text files, and `openbench paste` for people without an API key |
| Count the cost | Token prices on the command line or from a `--pricing-file`, a dry run and a cost limit that also count the judge ([#423](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/423), [#455](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/455)), cost for each solved task, the difference in cost between two models with a range, where prices came from ([#422](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/422)), reasoning tokens, `run --limit` ([#275](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/275)), and tokens, cost and time in `runs show`, `runs compare`, `analyze`, the verdict and the dashboard ([#403](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/403)) |
| Tasks without an answer key | Tasks with a checklist and no sample answer, a judge that marks each point and quotes the answer, checklist drafts, blind marking by people in the terminal, choosing the better of two answers the same way (`preferences mark`), a check of the judge against them, a verdict from people's marks alone, `number_match` and `field_match`, the rubric judge `llm_judge` ([#69](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/69)), judge criteria presets ([#67](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/67), [#402](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/402)), the `regex_match` metric ([#79](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/79)), and accepted answers for `exact_match` and `accuracy` |
| Spend less to learn the same | Stored answers reused when a model is added, runs that stop and go on without paying twice, also when a judge fails, `pick --looks` that stops a comparison as soon as a planned look settles it, and `plan` that takes the disagreement rate from pilot runs ([#60](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/60)) and shows what they cost |
| Compare more than models | Named variants of one model ([#419](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/419)), `--reasoning-effort` ([#420](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/420)), `--system-prompt`, `--system-prompt-file`, `--temperature` and `--max-tokens` |
| Evaluation as a routine | A suite file with `suite run`, `suite report` and `suite check`, which fails a build when a model got worse, with a GitHub Actions example ([#425](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/425)); a results page from your own runs ([#93](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/93)); a trend of one model's score and cost on the dashboard ([#362](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/362)); answers from other tools; import from the Hugging Face Hub ([#410](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/410)); clustered intervals ([#90](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/90)); ranking against a baseline ([#71](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/71)); faster ranking ([#73](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/73)); native Anthropic and Gemini adapters ([#282](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/282), [#285](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/285)); Bradley–Terry ratings for blind preferences ([#91](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/91)); HTML for more reports ([#404](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/404), [#398](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/398), [#432](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/432)); a Docker image ([#89](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/89)) |
| First five minutes | `openbench init` with a first test that runs without a key ([#424](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/424)), `openbench doctor`, the built-in datasets inside the installed package ([#284](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/284)), commands listed in groups, two step-by-step guides, a guide for two models on your own computer, an installable example plugin ([#75](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/75)), help text for the options of every command, issue forms ([#85](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/85)), test coverage in CI ([#86](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/86)), type checks for a part of the code ([#94](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/94)), and Dependabot for the workflows ([#87](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/87)) |

The built-in catalog has also grown from 200 to 297 records: harder mathematics, refusal and over-refusal examples, Hindi, Gujarati and Telugu items, a customer support starter set with checklists, and a maths set with marks for each step ([#81](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/81), [#82](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/82), [#83](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/83)).

## Still open

You can join in on any of these:

- **Whole conversations.** A test of a chat with several turns, not only of one answer. The design is being discussed in [#70](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/70).
- **Random samples:** `run --sample` asks a random part of a dataset ([#279](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/279)).
- **Running the code a model wrote**, as an opt-in metric ([#92](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/92)). It has to be safe first.
- **Type checks** for the rest of the code ([#94](https://github.com/lakshaychhaba0001-sys/openbench-ai/issues/94)).

## Where it could go

- **Agents:** models that use tools and take many steps, after whole conversations.
- **One line of work at a time,** such as maths, explaining, pulling out facts and writing, each with good tasks and a checked way to mark them.
- **Estimating a large task from a tested part,** if our own trial shows that it works. [What it must pass first](docs/estimating_a_big_task.md).
- **More than text:** images, 3D and video.

Not planned here: training or fine-tuning, serving models, a built-in price list, and any required dependency in the core install.

## What every release must pass

A release ships only when all of these hold:

- **No breaking changes:** commands, public Python names, run directories, datasets and scores of earlier versions keep working. The few exceptions are for safety, or refuse a setting that used to be ignored without a word, and the changelog names each one.
- **Dependencies:** the core install stays dependency-free; new libraries live in optional extras.
- **Checked statistics:** every new statistical method has reference tests, a committed calibration or coverage study, and a methodology section.
- **Determinism:** analysis output is identical across Python 3.10–3.13 and across Linux, Windows and macOS.
- **Security:** the whole program has had a security read and its findings are fixed; secrets are scrubbed everywhere, HTML output is escaped, local pages listen on localhost only, and plugins are documented as trusted code.
- **Real models:** the weekly real-model workflow has passed three times in a row.
- **Cost honesty:** every cost figure names its price source and says whether tokens were reported by the provider or estimated.
- **Spending safety:** when prices are known, nothing calls a paid provider without showing the estimate first, and a budget cap is never exceeded.

## How to help

- [`good first issue`](https://github.com/lakshaychhaba0001-sys/openbench-ai/labels/good%20first%20issue): small, well-scoped tasks with pointers to the code. Comment on the issue to claim it before you start.
- [`help wanted`](https://github.com/lakshaychhaba0001-sys/openbench-ai/labels/help%20wanted): larger features. Please comment with your plan before starting, so we can agree on the design.
- The [ideas discussion](https://github.com/lakshaychhaba0001-sys/openbench-ai/discussions/153): say what you would use and what is missing.

Claimed issues stay with the people who claimed them. Other questions and ideas are welcome in [Discussions](https://github.com/lakshaychhaba0001-sys/openbench-ai/discussions).
