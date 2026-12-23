# Model verdict

> **Test data: model-a (mock), model-b (mock) used the mock provider, which is not a real model. This result says nothing about real models.**

**These runs can't be compared: they share fewer than two tasks.** This is about these tasks. Other tasks can come out differently.

0 tasks compared, scored by checklist_solved. The gap that matters was set to 10 points.

## The models

| Model | Run | Tasks with a result |
|---|---|---|
| model-a (mock) | run_a1 | 10 |
| model-b (mock) | run_b1 | 10 |

- Left out for model-a (mock): 10 tasks without a result.
- Left out for model-b (mock): 10 tasks without a result.

## How the judge was checked

Judge: example/judge-1.

This judge hasn't been checked against people.

## Warnings

- Arm 'model-a (mock)' uses the mock provider; results do not represent a real model. (mock_provider)
- Arm 'model-b (mock)' uses the mock provider; results do not represent a real model. (mock_provider)
- 20 of 20 tasks were left out, because at least one model has no result for them. If a model tends to fail on harder tasks, that flatters it. (tasks_left_out)
- The runs don't cover one shared set of tasks: model-a (mock) lacks 10, model-b (mock) lacks 10. (tasks_not_in_every_run)

## Provenance

| Field | Value |
|---|---|
| OpenBench version | 0.6.0 |
| Python | 3.12.0 |
| Platform | Example |
| Generated at | 2026-12-23T18:00:00+00:00 |
| Analysis seed | 0 |
| Parameters SHA-256 | 62b1e0332e02c317b15ed9940cea4ff64f08da371e16d9ff1969ea1b008bd69b |
| Provider calls | 0 |

| Run | File | SHA-256 |
|---|---|---|
| run_a1 | experiments/run_a1/evaluation.json | 0000000000000000000000000000000000000000000000000000000000000000 |
| run_b1 | experiments/run_b1/evaluation.json | 0000000000000000000000000000000000000000000000000000000000000000 |

SHA-256 checksums show that files match recorded checksums. They do not prove that results are factually correct, that a model produced them, or who produced them.

[Reading guide](https://lakshaychhaba0001-sys.github.io/openbench-ai/reading_a_report/) · [Glossary](https://lakshaychhaba0001-sys.github.io/openbench-ai/glossary/)
