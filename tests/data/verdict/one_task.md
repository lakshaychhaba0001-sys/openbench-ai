# Model verdict

**model-b solved this task, and model-a didn't.** One task can't show which model is better. Add similar ones, such as last week's and next week's version of it: from 6 tasks on, a large difference can show.

1 task compared, scored by checklist_solved.

## What each model kept and missed

### support_000

I was charged twice for order 1000. When do I get the second payment back?

| Point of the checklist | model-b | model-a |
|---|---|---|
| Says what the shop will do next | kept | kept |
| Gives the time as 5 to 7 working days | kept | missed |
| Polite and easy to read | kept | missed |
| Must not: Promises something the policy doesn't allow | kept | kept |
| Task solved | yes, 6 of 6 marks | no, 3 of 6 marks |

A task isn't solved if a point with "Must" or "Must not" is broken, whatever the marks.

## The models

| Model | Solved | Marks | Cost per task | Typical time |
|---|---|---|---|---|
| model-b | yes | 100% | 0.0036 USD | 2.60 s |
| model-a | no | 50% | 0.0018 USD | 1.40 s |

- The judge cost 0.0005 USD for all answers of model-b, 0.0005 USD for all answers of model-a. That comes on top of the costs above.
- Costs come from the prices you gave, not from an invoice. Typical time is the median per answer.

## How the judge was checked

Judge: example/judge-1. This judge hasn't been checked against people. To check it, mark some of the answers yourself:

```bash
openbench review create --runs run_b1 run_a1 --output review
```

## Details for checking

### Where the numbers come from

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
| run_a1 | run_a1/evaluation.json | 0000000000000000000000000000000000000000000000000000000000000000 |
| run_b1 | run_b1/evaluation.json | 0000000000000000000000000000000000000000000000000000000000000000 |

SHA-256 checksums show that files match recorded checksums. They do not prove that results are factually correct, that a model produced them, or who produced them.

[Reading guide](https://lakshaychhaba0001-sys.github.io/openbench-ai/reading_a_report/) · [Glossary](https://lakshaychhaba0001-sys.github.io/openbench-ai/glossary/)
