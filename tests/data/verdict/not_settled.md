# Model verdict

**Not settled yet.** model-b solved 3 more of 20 tasks, which could still be luck. Roughly 220 more tasks would be needed to settle a gap of 10 percentage points. This is about these tasks. Other tasks can come out differently.

20 tasks compared, scored by checklist_solved. The gap that matters was set to 10 percentage points.

## The models

| Model | Solved | Marks | Cost per task | Cost per solved task | Typical time |
|---|---|---|---|---|---|
| model-b | 17 of 20 (85%) | 93.3% | 0.0036 USD | 0.00424 USD | 2.60 s |
| model-a | 14 of 20 (70%) | 89.2% | 0.0018 USD | 0.00257 USD | 1.40 s |

- The judge cost 0.01 USD for all answers of model-b, 0.01 USD for all answers of model-a. That comes on top of the costs above.
- Costs come from the prices you gave, not from an invoice. Typical time is the median per answer.

### Difference in cost per task

- model-b costs 0.0018 USD more per task than model-a, on every task.
- This is the cost of the answers alone, without any judge.

## What more tasks would settle

- Tasks so far: 20. More tasks needed: roughly 220.
- What needs that many: confirming a tie between models that do equally well, with a gap of 10 percentage points.
- This assumes that the models keep disagreeing on about 27.3% of tasks. Such a test then gives an answer about 4 times out of 5.
- Add them in one go. Testing again after every few tasks finds a better model by luck too often.

## Where the models differed

The models differed on 5 tasks.

- Solved only by model-b: 4 tasks
- Solved only by model-a: 1 task

model-a most often missed: Gives the time as 5 to 7 working days (4 of the 6 tasks it didn't solve).

| Task | Question | model-b | model-a |
|---|---|---|---|
| support_000 | I was charged twice for order 1000. When do I get the second payment back? | solved | not solved. Missed: Gives the time as 5 to 7 working days; Polite and easy to read |
| support_003 | I want to return the shoes from order 1003, but I have thrown the box away. | solved | not solved. Missed: Says what the shop will do next |
| support_006 | Can I still change the address for order 1006? It should go to my office. | solved | not solved. Missed: Gives the time as 5 to 7 working days |
| support_009 | Order 1009 came with a broken lamp. What do I have to do? | solved | not solved. Missed: Gives the time as 5 to 7 working days |
| support_012 | I was charged twice for order 1012. When do I get the second payment back? | not solved. Missed: Gives the time as 5 to 7 working days; Polite and easy to read | solved |

## Failed only because of a "must not"

1 answer failed for this reason alone. If the judge misread the words below, such an answer hasn't failed.

| Task | Model | Must not | The judge's quote from the answer |
|---|---|---|---|
| support_014 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |

## How the judge was checked

Judge: example/judge-1. This judge hasn't been checked against people. To check it, mark some of the answers yourself:

```bash
openbench review create --runs run_b1 run_a1 --output review
```

## Warnings

- Only 20 tasks were compared, so only a large gap can show.

## Details for checking

### The tests

| A | B | Only A solved | Only B solved | B minus A, in percentage points | 95% interval (approximate, not used for the result) | p, difference | p, tie | Result |
|---|---|---|---|---|---|---|---|---|
| model-a | model-b | 1 | 4 | +15 | -5 to +35 | 0.375 | 0.749 | not settled |

Difference: exact paired (McNemar) test. Tie: exact equivalence test with the gap of 10 percentage points. Both are Holm-adjusted for the number of pairs and count at or below 0.05. The interval is for one pair alone, so it can point another way than the result.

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
