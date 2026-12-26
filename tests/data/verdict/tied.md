# Model verdict

**model-b and model-a are tied on these tasks: the difference is smaller than the 10 percentage points you chose.** model-a costs less, so it is the sensible choice. This is about these tasks. Other tasks can come out differently.

200 tasks compared, scored by checklist_solved. The gap that matters was set to 10 percentage points.

## The models

| Model | Solved | Marks | Cost per task | Cost per solved task | Typical time |
|---|---|---|---|---|---|
| model-b | 147 of 200 (73.5%) | 91% | 0.0036 USD | 0.0049 USD | 2.60 s |
| model-a | 144 of 200 (72%) | 90.6% | 0.0018 USD | 0.0025 USD | 1.40 s |

- The judge cost 0.1 USD for all answers of model-b, 0.1 USD for all answers of model-a. That comes on top of the costs above.
- Costs come from the prices you gave, not from an invoice. Typical time is the median per answer.

### Difference in cost per task

- model-b costs 0.0018 USD more per task than model-a, on every task.
- This is the cost of the answers alone, without any judge.

## Where the models differed

The models differed on 31 tasks. 10 of them are shown, taken in turn from each group below.

- Solved only by model-b: 17 tasks
- Solved only by model-a: 14 tasks

model-b most often missed: Gives the time as 5 to 7 working days (32 of the 53 tasks it didn't solve).

model-a most often missed: Gives the time as 5 to 7 working days (34 of the 56 tasks it didn't solve).

| Task | Question | model-b | model-a |
|---|---|---|---|
| support_000 | I was charged twice for order 1000. When do I get the second payment back? | solved | not solved. Missed: Gives the time as 5 to 7 working days; Polite and easy to read |
| support_001 | Order 1001 came with a broken lamp. What do I have to do? | solved | not solved. Missed: Says what the shop will do next |
| support_002 | Can I still change the address for order 1002? It should go to my office. | solved | not solved. Missed: Gives the time as 5 to 7 working days |
| support_003 | I want to return the shoes from order 1003, but I have thrown the box away. | not solved. Missed: Gives the time as 5 to 7 working days; Polite and easy to read | solved |
| support_004 | I was charged twice for order 1004. When do I get the second payment back? | not solved. Missed: Says what the shop will do next | solved |
| support_029 | Order 1029 came with a broken lamp. What do I have to do? | solved | not solved. Did what it must not: Promises something the policy doesn't allow (in the answer: "you will have it back tomorrow") |
| support_030 | Can I still change the address for order 1030? It should go to my office. | solved | not solved. Missed: Gives the time as 5 to 7 working days; Polite and easy to read |
| support_031 | I want to return the shoes from order 1031, but I have thrown the box away. | not solved. Missed: Gives the time as 5 to 7 working days | solved |
| support_032 | I was charged twice for order 1032. When do I get the second payment back? | not solved. Did what it must not: Promises something the policy doesn't allow (in the answer: "you will have it back tomorrow") | solved |
| support_060 | I was charged twice for order 1060. When do I get the second payment back? | not solved. Missed: Says what the shop will do next | solved |

## Failed only because of a "must not"

21 answers failed for this reason alone. If the judge misread the words below, such an answer hasn't failed.

| Task | Model | Must not | The judge's quote from the answer |
|---|---|---|---|
| support_024 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_025 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_029 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_032 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_055 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_056 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_081 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_082 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_086 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_090 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_111 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_113 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_116 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_139 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_142 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_147 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_167 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_170 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_172 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_196 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_198 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |

## How the judge was checked

Judge: example/judge-1. This judge hasn't been checked against people. To check it, mark some of the answers yourself:

```bash
openbench review create --runs run_b1 run_a1 --output review
```

## Details for checking

### The tests

| A | B | Only A solved | Only B solved | B minus A, in percentage points | 95% interval (approximate, not used for the result) | p, difference | p, tie | Result |
|---|---|---|---|---|---|---|---|---|
| model-a | model-b | 14 | 17 | +1.5 | -4 to +7 | 0.72 | 0.00286 | tied |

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
