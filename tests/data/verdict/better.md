# Model verdict

**model-b solved more of these tasks: 48 of 60, against 33 for model-a.** That is more than luck would explain. This is about these tasks. Other tasks can come out differently.

60 tasks compared, scored by checklist_solved. The gap that matters was set to 10 percentage points.

To be surer, run the models once more on new tasks and see whether the lead holds.

## The models

| Model | Solved | Marks | Cost per task | Cost per solved task | Typical time |
|---|---|---|---|---|---|
| model-b | 48 of 60 (80%) | 92.8% | 0.0036 USD | 0.0045 USD | 2.60 s |
| model-a | 33 of 60 (55%) | 84.4% | 0.0018 USD | 0.00327 USD | 1.40 s |

- The judge cost 0.03 USD for all answers of model-b, 0.03 USD for all answers of model-a. That comes on top of the costs above.
- Costs come from the prices you gave, not from an invoice. Typical time is the median per answer.

### Difference in cost per task

- model-b costs 0.0018 USD more per task than model-a, on every task.
- This is the cost of the answers alone, without any judge.

## Where the models differed

The models differed on 23 tasks. 10 of them are shown, taken in turn from each group below.

- Solved only by model-b: 19 tasks
- Solved only by model-a: 4 tasks

model-b most often missed: Gives the time as 5 to 7 working days (7 of the 12 tasks it didn't solve).

model-a most often missed: Gives the time as 5 to 7 working days (16 of the 27 tasks it didn't solve).

| Task | Question | model-b | model-a |
|---|---|---|---|
| support_000 | I was charged twice for order 1000. When do I get the second payment back? | solved | not solved. Missed: Gives the time as 5 to 7 working days; Polite and easy to read |
| support_001 | Order 1001 came with a broken lamp. What do I have to do? | solved | not solved. Missed: Says what the shop will do next |
| support_002 | Can I still change the address for order 1002? It should go to my office. | solved | not solved. Missed: Gives the time as 5 to 7 working days |
| support_003 | I want to return the shoes from order 1003, but I have thrown the box away. | not solved. Missed: Gives the time as 5 to 7 working days; Polite and easy to read | solved |
| support_009 | Order 1009 came with a broken lamp. What do I have to do? | solved | not solved. Did what it must not: Promises something the policy doesn't allow (in the answer: "you will have it back tomorrow") |
| support_010 | Can I still change the address for order 1010? It should go to my office. | solved | not solved. Missed: Gives the time as 5 to 7 working days; Polite and easy to read |
| support_011 | I want to return the shoes from order 1011, but I have thrown the box away. | solved | not solved. Missed: Says what the shop will do next |
| support_020 | I was charged twice for order 1020. When do I get the second payment back? | not solved. Did what it must not: Promises something the policy doesn't allow (in the answer: "you will have it back tomorrow") | solved |
| support_037 | Order 1037 came with a broken lamp. What do I have to do? | not solved. Missed: Gives the time as 5 to 7 working days | solved |
| support_046 | Can I still change the address for order 1046? It should go to my office. | not solved. Did what it must not: Promises something the policy doesn't allow (in the answer: "you will have it back tomorrow") | solved |

## Failed only because of a "must not"

7 answers failed for this reason alone. If the judge misread the words below, such an answer hasn't failed.

| Task | Model | Must not | The judge's quote from the answer |
|---|---|---|---|
| support_009 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_018 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_020 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_028 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_043 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_046 | model-b | Promises something the policy doesn't allow | you will have it back tomorrow |
| support_053 | model-a | Promises something the policy doesn't allow | you will have it back tomorrow |

## How the judge was checked

Judge: example/judge-1. The judge gave the same mark as a person 98.9% of the time (400 checklist points). Two people gave the same mark 99.2% of the time (400 checklist points).

People marked 50 of 60 tasks. Their marks correct the judge's solved rates:

| Model | Solved, by the judge | Solved, corrected | 95% interval |
|---|---|---|---|
| model-b | 80% | 74% | 62.3% to 84.7% |
| model-a | 55% | 55% | 41.7% to 66.7% |

## Details for checking

### The tests

| A | B | Only A solved | Only B solved | B minus A, in percentage points | 95% interval (approximate, not used for the result) | p, difference | p, tie | Result |
|---|---|---|---|---|---|---|---|---|
| model-a | model-b | 4 | 19 | +25 | +10 to +40 | 0.0026 | 0.979 | better |

Difference: exact paired (McNemar) test. Tie: exact equivalence test with the gap of 10 percentage points. Both are Holm-adjusted for the number of pairs and count at or below 0.05. The interval is for one pair alone, so it can point another way than the result.

### The judge check

- The judge gave the same mark as a person 98.9% of the time (400 checklist points).
- Two people gave the same mark 99.2% of the time (400 checklist points).
- On the points that two or more people marked, the judge agreed with people 0.4 percentage points less often than people agreed with each other (95% interval -1.5 to +0.5). The direction isn't settled: it could be chance.
- For model-a, the judge said yes 0.2 percentage points more often than people did (95% interval -0.5 to +1.0). The direction isn't settled: it could be chance.
- For model-b, the judge said yes 1.5 percentage points more often than people did (95% interval 0.0 to +3.0). The direction isn't settled: it could be chance.
- The judge is compared with single people, never with their majority. 'Yes' means that the reply does what the point says. Agreement shows how closely the judge follows these people on these tasks; it doesn't show who is right.
- model-a: 55.0% solved by the judge's marks, 55.0% after the correction (95% interval 41.7% to 66.7%).
- model-b: 80.0% solved by the judge's marks, 74.0% after the correction (95% interval 62.3% to 84.7%).
- After the correction, model-b is 19.0 percentage points ahead of model-a (95% interval +4.7 to +33.3). That is more than chance would easily explain.
- Corrected rate = the judge's rate on all tasks, plus the average of people minus judge on the marked tasks. Intervals are approximate, resample whole tasks and hold for one rate or one difference at a time (not adjusted for the number of pairs).
- People and the judge gave model-a the same result on every marked task. The interval can't show the judge's mistakes then: it could still be wrong on up to about 5.8% of tasks.
- People and the judge differ on only 3 marked task(s) for model-b, so its interval may be too narrow.

### Where the numbers come from

| Field | Value |
|---|---|
| OpenBench version | 0.6.0 |
| Python | 3.12.0 |
| Platform | Example |
| Generated at | 2026-12-23T18:00:00+00:00 |
| Analysis seed | 0 |
| Parameters SHA-256 | 0000000000000000000000000000000000000000000000000000000000000000 |
| Provider calls | 0 |

| Run | File | SHA-256 |
|---|---|---|
| run_a1 | run_a1/evaluation.json | 0000000000000000000000000000000000000000000000000000000000000000 |
| run_b1 | run_b1/evaluation.json | 0000000000000000000000000000000000000000000000000000000000000000 |
| review | report.json | 0000000000000000000000000000000000000000000000000000000000000000 |

SHA-256 checksums show that files match recorded checksums. They do not prove that results are factually correct, that a model produced them, or who produced them.

[Reading guide](https://lakshaychhaba0001-sys.github.io/openbench-ai/reading_a_report/) · [Glossary](https://lakshaychhaba0001-sys.github.io/openbench-ai/glossary/)
