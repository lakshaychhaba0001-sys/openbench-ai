# Estimating a big task from a part (experiment)

!!! warning "This is an experiment"
    Nobody has shown yet that this works on real answers. The test that decides is [written down below](#the-test-it-must-pass), and it was fixed before any real run. Until it has passed, treat every number here as a guess with a method behind it.

A big job, such as a long report, can cost a lot to run in full on two models only to find out which one suits it. `openbench.estimate` tries something cheaper: test a few parts, then estimate what the whole job would cost, how long it would take and what marks it would get.

---

## 1. How the estimate is made

1. Split the job into parts and give each one a size, in words, pages or any other unit. Use the same unit for every part. Mark each part as `typical` or `hard`.
2. `choose_parts` picks the parts to test: one of each kind first, then the parts nearest the middle size, until the share you asked for is reached. It returns the share it really reached, which can be higher.
3. Run those parts and note the tokens, the seconds and the share of the marks for each.
4. `predict_whole` applies what each kind of part used per unit of size to the untested parts of that kind. Marks are averaged by size. Tested parts count as they were measured, so testing everything gives the measured total.

```python
from openbench.estimate import Measured, Part, choose_parts, predict_whole
from openbench.performance import PricingConfig

parts = [
    Part("intro", 400), Part("market", 800), Part("method", 700, "hard"),
    Part("results", 900, "hard"), Part("summary", 300),
]
choice = choose_parts(parts, share=0.2)   # intro and method: 35% of the job

measured = [
    Measured("intro", input_tokens=500, output_tokens=600, seconds=9, marks_share=0.9),
    Measured("method", input_tokens=900, output_tokens=1400, seconds=21, marks_share=0.6),
]
prices = PricingConfig(prompt_cost_per_1k_tokens=0.5, completion_cost_per_1k_tokens=1.5)
estimate = predict_whole(parts, measured, prices)
print("\n".join(estimate["sentences"]))
```

The prices are made up. If a kind has no tested part, the other kind's rate is used and the result carries a warning. A number that isn't known is `None`, never 0. Time is the sum over the parts, as if they were done one after another.

**Joining the parts isn't measured.** Turning ten sections into one report takes tokens and time too, and can change how good it is. No number here includes that, and every result says so.

---

## 2. Where the range comes from

A range is only as good as the record behind it, so it comes from finished jobs and never from a formula alone. `replay_finished_job` takes a job in which every part was measured, estimates it from a few of them, and keeps the estimate beside the true total.

With at least 10 finished jobs of the same kind of work, `predict_whole` looks at how far off those estimates were and gives an 80% range (the split conformal method). For cost and time, the error is `abs(log(actual / predicted))`, so being twice too high counts the same as being twice too low. For marks, it is the difference between the two shares, because 0 marks is a normal result and has no logarithm. With `m` finished jobs, the range uses error number `ceil(0.8 * (m + 1))`, counted from the smallest: number 9 of 10, or number 17 of 20.

With fewer than 10, there is no range. You get the lowest and highest rate seen among the tested parts, labelled "not a tested range".

What the 80% means:

- **It assumes that the jobs are alike:** the same kind of work, the same model, and parts chosen in the same way and to about the same share. If this job is different, the 80% doesn't hold. A result warns you when a smaller share was tested than in any finished job.
- **It is an average over many jobs and many records**, not a promise about yours. With only 10 finished jobs, the share of new jobs that really falls inside your range is usually somewhere between 61% and 96%. With 20, it is between 66% and 93%.
- **It holds for one number at a time.** Cost, time and marks are all inside their ranges together less often than 80%.

---

## The test it must pass

Fixed on 23 December 2026, before any real run. The limits are not options, and they don't change after the results are seen.

**Material.** 12 jobs, each a report of 10 sections, done in full by 2 models. That gives 24 full results. For each result, 2 of the 10 sections count as tested, one typical and one hard. `choose_parts` picks them with a share so small that only the first part of each kind is taken. For each result, the range is built from the other 11 jobs of the same model.

| What | Pass |
| --- | --- |
| Cost: the true total is inside the 80% range | at least 17 of 24 |
| Cost: the range is narrow enough to use | half of the ranges have a top at most 1.6 times their bottom |
| Cost: which model is dearer | right in at least 10 of 12 jobs, leaving out jobs where the totals are within 10% |
| Time: inside the 80% range | at least 17 of 24 |
| Marks: who did better | right in at least 8 of 10 jobs where the full marks differ by 10 points or more; with fewer than 6 such jobs the answer is "can't tell" |
| Better than guessing | a smaller typical error than "average cost per section times 10", which ignores size |

If cost and time pass and marks don't, cost and time stay, and we say that marks can't be predicted this way. If cost fails, the feature is dropped.

**How the lines are read**

- **Which model is dearer:** totals are within 10% when the higher one is at most 1.1 times the lower one. If jobs are left out, the same share is needed of the rest: at least 5 in 6. With fewer than 6 jobs left, the answer is "can't tell".
- **Who did better:** at least 8 in 10 of the jobs that count.
- **Typical error:** the middle value (median) over the 24 results of `max(actual / predicted, predicted / actual)`. "Average cost per section" is the plain average of the two tested sections.

**What the two "inside the range" lines can't show.** When each range is built from the other 11 jobs, and the record is the same 12 jobs, exactly 10 of the 12 results fall inside, however good or bad the estimates are. Only ties can raise that. So these lines come to 20 of 24 every time. They check that the code is right and say nothing about whether the method works. For cost, the evidence is in the other lines, above all in how narrow the ranges are. Time has no other line, so this table alone can't show that time estimates work.
