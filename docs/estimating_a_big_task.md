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

**The share of the marks** is what an answer earned, divided by the marks of all points in its [checklist](checklists.md#how-marks-become-a-result). If a judge marked it, `openbench runs show RUN --item PART` says how many marks it got, such as 4 of 6. If you marked it by hand, add them up: an answer that missed only the 2-mark point of a checklist with 3, 2 and 1 marks earned 4 of 6, so its `marks_share` is 0.67. A point about something to avoid is earned when the answer doesn't do it.

**Joining the parts isn't measured.** Turning ten sections into one report takes tokens and time too, and can change how good it is. No number here includes that, and every result says so.

---

## 2. Where the range comes from

A range is only as good as the record behind it, so it comes from finished jobs and never from a formula alone. `replay_finished_job` takes a job in which every part was measured, estimates it from a few of them, and keeps the estimate beside the true total.

With at least 10 finished jobs of the same kind of work, `predict_whole` looks at how far off those estimates were and gives an 80% range (the split conformal method). For cost and time, the error is `abs(log(actual / predicted))`, so being twice too high counts the same as being twice too low. For marks, it is the difference between the two shares, because 0 marks is a normal result and has no logarithm. With `m` finished jobs, the range uses error number `ceil(0.8 * (m + 1))`, counted from the smallest: number 9 of 10, or number 17 of 20. The range never starts below what the tested parts already used or earned, and marks never go above what can still be earned.

With fewer than 10, there is no range. You get the lowest and highest rate seen among the tested parts, labelled "not a tested range".

What the 80% means:

- **It assumes that the jobs are alike:** the same kind of work, the same model, and parts chosen in the same way and to about the same share. If this job is different, the 80% doesn't hold. A result warns you when a smaller share was tested than in any finished job.
- **It is an average over many jobs and many records**, not a promise about yours. With only 10 finished jobs, the share of new jobs that really falls inside your range is usually somewhere between 61% and 96%. With 20, it is between 66% and 93%.
- **It holds for one number at a time.** Cost, time and marks are all inside their ranges together less often than 80%.

---

## Try it on your own job

Save this as `big_job.py` and change the parts and their lengths in words. The job here is an invented staff
handbook:

```python
from openbench.estimate import Measured, Part, choose_parts, predict_whole

parts = [
    Part("welcome", 400), Part("opening the shop", 900), Part("the till", 1200, "hard"),
    Part("deliveries", 800), Part("returns", 1100, "hard"), Part("cleaning", 500),
    Part("safety", 1000, "hard"), Part("closing the shop", 700), Part("who to call", 300),
]
choice = choose_parts(parts, share=0.2)
print("Test these parts:", [part.id for part in choice.parts])
print(f"That is {choice.share:.0%} of the job.")

# Fill this in after the test, for one model: the seconds by your own watch, and its share of the marks.
tested = [
    # Measured("returns", input_tokens=None, output_tokens=None, seconds=95, marks_share=0.6),
    # Measured("cleaning", input_tokens=None, output_tokens=None, seconds=40, marks_share=0.9),
]
if tested:
    print("\n".join(predict_whole(parts, tested)["sentences"]))
```

```bash
python big_job.py
```

```text
Test these parts: ['returns', 'cleaning']
That is 23% of the job.
```

Give those parts to the model and mark the answers. Then take the `#` away from the two lines, put in your
numbers and run the file again. With the invented numbers above:

```text
Test these parts: ['returns', 'cleaning']
That is 23% of the job.
This is an experiment: nobody has shown yet that it works on real answers.
2 of 9 parts were tested, 23% of the job by size.
Cost: not known, because no prices were given.
Time: about 573 seconds for the whole job. There is no tested range: that takes 10 finished jobs, and there are 0. The tested parts went from 0.08 seconds to 0.0864 seconds per unit of size (not a tested range).
Marks: about 76% of them for the whole job. There is no tested range: that takes 10 finished jobs, and there are 0. The tested parts went from 60% to 90% (not a tested range).
Joining the parts into one finished job isn't measured, so its cost, its time and its effect on the marks are not in these numbers.
```

Do this once for each model. If you pasted the answers in from a chat, you don't know how much text you were
charged for, so the tokens are `None` and the cost stays unknown.

---

## The test it must pass

The limits below were fixed on 23 December 2026, before any real run. They are not options, and they don't change after the results are seen.

**Material.** 12 jobs, each a report of 10 sections, done in full by 2 models. That gives 24 full results. For each result, 2 of the 10 sections count as tested, one typical and one hard. `choose_parts` picks them with a share so small that only the first part of each kind is taken. For each result, the range is built from the other 11 jobs of the same model. `scripts/estimate_trial.py` runs this test, on the reports in [`examples/estimate_trial`](https://github.com/lakshaychhaba0001-sys/openbench-ai/tree/main/examples/estimate_trial).

| Line | Pass |
| --- | --- |
| Cost: the range is narrow enough to use | for each model, at least 6 of its 12 ranges have a top at most 1.6 times their bottom |
| Cost: better than guessing | for each model, a smaller typical error than "average cost per section times 10", which ignores size |
| Cost: which model is dearer | right in at least 5 in 6 of the jobs that count (10 of 12), leaving out jobs where the totals are within 10%; with fewer than 6 jobs left the answer is "can't tell" |
| Time: the range is narrow enough to use | for each model, at least 6 of its 12 ranges have a top at most 1.6 times their bottom |
| Time: better than guessing | for each model, a smaller typical error than "average time per section times 10", which ignores size |
| Marks: who did better | right in at least 8 in 10 of the jobs where the full marks differ by 10 points or more; with fewer than 6 such jobs the answer is "can't tell" |

Each model must pass on its own. A good result for one never makes up for a bad one for the other.

**What follows from it.** Cost, time and marks each pass only when all their lines pass. If cost fails, the feature is dropped. If only time or only marks fails, the rest stays, and we say that this one can't be predicted this way. "Can't tell" is not a pass: the line stays open, and we say so.

**How the lines are read**

- **Within 10%:** the higher total is at most 1.1 times the lower one.
- **Typical error:** the middle value (median) over a model's 12 results of `max(actual / predicted, predicted / actual)`. The average per section is the plain average of the two tested sections.

**A check of the code, not a line of the test.** The number of true totals inside their own range is also printed, for cost and time. It comes to 10 of 12 for each model every time, however good or bad the estimates are, because each range is built from the other 11 results in the same record. Only ties can raise it. Another number means a mistake in the code, and 10 of 12 is no evidence that the method works.

### Can each line pass, and can it fail?

A line is only worth having if good estimates pass it and bad ones don't. So the lines were applied to invented jobs, 1,000 trials of 12 jobs in each of three worlds:

- **Good:** tokens and time follow size closely.
- **In between:** they follow size loosely, and hard sections differ a lot from job to job.
- **Bad:** tokens, time and marks have nothing to do with size, kind or model.

The share of trials that passed:

| Line | Good | In between | Bad |
| --- | --- | --- | --- |
| Cost: narrow enough | 100% | 0% | 0% |
| Cost: better than guessing | 94% | 50% | 16% |
| Cost: which model is dearer | 99% | 58% | 10% |
| **Cost: every line** | 93% | 0% | 0% |
| Time: narrow enough | 95% | 0% | 0% |
| Time: better than guessing | 83% | 48% | 16% |
| **Time: every line** | 79% | 0% | 0% |
| Marks: who did better | 91% | 91% | 7% |

The marks in "in between" are as easy to predict as in "good", so that line has no middle case. It ended in "can't tell" in 5% to 7% of trials.

We said beforehand that a line means something when it passes in at least 80% of good trials and at most 10% of bad ones. With 12 jobs, that gives:

- **"Better than guessing" is too weak on its own.** Bad estimates pass it by luck in about 1 trial in 6. It would take about 80 jobs to bring that below 10% for both cost and time. It stays because it asks a fair question, and because bad estimates never passed it together with "narrow enough".
- **"Which model is dearer" says little when one model always costs much more.** Bad estimates then get it right too: 49% of bad trials passed when one model cost twice as much, 86% at three times and 99% at five times. Look at the other cost lines first. Bad estimates never passed those together.
- **Every other line means something with 12 jobs.** So does "which model is dearer" when the two models cost about the same.
- **Time is a little short of jobs.** Taken together, its lines wrongly fail good estimates in about 1 trial in 5. With 16 jobs, that is about 1 in 8.
- **The test is strict, and a real trial may well fail it.** What matters most is how much the tokens per word vary from one section to the next. In "good" that is about 10%, in "in between" about 40%. When it is 20% or more, cost and time will probably fail, because two sections of ten are then too few for a range that is narrow enough to use:

| Tokens per word vary by about | Cost passes every line | Time passes every line |
| --- | --- | --- |
| 5% | 100% | 90% |
| 10% | 93% | 79% |
| 15% | 73% | 48% |
| 20% | 34% | 18% |
| 25% | 8% | 4% |

These rates depend on how the jobs were invented, and real reports can behave differently. The code is in [`tests/reference/test_estimate_trial_lines.py`](https://github.com/lakshaychhaba0001-sys/openbench-ai/blob/main/tests/reference/test_estimate_trial_lines.py).
