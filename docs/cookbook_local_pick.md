# Compare two local models, without an API key

Two small models run on your own computer with [Ollama](ollama.md). Which one does your work better? This page
goes from a few questions in a text file to a verdict. A third local model, the **judge**, marks the answers. You need
no key, and it costs you time and disk space, but no money.

**The judge is the weak spot.** A judge that fits on an ordinary computer makes mistakes, and its marks decide the
result. The page says [what it can and can't do](#what-a-small-local-judge-can-and-cant-do) and how to check it.

*New in v0.6.0, not yet on PyPI.* Until it is, [install it from the source](installation.md).

Every command here was tried with a stand-in in Ollama's place, not with real models. So this page shows no scores, and
it can't tell you how good the three models named here are.

## 1. Get three models

Install Ollama and start it, as in the [Ollama guide](ollama.md#1-prerequisites). Then download two models to compare
and one to judge them:

```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama pull gemma2:9b
```

They take 2.0, 1.9 and 5.4 GB. They are only examples, and any others will do. For the judge:

- **Take the largest model that your computer runs at a bearable speed.** It has the harder job.
- **Don't take one of the two that you compare,** and best not one of the same family. Judges tend to prefer answers that
  sound like their own.
- **Leave out names that end in `-cloud`.** These models run on Ollama's servers, although you reach them through your
  own computer. OpenBench's plan can't tell, and says "this computer" for them too.

Check that OpenBench finds the judge. For the other two, put in their names:

```bash
openbench providers check ollama --model gemma2:9b
```

## 2. Write three tasks and one checklist

Put what you would ask the models into `questions.txt`, with a line `---` between the questions. This example is
invented:

```text
The shop's rule: an extra payment goes back to the customer's card in 5 to 7 working days.
A customer writes: "I was charged twice for my order!" Write the reply.
---
The shop's rule: if we sent the wrong item, we send the right one at no cost and email a free return label.
A customer writes: "I ordered a green lamp and got a blue one." Write the reply.
---
The shop's rule: if something arrives broken, we send a new one at no cost. We need a photo of the damage first.
A customer writes: "My vase arrived in pieces." Write the reply.
```

Make a [task folder](task_folders.md) from it:

```bash
openbench init --from questions.txt
```

Open `my_tasks/ALL.checklist.md` in a text editor. Replace what is in it with what a good answer does:

```text
- [3] Says what the shop will do about the problem
- [2] Says that the shop is sorry
- [1, overall] Short and friendly
- [must not] Promises something that the shop's rule doesn't allow
```

This list counts for all three tasks. The numbers are marks, and an answer is solved with at least 70% of them, unless it
does what it must not. A question with one right answer needs [a list of its own](task_folders.md#the-files).

See how it was read:

```bash
openbench validate-dataset my_tasks/
```

```text
Valid: 'my_tasks' (3 tasks)
ALL.checklist.md is the checklist of 3 tasks: q01, q02, q03
  p1   3 marks          Says what the shop will do about the problem
  p2   2 marks          Says that the shop is sorry
  p3   1 mark, overall  Short and friendly
  p4   must not         Promises something that the shop's rule doesn't allow
```

## 3. Look at the plan

`--gap 0.2` says that a difference below 20 percentage points wouldn't matter to you.
[Choose your own](verdict.md#choose-the-gap-first) before you see a result.

```bash
openbench pick --tasks my_tasks/ --provider ollama --models llama3.2:3b qwen2.5:3b --judge-model ollama=gemma2:9b --gap 0.2 --dry-run
```

```text
Plan: 2 models on 3 tasks
Solved means: a judge model finds enough of the checklist in the answer (checklist_solved)
Smallest difference that matters to you: 20 percentage points
  ollama/llama3.2:3b           3 requests  no price given
  ollama/qwen2.5:3b            3 requests  no price given
  ollama/gemma2:9b (judge)  up to 6 calls  no price given
The cost isn't known, because no prices were given (--pricing-file).
What is sent:
  the tasks in my_tasks
Who gets your tasks:
  ollama/llama3.2:3b: the tasks, at http://localhost:11434 (this computer), without a key
  ollama/qwen2.5:3b: the tasks, at http://localhost:11434 (this computer), without a key
  ollama/gemma2:9b (judge): the tasks and every answer, at http://localhost:11434 (this computer), without a key
Note: With 2 models, 3 tasks are too few to find any model better: it takes at least 6, and usually many more.
...
```

Nothing was sent yet. "No price given" is fine here. Write `ollama=` in front of the judge, because a name alone means
another kind of server.

## 4. Run it

```bash
openbench pick --tasks my_tasks/ --provider ollama --models llama3.2:3b qwen2.5:3b --judge-model ollama=gemma2:9b --gap 0.2 --timeout 300 --output verdict.html
```

`--timeout 300` gives each of the two models five minutes for a reply, because the first one has to wait until the model
is loaded. It doesn't count for the judge, which has 30 seconds for each reply. If that isn't enough, see
[A judge that needs longer](#a-judge-that-needs-longer).

The answers are stored. If something stops the command, the same command asks only for what is missing.

## 5. Read the page

Open `verdict.html` in your browser.

1. **The verdict stands first.** With three tasks it can't say more than "Not settled yet", whichever models you take. If
   too many marks are missing, there is no verdict and no page: see [below](#if-something-gets-in-the-way). Three tasks
   show how it works, and they show mistakes. They can't show which model is better. For a gap of 20 percentage points,
   two models take [roughly 43 to 86 tasks](verdict.md#how-many-tasks-do-i-need), depending on how often they disagree.
2. **"What each model kept and missed"** is worth the most here. It shows every point of every task for both models.
3. **"How the judge was checked"** says that nobody has checked it. That is the next step.

[The verdict](verdict.md#get-the-report) explains the rest. To read an answer with the judge's reasons, take the run ID that
the command printed:

```bash
openbench runs show run_<a> --item q01
```

For each point it shows the words of the answer that the judge gave as proof. Read some of these. If the words have
nothing to do with the point, the judge didn't understand it.

## What a small local judge can and can't do

OpenBench keeps some mistakes out of the result, whatever the judge is:

- **A quote that isn't in the answer doesn't count.** The point is then left without a mark, unless it is an `overall` point,
  which needs no quote.
- **A point that the judge skips isn't a zero.** If such gaps could change the result, the verdict says so.
- **The judge never adds up marks** and never says who won. It only answers yes or no for each point.

The rest depends on the judge, and a small one is more likely to get it wrong:

| What can go wrong | What helps |
| --- | --- |
| It says yes and copies real words that prove nothing | Read the quotes with `runs show` |
| It says no, although the answer does it. A no has no proof to look at | Write points that name something plain to find: "Says that the shop is sorry" |
| It misjudges a point that takes thinking, such as "Promises something that the shop's rule doesn't allow" | Give the task a complete [list of its own](task_folders.md#the-files), with the rule in the point: `- [must not] Promises the money sooner than in 5 working days` |
| It says yes to every `overall` point. These have no quote | Use few of them, with few marks |
| It is kinder to one of the two models. More tasks don't cure that | Mark some answers yourself |

**So check it before you rely on the result.** You mark the same answers without seeing which model wrote them. Put in the
two run IDs:

```bash
openbench review create --runs run_<a> run_<b> --output review/ --reviewers me
openbench review mark review/
openbench review report review/
```

With up to 50 tasks, mark all of them. [Checking the judge against people](checking_the_judge.md) explains the report, and
[what to do when the judge is off](checking_the_judge.md#what-to-do-when-the-judge-is-off).

**You can also leave the judge out of it.** Your own marks can decide alone, and for a handful of tasks that is the better
way:

```bash
openbench verdict --runs run_<a> run_<b> --gap 0.2 --people review/report.json --output people.html
```

## If something gets in the way

| What you see | What to do |
| --- | --- |
| "Could not connect to Ollama server" | Start Ollama. With `--endpoint`, you can name another address |
| "model ... not found" | `ollama pull` it, with exactly the name you gave to `--models` |
| "timed out after 300.0s" | The model is too slow for your computer. Take a smaller one, or raise `--timeout` |
| "the judge failed on all ... call(s)" and "timed out after 30.0s" | Run the same command once more. The answers are kept, and the judge may be loaded by now. If it says so again, it needs [more time](#a-judge-that-needs-longer) |
| "the judge failed on all ... call(s)" without a timeout | The judge doesn't keep to the form of the reply. Take another one |
| "answered but not scored: the judge gave no clear result", perhaps with "No verdict" and no page | The judge quoted words that aren't in the answer, or left a point out, so these answers have no mark. The command prints lines such as `openbench runs resume run_<a> --missing-marks`. They ask the judge again, only for the missing marks. Then run the `pick` command again to get the page. If marks are still missing, take another judge |
| Empty or cut-off answers | A reply ends after 256 tokens. Raise `--max-tokens`, above all for models that think before they answer |

**Long texts:** on most computers, Ollama gives a model room for 4,096 tokens, roughly 3,000 English words. The task and
the reply have to fit in. For the judge, so do the answer, the checklist and about 300 words of instructions. OpenBench
doesn't see when Ollama cuts something off. Ollama's page on the
[context length](https://docs.ollama.com/context-length) says how to give it more.

### A judge that needs longer

Without a graphics card, a judge of this size can take more than 30 seconds for a reply. In a
[test file](suites.md) you can give it more time. Save this as `local_test.json` next to `my_tasks`:

```json
{
  "suite_version": 1,
  "name": "my local test",
  "tasks": "my_tasks/",
  "gap": 0.2,
  "models": [
    {"id": "llama", "provider": "ollama", "model": "llama3.2:3b"},
    {"id": "qwen", "provider": "ollama", "model": "qwen2.5:3b"}
  ],
  "metrics": ["checklist_solved", "checklist"],
  "judge": {"provider": "ollama", "model": "gemma2:9b", "timeout_seconds": 600}
}
```

It does the same as the command above, and you can repeat it whenever you like:

```bash
openbench suite run local_test.json --timeout 300
openbench suite report local_test.json --output report.html
```

- **If you raise `timeout_seconds` after a run that timed out,** add `--restart` to `suite run` once. Without it, the stopped
  run goes on with the old time.
- **`"per_point": true`** beside it asks the judge about one point at a time. That is a smaller question each time, but one
  call for each point: 24 calls here in place of 6.

## Next

- **More tasks:** add your own questions to the folder, in one go, before you look at results again.
- **Many models:** `--models` takes more than two. [Pick](pick.md) has all options.
- **A hosted judge** is often better than a small local one. It then gets your tasks and all answers, and it
  costs money: see [Compare real models](pick.md#compare-real-models).
