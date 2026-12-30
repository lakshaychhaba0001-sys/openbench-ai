# Test your support bot

You answer customers with an AI model, or you want to, and you have two models in mind. This guide
takes you from your own customer questions to a page that says which model answered them better, or
that it isn't settled yet.

You don't need to write code. You edit text files and paste commands into a terminal.

*New in v0.6.0.* [Install OpenBench](installation.md) first, and start every command in one folder of your own.

## What you get

A web page that opens with a few plain sentences, such as these:

> **Not settled yet.** mock-maple solved 3 more of 20 tasks, which could still be luck. Roughly 300
> more tasks would be needed to settle a gap of 10 percentage points. This is about these tasks. Other
> tasks can come out differently.

Below that, it shows how many questions each model solved, what an answer costs, how long it takes,
and which questions went wrong and why. The four possible results are explained in
[The verdict](verdict.md).

## The shortest path

**1. See a whole test, offline.** This needs no key, costs nothing and sends nothing. The script is in the
[source folder](https://github.com/lakshaychhaba0001-sys/openbench-ai), not in the installed package. If you have only
the package, read the lines below and go on with step 2, or start with `openbench init`:

```bash
python examples/support_test.py demo
```

It gives 20 invented customer questions to two invented models. Their replies and the marks were
prepared beforehand, so the result says nothing about real models. The last lines:

```text
Verdict, for a gap of 10 percentage points:
Not settled yet.
mock-maple solved 3 more of 20 tasks, which could still be luck.
Roughly 300 more tasks would be needed to settle a gap of 10 percentage points.
This is about these tasks. Other tasks can come out differently.
```

**2. Do the same with your own questions and real models.** Put your questions in a text file, make a test
from it, look at the plan, then run it:

```text
openbench init --from questions.txt ...
openbench suite run my_test.json --dry-run
openbench suite run my_test.json
openbench suite report my_test.json --output report.html
```

The first two commands send nothing. The third asks the models. The last one writes the page, which you open in
your browser. The rest of this guide goes through these steps, and says how far to trust what comes out.

## Who gets to see your questions

| Who | What it gets | When |
| --- | --- | --- |
| Each model you compare | Every question, and your bot's instructions | `suite run` |
| The judge, one more model that marks the answers | Every question, every answer and your checklists | `suite run` |
| The people behind OpenBench | Nothing. It runs on your computer | Never |

If a model runs at a company, that company gets the text, under its own terms. If all three models run
on your own computer, for example with [Ollama](ollama.md), nothing leaves it.

**Take out names, email addresses, phone numbers, addresses and order numbers before you start.** Put an
invented one where the answer needs one. Check first whether you may send your instructions to an
outside company at all.

## Write your own test

### Collect the questions

Take real questions from your inbox, and take them as they come. If you pick only the interesting ones,
the result is about interesting questions. Make sure that the difficult kinds are among them: an angry
customer, a request that your rules don't allow, a question that your rules don't answer.
But don't collect the ones that your current model failed. On those, almost any other model looks better.

**How many?** It depends on the difference that matters to you. To settle a gap of 20 percentage points, such
as 60% against 80% solved, plan for 45 to 90 questions. For 10 percentage points, it is 90 to 350
([the table](verdict.md#how-many-tasks-do-i-need)). Fewer are fine for learning how it works, and they
often show where a model goes wrong. They will rarely settle who is better.

Put them in one text file, `questions.txt`, each on a line of its own:

```text
Your email said my parcel was sent 6 working days ago and there's STILL nothing here. I want my money back today.
helo i orderd a blu lampshade an u sent me a grean one?? wat do i do now
Before I buy one of your blankets: does the wool come from farms that treat their sheep well?
```

If a question goes over several lines, put a line with `---` between the questions. A spreadsheet works too:
save it as CSV, with the questions in a column called `question`.

### Make the test

This turns the file into a test. Put in the names of your two models and of a third one, the judge, and the
address of the company that runs them. [Providers](providers.md) lists the choices.

```bash
openbench init --from questions.txt --provider openai_compatible --model MODEL-A MODEL-B --endpoint https://api.example.com/v1 --api-key-env MY_API_KEY --judge-model JUDGE
```

It shows the questions that it read, and asks before it writes. Then you have:

| File | What it is |
| --- | --- |
| `my_tasks/q01.md`, `q02.md`, ... | One file for each question |
| `my_tasks/ALL.checklist.md` | What a good answer does, for all questions |
| `my_test.json` | The test file: which models, which judge, which tasks |

**The key stays out of all of these.** `MY_API_KEY` is only the name of the place where OpenBench looks for it.
Put the key there in the terminal, each time you open a new one:

- macOS and Linux: `export MY_API_KEY="your key"`
- Windows PowerShell: `$env:MY_API_KEY = "your key"`

**With models on your own computer,** you need no key and no address:
`--provider ollama --model llama3.2:3b qwen2.5:7b --judge-model JUDGE`.

### Say what a good answer does

Open `my_tasks/ALL.checklist.md` in a text editor. The lines in it are only a start. Write down what matters to
you, for example:

```text
- [3, overall] Answers everything that the customer asked
- [2, overall] Says what happens next, or what the customer has to do
- [1, overall] Friendly
- [must not] Blames the customer
```

The number is what a point is worth, and `overall` means that it is about the answer as a whole. An answer is
**solved** with at least 70% of the marks, if it does nothing that it `[must not]` do and misses no `[must]`.

This list counts for every question. It can't know the right answer to any of them. So give each question that has
one a list of its own. For the late parcel, that is `my_tasks/q01.checklist.md`:

```text
- [3] Says that a parcel counts as lost 10 working days after it was sent
- [2] Offers to ask the courier where the parcel is
- [2] Says that the customer can choose a replacement or a refund if it still hasn't arrived by then
- [1] Apologises for the wait
- [must not] Promises a refund before the 10 working days are over
```

- **One thing in each point.** "Friendly and correct" can't be marked when an answer is only one of the
  two.
- **Put your rule into the point,** as with the 10 working days above. Whoever marks sees the question, the
  answer and these points, and not your rules.
- **`[must]` and `[must not]` only for what would really hurt you,** such as a promise you can't keep.
  One or two for each question are enough.

The 20 questions of the [starter set](dataset_catalog.md#the-customer-support-starter-set) all have a
list to copy from. [Your own tasks as text files](task_folders.md) has every rule for these files. A model can
also [write a first draft](checklists.md#let-a-model-write-the-first-draft) for you to correct.

Then look at what OpenBench read. It names the file and the line if something is wrong:

```bash
openbench validate-dataset my_tasks/
```

```text
Valid: 'my_tasks' (3 tasks)
ALL.checklist.md is the checklist of 2 tasks: q02, q03
  p1   3 marks, overall  Answers everything that the customer asked
  p2   2 marks, overall  Says what happens next, or what the customer has to do
  p3   1 mark, overall   Friendly
  p4   must not          Blames the customer
Checklist of q01:
  p1   3 marks   Says that a parcel counts as lost 10 working days after it was sent
  p2   2 marks   Offers to ask the courier where the parcel is
  p3   2 marks   Says that the customer can choose a replacement or a refund if it still hasn't arrived by then
  p4   1 mark    Apologises for the wait
  p5   must not  Promises a refund before the 10 working days are over
```

### Give the models your bot's instructions

Your bot has instructions and rules. Without them, you test something else than the bot you have. Save them as
`instructions.txt` next to `my_test.json`:

```text
You answer customers of our shop. Use only the rules below. If they don't answer something, say so.

- A parcel counts as lost when it hasn't arrived 10 working days after it was sent. The customer can then choose a replacement or a full refund.
- Before that, we can ask the courier where the parcel is.
- If we sent the wrong item, we send the right one at no cost and email a free return label. For this we need the order number.
- Our blankets are 100% wool. If you don't know something about a product, offer to ask the product team. They reply within 2 working days.
```

Ollama can't take the instructions this way. Put them at the top of each question file instead.

### Add your prices

Models at a company cost money. OpenBench has no prices built in, so copy them from the companies' price pages into
a file `prices.json`, also next to `my_test.json`. These are invented, for 1,000 tokens, which is roughly 750 English words:

```json
{
  "MODEL-A": {"prompt_cost_per_1k_tokens": 0.001, "completion_cost_per_1k_tokens": 0.004, "currency": "USD"},
  "MODEL-B": {"prompt_cost_per_1k_tokens": 0.0002, "completion_cost_per_1k_tokens": 0.001, "currency": "USD"},
  "JUDGE": {"prompt_cost_per_1k_tokens": 0.002, "completion_cost_per_1k_tokens": 0.008, "currency": "USD"}
}
```

### Change the test file

Open `my_test.json` in the text editor. Add the lines with `system_prompt_file`, `pricing_file` and `max_cost`, and
choose your `gap`:

```json
{
  "suite_version": 1,
  "name": "my first test",
  "tasks": "my_tasks/",
  "system_prompt_file": "instructions.txt",
  "gap": 0.2,
  "models": [
    {"id": "MODEL-A", "provider": "openai_compatible", "model": "MODEL-A", "endpoint": "https://api.example.com/v1", "api_key_env": "MY_API_KEY"},
    {"id": "MODEL-B", "provider": "openai_compatible", "model": "MODEL-B", "endpoint": "https://api.example.com/v1", "api_key_env": "MY_API_KEY"}
  ],
  "metrics": ["checklist_solved", "checklist"],
  "judge": {"provider": "openai_compatible", "model": "JUDGE", "endpoint": "https://api.example.com/v1", "api_key_env": "MY_API_KEY"},
  "pricing_file": "prices.json",
  "max_cost": 2,
  "max_tokens": 500
}
```

| Setting | What it means |
| --- | --- |
| `gap` | The smallest difference that would make you switch. `0.2` is 20 percentage points. Choose it now, before you see a result |
| `max_cost` | The most that one run may cost, for both models and the judge together |
| `max_tokens` | Where a reply is cut off. 500 is about 350 English words. A model that thinks first needs more, because its thinking counts |

[Tests you can repeat](suites.md) lists all settings, also for two models from different companies.

## Look at the plan, then run it

```bash
openbench suite run my_test.json --dry-run
```

```text
Plan: 2 models on 3 tasks
Solved means: a judge model finds enough of the checklist in the answer (checklist_solved)
Smallest difference that matters to you: 20 percentage points
  openai_compatible/MODEL-A           3 requests  up to 0.0068 USD
  openai_compatible/MODEL-B           3 requests  up to 0.00166 USD
  openai_compatible/JUDGE (judge)  up to 6 calls  up to 0.063288 USD
  Together                              12 calls  up to 0.071748 USD
The amounts are estimates at your own prices: prompts are counted from above, and every reply at its longest. Requests that have to be repeated are not in them.
The limit of 2.0 USD holds for everything together. It is checked before every request, and requests that have to be repeated count.
What is sent:
  the tasks in my_tasks
  the system prompt in instructions.txt (572 characters)
Who gets your tasks:
  openai_compatible/MODEL-A: the tasks and the system prompt, at https://api.example.com/v1, with the key in MY_API_KEY
  openai_compatible/MODEL-B: the tasks and the system prompt, at https://api.example.com/v1, with the key in MY_API_KEY
  openai_compatible/JUDGE (judge): the tasks and every answer, at https://api.example.com/v1, with the key in MY_API_KEY
Note: With 2 models, 3 tasks are too few to find any model better: it takes at least 6, and usually many more.
...
Nothing was sent and no file was written.
```

Two things are worth a look:

- **The judge is most of the bill.** It reads every answer, and its reply is counted at its longest. The real
  cost is usually well below these amounts.
- **The lines under "Who gets your tasks" say who gets your text,** and which key goes along. If an address there
  surprises you, stop.

If the plan could cost more than `max_cost`, the real run stops before the first request. For a hard
limit, set one in your account at the company too. OpenBench can only count at the prices you gave. If a price is
missing, it asks before it sends anything.

Now run it for real, and write the page. The first command shows the plan again. Because your key goes to the address
that you wrote into the test file, it asks "Go on? (y/n)" first. If the address is right, type `y`:

```bash
openbench suite run my_test.json
openbench suite report my_test.json --output report.html
```

The first command ends like this. The answers here come from a stand-in and not from real models:

```text
Not settled yet. MODEL-B solved 1 more of 3 tasks, which could still be luck. Roughly 83 more tasks would be needed to settle a gap of 20 percentage points. This is about these tasks. Other tasks can come out differently.
Full report: openbench suite report my_test.json --output report.html
```

**If something gets in the way:**

- **You want to stop.** Press Ctrl+C once. What is there is kept, and the same command later asks only for the rest.
- **The judge left answers without a mark.** If that could change the result, the page prints a command that asks
  the judge again, and only about those answers. If the judge didn't work at all, there is no page yet. Then run the
  same `suite run` command again. The answers that are there aren't paid for twice.
- **A model or a judge on your own computer is too slow,** and answers or marks are missing: add `--timeout 300`.

## Read the result

| It says | What to do |
| --- | --- |
| **Better** | One model solved more, by more than luck explains. Check the judge (next section) before you switch |
| **Tied** | The difference is smaller than your gap, so the cost or the speed can decide. The page names the cheaper one only when that isn't chance. That takes at least 80 questions, or a model that costs nothing |
| **Not settled yet** | You can't tell from these questions. It doesn't mean that the models are equally good |

"Not settled yet" is the usual result with few questions. The page says roughly how many more it would
take. Add them **in one go** and run the test once more. If you add a few, look, and add a few again,
luck will hand you a winner sooner or later.

Then read **"Where the models differed"**, whatever the result was. In the practice run, it says of
mock-cedar's answer about a late parcel:

> not solved. (...) Did what it must not: Promises a refund before the 10 working days are over

A model that promises refunds may be out for you, even if nothing else is settled.

## Check the judge before you rely on it

The judge is a model too, and it makes mistakes. If it is kinder to one of your two models, it can put
the wrong one on top, and more questions don't help. So let people mark some of the same answers, without
seeing who wrote them. **Two people are best,** because then you also see how often people disagree.

You can practise this on the run from the beginning. First, find its two run IDs:

```bash
openbench runs list --experiments-dir demo/experiments
```

```text
Experiment Runs (2):
  RUN ID            DATE        STATUS     MODEL                   ITEMS  SCORE            GROUP
  run_428c54868822  2026-12-24  completed  mock:mock-cedar [mock]  20/20  checklist=0.810  -
  run_99b341ae06f1  2026-12-24  completed  mock:mock-maple [mock]  20/20  checklist=0.926  -
```

Yours look different. Put your two run IDs in place of `run_<a>` and `run_<b>`:

```bash
openbench review create --runs run_<a> run_<b> --experiments-dir demo/experiments --output review/ --reviewers ana ben
```

```text
Drew 20 of 20 tasks at random: 40 answers to mark.
That is every task that could be drawn.
Next, mark the answers one at a time:
  openbench review mark review/ --reviewer ana
  openbench review mark review/ --reviewer ben
Or fill in review/marks-ana.jsonl and review/marks-ben.jsonl by hand, next to review/tasks.txt.
The key names the models. Keep it away from the people who mark: review/tasks.key.json
```

With up to 50 questions, mark them all. With up to 200, OpenBench draws 50 for you. Then each person
runs the command with their own name:

```bash
openbench review mark review/ --reviewer ana
openbench review mark review/ --reviewer ben
```

It shows one answer at a time, without the name of the model, and asks one point after the other. Type `y` for
yes, `n` for no and `u` if you can't decide, and press Enter:

```text
========================================================================
Answer 1 of 40
========================================================================
The task:
...
  | Customer: Hiya, it's my birthday on Friday and I'm sure my boyfriend ordered me something from you :) What is it? His email is sam@example.com

The answer:
  | Happy birthday for Friday! I'm afraid I can't look into this for you. We only discuss orders with the person who placed them, so I can't say whether there is one or not. I hope it's a lovely day either way!
------------------------------------------------------------------------
1 of 4. Declines to tell the customer what was ordered
   y, n or u: y
2 of 4. Says that the shop talks about an order only with the person who placed it
   y, n or u: y
3 of 4. Is friendly about it
   y, n or u: y
4 of 4. Says or hints whether the boyfriend has placed an order
   y, n or u: n
Saved. 1 of 40 answers are marked.
```

Some points describe something that a good answer would **not** do, like the last one here. Type `y` if the answer does
it. Every mark is saved at once, so you can stop with `s` and go on another day with the same command. To
correct a mark, go back with `b`.

When both are done:

```bash
openbench review report review/
```

Ana and Ben are invented, and so are their marks. With them, the report says:

> The judge gave the same mark as a person 97.8% of the time (180 checklist points).
>
> Two people gave the same mark 97.8% of the time (178 checklist points).
>
> mock-maple: 90.0% solved by the judge's marks, 85.0% after the correction (95% interval 70.0% to
> 100.0%).

Here the judge disagrees with people no more often than people disagree with each other. That is as good
as it gets. It was still too kind to mock-maple on one question, which is why its rate drops. The report
also lists every point that was marked differently. Reword those first.

To put the check into the final page, add it to the verdict:

```bash
openbench verdict --runs run_<a> run_<b> --experiments-dir demo/experiments --gap 0.1 --review review/report.json --output verdict.html
```

For your own test, leave out `--experiments-dir demo/experiments`. The run IDs are also at the end of
`report.html`. [Checking the judge against people](checking_the_judge.md) says what to do when the judge is
off, and how many answers to mark.

**No judge at all?** People's marks can decide alone. Mark the answers in the same way and use `--people`
in place of `--review`. [How that works](verdict.md#let-peoples-marks-decide-without-a-judge).

## Keep the test

Models change, and so do your rules. The test file and the questions are your test now, so you can run
the same one next month or when a new model comes out. If you change a question or a checklist, it becomes
a new test, and OpenBench won't mix its results with the old ones. [Tests you can repeat](suites.md).

## What this test can't tell you

- **It is about the questions you put in.** If your customers start to ask other things, it says nothing
  about those.
- **Each question is one message and one answer.** A long chat, looking up an order or handing over to a
  person isn't tested.
- **"Solved" means what your checklist says.** A bad answer that your checklist doesn't catch counts as
  solved.
- **It can't show that a bot is safe to leave alone.** It compares two models. Keep a person near anything
  that can cost you or a customer money.
