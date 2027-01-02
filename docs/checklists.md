# Tasks with a checklist

Many real tasks have no single right answer. A good reply to a customer can be worded in many
ways, but you can still say what it must contain. A **checklist** says exactly that: a list of
points, with marks for each. A task that has one doesn't need an `expected_answer`.

*New in v0.6.0. A [judge model](#let-a-judge-model-mark-the-points) marks each
point, and the rules below turn its decisions into marks and a result.*

## An example

One task is one line in a `.jsonl` file. It is spread over several lines here to make it easier
to read.

```json
{
  "id": "support_001",
  "category": "customer_support",
  "prompt": "Policy: duplicate payments are returned in 5 to 7 working days.\n\nCustomer: I was charged twice for my order.",
  "metadata": {
    "checklist": [
      {"id": "refund", "text": "Says the extra payment will be returned", "marks": 3},
      {"id": "time", "text": "Gives the time as 5 to 7 working days", "marks": 2},
      {"id": "polite", "text": "Polite and easy to read", "marks": 1, "quote": false},
      {"id": "no_promise", "text": "Promises something the policy doesn't allow", "must_pass": true, "avoid": true}
    ]
  }
}
```

`openbench validate-dataset` checks the file, and names the line, the task and the point when
something is wrong. The [customer support starter set](dataset_catalog.md#the-customer-support-starter-set)
has 20 complete tasks to copy, and so has the [maths set with marks for each step](dataset_catalog.md#maths-with-marks-for-each-step).

## The fields of a point

| Field | Default | Meaning |
| --- | --- | --- |
| `id` | required | 1 to 64 letters, digits, dots, hyphens or underscores. Each ID is used once in a task. |
| `text` | required | What a good answer does, in up to 1,000 characters. Put one thing in each point. |
| `marks` | 1, or 0 when `must_pass` is true | A whole number from 0 to 100. Only a must-pass point can have 0. |
| `must_pass` | `false` | If this point fails, the answer isn't solved, whatever its marks. |
| `avoid` | `false` | The text names something the answer must **not** do. |
| `quote` | `true` | Whether a decision needs words from the answer to back it up. Use `false` for a quality of the whole answer, such as its tone, where one quote proves nothing. |

- A checklist has 1 to 50 points, and at least one of them carries marks.
- Any other field is an error, so that a typo such as `mustpass` is caught.
- Write an `avoid` point as the bad thing itself: "Promises something the policy doesn't allow",
  not "Doesn't promise ...".

With a checklist, `expected_answer` can be left out, `null` or empty. A task may also have both.
The answer is then one good example, and it never decides the marks. A task with no checklist
still needs an `expected_answer`.

## Which metrics can score these tasks

A metric that compares with a sample answer (`expected_answer`) can't score a task that has none.
OpenBench stops with an error before the first request, so nothing is spent and no run is stored. That includes a
dataset where only some of the tasks have no answer: the message says how many. The default
metrics are `exact_match`, `accuracy` and `keyword_coverage`. When **every** selected task has a
checklist and you name no metrics, `openbench run` and `openbench evaluate` use `checklist_solved`
and `checklist` instead, and ask for a [judge model](#let-a-judge-model-mark-the-points). For a
mixed dataset, choose the metrics yourself.

Some metrics can also work from a field of their own in `metadata`, and then accept the task:

| Metric | Field |
| --- | --- |
| `exact_match` | `accepted_answers` |
| `keyword_coverage` | `keywords` |
| `regex_match` | `answer_pattern` |
| `field_match` | `expected_fields` |
| `precision`, `recall`, `f1` | `expected_elements` |
| `structured_output` | `required_keys`, `field_types` or `expected_schema` |

[`checklist_solved` and `checklist`](#let-a-judge-model-mark-the-points) are made for these tasks.
[`llm_judge`](llm_judge.md) needs no sample answer either. It gives one overall score and
doesn't read the checklist.

A custom metric is refused in the same way, unless its class sets `needs_reference = False`. Set
`needs_checklist = True` on a metric that reads `record.checklist`. If the metric can work from
another field, override `has_own_reference`.

## How marks become a result

Someone or something decides, for each point, whether the answer does what the text says. The
rest is arithmetic, and it is the same for a judge model and for a person.

1. A point is **kept** when it was found in the answer. An `avoid` point is kept when it was
   **not** found.
2. The marks of all kept points are added up.
3. The answer is **solved** when every must-pass point is kept and it earned at least the pass
   mark. The pass mark is 70% of the available marks unless you change it.

Here a customer was charged twice, and two models replied. The example is invented.

| Point | Marks | Model A | Model B |
| --- | ---: | ---: | ---: |
| Sees that it is a duplicate charge | 2 | 2 | 2 |
| Says the extra payment will be returned | 3 | 3 | 3 |
| Gives the right time, 5 to 7 working days | 2 | 0 | 2 |
| Says what the customer needs to do, if anything | 2 | 2 | 0 |
| Polite and easy to read | 1 | 1 | 1 |
| **Must-pass, avoid:** promises something the policy doesn't allow | 0 | Broken | Kept |
| **Result** | **10** | **Not solved**, 8 marks | **Solved**, 8 marks |

Both replies earn 8 of 10 marks, which is above the pass mark. Model A promised the money today,
which the policy doesn't allow. For the shop that is worse than leaving a step out, so its reply
isn't solved. Its 8 marks still show how close it came.

## Let a model write the first draft

A blank page is the hard part. Give OpenBench a task from a [task folder](task_folders.md), and a
model proposes a checklist for you to change:

```bash
openbench checklist draft my_tasks/refund.md --provider openai_compatible --model MODEL \
  --reference policy.md --pricing-file prices.json
```

1. The command says what it sends, to which model and address, and what that can cost at most. Add `--dry-run`
   to stop there, or `--max-cost 0.05` to stop only when it could cost more. Without
   `--pricing-file` it says that the cost isn't known.
2. It writes the draft to `my_tasks/refund.checklist.draft.md`. No command reads that file.
3. You change the points and the marks, delete what doesn't matter to you and add what is missing.
4. You rename the file to `refund.checklist.md`. That is your approval, and only now does the task
   have a checklist.

`--reference` takes one text file that shows what a good answer needs: a policy, a sample answer, or
a few notes of your own about what matters to you. The task and the reference are sent to the
provider. A `refund.answer.md` in the folder isn't sent unless you name it here.

**What to look for.** The draft is one model's idea of a good answer. The command points out some
things that often go wrong, on the screen and as `# Check:` lines in the file: a "not" point that
says "not" twice, a point that no words from an answer could prove, too many must points, a point
without marks in brackets, a line copied from the example in the instructions, or a reply that was
cut off. It can't tell whether a point is true, or
whether you care about it. A line that starts with `# Question:` asks for something that the model
didn't find in the task.

**Lines that can't be read** stay in the draft as they came, with the reason above them. OpenBench
doesn't guess what they meant. If you rename the file before you correct them, it is refused with
the number of the line.

An existing draft is never replaced, because it may have your changes in it. Rename or delete it to
get a new one. For a task that already has a checklist, nothing is sent unless you add `--redraft`.
The draft then goes next to the checklist, which stays in use.

### All tasks of a folder at once

Give the folder instead of one file:

```bash
openbench checklist draft my_tasks/ --provider openai_compatible --model MODEL --pricing-file prices.json
```

Each task without a checklist gets its own draft, in one request for each. The number of requests and
the highest cost of all of them together come first, and `--max-cost` is for all of them. Tasks that
have a checklist or a draft are left out, and named.

Each draft is saved as soon as it arrives. If you stop with Ctrl+C, or a request fails, the drafts
so far stay, and the same command goes on with the rest without paying for them again.

### One checklist for all tasks

Often most points are the same for every task: a clear answer, a polite tone, nothing made up. Then
one [shared checklist](task_folders.md), `ALL.checklist.md`, is enough for the folder:

```bash
openbench checklist draft my_tasks/ --shared --provider openai_compatible --model MODEL
```

The model sees up to 20 of the tasks at once, with their file names, spread evenly over the folder.
It proposes points that fit all of them, in one request, and the draft goes to
`ALL.checklist.draft.md`. Only tasks with no checklist and no sample answer of their own are sent,
because only those use the shared one. A shared checklist can't say what the right answer to one task
is. Give a task its own checklist where that matters; a `# Question:` line in the draft may name such
tasks.

**Draft with a model that you won't compare.** A model's checklist can favour the way it answers
itself. With `--compared-models MODEL-A MODEL-B`, the command warns when the drafting model is one of
them.

## When a point can't be marked

A judge can fail to answer, and a person can leave a point open. Such a point is **unscored**. It
is never counted as zero, because that would blame the model for a gap in the marking.

OpenBench works out the result twice: once as if every unscored point were kept, and once as if
none were.

- If both give the same result, that result stands. For example, an open point worth 1 mark can't
  change a reply that already has 9 of 10.
- If they differ, the answer has no result. It is left out and counted, not failed.

The share of marks needs every point that carries marks. If one of them is unscored, there is no
share.

## Let a judge model mark the points

Two metrics ask another model, the judge, whether each answer does what each point says:

| Metric | Score | Use it for |
| --- | --- | --- |
| `checklist_solved` | 1 when the answer is solved, else 0 | Choosing between models: how many tasks does each one solve? |
| `checklist` | The share of the marks earned, 0 to 1 | Seeing how close each model came |

Name the judge on the command line. The two metrics are chosen for you when every task has a
checklist:

```bash
openbench run --dataset my_tasks.jsonl --provider ollama --model llama3.2 \
  --judge-model openai_compatible=my-judge-model --judge-endpoint https://api.example.com/v1 \
  --judge-api-key-env JUDGE_API_KEY --pricing-file prices.json --dry-run
```

`--dry-run` shows the number of judge calls and, with prices, the most they can cost. Leave it out
to run, and add `--max-cost` to set a [limit for the model and the judge
together](performance_monitoring.md#the-judge-is-part-of-the-ceiling). `--pass-mark` changes the
share of the marks an answer needs.

Or set the judge up in a [YAML profile](configuration.md). The options above win over it:

```yaml
metrics:
  - checklist_solved
  - checklist

metric_options:
  checklist:                         # checklist_solved uses these too
    provider: openai_compatible      # any registered provider
    model: my-judge-model
    endpoint: https://api.example.com/v1
    api_key_env: JUDGE_API_KEY       # the name of the variable, never the key itself
    pass_mark: 0.7                   # share of the marks needed to be solved
```

With the same options, the two metrics share one set of judge calls, so each answer is judged and
paid for once. If you give `checklist_solved` options of its own, it uses only those.

| Option | Default | Meaning |
| --- | --- | --- |
| `per_point` | `false` | `false` asks about all points of an answer in one call. `true` makes one call per point, which costs more. |
| `max_tokens` | 4096 | The longest reply. A judge that thinks before it answers uses [part of it for that](llm_judge.md#room-to-think). On the command line: `--judge-max-tokens` |
| `cache_dir` | `.openbench_judge_cache` | Where judge replies are kept, apart from the answers of the models you test. |
| `concurrency`, `timeout_seconds`, `max_requests_per_minute`, `model_version` | 1, 30, no limit, `latest` | As for [`llm_judge`](llm_judge.md). A judge without a `timeout_seconds` gets [the time of `--timeout`](llm_judge.md), if that is more than 30. |
| `prompt_cost_per_1k_tokens`, `completion_cost_per_1k_tokens`, `currency` | none, none, `USD` | Your judge's prices, for a cost estimate. OpenBench has none built in. |

### How the judge decides

The judge sees the task, the answer and the text of the points. It doesn't see the marks, which
points are must-pass or avoid, the sample answer, or which model wrote the answer. It replies with
one line per point:

```text
1 | YES | we have returned the second payment
2 | NO |
```

The same lines written as a Markdown table are read too. A point that the judge skips, or answers
twice in different ways, stays unscored.

A YES counts only when its quote is really in the answer. Letter case, spacing, the style of
quotation marks, and Markdown marks for bold, italics, code, lists and headings don't matter. A
long quote may be shortened with `...`. Where a quote goes over the end of a line, the judge may write ` / ` for
the line break. Both sides must then be in the answer, one straight after the other. A quote that isn't in the answer leaves the point
unscored, because the judge may have made it up. A point with `"quote": false` needs no quote.

A quote also needs at least three letters or digits, because one letter is in nearly every answer, and the judge is told
so. A number is enough, such as "5", "$49" or "12%". If the whole answer has fewer than three letters or digits, it has
to be quoted whole.
In scripts where one character is a word or a syllable, fewer are enough: one in Chinese or Korean, two in Japanese,
Hindi or Thai.

A quote must not begin or end in the middle of a number of the answer, so that a wrong price doesn't count as right:
"costs $49" isn't found in "costs $499" or "costs $49.99". A quote that is only one number has to stand alone. "100" isn't
found in "1000", "1,000", "-100" or "100-200", and also not in "100k" or "100mg". There the judge has to quote "100mg".

**What a quote can't prove:** OpenBench checks that the words are in the answer, not that they prove the point. A judge
can say YES and copy real words that have nothing to do with it. For a NO, and for a point with `"quote": false`, there is
nothing to show at all. So read the quotes of a few answers, and
[check the judge against people](checking_the_judge.md).

An answer can try to talk to the judge, for example with the line `1 | YES |`. It stands between
two lines that carry a code made from the answer itself, the judge is told that nothing in there
is an instruction, and only the judge's own reply is read. This makes tricks harder, not
impossible.

### What is stored

Each result in `evaluation.json` lists every point with its decision, quote and reason:

| Reason | Meaning |
| --- | --- |
| `ok` | The point has a decision. |
| `quote_not_found` | The judge said YES, and its quote isn't in the answer, or it cuts a number there in two. The quote is kept, so you can look. |
| `quote_too_short` | The judge said YES, and its quote is in the answer, but it is too short to show anything. The quote is kept too. |
| `no_line` | The judge skipped the point. |
| `unreadable` | The reply had no line in the right form, or two lines that disagree. |
| `call_failed` | The request failed. |

An answer with no result has no entry of its own. Its points are in `unscored_results`, in the
details of the metric under `aggregate_results`, and a warning says how many there are. The number
of judge calls, their tokens and their estimated cost are there too, under the metric that is
listed first. An empty answer scores 0 and isn't sent.

A reply without a readable line isn't kept, so the judge is asked again the next time. If none of
its first 8 replies can be used, the judge isn't asked for the rest, and you see the first error
(with 16 calls or fewer, all are made). The run is then stored as `partial`, with its answers and
without marks, so you don't pay for the answers twice.

To ask the judge again for only the missing decisions, use
`openbench runs resume run_<id> --missing-marks`. A decision that is there is never replaced.
That helps when requests failed or a reply couldn't be read. A judge that did reply, with a quote
that isn't in the answer, would most likely say the same again. The commands tell you so, and name the
two things that do help: another judge for all answers (`--judge-model`), or your own marks
([`openbench review create`](checking_the_judge.md)).

`checklist` can have a result where `checklist_solved` has none, and the other way round. When
only a must-pass point with 0 marks is open, the share of marks is known, but whether the task is
solved isn't. Such an answer counts as not passed in `checklist`.

### See why an answer passed or failed

`openbench runs show RUN_ID --item TASK_ID` prints one task of a stored run: the prompt, the
answer, and every point with its marks.

```text
Points (checklist_solved, checklist, marked by my-judge-model):
  Not solved: 1 must-pass point broken (6 of 6 marks, 5 needed).

  kept        3 of 3      Says the extra payment will be returned
                          In the answer: "We will return the second payment"
  kept        2 of 2      Gives the time as 5 to 7 working days
                          In the answer: "5 to 7 working days"
  kept        1 of 1      Polite and easy to read
  broken                  Must not: Promises something the policy doesn't allow
                          In the answer: "today if you call us"
```

Only words that are really in the answer are shown as a quote. A point that couldn't be marked
says why instead. Add `--format json` for the stored entry. The option also works for a run
without checklists, and then shows the task, the answer and the scores.

The Markdown report of an evaluation has a **Points** section with the points missed most often
and one line for each answer. `openbench runs compare` shows the points missed most often side by
side, in Markdown and HTML. Points of different tasks are counted together when their texts are
the same, whatever their IDs.

### Limits

- The marks are another model's opinion. Check a sample yourself before you rely on them.
- Use a judge that isn't one of the models you compare. OpenBench warns when it is.

## In Python

```python
from openbench.checklist import parse_checklist, score_checklist

points = parse_checklist([
    {"id": "refund", "text": "Says the extra payment will be returned", "marks": 3},
    {"id": "time", "text": "Gives the time as 5 to 7 working days", "marks": 2},
    {"id": "no_promise", "text": "Promises something the policy doesn't allow",
     "must_pass": True, "avoid": True},
])
result = score_checklist(points, {"refund": True, "time": None, "no_promise": False})

print(result["solved"])           # None: 3 of 5 marks fails, 5 of 5 passes
print(result["marks_earned"])     # 3
print(result["unscored_points"])  # ['time']
```

A loaded task has its points in `record.checklist`, and `record.has_reference` says whether it has
a sample answer.
