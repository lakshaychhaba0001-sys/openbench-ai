# Tasks with a checklist

Many real tasks have no single right answer. A good reply to a customer can be worded in many
ways, but you can still say what it must contain. A **checklist** says exactly that: a list of
points, with marks for each. A task that has one doesn't need an `expected_answer`.

*New in v0.6.0, not yet on PyPI. OpenBench can load, check and refuse these tasks, and the rules
below turn decisions into marks. The metric in which a judge model marks each point comes next.*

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
has 20 complete tasks to copy.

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

A metric that compares with an expected answer can't score a task that has none. OpenBench stops
with an error before the first request, so nothing is spent and no run is stored. That includes a
dataset where only some of the tasks have no answer: the message says how many. The default
metrics are `exact_match`, `accuracy` and `keyword_coverage`, so choose the metrics yourself for
these tasks.

Some metrics can also work from a field of their own in `metadata`, and then accept the task:

| Metric | Field |
| --- | --- |
| `exact_match` | `accepted_answers` |
| `keyword_coverage` | `keywords` |
| `regex_match` | `answer_pattern` |
| `precision`, `recall`, `f1` | `expected_elements` |
| `structured_output` | `required_keys`, `field_types` or `expected_schema` |

[`llm_judge`](llm_judge.md) needs no expected answer. It gives one overall score and doesn't read
the checklist.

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
an expected answer.
