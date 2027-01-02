# Metrics Reference & Limitations

This page covers the three core deterministic, reference-based metrics, which date from `v0.1.0`. The others are in [Advanced metrics](advanced_metrics.md), and `openbench metrics list` prints every registered metric. Every metric inherits from `openbench.metrics.base.BaseMetric` and returns structured `MetricResult` and `AggregateMetricResult` objects.

---

## Text Normalization (`NormalizationConfig`)

Before comparing model outputs against reference answers, text is normalized using `NormalizationConfig`:

- `strip_whitespace` (`True` by default): Removes leading and trailing whitespace.
- `case_sensitive` (`False` by default): Converts text to lowercase unless set to `True`.
- `collapse_whitespace` (`True` by default): Replaces consecutive spaces, tabs, and newlines with a single space.
- `strip_punctuation` (`False` by default): Punctuation is **preserved by default** so significant symbols in code (`[1, 9]`, `__repr__`), fractions (`1/2`), or JSON are never silently stripped.
- `unicode_normalization` (`None` by default): Optional Unicode normalization form (`"NFC"` or `"NFKC"`) applied before other normalization steps.
- `strip_unicode_punctuation` (`False` by default): When `True` alongside `strip_punctuation=True`, also strips Unicode punctuation characters (category `P*`).

---

## 1. Exact Match (`exact_match`)

### Definition
Returns `1.0` (`passed=True`) if and only if:

```text
normalize_text(model_response) == normalize_text(expected_answer)
```

Otherwise returns `0.0` (`passed=False`). If `metadata.accepted_answers` is set to a non-empty list of alternative answers, `exact_match` also passes when the normalized response matches any entry in `accepted_answers` and records the matching string in `details["matched_answer"]`.

Example record with alternative answers:

```json
{"id": "sci_001", "category": "science", "prompt": "Which gas do plants take in for photosynthesis?", "expected_answer": "carbon dioxide", "metadata": {"accepted_answers": ["CO2"]}}
```

### When to Use
- Short factual outputs, strict formatting tasks (`instruction_following`), or single-token answers where extra conversational text is undesirable.

### Limitations
- Any conversational wrapper (e.g., `"The answer is 180."` when `expected_answer` is `"180"`) scores `0.0`.

---

## 2. Accuracy (`accuracy`)

### Definition
Calculates the proportion of evaluation items answered correctly according to a configurable deterministic rule (`rule` parameter):

1. **`"exact_or_substring"` (default)**:
   - Marks an item correct (`1.0`) if `normalize_text(response) == normalize_text(expected_answer)`, OR
   - If `record.metadata.get("disallow_substring")` is not `True`, checks whether the normalized expected answer appears inside the normalized response respecting word boundaries (`\b`) on alphanumeric edges.
   - Word boundaries prevent false positive substring matches (for example, expected answer `"18"` will match `"The answer is 18."` but will **not** match `"The answer is 180."`).
   - A number has to stand on its own, see [Numbers](#numbers) (v0.6.0).
2. **`"exact_only"`**:
   - Requires the entire normalized response to match an answer.
3. **`"word_boundary"`**:
   - Checks word-bounded containment directly.

Accuracy checks `expected_answer` first. If it doesn't match, accuracy tries
`metadata.accepted_answers` in order, using the same normalization and rule for each answer.
For the record above, `It's CO2.` passes under the default rule, but `CO20` fails.
With `exact_only` or `disallow_substring: true`, only a full match such as `CO2` passes.

For records with alternatives, `details["matched_answer"]` gives the first matching answer
as written in the record, or `null` if none matched. Records without alternatives keep
their existing details. Accuracy still requires an `expected_answer`.

Accepted answers are new in v0.6.0. When a task lists any, `accuracy` and `exact_match` store
version 0.2.0 with their results, so OpenBench doesn't compare them with older ones as if nothing
had changed. On other tasks `exact_match` scores as before and its version stays 0.1.0, and so does
`accuracy` unless an answer begins or ends with a number.

### Numbers
*v0.6.0.* An expected number, or one at the start or end of an expected answer, has to stand on its own in the reply:

| Expected | Found in | Not found in |
| --- | --- | --- |
| `12` | `12.`, `12.0`, `$12`, `12%`, `10-12`, `10,11,12`, `24.12.2024` | `12.5`, `0.12`, `12,000`, `-12`, `12/20` |
| `1250` | `1,250` | `1,250.5`, `1,250,000`, `11,250` |
| `100000` | `1,00,000`, `100,000` | `1,00,00,000` |
| `-5` | `-5`, also with a typographic minus | `5`, `10-5`, `-5.5` |

- The parts of a date, a range or a version such as `3.1.2` each count as a number of their own. The two parts of a
  fraction don't, so `3/4` has no `3` in it, unless they are the same, as in `5/5`.
- **If all your answers are numbers,** use [`number_match`](#number_match): it reads the final number of the reply and
  compares it by value, so `12.50` counts for `12.5`. It needs a decimal point, so ask for one in your tasks.
- **Version 0.4.0** is stored for tasks whose expected or accepted answers begin or end with a number. Version 0.3.0
  (v0.6.0) didn't read unclear numbers, and older runs can have counted `12.5` as right for `12`. `verdict`, `analyze` and `rank` refuse to compare them with new ones, and
  `compare` and `runs compare` say that the versions differ. To score older answers again, repeat the same `pick` or `run`
  command: it uses the replies that it has stored. For a file of answers, repeat `openbench evaluate`. With `exact_only` and `disallow_substring: true`, nothing changed.

### Unclear numbers
*v0.6.1.* How a number is written depends on the country: `12,5` can be 12.5, or 12 and 5. `accuracy` guesses only where
one meaning makes sense. It says so in the result: in `details["numbers_guessed"]`, in a warning of `evaluate` and `run`,
and in `analyze`, `rank`, `verdict`, `pick`, `suite` and the results page.

| In the reply | Read as | Why there is one meaning |
| --- | --- | --- |
| `12,5`, `12,75` | 12.5, 12.75 | One or two digits behind a comma without a space are decimals. So `12,5` counts for `12.5` and not for `12` |
| `12 500` | 12500, if the expected answer is `12500` | A list of just 12 and 500 would be no answer to it |
| `12,5 %`, `€12,5`, `1,5 km` | 12.5, 12.5, 1.5 | A percent sign, a currency or a unit belongs to one number |
| `12,05`, `12 000` | 12.05, 12000 | Nobody writes 05 or 000 in a list |
| `7,05 + 5,45 = 12,5` | 12.5 | The reply writes its other numbers with a decimal comma |
| `1.250,5`, `1.250.000` | 1250.5, 1250000 | Both signs in one number, or the same one twice |
| `12 500` with a no-break or narrow space | 12500 | Such a space stands inside a number |
| `1,250`, `1,00,000` | 1250, 100000 | As in v0.6.0: the usual and the Indian way to group thousands. Nothing is said about these |

**A list needs a space or a third number.** `12, 5`, `12,5,7` and `(12,5)` are still lists, and `12` is found in them. A
list that is written `12,5` is read as 12.5, so it counts as wrong for `12`. The warning says how many answers count as
wrong because of a guess and names one of them, so you can look at them.

Where two meanings are possible and would give different scores, nothing is guessed. The reply is scored as it is
written, and the number is named in `details["numbers_unclear"]` and in the same warning:

| Expected | In the reply | Scored | Because it could also be |
| --- | --- | --- | --- |
| `12` | `(12,5)` | right | 12.5 |
| `12` | `12 500` | right | 12500 |
| `12000` | `12.000` | wrong | 12000, as in German |
| `12.500` | `12,500` | wrong | 12.5, as in German |
| `120` | `120,130` | wrong | 120 and 130 |
| `12.5` | `(12,5)` | wrong | 12.5, or a point or pair |
| `12` | `12:30`, `Step 12` | right | a time, or the number of a step |

### Limitations
- Does not parse semantic negation (e.g., `"The answer is definitely not 180"` still contains the bounded token `"180"`).

---

## 3. Keyword Coverage (`keyword_coverage`)

### Definition
Evaluates the fraction of expected keywords present in the normalized model response:

- Expected keywords are read from `record.metadata["keywords"]` if provided, or fall back to `[record.expected_answer]`.
- For each keyword $k_i$, checks whether `normalize_text(k_i)` is a substring of `normalize_text(response)`.
- A number at the start or end of a keyword has to be a whole one (v0.6.1): `12` is in `12 kg` and `12.0`, but not in `120`, `12.5`, `12,000` or `-12`. Letters don't matter: `encrypt` is in `encryption`. The parts of `1/2` count as numbers.
- Item score:
  $$\text{score} = \frac{|\text{matched\_keywords}|}{|\text{expected\_keywords}|}$$
- Returns `matched_keywords`, `missing_keywords`, `total_keywords`, and `coverage_percentage` (`0.0` to `100.0`).

### Explicit Methodological Warning
> **Keyword coverage is NOT equivalent to semantic correctness.**
> A model response can include 100% of the target keywords while stating the exact opposite of the intended meaning or using the terms in an unsafe context. Always inspect `exact_match`, `accuracy`, and individual item outputs alongside `keyword_coverage`.
>
> If a reply has a keyword's number only inside another one, it's listed in `details["numbers_inside_others"]`, and `evaluate`, `run`, `analyze`, `rank` and the results page say so. Look at those answers: a typing error in the keyword looks the same.
>
> Tasks with such a keyword get version 0.2.0 of the metric. Older runs on them can have found `12` in `120`, so `analyze` and `rank` refuse to compare them with new ones, and `compare` and `runs compare` say that the versions differ. All others keep 0.1.0.

---

## 4. Regex Match (`regex_match`)

### Definition
Evaluates whether the model response matches a regular expression pattern specified on the item:

- Reads the regex pattern from `item.metadata["answer_pattern"]`.
- By default uses `re.search` to check whether the pattern matches anywhere in the response; set `fullmatch=True` to require `re.fullmatch`.
- By default matching is case-sensitive; set `ignore_case=True` to compile patterns with `re.IGNORECASE`.
- Scores `1.0` (`passed=True`) if the pattern matches, and `0.0` (`passed=False`) otherwise.
- An answer without text scores `0.0`, whatever the pattern. Otherwise a pattern for what must not be said, such as `^(?!.*idiot)`, would count a refused or empty answer as right.
- **Version 0.2.0** is stored if a task has a pattern that fits an empty text. Older runs on such tasks can have counted empty answers as right. `verdict`, `analyze` and `rank` refuse to compare them with new ones, and `compare` and `runs compare` say that the versions differ. To score older answers again, repeat the same `pick` or `run` command: it uses the replies that it has stored. For other tasks the version stays `0.1.0`.
- Compiled patterns are cached and reused; invalid regex patterns raise a `MetricError` naming the item ID.
- **A pattern has 10 seconds for one answer.** Some patterns take longer than anyone can wait on some texts, usually because they repeat something that is itself repeated, such as `^(a+)+$`. Such an answer has no result: it isn't counted as wrong, a warning names the task, and `verdict`, `pick` and `suite` treat it as open. A pattern that ran out of time on 3 answers of a model isn't tried on its others. When all patterns together have used 10 times the limit on a model's answers, each other answer gets 1 second. A pattern that needs too much memory counts as too slow. Write it in a simpler way (`^a+$`), then score the answers again. `time_limit` sets another number of seconds.
- If `metadata.answer_pattern` is absent or empty, `regex_match` falls back to `exact_match` and records `"fallback": "exact_match"` in the result `details`.
- Matching runs on the raw response text (without text normalization) when a regex pattern is provided.

### Configuration in YAML Profiles
Pass `fullmatch`, `ignore_case` or `time_limit` (in seconds) under `metric_options` in a YAML evaluation profile:

```yaml
metrics:
  - regex_match

metric_options:
  regex_match:
    fullmatch: true
    ignore_case: true
```

### When to Use
- Tasks with structured or semi-structured outputs (e.g., extracted numbers, dates, IDs, or formatted answers) where multiple valid surface forms match a pattern.

## `checklist_solved` and `checklist`

A judge model marks each point of a task's checklist and quotes the words that prove it. `checklist_solved` is 1 when every must-pass point is kept and the answer earned enough marks, else 0. `checklist` is the share of the marks earned, from 0 to 1. A point that couldn't be marked is unscored, never 0. Format, options and limits: [checklists.md](checklists.md#let-a-judge-model-mark-the-points).

## `llm_judge`

A judge model scores each response against a rubric; the score is normalised to [0, 1]. Judge failures are left out of the means, not scored 0. Options, cache and limits: [llm_judge.md](llm_judge.md#the-llm_judge-metric-score-every-response-against-a-rubric).

## `number_match`

*v0.6.0.* Scores `1.0` when the final number in the response has the same **value** as `expected_answer`, and `0.0` otherwise. For `8.75`, the replies `8.750` and `35/4` pass, and "It is not 8.75, it is 9." fails. The final number is the first of these that applies, and `details["rule"]` says which one did:

| `rule` | The number that counts |
| --- | --- |
| `boxed` | The one in the last `\boxed{...}`: the first number after its last `=`, else the first in the box. A box with no number is a wrong answer. |
| `answer_marker` | The number that the last "answer is" or "answer:" gives directly, as in "The answer is 19" or "Answer: x = 19". If a calculation or an explanation follows the phrase instead: the first number after the last "answer is", "answer:" or `=`, whichever comes last in the reply. |
| `last_number` | The last number in the reply. |

- **Read as numbers:** `8.75`, `.5`, `-4` (also with a typographic minus), `1,250`, `1,00,000` (grouped the Indian way), `35/4`, `\frac{35}{4}` and `1.5e3`. They are compared as exact fractions. `metric_options: {number_match: {tolerance: 0.01}}` allows a difference of up to 0.01; the default is 0.
- **Left out, not scored 0:** an item whose `expected_answer` is not one number, such as `6x+4` or `50%`. Entries of `metadata.accepted_answers` that are numbers also pass.
- **Not understood:** algebra (`2^10` is not worked out), numbers in words, powers written as `1.5 × 10^3`, decimal commas (`8,75`), and thousands split by spaces or in other groups (`1,00,00`). Units and percent signs are ignored, so `50%` counts as 50. A mixed number (`3 1/2`), a division by zero, or a number of more than 1,000 characters is always wrong.
- A check after a plain answer doesn't replace it: "The answer is 19. Check: 6 × 19 - 12 = 102." reads 19. Without such a phrase the last `=` decides, so "x = 19. Check: 6 × 19 - 12 = 102." reads 102. **Known loss:** a correction that doesn't say "the answer is" again is missed, so "The answer is 12. Wait, that is wrong: 3 × 5 = 15." reads 12. Ask for the answer at the end or in `\boxed{}`.
- **Version 0.2.0** reads `1,00,000` as one number. Results of version 0.1.0 aren't compared with it as if nothing had changed. The same goes for `field_match`.

## `field_match`

*v0.6.0.* For tasks that pull facts out of a text, such as a date, an amount and a name from an email. The response is a JSON object or `name: value` lines, and each expected field is right or wrong. The score is the share of the expected fields that are right, and `passed` means all of them. No judge model is used.

The expected fields are in `expected_answer`, as a JSON object or as `name: value` lines:

```json
{"id": "extract_001", "category": "data_extraction",
 "prompt": "Give the customer, the amount (digits only) and the due date (YYYY-MM-DD) as JSON.\n\nAda Example owes 1,250.50 dollars, to be paid by 4 March 2026.",
 "expected_answer": "{\"customer\": \"Ada Example\", \"amount\": 1250.5, \"due_date\": \"2026-03-04\"}"}
```

For the reply `{"customer": "Ada Example", "amount": "1,250.50", "due_date": "4 March 2026"}` the score is 2/3. `details["fields"]` says for each field whether it is `right`, `wrong` or `missing`, with the expected value and the one that was found. Here `due_date` is `wrong`.

If `metadata.expected_fields` holds an object, it is used instead of `expected_answer`.

How a field is compared depends on the expected value:

| Expected value | Right when |
| --- | --- |
| A number, such as `8.75` or `"1,250"` | The reply's value is one number of the same value, read as in `number_match`: `8.750` and `35/4` are right for `8.75`, and `1,00,000` for `100000`. Units, currency signs and percent signs are not read, so `$1,250` is wrong for `1250`, unless you turn on `units: ignore` (below). |
| A date written `YYYY-MM-DD` | It is the same date, written the same way. Any other way of writing it is wrong. |
| `true` or `false` | It is the same, as a JSON value or as a word. `yes` is wrong. |
| `null` or an empty text | The field is there and is `null` or empty. If the field isn't there, it is missing. |
| A list | It has the same items in the same order. |
| An object | Every expected field inside it is right. It counts as one field. |
| Any other text | The text is the same after the usual normalisation, which ignores upper and lower case. A number that starts with a zero, such as the postcode `01234`, is text. |

- **Units and currency signs:** `metric_options: {field_match: {units: ignore}}` also accepts a number with one of them; the default is `strict`. For an expected `1250`, `$1,250`, `1250 USD` and `€ 1250` are then right, and so is `12 kg` for `12`.
    - It applies only where the expected value is a number without a unit. An expected `5 lb` is text, as before, so `5 kg` is wrong for it.
    - A currency sign or code may stand in front or behind (`-$5` is read too), and a common unit, `%` or a word such as `items` only behind. The units are a fixed list. One that isn't on it, one on both sides (`$1250 USD`), or a word that changes the number (`5k`, `5 million`, `5 lakh`) is wrong.
    - **The risk:** nothing checks that it is the right unit. `5 minutes` counts for an expected `5` that means hours, `€5` for one that means dollars. Say in the prompt which unit you want, and read `units_left_out`, which `details["fields"]` then has for each field.
- **Names:** `due_date`, `Due date` and `due-date` are the same field. Fields that nobody asked for are listed in `extra_fields` and don't lower the score.
- **A field given twice** is right only if both values are.
- **JSON in a longer reply:** text around it and a code fence are fine. With several objects, the last one that has an expected field counts. Broken JSON is not repaired.
- **Lines:** one field per line. A bullet, a number, bold marks and quotes around the value are taken off. Tables are not read.
- **Left out, not scored 0:** an item whose `expected_answer` has no fields, such as `Oslo`. If no task in the dataset has any, the run stops before the first request.
- **Not used:** `metadata.accepted_answers`. Say in the prompt how each value should be written, because another wording is wrong.
