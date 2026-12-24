# Check a model in GitHub Actions

A workflow that asks two models the same tasks, keeps the report and fails when the candidate is
worse than the model you use now.

**This needs the first release after 0.5.2.** Until it is out, the install step fails, because
versions up to 0.5.2 have no `openbench suite`.

1. Copy `openbench-eval.yml` to `.github/workflows/`.
2. Copy the folder `evals/` to the top of your repository.
3. Push. The job runs with the mock provider, which is not a real model, so it needs no secret and
   costs nothing.

To see how it reacts, give the candidate in `evals/suite.json` some wrong answers:

| `"mock_error_rate"` of the candidate | Result |
| --- | --- |
| left out | Passes: not worse by 10 percentage points or more |
| `0.05` | Passes with a note: one or two wrong answers can be luck, so it isn't settled |
| `0.5` | Fails: worse |

**With 30 tasks this stops only a large drop.** A model that is worse by 10 percentage points still gets through
about 8 times in 10, and one that is worse by 20 percentage points about 3 to 6 times in 10. For smaller drops,
use 100 tasks or more, and leave out `--not-settled ok`.

Then put in your own [tasks and models](../../docs/suites.md). The comments in the workflow say
where the key of a real provider goes. What "worse" means, and how many tasks you need, is
explained in [Tests you can repeat](../../docs/suites.md#fail-when-a-model-got-worse).
