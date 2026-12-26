# OpenBench AI

**Is the difference between two LLMs real, or noise?**

OpenBench AI is statistically sound LLM benchmarking in Python. It runs models on your
datasets, compares them question by question with confidence intervals and exact tests, ranks
several models with uncertainty, measures run-to-run variability, collects blinded human
preferences and checks that datasets and runs can be trusted. The core install has no runtime
dependencies.

```bash
pip install openbench-ai
```

This site follows the `main` branch. Options whose help text starts with `v0.6.0:`, and the
other entries under "Unreleased" in the
[changelog](https://github.com/lakshaychhaba0001-sys/openbench-ai/blob/main/CHANGELOG.md), are
not in the 0.5.2 release on PyPI yet. To use them now, install from a clone of the repository
([Installation](installation.md)).

## Start here

| You want to | Command | Read |
| --- | --- | --- |
| **Try it:** a small example test, free and without a key | `openbench init` | [Your first test](installation.md#your-first-test) |
| **Compare models once** on your own tasks | `openbench pick` | [Which model for your work?](pick.md) |
| **Compare without a key:** paste the answers from a chat window | `openbench paste` | [Compare models without an API key](paste_answers.md) |
| **Keep a test that you repeat:** the same tasks every time | `openbench suite` | [Tests you can repeat](suites.md) |

These four are new in v0.6.0. `openbench --help` lists every command, in groups.

## Everything else

| If you want to… | Read |
| --- | --- |
| Install it and run a first comparison | [Installation](installation.md), [Usage](usage.md) |
| Know whether model B really beats model A | [Model comparison](model_comparison.md), [Reading a comparison report](reading_a_report.md) |
| Rank several models, or plan how many questions you need | [Ranking and planning](ranking_and_planning.md) |
| Compare two models on your own computer, with a local judge and no key | [Two local models](cookbook_local_pick.md) |
| Run any model: Ollama, vLLM, LM Studio, llama.cpp or a hosted API | [Providers](providers.md), [Ollama](ollama.md) |
| Measure run-to-run variability | [Repeated runs](repeated_runs.md) |
| Compare with people, or use an LLM judge you can measure | [Human preferences](human_preferences.md), [LLM judge](llm_judge.md) |
| Check a benchmark before trusting it | [Quality audits](quality_audits.md), [Benchmark tools](benchmark_tools.md) |
| Share results with people who don't use Python | [HTML reports and dashboard](dashboard.md) |
| Extend OpenBench with your own metrics, providers or datasets | [Plugins](plugins.md), [Custom providers](custom_provider.md) |
| Understand the statistics, or look up a word | [Glossary](glossary.md), [Statistical methodology](statistical_methodology.md) |
| Fix an error | [Troubleshooting](troubleshooting.md) |

## Principles

- **The tool never claims more than the statistics support.** A non-significant difference is
  never reported as equivalence, and every interval says what it covers.
- **Every number carries its provenance:** input checksums, seeds, parameters and environment.
- **The core install has no runtime dependencies.** Optional features live in extras.

The project is open source (MIT) and welcomes contributions: see the
[repository](https://github.com/lakshaychhaba0001-sys/openbench-ai), the
[good first issues](https://github.com/lakshaychhaba0001-sys/openbench-ai/labels/good%20first%20issue)
and [contributing notes](contributing.md).
