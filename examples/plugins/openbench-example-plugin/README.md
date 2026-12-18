# OpenBench example plugin

This package demonstrates all three plugin entry point groups in one offline run.
It needs no model downloads, API keys, or GPU.

| Plugin | Entry point name | What it does |
| --- | --- | --- |
| Dataset source | `example_addition_tasks` | Supplies two integer-addition prompts and their reference answers. |
| Provider | `example_addition` | Parses the prompt and computes the sum without reading the reference answer. |
| Metric | `example_answer_match` | Gives 1 for an exact answer after trimming whitespace, and 0 otherwise. |

## Install and run

From the OpenBench repository root in an activated Python 3.10+ virtual environment:

```bash
python -m pip install -e .
python -m pip install -e examples/plugins/openbench-example-plugin
openbench plugins list
openbench run --dataset plugin:example_addition_tasks --provider example_addition --model addition-demo --metrics example_answer_match --experiments-dir example-runs --no-cache
```

The run should answer `5` and `12`, with two passing items. Open the run's
`evaluation.json` under `example-runs/` to see both responses and their scores.
Use a fresh output directory if you want to keep runs separate.

To build your own plugin, rename the package and the entry points in
`pyproject.toml`, then replace the example's classes and dataset loader under
`src/`. Keep dataset answers separate from provider inputs so that the metric
actually tests the provider. Run `python scripts/check_example_plugin.py` from
the repo root to exercise the shipped example in a fresh environment.
