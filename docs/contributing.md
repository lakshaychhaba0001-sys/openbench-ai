# Developer & Contributor Guide

This document supplements the root [CONTRIBUTING.md](https://github.com/lakshaychhaba0001-sys/openbench-ai/blob/main/CONTRIBUTING.md) with architectural notes for extending OpenBench AI.

## Directory Layout Conventions

- `src/openbench/`: All importable library and CLI code. Do not place test fixtures or scripts inside `src/openbench/`.
- `datasets/<category>/`: Standardized JSONL files. Every record must pass `DatasetLoader.load_file()`.
- `tests/`: Automated unit and integration tests corresponding 1-to-1 with core modules (`test_dataset.py`, `test_metrics.py`, `test_evaluator.py`, `test_comparison.py`, `test_reporting.py`, `test_cli.py`).

## Adding New CLI Subcommands

When adding new subcommands in `src/openbench/cli.py`:
1. Keep business logic inside core modules (`dataset.py`, `evaluator.py`, `comparison.py`, `reporting.py`).
2. Add the subparser in `build_parser()`.
3. Create a dedicated handler function `_handle_<subcommand>(...) -> int` that returns standard POSIX exit codes (`0` for success, `1` for runtime/validation errors, `2` for CLI usage errors).
4. Add end-to-end tests invoking `main([...])` in `tests/test_cli.py`.

---

## Optional: pre-commit

Ruff lint is checked in CI. To run the same Ruff check automatically on each commit:

```bash
pip install -e ".[dev]"
pre-commit install
```

The hooks use Ruff version 0.17.6, pinned in `.pre-commit-config.yaml` and in both CI workflows, so local and CI results agree.

---

## Running the tests side by side

Plain `pytest` runs one test after the other. To run them side by side, one process for each processor of your computer:

```bash
pytest -n auto --dist worksteal
```

The CI jobs do this too. `pytest-xdist` comes with the `dev` extra. If you installed that a while ago, run
`pip install -e ".[dev]"` once more.

So a new test must not get in the way of another one that runs at the same moment:

- Write only below `tmp_path`, never in the repository or in a folder with a fixed name.
- Let the system choose a port for a test server: `("127.0.0.1", 0)`.
- Don't expect something to be done within a second or two. Wait for the event itself, with a generous limit.
- To press Ctrl+C, use `tests/_ctrl_c.py`.
