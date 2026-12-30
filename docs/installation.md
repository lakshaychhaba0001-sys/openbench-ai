# Installation Guide

OpenBench AI requires **Python 3.10 or newer** (the test suite is run on Python 3.10, 3.11, 3.12 and 3.13 on Linux) and requires zero third-party runtime dependencies for its core library and CLI.

```bash
python -m pip install openbench-ai
```

This installs the current release with the built-in datasets. Go on with [your first test](#your-first-test). The two ways below install from the source, for development or for the scripts in `examples/`.

## 1. Local Editable Installation (Recommended for Development)

```bash
git clone https://github.com/lakshaychhaba0001-sys/openbench-ai.git
cd openbench-ai

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Upgrade pip and install OpenBench AI with dev extras
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## 2. Core-Only Installation (Zero Third-Party Dependencies)

```bash
python -m pip install -e .
```

Wheel installs (`pip install openbench-ai`) also bundle the built-in `datasets/` catalog, so `openbench list-datasets` and examples referencing `datasets/...` work from any directory when neither a source-tree `datasets/` folder nor a `datasets/` folder in the current directory exists.

## 3. Verify CLI & Package Import

```bash
openbench --version
# Expected output (Python version and platform will differ):
# openbench 0.6.0 (Python 3.12.4, Linux-6.8.0-x86_64-with-glibc2.39)

python -c "import openbench; print(openbench.__version__)"
# Expected output: 0.6.0
```

### Your first test

*New in v0.6.0.* `openbench init` writes a small test that runs right away:

```bash
openbench init
openbench suite run my_test.json
```

It writes `my_tasks/`, with three example tasks as [text files](task_folders.md), and `my_test.json`, a
[test file](suites.md) that compares two models. The first run uses the mock provider: it needs no key, costs nothing
and asks no real model. `my_tasks/README.md` then shows how to use real models and your own tasks.

If you know which models to compare, name them at the start:

```bash
openbench init --dir support --provider ollama --model llama3.2:3b qwen2.5:7b
```

If you have a list of questions, start from that. This makes one task for each question, and one checklist for all of
them that you fill in. It shows what it read before it writes anything:

```bash
openbench init --from questions.txt
```

[Your own tasks as text files](task_folders.md#start-from-a-list-of-questions) explains how the file is read.

Hosted models work too, with `--endpoint` for the address and `--api-key-env` for the name of the variable that holds
the key. `init` sends nothing, and it never replaces a file that exists.

## 4. Optional Extras

| Extra | Installs | Used for |
| --- | --- | --- |
| `dev` | pytest, pytest-xdist, ruff, PyYAML, jsonschema | Tests, linting, YAML profiles, JSON Schema checks |
| `config` | PyYAML | YAML profiles |
| `metrics` | jsonschema | `structured_output` JSON Schema validation |
| `semantic` | sentence-transformers | Neural `semantic_similarity` |
| `huggingface` | transformers, torch | The experimental Hugging Face adapter |
| `hub` | datasets, huggingface_hub | [Import a dataset from the Hugging Face Hub](benchmark_tools.md#import-from-the-hugging-face-hub) |
| `stats-ref` | numpy, scipy, statsmodels | **Tests only**: the statistical reference cross-checks in `tests/reference`. The library never imports them. |
| `docs` | mkdocs, mkdocs-material | Building the documentation site |
| `all` | All runtime integrations above | |

Statistics, repeated runs, paired comparison, ranking, sample-size planning, the LLM judge, human preferences, HTML reports and the dashboard need no extra. Audits need none either, except the semantic near-duplicate check, which uses `semantic`.

## 5. Offline / Air-Gapped Environment Installation

```bash
python -m pip install --no-build-isolation --no-deps -e .
```

## 6. Running with Docker

OpenBench AI can be run in a container without installing Python locally. The image is built on `python:3.12-slim` with the core package only (no optional extras), runs as a non-root user, and uses `openbench` as its entrypoint.

### Build the Image

```bash
docker build -t openbench .
```

Verify the container works:

```bash
docker run --rm openbench --version
```

### Mounting a Working Directory (Non-Root Permissions)

The image contains only the `openbench` package, not the repository's `datasets/` folder. The examples below that reference `datasets/reasoning/sample.jsonl` assume you run them from the repository root; otherwise, pass the path to your own dataset under the mounted folder.

Because the container runs as a non-root user, mounting a host directory with `-v "$PWD:/work"` can fail with permission errors when writing evaluation outputs unless the container process matches your host user's UID and GID. Pass `--user "$(id -u):$(id -g)"` so OpenBench can write results to the mounted folder:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$PWD:/work" \
  -w /work \
  openbench run \
  --dataset datasets/reasoning/sample.jsonl \
  --provider mock \
  --model demo-model \
  --experiments-dir /work/results \
  --no-cache
```

### Reaching an Ollama Server Running on the Host

* **Linux (`--network host` — recommended):** Sharing the host network lets the container reach Ollama at `http://localhost:11434`, which remains a loopback address and passes OpenBench's endpoint security checks without extra configuration:

```bash
docker run --rm \
  --network host \
  --user "$(id -u):$(id -g)" \
  -v "$PWD:/work" \
  -w /work \
  openbench run \
  --dataset datasets/reasoning/sample.jsonl \
  --provider ollama \
  --model llama3.2 \
  --endpoint http://localhost:11434 \
  --experiments-dir /work/results
```

* **macOS and Windows (Docker Desktop):** The host machine is exposed inside the container at `http://host.docker.internal:11434`. Start Ollama on the host with `OLLAMA_HOST=0.0.0.0 ollama serve` so it listens beyond localhost.

> **Security note:** Binding Ollama with `OLLAMA_HOST=0.0.0.0` makes the Ollama server reachable from your entire local network, not only from the Docker container. Only use this on a trusted network or restrict port `11434` with your host firewall.

Because `host.docker.internal` is a non-loopback hostname, OpenBench's endpoint security validation blocks plain `http://` unless `allow_remote_http` is enabled. There is no CLI flag for this option—it must be set in the `provider:` section of a config file (for example, a copy of `configs/local_ollama.yaml` saved as `local_ollama_docker.yaml` in your working directory; see the [Local Ollama Integration Guide](ollama.md)):

```yaml
provider:
  name: ollama
  model: llama3.2
  endpoint: http://host.docker.internal:11434
  allow_remote_http: true
```

Run the container with `--config`:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$PWD:/work" \
  -w /work \
  openbench run \
  --config /work/local_ollama_docker.yaml \
  --experiments-dir /work/results
```
