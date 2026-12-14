"""Install and exercise the example plugin in a fresh virtual environment."""

import json
import os
import subprocess
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "examples" / "plugins" / "openbench-example-plugin"
DIST = "openbench-example-plugin"
PROVIDER = "example_addition"
METRIC = "example_answer_match"
DATASET = "example_addition_tasks"


def main() -> None:
    if not (PLUGIN / "pyproject.toml").is_file():
        raise FileNotFoundError(f"No installable example at {PLUGIN}")
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "OPENBENCH_DISABLE_PLUGINS"):
        env.pop(name, None)
    with tempfile.TemporaryDirectory(prefix="openbench-example-") as tmp:
        root = Path(tmp)
        venv.EnvBuilder(with_pip=True).create(root / "venv")
        windows = os.name == "nt"
        bin_dir = root / "venv" / ("Scripts" if windows else "bin")
        python = bin_dir / ("python.exe" if windows else "python")
        openbench = bin_dir / ("openbench.exe" if windows else "openbench")

        def run(*args: str | Path) -> str:
            result = subprocess.run(
                args, cwd=root, env=env, text=True, capture_output=True, timeout=180, check=False
            )
            if result.returncode:
                raise RuntimeError(
                    f"{args} exited {result.returncode}\n{result.stdout}{result.stderr}"
                )
            return result.stdout

        run(python, "-m", "pip", "install", "-e", ROOT, "-e", PLUGIN)
        discovery = json.loads(run(openbench, "plugins", "list", "--format", "json"))
        assert {
            (row["kind"], row["name"], row["distribution"]) for row in discovery["plugins"]
        } == {("providers", PROVIDER, DIST), ("metrics", METRIC, DIST), ("datasets", DATASET, DIST)}

        experiments = root / "runs"
        run(
            openbench,
            "run",
            "--dataset",
            f"plugin:{DATASET}",
            "--provider",
            PROVIDER,
            "--model",
            "addition-demo",
            "--metrics",
            METRIC,
            "--experiments-dir",
            experiments,
            "--no-cache",
        )
        (report_path,) = experiments.rglob("evaluation.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["model"]["model_provider"] == PROVIDER
        assert report["model"]["inference_config"]["plugin"]["distribution"] == DIST
        assert [
            (r["model_response"], r["metrics"][METRIC]["score"])
            for r in report["individual_results"]
        ] == [("5", 1.0), ("12", 1.0)]
        assert report["aggregate_results"][METRIC]["passed_items"] == 2

        # A deliberately wrong gold answer must not affect generation.
        run(
            python,
            "-c",
            """
from openbench.adapters.base import create_provider
from openbench.dataset import DatasetRecord
from openbench.metrics import create_metric

record = DatasetRecord(id="probe", category="math", prompt="17 + 2", expected_answer="18")
response = create_provider("example_addition", model_name="demo").generate_one(record)
assert response.response == "19"
metric = create_metric("example_answer_match")
assert metric.compute_item(record, "19").score == 0.0
assert metric.compute_item(record, " 18 ").score == 1.0
""",
        )
        print(
            "Example plugin: three entry points found; two correct answers; wrong answer scored 0."
        )


if __name__ == "__main__":
    main()
