"""Import local benchmark files or Hugging Face Hub splits into OpenBench's JSONL format.

Supported row formats (only an explicit Hub source needs the network):

* ``qa-jsonl`` / ``qa-csv`` / ``qa-json``: question/answer pairs. Field names default to
  ``question`` and ``answer`` and can be changed with ``question_field`` / ``answer_field``.
* ``mcq-jsonl`` / ``mcq-json``: multiple choice. ``question``, ``choices`` (a list, or an object
  such as ``{"A": ..., "B": ...}``) and ``answer`` (a letter, a 0-based index, or the text of the
  right choice).
* ``qa-json`` / ``mcq-json`` read a single JSON file containing either a JSON array of row objects
  or an object with a ``data`` list.
* ``mcq-csv``: multiple choice in the common column layout ``question, A, B, C, D, answer``
  (extra lettered columns are used too; a header row is required).

Multiple-choice prompts list the choices as ``A. ...`` lines and ask for the letter only, so
``exact_match`` scores them fairly; the reference answer is the letter.

Every record keeps its original ID and position in ``metadata.source_id`` / ``source_index``.
Hub imports also record the dataset, config, split and exact revision. Records that
cannot be converted are skipped and listed with the reason. The output is validated with the
normal dataset loader.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openbench.exceptions import ConfigurationError
from openbench.jsonread import read_json

FORMATS = ("qa-jsonl", "qa-csv", "qa-json", "mcq-jsonl", "mcq-csv", "mcq-json")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MCQ_INSTRUCTION = "Answer with the letter of the correct option only."
_ID_SAFE = re.compile(r"[^A-Za-z0-9_.\-:]+")


@dataclass
class ImportResult:
    records: list[dict[str, Any]]
    skipped: list[dict[str, Any]] = field(default_factory=list)

    def to_jsonl(self) -> str:
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.records)


@dataclass(frozen=True)
class HubSource:
    """A single split. Resolve a branch or tag once, before reading any rows."""

    name: str
    split: str
    config: str | None = None
    revision: str | None = None

    def read(self, columns: list[str]) -> tuple[Iterable[tuple[int, Any]], dict[str, Any]]:
        try:
            from datasets import config as datasets_config
            from datasets import load_dataset
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise ConfigurationError(
                'Hub imports require the optional hub extra. Run pip install "openbench-ai[hub]".'
            ) from exc

        try:
            info = HfApi().dataset_info(self.name, revision=self.revision)
        except Exception as exc:
            raise ConfigurationError(
                f"Cannot resolve Hub dataset {self.name!r} at {self.revision or 'main'!r}. "
                "Check the dataset ID, revision and access permissions."
            ) from exc
        if not re.fullmatch(r"[0-9a-fA-F]{40}", info.sha or ""):
            raise ConfigurationError(f"No commit SHA returned for Hub dataset {self.name!r}.")

        # A local directory can have the same name. Keep the fallback cache specific
        # to this commit too, so a network error cannot select another revision.
        try:
            rows = load_dataset(
                f"hf://datasets/{self.name}",
                name=self.config,
                split=self.split,
                revision=info.sha,
                cache_dir=str(Path(datasets_config.HF_DATASETS_CACHE) / "openbench" / info.sha),
                trust_remote_code=False,
            )
        except Exception as exc:
            raise ConfigurationError(
                f"Cannot load split {self.split!r} of Hub dataset {self.name!r}. "
                "Check the config and split. Dataset scripts are disabled."
            ) from exc
        for column in columns:
            if column not in rows.column_names:
                raise ConfigurationError(
                    f"No column {column!r} in split {self.split!r} of {self.name!r}."
                )

        origin = {
            "hub_dataset": self.name,
            "hub_config": rows.config_name,
            "hub_split": self.split,
            "hub_revision": info.sha,
        }
        licence = (info.card_data or {}).get("license")
        if licence:
            origin["hub_license"] = licence
        return enumerate(rows, start=1), origin


def _read_rows(path: Path, fmt: str) -> list[tuple[int, Any]]:
    text = path.read_text(encoding="utf-8-sig")
    if fmt.endswith("jsonl"):
        rows = []
        for i, line in enumerate(text.split("\n"), start=1):
            if not line.strip():
                continue
            try:
                rows.append((i, read_json(line)))
            except json.JSONDecodeError as exc:
                rows.append((i, exc))
        return rows
    if fmt.endswith("-json"):
        try:
            parsed = read_json(text)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Invalid JSON in {path}: {exc}") from exc
        if isinstance(parsed, dict) and isinstance(parsed.get("data"), list):
            items = parsed["data"]
        elif isinstance(parsed, list):
            items = parsed
        else:
            raise ConfigurationError(
                f"{path} must contain a JSON array or an object with a 'data' list"
            )
        return list(enumerate(items, start=1))  # 1-based item numbers in skipped-row messages
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ConfigurationError(f"{path} has no header row")
    return [(i, row) for i, row in enumerate(reader, start=2)]


def _clean_id(value: Any) -> str:
    return _ID_SAFE.sub("_", str(value)).strip("_")[:120]


def _mcq_choices(row: dict[str, Any], fmt: str) -> list[str]:
    if fmt == "mcq-csv":
        choices = []
        for letter in LETTERS:
            if letter in row and row[letter] not in (None, ""):
                choices.append(str(row[letter]).strip())
            elif letter in row:
                break
            else:
                break
        return choices
    raw = row.get("choices", row.get("options"))
    if isinstance(raw, list):
        return [str(c).strip() for c in raw]
    if isinstance(raw, dict):
        keys = sorted(raw)
        return [str(raw[k]).strip() for k in keys]
    raise ValueError("missing 'choices' (a list or an object)")


def _mcq_answer_letter(answer: Any, choices: list[str]) -> str:
    if isinstance(answer, bool):
        raise ValueError("answer must be a letter, an index or the choice text")
    if isinstance(answer, int):
        if not 0 <= answer < len(choices):
            raise ValueError(f"answer index {answer} is out of range")
        return LETTERS[answer]
    text = str(answer).strip()
    if len(text) == 1 and text.upper() in LETTERS[: len(choices)]:
        return text.upper()
    if text.isdigit() and int(text) < len(choices):
        return LETTERS[int(text)]
    matches = [i for i, c in enumerate(choices) if c.strip().casefold() == text.casefold()]
    if len(matches) == 1:
        return LETTERS[matches[0]]
    raise ValueError(f"answer {text!r} does not match a choice letter, index or text")


def import_benchmark(
    path: str | Path | HubSource,
    fmt: str,
    *,
    category: str,
    id_prefix: str | None = None,
    source: str | None = None,
    license_name: str | None = None,
    difficulty: str | None = None,
    question_field: str = "question",
    answer_field: str = "answer",
    id_field: str = "id",
) -> ImportResult:
    """Convert a local file or a Hub split with the same per-row checks."""
    if fmt not in FORMATS:
        raise ConfigurationError(f"Unsupported format '{fmt}'. Use one of: {', '.join(FORMATS)}")
    target = path if isinstance(path, HubSource) else Path(path)
    if isinstance(target, Path) and not target.is_file():
        raise FileNotFoundError(f"Input file does not exist: {target}")
    if not category or not category.strip():
        raise ConfigurationError("A category is required")
    if difficulty is not None and difficulty not in ("easy", "medium", "hard"):
        raise ConfigurationError("difficulty must be easy, medium or hard")
    if isinstance(target, HubSource):
        columns = [question_field, answer_field]
        if id_field != "id":  # An absent default ID is filled in by position.
            columns.append(id_field)
        rows, origin = target.read(columns)
        source = source or target.name
        # OpenBench dataset cards use a string. Preserve a multi-licence list as well.
        if not license_name:
            licence = origin.get("hub_license")
            if isinstance(licence, list):
                license_name = ", ".join(licence)
            else:
                license_name = origin.pop("hub_license", None)
    else:
        rows = _read_rows(target, fmt)
        origin = {"source_file": target.name}

    local_csv = isinstance(target, Path) and fmt.endswith("-csv")
    prefix = _clean_id(id_prefix or category)
    result = ImportResult(records=[])
    seen: set[str] = set()
    for index, (line, row) in enumerate(rows):
        try:
            if isinstance(row, Exception):
                raise ValueError(f"invalid JSON ({row})")
            if not isinstance(row, dict):
                raise ValueError("row is not an object")
            if None in row:
                raise ValueError("row has more cells than the header")
            if local_csv and None in row.values():
                raise ValueError("row has fewer cells than the header")
            question = row.get(question_field)
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"missing or empty '{question_field}'")
            original_id = row.get(id_field)
            if fmt.startswith("mcq"):
                choices = _mcq_choices(row, fmt)
                if len(choices) < 2:
                    raise ValueError("fewer than two choices")
                if len(choices) > len(LETTERS):
                    raise ValueError(f"more than {len(LETTERS)} choices (A-Z)")
                if any(not c for c in choices):
                    raise ValueError("empty choice text")
                letter = _mcq_answer_letter(row.get(answer_field), choices)
                options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
                prompt = f"{question.strip()}\n\n{options}\n\n{MCQ_INSTRUCTION}"
                expected = letter
                extra = {"choices": choices, "answer_text": choices[LETTERS.index(letter)]}
            else:
                answer = row.get(answer_field)
                if isinstance(answer, (int, float)) and not isinstance(answer, bool):
                    answer = str(answer)
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError(f"missing or empty '{answer_field}'")
                prompt, expected, extra = question.strip(), answer.strip(), {}
            suffix = _clean_id(original_id) if original_id not in (None, "") else f"{index + 1:05d}"
            rid = f"{prefix}_{suffix}"
            if rid in seen:
                rid = f"{prefix}_{index + 1:05d}"
            if rid in seen:
                raise ValueError(f"duplicate ID {rid}")
            seen.add(rid)
            metadata: dict[str, Any] = {
                "source_id": None if original_id in (None, "") else str(original_id),
                "source_index": index,
                **origin,
                "import_format": fmt,
                **extra,
            }
            if source:
                metadata["source"] = source
            if license_name:
                metadata["license"] = license_name
            if difficulty:
                metadata["difficulty"] = difficulty
            result.records.append({"id": rid, "category": category.strip(), "prompt": prompt, "expected_answer": expected, "metadata": metadata})
        except ValueError as exc:
            result.skipped.append({"line": line, "reason": str(exc)})
    return result
