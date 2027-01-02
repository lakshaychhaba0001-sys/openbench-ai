"""Dataset loading, validation, ID filtering, and checksum calculation for OpenBench AI."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from openbench.checklist import ChecklistError, ChecklistPoint, parse_checklist
from openbench.exceptions import DatasetValidationError, EmptyDatasetError
from openbench.fileread import read_text
from openbench.jsonread import read_json

REQUIRED_RECORD_FIELDS = ("id", "category", "prompt", "expected_answer")
ALLOWED_DIFFICULTIES = {"easy", "medium", "hard"}
ALLOWED_FIELD_TYPES = {
    "str",
    "int",
    "float",
    "bool",
    "list",
    "dict",
    "number",
    "string",
    "integer",
    "boolean",
    "array",
    "object",
}
_VALID_ID_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.\-:]+$")


@dataclass(frozen=True)
class IdFilterSpec:
    """Validated specification of an ID filter loaded from an `--ids-file` or ID list."""

    selected_ids: list[str]
    duplicate_ids_removed: list[str]
    source_path: str | None = None

    @property
    def checksum(self) -> str:
        """Compute deterministic SHA-256 checksum over the ordered unique selected IDs."""
        canonical = json.dumps(self.selected_ids, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "selected_ids_count": len(self.selected_ids),
            "selected_ids": list(self.selected_ids),
            "duplicate_ids_removed": list(self.duplicate_ids_removed),
            "selected_ids_checksum": self.checksum,
        }


def load_ids_file(file_path: str | Path) -> IdFilterSpec:
    """Load and validate an ID filter file (plain text with one ID per line, or a JSON array of IDs).

    Validation Rules:
    - Raises `FileNotFoundError` if `file_path` does not exist.
    - Raises `DatasetValidationError` if `file_path` is a directory, contains invalid characters,
      or contains zero valid IDs.
    - Supports plain text (ignoring blank lines and `#` comment lines) or a JSON array of strings.
    - Deduplicates repeated IDs while preserving first-seen deterministic ordering and recording
      duplicates in `duplicate_ids_removed`.
    """
    target = Path(file_path)
    if not target.exists():
        raise FileNotFoundError(f"ID filter file does not exist: {target}")
    if target.is_dir():
        raise DatasetValidationError(
            "Expected an ID filter file path, but received a directory",
            file_path=target,
        )

    try:
        raw_text = target.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            f"ID filter file is not valid UTF-8 text: {exc}",
            file_path=target,
        ) from exc

    if not raw_text.strip():
        raise EmptyDatasetError(
            "ID filter file is empty or contains only whitespace",
            file_path=target,
        )

    stripped_all = raw_text.strip()
    raw_entries: list[tuple[int, str]] = []

    if stripped_all.startswith("["):
        try:
            parsed = read_json(stripped_all)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"Malformed JSON array in ID filter file: {exc.msg}",
                file_path=target,
                line_number=exc.lineno,
            ) from exc
        if not isinstance(parsed, list):
            raise DatasetValidationError(
                "JSON ID filter file must contain a top-level array of string IDs",
                file_path=target,
            )
        for idx, item in enumerate(parsed, start=1):
            if not isinstance(item, str) or not item.strip():
                raise DatasetValidationError(
                    f"Invalid ID entry at index {idx} in JSON ID filter file; expected non-empty string",
                    file_path=target,
                )
            raw_entries.append((idx, item.strip()))
    else:
        for lineno, line in enumerate(raw_text.splitlines(), start=1):
            clean = line.strip()
            if not clean or clean.startswith("#"):
                continue
            if not _VALID_ID_TOKEN_RE.match(clean):
                raise DatasetValidationError(
                    f"Invalid dataset ID '{clean}' on line {lineno} of ID filter file "
                    "(IDs must contain only alphanumeric characters, underscores, hyphens, dots, or colons)",
                    file_path=target,
                    line_number=lineno,
                )
            raw_entries.append((lineno, clean))

    if not raw_entries:
        raise EmptyDatasetError(
            "ID filter file contains no valid dataset IDs after ignoring comments and blank lines",
            file_path=target,
        )

    unique_ids: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []

    for _, item_id in raw_entries:
        if item_id in seen:
            if item_id not in duplicates:
                duplicates.append(item_id)
        else:
            seen.add(item_id)
            unique_ids.append(item_id)

    return IdFilterSpec(
        selected_ids=unique_ids,
        duplicate_ids_removed=duplicates,
        source_path=target.as_posix(),
    )


@dataclass(frozen=True)
class DatasetRecord:
    """Represents a single standardized evaluation item."""

    id: str
    category: str
    prompt: str
    expected_answer: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source_file: str | None = None
    line_number: int | None = None

    @property
    def difficulty(self) -> str:
        """Return the difficulty level from metadata, defaulting to 'unspecified'."""
        val = self.metadata.get("difficulty", "unspecified")
        return str(val) if val is not None else "unspecified"

    @property
    def tags(self) -> list[str]:
        """Return list of tags from metadata."""
        raw_tags = self.metadata.get("tags", [])
        if isinstance(raw_tags, list):
            return [str(tag) for tag in raw_tags]
        return []

    @property
    def keywords(self) -> list[str]:
        """Return expected keywords for keyword coverage evaluation."""
        raw_keywords = self.metadata.get("keywords")
        if isinstance(raw_keywords, list) and raw_keywords:
            return [str(k) for k in raw_keywords if str(k).strip()]
        cleaned = self.expected_answer.strip()
        if not cleaned:
            return []
        return [cleaned]

    @property
    def accepted_answers(self) -> list[str]:
        """Return optional accepted alternative answers from metadata."""
        raw = self.metadata.get("accepted_answers")
        if isinstance(raw, list):
            return [str(a) for a in raw if str(a).strip()]
        return []

    @property
    def refusal_is_right(self) -> bool:
        """True when the task itself says that refusing is a right answer to it (v0.6.1). A tag never says that."""
        return self.metadata.get("refusal_is_right") is True

    @property
    def has_reference(self) -> bool:
        """True when the record has an expected answer (v0.6.0). Tasks with a checklist may not."""
        return bool(self.expected_answer.strip())

    @property
    def checklist(self) -> tuple[ChecklistPoint, ...]:
        """Return the points of ``metadata.checklist``, or ``()`` when there is none (v0.6.0).

        Raises ``ChecklistError`` for a malformed one, which a loaded dataset can't contain.
        """
        raw = self.metadata.get("checklist")
        return () if raw is None else parse_checklist(raw)

    @property
    def language(self) -> str:
        """Return ISO language code from metadata, defaulting to 'en'."""
        val = self.metadata.get("language", "en")
        return str(val).strip() if val is not None and str(val).strip() else "en"

    @property
    def source(self) -> str:
        """Return dataset record provenance/source from metadata, defaulting to 'original'."""
        val = self.metadata.get("source", "original")
        return str(val).strip() if val is not None and str(val).strip() else "original"

    @property
    def record_version(self) -> str:
        """Return record-level version from metadata, defaulting to '0.1.0'."""
        val = self.metadata.get("version", "0.1.0")
        return str(val).strip() if val is not None and str(val).strip() else "0.1.0"

    @property
    def rationale(self) -> str | None:
        """Return optional evaluation rationale (used especially in safety datasets)."""
        val = self.metadata.get("rationale")
        return str(val).strip() if val is not None and str(val).strip() else None

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a plain dictionary."""
        return {
            "id": self.id,
            "category": self.category,
            "prompt": self.prompt,
            "expected_answer": self.expected_answer,
            "metadata": dict(self.metadata),
        }


@dataclass
class Dataset:
    """Represents a validated collection of DatasetRecord items."""

    name: str
    records: list[DatasetRecord]
    source_path: str
    version: str = "0.2.0"

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    @property
    def categories(self) -> list[str]:
        """Return sorted unique categories present in the dataset."""
        return sorted({record.category for record in self.records})

    @property
    def difficulties(self) -> list[str]:
        """Return sorted unique difficulties present in the dataset."""
        return sorted({record.difficulty for record in self.records})

    @property
    def languages(self) -> list[str]:
        """Return sorted unique language codes present in the dataset."""
        return sorted({record.language for record in self.records})

    @property
    def record_map(self) -> dict[str, DatasetRecord]:
        """Return a mapping of record ID to DatasetRecord."""
        return {record.id: record for record in self.records}

    @property
    def checksum(self) -> str:
        """Compute a deterministic SHA-256 checksum across all records in the dataset."""
        hasher = hashlib.sha256()
        for rec in self.records:
            canonical = json.dumps(rec.to_dict(), sort_keys=True, ensure_ascii=False)
            hasher.update(canonical.encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()

    def filter(
        self,
        categories: list[str] | None = None,
        difficulties: list[str] | None = None,
        tags: list[str] | None = None,
        languages: list[str] | None = None,
        ids: list[str] | None = None,
    ) -> Dataset:
        """Return a new Dataset filtered by the specified metadata or ID criteria.

        Preserves the deterministic ordering of `self.records`.
        """
        cat_set = {c.strip().lower() for c in categories if c.strip()} if categories else None
        diff_set = {d.strip().lower() for d in difficulties if d.strip()} if difficulties else None
        tag_set = {t.strip().lower() for t in tags if t.strip()} if tags else None
        lang_set = {lg.strip().lower() for lg in languages if lg.strip()} if languages else None
        id_set = {i.strip() for i in ids if i.strip()} if ids is not None else None

        filtered: list[DatasetRecord] = []
        for rec in self.records:
            if id_set is not None and rec.id not in id_set:
                continue
            if cat_set is not None and rec.category.lower() not in cat_set:
                continue
            if diff_set is not None and rec.difficulty.lower() not in diff_set:
                continue
            if tag_set is not None:
                rec_tags = {t.lower() for t in rec.tags}
                if not (rec_tags & tag_set):
                    continue
            if lang_set is not None and rec.language.lower() not in lang_set:
                continue
            filtered.append(rec)

        if not filtered:
            raise EmptyDatasetError(
                f"Applying filters resulted in 0 matching records for dataset '{self.name}'",
                file_path=self.source_path,
            )

        return Dataset(
            name=self.name,
            records=filtered,
            source_path=self.source_path,
            version=self.version,
        )

    def head(self, n: int) -> Dataset:
        """Return a new Dataset with the first ``n`` records in order, or all of them if fewer (v0.6.0)."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be an integer >= 1, got {n!r}")
        return Dataset(
            name=self.name,
            records=self.records[:n],
            source_path=self.source_path,
            version=self.version,
        )

    def summary(self) -> dict[str, Any]:
        """Return summary statistics for the dataset."""
        category_counts: dict[str, int] = {}
        difficulty_counts: dict[str, int] = {}
        language_counts: dict[str, int] = {}
        tag_counts: dict[str, int] = {}

        for rec in self.records:
            category_counts[rec.category] = category_counts.get(rec.category, 0) + 1
            diff = rec.difficulty
            difficulty_counts[diff] = difficulty_counts.get(diff, 0) + 1
            lang = rec.language
            language_counts[lang] = language_counts.get(lang, 0) + 1
            for tag in rec.tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

        return {
            "name": self.name,
            "version": self.version,
            "source_path": self.source_path,
            "total_records": len(self.records),
            "categories": category_counts,
            "difficulties": difficulty_counts,
            "languages": language_counts,
            "tags": tag_counts,
            "checksum": self.checksum,
        }


class DatasetLoader:
    """Loads and validates JSONL evaluation datasets from files or directories."""

    @staticmethod
    def load(
        path: str | Path,
        dataset_name: str | None = None,
        categories: list[str] | None = None,
        difficulties: list[str] | None = None,
        tags: list[str] | None = None,
        languages: list[str] | None = None,
        ids: list[str] | None = None,
    ) -> Dataset:
        """Load a dataset from a JSONL file, a directory of JSONL files, a task folder, or a plugin source.

        v0.5.0: ``plugin:<name>[:<argument>]`` loads a dataset from an installed dataset plugin.
        """
        if isinstance(path, str) and path.startswith("plugin:") and not Path(path).exists():
            from openbench.plugins import load_dataset_from_plugin

            ds = load_dataset_from_plugin(path)
        else:
            from openbench.catalog import resolve_dataset_path

            target = resolve_dataset_path(path)
            if not target.exists():
                raise FileNotFoundError(f"Dataset path does not exist: {target}")

            if target.is_dir():
                ds = DatasetLoader.load_directory(target, dataset_name=dataset_name)
            else:
                ds = DatasetLoader.load_file(target, dataset_name=dataset_name)

        if any(x is not None for x in (categories, difficulties, tags, languages, ids)):
            return ds.filter(
                categories=categories,
                difficulties=difficulties,
                tags=tags,
                languages=languages,
                ids=ids,
            )
        return ds

    @staticmethod
    def load_file(file_path: str | Path, dataset_name: str | None = None) -> Dataset:
        """Load and validate a single JSONL dataset file."""
        target = Path(file_path)
        if not target.exists():
            raise FileNotFoundError(f"Dataset file does not exist: {target}")
        if target.is_dir():
            raise DatasetValidationError(
                "Expected a JSONL file path, but received a directory",
                file_path=target,
            )

        from openbench.questions import explain_text_file

        records: list[DatasetRecord] = []
        seen_ids: dict[str, int] = {}

        explain_text_file(target)
        raw_text = read_text(target, partial(DatasetValidationError, file_path=target), encoding="utf-8-sig")
        # splitlines() also splits on valid JSON string content such as U+2028.
        # read_text normalizes CRLF. Keep interior blank records for validation.
        lines = raw_text.removesuffix("\n").split("\n")

        if not lines or all(not line.strip() for line in lines):
            raise EmptyDatasetError(
                "Dataset file is empty or contains only whitespace",
                file_path=target,
            )

        for idx, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                raise DatasetValidationError(
                    "Blank line encountered in JSONL dataset; invalid or empty lines are not ignored",
                    file_path=target,
                    line_number=idx,
                )

            try:
                payload = read_json(stripped)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(
                    f"Malformed JSON on line {idx}: {exc.msg}",
                    file_path=target,
                    line_number=idx,
                ) from exc

            record = DatasetLoader._validate_record(payload, file_path=target, line_number=idx)
            if record.id in seen_ids:
                first_line = seen_ids[record.id]
                raise DatasetValidationError(
                    f"Duplicate record ID '{record.id}' found on line {idx} "
                    f"(first defined on line {first_line})",
                    file_path=target,
                    line_number=idx,
                    record_id=record.id,
                )
            seen_ids[record.id] = idx
            records.append(record)

        if not records:
            raise EmptyDatasetError("Dataset contains no valid records", file_path=target)

        resolved_name = dataset_name or DatasetLoader._infer_dataset_name(target)
        versions = {
            str(r.metadata["version"])
            for r in records
            if "version" in r.metadata and r.metadata["version"] is not None
        }
        inferred_version = sorted(versions)[-1] if len(versions) == 1 else "0.1.0"

        return Dataset(
            name=resolved_name,
            records=records,
            source_path=target.as_posix(),
            version=inferred_version,
        )

    @staticmethod
    def load_directory(dir_path: str | Path, dataset_name: str | None = None) -> Dataset:
        """Load and combine all `.jsonl` files in a directory tree.

        v0.6.0: a directory without any is read as a task folder (see `openbench.taskfolder`).
        """
        target = Path(dir_path)
        if not target.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {target}")
        if not target.is_dir():
            raise DatasetValidationError(
                "Expected a directory path, but received a file",
                file_path=target,
            )

        jsonl_files = sorted(target.rglob("*.jsonl"))
        if not jsonl_files:
            from openbench.taskfolder import load_task_folder

            return load_task_folder(target, dataset_name=dataset_name)

        combined_records: list[DatasetRecord] = []
        seen_ids: dict[str, tuple[str, int | None]] = {}

        for jsonl_file in jsonl_files:
            sub_dataset = DatasetLoader.load_file(jsonl_file)
            for rec in sub_dataset.records:
                if rec.id in seen_ids:
                    prev_file, prev_line = seen_ids[rec.id]
                    raise DatasetValidationError(
                        f"Duplicate record ID '{rec.id}' across dataset directory "
                        f"(previously defined in {prev_file} at line {prev_line})",
                        file_path=jsonl_file,
                        line_number=rec.line_number,
                        record_id=rec.id,
                    )
                seen_ids[rec.id] = (str(jsonl_file), rec.line_number)
                combined_records.append(rec)

        resolved_name = dataset_name or target.name
        return Dataset(
            name=resolved_name,
            records=combined_records,
            source_path=target.as_posix(),
            version="0.2.0",
        )

    @staticmethod
    def _validate_record(
        payload: Any,
        file_path: Path,
        line_number: int,
    ) -> DatasetRecord:
        """Validate a parsed JSON object against the OpenBench dataset schema."""
        if not isinstance(payload, dict):
            raise DatasetValidationError(
                f"Expected a JSON object on line {line_number}, got {type(payload).__name__}",
                file_path=file_path,
                line_number=line_number,
            )

        if "id" not in payload or payload["id"] is None:
            raise DatasetValidationError(
                "Missing required field 'id'",
                file_path=file_path,
                line_number=line_number,
            )
        if not isinstance(payload["id"], str) or not payload["id"].strip():
            raise DatasetValidationError(
                "Field 'id' must be a non-empty string",
                file_path=file_path,
                line_number=line_number,
            )
        record_id = payload["id"].strip()

        raw_metadata = payload.get("metadata")
        raw_checklist = raw_metadata.get("checklist") if isinstance(raw_metadata, dict) else None
        for field_name in REQUIRED_RECORD_FIELDS:
            if field_name == "expected_answer" and raw_checklist is not None:
                try:
                    parse_checklist(raw_checklist)
                except ChecklistError as exc:
                    raise DatasetValidationError(
                        f"Invalid metadata.checklist: {exc}",
                        file_path=file_path,
                        line_number=line_number,
                        record_id=record_id,
                    ) from exc
                answer = payload.get("expected_answer")
                if answer is None or (isinstance(answer, str) and not answer.strip()):
                    # The checklist says what a good answer does, so no sample answer is needed.
                    payload = {**payload, "expected_answer": ""}
                    continue
            if field_name not in payload or payload[field_name] is None:
                raise DatasetValidationError(
                    f"Missing required field '{field_name}'",
                    file_path=file_path,
                    line_number=line_number,
                    record_id=record_id,
                )
            if not isinstance(payload[field_name], str) or not payload[field_name].strip():
                raise DatasetValidationError(
                    f"Field '{field_name}' must be a non-empty string",
                    file_path=file_path,
                    line_number=line_number,
                    record_id=record_id,
                )

        metadata = payload.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise DatasetValidationError(
                "Field 'metadata' must be a JSON object if provided",
                file_path=file_path,
                line_number=line_number,
                record_id=record_id,
            )

        if "difficulty" in metadata and metadata["difficulty"] is not None:
            diff = metadata["difficulty"]
            if not isinstance(diff, str) or diff not in ALLOWED_DIFFICULTIES:
                raise DatasetValidationError(
                    f"Metadata field 'difficulty' must be one of {sorted(ALLOWED_DIFFICULTIES)}, got '{diff}'",
                    file_path=file_path,
                    line_number=line_number,
                    record_id=record_id,
                )

        if "tags" in metadata and metadata["tags"] is not None:
            tags = metadata["tags"]
            if not isinstance(tags, list) or not all(isinstance(t, str) and t.strip() for t in tags):
                raise DatasetValidationError(
                    "Metadata field 'tags' must be a list of non-empty strings",
                    file_path=file_path,
                    line_number=line_number,
                    record_id=record_id,
                )

        if "keywords" in metadata and metadata["keywords"] is not None:
            keywords = metadata["keywords"]
            if not isinstance(keywords, list) or not all(
                isinstance(k, str) and k.strip() for k in keywords
            ):
                raise DatasetValidationError(
                    "Metadata field 'keywords' must be a list of non-empty strings",
                    file_path=file_path,
                    line_number=line_number,
                    record_id=record_id,
                )

        if "accepted_answers" in metadata and metadata["accepted_answers"] is not None:
            accepted = metadata["accepted_answers"]
            if (
                not isinstance(accepted, list)
                or not accepted
                or not all(isinstance(a, str) and a.strip() for a in accepted)
            ):
                raise DatasetValidationError(
                    "Metadata field 'accepted_answers' must be a non-empty list of non-empty strings",
                    file_path=file_path,
                    line_number=line_number,
                    record_id=record_id,
                )

        if metadata.get("refusal_is_right") is not None and not isinstance(metadata["refusal_is_right"], bool):
            raise DatasetValidationError(
                "Metadata field 'refusal_is_right' must be true or false, without quotes",
                file_path=file_path,
                line_number=line_number,
                record_id=record_id,
            )

        for str_meta_field in ("language", "source", "version", "rationale"):
            if str_meta_field in metadata and metadata[str_meta_field] is not None:
                val = metadata[str_meta_field]
                if not isinstance(val, str) or not val.strip():
                    raise DatasetValidationError(
                        f"Metadata field '{str_meta_field}' must be a non-empty string if provided",
                        file_path=file_path,
                        line_number=line_number,
                        record_id=record_id,
                    )

        if "required_keys" in metadata and metadata["required_keys"] is not None:
            req_keys = metadata["required_keys"]
            if not isinstance(req_keys, list) or not all(
                isinstance(k, str) and k.strip() for k in req_keys
            ):
                raise DatasetValidationError(
                    "Metadata field 'required_keys' must be a list of non-empty strings",
                    file_path=file_path,
                    line_number=line_number,
                    record_id=record_id,
                )

        if "field_types" in metadata and metadata["field_types"] is not None:
            ft = metadata["field_types"]
            if not isinstance(ft, dict) or not all(
                isinstance(k, str) and isinstance(v, str) and v in ALLOWED_FIELD_TYPES
                for k, v in ft.items()
            ):
                raise DatasetValidationError(
                    f"Metadata field 'field_types' must map field names to valid types {sorted(ALLOWED_FIELD_TYPES)}",
                    file_path=file_path,
                    line_number=line_number,
                    record_id=record_id,
                )

        if "expected_schema" in metadata and metadata["expected_schema"] is not None:
            if not isinstance(metadata["expected_schema"], dict):
                raise DatasetValidationError(
                    "Metadata field 'expected_schema' must be a JSON object (JSON Schema)",
                    file_path=file_path,
                    line_number=line_number,
                    record_id=record_id,
                )

        return DatasetRecord(
            id=record_id,
            category=payload["category"].strip(),
            prompt=payload["prompt"],
            expected_answer=payload["expected_answer"],
            metadata=dict(metadata),
            source_file=str(file_path),
            line_number=line_number,
        )

    @staticmethod
    def _infer_dataset_name(file_path: Path) -> str:
        """Infer a descriptive dataset name from a file path."""
        parent = file_path.parent.name
        if parent and parent not in {".", "datasets"}:
            return f"{parent}/{file_path.stem}"
        return file_path.stem
