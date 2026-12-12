"""Check the repository's GitHub issue forms."""

from pathlib import Path

import pytest
import yaml

FIELD_TYPES = {"markdown", "input", "textarea", "dropdown", "checkboxes"}


@pytest.fixture
def issue_template_dir() -> Path:
    path = Path(__file__).resolve().parents[1] / ".github" / "ISSUE_TEMPLATE"
    if not path.is_dir():
        pytest.skip("GitHub issue templates are only available in a repository checkout")
    return path


def test_issue_forms(issue_template_dir: Path) -> None:
    paths = sorted(path for path in issue_template_dir.glob("*.yml") if path.name != "config.yml")
    assert paths, "No GitHub issue forms found"

    for path in paths:
        form = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(form, dict), f"{path.name}: expected a mapping"
        for field in ("name", "description"):
            value = form.get(field)
            assert isinstance(value, str) and value.strip(), f"{path.name}: missing {field}"

        body = form.get("body")
        assert isinstance(body, list) and body, f"{path.name}: expected a non-empty body"
        field_ids: set[str] = set()
        for index, item in enumerate(body, start=1):
            context = f"{path.name}: body item {index}"
            assert isinstance(item, dict), f"{context}: expected a mapping"
            item_type = item.get("type")
            assert isinstance(item_type, str) and item_type.strip(), f"{context}: missing type"
            assert item_type in FIELD_TYPES, f"{context}: unsupported type {item_type!r}"

            attributes = item.get("attributes")
            assert isinstance(attributes, dict), f"{context}: missing attributes"
            if item_type == "markdown":
                value = attributes.get("value")
                assert isinstance(value, str) and value.strip(), (
                    f"{context}: expected a non-empty markdown value"
                )
                continue

            field_id = item.get("id")
            assert isinstance(field_id, str) and field_id.strip(), f"{context}: missing id"
            assert field_id not in field_ids, f"{context}: duplicate id {field_id!r}"
            field_ids.add(field_id)

            label = attributes.get("label")
            assert isinstance(label, str) and label.strip(), f"{context}: missing label"
            if item_type in {"dropdown", "checkboxes"}:
                options = attributes.get("options")
                assert isinstance(options, list) and options, (
                    f"{context}: expected non-empty options for {item_type}"
                )


def test_issue_template_config(issue_template_dir: Path) -> None:
    path = issue_template_dir / "config.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(config, dict), "config.yml: expected a mapping"
    assert "blank_issues_enabled" in config, "config.yml: missing blank_issues_enabled"
