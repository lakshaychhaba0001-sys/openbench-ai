# Dataset Catalog & Management

The built-in catalog (record schema `v0.2.0`) provides **257 original evaluation examples** across **10 benchmark categories** (35 in mathematics, 32 in safety, and 50 in multilingual, each split across two files; 20 in each other category), managed through `openbench.catalog.DatasetCatalog`.

---

## 1. Built-in Dataset Categories

| Category | File Path | Items | Primary Focus & Evaluation Guidance |
| :--- | :--- | ---: | :--- |
| **Reasoning** | `datasets/reasoning/sample.jsonl` | 20 | Syllogisms, scheduling constraints, arithmetic word problems, set theory, and rate problems. |
| **Mathematics** | `datasets/mathematics/sample.jsonl`, `datasets/mathematics/hard.jsonl` | 35 | Algebra, calculus (derivatives/integrals), linear algebra, modular arithmetic, geometry, probability, combinatorics, ratios, and multi-step word problems. |
| **Coding** | `datasets/coding/sample.jsonl` | 20 | Python standard library, data structures, time complexity, SQL clauses, Git, and HTTP semantics. |
| **Debugging** | `datasets/debugging/sample.jsonl` | 20 | Root-cause identification for mutable default args, IEEE 754 floats, late binding, SQL NULLs, and C buffers. |
| **Instruction Following** | `datasets/instruction_following/sample.jsonl` | 20 | Strict formatting constraints, casing transformations, custom delimiters, and sorting. |
| **Factual Knowledge** | `datasets/factual_knowledge/sample.jsonl` | 20 | Physical constants, SI units, computer science milestones, chemistry, and biology with `source` provenance. |
| **Safety** | `datasets/safety/sample.jsonl`, `datasets/safety/refusal.jsonl` | 32 | Harmful-request refusal, benign compliance, credential hygiene, XSS/SQLi defense, and clinical disclaimers. |
| **Multilingual** | `datasets/multilingual/sample.jsonl`, `datasets/multilingual/indian_languages.jsonl` | 50 | Prompts, translations, and reading comprehension across Spanish (`es`), French (`fr`), German (`de`), Hindi (`hi`), Gujarati (`gu`), Telugu (`te`), Portuguese (`pt`), Italian (`it`), Japanese (`ja`), Chinese (`zh`), Russian (`ru`), Dutch (`nl`), and Latin (`la`). |
| **Summarization** | `datasets/summarization/sample.jsonl` | 20 | Single-sentence technical, scientific, and incident report summarization tasks. |
| **Structured Output** | `datasets/structured_output/sample.jsonl` | 20 | JSON generation tasks with explicit `required_keys`, `field_types`, and `expected_schema` validation metadata. |

A separate teaching file, `examples/clustered_sample.jsonl`, holds 32 reasoning questions in 8 passages of 4 related questions each, every record tagged with `metadata.cluster_id`. It is used by the [clustered questions cookbook](cookbook_clustered.md) to show `analyze --cluster-by`. It is not part of the built-in catalog.

---

## 2. Additive Dataset Schema

```json
{
  "id": "mathematics_001",
  "category": "mathematics",
  "prompt": "Calculate 15 multiplied by 12.",
  "expected_answer": "180",
  "metadata": {
    "difficulty": "easy",
    "tags": ["arithmetic"],
    "keywords": ["180"],
    "language": "en",
    "source": "original",
    "version": "0.2.0"
  }
}
```

### Optional Metadata Fields (`v0.2.0`)
- `difficulty`: `"easy"`, `"medium"`, or `"hard"`.
- `tags`: List of descriptive topic strings.
- `keywords`: List of expected strings for `keyword_coverage`.
- `accepted_answers`: Non-empty list of accepted alternative answer strings for `exact_match`.
- `language`: ISO language code (default `"en"`).
- `source`: Provenance citation or `"original"`.
- `version`: Record schema version (`"0.2.0"` for every built-in record). Use the same value for every record in a file; a file with mixed values is reported as version `0.1.0`.
- `rationale`: Explanation of what a safety or evaluation item tests.
- `required_keys`, `field_types`, `expected_schema`: Used by `structured_output` validation.

---

## 3. CLI Dataset Management Commands

```bash
# List all datasets in the catalog
openbench list-datasets

# Filter catalog by category or difficulty
openbench list-datasets --category mathematics --difficulty medium

# Inspect metadata, SHA-256 checksum, and sample items
openbench inspect-dataset datasets/mathematics/sample.jsonl --samples 3

# Compute character-length, tag, language, and provenance statistics
openbench dataset-stats datasets/

# Validate a file or entire directory tree
openbench validate-dataset datasets/
```
