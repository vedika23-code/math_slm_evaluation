#!/usr/bin/env python3
"""
MATH-500 JSON -> SQLite importer.

Purpose
-------
Import an already-completed MATH-500 evaluation JSON file into SQLite.

IMPORTANT
---------
- Does NOT run Ollama.
- Does NOT rerun the model.
- Does NOT modify the source JSON.
- Reads evaluation records from the top-level "results" field.
- Preserves the complete original record in raw_json.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    run_id TEXT,
    model TEXT,

    benchmark_index INTEGER,
    unique_id TEXT,

    subject TEXT,
    level TEXT,

    problem TEXT,
    reference_solution TEXT,
    reference_answer TEXT,

    model_solution TEXT,
    model_answer TEXT,
    extraction_method TEXT,

    mathematical_correct INTEGER,
    strict_correct INTEGER,

    truncated INTEGER,
    api_error INTEGER,

    elapsed_seconds REAL,

    error_message TEXT,

    raw_json TEXT NOT NULL
);
"""


INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_evaluations_run_id "
    "ON evaluations(run_id)",

    "CREATE INDEX IF NOT EXISTS idx_evaluations_model "
    "ON evaluations(model)",

    "CREATE INDEX IF NOT EXISTS idx_evaluations_subject "
    "ON evaluations(subject)",

    "CREATE INDEX IF NOT EXISTS idx_evaluations_level "
    "ON evaluations(level)",

    "CREATE INDEX IF NOT EXISTS idx_evaluations_math_correct "
    "ON evaluations(mathematical_correct)",

    "CREATE INDEX IF NOT EXISTS idx_evaluations_strict_correct "
    "ON evaluations(strict_correct)",
]


def as_text(value: Any) -> str | None:
    """Convert a value to text while preserving None."""
    if value is None:
        return None

    if isinstance(value, str):
        return value

    return str(value)


def as_int(value: Any) -> int | None:
    """Convert common boolean/integer representations to SQLite integers."""
    if value is None:
        return None

    if isinstance(value, bool):
        return 1 if value else 0

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        return int(value)

    if isinstance(value, str):
        text = value.strip().lower()

        if text in {"true", "yes", "correct", "1"}:
            return 1

        if text in {"false", "no", "incorrect", "0"}:
            return 0

        try:
            return int(text)
        except ValueError:
            return None

    return None


def as_float(value: Any) -> float | None:
    """Convert a value to float while preserving None."""
    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def first_value(record: dict[str, Any], *keys: str) -> Any:
    """
    Return the first existing, non-None value among possible field names.

    This makes the importer tolerant of small naming differences between
    evaluator versions.
    """
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]

    return None


def extract_results(data: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Extract the actual evaluation records from the JSON wrapper.

    Expected structure:

    {
        "status": "complete",
        "evaluation": {...},
        "summary": {...},
        "expected_categories": {...},
        "category_results": {...},
        "level_results": {...},
        "incorrect_questions": [...],
        "results": [...]
    }
    """

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected top-level JSON object, got {type(data).__name__}."
        )

    results = data.get("results")

    if not isinstance(results, list):
        raise ValueError(
            "Top-level JSON object does not contain a 'results' list."
        )

    if not all(isinstance(item, dict) for item in results):
        raise ValueError(
            "The 'results' list contains a non-object record."
        )

    return results, data


def get_run_id(data: dict[str, Any], input_path: Path) -> str:
    """Determine a useful run ID from the JSON wrapper."""

    evaluation = data.get("evaluation")

    if isinstance(evaluation, dict):
        for key in (
            "run_id",
            "evaluation_id",
            "id",
            "name",
        ):
            value = evaluation.get(key)

            if value:
                return str(value)

    for key in ("run_id", "evaluation_id", "id"):
        value = data.get(key)

        if value:
            return str(value)

    return input_path.stem


def get_model(data: dict[str, Any], records: list[dict[str, Any]]) -> str:
    """Determine model name from wrapper or individual records."""

    evaluation = data.get("evaluation")

    if isinstance(evaluation, dict):
        for key in ("model", "model_name", "model_id"):
            value = evaluation.get(key)

            if value:
                return str(value)

    for key in ("model", "model_name", "model_id"):
        value = data.get(key)

        if value:
            return str(value)

    for record in records:
        value = first_value(
            record,
            "model",
            "model_name",
            "model_id",
        )

        if value:
            return str(value)

    return "unknown"


def build_row(
    record: dict[str, Any],
    run_id: str,
    model: str,
) -> tuple[Any, ...]:
    """
    Convert one JSON result record into the SQLite row.

    Exactly 22 values are returned, matching the 22 columns after
    the autoincrement primary key.
    """

    benchmark_index = first_value(
        record,
        "benchmark_index",
        "question_index",
        "index",
    )

    unique_id = first_value(
        record,
        "unique_id",
        "question_id",
        "id",
    )

    subject = first_value(
        record,
        "subject",
        "category",
    )

    level = first_value(
        record,
        "level",
    )

    problem = first_value(
        record,
        "problem",
        "question",
    )

    reference_solution = first_value(
        record,
        "reference_solution",
        "solution",
        "gold_solution",
    )

    reference_answer = first_value(
        record,
        "reference_answer",
        "answer",
        "gold_answer",
        "expected_answer",
    )

    model_solution = first_value(
        record,
        "model_solution",
        "response",
        "model_response",
        "output",
    )

    model_answer = first_value(
        record,
        "model_answer",
        "extracted_answer",
        "predicted_answer",
        "answer_extracted",
    )

    extraction_method = first_value(
        record,
        "extraction_method",
        "answer_extraction_method",
    )

    mathematical_correct = first_value(
        record,
        "mathematical_correct",
        "math_correct",
        "mathematical_accuracy",
    )

    strict_correct = first_value(
        record,
        "strict_correct",
        "strict_accuracy",
    )

    truncated = first_value(
        record,
        "truncated",
        "is_truncated",
    )

    api_error = first_value(
        record,
        "api_error",
        "error",
        "has_api_error",
    )

    elapsed_seconds = first_value(
        record,
        "elapsed_seconds",
        "elapsed",
        "time_seconds",
        "duration_seconds",
    )

    error_message = first_value(
        record,
        "error_message",
        "error_detail",
    )

    raw_json = json.dumps(
        record,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    row = (
        run_id,
        model,
        as_int(benchmark_index),
        as_text(unique_id),
        as_text(subject),
        as_text(level),
        as_text(problem),
        as_text(reference_solution),
        as_text(reference_answer),
        as_text(model_solution),
        as_text(model_answer),
        as_text(extraction_method),
        as_int(mathematical_correct),
        as_int(strict_correct),
        as_int(truncated),
        as_int(api_error),
        as_float(elapsed_seconds),
        as_text(error_message),
        raw_json,
    )

    return row


INSERT_SQL = """
INSERT INTO evaluations (
    run_id,
    model,
    benchmark_index,
    unique_id,
    subject,
    level,
    problem,
    reference_solution,
    reference_answer,
    model_solution,
    model_answer,
    extraction_method,
    mathematical_correct,
    strict_correct,
    truncated,
    api_error,
    elapsed_seconds,
    error_message,
    raw_json
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def print_summary(conn: sqlite3.Connection, run_id: str) -> None:
    """Print verification statistics after importing."""

    total = conn.execute(
        "SELECT COUNT(*) FROM evaluations WHERE run_id = ?",
        (run_id,),
    ).fetchone()[0]

    math_correct = conn.execute(
        """
        SELECT COUNT(*)
        FROM evaluations
        WHERE run_id = ?
          AND mathematical_correct = 1
        """,
        (run_id,),
    ).fetchone()[0]

    strict_correct = conn.execute(
        """
        SELECT COUNT(*)
        FROM evaluations
        WHERE run_id = ?
          AND strict_correct = 1
        """,
        (run_id,),
    ).fetchone()[0]

    math_pct = (
        100.0 * math_correct / total
        if total
        else 0.0
    )

    strict_pct = (
        100.0 * strict_correct / total
        if total
        else 0.0
    )

    print()
    print("=" * 100)
    print("SQLITE VERIFICATION")
    print("=" * 100)

    print(f"Run ID                    : {run_id}")
    print(f"Records in SQLite         : {total}")
    print(
        f"Mathematical correctness  : "
        f"{math_correct}/{total} ({math_pct:.2f}%)"
    )
    print(
        f"Strict correctness        : "
        f"{strict_correct}/{total} ({strict_pct:.2f}%)"
    )

    print()
    print("Category statistics:")
    print("-" * 100)

    category_rows = conn.execute(
        """
        SELECT
            COALESCE(subject, 'UNKNOWN') AS subject,
            COUNT(*) AS total,
            SUM(CASE WHEN mathematical_correct = 1 THEN 1 ELSE 0 END)
                AS math_correct,
            SUM(CASE WHEN strict_correct = 1 THEN 1 ELSE 0 END)
                AS strict_correct
        FROM evaluations
        WHERE run_id = ?
        GROUP BY subject
        ORDER BY subject
        """,
        (run_id,),
    ).fetchall()

    for subject, count, math, strict in category_rows:
        math_pct_cat = (
            100.0 * math / count
            if count
            else 0.0
        )

        strict_pct_cat = (
            100.0 * strict / count
            if count
            else 0.0
        )

        print(
            f"  {subject:<25} "
            f"{math:>3}/{count:<3} "
            f"math={math_pct_cat:>6.2f}%   "
            f"strict={strict:>6.2f}%"
        )

    print("=" * 100)

    if total == 500:
        print()
        print("✓ ALL 500 JSON RECORDS COPIED TO SQLITE")
    else:
        print()
        print(
            f"⚠ WARNING: Expected 500 records, "
            f"but SQLite contains {total}."
        )


def import_json_to_sqlite(
    input_path: Path,
    database_path: Path,
) -> None:
    print("=" * 100)
    print("MATH-500 JSON → SQLITE IMPORTER")
    print("=" * 100)

    print()
    print("IMPORTANT:")
    print("  This script does NOT run Ollama.")
    print("  This script does NOT rerun Qwen3.")
    print("  This script does NOT modify the source JSON.")
    print("  This script only imports the existing JSON results.")

    print()
    print(f"Reading JSON:")
    print(f"  {input_path}")

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input JSON file does not exist: {input_path}"
        )

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    records, wrapper = extract_results(data)

    run_id = get_run_id(wrapper, input_path)
    model = get_model(wrapper, records)

    print()
    print(f"Top-level JSON type : {type(data).__name__}")
    print(f"Records found in JSON: {len(records)}")
    print(f"Run ID              : {run_id}")
    print(f"Model               : {model}")
    print(f"SQLite database     : {database_path}")

    if len(records) != 500:
        print()
        print(
            f"WARNING: JSON contains {len(records)} records, "
            "not 500."
        )

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("Opening SQLite database...")

    conn = sqlite3.connect(database_path)

    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")

        print("Creating table...")
        conn.execute(SCHEMA)

        print("Creating indexes...")
        for index_sql in INDEXES:
            conn.execute(index_sql)

        print("Importing records...")

        inserted = 0

        with conn:
            for record_number, record in enumerate(records, start=1):

                row = build_row(
                    record,
                    run_id,
                    model,
                )

                # Defensive check:
                # INSERT_SQL has exactly 19 placeholders.
                if len(row) != 19:
                    raise RuntimeError(
                        f"Internal importer error: "
                        f"record {record_number} produced "
                        f"{len(row)} values; expected 19."
                    )

                conn.execute(
                    INSERT_SQL,
                    row,
                )

                inserted += 1

                if inserted % 50 == 0 or inserted == len(records):
                    print(
                        f"  Imported {inserted}/{len(records)}"
                    )

        print()
        print(f"Records processed: {inserted}")

        print_summary(
            conn,
            run_id,
        )

    finally:
        conn.close()

    print()
    print("SQLite import completed successfully.")
    print(f"Database: {database_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Import an existing MATH-500 evaluation JSON "
            "file into SQLite without rerunning the model."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to completed MATH-500 JSON results.",
    )

    parser.add_argument(
        "--database",
        required=True,
        help="Path to SQLite database to create/update.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    database_path = Path(args.database)

    try:
        import_json_to_sqlite(
            input_path,
            database_path,
        )

    except json.JSONDecodeError as exc:
        print()
        print(f"ERROR: Invalid JSON: {exc}")
        sys.exit(1)

    except Exception as exc:
        print()
        print(f"ERROR: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
    