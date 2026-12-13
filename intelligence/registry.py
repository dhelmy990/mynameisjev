"""Application-owned instruction text and immutable, schema-bearing publications."""

import json
import math
import re
import sqlite3

from fastapi import HTTPException
from jsonschema import Draft202012Validator


_MAX_INSTRUCTION_BYTES = 16 * 1024
_MAX_SNAPSHOT_BYTES = 512 * 1024
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
# Keep patterns translatable to llama.cpp and bounded for Python's backtracking
# validator: only individual atoms repeat, with at most one variable repetition.
_ATOM = r"(?:(?:[A-Za-z0-9 _:/,-]|\[[A-Za-z0-9 _:/,-]+\]|\\\.)(?:[+*]|\{[1-9][0-9]?\})?)"
_PATTERN = re.compile(rf"\^(?:{_ATOM}|\({_ATOM}+(?:\|{_ATOM}+)+\))+\$")


def initialize(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS contexts (
        app_id TEXT NOT NULL REFERENCES apps(id),
        kind TEXT NOT NULL,
        name TEXT NOT NULL,
        instructions TEXT NOT NULL,
        PRIMARY KEY (app_id, kind, name)
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS publications (
        app_id TEXT NOT NULL REFERENCES apps(id),
        kind TEXT NOT NULL,
        name TEXT NOT NULL,
        version INTEGER NOT NULL,
        snapshot TEXT NOT NULL,
        PRIMARY KEY (app_id, kind, name, version)
    )""")


def _require(condition, detail="Invalid publication definition"):
    if not condition:
        raise HTTPException(422, detail)


def validate_name(value):
    _require(isinstance(value, str) and _NAME.fullmatch(value), "Invalid name")


def _instruction_bytes(text):
    size = len(text.encode("utf-8"))
    _require(size <= _MAX_INSTRUCTION_BYTES, "Instruction text too large")
    return size


def put_context(db, app_id, kind, name, instructions) -> None:
    if kind == "app_context":
        _require(name == "", "Application context has no name")
    else:
        _require(kind in ("suite_context", "child_context"), "Invalid context kind")
        validate_name(name)
    _require(isinstance(instructions, str) and instructions.strip(), "Expected instruction text")
    _instruction_bytes(instructions)
    db.execute(
        """INSERT INTO contexts (app_id, kind, name, instructions) VALUES (?, ?, ?, ?)
           ON CONFLICT (app_id, kind, name) DO UPDATE SET instructions=excluded.instructions""",
        (app_id, kind, name, instructions),
    )


def _context(db, app_id, kind, name):
    row = db.execute(
        "SELECT instructions FROM contexts WHERE app_id=? AND kind=? AND name=?",
        (app_id, kind, name),
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Context not found")
    return row["instructions"]


def _validate_pattern(pattern):
    _require(isinstance(pattern, str) and len(pattern) <= 128
             and pattern.count("(") <= 1 and pattern.count("+") + pattern.count("*") <= 1
             and _PATTERN.fullmatch(pattern), "Unsupported string pattern")
    try:
        re.compile(pattern)
    except re.error:
        raise HTTPException(422, "Invalid string pattern") from None


def _validate_schema(schema, depth=0):
    """Allow only a small, reference-free subset, including nested nullable fields."""
    _require(depth < 8 and isinstance(schema, dict), "Unsupported output schema")
    kind = schema.get("type")
    if isinstance(kind, list):
        _require(len(kind) == 2 and kind.count("null") == 1)
        kind = kind[0] if kind[1] == "null" else kind[1]
    if "enum" in schema:
        _require(schema.keys() <= {"type", "enum"})
        _require("type" not in schema or kind in ("string", "integer", "number", "boolean", "null"))
        values = schema["enum"]
        _require(isinstance(values, list) and 1 <= len(values) <= 255)
        validator = Draft202012Validator({"type": schema["type"]} if "type" in schema else {})
        seen = set()
        for value in values:
            _require(value is None or isinstance(value, (str, int, float)))
            _require(not isinstance(value, float) or math.isfinite(value))
            # JSON booleans are distinct from numbers, unlike Python's True and 1.
            seen.add((isinstance(value, bool), value))
            _require(validator.is_valid(value), "Enum value does not match its type")
        _require(len(seen) == len(values), "Duplicate enum values")
    elif kind == "object":
        _require(schema.keys() <= {"type", "properties", "required", "additionalProperties"})
        _require(schema.get("additionalProperties", False) is False)
        fields = schema.get("properties")
        _require(isinstance(fields, dict))
        for key, field in fields.items():
            validate_name(key)
            _validate_schema(field, depth + 1)
        required = schema.get("required", [])
        _require(isinstance(required, list) and all(isinstance(k, str) and k in fields for k in required))
        _require(len(set(required)) == len(required))
    elif kind == "array":
        _require(schema.keys() == {"type", "items"})
        _validate_schema(schema["items"], depth + 1)
    elif kind == "string" and "pattern" in schema:
        _require(schema.keys() == {"type", "pattern"})
        _validate_pattern(schema["pattern"])
    else:
        _require(kind in ("string", "number", "integer", "boolean", "null") and schema.keys() == {"type"},
                 "Unsupported output schema")


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _answer_schema(question, standalone):
    _require(isinstance(question, dict))
    validate_name(question.get("child_context"))
    fields = {"child_context", "model"}
    if question.get("model") == "llm":
        _require(question.keys() <= fields | {"schema"})
        if "schema" in question:
            _validate_schema(question["schema"])
            return question["schema"]
        return {"type": "string"}

    _require(question.get("model") == "jev", "Invalid model")
    probability = {"type": "number", "minimum": 0, "maximum": 1}
    if standalone:
        # The worker verifies the exact IDs against the job's runtime choices.
        _require(question.keys() == fields)
        choice = {"type": "string", "minLength": 1}
        probabilities = {"type": "object", "minProperties": 2, "maxProperties": 255,
                         "additionalProperties": probability}
    else:
        _require(question.keys() == fields | {"choices"})
        choices = question["choices"]
        _require(isinstance(choices, dict) and 2 <= len(choices) <= 255, "Expected 2–255 choices")
        for key, label in choices.items():
            validate_name(key)
            _require(isinstance(label, str) and label.strip(), "Invalid choice label")
        choice = {"type": "string", "enum": list(choices)}
        probabilities = _object(dict.fromkeys(choices, probability))
    return _object({"choice": choice, "probabilities": probabilities})


def _check_kind(kind):
    _require(kind in ("suites", "decisions"), "Invalid publication kind")


def publish(db, app_id, kind, name, definition) -> dict:
    _check_kind(kind)
    validate_name(name)
    _require(isinstance(definition, dict))
    standalone = kind == "decisions"
    if standalone:
        questions = {"answer": definition}
    else:
        _require(definition.keys() <= {"suite_context", "questions"})
        if "suite_context" in definition:
            validate_name(definition["suite_context"])
        questions = definition.get("questions")
        _require(isinstance(questions, dict) and 1 <= len(questions) <= 64, "Expected 1–64 suite questions")

    answers = {}
    for key, question in questions.items():
        validate_name(key)
        answers[key] = _answer_schema(question, standalone)

    # Serialize publishers and context edits from the first read through the insert.
    with db:
        db.execute("BEGIN IMMEDIATE")
        shared = [_context(db, app_id, "app_context", "")]
        if "suite_context" in definition:
            shared.append(_context(db, app_id, "suite_context", definition["suite_context"]))
        # Each question will contain its own copy of the shared layers on disk.
        # Charge them up front and stop loading children when the budget runs out.
        shared_bytes = sum(_instruction_bytes(text) for text in shared)
        remaining = _MAX_SNAPSHOT_BYTES - shared_bytes * len(questions)
        _require(remaining >= 0, "Publication too large")
        frozen = {}
        for key, question in questions.items():
            item = question.copy()
            child = _context(db, app_id, "child_context", item.pop("child_context"))
            remaining -= _instruction_bytes(child)
            _require(remaining >= 0, "Publication too large")
            item["instructions"] = [*shared, child]
            frozen[key] = item
        version = db.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM publications WHERE app_id=? AND kind=? AND name=?",
            (app_id, kind, name),
        ).fetchone()[0]
        result = {
            "decision" if standalone else "decision_suite": {"const": name},
            "version": {"const": version},
            "answer" if standalone else "answers": answers["answer"] if standalone else _object(answers),
        }
        snapshot = json.dumps({"name": name, "version": version, "questions": frozen,
                               "response_schema": _object(result)}, ensure_ascii=False)
        # Also count JSON escaping, choices and the generated response schema.
        _require(len(snapshot.encode("utf-8")) <= _MAX_SNAPSHOT_BYTES, "Publication too large")
        db.execute(
            "INSERT INTO publications (app_id, kind, name, version, snapshot) VALUES (?, ?, ?, ?, ?)",
            (app_id, kind, name, version, snapshot),
        )
    return json.loads(snapshot)


def get_version(db, app_id, kind, name, version) -> dict:
    _check_kind(kind)
    validate_name(name)
    _require(type(version) is int and 0 < version < 2**63, "Invalid publication version")
    row = db.execute(
        "SELECT snapshot FROM publications WHERE app_id=? AND kind=? AND name=? AND version=?",
        (app_id, kind, name, version),
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Publication not found")
    return json.loads(row["snapshot"])


def list_versions(db, app_id, kind) -> list:
    _check_kind(kind)
    rows = db.execute(
        "SELECT name, version FROM publications WHERE app_id=? AND kind=? ORDER BY name, version",
        (app_id, kind),
    )
    return [dict(row) for row in rows]
