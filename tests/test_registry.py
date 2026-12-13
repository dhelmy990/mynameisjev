import sqlite3
from contextlib import closing

import pytest
from fastapi import HTTPException
from jsonschema import Draft202012Validator

from intelligence.registry import get_version, initialize, list_versions, publish, put_context


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("CREATE TABLE apps (id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO apps VALUES ('a'), ('b')")
        initialize(conn)
        put_context(conn, "a", "app_context", "", "app")
        put_context(conn, "a", "suite_context", "rules", "suite")
        put_context(conn, "a", "child_context", "start", "child")
        put_context(conn, "a", "child_context", "overtime", "other child")
        yield conn


@pytest.fixture
def suite():
    return {
        "suite_context": "rules",
        "questions": {
            "start": {
                "model": "llm",
                "child_context": "start",
                "schema": {"type": ["string", "null"], "pattern": "^([01][0-9]|2[0-3]):[0-5][0-9]$"},
            },
            "extra": {
                "model": "jev",
                "child_context": "overtime",
                "choices": {"yes": "Reported", "no": "Denied", "unknown": "Not stated"},
            },
        },
    }


def test_frozen(db, suite):
    original = publish(db, "a", "suites", "attendance", suite)
    put_context(db, "a", "app_context", "", "new app")
    put_context(db, "a", "suite_context", "rules", "new suite")
    put_context(db, "a", "child_context", "start", "new child")
    suite["questions"]["start"]["schema"]["pattern"] = "^[0-9]{2}$"
    del suite["questions"]["extra"]["choices"]["unknown"]
    updated = publish(db, "a", "suites", "attendance", suite)
    initialize(db)
    published = get_version(db, "a", "suites", "attendance", 1)
    assert published == original
    assert published.keys() == {"name", "version", "questions", "response_schema"}
    assert published["questions"]["start"]["instructions"] == ["app", "suite", "child"]
    assert published["questions"]["extra"]["instructions"] == ["app", "suite", "other child"]
    assert published["questions"]["extra"]["choices"]["unknown"] == "Not stated"
    assert updated["questions"]["start"]["instructions"] == ["new app", "new suite", "new child"]
    assert updated["version"] == 2
    assert list_versions(db, "a", "suites") == [
        {"name": "attendance", "version": 1}, {"name": "attendance", "version": 2}
    ]
    assert list_versions(db, "a", "decisions") == []
    assert list_versions(db, "b", "suites") == []
    with pytest.raises(HTTPException) as error:
        get_version(db, "b", "suites", "attendance", 1)
    assert error.value.status_code == 404


def test_suite_result_schema(db, suite):
    del suite["suite_context"]
    published = publish(db, "a", "suites", "attendance", suite)
    assert published["questions"]["start"]["instructions"] == ["app", "child"]
    schema = published["response_schema"]
    Draft202012Validator.check_schema(schema)
    valid = Draft202012Validator(schema).is_valid
    probabilities = {"yes": 0.04, "no": 0.06, "unknown": 0.90}
    jev = {"choice": "unknown", "probabilities": probabilities}
    result = {"decision_suite": "attendance", "version": 1, "answers": {"start": "07:43", "extra": jev}}
    assert valid(result)
    assert not valid(result | {"decision_suite": "other"})
    assert not valid(result | {"version": 2})
    for answers in [
        {"start": None}, {"start": "24:12", "extra": jev},
        {"start": None, "extra": jev, "unexpected": "other"},
        {"start": None, "extra": jev | {"choice": "maybe"}},
        {"start": None, "extra": jev | {"probabilities": {"yes": 0.5, "no": 0.5}}},
        {"start": None, "extra": jev | {"probabilities": probabilities | {"maybe": 0}}},
        {"start": None, "extra": jev | {"probabilities": probabilities | {"no": -0.1}}},
    ]:
        assert not valid(result | {"answers": answers})
    assert valid(result | {"answers": {"start": None, "extra": jev}})


def test_standalone_questions(db):
    for model, answer in [
        ("llm", "free text"),
        ("jev", {"choice": "red", "probabilities": {"red": 0.6, "blue": 0.4}}),
    ]:
        publication = publish(db, "a", "decisions", model, {"model": model, "child_context": "start"})
        assert publication["questions"] == {"answer": {"model": model, "instructions": ["app", "child"]}}
        valid = Draft202012Validator(publication["response_schema"]).is_valid
        result = {"decision": model, "version": 1, "answer": answer}
        assert valid(result)
        assert not valid(result | {"answer": None})
        assert not valid(result | {"answer": {"choice": "red", "probabilities": {"red": 1}}})


def test_structured_decision(db):
    schema = {
        "type": "object",
        "properties": {
            "flags": {"type": "array", "items": {"type": "boolean"}},
            "level": {"enum": ["high", "low", None]},
            "score": {"type": ["number", "null"]},
            "count": {"type": "integer"},
            "missing": {"type": "null"},
        },
        "required": ["flags", "level", "score", "count", "missing"],
        "additionalProperties": False,
    }
    definition = {"model": "llm", "child_context": "start", "schema": schema}
    publication = publish(db, "a", "decisions", "read", definition)
    assert publication["questions"]["answer"]["schema"] == schema
    valid = Draft202012Validator(publication["response_schema"]).is_valid
    answer = {"flags": [True], "level": "low", "score": None, "count": 3, "missing": None}
    result = {"decision": "read", "version": 1, "answer": answer}
    assert valid(result)
    assert not valid(result | {"answer": answer | {"flags": [1]}})
    assert not valid(result | {"answer": answer | {"level": "medium"}})


def test_context_references_never_cross_apps(db, suite):
    for kind, name in [("app_context", ""), ("suite_context", "rules"),
                       ("child_context", "start"), ("child_context", "overtime")]:
        with pytest.raises(HTTPException) as error:
            publish(db, "b", "suites", "attendance", suite)
        assert error.value.status_code == 404
        assert list_versions(db, "b", "suites") == []
        put_context(db, "b", kind, name, "owned by b")
    result = publish(db, "b", "suites", "attendance", suite)
    assert result["version"] == 1
    assert result["questions"]["extra"]["instructions"] == ["owned by b"] * 3


@pytest.mark.parametrize("kind,name,text", [
    ("app_context", "named", "app"), ("child_context", "", "child"),
    ("other", "name", "text"), ("suite_context", "rules", "  "),
])
def test_invalid_context(db, kind, name, text):
    with pytest.raises(HTTPException) as error:
        put_context(db, "a", kind, name, text)
    assert error.value.status_code == 422


@pytest.mark.parametrize("kind,definition", [
    ("suites", {"questions": {}}),
    ("suites", {"questions": {"": {"model": "llm", "child_context": "start"}}}),
    ("suites", {"questions": {"q": {"model": "jev", "child_context": "start"}}}),
    ("decisions", {"model": "llm"}),
    ("decisions", {"model": "unknown", "child_context": "start"}),
    ("decisions", {"model": "llm", "child_context": "start", "suite_context": "rules"}),
    ("decisions", {"model": "llm", "child_context": "start", "instructions": ["override"]}),
    ("decisions", {"model": "llm", "child_context": "start", "choices": {"a": "A", "b": "B"}}),
    ("decisions", {"model": "jev", "child_context": "start", "choices": {"a": "A", "b": "B"}}),
    ("decisions", {"model": "jev", "child_context": "start", "schema": {"type": "string"}}),
])
def test_invalid_definition(db, kind, definition):
    with pytest.raises(HTTPException) as error:
        publish(db, "a", kind, "test", definition)
    assert error.value.status_code == 422


@pytest.mark.parametrize("choices", [
    {"one": "one"}, {"one": "one", "two": " "}, {"one": "one", "two": 2},
    {"": "one", "two": "two"}, {str(i): str(i) for i in range(256)},
])
def test_invalid_choices(db, suite, choices):
    suite["questions"]["extra"]["choices"] = choices
    with pytest.raises(HTTPException) as error:
        publish(db, "a", "suites", "check", suite)
    assert error.value.status_code == 422


@pytest.mark.parametrize("schema", [
    None, {}, {"$ref": "https://example.invalid/schema"},
    {"type": "array", "items": {"$ref": "#/definitions/example"}},
    {"type": "object", "properties": {"x": {"type": "string", "format": "date"}}},
    {"type": "object", "properties": {}, "required": ["absent"]},
    {"enum": []}, {"type": "integer", "enum": ["bad"]}, {"type": "invalid"},
    {"type": "string", "pattern": "^(a+)+$"}, {"type": "string", "pattern": "^[abc$"},
    {"type": "string", "pattern": "^a{99999999}$"},
])
def test_unsupported_schema(db, schema):
    with pytest.raises(HTTPException) as error:
        publish(db, "a", "decisions", "read", {"model": "llm", "child_context": "start", "schema": schema})
    assert error.value.status_code == 422


def test_instruction_limit_counts_utf8_bytes_and_preserves_previous_text(db):
    text = "é" * 8192
    put_context(db, "a", "child_context", "start", text)
    with pytest.raises(HTTPException) as error:
        put_context(db, "a", "child_context", "start", text + "x")
    assert error.value.status_code == 422
    published = publish(db, "a", "decisions", "read", {"model": "llm", "child_context": "start"})
    assert published["questions"]["answer"]["instructions"] == ["app", text]


def test_suite_question_limit(db):
    questions = {f"q{i}": {"model": "llm", "child_context": "start"} for i in range(65)}
    with pytest.raises(HTTPException) as error:
        publish(db, "a", "suites", "read", {"questions": questions})
    assert error.value.status_code == 422
    del questions["q64"]
    published = publish(db, "a", "suites", "read", {"questions": questions})
    assert published["version"] == 1
    assert len(published["questions"]) == 64


def test_repeated_contexts_count_toward_publication_budget(db):
    for kind, name in [("app_context", ""), ("suite_context", "rules"), ("child_context", "start")]:
        put_context(db, "a", kind, name, "é" * 8192)
    questions = {f"q{i}": {"model": "llm", "child_context": "start"} for i in range(11)}
    with pytest.raises(HTTPException) as error:
        publish(db, "a", "suites", "read", {"questions": questions, "suite_context": "rules"})
    assert error.value.status_code == 422
    assert list_versions(db, "a", "suites") == []
    published = publish(db, "a", "suites", "read", {"questions": questions})
    assert published["version"] == 1


def test_publication_budget_includes_discovery_schema(db):
    # The answer enum appears both on the question and in the result schema.
    definition = {"model": "llm", "child_context": "start", "schema": {"enum": ["é" * 135000]}}
    with pytest.raises(HTTPException) as error:
        publish(db, "a", "decisions", "read", definition)
    assert error.value.status_code == 422
    assert list_versions(db, "a", "decisions") == []
