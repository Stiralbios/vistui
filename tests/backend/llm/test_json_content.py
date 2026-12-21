"""Unit tests for parsing the JSON a chat model writes back.

The cloud chat model of the live stack answers with a Markdown code fence around
its JSON (```json ... ```), which ``json.loads`` rejects at the first backtick.
The ingestion pipelines used to fail every topic and fact stage because of it.
"""

import json

import pytest
from backend.llm.json_content import parse_model_json


def test_parses_plain_json() -> None:
    """A model that answers bare JSON is parsed as is."""
    assert parse_model_json('{"summary": "a fact"}') == {"summary": "a fact"}


def test_parses_an_array() -> None:
    """The pipelines expect a list of actions as often as a single object."""
    assert parse_model_json('[{"action": "create"}]') == [{"action": "create"}]


def test_strips_a_json_code_fence() -> None:
    """The fence and its language tag are not part of the payload."""
    fenced = '```json\n[\n  {\n    "action": "create",\n    "summary": "x"\n  }\n]\n```'
    assert parse_model_json(fenced) == [{"action": "create", "summary": "x"}]


def test_strips_a_fence_without_language() -> None:
    """Some answers fence with a bare ``` line."""
    assert parse_model_json('```\n{"summary": "y"}\n```') == {"summary": "y"}


def test_tolerates_surrounding_whitespace() -> None:
    """Leading and trailing whitespace, inside or outside the fence, is ignored."""
    assert parse_model_json('\n  ```JSON\n {"summary": "z"} \n```  \n') == {"summary": "z"}


def test_rejects_a_payload_that_is_not_json() -> None:
    """A prose answer still raises the JSON error the callers turn into a ChatError."""
    with pytest.raises(json.JSONDecodeError):
        parse_model_json("Sure! Here is the JSON you asked for.")


def test_rejects_an_empty_answer() -> None:
    """An empty completion keeps the error message of the old code path."""
    with pytest.raises(json.JSONDecodeError):
        parse_model_json("")
