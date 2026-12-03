"""kgx.bench parsing, without downloading anything."""

from datetime import datetime

from kgx import bench


def test_parse_anchor():
    assert bench._parse_anchor("March-15-2024") == datetime(2024, 3, 15)
    assert bench._parse_anchor("Apr-02-2024") == datetime(2024, 4, 2)
    assert bench._parse_anchor(None) is None
    assert bench._parse_anchor("someday") is None


def test_flatten_ids_handles_every_shape():
    assert bench._flatten_ids([14, 60]) == [14, 60]
    assert bench._flatten_ids({"original_info": [34], "updated_info": [56]}) == [34, 56]
    assert bench._flatten_ids({"first": ["116"], "x": "n/a"}) == [116]


def test_probe_answer_field_varies_by_type():
    p = bench._probe("contradiction_resolution", 0, {"question": "q", "ideal_answer": "a",
                                                      "source_chat_ids": {"first_statement": [14], "second_statement": [60]},
                                                      "rubric": ["r"]})
    assert p.answer == "a" and p.evidence == [14, 60] and p.id == "contradiction_resolution#0"
    p = bench._probe("preference_following", 1, {"question": "q", "preference_being_tested": "likes black",
                                                  "source_chat_ids": [28, 30]})
    assert p.answer == "likes black"


def test_beam_row_parses_python_literal_probes():
    row = {
        "conversation_id": 7,
        "conversation_seed": {"title": "T", "category": "C"},
        "chat": [[{"id": 0, "role": "user", "content": "hi", "time_anchor": "March-15-2024", "index": "1,1",
                   "question_type": "main_question"},
                  {"id": 1, "role": "assistant", "content": "hello", "time_anchor": None, "index": None,
                   "question_type": None}]],
        "probing_questions": "{'knowledge_update': [{'question': 'q', 'answer': '4 PM', 'source_chat_ids': [0]}]}",
    }
    conv = bench._beam_row(row)
    assert conv.id == "7" and len(conv.turns) == 2
    assert conv.turns[1].ts == datetime(2024, 3, 15)  # the session date is carried onto every turn
    assert conv.probes[0].answer == "4 PM" and conv.probes[0].evidence == [0]


def test_tokens():
    assert bench.tokens("hello world") == 2
    assert bench.approx_tokens("x" * 40) == 10
