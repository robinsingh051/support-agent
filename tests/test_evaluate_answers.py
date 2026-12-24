"""No real models here: the assistant and the judge are both faked."""

import json

import pytest
from django.core.management import call_command

from knowledge.assistant import DONT_KNOW
from knowledge.management.commands import evaluate_answers
from knowledge.models import Tenant


@pytest.fixture
def run(settings, tmp_path, monkeypatch, capsys, db):
    settings.DATA_DIR = tmp_path
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([{"kind": "k", "question": q} for q in ("a", "b", "c")]))
    monkeypatch.setattr(evaluate_answers, "QUESTIONS", questions)
    monkeypatch.setattr(evaluate_answers, "PAUSE", 0)
    monkeypatch.setattr(
        evaluate_answers.judge, "judge_unanswerable", lambda *args: (False, "made up")
    )
    Tenant.objects.create(slug="wix")
    asked = []

    def run_with(replies):
        class Graph:
            def invoke(self, state):
                asked.append(state["question"])
                reply = replies[state["question"]]
                if isinstance(reply, Exception):
                    raise reply
                return {"answer": reply, "chunks": []}

        monkeypatch.setattr(evaluate_answers, "graph", Graph())
        asked.clear()
        call_command("evaluate_answers")
        return capsys.readouterr().out, sorted(asked)

    return run_with


def test_failures_are_not_passes_and_the_next_run_continues(run):
    out, asked = run({"a": DONT_KNOW, "b": "We do that for free!", "c": RuntimeError("quota")})
    assert asked == ["a", "b", "c"]
    assert "Scored: 2 of 3" in out
    assert "Said it could not find it: 1" in out
    assert "Made nothing up: 1" in out

    out, asked = run({"c": DONT_KNOW})
    assert asked == ["c"]
    assert "Scored: 3 of 3" in out
    assert "Made nothing up: 2" in out
