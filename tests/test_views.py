import json

import pytest
from groq import GroqError

from knowledge import assistant
from knowledge.assistant import DONT_KNOW, Draft, Part
from knowledge.ingestion import ingest_article
from knowledge.models import Tenant


@pytest.fixture
def ask(client, db, monkeypatch):
    tenant = Tenant.objects.create(slug="wix")
    ingest_article(tenant, "a1", "Refunds", "https://example.com/r", "Refunds take <b>14</b> days.")

    def send(reply, question="How long?"):
        def fake(messages):
            if isinstance(reply, Exception):
                raise reply
            return reply

        monkeypatch.setattr(assistant, "ask_llm", fake)
        response = client.post("/ask/", {"question": question})
        assert response.status_code == 200
        return [json.loads(line) for line in response.getvalue().decode().splitlines()]

    return send


def test_page_opens_without_calling_the_model(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Type your question" in response.text


def finished(messages):
    return [message["finished"] for message in messages if "finished" in message]


def test_steps_come_first_and_the_answer_last(ask):
    part = Part(source=1, quote="Refunds take <b>14</b> days", text="It takes 14 days.")
    messages = ask(Draft(answered=True, parts=[part]))
    assert finished(messages) == [
        "Found 1 article",
        "Drafted, with 1 quote",
        "1 of 1 found in the articles",
    ]
    assert messages[1]["items"] == ["Refunds"]
    reply = messages[-1]["reply"]
    assert "It takes 14 days." in reply
    assert "https://example.com/r" in reply
    assert "Refunds take &lt;b&gt;14&lt;/b&gt; days" in reply  # shown as text, never run as HTML


def test_unproven_answer_is_never_sent(ask):
    part = Part(source=1, quote="Everyone gets 500 dollars", text="You get 500 dollars.")
    messages = ask(Draft(answered=True, parts=[part]))
    assert finished(messages)[-1] == "0 of 1 found in the articles"
    assert "500 dollars" not in json.dumps(messages)
    assert DONT_KNOW.replace("'", "&#x27;") in messages[-1]["reply"]


def test_question_without_an_answer(ask):
    messages = ask(Draft(answered=False, parts=[]))
    assert finished(messages)[-1] == "The articles do not answer this"
    assert DONT_KNOW.replace("'", "&#x27;") in messages[-1]["reply"]


def test_model_failure_shows_a_friendly_message(ask):
    messages = ask(GroqError("secret details"))
    assert "answer right now" in messages[-1]["reply"]
    assert "secret details" not in json.dumps(messages)


@pytest.mark.parametrize("question", ["", "   ", "x" * 301])
def test_bad_questions_never_reach_the_model(client, monkeypatch, question):
    monkeypatch.setattr(assistant, "ask_llm", lambda messages: pytest.fail("model was called"))
    assert client.post("/ask/", {"question": question}).status_code == 400
