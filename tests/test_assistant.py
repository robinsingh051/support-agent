"""Gemini is replaced by a fake here, so these tests are free and always behave the same."""

import pytest

from knowledge import assistant
from knowledge.assistant import DONT_KNOW, Draft, answer_question
from knowledge.ingestion import ingest_article
from knowledge.models import Tenant


@pytest.fixture
def tenant(db):
    tenant = Tenant.objects.create(slug="acme")
    ingest_article(tenant, "a1", "Refunds", "https://example.com", "Refunds take 14 days.")
    return tenant


@pytest.fixture
def gemini_says(monkeypatch):
    prompts = []

    def set_reply(**draft):
        def fake(prompt):
            prompts.append(prompt)
            return Draft(**draft)

        monkeypatch.setattr(assistant, "ask_gemini", fake)
        return prompts

    return set_reply


def test_answer_comes_with_its_source(tenant, gemini_says):
    prompts = gemini_says(answered=True, answer="14 days.", sources=[1])
    answer, sources = answer_question(tenant, "How long do refunds take?")
    assert answer == "14 days."
    assert [article.title for article in sources] == ["Refunds"]
    assert "Refunds take 14 days." in prompts[0]


@pytest.mark.parametrize(
    "draft",
    [
        {"answered": False, "answer": "", "sources": []},
        {"answered": True, "answer": "Trust me.", "sources": []},
        {"answered": True, "answer": "Trust me.", "sources": [7]},
        {"answered": True, "answer": "Trust me.", "sources": [0]},
        {"answered": True, "answer": " ", "sources": [1]},
    ],
    ids=["not answered", "no source", "made-up source", "source zero", "empty answer"],
)
def test_untrusted_answers_are_never_shown(tenant, gemini_says, draft):
    gemini_says(**draft)
    assert answer_question(tenant, "Anything?") == (DONT_KNOW, [])


def test_each_article_is_listed_once(tenant, gemini_says):
    ingest_article(tenant, "a1", "Refunds", "https://example.com", "refund " * 900)
    gemini_says(answered=True, answer="Yes.", sources=[1, 2])
    assert len(answer_question(tenant, "refund?")[1]) == 1
