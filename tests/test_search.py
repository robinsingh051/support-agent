import pytest

from knowledge.ingestion import ingest_article
from knowledge.metrics import recall_at, reciprocal_rank
from knowledge.models import Chunk, Tenant
from knowledge.search import RETRIEVERS, search
from knowledge.store import get_store


def ingest(tenant, text):
    ingest_article(tenant, text, text, "https://example.com", text)


def found(tenant, question, method):
    return [chunk.text for chunk in search(tenant, question, k=50, method=method)]


@pytest.fixture
def tenants(db):
    acme, globex = (Tenant.objects.create(slug=slug) for slug in ("acme", "globex"))
    ingest(acme, "refunds take 14 days")
    ingest(globex, "globex secret")
    return acme, globex


@pytest.mark.parametrize("method", RETRIEVERS)
def test_one_tenant_never_sees_another(tenants, method):
    acme, globex = tenants
    assert found(globex, "globex secret", method) == ["globex secret"]
    assert "globex secret" not in found(acme, "globex secret", method)


def test_wrong_tenant_in_chroma_still_does_not_leak(tenants):
    acme, globex = tenants
    chunk = Chunk.objects.get(article__tenant=globex)
    get_store()._collection.update(ids=[str(chunk.id)], metadatas=[{"tenant_id": acme.id}])
    assert found(acme, "globex secret", "vector") == ["refunds take 14 days"]


def test_keyword_search_ignores_case_and_punctuation(tenants):
    acme, _ = tenants
    for text in ("shipping is free", "logo is blue", "open on monday"):
        ingest(acme, text)
    assert found(acme, "What about REFUNDS?", "keyword")[0] == "refunds take 14 days"


def test_keyword_search_sees_new_text_after_a_change(tenants):
    acme, _ = tenants
    found(acme, "refunds", "keyword")  # builds the index
    ingest_article(acme, "refunds take 14 days", "t", "https://example.com", "shipping is free")
    assert found(acme, "refunds", "keyword") == ["shipping is free"]


@pytest.mark.parametrize("method", RETRIEVERS)
def test_tenant_without_articles_finds_nothing(db, method):
    assert found(Tenant.objects.create(slug="new"), "refunds", method) == []


def test_reranker_puts_the_best_match_first(tenants):
    acme, _ = tenants
    for text in ("logo is blue", "open on monday", "shipping is free today"):
        ingest(acme, text)
    assert found(acme, "is shipping free", "reranked")[0] == "shipping is free today"


def test_later_chunks_can_be_found_by_title(tenants):
    acme, _ = tenants
    ingest_article(acme, "long", "Zebra Plan", "https://example.com", "word " * 1000)
    chunks = list(Chunk.objects.filter(article__title="Zebra Plan").order_by("position"))
    assert len(chunks) > 1
    assert not chunks[1].text.startswith("Zebra Plan")
    assert chunks[1].text in found(acme, "zebra", "keyword")


@pytest.mark.real_model
@pytest.mark.parametrize("method", ["vector", "reranked"])
def test_real_model_understands_meaning(db, method):
    tenant = Tenant.objects.create(slug="acme")
    ingest(tenant, "The company logo is blue and white.")
    ingest(tenant, "Pass timeout=10 to change how long a request waits.")
    assert "timeout" in found(tenant, "When does it give up waiting?", method)[0]


def test_recall_counts_the_share_of_correct_articles():
    assert recall_at(5, ["x", "a"], ["a"]) == 1
    assert recall_at(1, ["x", "a"], ["a"]) == 0
    assert recall_at(5, ["a", "x"], ["a", "b"]) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "x"], ["a"]) == 1
    assert reciprocal_rank(["x", "a"], ["a"]) == 0.5
    assert reciprocal_rank(["x"], ["a"]) == 0
