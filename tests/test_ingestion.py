import pytest

from knowledge.chunking import get_splitter, split_text
from knowledge.ingestion import ingest_article
from knowledge.models import Chunk, Tenant
from knowledge.store import get_store

pytestmark = pytest.mark.django_db


@pytest.fixture
def tenant():
    return Tenant.objects.create(slug="acme")


def ingest(tenant, text):
    return ingest_article(tenant, "a1", "Title", "https://example.com", text)


def test_unchanged_article_is_skipped(tenant):
    assert ingest(tenant, "one") is True
    assert ingest(tenant, "one") is False


def test_new_chunk_size_loads_the_article_again(tenant, settings):
    ingest(tenant, "one")
    settings.CHUNK_TOKENS = 200
    assert ingest(tenant, "one") is True


def test_new_version_replaces_the_old_one(tenant):
    ingest(tenant, "word " * 1000)
    assert Chunk.objects.count() > 1
    ingest(tenant, "new")
    chunk = Chunk.objects.get()
    assert chunk.text == "new"
    assert get_store().get()["ids"] == [str(chunk.id)]


def test_crash_while_saving_keeps_the_old_text(tenant, monkeypatch):
    ingest(tenant, "old")

    def crash(*args, **kwargs):
        raise RuntimeError

    monkeypatch.setattr(Chunk.objects, "bulk_create", crash)
    with pytest.raises(RuntimeError):
        ingest(tenant, "new")
    assert Chunk.objects.get().text == "old"


def test_chunks_stay_under_the_limit_and_lose_nothing(settings):
    text = "\n".join(f"Step {i}: " + "word " * 40 for i in range(50))
    chunks = split_text(text)
    assert all(get_splitter()._length_function(c) <= settings.CHUNK_TOKENS for c in chunks)
    assert all(f"Step {i}:" in " ".join(chunks) for i in range(50))
