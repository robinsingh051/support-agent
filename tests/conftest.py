import pytest
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_core.cross_encoders import BaseCrossEncoder
from langchain_core.embeddings import DeterministicFakeEmbedding

from knowledge import search, store
from knowledge.search import keyword_retriever


class FakeCrossEncoder(BaseCrossEncoder):
    """Scores a text by how many words it shares with the question."""

    def score(self, pairs):
        return [len(set(q.lower().split()) & set(t.lower().split())) for q, t in pairs]


@pytest.fixture(autouse=True)
def isolated_store(settings, tmp_path, monkeypatch, request):
    """Each test gets an empty Chroma folder and fast fake embeddings.

    The fake gives the same text the same vector, but it knows nothing about meaning.
    """
    settings.CHROMA_PATH = tmp_path / "chroma"
    if "real_model" not in request.keywords:
        monkeypatch.setattr(store, "get_embeddings", lambda: DeterministicFakeEmbedding(size=384))
        reranker = CrossEncoderReranker(model=FakeCrossEncoder(), top_n=20)
        monkeypatch.setattr(search, "get_reranker", lambda: reranker)
    store.get_store.cache_clear()
    keyword_retriever.cache_clear()
    yield
    store.get_store.cache_clear()
    keyword_retriever.cache_clear()
