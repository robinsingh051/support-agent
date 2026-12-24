"""Search with LangChain retrievers.

The tenant always comes from our code, never from the user or the model.
"""

import re
from functools import lru_cache

from django.conf import settings
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from .models import Chunk, Tenant
from .store import get_store

CANDIDATES = 30  # how many results each retriever finds before we keep the best ones
RERANKED = 20  # how many the reranker reads: 30 was slower and no better
WEIGHTS = [0.9, 0.1]  # vector, keyword: the best of the weights tried on the simulated questions


def words(text: str) -> list[str]:
    """LangChain's default only splits on spaces, so "Refund?" would not match "refund"."""
    return re.findall(r"\w+", text.lower())


def vector_retriever(tenant: Tenant, k: int = CANDIDATES):
    """Closest in meaning: finds "give money back" when the article says "refund"."""
    return get_store().as_retriever(search_kwargs={"k": k, "filter": {"tenant_id": tenant.id}})


@lru_cache(maxsize=10)  # the keyword index lives in memory, so build it once per tenant
def keyword_retriever(tenant: Tenant) -> BM25Retriever:
    """Shares the same words: finds exact names such as "Payflex"."""
    chunks = Chunk.objects.filter(article__tenant=tenant).select_related("article")
    documents = [Document(id=str(chunk.id), page_content=chunk.with_title()) for chunk in chunks]
    return BM25Retriever.from_documents(documents, k=CANDIDATES, preprocess_func=words)


def hybrid_retriever(tenant: Tenant) -> EnsembleRetriever:
    """Both together, merged by rank (reciprocal rank fusion)."""
    return EnsembleRetriever(
        retrievers=[vector_retriever(tenant), keyword_retriever(tenant)], weights=WEIGHTS
    )


@lru_cache(maxsize=1)  # load the model once
def get_reranker() -> CrossEncoderReranker:
    model = HuggingFaceCrossEncoder(model_name=settings.RERANKER_MODEL)
    return CrossEncoderReranker(model=model, top_n=RERANKED)


def reranked_retriever(tenant: Tenant) -> ContextualCompressionRetriever:
    """Vector search finds candidates fast. The reranker then reads the question together with
    each candidate, which is slower but judges them better."""
    return ContextualCompressionRetriever(
        base_retriever=vector_retriever(tenant, k=RERANKED), base_compressor=get_reranker()
    )


RETRIEVERS = {
    "vector": vector_retriever,
    "keyword": keyword_retriever,
    "hybrid": hybrid_retriever,
    "reranked": reranked_retriever,
}


def search(tenant: Tenant, question: str, k: int = 5, method: str = "vector") -> list[Chunk]:
    if not Chunk.objects.filter(article__tenant=tenant).exists():
        return []
    results = RETRIEVERS[method](tenant).invoke(question)[:k]
    # Load the text from SQLite and check the tenant again, so a mistake in Chroma cannot leak it.
    found = Chunk.objects.select_related("article").filter(
        article__tenant=tenant, id__in=[result.id for result in results]
    )
    chunks = {str(chunk.id): chunk for chunk in found}
    return [chunks[result.id] for result in results if result.id in chunks]
