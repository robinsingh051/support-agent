import hashlib

from django.conf import settings
from django.db import transaction

from .chunking import split_text
from .models import Article, Chunk, Tenant
from .search import keyword_retriever
from .store import get_store


def fingerprint(title: str, text: str) -> str:
    """Changes when the article, the model or the chunk size changes."""
    parts = [settings.EMBEDDING_MODEL, settings.CHUNK_TOKENS, settings.CHUNK_OVERLAP, title, text]
    return hashlib.sha256("\n".join(map(str, parts)).encode()).hexdigest()


def ingest_article(tenant: Tenant, external_id: str, title: str, url: str, text: str) -> bool:
    """Store one article. Returns False if it has not changed since last time."""
    new_hash = fingerprint(title, text)
    if Article.objects.filter(
        tenant=tenant, external_id=external_id, content_hash=new_hash
    ).exists():
        return False

    article = Article(title=title)  # not saved yet: the vectors come first
    chunks = [
        Chunk(article=article, position=i, text=piece) for i, piece in enumerate(split_text(text))
    ]
    if not chunks:
        raise ValueError(f"Article {external_id} has no text")

    # Chroma and SQLite cannot share a transaction, so the order matters:
    # add new vectors, swap the text, then delete old vectors. If we crash in between,
    # some vectors have no text. Search skips those, so nobody sees wrong content.
    get_store().add_texts(
        texts=[chunk.with_title() for chunk in chunks],
        metadatas=[{"tenant_id": tenant.id} for _ in chunks],
        ids=[str(chunk.id) for chunk in chunks],
    )

    with transaction.atomic():
        article, _ = Article.objects.update_or_create(
            tenant=tenant,
            external_id=external_id,
            defaults={"title": title, "url": url, "content_hash": new_hash},
        )
        old_ids = [str(chunk.id) for chunk in article.chunks.all()]
        article.chunks.all().delete()
        for chunk in chunks:
            chunk.article = article
        Chunk.objects.bulk_create(chunks)
    keyword_retriever.cache_clear()  # the text changed, so rebuild the keyword index

    if old_ids:
        get_store().delete(ids=old_ids)
    return True
