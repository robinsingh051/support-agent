from functools import lru_cache

from django.conf import settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer


@lru_cache(maxsize=1)
def get_splitter():
    # Count tokens the way the embedding model does: it ignores everything after 512.
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        AutoTokenizer.from_pretrained(settings.EMBEDDING_MODEL),
        chunk_size=settings.CHUNK_TOKENS,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )


def split_text(text: str) -> list[str]:
    return get_splitter().split_text(text)
