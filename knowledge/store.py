from functools import lru_cache

from django.conf import settings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)


@lru_cache(maxsize=1)  # load the model once, not on every search
def get_store() -> Chroma:
    # One collection per model, because vectors from different models cannot be compared.
    return Chroma(
        collection_name="chunks-" + settings.EMBEDDING_MODEL.split("/")[-1],
        embedding_function=get_embeddings(),
        persist_directory=str(settings.CHROMA_PATH),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
