"""WixQA: the Wix help centre plus real customer questions. MIT licence.

https://huggingface.co/datasets/Wix/WixQA
"""

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

REVISION = "d662dc42479c14e202eccd832f8c4b66a035c4cc"  # pinned, so scores stay comparable


def _read(filename: str) -> list[dict]:
    path = hf_hub_download("Wix/WixQA", filename, repo_type="dataset", revision=REVISION)
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def load_questions(name: str) -> list[dict]:
    """name is "expertwritten" or "simulated"."""
    return _read(f"wixqa_{name}/test.jsonl")


def load_articles(limit: int | None = None) -> list[dict]:
    """With a limit, articles that answer a question come first, so every question stays fair."""
    needed = {
        article_id
        for name in ("expertwritten", "simulated")
        for question in load_questions(name)
        for article_id in question["article_ids"]
    }
    articles = _read("wix_kb_corpus/wix_kb_corpus.jsonl")
    articles.sort(key=lambda article: article["id"] not in needed)
    return articles[:limit]
