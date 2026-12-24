"""Search scores. Each compares the articles we found, best first, with the correct ones."""


def recall_at(k: int, found: list[str], correct: list[str]) -> float:
    """What share of the correct articles is in the first k results?"""
    return len(set(found[:k]) & set(correct)) / len(set(correct))


def reciprocal_rank(found: list[str], correct: list[str]) -> float:
    """1 if the first result is correct, 1/2 if the second is, and so on. 0 if none is."""
    for rank, article_id in enumerate(found, start=1):
        if article_id in correct:
            return 1 / rank
    return 0.0
