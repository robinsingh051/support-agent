# Support assistant

Answers customer questions from a company's help centre. It runs on the real Wix help centre and
is tested on real customer questions from [WixQA](https://huggingface.co/datasets/Wix/WixQA).
Several companies can share it, and each one can only search its own articles.

**Status:** loading, search, search scores and answers with sources work. Next: answer scores.

## Run it

Needs [uv](https://docs.astral.sh/uv/). No database server or Docker. Answers need a
Gemini API key; everything else works without one. The first run downloads the embedding model
and the dataset.

```bash
uv sync
cp .env.example .env            # add your GEMINI_API_KEY
uv run python manage.py migrate
uv run python manage.py load_wixqa --articles 1000   # leave out --articles for all 6,221
uv run python manage.py ask "How do I connect my domain?"
uv run python manage.py evaluate_search
uv run pytest
```

## How it works

| File in `knowledge/` | Job |
|---|---|
| `models.py` | Tenants, articles and chunks, in SQLite |
| `chunking.py` | Splits an article into pieces the model can read |
| `store.py` | Chroma and the `bge-small` embedding model, through LangChain |
| `ingestion.py` | Saves an article in both places, safely |
| `search.py` | Vector, keyword, hybrid and reranked search for one tenant, with LangChain retrievers |
| `assistant.py` | The LangGraph flow: search, write an answer, check its sources |
| `wixqa.py`, `metrics.py` | The test data and the scores |

## Search results

1,000 articles, 200 questions in each set. `uv run python manage.py evaluate_search` repeats this.

| Search | Simulated Recall@5 | Simulated MRR | Expert Recall@5 | Expert MRR |
|---|---|---|---|---|
| Vector, plain chunks (first version) | 0.743 | 0.591 | 0.816 | 0.703 |
| **Vector, title on every chunk** | **0.798** | **0.661** | **0.862** | **0.725** |
| Keyword (BM25), titles | 0.553 | 0.426 | 0.660 | 0.528 |
| Hybrid 90/10, titles | 0.797 | 0.651 | 0.864 | 0.717 |
| Vector + reranker, titles | 0.805 | 0.626 | 0.858 | 0.721 |

- **Titles helped most.** Only an article's first chunk contains its title, so later chunks did not say
  what they were about. The Recall@5 gain is larger than chance on both sets (paired bootstrap,
  95% range +0.022 to +0.090 and +0.013 to +0.081).
- **Hybrid search and the reranker did not help** once titles were in, so the assistant uses vector
  search alone. It is also the fastest. The other methods stay in the code so they can be compared
  again on other data or with other models.

## Design decisions

- **Text in SQLite, vectors in Chroma.** The two cannot share a transaction, so new vectors are
  added first, then the text is swapped, then old vectors are deleted. A crash can leave a few
  unused vectors, which search skips, but never wrong text.
- **The tenant is checked twice:** in Chroma, and again when the text is loaded from SQLite.
- **Unchanged articles are skipped,** so loading can be stopped and started again.
- **`bge-small-en-v1.5` runs locally** and reads 512 tokens. Chroma's default model reads 256 and
  ignores the rest.
- **An answer without a real source is never shown.** Gemini must say which articles it used, and the
  code checks them. Otherwise the customer sees "I don't know".
- **The keyword index lives in memory.** Restart a running server after loading articles from
  another process.
