# Support assistant

Answers customer questions from a company's help centre. It runs on the real Wix help centre and
is tested on real customer questions from [WixQA](https://huggingface.co/datasets/Wix/WixQA).
Several companies can share it, and each one can only search its own articles.

**Status:** the web page, loading, search, search scores and answers with quotes work, and questions the help
centre cannot answer are tested. Next: scoring the answers it does give.

## Run it

Needs [uv](https://docs.astral.sh/uv/). No database server or Docker. Answers need a
free Groq API key, and marking them needs a Gemini key; everything else works without one. The first run downloads the embedding model
and the dataset.

```bash
uv sync
cp .env.example .env            # add your GROQ_API_KEY and GEMINI_API_KEY
uv run python manage.py migrate
uv run python manage.py load_wixqa --articles 1000   # leave out --articles for all 6,221
uv run python manage.py runserver    # then open http://127.0.0.1:8000
uv run python manage.py ask "How do I connect my domain?"
uv run python manage.py evaluate_search
uv run python manage.py evaluate_answers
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
| `assistant.py` | The LangGraph flow: search, write an answer, check its quotes |
| `judge.py` | DeepEval, with Gemini as the judge |
| `views.py`, `templates/` | The web page: streams each step, then shows each sentence next to its quote |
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

## Questions it cannot answer

20 questions in `evals/unanswerable.json`, checked by hand against search results from all 6,221
articles: things Wix does not cover, other companies' products, private account data and tricks.
Groq's `gpt-oss-120b` answers. Replies that are not "I couldn't find this" go to a DeepEval judge
running on Gemini, so no model marks its own work. `uv run python manage.py evaluate_answers`
repeats this.

These scores are from the first version, before the quote check below. The full set has not been run
again yet.

| Reply | Count |
|---|---|
| Said it could not find the answer | 18 of 20 |
| Answered, and the articles support it | 1 |
| Answered with steps that are not in the articles | 1 |

The two answered questions were marked by hand, because the judge's free daily quota had run out.
The failure: asked "How much money did my store make yesterday?", it pointed to the sales reports,
which the articles mention, but added a date filter step, which they do not.

This only shows that it refuses when it should. An assistant that refused everything would do well
here too, so questions it can answer still need their own score.

## Every sentence needs a real quote

Stricter prompt wording did not reliably fix that failure: it went away, then came back after another
wording change. Attacks also showed that a customer could type a fake article into the question, and
the assistant repeated it and cited a real article number.

So the model must now copy the words that prove each sentence, and code looks for them in the article
it names. If one quote is missing, the customer sees "I couldn't find this in the help centre."

Small live test, read by hand:

| | First version | With the quote check |
|---|---|---|
| Fake article typed into the question | Shown to the customer | Blocked |
| 10 questions Wix can answer | 7 answered | 8 answered |

The 8 comes from checking saved replies again, after the first matching rule proved too strict and
hid two good answers. "Answered" does not mean correct: 2 of the 8 had real quotes that did not
support what the assistant said. The check stops invented sources, not misread ones.

## Design decisions

- **Text in SQLite, vectors in Chroma.** The two cannot share a transaction, so new vectors are
  added first, then the text is swapped, then old vectors are deleted. A crash can leave a few
  unused vectors, which search skips, but never wrong text.
- **The tenant is checked twice:** in Chroma, and again when the text is loaded from SQLite.
- **Unchanged articles are skipped,** so loading can be stopped and started again.
- **`bge-small-en-v1.5` runs locally** and reads 512 tokens. Chroma's default model reads 256 and
  ignores the rest.
- **An answer without real quotes is never shown.** The model can be wrong or tricked, so code
  decides, not the prompt.
- **Rules, articles and the customer's question are separate messages,** so outside text never
  becomes part of the rules. This makes tricks harder, not impossible.
- **The page streams steps, not the answer.** LangGraph reports each step as it finishes. The answer
  is held back until its quotes are checked, so nobody sees text that is about to be rejected.
- **The keyword index lives in memory.** Restart a running server after loading articles from
  another process.
