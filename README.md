# Enterprise Knowledge Base Assistant — Multi-Agent RAG Demo

A small, fully working project built to close a specific, honest gap: prior
resume versions used the *words* "RAG," "vector database," and "multi-agent"
without a project that actually implements them. This one does — real vector
database, real chunking/embedding pipeline, real LangGraph multi-agent graph
with conditional routing, real (optional) LLM-generated synthesis.

Read this whole file before putting it on a resume or talking about it in an
interview — the point isn't the code, it's being able to explain every
decision in it.

## What it does

Answers natural-language questions against a small enterprise document set
(IT security policy, remote work policy, expense policy, PTO policy, incident
response procedure, new-hire onboarding guide) by retrieving the most
relevant chunks from a vector database and synthesizing a cited answer —
short-circuiting retrieval entirely for greetings/meta questions via a router
agent. This mirrors the "intelligent document processing" / "enterprise
document Q&A" pattern both AI Engineer postings this was built for actually
described.

```
python3 ingest.py                                  # build the vector index (run once)
python3 main.py "How many PTO days do I get?"       # ask a question
python3 main.py                                     # or run interactively
```

## Architecture

```
                     START
                       |
                       v
                  +---------+
                  | router  |   <- decides: does this need retrieval?
                  +---------+
                  /          \
        route=="retrieve"   route=="direct"
                /                  \
               v                    v
        +------------+      +----------------+
        | retriever  |      | direct_answer  |
        +------------+      +----------------+
               |                    |
               v                    |
        +--------------+            |
        | synthesizer  |            |
        +--------------+            |
               |                    |
               v                    v
                       END
```

Three real components, each mapping directly to a line item in the job
postings this was built against:

| Job posting asks for | Where it lives in this project |
|---|---|
| "multi-agent systems using LangGraph" | `rag_graph.py` — `StateGraph` with router/retriever/synthesizer/direct_answer nodes and a conditional edge |
| "RAG pipelines," "vector database infrastructure," "semantic search" | `ingest.py` + `embeddings.py` — chunking, embedding, and a real Chroma vector store queried in `retriever_node` |
| "chunking strategies" | `chunking.py` — recursive character splitter with overlap |
| "data preprocessing," "text normalization" | TF-IDF preprocessing (stopword removal, tokenization) inside `embeddings.py` |
| "integrate LLMs into enterprise applications" | `synthesizer_node` in `rag_graph.py` — pluggable Claude call, see below |

## The one deliberate shortcut, and why it's there

**Embeddings are TF-IDF + Truncated SVD (LSA), not a neural embedding
model.** This sandbox's network egress blocks the model-weight downloads
that `sentence-transformers` or Chroma's own default embedding function need
(both attempts failed with a proxy 403 during development — that's not a
theoretical concern, it's what actually happened building this). Rather than
fake it, the embedding function is written as a swappable interface
(`embeddings.py`): `LSAEmbeddingFunction` is the default, and
`SentenceTransformerEmbeddingFunction` is a ready-to-use stub for the moment
you have normal network access. Swapping is a one-line change in `ingest.py`
and `rag_graph.py`.

This is worth understanding, not hiding: TF-IDF/LSA gives you *lexical* +
some latent-semantic similarity (it caught "phishing email" correctly as the
top hit for a phishing question), but it doesn't capture meaning the way a
neural embedding does — it won't know that "time off" and "vacation" are the
same concept unless those words co-occur in the training corpus. That's
exactly the gap a real deployment would close with `sentence-transformers`,
OpenAI/Voyage embeddings, or (for the Malvern-style posting) Amazon Bedrock's
Titan Embeddings model. Being able to say *why* the swap matters, in an
interview, is the actual skill being demonstrated here — not just knowing
Chroma's API.

**LLM synthesis is optional and gracefully degrades.** If you set
`ANTHROPIC_API_KEY` in your environment, `synthesizer_node` calls Claude to
generate a real natural-language answer from the retrieved passages. Without
a key, it falls back to a deterministic extractive summary (concatenates and
cites the retrieved chunks) so the whole graph runs end-to-end with zero
external dependencies — useful for demoing without exposing an API key, and
it's also just good practice: production RAG systems need to run in CI/tests
without hitting a live paid API every time.

## Known limitations (say these out loud in an interview — it reads as
maturity, not weakness)

- Corpus is 6 short documents / 21 chunks — deliberately small so it's easy
  to read and reason about end to end. A real system would need to handle
  thousands of documents, incremental re-indexing, and duplicate/near-duplicate
  detection.
- No re-ranking step (e.g., a cross-encoder re-ranker after initial vector
  retrieval) — a common production addition once you have real neural
  embeddings, since first-pass vector search optimizes for recall, not
  precision.
- No evaluation harness — a production RAG system needs a labeled set of
  question/expected-source pairs to measure retrieval precision/recall
  before and after any change (embedding model swap, chunk size change,
  etc.). This project doesn't have one; building one would be the natural
  next step.
- Router is a keyword heuristic, not a learned/LLM classifier — fine for two
  routes, wouldn't scale to many intents.

## Files

- `data/*.txt` — the source documents (enterprise policy docs)
- `chunking.py` — recursive character-based chunking with overlap
- `embeddings.py` — the embedding function(s); TF-IDF+LSA by default, neural stub included
- `ingest.py` — one-time pipeline: load -> chunk -> fit embeddings -> upsert into Chroma
- `rag_graph.py` — the LangGraph multi-agent graph (router/retriever/synthesizer/direct_answer)
- `main.py` — CLI to run single questions or an interactive loop
- `chroma_db/` — persisted vector store (generated by `ingest.py`)
- `models/embedder.pkl` — the fitted TF-IDF+SVD pipeline (generated by `ingest.py`)

## Setup

```
pip install -r requirements.txt
python3 ingest.py
python3 main.py "What's the reimbursement cap for hotels?"
```
