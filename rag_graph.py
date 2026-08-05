"""
LangGraph multi-agent workflow for the enterprise document Q&A assistant.

Graph shape:

    START -> router -----(route=="direct")-----> direct_answer -> END
               |
               '--------(route=="retrieve")----> retriever -> synthesizer -> END

- `router`      : lightweight classification agent deciding whether a query
                  needs retrieval at all (greetings / meta-questions don't).
- `retriever`   : queries the Chroma vector store (see ingest.py) for the
                  top-k most relevant chunks to the question.
- `synthesizer` : turns retrieved chunks into a cited answer. Uses a real
                  LLM call (Anthropic Claude) if ANTHROPIC_API_KEY is set in
                  the environment; otherwise falls back to a deterministic
                  extractive summary so the graph is fully runnable and
                  demoable with zero external dependencies/keys.
- `direct_answer`: short-circuits retrieval for small talk / meta questions.

This mirrors the shape most production "agentic RAG" systems use: a router
agent deciding *whether/how* to retrieve, a retrieval agent, and a generation
agent -- the same pattern named in the AI Engineer job postings this project
was built to speak to (multi-agent orchestration + RAG + vector search).
"""

import os
from pathlib import Path
from typing import List, TypedDict

import chromadb
from langgraph.graph import StateGraph, START, END

from embeddings import LSAEmbeddingFunction

DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "enterprise_docs"

GREETING_KEYWORDS = {"hi", "hello", "hey", "thanks", "thank you", "who are you", "what can you do"}


class RetrievedChunk(TypedDict):
    text: str
    source: str
    distance: float


class GraphState(TypedDict, total=False):
    question: str
    route: str
    retrieved: List[RetrievedChunk]
    answer: str


def _load_collection():
    embedder = LSAEmbeddingFunction()  # loads the fitted pipeline saved by ingest.py
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_collection(name=COLLECTION_NAME, embedding_function=embedder)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def router_node(state: GraphState) -> GraphState:
    q = state["question"].strip().lower()
    is_greeting = any(kw in q for kw in GREETING_KEYWORDS) and len(q.split()) <= 6
    return {"route": "direct" if is_greeting else "retrieve"}


def retriever_node(state: GraphState, collection, top_k: int = 3) -> GraphState:
    results = collection.query(query_texts=[state["question"]], n_results=top_k)
    retrieved: List[RetrievedChunk] = []
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]
    for doc, meta, dist in zip(docs, metas, dists):
        retrieved.append({"text": doc, "source": meta["source"], "distance": dist})
    return {"retrieved": retrieved}


def _extractive_synthesis(question: str, retrieved: List[RetrievedChunk]) -> str:
    if not retrieved:
        return "I couldn't find anything in the knowledge base relevant to that question."
    lines = [f"Based on the internal knowledge base, here's what's relevant to: \"{question}\"\n"]
    for i, r in enumerate(retrieved, start=1):
        lines.append(f"[{i}] ({r['source']}) {r['text']}")
    lines.append(
        "\n(Extractive fallback synthesis -- no ANTHROPIC_API_KEY set. "
        "Set one to have Claude generate a natural-language answer from these "
        "same retrieved passages instead of returning them directly.)"
    )
    return "\n".join(lines)


def _llm_synthesis(question: str, retrieved: List[RetrievedChunk]) -> str:
    import anthropic  # only imported when a key is actually configured

    client = anthropic.Anthropic()
    context = "\n\n".join(f"[{r['source']}] {r['text']}" for r in retrieved)
    prompt = (
        "You are an internal enterprise assistant. Answer the user's question "
        "using ONLY the context below. Cite the source document name for any "
        "claim you make. If the context doesn't contain the answer, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    response = client.messages.create(
        model="claude-3-5-haiku-latest",
        max_tokens=400,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def synthesizer_node(state: GraphState) -> GraphState:
    retrieved = state.get("retrieved", [])
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return {"answer": _llm_synthesis(state["question"], retrieved)}
        except Exception as e:  # pragma: no cover - defensive fallback
            return {"answer": f"[LLM call failed, falling back to extractive answer: {e}]\n\n"
                               + _extractive_synthesis(state["question"], retrieved)}
    return {"answer": _extractive_synthesis(state["question"], retrieved)}


def direct_answer_node(state: GraphState) -> GraphState:
    return {"answer": "Hi! I'm the enterprise knowledge base assistant -- ask me about "
                       "IT security, remote work, expenses, PTO, onboarding, or incident response."}


def _route_decision(state: GraphState) -> str:
    return state["route"]


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph():
    collection = _load_collection()

    graph = StateGraph(GraphState)
    graph.add_node("router", router_node)
    graph.add_node("retriever", lambda state: retriever_node(state, collection))
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("direct_answer", direct_answer_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        _route_decision,
        {"retrieve": "retriever", "direct": "direct_answer"},
    )
    graph.add_edge("retriever", "synthesizer")
    graph.add_edge("synthesizer", END)
    graph.add_edge("direct_answer", END)

    return graph.compile()


if __name__ == "__main__":
    app = build_graph()
    print(app.get_graph().draw_ascii())
