"""
CLI entry point for the enterprise document Q&A assistant.

Usage:
    python3 ingest.py                 # one-time: build the vector index
    python3 main.py "your question"   # ask a single question
    python3 main.py                   # interactive loop
"""

import sys

from rag_graph import build_graph


def ask(app, question: str) -> None:
    result = app.invoke({"question": question})
    print(f"\nQ: {question}")
    print(f"route -> {result.get('route')}")
    if result.get("retrieved"):
        print("retrieved chunks:")
        for r in result["retrieved"]:
            print(f"  - ({r['source']}, distance={r['distance']:.3f}) {r['text'][:90]}...")
    print(f"\nA: {result['answer']}\n")
    print("-" * 80)


def main():
    app = build_graph()

    if len(sys.argv) > 1:
        ask(app, " ".join(sys.argv[1:]))
        return

    print("Enterprise Knowledge Base Assistant (type 'quit' to exit)")
    while True:
        try:
            question = input("\nAsk a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in {"quit", "exit"}:
            break
        ask(app, question)


if __name__ == "__main__":
    main()
