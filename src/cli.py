"""
cli.py - run the assistant from the terminal.

Examples:
    python -m src.cli --docs docs --ask "How many sick leave days do I get?"
    python -m src.cli --docs docs --retriever embeddings --llm --ask "How much holiday time do I get?"
    python -m src.cli --docs docs            (interactive; type 'quit' to stop)
"""
import argparse

from src.qa import SecureDocQA


def show(answer):
    print(f"\n[{answer.status.upper()}]  ({answer.mode})")
    print(answer.text)
    for s in answer.sources:
        print(f"  - source: {s['source']} (page {s['page']}, score {s['score']})")
    if answer.pii_masked:
        print(f"  - personal data hidden: {answer.pii_masked}")
    if answer.dropped_chunks:
        print(f"  - poisoned chunks dropped: {answer.dropped_chunks}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default="docs", help="folder with .pdf/.txt files")
    parser.add_argument("--ask", help="a single question (omit for interactive mode)")
    parser.add_argument("--retriever", choices=["tfidf", "embeddings"], default="tfidf")
    parser.add_argument("--llm", action="store_true",
                        help="use an LLM to write answers (needs LLM_API_KEY)")
    args = parser.parse_args()

    qa = SecureDocQA(args.docs, retriever=args.retriever,
                     generator="auto" if args.llm else None)
    if args.llm and qa.generator is None:
        print("Note: LLM_API_KEY is not set, so answers will quote passages instead.")
    print(f"Loaded {len(qa.chunks)} chunks from '{args.docs}' using {args.retriever}")

    if args.ask:
        show(qa.ask(args.ask))
        return
    while True:
        q = input("\nAsk a question (or 'quit'): ").strip()
        if q.lower() in {"quit", "exit", ""}:
            break
        show(qa.ask(q))


if __name__ == "__main__":
    main()
