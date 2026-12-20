"""Index every new PDF in data/, then chat in the terminal. Use --no-chat to only index."""
import sys

import rag


def main():
    index = rag.load_index()
    print(f"{len(rag.load_manifest())} papers indexed.")
    if "--no-chat" in sys.argv:
        return
    engine = rag.make_chat_engine(index)
    while (query := input("\nAsk a question (or 'exit') > ").strip()).lower() not in ("exit", "quit"):
        if query:
            response = engine.chat(query)
            print(f"\n{response}\n\nSources:", *rag.format_sources(response.source_nodes), sep="\n")


if __name__ == "__main__":
    main()
