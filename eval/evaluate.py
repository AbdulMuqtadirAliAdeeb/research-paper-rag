"""Measure retrieval and answer quality. Run from the project root:

    python eval/evaluate.py --retrieval-only            # fast, no LLM
    python eval/evaluate.py --out eval/results.json     # also generates and scores answers
"""
import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rag  # noqa: E402

REFUSED = re.compile(
    r"(can't|cannot|can not|could not|couldn't|unable to) (find|answer|determine)"
    r"|(no|not|n't) .{0,40}(mention|information|contain|provide|found|specif|discuss)", re.I)


def norm(s: str) -> str:
    return re.sub(r"[^\w%.]+", " ", html.unescape(html.unescape(s))).lower()


def score_answer(row: dict, text: str) -> bool:
    if row["answer"] is None:  # the papers do not contain the answer, so refusing is correct
        return bool(REFUSED.search(text))
    return all(re.search(p, text, re.I) for p in row["answer"])


def retrieval_scores(rows, retriever):
    for r in rows:
        nodes = [n.node for n in retriever.retrieve(r["question"])]
        r["paper_hits"] = [n.metadata["file_name"] == r["file"] for n in nodes]
        r["evidence_hits"] = [
            hit and norm(r["evidence"]) in norm(n.get_content(metadata_mode="none"))
            for hit, n in zip(r["paper_hits"], nodes)
        ]


def rate(rows, key, k):
    return f"{sum(any(r[key][:k]) for r in rows)}/{len(rows)}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--no-bm25", action="store_true", help="embedding search only")
    p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    p.add_argument("--out")
    a = p.parse_args()

    lines = Path(__file__).with_name("questions.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [r for r in map(json.loads, lines) if a.split in ("all", r["split"])]
    index = rag.load_index()
    answerable = [r for r in rows if r["file"]]
    retrieval_scores(answerable, rag.HybridRetriever(index, top_k=10, use_bm25=not a.no_bm25))
    splits = [s for s in ("dev", "test", "all") if a.split in ("all", s)]
    for s in splits:
        x = [r for r in answerable if s in ("all", r["split"])]
        for key in ("paper_hits", "evidence_hits"):
            print(f"{s:4} {key:13}", *(f"@{k} {rate(x, key, k)}" for k in (1, 4, rag.TOP_K, 10)), sep="  ")
    if a.retrieval_only:
        return

    llm = rag.make_llm()
    engine = rag.make_chat_engine(index, llm)
    llm.complete("hi")  # load the model so timings exclude start-up
    for r in rows:
        engine.reset()
        start = time.perf_counter()
        r["response"] = str(engine.chat(r["question"]))
        r["seconds"] = round(time.perf_counter() - start, 2)
        r["correct"] = score_answer(r, r["response"])
        print(r["id"], r["seconds"], "ok  " if r["correct"] else "MISS", r["response"][:140].replace("\n", " "), flush=True)
    for s in splits:
        x = [r for r in rows if s in ("all", r["split"])]
        ans, no = [r for r in x if r["file"]], [r for r in x if not r["file"]]
        secs = sorted(r["seconds"] for r in x)
        print(f"{s:4} answers correct {sum(r['correct'] for r in ans)}/{len(ans)}, "
              f"refused when it should {sum(r['correct'] for r in no)}/{len(no)}, "
              f"wrongly refused {sum(rag.REFUSAL in r['response'] for r in ans)}/{len(ans)}, "
              f"median {secs[len(secs) // 2]:.1f}s")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
