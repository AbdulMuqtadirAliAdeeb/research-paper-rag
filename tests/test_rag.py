"""Fast checks of the pipeline's own logic. No Ollama or PDFs needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import rag  # noqa: E402
from evaluate import score_answer  # noqa: E402


def test_paper_title_comes_from_file_name():
    name = "A-Fix--amp--Relax-matheuristic-for-the-Crew-Sch_2018_Transportation-Research.pdf"
    assert rag.paper_title(name) == "A Fix & Relax matheuristic for the Crew Sch"
    assert rag.paper_title("IRJET-V10I871.pdf") == "IRJET V10I871"


def test_references_and_tiny_sections_are_dropped():
    body = "The bus carried 135 passengers on the route. " * 10
    nodes = rag.chunk_sections("x.pdf", [("/", "## References\n" + body), ("/", "## Results"), ("/", body)])
    assert nodes and all("135 passengers" in n.text and "References" not in n.text for n in nodes)


def test_long_sections_are_split_and_keep_metadata():
    nodes = rag.chunk_sections("x.pdf", [("/Results/", "Speed fell by 3.5 km/h here. " * 1000)])
    assert len(nodes) > 5
    assert max(len(n.text) for n in nodes) < 4000
    assert all(n.metadata["file_name"] == "x.pdf" for n in nodes)


def test_sentence_split_loses_nothing():
    text = "Fell by 3.5 km/h. Then it rose!\n\n| a | b |\nLast line without a stop"
    parts = rag.split_sentences(text)
    assert "".join(parts) == text
    assert parts[0] == "Fell by 3.5 km/h. "


def test_bm25_ranks_the_exact_term_first_and_ignores_unknown_words():
    bm25 = rag.BM25(["buses in madrid", "emov fleet in madrid", "ships at sea"])
    assert bm25.top("emov madrid", 3) == [1, 0]
    assert bm25.top("zzz", 3) == []


def test_fusion_rewards_agreement():
    assert rag.fuse([["a", "b"], ["c", "b"]])[0][0] == "b"


def test_scoring():
    assert score_answer({"answer": [r"\b23\b", r"\b4\b"]}, "It has 23 stations and 4 depots.")
    assert not score_answer({"answer": [r"\b23\b", r"\b4\b"]}, "It has 23 stations.")
    assert score_answer({"answer": None}, rag.REFUSAL)
    assert not score_answer({"answer": None}, "The answer is 42.")
