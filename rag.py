"""Shared RAG pipeline: parse PDFs, chunk, index, retrieve, chat. Everything runs locally."""
import html
import json
import math
import os
import re
from collections import Counter

# Docling pulls in PyTorch; its compiler needs a C++ toolchain on Windows.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import Document, NodeWithScore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
DATA_DIR = "data"
INDEX_DIR = "index"
MANIFEST = os.path.join(INDEX_DIR, "indexed_files.json")

CHUNK_TOKENS = 400
CHUNK_OVERLAP = 80
MIN_CHARS = 100
TOP_K = 6
CANDIDATES = 20
# Without this, LlamaIndex requests the model's full 131k window, which does not fit on a small GPU.
CONTEXT_WINDOW = 8192

REFUSAL = "I can't find that in the indexed papers."
SYSTEM_PROMPT = "You answer questions about a collection of research papers."
CONTEXT_PROMPT = (
    "Excerpts from the papers:\n"
    "---------------------\n{context_str}\n---------------------\n"
    "Answer the user's question using only these excerpts. Be brief, give exact figures, "
    "and name the paper you used. Check that the excerpt is about the same place, system and "
    "subject as the question. If the excerpts do not contain the answer, reply exactly: "
    f"{REFUSAL}"
)


def make_llm():
    return Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_URL,
        request_timeout=300.0,
        context_window=CONTEXT_WINDOW,
        temperature=0.0,
    )


def make_embed_model():
    # nomic-embed-text is trained with these task prefixes.
    return OllamaEmbedding(
        model_name=EMBED_MODEL,
        base_url=OLLAMA_URL,
        query_instruction="search_query:",
        text_instruction="search_document:",
    )


# --- Chunking ---
def clean(text: str) -> str:
    return re.sub(r"[ \t]+", " ", html.unescape(html.unescape(text))).strip()


def paper_title(file_name: str) -> str:
    stem = re.split(r"_\d{4}_", os.path.splitext(file_name)[0])[0]
    return re.sub(r"[-_]+", " ", stem.replace("-amp-", "&")).strip()


def is_noise(text: str) -> bool:
    """Reference lists and near-empty sections match many queries but answer none."""
    return len(text) < MIN_CHARS or re.match(r"#*\s*(references|bibliography)\b", text, re.I) is not None


def split_sentences(text: str) -> list[str]:
    # LlamaIndex's default uses NLTK, which refuses to import from a venv inside the project folder.
    return re.findall(r".+?(?:[.!?]\s+(?=[A-Z0-9\"'(])|\n+|$)", text, re.S)


def chunk_sections(file_name: str, sections: list[tuple[str, str]]):
    """Turn (header_path, text) sections of one paper into evenly sized, titled chunks."""
    docs = [
        Document(
            text=clean(text),
            metadata={"title": paper_title(file_name), "section": header, "file_name": file_name},
            excluded_embed_metadata_keys=["file_name", "section"],
            excluded_llm_metadata_keys=["file_name", "section"],
        )
        for header, text in sections
        if not is_noise(clean(text))
    ]
    splitter = SentenceSplitter(
        chunk_size=CHUNK_TOKENS, chunk_overlap=CHUNK_OVERLAP, chunking_tokenizer_fn=split_sentences
    )
    return splitter.get_nodes_from_documents(docs)


def parse_pdf(file_name: str):
    from llama_index.readers.docling import DoclingReader  # slow import, only needed for new PDFs

    docs = DoclingReader().load_data(os.path.join(DATA_DIR, file_name))
    sections = MarkdownNodeParser().get_nodes_from_documents(docs)
    return chunk_sections(
        file_name, [(s.metadata.get("header_path", "/"), s.get_content(metadata_mode="none")) for s in sections]
    )


# --- Index ---
def load_manifest() -> set[str]:
    if not os.path.exists(MANIFEST):
        return set()
    with open(MANIFEST, encoding="utf-8") as f:
        return set(json.load(f))


def save(index, files: set[str]) -> None:
    index.storage_context.persist(persist_dir=INDEX_DIR)
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(sorted(files), f, indent=2)


def load_index(embed_model=None):
    """Open the saved index and add any PDF in data/ that is not in it yet."""
    embed_model = embed_model or make_embed_model()
    done = load_manifest()
    if done:
        storage = StorageContext.from_defaults(persist_dir=INDEX_DIR)
        index = load_index_from_storage(storage, embed_model=embed_model)
    else:
        index = VectorStoreIndex([], embed_model=embed_model)
    os.makedirs(DATA_DIR, exist_ok=True)
    for name in sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")):
        if name not in done:
            print(f"Indexing {name}", flush=True)
            index.insert_nodes(parse_pdf(name))
            done.add(name)
            save(index, done)  # after every paper, so an interrupted run can resume
    return index


# --- Retrieval ---
def tokenize(text: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+", text.lower())


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(t)) for t in texts]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(1, len(texts))
        df = Counter(w for c in self.tf for w in c)
        self.idf = {w: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def top(self, query: str, k: int) -> list[int]:
        words = [w for w in set(tokenize(query)) if w in self.idf]
        scores = []
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            s = sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in words if w in tf)
            if s > 0:
                scores.append((s, i))
        return [i for _, i in sorted(scores, reverse=True)[:k]]


def fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion."""
    scores: Counter = Counter()
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] += 1 / (k + rank)
    return scores.most_common()


class HybridRetriever(BaseRetriever):
    """Combines embedding search (meaning) with BM25 (exact names and terms)."""

    def __init__(self, index, top_k: int = TOP_K, use_bm25: bool = True):
        self.vector = index.as_retriever(similarity_top_k=max(CANDIDATES, top_k))
        self.top_k = top_k
        self.nodes = dict(index.docstore.docs)
        self.ids = list(self.nodes)
        self.bm25 = BM25([self.nodes[i].get_content(metadata_mode="embed") for i in self.ids]) if use_bm25 else None
        super().__init__()

    def _retrieve(self, query_bundle):
        rankings = [[n.node.node_id for n in self.vector.retrieve(query_bundle)]]
        if self.bm25:
            rankings.append([self.ids[i] for i in self.bm25.top(query_bundle.query_str, max(CANDIDATES, self.top_k))])
        return [NodeWithScore(node=self.nodes[i], score=s) for i, s in fuse(rankings)[: self.top_k]]


def make_chat_engine(index, llm=None):
    return CondensePlusContextChatEngine.from_defaults(
        retriever=HybridRetriever(index),
        llm=llm or make_llm(),
        memory=ChatMemoryBuffer.from_defaults(token_limit=3000),
        system_prompt=SYSTEM_PROMPT,
        context_prompt=CONTEXT_PROMPT,
    )


def format_sources(nodes) -> list[str]:
    return [
        f"**[{i}]** {n.node.metadata['title']} (section: {n.node.metadata.get('section') or '/'}, "
        f"file: `{n.node.metadata['file_name']}`)"
        for i, n in enumerate(nodes, 1)
    ]
