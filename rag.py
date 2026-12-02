"""RAG store (FR1): split the documents into chunks, index them in Chroma, retrieve the top-k.

Embeddings: Chroma's default model (all-MiniLM-L6-v2, runs on the CPU through ONNX).
It is downloaded once, the first time the index is built, and cached afterwards.
Fallback if that download fails: set RAG_EMBEDDER=ollama (needs: ollama pull nomic-embed-text).
Telemetry is switched off so that nothing is sent anywhere (NFR1).

Usage:
    python rag.py "how long do I have to return an item?"
    python rag.py --rebuild "warranty on the stove"
"""
import argparse
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
import ollama
from chromadb import EmbeddingFunction
from chromadb.config import Settings

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "data" / "documents"
DB_DIR = ROOT / "chroma_db"
COLLECTION = "nordlake_docs"
MAX_CHARS = 1200      # about 300 tokens per chunk
DEFAULT_K = 3


@dataclass
class Chunk:
    text: str
    source: str        # file name of the document
    chunk_id: str      # e.g. "returns_policy.md::0"
    distance: float = 0.0


def split_document(text: str, max_chars: int = MAX_CHARS) -> list:
    """Split on blank lines and pack paragraphs together until a chunk is full."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], ""
    for p in paragraphs:
        if current and len(current) + len(p) + 2 > max_chars:
            chunks.append(current)
            current = p
        else:
            current = current + "\n\n" + p if current else p
    if current:
        chunks.append(current)
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list:
    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for i, piece in enumerate(split_document(text)):
            chunks.append(Chunk(text=piece, source=path.name, chunk_id="%s::%d" % (path.name, i)))
    return chunks


def docs_hash(chunks: list) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.chunk_id.encode("utf-8"))
        h.update(c.text.encode("utf-8"))
    return h.hexdigest()[:16]


class OllamaEmbedding(EmbeddingFunction):
    """Fallback embedder: the nomic-embed-text model served by Ollama."""

    def __init__(self, model: str = "nomic-embed-text"):
        self.model = model

    def __call__(self, input):
        return ollama.embed(model=self.model, input=list(input), keep_alive="30m")["embeddings"]

    @staticmethod
    def name():
        return "ollama-embed"

    def get_config(self):
        return {"model": self.model}

    @staticmethod
    def build_from_config(config):
        return OllamaEmbedding(**config)


class Retriever:
    def __init__(self, k: int = DEFAULT_K, db_dir: Path = DB_DIR, docs_dir: Path = DOCS_DIR,
                 embedding_function=None, rebuild: bool = False):
        self.k = k
        self.client = chromadb.PersistentClient(path=str(db_dir), settings=Settings(anonymized_telemetry=False))
        if embedding_function is None and os.environ.get("RAG_EMBEDDER", "").lower() == "ollama":
            embedding_function = OllamaEmbedding()
        self._ef = embedding_function
        tag = embedding_function.name() if embedding_function is not None else "default"
        self.collection_name = "%s_%s" % (COLLECTION, re.sub(r"[^a-zA-Z0-9]", "_", tag))
        chunks = load_chunks(docs_dir)
        self.n_chunks = len(chunks)
        wanted = docs_hash(chunks)

        self.col = self._get_collection(wanted)
        # (re)build when asked, when empty, or when the documents changed since the last build
        if rebuild or self.col.count() == 0 or (self.col.metadata or {}).get("docs_hash") != wanted:
            try:
                self.client.delete_collection(self.collection_name)
            except Exception:
                pass
            self.col = self._get_collection(wanted)
            self.col.add(ids=[c.chunk_id for c in chunks],
                         documents=[c.text for c in chunks],
                         metadatas=[{"source": c.source} for c in chunks])

    def _get_collection(self, wanted_hash: str):
        kwargs = {"embedding_function": self._ef} if self._ef is not None else {}
        return self.client.get_or_create_collection(self.collection_name, metadata={"docs_hash": wanted_hash}, **kwargs)

    def retrieve(self, query: str) -> list:
        res = self.col.query(query_texts=[query], n_results=self.k)
        out = []
        for cid, text, meta, dist in zip(res["ids"][0], res["documents"][0],
                                         res["metadatas"][0], res["distances"][0]):
            out.append(Chunk(text=text, source=meta["source"], chunk_id=cid, distance=float(dist)))
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Query the RAG store")
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    r = Retriever(k=args.k, rebuild=args.rebuild)
    print("indexed chunks:", r.n_chunks)
    for ch in r.retrieve(args.query):
        print("\n--- %s  (distance %.3f)" % (ch.chunk_id, ch.distance))
        print(ch.text[:300])
