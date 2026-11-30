"""ChromaDB-backed RAG store for corporate Finance policy documents."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from .schemas import PolicyChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_POLICY_ID_RE = re.compile(r"\((FIN-POL-\d+)\)")


class LocalHashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Lightweight local embedding function (384-d signed token/bigram hashing, zero network downloads)."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "local_hash_384"

    def get_config(self) -> dict[str, int]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict[str, int]) -> LocalHashEmbeddingFunction:
        return LocalHashEmbeddingFunction(dim=int(config.get("dim", 384)))

    def __call__(self, input: Documents) -> Embeddings:
        vectors: Embeddings = []
        for text in input:
            vec = [0.0] * self.dim
            tokens = _TOKEN_RE.findall(text.lower())
            features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                idx = val % self.dim
                sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


def chunk_policy_document(path: Path) -> list[PolicyChunk]:
    """Split a markdown/text policy document into section-level chunks with metadata."""
    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return []
    match = _POLICY_ID_RE.search(raw)
    policy_id = match.group(1) if match else path.stem.upper()

    sections = re.split(r"\n(?=##\s+)", raw)
    chunks: list[PolicyChunk] = []
    for idx, block in enumerate(sections):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        heading = lines[0].lstrip("#").strip() if lines else f"Part {idx + 1}"
        # Skip title-only header block if there are subsequent sections
        if len(sections) > 1 and idx == 0 and len(lines) <= 2:
            continue
        chunk_id = f"{policy_id}::sec{idx}"
        chunks.append(
            PolicyChunk(
                chunk_id=chunk_id,
                policy_id=policy_id,
                source_file=path.name,
                section=heading,
                text=block,
            )
        )
    return chunks


class PolicyRAGStore:
    """Persistent ChromaDB vector store for indexing and retrieving Finance policies."""

    COLLECTION_NAME = "finance_policies"

    def __init__(
        self,
        persist_dir: Path,
        embedding_backend: str = "local_hash",
        ephemeral: bool = False,
    ):
        self.persist_dir = persist_dir
        self.embedding_backend = embedding_backend
        if ephemeral:
            self._client = chromadb.Client()
        else:
            persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir))

        self._ef = self._build_embedding_function(embedding_backend)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _build_embedding_function(backend: str):
        if backend == "onnx":
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            return DefaultEmbeddingFunction()
        return LocalHashEmbeddingFunction(dim=384)

    def count(self) -> int:
        return self._collection.count()

    def index_directory(self, policies_dir: Path, reset: bool = False) -> int:
        if reset:
            self._client.delete_collection(self.COLLECTION_NAME)
            self._collection = self._client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                embedding_function=self._ef,
                metadata={"hnsw:space": "cosine"},
            )

        all_chunks: list[PolicyChunk] = []
        for path in sorted(policies_dir.glob("*")):
            if path.suffix.lower() in {".md", ".txt"}:
                all_chunks.extend(chunk_policy_document(path))

        if not all_chunks:
            return 0

        self._collection.upsert(
            ids=[c.chunk_id for c in all_chunks],
            documents=[c.text for c in all_chunks],
            metadatas=[
                {"policy_id": c.policy_id, "source_file": c.source_file, "section": c.section}
                for c in all_chunks
            ],
        )
        return len(all_chunks)

    def search(self, query: str, top_k: int = 4) -> list[PolicyChunk]:
        if not query.strip() or self.count() == 0:
            return []
        k = min(top_k, self.count())
        res = self._collection.query(query_texts=[query], n_results=k)
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        hits: list[PolicyChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            hits.append(
                PolicyChunk(
                    chunk_id=cid,
                    policy_id=str(meta.get("policy_id", "POLICY")),
                    source_file=str(meta.get("source_file", "")),
                    section=str(meta.get("section", "")),
                    text=doc,
                    distance=round(float(dist), 4),
                )
            )
        return hits
