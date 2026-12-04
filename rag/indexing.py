from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .chunking import chunk_markdown_document
from .config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_OVERLAP_CHARS,
    DEFAULT_DEVICE,
    DEFAULT_DOCUMENT_PATH,
    DEFAULT_EMBED_MODEL_PATH,
    DEFAULT_INDEX_DIR,
)
from .schema import ChunkEmbeddingIndex, ChunkRecord

LOGGER = logging.getLogger(__name__)


class SentenceTransformerEmbedder:
    def __init__(self, model_path: Path = DEFAULT_EMBED_MODEL_PATH, device: str = DEFAULT_DEVICE) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "sentence-transformers is required for RAG embedding. Please install it in KGC_env."
            ) from exc

        self.model_path = Path(model_path)
        self.device = device
        LOGGER.info("Loading sentence-transformers model from %s", self.model_path)
        self._model = SentenceTransformer(str(self.model_path), device=device)

    def encode(self, texts: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)


def _load_markdown(document_path: Path) -> str:
    if not document_path.exists():
        raise FileNotFoundError(f"Document not found: {document_path}")
    return document_path.read_text(encoding="utf-8")


def _save_index(index: ChunkEmbeddingIndex, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "chunks.jsonl"
    vector_path = output_dir / "chunk_embeddings.npz"
    manifest_path = output_dir / "manifest.json"

    with metadata_path.open("w", encoding="utf-8") as handle:
        for chunk in index.chunks:
            handle.write(json.dumps(chunk.as_dict(), ensure_ascii=False) + "\n")

    np.savez_compressed(
        vector_path,
        ids=np.array(index.ids, dtype=object),
        embeddings=index.embeddings.astype(np.float32),
    )
    manifest_path.write_text(json.dumps(index.manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Saved RAG index to %s", output_dir)


def load_chunk_index(index_dir: Path = DEFAULT_INDEX_DIR) -> ChunkEmbeddingIndex:
    metadata_path = index_dir / "chunks.jsonl"
    vector_path = index_dir / "chunk_embeddings.npz"
    manifest_path = index_dir / "manifest.json"

    if not metadata_path.exists() or not vector_path.exists():
        raise FileNotFoundError(f"RAG index files not found under {index_dir}")

    chunks: List[ChunkRecord] = []
    with metadata_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                chunks.append(ChunkRecord.from_dict(json.loads(line)))

    data = np.load(vector_path, allow_pickle=True)
    ids = [str(item) for item in data["ids"].tolist()]
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    chunk_map = {chunk.chunk_id: chunk for chunk in chunks}
    ordered_chunks = [chunk_map[chunk_id] for chunk_id in ids]
    manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    return ChunkEmbeddingIndex(chunks=ordered_chunks, embeddings=embeddings, manifest=manifest)


def build_rag_index(
    document_path: Path = DEFAULT_DOCUMENT_PATH,
    output_dir: Path = DEFAULT_INDEX_DIR,
    model_path: Path = DEFAULT_EMBED_MODEL_PATH,
    device: str = DEFAULT_DEVICE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
    embedder: Optional[SentenceTransformerEmbedder] = None,
) -> ChunkEmbeddingIndex:
    markdown_text = _load_markdown(document_path)
    chunks = chunk_markdown_document(
        markdown_text=markdown_text,
        source=str(document_path),
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    if not chunks:
        raise RuntimeError(f"No chunks were produced from {document_path}")

    active_embedder = embedder or SentenceTransformerEmbedder(model_path=model_path, device=device)
    embeddings = active_embedder.encode([chunk.text for chunk in chunks], batch_size=batch_size)
    if len(chunks) != embeddings.shape[0]:
        raise RuntimeError("Embedding row count does not match chunk count.")

    manifest = {
        "document_path": str(document_path),
        "model_path": str(model_path),
        "device": device,
        "batch_size": batch_size,
        "max_chars": max_chars,
        "overlap_chars": overlap_chars,
        "chunk_count": len(chunks),
        "embedding_dim": int(embeddings.shape[1]),
    }
    index = ChunkEmbeddingIndex(chunks=chunks, embeddings=embeddings, manifest=manifest)
    _save_index(index, output_dir)
    return index
