from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import DEFAULT_DEVICE, DEFAULT_EMBED_MODEL_PATH, DEFAULT_INDEX_DIR
from .indexing import ChunkEmbeddingIndex, SentenceTransformerEmbedder, load_chunk_index
from .schema import ChunkSearchHit


class RAGRetriever:
    def __init__(
        self,
        index_dir: Path = DEFAULT_INDEX_DIR,
        model_path: Optional[Path] = None,
        device: str = DEFAULT_DEVICE,
        index: Optional[ChunkEmbeddingIndex] = None,
        embedder: Optional[SentenceTransformerEmbedder] = None,
    ) -> None:
        self.index = index or load_chunk_index(index_dir)
        manifest_model_path = self.index.manifest.get("model_path")
        effective_model_path = model_path or (Path(manifest_model_path) if manifest_model_path else DEFAULT_EMBED_MODEL_PATH)
        self.embedder = embedder or SentenceTransformerEmbedder(model_path=effective_model_path, device=device)

    def retrieve(self, query: str, top_k: int = 5) -> List[ChunkSearchHit]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        query_vector = self.embedder.encode([query], batch_size=1)
        if query_vector.size == 0:
            return []
        scores = self.index.embeddings @ query_vector[0]
        top_k = min(top_k, len(self.index.chunks))
        top_indices = np.argpartition(-scores, top_k - 1)[:top_k]
        top_indices = top_indices[np.argsort(-scores[top_indices])]
        return [
            ChunkSearchHit(chunk=self.index.chunks[int(idx)], score=float(scores[int(idx)]))
            for idx in top_indices
        ]
