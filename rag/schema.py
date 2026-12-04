from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    source: str
    heading_path: str
    text: str
    start_line: int
    end_line: int
    char_count: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "heading_path": self.heading_path,
            "text": self.text,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "char_count": self.char_count,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ChunkRecord":
        return cls(
            chunk_id=str(payload["chunk_id"]),
            source=str(payload["source"]),
            heading_path=str(payload["heading_path"]),
            text=str(payload["text"]),
            start_line=int(payload["start_line"]),
            end_line=int(payload["end_line"]),
            char_count=int(payload["char_count"]),
        )


@dataclass(frozen=True)
class ChunkSearchHit:
    chunk: ChunkRecord
    score: float

    def as_dict(self) -> Dict[str, Any]:
        payload = self.chunk.as_dict()
        payload["score"] = round(self.score, 6)
        return payload


@dataclass
class ChunkEmbeddingIndex:
    chunks: List[ChunkRecord]
    embeddings: np.ndarray
    manifest: Dict[str, Any]

    @property
    def ids(self) -> List[str]:
        return [chunk.chunk_id for chunk in self.chunks]
