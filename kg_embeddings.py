"""
Pre-compute SWAT knowledge graph entity embeddings using Qwen3-Embedding-0.6B.

This script:
  - Loads `output/swat_kg.json`
  - Extracts all File 和 Parameter 实体
  - 为每个实体构造 JSON 文本并用 Qwen3-Embedding-0.6B 生成向量
  - 将结果保存到 `output/kg_index/` 目录，供检索阶段复用

用法（建议在 KGC_env 环境中运行，CPU 推理）::

    conda activate KGC_env
    python kg_embeddings.py
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

LOGGER = logging.getLogger(__name__)


DEFAULT_KG_PATH = Path("output/swat_kg.json")
DEFAULT_MODEL_PATH = Path("Qwen3-Embedding-0.6B")
DEFAULT_INDEX_DIR = Path("output/kg_index")


@dataclass
class EntityEmbeddingIndex:
    """
    Simple container for an embedding index.

    - ids: list of entity IDs (e.g., "file:OUTPUT.RCH", "param:OUTPUT.RCH:FLOW_OUT")
    - embeddings: numpy array of shape [N, D]
    """

    ids: List[str]
    embeddings: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            ids=np.array(self.ids, dtype=object),
            embeddings=self.embeddings.astype(np.float32),
        )

    @classmethod
    def load(cls, path: Path) -> "EntityEmbeddingIndex":
        data = np.load(path, allow_pickle=True)
        ids_arr = data["ids"]
        embeddings = data["embeddings"]
        ids: List[str] = [str(x) for x in ids_arr.tolist()]
        return cls(ids=ids, embeddings=embeddings)


def _load_kg(kg_path: Path) -> Dict[str, Any]:
    if not kg_path.exists():
        raise FileNotFoundError(f"Knowledge graph file not found: {kg_path}")
    with kg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _entity_to_text(entity: Dict[str, Any]) -> str:
    """
    Convert a single entity dict to a text representation for embedding.

    这里直接对实体的完整 JSON 进行编码，保留所有字段信息。
    """
    return json.dumps(entity, ensure_ascii=False, sort_keys=True)


def _encode_entities(
    entities: Sequence[Dict[str, Any]],
    model_path: Path,
    batch_size: int = 64,
    device: str = "cpu",
) -> EntityEmbeddingIndex:
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "sentence-transformers is required to compute embeddings. "
            "Please install it in the KGC_env environment."
        ) from exc

    LOGGER.info("Loading embedding model from %s", model_path)
    model = SentenceTransformer(str(model_path), device=device)

    texts = [_entity_to_text(e) for e in entities]
    ids = [str(e.get("id")) for e in entities]

    LOGGER.info("Encoding %d entities (batch_size=%d, device=%s)", len(texts), batch_size, device)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return EntityEmbeddingIndex(ids=ids, embeddings=embeddings)


def build_kg_embeddings(
    kg_path: Path = DEFAULT_KG_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    index_dir: Path = DEFAULT_INDEX_DIR,
    device: str = "cpu",
) -> None:
    """
    主入口：为 File / Parameter 实体构建嵌入并保存到磁盘。
    """
    kg = _load_kg(kg_path)
    entities: List[Dict[str, Any]] = kg.get("graph", {}).get("entities", [])

    file_entities = [e for e in entities if e.get("type") == "File"]
    param_entities = [e for e in entities if e.get("type") == "Parameter"]

    LOGGER.info("Loaded %d entities from %s", len(entities), kg_path)
    LOGGER.info("  Files: %d", len(file_entities))
    LOGGER.info("  Parameters: %d", len(param_entities))

    index_dir.mkdir(parents=True, exist_ok=True)

    # Files
    file_index = _encode_entities(file_entities, model_path=model_path, device=device)
    file_index_path = index_dir / "file_embeddings.npz"
    file_index.save(file_index_path)
    LOGGER.info("Saved file embeddings to %s", file_index_path)

    # Parameters
    param_index = _encode_entities(param_entities, model_path=model_path, device=device)
    param_index_path = index_dir / "parameter_embeddings.npz"
    param_index.save(param_index_path)
    LOGGER.info("Saved parameter embeddings to %s", param_index_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    build_kg_embeddings()


if __name__ == "__main__":
    main()

