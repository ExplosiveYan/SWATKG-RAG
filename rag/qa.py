from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:  # optional: only needed for vendor (OpenAI-compatible) endpoints
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment,misc]

from swat_qa.schema import TuplePath
from swat_qa.text import normalize_file_name, normalize_param_code, parse_llm_json, safe_text

from .config import RAG_QA_SYSTEM_PROMPT, RAG_TASK_SYSTEM_PROMPT
from .schema import ChunkSearchHit


@dataclass
class RAGAnswer:
    question: str
    answer: str
    retrieved_chunks: List[ChunkSearchHit]

    def as_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "retrieved_chunks": [hit.as_dict() for hit in self.retrieved_chunks],
        }


@dataclass
class RAGPathPrediction:
    question: str
    query_intent: str
    predicted_paths: List[TuplePath]
    retrieved_chunks: List[ChunkSearchHit]

    def as_dict(self) -> dict:
        return {
            "question": self.question,
            "query_intent": self.query_intent,
            "predicted_paths": [path.as_dict() for path in self.predicted_paths],
            "retrieved_chunks": [hit.as_dict() for hit in self.retrieved_chunks],
        }


def build_context_from_hits(hits: List[ChunkSearchHit]) -> str:
    blocks = []
    for hit in hits:
        chunk = hit.chunk
        blocks.append(
            "\n".join(
                [
                    f"[{chunk.chunk_id}] heading={chunk.heading_path}",
                    f"source={chunk.source}:{chunk.start_line}-{chunk.end_line}",
                    chunk.text,
                ]
            )
        )
    return "\n\n".join(blocks)


class RAGQAEngine:
    def __init__(
        self,
        retriever: Any,
        client: OpenAI,
        model: str,
        temperature: float = 0.0,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.retriever = retriever
        self.client = client
        self.model = model
        self.temperature = temperature
        self.extra_body = extra_body

    def _completion_kwargs(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": messages,
        }
        if self.extra_body is not None:
            kwargs["extra_body"] = self.extra_body
        return kwargs

    def answer(self, question: str, top_k: int = 5) -> RAGAnswer:
        hits = self.retriever.retrieve(question, top_k=top_k)
        context = build_context_from_hits(hits)
        response = self.client.chat.completions.create(
            **self._completion_kwargs(
                [
                {"role": "system", "content": RAG_QA_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"问题：{question}\n\n"
                        "以下是从 SWAT 输入输出手册中检索到的片段：\n"
                        f"{context}\n\n"
                        "请仅根据这些片段回答。"
                    ),
                },
                ]
            )
        )
        content = response.choices[0].message.content or ""
        return RAGAnswer(question=question, answer=str(content), retrieved_chunks=hits)

    def predict_paths(self, question: str, top_k: int = 5, max_tuples: int = 20) -> RAGPathPrediction:
        hits = self.retriever.retrieve(question, top_k=top_k)
        context = build_context_from_hits(hits)
        response = self.client.chat.completions.create(
            **self._completion_kwargs(
                [
                {"role": "system", "content": RAG_TASK_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"用户问题：{question}\n\n"
                        "以下是从 SWAT 输入输出手册中检索到的片段：\n"
                        f"{context}\n\n"
                        "请仅根据这些片段输出一个合法 JSON 对象。"
                    ),
                },
                ]
            )
        )
        payload = parse_llm_json(response.choices[0].message.content or "")
        predicted_paths: List[TuplePath] = []
        seen = set()
        for item in payload.get("predicted_paths", []) or []:
            file_name = normalize_file_name(safe_text(item.get("file")))
            parameter = safe_text(item.get("parameter"))
            if not file_name or not parameter:
                continue
            key = (file_name, normalize_param_code(parameter))
            if key in seen:
                continue
            seen.add(key)
            predicted_paths.append(TuplePath(file=file_name, parameter=parameter))

        return RAGPathPrediction(
            question=question,
            query_intent=safe_text(payload.get("query_intent")),
            predicted_paths=predicted_paths[:max_tuples],
            retrieved_chunks=hits,
        )
