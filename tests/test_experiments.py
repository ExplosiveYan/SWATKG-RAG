import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rag.schema import ChunkRecord, ChunkSearchHit
from swat_qa.client import (
    build_chat_completion_extra_body,
    create_chat_client,
    resolve_default_model,
)
from swat_qa.experiments import (
    classify_prediction_rows,
    compute_kg_recall_cost_rows,
    compute_rag_recall_cost_rows,
)
from swat_qa.retrieval import SWATQAPredictor
from swat_qa.schema import (
    CandidatePath,
    PredictionResult,
    RetrievalResult,
    SWATQASample,
    TuplePath,
)


class DeepSeekClientTests(unittest.TestCase):
    def test_deepseek_defaults_to_v4_flash(self) -> None:
        self.assertEqual(resolve_default_model("deepseek", None), "deepseek-v4-flash")
        self.assertEqual(resolve_default_model("glm", None), "glm-5")
        self.assertEqual(resolve_default_model("deepseek", "custom-model"), "custom-model")

    def test_deepseek_client_uses_deepseek_env_and_base_url(self) -> None:
        captured = {}

        def fake_openai(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace()

        env = {"DEEPSEEK_API_KEY": "sk-test", "DEEPSEEK_BASE_URL": "https://example.deepseek"}
        with patch.dict(os.environ, env, clear=True), patch("swat_qa.client.OpenAI", side_effect=fake_openai):
            create_chat_client("deepseek", api_key=None, base_url=None)

        self.assertEqual(captured["api_key"], "sk-test")
        self.assertEqual(captured["base_url"], "https://example.deepseek")

    def test_deepseek_extra_body_only_for_deepseek_provider(self) -> None:
        self.assertEqual(
            build_chat_completion_extra_body("deepseek", "disabled"),
            {"thinking": {"type": "disabled"}},
        )
        self.assertIsNone(build_chat_completion_extra_body("glm", "disabled"))


class RecallCostTests(unittest.TestCase):
    def test_kg_recall_cost_uses_candidate_context(self) -> None:
        sample = SWATQASample(
            query_id="Q1",
            nl_query="查河道出流量",
            difficulty="Easy",
            ground_truth_paths=[TuplePath("OUTPUT.RCH", "FLOW_OUT")],
        )
        retrieval = RetrievalResult(
            file_scores=[("OUTPUT.RCH", 1.0)],
            candidates=[
                CandidatePath(
                    file="OUTPUT.RCH",
                    parameter="FLOW_OUT",
                    score=1.0,
                    full_name="出流量",
                    description="河道出流量",
                )
            ],
        )

        outer = self

        class FakePredictor:
            def retrieve(self, query: str, top_k_files: int, top_k_params_per_file: int):
                return retrieval

            def _build_llm_context(self, returned_retrieval):
                outer.assertIs(returned_retrieval, retrieval)
                return "候选上下文"

            @property
            def views(self):
                return SimpleNamespace(
                    canonicalize_tuple=lambda file_name, parameter: TuplePath(file_name, parameter)
                )

        rows = compute_kg_recall_cost_rows(
            predictor=FakePredictor(),
            samples=[sample],
            file_k_values=[1],
            param_k_values=[1],
            retrieval_strategy="hierarchical",
        )

        self.assertEqual(rows[0]["method"], "Hierarchical KG-RAG")
        self.assertAlmostEqual(rows[0]["candidate_recall"], 1.0)
        self.assertEqual(rows[0]["context_char_count"], len("候选上下文"))
        self.assertEqual(rows[0]["candidate_count"], 1)

    def test_rag_recall_cost_uses_retrieved_chunk_context(self) -> None:
        sample = SimpleNamespace(
            query_id="Q1",
            nl_query="如何设置 IYR？",
            difficulty="Easy",
            ground_truth_paths=[{"file": "file.cio", "parameter": "IYR"}],
        )
        hit = ChunkSearchHit(
            chunk=ChunkRecord(
                chunk_id="chunk-0001",
                source="manual.md",
                heading_path="第一章",
                text="file.cio 中的 IYR 用于设置模拟年份。",
                start_line=1,
                end_line=2,
                char_count=24,
            ),
            score=0.9,
        )

        class FakeRetriever:
            def retrieve(self, query: str, top_k: int):
                return [hit]

        rows = compute_rag_recall_cost_rows(
            retriever=FakeRetriever(),
            samples=[sample],
            top_k_values=[1],
        )

        self.assertEqual(rows[0]["method"], "Text RAG")
        self.assertAlmostEqual(rows[0]["candidate_recall"], 1.0)
        self.assertGreater(rows[0]["context_char_count"], 0)
        self.assertEqual(rows[0]["candidate_count"], 1)


class HallucinationTypeTests(unittest.TestCase):
    def test_classifies_mutually_exclusive_hallucination_types(self) -> None:
        rows = [
            {
                "query_id": "Q1",
                "predicted_paths": [
                    {"file": "MISSING.DAT", "parameter": "X"},
                    {"file": "OUTPUT.RCH", "parameter": "MISSING"},
                    {"file": "OUTPUT.RCH", "parameter": "SURQ"},
                    {"file": "OUTPUT.SUB", "parameter": "SYLD"},
                ],
                "retrieval_context": {
                    "candidates": [{"file": "OUTPUT.RCH", "parameter": "FLOW_OUT"}]
                },
            }
        ]
        views = SimpleNamespace(
            files={"OUTPUT.RCH": object(), "OUTPUT.SUB": object()},
            parameters={
                ("OUTPUT.RCH", "FLOW_OUT"): object(),
                ("OUTPUT.SUB", "SURQ"): object(),
                ("OUTPUT.SUB", "SYLD"): object(),
            },
            canonicalize_file=lambda file_name: file_name.upper(),
        )

        result_rows = classify_prediction_rows("method", rows, views)
        counts = {row["error_type"]: row["count"] for row in result_rows}

        self.assertEqual(counts["nonexistent_file"], 1)
        self.assertEqual(counts["nonexistent_parameter"], 1)
        self.assertEqual(counts["wrong_file_parameter_owner"], 1)
        self.assertEqual(counts["candidate_outside_output"], 1)


class FlatRetrievalTests(unittest.TestCase):
    def test_flat_retrieval_can_return_parameter_when_file_rank_is_unrelated(self) -> None:
        kg_payload = {
            "graph": {
                "entities": [
                    {
                        "id": "file:OUTPUT.RCH",
                        "type": "File",
                        "attributes": {"name": "OUTPUT.RCH", "alias": [], "description": "河道输出"},
                    },
                    {
                        "id": "file:OUTPUT.SUB",
                        "type": "File",
                        "attributes": {"name": "OUTPUT.SUB", "alias": [], "description": "子流域输出"},
                    },
                    {
                        "id": "param:OUTPUT.RCH:FLOW_OUT",
                        "type": "Parameter",
                        "attributes": {
                            "parent_file": "OUTPUT.RCH",
                            "code": "FLOW_OUT",
                            "full_name": "出流量",
                            "description": "出流量",
                        },
                    },
                    {
                        "id": "param:OUTPUT.SUB:SYLD",
                        "type": "Parameter",
                        "attributes": {
                            "parent_file": "OUTPUT.SUB",
                            "code": "SYLD",
                            "full_name": "泥沙产量",
                            "description": "泥沙产量",
                        },
                    },
                ],
                "relationships": [
                    {
                        "type": "FILE_HAS_PARAMETER",
                        "source": "file:OUTPUT.RCH",
                        "target": "param:OUTPUT.RCH:FLOW_OUT",
                        "attributes": {},
                    },
                    {
                        "type": "FILE_HAS_PARAMETER",
                        "source": "file:OUTPUT.SUB",
                        "target": "param:OUTPUT.SUB:SYLD",
                        "attributes": {},
                    },
                ],
            }
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            kg_path = Path(tmp_dir) / "kg.json"
            kg_path.write_text(json.dumps(kg_payload, ensure_ascii=False), encoding="utf-8")
            predictor = SWATQAPredictor(
                kg_path=kg_path,
                retrieval_backend="sparse",
                retrieval_strategy="flat",
            )

        retrieval = predictor.retrieve("我想查看泥沙产量 SYLD", top_k_files=1, top_k_params_per_file=1)

        self.assertEqual(len(retrieval.candidates), 1)
        self.assertEqual(retrieval.candidates[0].file, "OUTPUT.SUB")
        self.assertEqual(retrieval.candidates[0].parameter, "SYLD")

    def test_prediction_result_serializes_retrieval_context(self) -> None:
        result = PredictionResult(
            query="q",
            mode="llm_rag",
            predicted_paths=[TuplePath("OUTPUT.SUB", "SYLD")],
            retrieval=RetrievalResult(file_scores=[], candidates=[]),
            query_intent="intent",
            retrieval_context={"context_char_count": 12, "candidates": []},
        )

        self.assertEqual(result.as_dict()["retrieval_context"]["context_char_count"], 12)


if __name__ == "__main__":
    unittest.main()
