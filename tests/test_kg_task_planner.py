import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from kg_task_planner import (
    SWATQAPredictor,
    _compute_metric_bundle,
    load_qa_dataset,
    normalize_param_code,
)
from swat_qa.evaluation import evaluate_dataset
from swat_qa.schema import PredictionResult, RetrievalResult, SWATQASample, TuplePath
from swat_qa.text import parse_llm_json


class DatasetParsingTests(unittest.TestCase):
    def test_load_qa_dataset_repairs_nested_ground_truth_shape(self) -> None:
        payload = [
            {
                "query_id": "Q_X",
                "nl_query": "test",
                "difficulty": "Easy",
                "ground_truth_paths": [
                    {".mgt": {"parameter": "IPEST"}},
                    {"file": "OUTPUT.RCH", "parameter": "TOTNkg"},
                ],
            }
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "dataset.json"
            dataset_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            samples = load_qa_dataset(dataset_path)

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].ground_truth_paths), 2)
        self.assertEqual(samples[0].ground_truth_paths[0].file, ".mgt")
        self.assertEqual(samples[0].ground_truth_paths[0].parameter, "IPEST")


class MetricTests(unittest.TestCase):
    def test_strict_tuple_metrics_follow_expected_counts(self) -> None:
        gold = {("OUTPUT.RCH", normalize_param_code("FLOW_OUT")), ("OUTPUT.SUB", normalize_param_code("SYLD"))}
        pred = {("OUTPUT.RCH", normalize_param_code("FLOW_OUT")), ("OUTPUT.RCH", normalize_param_code("TOTNkg"))}

        bundle = _compute_metric_bundle([(gold, pred)])

        self.assertAlmostEqual(bundle.precision, 0.5)
        self.assertAlmostEqual(bundle.recall, 0.5)
        self.assertAlmostEqual(bundle.f1, 0.5)
        self.assertAlmostEqual(bundle.file_hit_rate, 0.5)
        self.assertAlmostEqual(bundle.exact_match, 0.0)


class PredictorSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = SWATQAPredictor(kg_path=Path("swat_kg.json"))

    def test_llm_prediction_parses_known_tuple(self) -> None:
        content = json.dumps(
            {
                "query_intent": "查询子流域泥沙产出量",
                "predicted_paths": [
                    {"file": "OUTPUT.SUB", "parameter": "SYLD", "evidence": "泥沙产出量对应"}
                ],
            },
            ensure_ascii=False,
        )
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_: SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
                    )
                )
            )
        )
        result = self.predictor.predict(
            query="帮我查一下每个子流域的泥沙产出量是多少？",
            mode="llm",
            client=fake_client,
        )

        predicted = {(item.file, item.parameter) for item in result.predicted_paths}
        self.assertIn(("OUTPUT.SUB", "SYLD"), predicted)
        self.assertEqual(result.mode, "llm_rag")

    def test_llm_only_prediction_skips_retrieval_context(self) -> None:
        content = json.dumps(
            {
                "query_intent": "查询河道出流量",
                "predicted_paths": [
                    {"file": "OUTPUT.RCH", "parameter": "FLOW_OUT", "evidence": "出流量"}
                ],
            },
            ensure_ascii=False,
        )
        captured_messages = {}

        def _create(**kwargs):
            captured_messages["messages"] = kwargs["messages"]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=_create)
            )
        )
        result = self.predictor.predict(
            query="我想看河道出流量",
            mode="llm",
            knowledge_mode="llm_only",
            client=fake_client,
        )

        predicted = {(item.file, item.parameter) for item in result.predicted_paths}
        self.assertIn(("OUTPUT.RCH", "FLOW_OUT"), predicted)
        self.assertEqual(result.mode, "llm_llm_only")
        self.assertEqual(result.retrieval.file_scores, [])
        self.assertEqual(result.retrieval.candidates, [])
        self.assertIn("不要使用任何外部候选实体或知识库", captured_messages["messages"][1]["content"])


class LLMJsonParsingTests(unittest.TestCase):
    def test_parse_llm_json_extracts_object_from_wrapped_text(self) -> None:
        payload = parse_llm_json(
            "下面是结果：\n```json\n"
            '{"query_intent":"查询泥沙","predicted_paths":[{"file":"OUTPUT.SUB","parameter":"SYLD"}]}\n'
            "```"
        )

        self.assertEqual(payload["query_intent"], "查询泥沙")
        self.assertEqual(payload["predicted_paths"][0]["file"], "OUTPUT.SUB")

    def test_parse_llm_json_supports_message_part_list(self) -> None:
        payload = parse_llm_json(
            [
                {"type": "text", "text": "说明文字"},
                {"type": "output_text", "text": '{"predicted_paths":[{"file":"OUTPUT.RCH","parameter":"FLOW_OUT"}]}'},
            ]
        )

        self.assertEqual(payload["predicted_paths"][0]["parameter"], "FLOW_OUT")


class ParallelEvaluationTests(unittest.TestCase):
    def test_parallel_evaluation_preserves_sample_order(self) -> None:
        class FakeViews:
            def canonicalize_tuple(self, file_name: str, parameter: str) -> TuplePath:
                return TuplePath(file=file_name, parameter=parameter)

            def tuple_exists(self, path: TuplePath) -> bool:
                return True

        class FakePredictor:
            def __init__(self) -> None:
                self.views = FakeViews()

            def predict(self, **kwargs) -> PredictionResult:
                if kwargs["query"] == "slow":
                    time.sleep(0.05)
                return PredictionResult(
                    query=kwargs["query"],
                    mode=f"llm_{kwargs.get('knowledge_mode', 'rag')}",
                    predicted_paths=[TuplePath(file="OUTPUT.SUB", parameter="SYLD")],
                    retrieval=RetrievalResult(file_scores=[], candidates=[]),
                    query_intent="x",
                )

        samples = [
            SWATQASample("Q1", "slow", "Easy", [TuplePath("OUTPUT.SUB", "SYLD")]),
            SWATQASample("Q2", "fast", "Easy", [TuplePath("OUTPUT.SUB", "SYLD")]),
        ]
        report, rows = evaluate_dataset(
            predictor=FakePredictor(),
            samples=samples,
            mode="llm",
            client=SimpleNamespace(),
            parallel_workers=2,
            show_progress=False,
        )

        self.assertEqual([row["query_id"] for row in rows], ["Q1", "Q2"])
        self.assertAlmostEqual(report.all_metrics.exact_match, 1.0)
        self.assertEqual(rows[0]["knowledge_mode"], "rag")

    def test_parallel_evaluation_records_failures_without_crashing(self) -> None:
        class FakeViews:
            def canonicalize_tuple(self, file_name: str, parameter: str) -> TuplePath:
                return TuplePath(file=file_name, parameter=parameter)

            def tuple_exists(self, path: TuplePath) -> bool:
                return True

        class FakePredictor:
            def __init__(self) -> None:
                self.views = FakeViews()

            def predict(self, **kwargs) -> PredictionResult:
                if kwargs["query"] == "bad":
                    raise RuntimeError("malformed llm output")
                return PredictionResult(
                    query=kwargs["query"],
                    mode=f"llm_{kwargs.get('knowledge_mode', 'rag')}",
                    predicted_paths=[TuplePath(file="OUTPUT.SUB", parameter="SYLD")],
                    retrieval=RetrievalResult(file_scores=[], candidates=[]),
                    query_intent="x",
                )

        samples = [
            SWATQASample("Q1", "bad", "Easy", [TuplePath("OUTPUT.SUB", "SYLD")]),
            SWATQASample("Q2", "good", "Easy", [TuplePath("OUTPUT.SUB", "SYLD")]),
        ]
        report, rows = evaluate_dataset(
            predictor=FakePredictor(),
            samples=samples,
            mode="llm",
            client=SimpleNamespace(),
            parallel_workers=2,
            show_progress=False,
        )

        self.assertEqual([row["query_id"] for row in rows], ["Q1", "Q2"])
        self.assertEqual(rows[0]["mode"], "error")
        self.assertEqual(rows[0]["predicted_paths"], [])
        self.assertIn("malformed llm output", rows[0]["error"] or "")
        self.assertAlmostEqual(report.all_metrics.recall, 0.5)

    def test_parallel_evaluation_passes_llm_only_knowledge_mode(self) -> None:
        class FakeViews:
            def canonicalize_tuple(self, file_name: str, parameter: str) -> TuplePath:
                return TuplePath(file=file_name, parameter=parameter)

            def tuple_exists(self, path: TuplePath) -> bool:
                return True

        class FakePredictor:
            def __init__(self) -> None:
                self.views = FakeViews()
                self.seen_knowledge_modes = []

            def predict(self, **kwargs) -> PredictionResult:
                self.seen_knowledge_modes.append(kwargs.get("knowledge_mode"))
                return PredictionResult(
                    query=kwargs["query"],
                    mode=f"llm_{kwargs.get('knowledge_mode', 'rag')}",
                    predicted_paths=[TuplePath(file="OUTPUT.RCH", parameter="FLOW_OUT")],
                    retrieval=RetrievalResult(file_scores=[], candidates=[]),
                    query_intent="x",
                )

        predictor = FakePredictor()
        samples = [
            SWATQASample("Q1", "show flow", "Easy", [TuplePath("OUTPUT.RCH", "FLOW_OUT")]),
        ]
        report, rows = evaluate_dataset(
            predictor=predictor,
            samples=samples,
            mode="llm",
            knowledge_mode="llm_only",
            client=SimpleNamespace(),
            parallel_workers=1,
            show_progress=False,
        )

        self.assertEqual(predictor.seen_knowledge_modes, ["llm_only"])
        self.assertEqual(rows[0]["knowledge_mode"], "llm_only")
        self.assertEqual(rows[0]["mode"], "llm_llm_only")
        self.assertAlmostEqual(report.all_metrics.exact_match, 1.0)


if __name__ == "__main__":
    unittest.main()
