import tempfile
import unittest
from pathlib import Path

import numpy as np

from rag.chunking import chunk_markdown_document
from rag.evaluation import compute_answer_metrics, evaluate_rag_dataset, evaluate_rag_task_dataset, score_retrieval_hits
from rag.indexing import load_chunk_index
from rag.qa import RAGQAEngine, build_context_from_hits
from rag.retriever import RAGRetriever
from rag.schema import ChunkEmbeddingIndex, ChunkRecord, ChunkSearchHit


class ChunkingTests(unittest.TestCase):
    def test_chunk_markdown_document_keeps_heading_context(self) -> None:
        markdown = "# 第一章\n\n这是第一段。" + ("\n\n第二段很长。" * 20) + "\n\n## 第二节\n\n这是第二节内容。"
        chunks = chunk_markdown_document(
            markdown_text=markdown,
            source="manual.md",
            max_chars=80,
            overlap_chars=10,
        )

        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(chunks[0].heading_path.startswith("第一章"))
        self.assertTrue(any("第二节" in chunk.heading_path for chunk in chunks))


class IndexRoundTripTests(unittest.TestCase):
    def test_chunk_index_roundtrip(self) -> None:
        chunk = ChunkRecord(
            chunk_id="chunk-0001",
            source="manual.md",
            heading_path="第一章",
            text="示例内容",
            start_line=1,
            end_line=3,
            char_count=4,
        )
        index = ChunkEmbeddingIndex(
            chunks=[chunk],
            embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
            manifest={"model_path": "/tmp/model", "chunk_count": 1},
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            index_dir = Path(tmp_dir)
            from rag.indexing import _save_index  # type: ignore

            _save_index(index, index_dir)
            loaded = load_chunk_index(index_dir)

        self.assertEqual(len(loaded.chunks), 1)
        self.assertEqual(loaded.chunks[0].chunk_id, "chunk-0001")
        self.assertEqual(loaded.embeddings.shape, (1, 2))


class RetrieverTests(unittest.TestCase):
    def test_retriever_returns_highest_similarity_chunk(self) -> None:
        class FakeEmbedder:
            def encode(self, texts, batch_size=32):
                return np.array([[1.0, 0.0]], dtype=np.float32)

        index = ChunkEmbeddingIndex(
            chunks=[
                ChunkRecord("chunk-0001", "manual.md", "第一章", "alpha", 1, 3, 5),
                ChunkRecord("chunk-0002", "manual.md", "第二章", "beta", 4, 6, 4),
            ],
            embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            manifest={"model_path": "/tmp/model"},
        )
        retriever = RAGRetriever(index=index, embedder=FakeEmbedder())
        hits = retriever.retrieve("alpha", top_k=1)

        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].chunk.chunk_id, "chunk-0001")


class QAContextTests(unittest.TestCase):
    def test_build_context_from_hits_includes_chunk_id(self) -> None:
        hit = ChunkSearchHit(
            chunk=ChunkRecord("chunk-0001", "manual.md", "第一章", "示例", 1, 2, 2),
            score=0.9,
        )
        context = build_context_from_hits([hit])

        self.assertIn("[chunk-0001]", context)
        self.assertIn("heading=第一章", context)

    def test_predict_paths_parses_json_output(self) -> None:
        class FakeRetriever:
            def retrieve(self, query: str, top_k: int = 5):
                return [
                    ChunkSearchHit(
                        chunk=ChunkRecord("chunk-0001", "manual.md", "第一章", "file.cio 中的 IYR 和 IDAF 控制模拟时间。", 1, 2, 23),
                        score=0.8,
                    )
                ]

        content = (
            '{"query_intent":"设置模拟时间","predicted_paths":['
            '{"file":"file.cio","parameter":"IYR","evidence":"chunk-0001"},'
            '{"file":"file.cio","parameter":"IDAF","evidence":"chunk-0001"}]}'
        )
        fake_client = type(
            "FakeClient",
            (),
            {
                "chat": type(
                    "Chat",
                    (),
                    {
                        "completions": type(
                            "Completions",
                            (),
                            {
                                "create": staticmethod(lambda **_: type("Resp", (), {"choices": [type("Choice", (), {"message": type("Msg", (), {"content": content})()})]})())
                            },
                        )()
                    },
                )()
            },
        )()
        engine = RAGQAEngine(retriever=FakeRetriever(), client=fake_client, model="mock")
        prediction = engine.predict_paths("如何设置模拟时间？", top_k=1)

        self.assertEqual(prediction.query_intent, "设置模拟时间")
        self.assertEqual(len(prediction.predicted_paths), 2)
        self.assertEqual(prediction.predicted_paths[0].file, "FILE.CIO")
        self.assertEqual(prediction.predicted_paths[0].parameter, "IYR")


class EvaluationTests(unittest.TestCase):
    def test_score_retrieval_hits_counts_tuple_support(self) -> None:
        hits = [
            ChunkSearchHit(
                chunk=ChunkRecord(
                    "chunk-0001",
                    "manual.md",
                    "第一章",
                    "file.cio 中的 IYR 和 IDAF 用于控制模拟时间。",
                    1,
                    3,
                    24,
                ),
                score=0.95,
            )
        ]
        metrics = score_retrieval_hits(
            hits,
            [{"file": "file.cio", "parameter": "IYR"}, {"file": "file.cio", "parameter": "IDAF"}],
        )

        self.assertAlmostEqual(metrics["tuple_support_recall"], 1.0)
        self.assertAlmostEqual(metrics["file_hit_recall"], 1.0)
        self.assertAlmostEqual(metrics["parameter_hit_recall"], 1.0)
        self.assertAlmostEqual(metrics["exact_tuple_support"], 1.0)

    def test_compute_answer_metrics_returns_overlap_scores(self) -> None:
        metrics = compute_answer_metrics("起始年份由 file.cio 中的 IYR 控制。", "起始年份可查看 file.cio 的 IYR。")
        self.assertGreater(metrics["char_f1"], 0.3)
        self.assertGreater(metrics["rouge_l"], 0.3)
        self.assertEqual(metrics["exact_match"], 0.0)

    def test_evaluate_rag_dataset_supports_retrieval_only(self) -> None:
        class FakeRetriever:
            def retrieve(self, query: str, top_k: int = 5):
                return [
                    ChunkSearchHit(
                        chunk=ChunkRecord(
                            "chunk-0001",
                            "manual.md",
                            "第一章",
                            "file.cio 中的 IYR 用于设置模拟起始年份。",
                            1,
                            2,
                            22,
                        ),
                        score=0.9,
                    )
                ]

        samples = [
            type("Sample", (), {
                "query_id": "Q1",
                "nl_query": "如何设置模拟起始年份？",
                "difficulty": "Easy",
                "ground_truth_paths": [{"file": "file.cio", "parameter": "IYR"}],
                "nl_answer": "起始年份由 file.cio 中的 IYR 控制。",
            })()
        ]
        report, rows = evaluate_rag_dataset(
            retriever=FakeRetriever(),
            samples=samples,
            top_k=1,
            qa_engine=None,
            show_progress=False,
            parallel_workers=1,
        )

        self.assertEqual(report["total_queries"], 1)
        self.assertAlmostEqual(report["retrieval_metrics"]["tuple_support_recall"], 1.0)
        self.assertEqual(report["answer_metrics"]["sample_count"], 0.0)
        self.assertEqual(rows[0]["predicted_answer"], None)

    def test_evaluate_rag_task_dataset_uses_strict_tuple_metrics(self) -> None:
        class FakeEngine:
            def predict_paths(self, question: str, top_k: int = 5, max_tuples: int = 20):
                return type(
                    "Prediction",
                    (),
                    {
                        "query_intent": "设置模拟时间",
                        "predicted_paths": [
                            type("Path", (), {"file": "FILE.CIO", "parameter": "IYR", "as_dict": lambda self: {"file": "FILE.CIO", "parameter": "IYR"}})(),
                            type("Path", (), {"file": "FILE.CIO", "parameter": "IDAF", "as_dict": lambda self: {"file": "FILE.CIO", "parameter": "IDAF"}})(),
                        ],
                        "retrieved_chunks": [],
                    },
                )()

        samples = [
            type(
                "Sample",
                (),
                {
                    "query_id": "Q1",
                    "nl_query": "如何设置模拟起始时间？",
                    "difficulty": "Easy",
                    "ground_truth_paths": [{"file": "file.cio", "parameter": "IYR"}],
                },
            )()
        ]
        report, rows = evaluate_rag_task_dataset(
            qa_engine=FakeEngine(),  # type: ignore[arg-type]
            samples=samples,
            top_k=1,
            max_tuples=10,
            show_progress=False,
            parallel_workers=1,
        )

        self.assertAlmostEqual(report["all_metrics"]["precision"], 0.5)
        self.assertAlmostEqual(report["all_metrics"]["recall"], 1.0)
        self.assertAlmostEqual(report["all_metrics"]["f1"], 2 * 0.5 * 1.0 / 1.5)
        self.assertAlmostEqual(report["all_metrics"]["file_hit_rate"], 1.0)
        self.assertAlmostEqual(report["all_metrics"]["exact_match"], 0.0)
        self.assertEqual(rows[0]["mode"], "rag_task")


if __name__ == "__main__":
    unittest.main()
