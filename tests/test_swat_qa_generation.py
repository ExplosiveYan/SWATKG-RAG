import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from swat_qa.generation import (
    GenerationProviderConfig,
    QAGenerationCatalog,
    generate_dataset,
    validate_sample_record,
)
from swat_qa.manual import parse_manual_context


class ManualParsingTests(unittest.TestCase):
    def test_parse_manual_context_extracts_file_and_variable_notes(self) -> None:
        manual_text = """
# 第一章 输入文件
<table><tr><td>文件名</td><td>内容</td></tr><tr><td>.mgt</td><td>管理措施输入文件</td></tr></table>
# 第二章 管理变量
<table><tr><td>变量</td><td>文件</td><td>所在章节</td></tr><tr><td>CN2</td><td>.mgt</td><td>第十章</td></tr></table>
"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            manual_path = Path(tmp_dir) / "manual.md"
            manual_path.write_text(manual_text, encoding="utf-8")
            context = parse_manual_context(manual_path)

        self.assertIn(".MGT", context.file_notes)
        self.assertIn((".MGT", "CN2"), set(context.variable_notes))
        self.assertTrue(any("管理措施输入文件" in note for note in context.file_notes[".MGT"]))


class GenerationPipelineTests(unittest.TestCase):
    def test_validate_rejects_placeholder_query_and_answer(self) -> None:
        kg_payload = {
            "graph": {
                "entities": [
                    {"id": "file:OUTPUT.RCH", "type": "File", "attributes": {"name": "OUTPUT.RCH", "alias": [], "category": "output", "description": "河道输出"}},
                    {"id": "param:OUTPUT.RCH:FLOW_OUT", "type": "Parameter", "attributes": {"parent_file": "OUTPUT.RCH", "code": "FLOW_OUT", "full_name": "出流量", "description": "河道出流结果"}},
                ],
                "relationships": [],
            }
        }
        manual_text = """
# 第一章 文件说明
<table><tr><td>文件名</td><td>内容</td></tr><tr><td>OUTPUT.RCH</td><td>河道输出文件</td></tr></table>
"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            kg_path = tmp / "swat_kg.json"
            manual_path = tmp / "manual.md"
            kg_path.write_text(json.dumps(kg_payload, ensure_ascii=False), encoding="utf-8")
            manual_path.write_text(manual_text, encoding="utf-8")
            catalog = QAGenerationCatalog.from_sources(kg_path=kg_path, manual_path=manual_path)
            sample = {
                "query_id": "Q_0001",
                "nl_query": "...",
                "nl_answer": "...",
                "difficulty": "Easy",
                "ground_truth_paths": [{"file": "OUTPUT.RCH", "parameter": "FLOW_OUT"}],
            }
            with self.assertRaisesRegex(ValueError, "placeholder"):
                validate_sample_record(sample, catalog, set(), Counter())

    def test_ground_truth_paths_signature_allows_two_repeats(self) -> None:
        kg_payload = {
            "graph": {
                "entities": [
                    {
                        "id": "scenario:基础场景",
                        "type": "Scenario",
                        "attributes": {
                            "name": "基础场景",
                            "description": "用于重复签名测试",
                            "process_focus": ["水量"],
                            "spatial_scale": "流域",
                            "temporal_scale": "逐月",
                        },
                    },
                    {"id": "file:OUTPUT.RCH", "type": "File", "attributes": {"name": "OUTPUT.RCH", "alias": [], "category": "output", "description": "河道输出"}},
                    {"id": "param:OUTPUT.RCH:FLOW_OUT", "type": "Parameter", "attributes": {"parent_file": "OUTPUT.RCH", "code": "FLOW_OUT", "full_name": "出流量", "description": "河道出流结果"}},
                ],
                "relationships": [],
            }
        }
        manual_text = """
# 第一章 文件说明
<table><tr><td>文件名</td><td>内容</td></tr><tr><td>OUTPUT.RCH</td><td>河道输出文件</td></tr></table>
"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            kg_path = tmp / "swat_kg.json"
            manual_path = tmp / "manual.md"
            kg_path.write_text(json.dumps(kg_payload, ensure_ascii=False), encoding="utf-8")
            manual_path.write_text(manual_text, encoding="utf-8")
            catalog = QAGenerationCatalog.from_sources(kg_path=kg_path, manual_path=manual_path)
            sample = {
                "query_id": "Q_0001",
                "nl_query": "请提取河道出流量。",
                "nl_answer": "可以直接从 OUTPUT.RCH 中提取 FLOW_OUT 来回答这个问题。",
                "difficulty": "Easy",
                "ground_truth_paths": [{"file": "OUTPUT.RCH", "parameter": "FLOW_OUT"}],
            }
            signature = (("OUTPUT.RCH", "FLOW_OUT"),)
            validate_sample_record(sample, catalog, set(), Counter({signature: 1}))
            with self.assertRaisesRegex(ValueError, "limit=2"):
                validate_sample_record(sample, catalog, set(), Counter({signature: 2}))

    def test_hard_plan_falls_back_when_no_single_scenario_is_sufficient(self) -> None:
        kg_payload = {
            "graph": {
                "entities": [
                    {
                        "id": "scenario:稀疏场景",
                        "type": "Scenario",
                        "attributes": {
                            "name": "稀疏场景",
                            "description": "只有少量直接关系",
                            "process_focus": ["水量"],
                            "spatial_scale": "流域",
                            "temporal_scale": "逐月",
                        },
                    },
                    {"id": "file:.MGT", "type": "File", "attributes": {"name": ".MGT", "alias": ["管理文件"], "category": "input", "description": "管理参数"}},
                    {"id": "file:OUTPUT.RCH", "type": "File", "attributes": {"name": "OUTPUT.RCH", "alias": ["河道输出"], "category": "output", "description": "河道输出"}},
                    {"id": "param:.MGT:CN2", "type": "Parameter", "attributes": {"parent_file": ".MGT", "code": "CN2", "full_name": "曲线数", "description": "地表径流参数"}},
                    {"id": "param:OUTPUT.RCH:FLOW_OUT", "type": "Parameter", "attributes": {"parent_file": "OUTPUT.RCH", "code": "FLOW_OUT", "full_name": "出流量", "description": "河道出流结果"}},
                    {"id": "param:OUTPUT.RCH:TOTNKG", "type": "Parameter", "attributes": {"parent_file": "OUTPUT.RCH", "code": "TOTNKG", "full_name": "总氮输出量", "description": "河道总氮结果"}},
                ],
                "relationships": [
                    {"type": "FILE_SUPPORTS_SCENARIO", "source": "file:.MGT", "target": "scenario:稀疏场景", "attributes": {}},
                    {"type": "FILE_SUPPORTS_SCENARIO", "source": "file:OUTPUT.RCH", "target": "scenario:稀疏场景", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:.MGT:CN2", "target": "scenario:稀疏场景", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:OUTPUT.RCH:FLOW_OUT", "target": "scenario:稀疏场景", "attributes": {}},
                ],
            }
        }
        manual_text = """
# 第一章 文件说明
<table><tr><td>文件名</td><td>内容</td></tr><tr><td>.MGT</td><td>管理文件</td></tr><tr><td>OUTPUT.RCH</td><td>河道输出文件</td></tr></table>
# 第二章 变量说明
<table><tr><td>变量</td><td>文件</td><td>所在章节</td></tr><tr><td>CN2</td><td>.MGT</td><td>第十章</td></tr><tr><td>FLOW_OUT</td><td>OUTPUT.RCH</td><td>第十一章</td></tr><tr><td>TOTNKG</td><td>OUTPUT.RCH</td><td>第十一章</td></tr></table>
"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            kg_path = tmp / "swat_kg.json"
            manual_path = tmp / "manual.md"
            kg_path.write_text(json.dumps(kg_payload, ensure_ascii=False), encoding="utf-8")
            manual_path.write_text(manual_text, encoding="utf-8")
            catalog = QAGenerationCatalog.from_sources(kg_path=kg_path, manual_path=manual_path)

            hard_plan = catalog.sample_plan(difficulty="Hard", rng=random.Random(5), require_output=True)

        self.assertTrue(hard_plan.tuples)
        self.assertGreaterEqual(len({item.path.file for item in hard_plan.tuples}), 2)

    def test_sample_plan_uses_multiple_files_for_medium_and_hard(self) -> None:
        kg_payload = {
            "graph": {
                "entities": [
                    {
                        "id": "scenario:综合分析",
                        "type": "Scenario",
                        "attributes": {
                            "name": "综合分析",
                            "description": "输入配置与输出结果联合分析",
                            "process_focus": ["水量", "水质", "管理"],
                            "spatial_scale": "流域",
                            "temporal_scale": "逐月",
                        },
                    },
                    {"id": "file:.MGT", "type": "File", "attributes": {"name": ".MGT", "alias": ["管理文件"], "category": "input", "description": "管理参数"}},
                    {"id": "file:OUTPUT.RCH", "type": "File", "attributes": {"name": "OUTPUT.RCH", "alias": ["河道输出"], "category": "output", "description": "河道输出"}},
                    {"id": "file:OUTPUT.SUB", "type": "File", "attributes": {"name": "OUTPUT.SUB", "alias": ["子流域输出"], "category": "output", "description": "子流域输出"}},
                    {"id": "param:.MGT:CN2", "type": "Parameter", "attributes": {"parent_file": ".MGT", "code": "CN2", "full_name": "曲线数", "description": "地表径流参数"}},
                    {"id": "param:.MGT:USLE_P", "type": "Parameter", "attributes": {"parent_file": ".MGT", "code": "USLE_P", "full_name": "水保措施因子", "description": "水土保持管理参数"}},
                    {"id": "param:.MGT:FILTERW", "type": "Parameter", "attributes": {"parent_file": ".MGT", "code": "FILTERW", "full_name": "缓冲带宽度", "description": "过滤带管理参数"}},
                    {"id": "param:OUTPUT.RCH:FLOW_OUT", "type": "Parameter", "attributes": {"parent_file": "OUTPUT.RCH", "code": "FLOW_OUT", "full_name": "出流量", "description": "河道出流结果"}},
                    {"id": "param:OUTPUT.RCH:TOTNKG", "type": "Parameter", "attributes": {"parent_file": "OUTPUT.RCH", "code": "TOTNKG", "full_name": "总氮输出量", "description": "河道总氮结果"}},
                    {"id": "param:OUTPUT.RCH:TOTPKG", "type": "Parameter", "attributes": {"parent_file": "OUTPUT.RCH", "code": "TOTPKG", "full_name": "总磷输出量", "description": "河道总磷结果"}},
                    {"id": "param:OUTPUT.RCH:SED_OUT", "type": "Parameter", "attributes": {"parent_file": "OUTPUT.RCH", "code": "SED_OUT", "full_name": "泥沙输出量", "description": "河道泥沙结果"}},
                    {"id": "param:OUTPUT.SUB:SYLD", "type": "Parameter", "attributes": {"parent_file": "OUTPUT.SUB", "code": "SYLD", "full_name": "泥沙产量", "description": "子流域泥沙结果"}},
                    {"id": "param:OUTPUT.SUB:WYLD", "type": "Parameter", "attributes": {"parent_file": "OUTPUT.SUB", "code": "WYLD", "full_name": "产水量", "description": "子流域水量结果"}},
                    {"id": "param:OUTPUT.SUB:SURQ", "type": "Parameter", "attributes": {"parent_file": "OUTPUT.SUB", "code": "SURQ", "full_name": "地表径流", "description": "子流域地表径流结果"}},
                ],
                "relationships": [
                    {"type": "FILE_SUPPORTS_SCENARIO", "source": "file:.MGT", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "FILE_SUPPORTS_SCENARIO", "source": "file:OUTPUT.RCH", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "FILE_SUPPORTS_SCENARIO", "source": "file:OUTPUT.SUB", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:.MGT:CN2", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:.MGT:USLE_P", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:.MGT:FILTERW", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:OUTPUT.RCH:FLOW_OUT", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:OUTPUT.RCH:TOTNKG", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:OUTPUT.RCH:TOTPKG", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:OUTPUT.RCH:SED_OUT", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:OUTPUT.SUB:SYLD", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:OUTPUT.SUB:WYLD", "target": "scenario:综合分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:OUTPUT.SUB:SURQ", "target": "scenario:综合分析", "attributes": {}},
                ],
            }
        }
        manual_text = """
# 第一章 文件说明
<table><tr><td>文件名</td><td>内容</td></tr><tr><td>.MGT</td><td>管理文件</td></tr><tr><td>OUTPUT.RCH</td><td>河道输出文件</td></tr><tr><td>OUTPUT.SUB</td><td>子流域输出文件</td></tr></table>
# 第二章 变量说明
<table><tr><td>变量</td><td>文件</td><td>所在章节</td></tr><tr><td>CN2</td><td>.MGT</td><td>第十章</td></tr><tr><td>USLE_P</td><td>.MGT</td><td>第十章</td></tr><tr><td>FILTERW</td><td>.MGT</td><td>第十章</td></tr><tr><td>FLOW_OUT</td><td>OUTPUT.RCH</td><td>第十一章</td></tr><tr><td>TOTNKG</td><td>OUTPUT.RCH</td><td>第十一章</td></tr><tr><td>TOTPKG</td><td>OUTPUT.RCH</td><td>第十一章</td></tr><tr><td>SED_OUT</td><td>OUTPUT.RCH</td><td>第十一章</td></tr><tr><td>SYLD</td><td>OUTPUT.SUB</td><td>第十一章</td></tr><tr><td>WYLD</td><td>OUTPUT.SUB</td><td>第十一章</td></tr><tr><td>SURQ</td><td>OUTPUT.SUB</td><td>第十一章</td></tr></table>
"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            kg_path = tmp / "swat_kg.json"
            manual_path = tmp / "manual.md"
            kg_path.write_text(json.dumps(kg_payload, ensure_ascii=False), encoding="utf-8")
            manual_path.write_text(manual_text, encoding="utf-8")
            catalog = QAGenerationCatalog.from_sources(kg_path=kg_path, manual_path=manual_path)

            medium_plan = catalog.sample_plan(difficulty="Medium", rng=random.Random(3), require_output=True)
            hard_plan = catalog.sample_plan(difficulty="Hard", rng=random.Random(4), require_output=True)

        self.assertGreaterEqual(len({item.path.file for item in medium_plan.tuples}), 2)
        self.assertGreaterEqual(len({item.path.file for item in hard_plan.tuples}), 2)
        self.assertGreaterEqual(len(medium_plan.tuples), 5)
        self.assertLessEqual(len(medium_plan.tuples), 7)
        self.assertGreaterEqual(len(hard_plan.tuples), 7)
        self.assertLessEqual(len(hard_plan.tuples), 9)

    def test_generate_dataset_falls_back_to_second_provider(self) -> None:
        kg_payload = {
            "graph": {
                "entities": [
                    {
                        "id": "scenario:校准分析",
                        "type": "Scenario",
                        "attributes": {
                            "name": "校准分析",
                            "description": "用于参数校准与输出核对",
                            "process_focus": ["水量", "管理"],
                            "spatial_scale": "HRU",
                            "temporal_scale": "逐月",
                        },
                    },
                    {
                        "id": "file:.MGT",
                        "type": "File",
                        "attributes": {
                            "name": ".MGT",
                            "alias": ["管理文件"],
                            "category": "input",
                            "description": "HRU管理参数文件",
                        },
                    },
                    {
                        "id": "file:OUTPUT.RCH",
                        "type": "File",
                        "attributes": {
                            "name": "OUTPUT.RCH",
                            "alias": ["河道输出文件"],
                            "category": "output",
                            "description": "河道输出结果文件",
                        },
                    },
                    {
                        "id": "param:.MGT:CN2",
                        "type": "Parameter",
                        "attributes": {
                            "parent_file": ".MGT",
                            "code": "CN2",
                            "full_name": "SCS 曲线数",
                            "description": "控制地表径流的曲线数参数",
                        },
                    },
                    {
                        "id": "param:OUTPUT.RCH:FLOW_OUT",
                        "type": "Parameter",
                        "attributes": {
                            "parent_file": "OUTPUT.RCH",
                            "code": "FLOW_OUT",
                            "full_name": "出流量",
                            "description": "河道出口出流量",
                        },
                    },
                ],
                "relationships": [
                    {"type": "FILE_SUPPORTS_SCENARIO", "source": "file:.MGT", "target": "scenario:校准分析", "attributes": {}},
                    {"type": "FILE_SUPPORTS_SCENARIO", "source": "file:OUTPUT.RCH", "target": "scenario:校准分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:.MGT:CN2", "target": "scenario:校准分析", "attributes": {}},
                    {"type": "PARAMETER_SUPPORTS_SCENARIO", "source": "param:OUTPUT.RCH:FLOW_OUT", "target": "scenario:校准分析", "attributes": {}},
                ],
            }
        }
        manual_text = """
# 第一章 文件说明
<table><tr><td>文件名</td><td>内容</td></tr><tr><td>.MGT</td><td>管理文件</td></tr><tr><td>OUTPUT.RCH</td><td>河道输出文件</td></tr></table>
# 第二章 变量说明
<table><tr><td>变量</td><td>文件</td><td>所在章节</td></tr><tr><td>CN2</td><td>.MGT</td><td>第十章</td></tr><tr><td>FLOW_OUT</td><td>OUTPUT.RCH</td><td>第十一章</td></tr></table>
"""

        class FakeClient:
            def __init__(self, content: str) -> None:
                self._content = content
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def _create(self, **_: object) -> SimpleNamespace:
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=self._content))]
                )

        def client_factory(config: GenerationProviderConfig) -> FakeClient:
            if config.provider == "glm":
                return FakeClient("not json")
            return FakeClient('{"nl_query":"请帮我核对各HRU的CN2设置，并对比河道出口出流量变化。"}')

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            kg_path = tmp / "swat_kg.json"
            manual_path = tmp / "manual.md"
            seed_path = tmp / "seed.json"
            output_path = tmp / "generated.json"
            kg_path.write_text(json.dumps(kg_payload, ensure_ascii=False), encoding="utf-8")
            manual_path.write_text(manual_text, encoding="utf-8")
            seed_path.write_text(
                json.dumps(
                    [
                        {
                            "query_id": "Q_0001",
                            "nl_query": "请核对河道出口出流量。",
                            "nl_answer": "...",
                            "difficulty": "Easy",
                            "ground_truth_paths": [{"file": "OUTPUT.RCH", "parameter": "FLOW_OUT"}],
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            data = generate_dataset(
                kg_path=kg_path,
                manual_path=manual_path,
                seed_dataset_path=seed_path,
                output_path=output_path,
                provider_configs=[
                    GenerationProviderConfig(provider="glm", model="glm-5"),
                    GenerationProviderConfig(provider="minimax", model="MiniMax-M2.7"),
                ],
                num_samples=1,
                seed=1,
                max_attempts_per_sample=2,
                client_factory=client_factory,
            )

            self.assertTrue(output_path.exists())
            persisted = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(len(persisted), 2)
            self.assertIn("nl_answer", persisted[0])
            self.assertNotEqual(persisted[0]["nl_answer"], "...")

        self.assertEqual(len(data), 2)
        self.assertEqual(data[-1]["difficulty"], "Easy")
        self.assertIn("CN2", data[-1]["nl_query"])
        self.assertTrue(data[-1]["nl_answer"])
        self.assertNotIn("ground_truth_paths", data[-1]["nl_answer"])
        self.assertTrue(
            "可以这样回答" in data[-1]["nl_answer"] or "可以先从这些关键项入手" in data[-1]["nl_answer"]
        )


if __name__ == "__main__":
    unittest.main()
