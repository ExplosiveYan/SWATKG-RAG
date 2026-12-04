from __future__ import annotations

import json
import logging
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

try:  # optional: only needed for vendor (OpenAI-compatible) endpoints
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment,misc]

from .client import create_chat_client
from .dataset import load_qa_dataset
from .manual import ManualContext, parse_manual_context
from .schema import FileRecord, ParameterRecord, SWATQASample, TuplePath
from .text import normalize_file_name, normalize_param_code, parse_llm_json, safe_text

LOGGER = logging.getLogger(__name__)

TIME_CONTEXTS = [
    "近三年丰水期",
    "近五年枯水期",
    "某年春末夏初",
    "2018年至2022年",
    "近十年逐月过程",
]
SPATIAL_CONTEXTS = [
    "黑顶子河流域",
    "上游子流域",
    "主干河道",
    "典型农田HRU",
    "下游水库",
]
USER_STYLES = [
    "模型校准对比",
    "流域治理成效评估",
    "论文复现实验",
    "工程设计基础分析",
    "水环境风险排查",
]
DIFFICULTY_SEQUENCE = ("Easy", "Medium", "Hard")
MAX_PATH_SIGNATURE_REPEATS = 2
MEDIUM_TARGET_RANGE = (5, 7)
HARD_TARGET_RANGE = (7, 9)
PLACEHOLDER_TEXTS = {
    "...",
    "…",
    "……",
    "..",
    "tbd",
    "todo",
    "n/a",
    "na",
    "待补充",
    "待填写",
    "略",
    "省略",
}

GENERATION_SYSTEM_PROMPT = """
你是 SWAT 问答数据集构造助手。
你只能根据给定的文件-参数二元组编写一条中文自然语言问题和一条对应的中文自然语言回答，不能修改、增加或删除任何标签。
输出必须是严格 JSON 对象，结构为：
{"nl_query":"...","nl_answer":"..."}
其中 nl_answer 必须像真实问答系统回复：
1. 先直接回应用户需求，再说明应如何用 SWAT 文件和参数回答这个问题。
2. 语气自然、专业、简洁，不要像标注说明或字段注释。
3. 可以在回答中自然提到文件和参数，并说明这些字段在业务分析中的作用，但不要机械逐项照抄 ground_truth_paths。
4. 不要出现“ground_truth_paths”“标签”“二元组”等数据集构造术语。
5. 不要编造具体数值或分析结论，只能说明应提取什么、如何判断、能回答什么。
6. 严禁输出占位内容，例如“...”“……” “TBD”“待补充”。
不要输出解释、注释、Markdown 或额外字段。
""".strip()


@dataclass(frozen=True)
class GenerationProviderConfig:
    provider: str
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None


@dataclass(frozen=True)
class ScenarioRecord:
    entity_id: str
    name: str
    description: str
    process_focus: Tuple[str, ...]
    spatial_scale: str
    temporal_scale: str


@dataclass(frozen=True)
class PlannedTuple:
    path: TuplePath
    file_category: str
    file_description: str
    file_aliases: Tuple[str, ...]
    parameter_full_name: str
    parameter_description: str
    manual_notes: Tuple[str, ...]
    manual_sections: Tuple[str, ...]


@dataclass(frozen=True)
class GenerationPlan:
    difficulty: str
    scenario: ScenarioRecord
    tuples: Tuple[PlannedTuple, ...]
    time_context: str
    spatial_context: str
    user_style: str


@dataclass(frozen=True)
class GeneratedPromptResult:
    nl_query: str
    nl_answer: str
    provider: str
    model: str


class QAGenerationCatalog:
    def __init__(
        self,
        files: Mapping[str, FileRecord],
        parameters: Mapping[Tuple[str, str], ParameterRecord],
        scenarios: Mapping[str, ScenarioRecord],
        scenario_to_param_keys: Mapping[str, Sequence[Tuple[str, str]]],
        scenario_to_file_names: Mapping[str, Sequence[str]],
        manual_context: ManualContext,
    ) -> None:
        self.files = dict(files)
        self.parameters = dict(parameters)
        self.scenarios = dict(scenarios)
        self.scenario_to_param_keys = {
            key: list(value) for key, value in scenario_to_param_keys.items()
        }
        self.scenario_to_file_names = {
            key: list(value) for key, value in scenario_to_file_names.items()
        }
        self.manual_context = manual_context
        self.file_alias_map: Dict[str, str] = {}
        self.file_to_params: Dict[str, List[Tuple[str, str]]] = {}

        for file_name, record in self.files.items():
            self.file_alias_map[file_name] = file_name
            self.file_alias_map[normalize_file_name(record.entity_id.split("file:", 1)[-1])] = file_name
            for alias in record.aliases:
                norm_alias = normalize_file_name(alias)
                if norm_alias and norm_alias not in self.file_alias_map:
                    self.file_alias_map[norm_alias] = file_name

        self.file_to_params = {file_name: [] for file_name in self.files}
        for key in self.parameters:
            self.file_to_params.setdefault(key[0], []).append(key)

    @classmethod
    def from_sources(cls, kg_path: Path, manual_path: Path) -> "QAGenerationCatalog":
        kg = json.loads(kg_path.read_text(encoding="utf-8"))
        entities: Sequence[Mapping[str, Any]] = kg.get("graph", {}).get("entities", [])
        relationships: Sequence[Mapping[str, Any]] = kg.get("graph", {}).get("relationships", [])

        files: Dict[str, FileRecord] = {}
        parameters: Dict[Tuple[str, str], ParameterRecord] = {}
        scenarios: Dict[str, ScenarioRecord] = {}

        for entity in entities:
            entity_type = safe_text(entity.get("type"))
            entity_id = safe_text(entity.get("id"))
            attrs = dict(entity.get("attributes", {}))
            if entity_type == "File":
                file_name = normalize_file_name(attrs.get("name", entity_id.split("file:", 1)[-1]))
                aliases = [file_name]
                aliases.extend(safe_text(alias) for alias in attrs.get("alias", []) if safe_text(alias))
                files[file_name] = FileRecord(
                    entity_id=entity_id,
                    name=file_name,
                    aliases=aliases,
                    attributes=attrs,
                    search_text="",
                )
            elif entity_type == "Parameter":
                file_name = normalize_file_name(attrs.get("parent_file"))
                parameter = safe_text(attrs.get("code"))
                if not file_name or not parameter:
                    continue
                parameters[(file_name, normalize_param_code(parameter))] = ParameterRecord(
                    entity_id=entity_id,
                    file_name=file_name,
                    code=parameter,
                    attributes=attrs,
                    search_text="",
                )
            elif entity_type == "Scenario":
                scenarios[entity_id] = ScenarioRecord(
                    entity_id=entity_id,
                    name=safe_text(attrs.get("name") or entity_id.split("scenario:", 1)[-1]),
                    description=safe_text(attrs.get("description")),
                    process_focus=tuple(safe_text(item) for item in attrs.get("process_focus", []) if safe_text(item)),
                    spatial_scale=safe_text(attrs.get("spatial_scale")),
                    temporal_scale=safe_text(attrs.get("temporal_scale")),
                )

        file_alias_map: Dict[str, str] = {}
        for file_name, record in files.items():
            file_alias_map[file_name] = file_name
            for alias in record.aliases:
                file_alias_map.setdefault(normalize_file_name(alias), file_name)

        scenario_to_param_keys: Dict[str, List[Tuple[str, str]]] = {sid: [] for sid in scenarios}
        scenario_to_file_names: Dict[str, List[str]] = {sid: [] for sid in scenarios}
        for relation in relationships:
            relation_type = safe_text(relation.get("type"))
            source = safe_text(relation.get("source"))
            target = safe_text(relation.get("target"))
            if target not in scenarios:
                continue
            if relation_type == "FILE_SUPPORTS_SCENARIO" and source.startswith("file:"):
                file_name = normalize_file_name(source.split("file:", 1)[-1])
                canonical = file_alias_map.get(file_name, file_name)
                if canonical not in scenario_to_file_names[target]:
                    scenario_to_file_names[target].append(canonical)
            elif relation_type == "PARAMETER_SUPPORTS_SCENARIO" and source.startswith("param:"):
                parts = source.split(":")
                if len(parts) < 3:
                    continue
                file_name = file_alias_map.get(normalize_file_name(parts[1]), normalize_file_name(parts[1]))
                key = (file_name, normalize_param_code(":".join(parts[2:])))
                if key in parameters and key not in scenario_to_param_keys[target]:
                    scenario_to_param_keys[target].append(key)

        manual_context = parse_manual_context(manual_path)
        canonical_manual = ManualContext()
        for file_name, notes in manual_context.file_notes.items():
            canonical = file_alias_map.get(normalize_file_name(file_name), normalize_file_name(file_name))
            for note in notes:
                existing = canonical_manual.file_notes.setdefault(canonical, [])
                if note not in existing:
                    existing.append(note)
        for (file_name, parameter), notes in manual_context.variable_notes.items():
            canonical_file = file_alias_map.get(normalize_file_name(file_name), normalize_file_name(file_name))
            key = (canonical_file, normalize_param_code(parameter))
            for note in notes:
                existing = canonical_manual.variable_notes.setdefault(key, [])
                if note not in existing:
                    existing.append(note)
        for (file_name, parameter), sections in manual_context.variable_sections.items():
            canonical_file = file_alias_map.get(normalize_file_name(file_name), normalize_file_name(file_name))
            key = (canonical_file, normalize_param_code(parameter))
            for section in sections:
                existing = canonical_manual.variable_sections.setdefault(key, [])
                if section not in existing:
                    existing.append(section)

        return cls(
            files=files,
            parameters=parameters,
            scenarios=scenarios,
            scenario_to_param_keys=scenario_to_param_keys,
            scenario_to_file_names=scenario_to_file_names,
            manual_context=canonical_manual,
        )

    def _candidate_keys_for_scenario(self, scenario_id: str) -> List[Tuple[str, str]]:
        keys = list(self.scenario_to_param_keys.get(scenario_id, []))
        seen = set(keys)
        for file_name in self.scenario_to_file_names.get(scenario_id, []):
            for key in self.file_to_params.get(file_name, []):
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        return keys

    def _scenario_satisfies_difficulty(
        self,
        scenario: ScenarioRecord,
        difficulty: str,
        require_output: bool,
    ) -> bool:
        keys = self._candidate_keys_for_scenario(scenario.entity_id)
        distinct_files = {key[0] for key in keys}
        has_output = any(file_name.startswith("OUTPUT.") for file_name in distinct_files)
        if require_output and not has_output:
            return False
        if difficulty == "Easy":
            return bool(keys)
        if difficulty == "Medium":
            return len(distinct_files) >= 2 and len(keys) >= MEDIUM_TARGET_RANGE[0]
        return len(distinct_files) >= 2 and len(keys) >= HARD_TARGET_RANGE[0] and has_output

    def _select_candidate_scenario(
        self,
        difficulty: str,
        require_output: bool,
        rng: random.Random,
    ) -> Tuple[ScenarioRecord, List[Tuple[str, str]]]:
        candidate_scenarios = [
            scenario for scenario in self.scenarios.values()
            if self._scenario_satisfies_difficulty(scenario, difficulty=difficulty, require_output=require_output)
        ]
        if not candidate_scenarios and require_output:
            candidate_scenarios = [
                scenario for scenario in self.scenarios.values()
                if self._scenario_satisfies_difficulty(scenario, difficulty=difficulty, require_output=False)
            ]
        if not candidate_scenarios:
            ranked_fallbacks = [
                (len(self._candidate_keys_for_scenario(scenario.entity_id)), scenario)
                for scenario in self.scenarios.values()
                if self._candidate_keys_for_scenario(scenario.entity_id)
            ]
            if not ranked_fallbacks:
                raise RuntimeError("No scenario-linked parameter pools are available for generation.")

            ranked_fallbacks.sort(key=lambda item: item[0], reverse=True)
            max_size = ranked_fallbacks[0][0]
            fallback_scenarios = [scenario for size, scenario in ranked_fallbacks if size == max_size]
            rng.shuffle(fallback_scenarios)
            scenario = fallback_scenarios[0]
            scenario_keys = self._candidate_keys_for_scenario(scenario.entity_id)
            global_keys = list(self.parameters)
            if require_output:
                output_first = [key for key in global_keys if key[0].startswith("OUTPUT.")]
                non_output = [key for key in global_keys if not key[0].startswith("OUTPUT.")]
                global_keys = output_first + non_output

            merged_keys: List[Tuple[str, str]] = []
            seen: Set[Tuple[str, str]] = set()
            for key in [*scenario_keys, *global_keys]:
                if key not in seen:
                    seen.add(key)
                    merged_keys.append(key)

            LOGGER.warning(
                "No scenario fully satisfies difficulty=%s constraints; falling back to largest scenario pool plus global parameter pool.",
                difficulty,
            )
            return scenario, merged_keys

        rng.shuffle(candidate_scenarios)
        scenario = candidate_scenarios[0]
        return scenario, self._candidate_keys_for_scenario(scenario.entity_id)

    def sample_plan(
        self,
        difficulty: str,
        rng: random.Random,
        max_paths: int = 10,
        require_output: bool = False,
    ) -> GenerationPlan:
        scenario, candidate_keys = self._select_candidate_scenario(
            difficulty=difficulty,
            require_output=require_output,
            rng=rng,
        )
        grouped_by_file: Dict[str, List[Tuple[str, str]]] = {}
        for key in candidate_keys:
            grouped_by_file.setdefault(key[0], []).append(key)
        output_keys = [key for key in candidate_keys if key[0].startswith("OUTPUT.")]
        input_keys = [
            key for key in candidate_keys
            if safe_text(self.files[key[0]].attributes.get("category")).lower() == "input"
        ]

        if difficulty == "Easy":
            preferred_files = [
                file_name for file_name in grouped_by_file
                if not require_output or file_name.startswith("OUTPUT.")
            ] or list(grouped_by_file)
            file_name = rng.choice(preferred_files)
            count = min(len(grouped_by_file[file_name]), 1 if rng.random() < 0.7 else 2)
            selected_keys = rng.sample(grouped_by_file[file_name], count)
        elif difficulty == "Medium":
            preferred_files = [
                file_name for file_name in grouped_by_file
                if not require_output or file_name.startswith("OUTPUT.")
            ]
            if len(preferred_files) < 2:
                preferred_files = list(grouped_by_file)
            chosen_files = rng.sample(preferred_files, 2)
            selected_keys = [rng.choice(grouped_by_file[file_name]) for file_name in chosen_files]
            remaining_pool = [
                key for key in candidate_keys
                if key not in selected_keys
            ]
            rng.shuffle(remaining_pool)
            target_count = min(len(candidate_keys), rng.randint(*MEDIUM_TARGET_RANGE), max_paths)
            while len(selected_keys) < target_count and remaining_pool and len(selected_keys) < max_paths:
                candidate = remaining_pool.pop()
                if candidate not in selected_keys:
                    selected_keys.append(candidate)
        else:
            selected_keys = []
            if input_keys:
                selected_keys.append(rng.choice(input_keys))
            if output_keys:
                maybe_output = rng.choice(output_keys)
                if maybe_output not in selected_keys:
                    selected_keys.append(maybe_output)
            remaining_pool = [key for key in candidate_keys if key not in selected_keys]
            rng.shuffle(remaining_pool)
            target_count = min(len(candidate_keys), rng.randint(*HARD_TARGET_RANGE), max_paths)
            while len(selected_keys) < target_count and remaining_pool and len(selected_keys) < max_paths:
                selected_keys.append(remaining_pool.pop())

            distinct_selected_files = {key[0] for key in selected_keys}
            if len(distinct_selected_files) < 2:
                for candidate in remaining_pool:
                    if candidate[0] not in distinct_selected_files:
                        selected_keys.append(candidate)
                        distinct_selected_files.add(candidate[0])
                        if len(distinct_selected_files) >= 2:
                            break

        selected_keys = selected_keys[:max_paths]
        tuples: List[PlannedTuple] = []
        for key in selected_keys:
            file_name, norm_parameter = key
            file_record = self.files[file_name]
            parameter_record = self.parameters[key]
            tuples.append(
                PlannedTuple(
                    path=TuplePath(file=file_name, parameter=parameter_record.code),
                    file_category=safe_text(file_record.attributes.get("category")),
                    file_description=safe_text(file_record.attributes.get("description")),
                    file_aliases=tuple(alias for alias in file_record.aliases if alias and alias != file_name),
                    parameter_full_name=safe_text(parameter_record.attributes.get("full_name")),
                    parameter_description=safe_text(parameter_record.attributes.get("description")),
                    manual_notes=tuple(self.manual_context.variable_notes.get((file_name, norm_parameter), [])),
                    manual_sections=tuple(self.manual_context.variable_sections.get((file_name, norm_parameter), [])),
                )
            )

        return GenerationPlan(
            difficulty=difficulty,
            scenario=scenario,
            tuples=tuple(tuples),
            time_context=rng.choice(TIME_CONTEXTS),
            spatial_context=rng.choice(SPATIAL_CONTEXTS),
            user_style=rng.choice(USER_STYLES),
        )


class ChatClientRouter:
    def __init__(
        self,
        provider_configs: Sequence[GenerationProviderConfig],
        client_factory: Optional[Callable[[GenerationProviderConfig], OpenAI]] = None,
    ) -> None:
        if not provider_configs:
            raise ValueError("provider_configs must not be empty.")
        self.provider_configs = list(provider_configs)
        self._client_factory = client_factory or self._default_client_factory
        self._clients: Dict[Tuple[str, str, Optional[str], Optional[str]], OpenAI] = {}

    def _default_client_factory(self, config: GenerationProviderConfig) -> OpenAI:
        return create_chat_client(config.provider, config.api_key, config.base_url)

    def _get_client(self, config: GenerationProviderConfig) -> OpenAI:
        key = (config.provider, config.model, config.api_key, config.base_url)
        client = self._clients.get(key)
        if client is None:
            client = self._client_factory(config)
            self._clients[key] = client
        return client

    def iter_configs(self, start_index: int) -> Iterable[GenerationProviderConfig]:
        for offset in range(len(self.provider_configs)):
            yield self.provider_configs[(start_index + offset) % len(self.provider_configs)]

    def chat_json(
        self,
        prompt: str,
        temperature: float,
        start_index: int,
    ) -> GeneratedPromptResult:
        last_error: Exception | None = None
        for config in self.iter_configs(start_index):
            try:
                client = self._get_client(config)
                response = client.chat.completions.create(
                    model=config.model,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                )
                payload = parse_llm_json(response.choices[0].message.content)
                nl_query = safe_text(payload.get("nl_query")).strip()
                nl_answer = safe_text(payload.get("nl_answer")).strip()
                if not nl_query:
                    raise ValueError("Model output is missing nl_query.")
                return GeneratedPromptResult(
                    nl_query=nl_query,
                    nl_answer=nl_answer,
                    provider=config.provider,
                    model=config.model,
                )
            except Exception as exc:
                last_error = exc
                LOGGER.warning(
                    "Dataset generation failed via provider=%s model=%s: %s",
                    config.provider,
                    config.model,
                    exc,
                )
        raise RuntimeError("All configured generation providers failed.") from last_error


def _difficulty_guidance(difficulty: str) -> str:
    if difficulty == "Easy":
        return "问题应直白清晰，可以直接提到参数代码、参数中文名或文件中文别名。"
    if difficulty == "Medium":
        return "问题应使用过程或业务描述，不要把所有参数代码直接罗列出来，但仍要让需求明确。"
    return "问题应包装成综合评估、治理、校准或复现实验场景，避免直接堆砌参数代码。"


def _example_block(samples: Sequence[SWATQASample], difficulty: str) -> str:
    matched = [
        {
            "nl_query": sample.nl_query,
            "difficulty": sample.difficulty,
            "ground_truth_paths": [path.as_dict() for path in sample.ground_truth_paths],
        }
        for sample in samples
        if sample.difficulty == difficulty
    ][:2]
    if not matched:
        return "[]"
    return json.dumps(matched, ensure_ascii=False, indent=2)


def build_generation_prompt(plan: GenerationPlan, seed_examples: Sequence[SWATQASample]) -> str:
    tuple_lines = []
    for idx, item in enumerate(plan.tuples, start=1):
        manual_bits = [bit for bit in (*item.manual_sections, *item.manual_notes) if bit]
        manual_text = "；".join(manual_bits[:3]) if manual_bits else "无"
        alias_text = "、".join(item.file_aliases) if item.file_aliases else "无"
        tuple_lines.append(
            f"{idx}. 文件={item.path.file}；参数={item.path.parameter}；"
            f"文件类别={item.file_category or '未知'}；文件别名={alias_text}；"
            f"文件说明={item.file_description or '无'}；"
            f"参数全称={item.parameter_full_name or '无'}；"
            f"参数说明={item.parameter_description or '无'}；"
            f"手册线索={manual_text}"
        )

    focus_text = "、".join(plan.scenario.process_focus) if plan.scenario.process_focus else "未指定"
    return (
        f"请基于以下固定标签，生成 1 条中文 SWAT 问答样本的问题文本和对应回答。\n\n"
        f"固定难度：{plan.difficulty}\n"
        f"难度要求：{_difficulty_guidance(plan.difficulty)}\n"
        f"场景名称：{plan.scenario.name}\n"
        f"场景描述：{plan.scenario.description or '无'}\n"
        f"过程关注：{focus_text}\n"
        f"建议时间表达：{plan.time_context}\n"
        f"建议空间表达：{plan.spatial_context}\n"
        f"建议用户意图：{plan.user_style}\n\n"
        f"目标 ground_truth_paths：\n" + "\n".join(tuple_lines) + "\n\n"
        f"同难度参考样例：\n{_example_block(seed_examples, plan.difficulty)}\n\n"
        "约束：\n"
        "1. 你只能写问题文本和回答文本，不能改动标签。\n"
        "2. 问题必须能合理指向全部给定标签，且不应明显引入无关标签。\n"
        "3. 回答必须先直接回应用户需求，再自然说明如何利用这些 SWAT 文件和参数来回答问题。\n"
        "4. 回答风格应像真实问答系统，允许使用“可以直接从……提取”“如果要判断……还需要结合……”这类表达。\n"
        "5. 回答中要解释这些文件和参数分别支撑什么判断，但不要编造任何具体数值、趋势结果或结论。\n"
        "6. 不要把回答写成机械清单，不要逐行复述字段，也不要出现“ground_truth_paths”“标签”等术语。\n"
        "7. 问题和回答都应自然、像真实用户提问与系统回答，避免模板腔。\n"
        "8. 不要输出额外解释，不要泄露你的推理过程。\n"
        "9. 返回严格 JSON：{\"nl_query\":\"...\",\"nl_answer\":\"...\"}\n"
    )


def _summarize_tuple_for_answer(item: PlannedTuple) -> str:
    label = item.parameter_full_name or item.path.parameter
    desc = item.parameter_description or item.file_description or "支撑该 SWAT 分析需求"
    return f"{item.path.file} 中的 {item.path.parameter}（{label}），用于{desc}"


def _tuple_role_phrase(item: PlannedTuple) -> str:
    label = item.parameter_full_name or item.path.parameter
    description = item.parameter_description or item.file_description or "支撑对应的 SWAT 分析"
    if item.path.file.startswith("OUTPUT."):
        return f"可以直接从 {item.path.file} 中提取 {item.path.parameter}（{label}），作为{description}的结果指标"
    return f"需要先查看 {item.path.file} 中的 {item.path.parameter}（{label}），因为它对应{description}的关键配置"


def _opening_for_style(plan: GenerationPlan) -> str:
    if plan.user_style == "模型校准对比":
        return "要回答这个问题，建议先把相关配置项和响应结果对应起来。"
    if plan.user_style == "流域治理成效评估":
        return "如果要判断这类治理措施是否有效，需要同时看过程响应和结果指标。"
    if plan.user_style == "论文复现实验":
        return "做这类复现实验时，通常要先明确关键输入，再提取对应输出结果。"
    if plan.user_style == "工程设计基础分析":
        return "这类分析通常要先锁定直接反映工程条件的关键参数，再结合结果项判断。"
    return "这个问题可以直接落到几个关键的 SWAT 文件和参数上来回答。"


def _closing_for_difficulty(plan: GenerationPlan) -> str:
    if plan.difficulty == "Easy":
        return "把这些字段提出来后，基本就能直接回答用户的问题。"
    if plan.difficulty == "Medium":
        return "把这些信息结合起来，就能完成对应的过程分析或对比判断。"
    return "把这些输入与输出信息联合起来，才能完整回答这种综合性业务问题。"


def render_natural_answer(plan: GenerationPlan) -> str:
    if not plan.tuples:
        return "这个问题暂时没有匹配到可直接回答的 SWAT 文件和参数。"

    primary = [_tuple_role_phrase(item) for item in plan.tuples[:3]]
    secondary = [_tuple_role_phrase(item) for item in plan.tuples[3:6]]
    answer_parts = [_opening_for_style(plan), f"可以先从这些关键项入手：{'；'.join(primary)}。"]
    if secondary:
        answer_parts.append(f"如果要把回答补充完整，还可以继续结合{'；'.join(secondary)}。")
    if len(plan.tuples) > 6:
        answer_parts.append("其余相关项可以作为补充指标继续展开分析。")
    answer_parts.append(_closing_for_difficulty(plan))
    return "".join(answer_parts)


def render_answer_from_sample(sample: Mapping[str, Any], catalog: QAGenerationCatalog) -> str:
    details: List[str] = []
    for entry in sample.get("ground_truth_paths", []):
        if not isinstance(entry, Mapping):
            continue
        file_name = normalize_file_name(entry.get("file"))
        parameter = normalize_param_code(entry.get("parameter"))
        record = catalog.parameters.get((file_name, parameter))
        file_record = catalog.files.get(file_name)
        if record is None:
            continue
        label = safe_text(record.attributes.get("full_name")) or record.code
        desc = safe_text(record.attributes.get("description")) or safe_text(file_record.attributes.get("description") if file_record else "")
        if file_name.startswith("OUTPUT."):
            details.append(f"可以直接从 {file_name} 中提取 {record.code}（{label}），作为{desc or '相关过程'}的结果指标")
        else:
            details.append(f"需要先查看 {file_name} 中的 {record.code}（{label}），因为它对应{desc or '相关过程'}的关键配置")

    if not details:
        return "这个问题对应的 SWAT 信息需要结合相关文件和参数进一步分析。"
    primary = "；".join(details[:3])
    secondary = "；".join(details[3:6])
    parts = ["这个问题可以这样回答：先从以下关键项入手，", primary, "。"]
    if secondary:
        parts.extend(["如果还需要补充分析，可以再结合", secondary, "。"])
    if len(details) > 6:
        parts.append("其余相关项可继续作为补充指标。")
    parts.append("把这些信息结合起来，就能支撑对应的业务判断。")
    return "".join(parts)


def build_sample_record(query_id: str, plan: GenerationPlan, nl_query: str, nl_answer: str) -> Dict[str, Any]:
    return {
        "query_id": query_id,
        "nl_query": nl_query.strip(),
        "nl_answer": nl_answer.strip(),
        "difficulty": plan.difficulty,
        "ground_truth_paths": [item.path.as_dict() for item in plan.tuples],
    }


def _normalize_query_signature(text: str) -> str:
    return re.sub(r"\s+", "", safe_text(text)).strip().lower()


def _looks_like_placeholder_text(text: str) -> bool:
    normalized = safe_text(text).strip()
    if not normalized:
        return True
    lower = normalized.lower()
    if lower in PLACEHOLDER_TEXTS:
        return True
    compact = re.sub(r"[\s\"'“”‘’`·,，。；;：:!?！？….\-_/\\()（）\[\]{}]+", "", lower)
    if not compact:
        return True
    if compact in PLACEHOLDER_TEXTS:
        return True
    if re.fullmatch(r"[.。…·_\-~]+", normalized):
        return True
    return False


def validate_sample_record(
    sample: Mapping[str, Any],
    catalog: QAGenerationCatalog,
    existing_query_signatures: Set[str],
    existing_path_signature_counts: Mapping[Tuple[Tuple[str, str], ...], int],
) -> None:
    nl_query = safe_text(sample.get("nl_query")).strip()
    nl_answer = safe_text(sample.get("nl_answer")).strip()
    difficulty = safe_text(sample.get("difficulty"))
    paths = sample.get("ground_truth_paths", [])
    if not nl_query:
        raise ValueError("nl_query is empty.")
    if not nl_answer:
        raise ValueError("nl_answer is empty.")
    if _looks_like_placeholder_text(nl_query):
        raise ValueError("nl_query looks like placeholder text.")
    if _looks_like_placeholder_text(nl_answer):
        raise ValueError("nl_answer looks like placeholder text.")
    if difficulty not in DIFFICULTY_SEQUENCE:
        raise ValueError(f"Unsupported difficulty: {difficulty}")
    if not isinstance(paths, list) or not paths:
        raise ValueError("ground_truth_paths must be a non-empty list.")
    if len(paths) > 10:
        raise ValueError("ground_truth_paths must not exceed 10 items.")

    canonical_paths: List[Tuple[str, str]] = []
    for entry in paths:
        if not isinstance(entry, Mapping):
            raise ValueError("Each ground_truth_paths entry must be an object.")
        file_name = normalize_file_name(entry.get("file"))
        parameter = normalize_param_code(entry.get("parameter"))
        if (file_name, parameter) not in catalog.parameters:
            raise ValueError(f"Unknown tuple path: {(file_name, parameter)}")
        canonical_paths.append((file_name, parameter))

    query_signature = _normalize_query_signature(nl_query)
    path_signature = tuple(sorted(canonical_paths))
    if query_signature in existing_query_signatures:
        raise ValueError("Duplicate nl_query detected.")
    if existing_path_signature_counts.get(path_signature, 0) >= MAX_PATH_SIGNATURE_REPEATS:
        raise ValueError(
            f"Duplicate ground_truth_paths signature detected (limit={MAX_PATH_SIGNATURE_REPEATS})."
        )


def next_query_id(existing_items: Sequence[Mapping[str, Any]]) -> int:
    max_id = 0
    for item in existing_items:
        text = safe_text(item.get("query_id"))
        match = re.match(r"Q_(\d+)", text)
        if match:
            max_id = max(max_id, int(match.group(1)))
    return max_id + 1


def load_existing_generation_output(output_path: Path, seed_dataset_path: Optional[Path]) -> List[Dict[str, Any]]:
    if output_path.exists():
        return json.loads(output_path.read_text(encoding="utf-8"))
    if seed_dataset_path and seed_dataset_path.exists():
        return json.loads(seed_dataset_path.read_text(encoding="utf-8"))
    return []


def _write_dataset_snapshot(output_path: Path, items: Sequence[Mapping[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(list(items), ensure_ascii=False, indent=2), encoding="utf-8")


def _contains_output_path(sample: Mapping[str, Any]) -> bool:
    return any(
        isinstance(entry, Mapping) and normalize_file_name(entry.get("file")).startswith("OUTPUT.")
        for entry in sample.get("ground_truth_paths", [])
    )


def _clean_existing_items(
    items: Sequence[Dict[str, Any]],
    catalog: QAGenerationCatalog,
) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    for item in items:
        nl_query = safe_text(item.get("nl_query")).strip()
        if _looks_like_placeholder_text(nl_query):
            LOGGER.warning("Dropping existing sample %r because nl_query is placeholder text.", item.get("query_id"))
            continue
        nl_answer = safe_text(item.get("nl_answer")).strip()
        if _looks_like_placeholder_text(nl_answer):
            item["nl_answer"] = render_answer_from_sample(item, catalog)
        cleaned.append(item)
    return cleaned


def generate_dataset(
    kg_path: Path,
    manual_path: Path,
    output_path: Path,
    provider_configs: Sequence[GenerationProviderConfig],
    seed_dataset_path: Optional[Path] = None,
    num_samples: int = 30,
    seed: int = 42,
    temperature: float = 0.8,
    max_paths: int = 10,
    max_attempts_per_sample: int = 5,
    client_factory: Optional[Callable[[GenerationProviderConfig], OpenAI]] = None,
) -> List[Dict[str, Any]]:
    catalog = QAGenerationCatalog.from_sources(kg_path=kg_path, manual_path=manual_path)
    seed_examples = load_qa_dataset(seed_dataset_path) if seed_dataset_path and seed_dataset_path.exists() else []
    existing_items = _clean_existing_items(
        load_existing_generation_output(output_path=output_path, seed_dataset_path=seed_dataset_path),
        catalog=catalog,
    )
    for item in existing_items:
        if _looks_like_placeholder_text(item.get("nl_answer")):
            item["nl_answer"] = render_answer_from_sample(item, catalog)
    query_signatures = {
        _normalize_query_signature(item.get("nl_query"))
        for item in existing_items
        if safe_text(item.get("nl_query")).strip()
    }
    path_signature_counts: Counter[Tuple[Tuple[str, str], ...]] = Counter(
        tuple(
            sorted(
                (
                    normalize_file_name(entry.get("file")),
                    normalize_param_code(entry.get("parameter")),
                )
                for entry in item.get("ground_truth_paths", [])
                if isinstance(entry, Mapping)
            )
        )
        for item in existing_items
    )

    router = ChatClientRouter(provider_configs=provider_configs, client_factory=client_factory)
    rng = random.Random(seed)
    next_id = next_query_id(existing_items)
    generated_items: List[Dict[str, Any]] = list(existing_items)
    _write_dataset_snapshot(output_path, generated_items)

    for sample_index in range(num_samples):
        difficulty = DIFFICULTY_SEQUENCE[sample_index % len(DIFFICULTY_SEQUENCE)]
        current_output_ratio = 0.0
        if generated_items:
            output_count = sum(1 for item in generated_items if _contains_output_path(item))
            current_output_ratio = output_count / len(generated_items)
        require_output = difficulty in {"Medium", "Hard"} or current_output_ratio < 0.45
        LOGGER.info("Generating sample %d/%d with difficulty=%s", sample_index + 1, num_samples, difficulty)
        last_error: Exception | None = None
        for attempt in range(max_attempts_per_sample):
            plan = catalog.sample_plan(
                difficulty=difficulty,
                rng=rng,
                max_paths=max_paths,
                require_output=require_output,
            )
            prompt = build_generation_prompt(plan=plan, seed_examples=seed_examples)
            try:
                result = router.chat_json(
                    prompt=prompt,
                    temperature=temperature,
                    start_index=(sample_index + attempt) % len(provider_configs),
                )
                if _looks_like_placeholder_text(result.nl_query):
                    raise ValueError("Model returned placeholder nl_query.")
                answer_text = result.nl_answer
                if _looks_like_placeholder_text(answer_text):
                    answer_text = render_natural_answer(plan)
                sample = build_sample_record(
                    query_id=f"Q_{next_id:04d}",
                    plan=plan,
                    nl_query=result.nl_query,
                    nl_answer=answer_text,
                )
                validate_sample_record(
                    sample=sample,
                    catalog=catalog,
                    existing_query_signatures=query_signatures,
                    existing_path_signature_counts=path_signature_counts,
                )
                generated_items.append(sample)
                query_signatures.add(_normalize_query_signature(sample["nl_query"]))
                path_signature_counts.update(
                    [
                        tuple(
                            sorted(
                                (normalize_file_name(item["file"]), normalize_param_code(item["parameter"]))
                                for item in sample["ground_truth_paths"]
                            )
                        )
                    ]
                )
                next_id += 1
                LOGGER.info(
                    "Generated %s via provider=%s model=%s",
                    sample["query_id"],
                    result.provider,
                    result.model,
                )
                _write_dataset_snapshot(output_path, generated_items)
                break
            except Exception as exc:
                last_error = exc
                LOGGER.warning(
                    "Sample generation attempt %d/%d failed for difficulty=%s: %s",
                    attempt + 1,
                    max_attempts_per_sample,
                    difficulty,
                    exc,
                )
        else:
            raise RuntimeError(f"Failed to generate sample for difficulty={difficulty}") from last_error
    return generated_items
