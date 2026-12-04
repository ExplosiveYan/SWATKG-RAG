from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from openai import OpenAI

from swat_qa.client import create_chat_client
from swat_qa.generation import QAGenerationCatalog, render_answer_from_sample
from swat_qa.text import parse_llm_json, safe_text

LOGGER = logging.getLogger(__name__)

ANSWER_SYSTEM_PROMPT = """
你是 SWAT 业务问答助手。
请根据用户问题和给定的 SWAT 文件-参数信息，生成一条自然、专业、像真实问答系统的中文回答。

要求：
1. 回答要直接回应用户问题，不要解释你是如何生成答案的。
2. 可以自然提到相关文件和参数，但不要机械照抄列表。
3. 不要编造任何具体数值、模拟结果或趋势结论。
4. 只说明应查看哪些 SWAT 文件和参数，以及这些信息能支撑什么判断。
5. 输出必须是严格 JSON：{"nl_answer":"..."}
6. 严禁输出占位内容，例如 "...", "……", "TBD", "待补充"。
""".strip()


def parse_provider_specs(values: Sequence[str]) -> List[tuple[str, str]]:
    specs: List[tuple[str, str]] = []
    for value in values:
        provider, sep, model = value.partition(":")
        provider = provider.strip()
        model = model.strip()
        if not sep or not provider or not model:
            raise ValueError(f"Invalid provider spec: {value}. Expected provider:model")
        specs.append((provider, model))
    if not specs:
        raise ValueError("At least one provider:model pair is required.")
    return specs


def looks_like_placeholder_text(text: Any) -> bool:
    normalized = safe_text(text).strip()
    if not normalized:
        return True
    lowered = normalized.lower()
    placeholders = {"...", "…", "……", "..", "tbd", "todo", "待补充", "待填写", "略", "省略"}
    if lowered in placeholders:
        return True
    compact = "".join(ch for ch in lowered if ch not in " \t\r\n\"'`“”‘’.,，。；;：:!?！？…-_~/\\()（）[]{}")
    if not compact:
        return True
    return compact in placeholders


def build_answer_prompt(item: Mapping[str, Any], catalog: QAGenerationCatalog) -> str:
    lines: List[str] = []
    for idx, entry in enumerate(item.get("ground_truth_paths", []), start=1):
        if not isinstance(entry, Mapping):
            continue
        file_name = safe_text(entry.get("file"))
        parameter = safe_text(entry.get("parameter"))
        record = catalog.parameters.get((file_name, parameter.upper()))
        if record is None:
            record = catalog.parameters.get((file_name, parameter))
        full_name = safe_text(record.attributes.get("full_name")) if record else ""
        description = safe_text(record.attributes.get("description")) if record else ""
        lines.append(
            f"{idx}. 文件={file_name}；参数={parameter}；参数全称={full_name or '无'}；参数说明={description or '无'}"
        )

    return (
        f"用户问题：{safe_text(item.get('nl_query'))}\n"
        f"难度：{safe_text(item.get('difficulty'))}\n"
        "相关 SWAT 文件与参数：\n"
        + "\n".join(lines)
        + "\n\n请基于以上信息生成自然中文回答。"
    )


def generate_llm_answer(
    item: Mapping[str, Any],
    catalog: QAGenerationCatalog,
    provider_specs: Sequence[tuple[str, str]],
    clients: Dict[str, OpenAI],
    temperature: float,
) -> str:
    prompt = build_answer_prompt(item, catalog)
    last_error: Exception | None = None

    for provider, model in provider_specs:
        key = f"{provider}:{model}"
        client = clients.get(key)
        if client is None:
            client = create_chat_client(provider=provider, api_key=None, base_url=None)
            clients[key] = client
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            payload = parse_llm_json(response.choices[0].message.content)
            answer = safe_text(payload.get("nl_answer")).strip()
            if looks_like_placeholder_text(answer):
                raise ValueError("LLM returned placeholder nl_answer.")
            return answer
        except Exception as exc:
            last_error = exc
            LOGGER.warning(
                "Failed to generate answer for %s via provider=%s model=%s: %s",
                safe_text(item.get("query_id")),
                provider,
                model,
                exc,
            )

    raise RuntimeError(f"All providers failed for {safe_text(item.get('query_id'))}.") from last_error


def write_snapshot(output_path: Path, items: Sequence[Mapping[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(list(items), ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Add natural nl_answer fields to a SWAT QA dataset with LLMs.")
    parser.add_argument("--input", type=Path, default=Path("dataset/swat_qa_dataset_golden.json"))
    parser.add_argument("--kg", type=Path, default=Path("dataset/swat_kg.json"))
    parser.add_argument("--manual", type=Path, default=Path("dataset/SWAT输入输出手册.md"))
    parser.add_argument("--output", type=Path, default=Path("dataset/swat_qa_dataset_golden_with_answers.json"))
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing nl_answer fields.")
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["glm:glm-5", "minimax:MINIMAX-2.7"],
        help="One or more provider:model pairs, e.g. glm:glm-5 minimax:MINIMAX-2.7",
    )
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N samples; 0 means all.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    catalog = QAGenerationCatalog.from_sources(kg_path=args.kg, manual_path=args.manual)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    provider_specs = parse_provider_specs(args.providers)
    clients: Dict[str, OpenAI] = {}

    total = len(data) if args.limit <= 0 else min(args.limit, len(data))
    updated = 0
    fallback_used = 0
    processed = 0
    write_snapshot(args.output, data)

    for idx, item in enumerate(data):
        if args.limit > 0 and idx >= args.limit:
            break
        existing_answer = safe_text(item.get("nl_answer")).strip()
        if not args.overwrite and not looks_like_placeholder_text(existing_answer):
            processed += 1
            if processed % 20 == 0 or processed == total:
                LOGGER.info("Answer generation progress: %d/%d", processed, total)
            continue

        try:
            item["nl_answer"] = generate_llm_answer(
                item=item,
                catalog=catalog,
                provider_specs=provider_specs,
                clients=clients,
                temperature=args.temperature,
            )
        except Exception as exc:
            LOGGER.warning("Falling back to template answer for %s: %s", safe_text(item.get("query_id")), exc)
            item["nl_answer"] = render_answer_from_sample(item, catalog)
            fallback_used += 1

        updated += 1
        processed += 1
        write_snapshot(args.output, data)
        if processed % 10 == 0 or processed == total:
            LOGGER.info("Answer generation progress: %d/%d", processed, total)

    print(f"Wrote {len(data)} samples to {args.output}")
    print(f"Updated nl_answer for {updated} samples")
    print(f"Template fallback used for {fallback_used} samples")


if __name__ == "__main__":
    main()
