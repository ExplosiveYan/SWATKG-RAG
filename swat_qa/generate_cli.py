from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List

from .generation import GenerationProviderConfig, generate_dataset


def _parse_provider_specs(values: List[str]) -> List[GenerationProviderConfig]:
    configs: List[GenerationProviderConfig] = []
    for value in values:
        provider, sep, model = value.partition(":")
        provider = provider.strip()
        model = model.strip()
        if not sep or not provider or not model:
            raise ValueError(f"Invalid provider spec: {value}. Expected format provider:model")
        configs.append(GenerationProviderConfig(provider=provider, model=model))
    if not configs:
        raise ValueError("At least one provider:model pair is required.")
    return configs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate SWAT QA samples from KG + manual context.")
    parser.add_argument("--kg-path", type=Path, default=Path("dataset/swat_kg.json"))
    parser.add_argument("--manual-path", type=Path, default=Path("dataset/SWAT输入输出手册.md"))
    parser.add_argument("--seed-dataset", type=Path, default=Path("dataset/swat_qa_dataset.json"))
    parser.add_argument("--output-path", type=Path, default=Path("generated_swat_qa_dataset.json"))
    parser.add_argument("--num-samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-paths", type=int, default=10)
    parser.add_argument("--max-attempts-per-sample", type=int, default=5)
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["glm:glm-5", "minimax:MINIMAX-2.7"],
        help="One or more provider:model pairs, e.g. glm:glm-5 minimax:MINIMAX-2.7",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    provider_configs = _parse_provider_specs(args.providers)
    generated = generate_dataset(
        kg_path=args.kg_path,
        manual_path=args.manual_path,
        seed_dataset_path=args.seed_dataset,
        output_path=args.output_path,
        provider_configs=provider_configs,
        num_samples=args.num_samples,
        seed=args.seed,
        temperature=args.temperature,
        max_paths=args.max_paths,
        max_attempts_per_sample=args.max_attempts_per_sample,
    )
    print(f"Wrote {len(generated)} samples to {args.output_path}")


if __name__ == "__main__":
    main()
