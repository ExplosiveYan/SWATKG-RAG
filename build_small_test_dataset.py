from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


def allocate_counts(labels: List[str], total_size: int) -> Dict[str, int]:
    counts = Counter(labels)
    total = sum(counts.values())
    raw_targets = {label: total_size * count / total for label, count in counts.items()}
    base = {label: math.floor(target) for label, target in raw_targets.items()}
    remainder = total_size - sum(base.values())

    ranked = sorted(
        counts.keys(),
        key=lambda label: (raw_targets[label] - base[label], counts[label], label),
        reverse=True,
    )
    for label in ranked[:remainder]:
        base[label] += 1
    return base


def build_subset(
    input_path: Path,
    output_path: Path,
    sample_size: int,
    seed: int,
) -> None:
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if sample_size > len(data):
        raise ValueError(f"sample_size={sample_size} exceeds dataset size {len(data)}")

    difficulty_labels = [str(item.get("difficulty", "Unknown")) for item in data]
    target_counts = allocate_counts(difficulty_labels, sample_size)

    grouped: Dict[str, List[tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx, item in enumerate(data):
        grouped[str(item.get("difficulty", "Unknown"))].append((idx, item))

    rng = random.Random(seed)
    selected: List[tuple[int, Dict[str, Any]]] = []
    for difficulty, items in grouped.items():
        target = target_counts.get(difficulty, 0)
        if target == 0:
            continue
        sampled = rng.sample(items, target)
        selected.extend(sampled)

    selected.sort(key=lambda item: item[0])
    subset = [item for _, item in selected]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(subset, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {len(subset)} samples to {output_path}")
    print("Difficulty distribution:", Counter(item.get("difficulty", "Unknown") for item in subset))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a small stratified SWAT QA test dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("dataset/swat_qa_dataset.json"),
        help="Path to the full SWAT QA dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/swat_qa_dataset_small_100.json"),
        help="Path to write the sampled subset.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10,
        help="Number of samples to keep in the subset.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling.",
    )
    args = parser.parse_args()

    build_subset(
        input_path=args.input,
        output_path=args.output,
        sample_size=args.sample_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
