"""
Compatibility entrypoint for the refactored SWAT QA project.

The implementation now lives under `swat_qa/`.
"""

from swat_qa import SWATQAPredictor, compute_metric_bundle, load_qa_dataset, main, normalize_param_code

_compute_metric_bundle = compute_metric_bundle

__all__ = [
    "SWATQAPredictor",
    "_compute_metric_bundle",
    "load_qa_dataset",
    "main",
    "normalize_param_code",
]


if __name__ == "__main__":
    main()
