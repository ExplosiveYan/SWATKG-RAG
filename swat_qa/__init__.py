from .dataset import load_qa_dataset
from .evaluation import compute_metric_bundle
from .retrieval import SWATQAPredictor
from .text import normalize_param_code


def main(*args, **kwargs):
    from .cli import main as cli_main

    return cli_main(*args, **kwargs)


__all__ = [
    "SWATQAPredictor",
    "compute_metric_bundle",
    "load_qa_dataset",
    "main",
    "normalize_param_code",
]
