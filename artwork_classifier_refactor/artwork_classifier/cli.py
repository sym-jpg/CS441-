"""Command line: python -m artwork_classifier prepare | smoke | train | predict"""
import argparse
import json
from pathlib import Path

from .config import (DEFAULT_MANIFEST, DEFAULT_MODEL, DEFAULT_PROVENANCE, DEFAULT_PROVISIONAL_SPLIT)
from .data.partition import SplitApprovalError


def parse_gamma(value):
    """'scale', 'auto' or a positive float."""
    if value in {"scale", "auto"}:
        return value
    gamma = float(value)
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    return gamma


def build_parser():
    parser = argparse.ArgumentParser(description="CPU PCA + SVM baseline")
    parser.add_argument("command", choices=["prepare", "smoke", "train", "predict"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--split", type=Path, default=DEFAULT_PROVISIONAL_SPLIT)
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--components", type=int, default=100)
    parser.add_argument("--kernel", choices=["linear", "rbf"], default="linear")
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--gamma", default="scale")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--image", type=Path)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.gamma = parse_gamma(args.gamma)
    except ValueError:
        parser.error("gamma must be scale, auto, or a positive number")
    root = args.root.resolve()
    manifest, split, model = (root / p for p in (args.manifest, args.split, args.model))

    if args.command == "prepare":
        from .data.prepare import prepare_dataset
        provenance = root / args.provenance if args.provenance else root / DEFAULT_PROVENANCE
        if args.provenance and not provenance.exists():
            parser.error(f"Provenance file not found: {provenance}")
        print(json.dumps(prepare_dataset(root, manifest, split, provenance), indent=2))
    elif args.command == "predict":
        if args.image is None:
            parser.error("predict requires --image")
        from .models.pipeline import predict_image
        print(json.dumps(predict_image(model, root / args.image), indent=2))
    else:
        from .experiments.baseline import run_baseline
        try:
            metrics, timings = run_baseline(root, manifest, split, model, args.command == "smoke",
                                            args.components, args.kernel, args.c, args.gamma)
        except SplitApprovalError as error:
            parser.error(str(error))
        print(json.dumps(metrics, indent=2))
        print(json.dumps(timings, indent=2))
