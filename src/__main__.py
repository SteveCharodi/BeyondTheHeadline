"""Run from the repository root with python -m src run."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from .common import digest, read_json, read_labels, read_rows, read_yaml
from .prepare import prepare


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="SemEval Task 9, English Subtask 2a")
    parser.add_argument(
        "stage", choices=("run", "prepare", "encode", "train", "evaluate", "predict")
    )
    parser.add_argument(
        "--data", type=Path, default=Path("configs/trial.yaml"), help="Dataset YAML"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--checkpoint", type=Path, help="Fitted heads.pt for inference")
    parser.add_argument("--offline", action="store_true", help="Only load locally cached encoders")
    parser.add_argument("--refresh", action="store_true", help="Recompute features")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Override encoder device")
    parser.add_argument(
        "--text-encoder",
        choices=("minilm", "modernbert"),
        help="Use independent MiniLM sentences or contextual ModernBERT sentences",
    )
    return parser.parse_args(argv)


def validate(dataset, cfg):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", dataset["name"]):
        raise ValueError("Invalid run name")
    mode = dataset["mode"]
    if mode not in ("trial", "experiment", "inference"):
        raise ValueError("Expected trial, experiment or inference mode")
    if (mode == "trial") != (dataset["name"] == "trial"):
        raise ValueError("The output name 'trial' is reserved for trial mode")
    training = cfg["training"]
    if min(training["hidden"], training["epochs"], training["batch_size"], training["lr"]) <= 0:
        raise ValueError("Training sizes and learning rate must be positive")
    ev = cfg["evaluation"]
    for field in ("thresholds", "image_weights"):
        if not ev[field] or not all(0 <= v <= 1 for v in ev[field]):
            raise ValueError(f"{field} must have values in [0, 1]")
    if ev["shuffle_repeats"] < 0:
        raise ValueError("shuffle_repeats cannot be negative")


def main(argv=None):
    args = parse_args(argv)
    dataset, cfg = read_yaml(args.data), read_yaml(args.config)
    if args.device:
        cfg["encoder"]["device"] = args.device
    if args.text_encoder:
        cfg["encoder"]["text_encoder"] = args.text_encoder
    validate(dataset, cfg)
    text_encoder = cfg["encoder"].get("text_encoder", "minilm")
    if text_encoder not in ("minilm", "modernbert"):
        raise ValueError("Choose minilm or modernbert for encoder.text_encoder")
    # Keep the original MiniLM outputs and checkpoints intact across experiments.
    suffix = "_modernbert" if text_encoder == "modernbert" else ""
    out = Path("outputs") / (dataset["name"] + suffix)
    mode = dataset["mode"]
    labels = read_labels(dataset["labels"])
    if mode == "inference" and args.stage in ("train", "evaluate"):
        raise ValueError("Use predict for held-out data")
    if mode == "inference" and args.stage in ("run", "predict") and not args.checkpoint:
        raise ValueError(f"Inference needs --checkpoint outputs/english{suffix}/heads.pt")
    if args.checkpoint and args.stage not in ("predict", "run"):
        raise ValueError("--checkpoint applies only to prediction")
    if args.checkpoint and args.stage == "run" and mode != "inference":
        raise ValueError("Use mode: inference or the predict stage to load a checkpoint")
    if mode == "trial":
        print("TRIAL ONLY: five English examples for pipeline checks. Do not report these scores.")
    if args.stage in ("prepare", "encode", "run"):
        rows = prepare(dataset, cfg, labels, out)
    else:
        saved = read_json(out / "settings.json")
        if (
            saved["data"] != dataset
            or saved["labels"] != labels
            or any(saved["experiment"][k] != cfg[k] for k in ("seed", "folds"))
        ):
            raise ValueError("Split or label settings changed. Run prepare again.")
        rows = read_rows(out / "manifest.jsonl")
    if args.stage == "prepare":
        return

    from .train import train, training_rows
    from .evaluate import evaluate
    from .review import render_review
    from .encode import encode, feature_spec, load_features

    if args.stage == "evaluate":
        selected = read_json(out / "selection.json")
        if selected["features"] != feature_spec(cfg):
            raise ValueError("Text features changed. Rerun encode and train before evaluating.")
        if selected["train_hash"] != digest(training_rows(rows)) or selected["labels"] != labels:
            raise ValueError("Training manifest changed. Rerun train first.")
        evaluate(training_rows(rows), labels, out)
        render_review(training_rows(rows), out)
        return

    import torch
    from .predict import predict

    torch.set_num_threads(1)
    if args.stage in ("run", "encode"):
        features = encode(rows, cfg, out, offline=args.offline, refresh=args.refresh)
    else:
        features = load_features(rows, cfg)
    if args.stage == "encode":
        return
    if args.stage in ("run", "train") and mode != "inference":
        train(rows, features, labels, cfg, mode, out)
        evaluate(training_rows(rows), labels, out)
        render_review(training_rows(rows), out)
    if args.stage in ("run", "predict"):
        predict(rows, features, labels, cfg, out, args.checkpoint or out / "heads.pt")


if __name__ == "__main__":
    main()
