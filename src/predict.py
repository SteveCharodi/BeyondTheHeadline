"""Restore a fitted checkpoint without re-tuning and export SemEval prediction files."""

from __future__ import annotations

from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from .common import write_json
from .encode import feature_spec
from .evaluate import frame_names, report
from .models import build_head, combine, inputs, probabilities, targets
from .train import subset


def export(rows, mask, labels, path, *, archive=True):
    if len(mask) != len(rows) or len({r["image_name"] for r in rows}) != len(rows):
        raise ValueError("Expected exactly one prediction per image")
    lines = []
    for row, vector in zip(rows, mask):
        names = frame_names(vector, labels)
        lines.append(row["image_name"] + "\t" + "\t".join(names) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    if archive:
        with ZipFile(path.with_suffix(".zip"), "w", ZIP_DEFLATED) as z:
            z.write(path, arcname=path.name)


def predict(rows, features, labels, config, out, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["features"] != feature_spec(config) or state["labels"] != labels:
        raise ValueError("Checkpoint uses different encoders, text settings, seed or label order")
    trial = state["mode"] == "trial"
    if trial != all(r["split"] == "trial" for r in rows):
        raise ValueError("Cannot mix demonstration checkpoints with real datasets")
    settings, choices = state["training"], state["models"]
    seen_imgs = set(state["seen_images"])
    seen_texts = set(state["seen_articles"])
    processed = []
    for split in ("trial", "dev", "test"):
        ids = [i for i, row in enumerate(rows) if row["split"] == split]
        if not ids:
            continue
        block = [rows[i] for i in ids]
        if not trial and any(
            r["image_hash"] in seen_imgs or r["article_hash"] in seen_texts for r in block
        ):
            raise ValueError(
                f"{split} overlaps checkpoint training data. Prepare all splits together and refit."
            )
        folder = out / "predictions" / ("trial_demo" if trial else split)
        xs = inputs(subset(features, ids), settings["sentence_controls"])
        heads = {}
        for name, data in xs.items():
            head = build_head(data.shape[1], settings)
            head.load_state_dict(state["states"][name])
            heads[name] = head.eval()
        raw = probabilities(heads, xs, np.arange(len(ids)))
        probs = combine(raw, choices["late"]["alpha"])
        for name, values in probs.items():
            mask = values >= choices[name]["threshold"]
            export(block, mask, labels, folder / f"{name}.tsv", archive=not trial)
        np.savez_compressed(
            folder / "probabilities.npz", ids=[r["sample_id"] for r in block], **probs
        )
        write_json(
            folder / "settings.json",
            {
                "models": choices,
                "checkpoint": str(checkpoint),
                "demo_only": trial,
                "labels": labels,
            },
        )
        if not trial and all(r["labels"] is not None for r in block):
            report(
                block,
                targets(block, labels),
                probs,
                labels,
                choices,
                state["include_none"],
                folder,
                f"Held-out {split} — frozen thresholds",
            )
        processed.append(split)
        print(f"Predicted {len(ids)} {split} samples -> {folder}")
    if not processed:
        print("No dev/test rows. The checkpoint is ready for future inference.")
    return processed
