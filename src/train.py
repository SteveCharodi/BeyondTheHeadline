"""Group-fold predictions, training-only model selection and final refit."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from .common import digest, write_json
from .encode import feature_spec
from .evaluate import select
from .models import combine, fit_heads, inputs, probabilities, targets


def training_rows(rows):
    return [r for r in rows if r["fold"] is not None]


def subset(features, ids):
    return {name: x[ids] for name, x in features.items()}


def shuffled_indices(groups, rng):
    """Randomise whole validation-fold texts, forbidding same-group matches."""
    by_group = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)
    largest = max(map(len, by_group.values()))
    if largest * 2 > len(groups):
        return None
    chunks = [rng.permutation(ids) for ids in by_group.values()]
    order = np.concatenate([chunks[j] for j in rng.permutation(len(chunks))])
    shift = rng.integers(largest, len(groups) - largest + 1)
    permutation = np.empty_like(order)
    permutation[order] = np.roll(order, shift)
    return permutation


@torch.inference_mode()
def mismatch(heads, blocks, indices, permutations):
    """Shuffle uniformly pooled articles. Guided vectors depend on the paired image."""
    image = blocks["image"][indices]
    text = blocks["_late_text"][indices]
    pairs = [torch.cat((image, text[p]), dim=1) for p in permutations]
    return heads["early"](torch.stack(pairs)).sigmoid().numpy()


def train(rows, features, labels, config, mode, out):
    if mode == "inference":
        raise ValueError("An inference dataset cannot train models")
    params, settings = config["training"], config["evaluation"]
    train_ids = [i for i, row in enumerate(rows) if row["fold"] is not None]
    selected = training_rows(rows)
    y = targets(selected, labels)
    blocks = inputs(subset(features, train_ids), params["sentence_controls"])
    folds = np.array([r["fold"] for r in selected])
    raw = {name: np.empty(y.shape, dtype=np.float32) for name in blocks}
    rng = np.random.default_rng(config["seed"])
    repeats = settings["shuffle_repeats"]
    shuffled = (
        {k: np.empty((repeats, *y.shape), dtype=np.float32) for k in ("early", "_late_text")}
        if repeats
        else {}
    )
    for fold in range(config["folds"]):
        train_idx = np.flatnonzero(folds != fold)
        val_idx = np.flatnonzero(folds == fold)
        if not len(val_idx) or not len(train_idx):
            raise ValueError("Empty fold. Run prepare with an appropriate fold count")
        heads = fit_heads(blocks, y, train_idx, params, config["seed"] + fold)
        for key, probs in probabilities(heads, blocks, val_idx).items():
            raw[key][val_idx] = probs
        if shuffled:
            groups = [selected[i]["group_id"] for i in val_idx]
            perms = [shuffled_indices(groups, rng) for _ in range(repeats)]
            if any(p is None for p in perms):
                print("Skipping shuffle diagnostic: a fold has no valid cross-group permutation.")
                shuffled.clear()
            else:
                shuffled["early"][:, val_idx] = mismatch(heads, blocks, val_idx, perms)
                shuffled["_late_text"][:, val_idx] = raw["_late_text"][val_idx][np.stack(perms)]
        print(
            f"Fold {fold + 1}/{config['folds']}: train {len(train_idx)}, validation {len(val_idx)}"
        )

    choices = select(y, raw, settings)
    alpha = choices["late"]["alpha"]
    probs = combine(raw, alpha)
    if shuffled:
        probs["shuffle_early"] = shuffled["early"]
        probs["shuffle_late"] = alpha * raw["image"][None] + (1 - alpha) * shuffled["_late_text"]
    np.savez_compressed(out / "oof.npz", ids=[r["sample_id"] for r in selected], gold=y, **probs)
    metadata = {
        "models": choices,
        "include_none": settings["include_none"],
        "mode": mode,
        "labels": labels,
        "features": feature_spec(config),
        "training": params,
        "train_hash": digest(selected),
        "shuffle_enabled": bool(shuffled),
    }
    write_json(out / "selection.json", metadata)

    heads = fit_heads(blocks, y, np.arange(len(y)), params, config["seed"])
    checkpoint = {
        **metadata,
        "states": {name: h.state_dict() for name, h in heads.items()},
        "seen_images": sorted(set(r["image_hash"] for r in selected)),
        "seen_articles": sorted(set(r["article_hash"] for r in selected)),
    }
    torch.save(checkpoint, out / "heads.pt")
    print(f"Saved refitted heads and thresholds to {out}/heads.pt")
