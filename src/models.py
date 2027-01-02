"""Small CPU classifiers over cached, L2-normalised embeddings."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .encode import CONTROL_KEYS


def targets(rows, labels):
    if any(row["labels"] is None for row in rows):
        raise ValueError("Unlabelled rows cannot be training targets")
    return np.array([[label in r["labels"] for label in labels] for r in rows], dtype=bool)


def inputs(features, controls):
    image = features["image"]
    text = features["uniform"]
    blocks = {"image": image, "_late_text": text, "early": np.column_stack((image, text))}
    variants = ("guided", *CONTROL_KEYS) if controls else ("guided",)
    for key in variants:
        blocks[key] = np.column_stack((image, features[key]))
    return {name: torch.as_tensor(x, dtype=torch.float32) for name, x in blocks.items()}


def build_head(d, params):
    return nn.Sequential(
        nn.Linear(d, params["hidden"]),
        nn.ReLU(),
        nn.Dropout(params["dropout"]),
        nn.Linear(params["hidden"], 14),
    )


def fit_heads(blocks, y, indices, params, seed):
    heads = {}
    labels = torch.as_tensor(y, dtype=torch.float32)
    for name, x in blocks.items():
        # Equal-dimensional early fusion variants have identical initial states and batches.
        torch.manual_seed(seed)
        head = build_head(x.shape[1], params)
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
        )
        loss_fn = nn.BCEWithLogitsLoss()
        train_ids = torch.as_tensor(indices, dtype=torch.long)
        for _ in range(params["epochs"]):
            order = train_ids[torch.randperm(len(train_ids))]
            for ids in order.split(params["batch_size"]):
                loss = loss_fn(head(x[ids]), labels[ids])
                if not torch.isfinite(loss):
                    raise ValueError(f"{name}: non-finite loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        heads[name] = head.eval()
    return heads


@torch.inference_mode()
def probabilities(heads, blocks, indices):
    return {name: head(blocks[name][indices]).sigmoid().numpy() for name, head in heads.items()}


def combine(raw, alpha):
    public = {key: value for key, value in raw.items() if not key.startswith("_")}
    public["late"] = alpha * raw["image"] + (1 - alpha) * raw["_late_text"]
    return public
