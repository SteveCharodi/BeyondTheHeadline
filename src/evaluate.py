"""Local Micro/Macro F1, threshold selection and paired error analysis."""

from __future__ import annotations

import numpy as np

from .common import read_json, write_json, write_rows
from .models import combine


def counts(y, pred, include_none):
    if include_none:
        y = np.column_stack((y, ~y.any(axis=1)))
        pred = np.column_stack((pred, ~pred.any(axis=1)))
    tp = np.sum(y & pred, axis=0)
    return tp, y.sum(axis=0), pred.sum(axis=0)


def micro_f1(y, pred, include_none):
    tp, real, assigned = counts(y, pred, include_none)
    return float(2 * tp.sum() / max(1, real.sum() + assigned.sum()))


def metrics(y, pred, labels, include_none):
    tp, real, assigned = counts(y, pred, include_none)
    f1 = 2 * tp / np.maximum(1, real + assigned)
    classes = labels + (["None"] if include_none else [])
    empty = ~y.any(axis=1)
    return {
        "micro_f1": micro_f1(y, pred, include_none),
        "macro_f1": float(f1.mean()),
        "micro_f1_14": micro_f1(y, pred, False),
        "macro_f1_14": float(f1[:14].mean()),
        "empty_count": int(empty.sum()),
        "empty_false_positive_rate": float(pred[empty].any(axis=1).mean()) if empty.any() else None,
        "per_class": {
            name: {"f1": float(f1[i]), "support": int(real[i]), "predicted": int(assigned[i])}
            for i, name in enumerate(classes)
        },
    }


def select(y, raw, settings):
    """One global threshold per public model. Never touch dev/test predictions."""
    chosen = {}
    for model in combine(raw, 0.5):
        alphas = settings["image_weights"] if model == "late" else [0.5]
        candidates = []
        for alpha in alphas:
            probs = combine(raw, alpha)[model]
            for t in settings["thresholds"]:
                score = micro_f1(y, probs >= t, settings["include_none"])
                candidates.append((score, -abs(t - 0.5), -abs(alpha - 0.5), t, alpha))
        _, _, _, t, alpha = max(candidates)
        chosen[model] = {"threshold": t}
        if model == "late":
            chosen[model]["alpha"] = alpha
    return chosen


def frame_names(mask, labels):
    return [label for label, yes in zip(labels, mask) if yes]


def compare_rows(rows, y, predictions, labels):
    for i, row in enumerate(rows):
        baseline = predictions["image"][i]
        yield {
            "sample_id": row["sample_id"],
            "fold": row["fold"],
            "gold": row["labels"],
            "predicted": {k: frame_names(p[i], labels) for k, p in predictions.items()},
            "changes_vs_image": {
                k: {
                    "recovered": frame_names(p[i] & ~baseline & y[i], labels),
                    "new_false_positives": frame_names(p[i] & ~baseline & ~y[i], labels),
                    "lost": frame_names(~p[i] & baseline & y[i], labels),
                }
                for k, p in predictions.items()
                if k != "image"
            },
        }


def report(rows, y, probs, labels, tuning, include_none, folder, title, shuffled=None):
    predictions = {k: p >= tuning[k]["threshold"] for k, p in probs.items()}
    table = {k: metrics(y, p, labels, include_none) for k, p in predictions.items()}
    if shuffled:
        for name, values in shuffled.items():
            scores = [micro_f1(y, p >= tuning[name]["threshold"], include_none) for p in values]
            table[name]["shuffled"] = {
                "repeats": len(scores),
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)),
                "delta": table[name]["micro_f1"] - float(np.mean(scores)),
            }
    write_json(
        folder / "metrics.json",
        {"scope": title, "n": len(rows), "include_none": include_none, "models": table},
    )
    write_rows(folder / "errors.jsonl", compare_rows(rows, y, predictions, labels))
    lines = [
        f"# {title}",
        "",
        f"{len(rows)} samples · Local scorer · Include None = {include_none}",
        "",
        "| Model | Micro-F1 | Macro-F1 | Empty FP rate | Threshold | Image weight |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, data in table.items():
        rate = data["empty_false_positive_rate"]
        rate = "n/a" if rate is None else f"{rate:.3f}"
        lines.append(
            f"| {k} | {data['micro_f1']:.4f} | {data['macro_f1']:.4f} | {rate} "
            f"| {tuning[k]['threshold']:.2f} | {tuning[k].get('alpha', '—')} |"
        )
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{title} -> {folder}/summary.md")
    return table


def evaluate(rows, labels, out):
    settings = read_json(out / "selection.json")
    with np.load(out / "oof.npz", allow_pickle=False) as data:
        if data["ids"].tolist() != [r["sample_id"] for r in rows]:
            raise ValueError("OOF IDs do not match the manifest")
        y = data["gold"]
        probs = {k: data[k] for k in settings["models"]}
        shuffled = {k: data["shuffle_" + k] for k in ("early", "late") if "shuffle_" + k in data}
    trial = settings["mode"] == "trial"
    title = "TRIAL — pipeline check only" if trial else "Training folds — internal model selection"
    return report(
        rows,
        y,
        probs,
        labels,
        settings["models"],
        settings["include_none"],
        out / "oof",
        title,
        shuffled,
    )
