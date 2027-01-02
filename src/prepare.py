"""Build a label-safe, grouped manifest from Subtask 2 annotations or lists."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .common import digest, write_json, write_rows


def load_image(path):
    path = Path(path)
    try:
        with Image.open(path) as im:
            if getattr(im, "is_animated", False):
                im.seek(0)
            return ImageOps.exif_transpose(im).convert("RGB")
    except UnidentifiedImageError:
        # EN_TRAIL_1.png in the official trial is actually AVIF.
        raw = path.read_bytes()
        if raw[4:12] not in (b"ftypavif", b"ftypavis"):
            raise
        from imagecodecs import avif_decode

        return Image.fromarray(avif_decode(raw)).convert("RGB")


def article_parts(path):
    text = re.sub(r"[\u200b\u200c\u2060]", "", Path(path).read_text(encoding="utf-8-sig"))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    title = ""
    if len(lines) > 1 and not lines[1]:
        title, lines = lines[0], lines[2:]
    body = "\n".join(line for line in lines if line)
    if not (body or title):
        raise ValueError(f"{path}: empty article")
    return title, body


def _lines(path):
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            yield [s.strip() for s in line.split("\t")]


def _document(root, name):
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or invalid document: {path}")
    return path


def parse_source(source, labels):
    root = Path(source["documents"])
    split = source["split"]
    annotated = "annotations" in source
    if annotated == ("list" in source):
        raise ValueError("Provide exactly one of annotations or list for each source")
    if split in {"train", "trial"} and not annotated:
        raise ValueError(f"{split} requires actual image annotations")
    pairs = {}
    if source.get("pairs"):
        for image, article in _lines(source["pairs"]):
            if image in pairs or not article:
                raise ValueError(f"Duplicate or empty pair: {image}")
            pairs[image] = article

    for name, *fields in _lines(source["annotations" if annotated else "list"]):
        if not name or (not annotated and any(fields)):
            raise ValueError(f"Invalid record in {split}: {name!r}")
        tags = [s for s in fields if s]
        if len(set(tags)) != len(tags) or set(tags) - set(labels):
            raise ValueError(f"{name}: invalid or repeated labels {tags}")
        img = _document(root, name)
        article_name = pairs[name] if source.get("pairs") else str(Path(name).with_suffix(".txt"))
        article = _document(root, article_name)
        title, body = article_parts(article)
        width, height = load_image(img).size
        yield {
            "sample_id": f"{split}/{name}",
            "image_name": name,
            "article_id": article_name,
            "split": split,
            "language": "EN",
            "image_path": img.as_posix(),
            "article_path": article.as_posix(),
            "width": width,
            "height": height,
            "labels": tags if annotated else None,
            "image_hash": digest(img.read_bytes()),
            "article_hash": digest(re.sub(r"\s+", " ", title + " " + body).strip()),
            # Pooling depends on paragraph and headline boundaries. Grouping ignores them.
            "text_hash": digest([title, body]),
            "fold": None,
        }


def group_rows(rows):
    """Union by identical article OR image, including transitive matches."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for key in ("image_hash", "article_hash"):
            j = seen.setdefault((key, row[key]), i)
            parent[find(i)] = find(j)
    for i, row in enumerate(rows):
        row["group_id"] = find(i)
    held_out = {r["group_id"] for r in rows if r["split"] in ("dev", "test")}
    for row in rows:
        row["excluded"] = row["split"] == "train" and row["group_id"] in held_out


def assign_folds(rows, labels, folds, seed):
    """Greedy grouped multilabel balance, with empty frames as a separate bin."""
    groups = defaultdict(list)
    for row in rows:
        if row["split"] in ("train", "trial") and not row["excluded"]:
            groups[row["group_id"]].append(row)
    if not 2 <= folds <= len(groups):
        raise ValueError(f"Need 2..{len(groups)} folds for the available groups, got {folds}")
    rng = np.random.default_rng(seed)
    keys = list(groups)
    rng.shuffle(keys)
    counts = []
    for k in keys:
        freq = Counter(tag for r in groups[k] for tag in r["labels"])
        counts.append(
            [freq[tag] for tag in labels]
            + [sum(not r["labels"] for r in groups[k]), len(groups[k])]
        )
    counts = np.asarray(counts, dtype=float)
    totals = np.maximum(1, counts.sum(axis=0))
    loads = np.zeros((folds, counts.shape[1]))
    priority = (counts / totals).sum(axis=1)
    for rank, i in enumerate(np.argsort(-priority, kind="stable")):
        # Minimise the increase in normalised squared deviation from each target.
        delta = (2 * loads * counts[i] + counts[i] ** 2) / totals
        penalty = delta[:, :-1].sum(axis=1) + 2 * delta[:, -1]
        if rank < folds:
            penalty[loads[:, -1] > 0] = np.inf
        fold = int(rng.choice(np.flatnonzero(np.isclose(penalty, penalty.min()))))
        loads[fold] += counts[i]
        for row in groups[keys[i]]:
            row["fold"] = fold


def prepare(dataset, config, labels, out):
    allowed = {
        "trial": {"trial"},
        "experiment": {"train", "dev", "test"},
        "inference": {"dev", "test"},
    }[dataset["mode"]]
    rows = []
    for source in dataset["sources"]:
        if source["split"] not in allowed:
            raise ValueError("Trial, training and inference sources must match the selected mode")
        batch = list(parse_source(source, labels))
        if not batch:
            raise ValueError(f"Empty source: {source}")
        rows.extend(batch)
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Empty dataset or duplicate filenames within a split")
    group_rows(rows)
    if dataset["mode"] != "inference":
        assign_folds(rows, labels, config["folds"], config["seed"])
    stats = {"excluded_train": [r["sample_id"] for r in rows if r["excluded"]], "splits": {}}
    for split in sorted(set(r["split"] for r in rows)):
        block = [r for r in rows if r["split"] == split and not r["excluded"]]
        known = [r for r in block if r["labels"] is not None]
        stats["splits"][split] = {
            "count": len(block),
            "annotated": len(known),
            "empty": sum(not r["labels"] for r in known),
            "multilabel": sum(len(r["labels"]) > 1 for r in known),
            "groups": len(set(r["group_id"] for r in block)),
            "fold_sizes": dict(Counter(str(r["fold"]) for r in block if r["fold"] is not None)),
            "support": {label: sum(label in r["labels"] for r in known) for label in labels},
        }
    write_rows(out / "manifest.jsonl", rows)
    write_json(out / "dataset_stats.json", stats)
    write_json(out / "settings.json", {"data": dataset, "experiment": config, "labels": labels})
    print(
        f"Prepared {len(rows)} rows, {len(stats['excluded_train'])} excluded. See {out}/dataset_stats.json"
    )
    return rows
