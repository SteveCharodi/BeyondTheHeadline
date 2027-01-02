from pathlib import Path

import numpy as np
import pytest

from src.common import read_labels, read_rows, read_yaml
from src.encode import feature_id, selections, sentences
from src.models import targets
from src.prepare import article_parts, assign_folds, group_rows, parse_source, prepare

LABELS = read_labels("configs/labels.txt")


def row(i, text, image, split="train"):
    return {
        "sample_id": str(i),
        "article_hash": text,
        "image_hash": image,
        "labels": [LABELS[i % 3]] if i % 4 else [],
        "split": split,
        "fold": None,
    }


def test_transitive_grouping_leakage_and_repeatable_folds():
    rows = [row(0, "a", "1"), row(1, "a", "2"), row(2, "b", "2"), row(3, "b", "3", "dev")]
    rows.extend(row(i, str(i), str(i)) for i in range(4, 24))
    rows.append(row(25, "extra", "8"))
    group_rows(rows)
    assert all(r["excluded"] for r in rows[:3])
    assert not rows[3]["excluded"]
    assign_folds(rows, LABELS, 5, 42)
    assert all(r["fold"] is None for r in rows[:4])
    assert rows[-1]["fold"] == rows[8]["fold"]
    assert {r["fold"] for r in rows[4:]} == set(range(5))
    a = [r["fold"] for r in rows]
    assign_folds(rows, LABELS, 5, 42)
    assert a == [r["fold"] for r in rows]
    with pytest.raises(ValueError):
        assign_folds(rows, LABELS, 30, 42)


def test_manifest_and_unknown_vs_empty(tmp_path):
    # Minimal local PPM byte fixture. Suffix deliberately differs from actual encoding.
    (tmp_path / "foo.png").write_bytes(b"P6\n1 1\n255\n\x00\x01\x02")
    (tmp_path / "note.txt").write_text("Heading\n\nOne   two\nthree", encoding="utf-8")
    (tmp_path / "pairs.tsv").write_text("foo.png\tnote.txt\n", encoding="utf-8")
    annotations = tmp_path / "labels.tsv"
    annotations.write_text("foo.png\t\n", encoding="utf-8")
    source = {
        "split": "dev",
        "documents": tmp_path,
        "pairs": tmp_path / "pairs.tsv",
        "annotations": annotations,
    }
    r = next(parse_source(source, LABELS))
    assert r["labels"] == []
    assert targets([r], LABELS).sum() == 0
    assert article_parts(r["article_path"]) == ("Heading", "One two\nthree")
    annotations.write_text("foo.png\tInvalid\n", encoding="utf-8")
    with pytest.raises(ValueError):
        list(parse_source(source, LABELS))
    annotations.write_text("foo.png\n", encoding="utf-8")
    source["list"] = source.pop("annotations")
    unlabelled = next(parse_source(source, LABELS))
    assert unlabelled["labels"] is None
    with pytest.raises(ValueError):
        targets([unlabelled], LABELS)
    source["split"] = "train"
    with pytest.raises(ValueError):
        list(parse_source(source, LABELS))


def test_sentence_choices_and_cache_key():
    assert sentences("Mr. Smith left. The next day.\nAnother paragraph.") == [
        "Mr. Smith left.",
        "The next day.",
        "Another paragraph.",
    ]
    choices = selections([0.6, 0.1, 0.9, 0.7], 3, 42, "a1b2c3")
    assert choices["topk"] == [0, 2, 3]
    assert choices["first"] == [0, 1, 2]
    assert len(set(choices["random"])) == 3
    assert selections([], 3, 42, "a1b2c3")["topk"] == []
    cfg = read_yaml("configs/experiment.yaml")
    data = [row(0, "a", "i")]
    key = feature_id(data, cfg)
    data[0]["labels"] = ["Political"]
    assert feature_id(data, cfg) == key
    cfg["encoder"]["temperature"] = 0.1
    assert feature_id(data, cfg) != key
    key = feature_id(data, cfg)
    cfg["encoder"]["top_k"] = 1
    assert feature_id(data, cfg) == key
    cfg["training"]["sentence_controls"] = True
    assert feature_id(data, cfg) != key
    for invalid in [0, -0.5, float("nan"), float("inf")]:
        cfg["encoder"]["temperature"] = invalid
        with pytest.raises(ValueError, match="temperature"):
            feature_id(data, cfg)


@pytest.mark.skipif(not Path("data/raw/trial/EN").exists(), reason="Official trial not unpacked")
def test_real_trial_matches_public_manifest(tmp_path):
    cfg = read_yaml("configs/experiment.yaml")
    rows = prepare(read_yaml("configs/trial.yaml"), cfg, LABELS, tmp_path)
    assert sorted(len(r["labels"]) for r in rows) == [0, 1, 1, 1, 3]
    assert len({r["fold"] for r in rows}) == 5
    assert read_rows(tmp_path / "manifest.jsonl") == rows
    assert np.all([r["width"] > 0 and r["height"] > 0 for r in rows])
