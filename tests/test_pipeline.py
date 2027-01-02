from zipfile import ZipFile

import numpy as np
import pytest
import torch

from src.common import read_json, read_labels, read_yaml
from src.evaluate import evaluate, metrics, select
from src.models import combine
from src.predict import export, predict
from src.train import shuffled_indices, train, training_rows

LABELS = read_labels("configs/labels.txt")


def test_none_metrics_and_late_weight():
    y = np.zeros((2, 14), dtype=bool)
    y[0, 5] = True
    p = y.copy()
    p[1, 1] = True
    m = metrics(y, p, LABELS, True)
    assert m["empty_false_positive_rate"] == 1
    assert m["micro_f1"] == 0.5
    assert m["micro_f1_14"] == pytest.approx(2 / 3)
    assert metrics(y, y, LABELS, False)["micro_f1"] == 1
    raw = {"image": y.astype(float), "_late_text": (~y).astype(float)}
    assert np.allclose(combine(raw, 0.75)["late"], np.where(y, 0.75, 0.25))
    result = select(
        y, raw, {"thresholds": [0.5], "image_weights": [0.25, 0.75], "include_none": True}
    )
    assert result["late"]["alpha"] == 0.75
    assert set(result) == {"image", "late"}


def test_permutations_preserve_folds_and_exclude_same_groups():
    groups = np.array([3, 3, 4, 4, 5, 6, 7])
    rng = np.random.default_rng(42)
    for _ in range(20):
        perm = shuffled_indices(groups, rng)
        assert sorted(perm) == list(range(len(groups)))
        assert (groups[perm] != groups).all()
    assert shuffled_indices([1, 1, 2], rng) is None


def test_tsv_and_archive(tmp_path):
    mask = np.zeros((2, 14), dtype=bool)
    mask[1, [0, 12]] = True
    rows = [{"image_name": "z.jpg"}, {"image_name": "a.png"}]
    export(rows, mask, LABELS, tmp_path / "test.tsv")
    expected = b"z.jpg\t\na.png\tEconomic\tPolitical\n"
    assert (tmp_path / "test.tsv").read_bytes() == expected
    with ZipFile(tmp_path / "test.zip") as z:
        assert z.namelist() == ["test.tsv"]
        assert z.read("test.tsv") == expected


def fixture_data():
    rows = []
    for i in range(16):
        split = "train" if i < 12 else ("dev" if i < 14 else "test")
        rows.append(
            {
                "sample_id": f"{split}/{i}",
                "image_name": f"{i}.jpg",
                "image_hash": f"im{i}",
                "article_hash": f"ar{i}",
                "group_id": i,
                "fold": i % 3 if split == "train" else None,
                "split": split,
                "labels": None if split == "test" else ([LABELS[i % 3]] if i % 2 else []),
            }
        )
    rng = np.random.default_rng(9)
    features = {
        key: rng.normal(size=(len(rows), 512 if key == "image" else 384)).astype(np.float32)
        for key in ("image", "uniform", "first", "guided", "topk", "random")
    }
    return rows, features


def test_train_evaluate_and_restore_without_held_out_labels(tmp_path):
    torch.set_num_threads(1)
    cfg = read_yaml("configs/experiment.yaml")
    cfg["folds"] = 3
    cfg["training"].update(epochs=2, sentence_controls=True)
    cfg["evaluation"]["shuffle_repeats"] = 4
    rows, features = fixture_data()
    train(rows, features, LABELS, cfg, "experiment", tmp_path)
    summary = evaluate(training_rows(rows), LABELS, tmp_path)
    assert set(summary) == {"image", "early", "late", "guided", "topk", "first", "random"}
    assert summary["early"]["shuffled"]["repeats"] == 4
    with np.load(tmp_path / "oof.npz", allow_pickle=False) as data:
        assert data["gold"].shape == (12, 14)
        assert all(i.startswith("train/") for i in data["ids"])
    model = tmp_path / "heads.pt"
    assert predict(rows, features, LABELS, cfg, tmp_path, model) == ["dev", "test"]
    base = tmp_path / "predictions"
    assert read_json(base / "dev/metrics.json")["n"] == 2
    assert not (base / "test/metrics.json").exists()
    assert (base / "test/late.zip").exists()
    first = (base / "test/early.tsv").read_bytes()
    predict(rows[-2:], {k: v[-2:] for k, v in features.items()}, LABELS, cfg, tmp_path, model)
    assert first == (base / "test/early.tsv").read_bytes()
    rows[-1]["image_hash"] = "im0"
    with pytest.raises(ValueError, match="overlaps"):
        predict(rows, features, LABELS, cfg, tmp_path, model)
    with pytest.raises(ValueError, match="different"):
        predict(rows, features, LABELS[::-1], cfg, tmp_path, model)
