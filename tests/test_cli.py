"""Exercise the CLI without any model download. Test vectors stay in tmp_path."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.__main__ import main
from src.common import read_json, read_yaml
from src.encode import Encoders


def test_stages_cache_review_and_inference(tmp_path, monkeypatch):
    cfg = read_yaml("configs/experiment.yaml")
    cfg["folds"] = 2
    cfg["training"].update(epochs=1, sentence_controls=False)
    labels = Path("configs/labels.txt").resolve()
    monkeypatch.chdir(tmp_path)

    for i in range(6):
        (tmp_path / f"{i}.jpg").write_bytes(b"P6\n1 1\n255\n" + bytes([i, 7, 9]))
        (tmp_path / f"{i}.txt").write_text(
            f"Test <headline> {i}\n\nSome text {i}.", encoding="utf-8"
        )
    (tmp_path / "gold.tsv").write_text("0.jpg\tPolitical\n1.jpg\n2.jpg\tEconomic\n3.jpg\n")
    (tmp_path / "list.txt").write_text("5.jpg\n4.jpg\n")
    source = {"split": "train", "documents": ".", "annotations": "gold.tsv"}
    train_data = {
        "mode": "experiment",
        "name": "sample",
        "labels": str(labels),
        "sources": [source],
    }
    infer_data = {
        "mode": "inference",
        "name": "heldout",
        "labels": str(labels),
        "sources": [{"split": "test", "documents": ".", "list": "list.txt"}],
    }
    for name, value in [("cfg", cfg), ("train", train_data), ("infer", infer_data)]:
        Path(name + ".yaml").write_text(yaml.safe_dump(value), encoding="utf-8")

    calls = []

    def fixture_extract(self, rows, seed):
        calls.append(len(rows))
        rng = np.random.default_rng(seed)
        x = {
            key: rng.normal(size=(len(rows), 512 if key == "image" else 384)).astype(np.float32)
            for key in ("image", "opening", "first", "guided", "random")
        }
        traces = [
            {
                "sample_id": r["sample_id"],
                "sentence_count": 1,
                "guided_sentences": [],
                "token_counts": {k: 10 for k in x},
            }
            for r in rows
        ]
        return x, traces

    monkeypatch.setattr(Encoders, "__init__", lambda self, cfg, offline: None)
    monkeypatch.setattr(Encoders, "extract", fixture_extract)
    args = ["--config", "cfg.yaml", "--offline"]
    for stage in ("encode", "train", "evaluate", "predict", "run"):
        main([stage, "--data", "train.yaml", *args])
    assert calls == [4]
    report = Path("outputs/sample/oof/review.html").read_text(encoding="utf-8")
    assert "&lt;headline&gt;" in report and report.count("<article ") == 4
    assert set(read_json("outputs/sample/selection.json")["models"]) == {
        "image",
        "early",
        "late",
        "guided",
    }
    with pytest.raises(ValueError, match="checkpoint"):
        main(["run", "--data", "infer.yaml", *args])
    main(["run", "--data", "infer.yaml", "--checkpoint", "outputs/sample/heads.pt", *args])
    assert calls == [4, 2]
    predictions = Path("outputs/heldout/predictions/test/guided.tsv").read_text()
    assert [s.split("\t")[0] for s in predictions.splitlines()] == ["5.jpg", "4.jpg"]
