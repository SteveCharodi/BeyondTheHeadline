"""Exercise the CLI without any model download. Test vectors stay in tmp_path."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.__main__ import main
from src.common import read_json, read_yaml
from src.encode import Encoders


@pytest.mark.parametrize(
    "encoder, dim, suffix", [("minilm", 384, ""), ("modernbert", 768, "_modernbert")]
)
def test_stages_cache_review_and_inference(tmp_path, monkeypatch, encoder, dim, suffix):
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

    def fixture_extract(self, rows, seed, top_k):
        assert top_k is None
        calls.append(len(rows))
        rng = np.random.default_rng(seed)
        x = {
            key: rng.normal(size=(len(rows), 512 if key == "image" else dim)).astype(np.float32)
            for key in ("image", "uniform", "guided")
        }
        traces = [
            {
                "sample_id": r["sample_id"],
                "sentence_count": 1,
                "guided_sentences": [
                    {"index": None, "text": "Test <headline>", "similarity": 0.1, "weight": 0.25},
                    {"index": 0, "text": "Some <text>.", "similarity": 0.2, "weight": 0.75},
                ],
                "token_counts": {
                    k: {"input_tokens": 10, "encoded_tokens": 10, "windows": 2}
                    for k in ("clip", encoder)
                },
            }
            for r in rows
        ]
        return x, traces

    monkeypatch.setattr(Encoders, "__init__", lambda self, cfg, offline: None)
    monkeypatch.setattr(Encoders, "extract", fixture_extract)
    args = ["--config", "cfg.yaml", "--offline", "--text-encoder", encoder]
    root = Path("outputs") / ("sample" + suffix)
    heldout = Path("outputs") / ("heldout" + suffix)
    checkpoint = str(root / "heads.pt")
    for stage in ("encode", "train", "evaluate", "predict", "run"):
        main([stage, "--data", "train.yaml", *args])
    assert calls == [4]
    report = (root / "oof/review.html").read_text(encoding="utf-8")
    assert ("ModernBERT encoded" in report) == (encoder == "modernbert")
    assert read_json(root / "settings.json")["experiment"]["encoder"]["text_encoder"] == encoder
    assert "&lt;headline&gt;" in report and report.count("<article ") == 4
    assert "&lt;text&gt;" in report and report.index("75.00%") < report.index("25.00%")
    stats = read_json(root / "features.json")["tokens"]
    assert stats["clip"]["retained_fraction"] == 1
    assert stats[encoder]["encoded_tokens"] == 40
    assert set(read_json(root / "selection.json")["models"]) == {
        "image",
        "early",
        "late",
        "guided",
    }
    with pytest.raises(ValueError, match="checkpoint"):
        main(["run", "--data", "infer.yaml", *args])
    main(["run", "--data", "infer.yaml", "--checkpoint", checkpoint, *args])
    assert calls == [4, 2]
    predictions = (heldout / "predictions/test/guided.tsv").read_text()
    assert [s.split("\t")[0] for s in predictions.splitlines()] == ["5.jpg", "4.jpg"]
    cfg["encoder"]["temperature"] = 0.2
    Path("cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="features changed"):
        main(["evaluate", "--data", "train.yaml", *args])
    with pytest.raises(ValueError, match="Checkpoint uses different"):
        main(["run", "--data", "infer.yaml", "--checkpoint", checkpoint, *args])
