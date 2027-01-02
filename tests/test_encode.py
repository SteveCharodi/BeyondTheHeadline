"""Check full-article pooling offline with a small local tokenizer."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from transformers import BertTokenizerFast

from src.common import read_yaml
from src.encode import Encoders, feature_spec, pool_sentences, sentence_windows
from src.modernbert import PREFIX, article_windows, contextual_sentences


def test_weights_cover_every_sentence_and_depend_on_the_image():
    values = torch.eye(4)
    scores = torch.tensor([0.3, 0.1, 0.2, 0.0])
    pooled, weights = pool_sentences(values, scores, temperature=0.1)
    expected = torch.exp(torch.tensor([3.0, 1.0, 2.0, 0.0]))
    torch.testing.assert_close(weights, expected / expected.sum())
    torch.testing.assert_close(pooled["guided"], F.normalize(expected, dim=0))
    torch.testing.assert_close(pooled["uniform"], torch.full((4,), 0.5))
    flat, _ = pool_sentences(values, torch.ones(4), temperature=0.1)
    torch.testing.assert_close(flat["guided"], pooled["uniform"])
    _, softer = pool_sentences(values, scores, temperature=1.0)
    assert softer.max() < weights.max()


@pytest.fixture
def encoder(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nblue\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    enc = Encoders.__new__(Encoders)
    enc.device = "cpu"
    enc.text_encoder = "minilm"
    enc.bs = 2
    enc.temperature = 0.1
    enc.ctok = enc.mtok = tokenizer
    enc.clip_budget, enc.budget = 5, 6

    def color_counts(tokens):
        red = (tokens.input_ids == tokenizer.convert_tokens_to_ids("red")).sum(dim=1)
        blue = (tokens.input_ids == tokenizer.convert_tokens_to_ids("blue")).sum(dim=1)
        return torch.stack([red, blue], dim=1).float()

    enc.clip_windows = enc.minilm_windows = color_counts
    return enc


def test_long_sentence_preserves_token_order_and_last_partial_window(encoder):
    lines = ["red red red red red red blue", "blue"]
    windows, owners, lengths, total = sentence_windows(lines, encoder.ctok, 5)
    assert owners == [0, 0, 0, 1] and lengths == [3, 3, 1, 1] and total == 8
    original = encoder.ctok(lines, add_special_tokens=False)["input_ids"]
    for i, ids in enumerate(original):
        parts = [w["input_ids"][1:-1] for w, owner in zip(windows, owners) if owner == i]
        assert [token for part in parts for token in part] == ids

    vectors, stats = encoder.sentence_vectors(lines, encoder.ctok, 5, encoder.clip_windows)
    assert stats == {"input_tokens": 8, "encoded_tokens": 8, "windows": 4}
    expected = F.normalize(torch.tensor([[6.0, 1.0], [0.0, 1.0]]), dim=1)
    torch.testing.assert_close(vectors, expected)


def test_extraction_reuses_all_sentences_across_images_and_controls(encoder, tmp_path):
    article = tmp_path / "article.txt"
    article.write_text("red\n\nblue\nred red red red red red red red red\nblue", encoding="utf-8")
    rows = [{"sample_id": str(i), "article_path": article, "article_hash": "abc"} for i in range(2)]
    encoder.images = lambda rows: torch.eye(2)
    vectors, traces = encoder.extract(rows, seed=42)
    assert set(vectors) == {"image", "uniform", "guided"}
    np.testing.assert_allclose(vectors["uniform"][0], vectors["uniform"][1])
    assert vectors["guided"][0, 0] > vectors["guided"][1, 0]
    for t in traces:
        units = t["guided_sentences"]
        assert [s["index"] for s in units] == [None, 0, 1, 2]
        assert all(s["weight"] > 0 for s in units)
        assert sum(s["weight"] for s in units) == pytest.approx(1.0)
        assert units[0]["weight"] == pytest.approx(units[2]["weight"])
        for stats in t["token_counts"].values():
            assert stats["encoded_tokens"] == stats["input_tokens"] == 12
    extra, _ = encoder.extract(rows, seed=42, top_k=1)
    assert set(extra) - set(vectors) == {"first", "random", "topk"}
    np.testing.assert_allclose(extra["guided"], vectors["guided"])


@pytest.mark.parametrize("text, index", [("red\n\n", None), ("blue", 0)])
def test_single_unit_works_with_or_without_headline(encoder, tmp_path, text, index):
    article = tmp_path / "one.txt"
    article.write_text(text, encoding="utf-8")
    row = {"sample_id": "one", "article_path": article, "article_hash": "abc"}
    encoder.images = lambda rows: torch.tensor([[1.0, 0.0]])
    vectors, traces = encoder.extract([row], seed=42, top_k=3)
    (unit,) = traces[0]["guided_sentences"]
    assert unit["index"] == index and unit["weight"] == 1
    np.testing.assert_allclose(vectors["uniform"], vectors["guided"])
    np.testing.assert_allclose(vectors["topk"], vectors["guided"])


def test_context_windows_keep_sentence_boundaries_and_token_order(encoder):
    tok = encoder.mtok
    lines = ["red blue", "red blue", "red red red red blue"]
    article = "red blue\n\nred blue red red red red blue"
    windows, total = article_windows(article, lines, tok, limit=7)
    original = tok(PREFIX + " " + article)["input_ids"]
    assert total == 9
    assert [owners for _, owners in windows] == [[0, 0], [1, 1], [2, 2, 2], [2, 2]]
    assert all(len(ids) <= 7 and ids[:3] == original[:3] for ids, _ in windows)
    assert [t for ids, _ in windows for t in ids[3:-1]] == original[3:-1]
    with pytest.raises(ValueError, match="boundaries"):
        article_windows(article, ["blue"], tok, 7)
    with pytest.raises(ValueError, match="prefix"):
        article_windows(article, lines, tok, 4)


def test_contextual_pooling_excludes_prompt_and_merges_partial_sentences(encoder):
    tok = encoder.mtok
    calls = []

    class ToyModel:
        config = SimpleNamespace(hidden_size=2)

        def __call__(self, input_ids, attention_mask):
            calls.append(input_ids.tolist())
            assert attention_mask.all()
            red = input_ids == tok.convert_tokens_to_ids("red")
            blue = input_ids == tok.convert_tokens_to_ids("blue")
            hidden = torch.stack([red, blue], dim=-1).float()
            # Special tokens must not leak into the pooled sentence vectors.
            hidden[~(red | blue)] = 100
            return SimpleNamespace(last_hidden_state=hidden)

    lines = ["red", "blue", "red red red red blue"]
    vec, stats = contextual_sentences(" ".join(lines), lines, tok, ToyModel(), 7, "cpu")
    assert len(calls) == 3 and len(calls[0][0]) == 6
    assert stats == {"input_tokens": 7, "encoded_tokens": 7, "windows": 3}
    expected = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [4.0, 1.0]]), dim=1)
    torch.testing.assert_close(vec, expected)


def test_context_model_changes_cache_only_when_active():
    cfg = read_yaml("configs/experiment.yaml")
    params = cfg["encoder"]
    params["text_encoder"] = "minilm"
    old = feature_spec(cfg)
    params["modernbert_max_tokens"] = 1024
    assert feature_spec(cfg) == old
    params["text_encoder"] = "modernbert"
    new = feature_spec(cfg)
    assert new != old and new["max_tokens"] == 1024
    assert new["prefix"] == PREFIX and "minilm" not in new
    params["modernbert_max_tokens"] = 2048
    assert feature_spec(cfg) != new
    params["modernbert_max_tokens"] = 8193
    with pytest.raises(ValueError, match="8192"):
        feature_spec(cfg)
