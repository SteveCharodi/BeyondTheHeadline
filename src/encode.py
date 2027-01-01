"""Frozen CLIP and MiniLM features, with reproducible sentence selection."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import digest, read_rows, write_json, write_rows
from .prepare import article_parts, load_image

TEXT_KEYS = ("opening", "guided", "first", "random")


def sentences(body):
    """Split news paragraphs without requiring a downloaded NLP tokenizer."""
    result = []
    for paragraph in body.splitlines():
        current = ""
        for part in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9“"])', paragraph.strip()):
            current = (current + " " + part).strip()
            if re.search(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Sen|Rep|Gov|Gen|Jr|Sr|[A-Z])\.$", current):
                continue
            if current:
                result.append(current)
            current = ""
        if current:
            result.append(current)
    return result


def selections(scores, k, seed, article_hash):
    k = min(k, len(scores))
    rng = np.random.default_rng(int(article_hash[:12], 16) + seed)
    return {
        "guided": sorted(np.argsort(-np.array(scores), kind="stable")[:k].tolist()),
        "first": list(range(k)),
        "random": sorted(rng.choice(len(scores), size=k, replace=False).tolist()),
    }


def feature_spec(config):
    params = config["encoder"]
    return {
        "version": 1,
        "seed": config["seed"],
        **{
            k: params[k]
            for k in ("clip", "clip_revision", "minilm", "minilm_revision", "max_tokens", "top_k")
        },
    }


def feature_id(rows, config):
    return digest(
        [feature_spec(config), [(r["sample_id"], r["image_hash"], r["article_hash"]) for r in rows]]
    )


def batches(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


class Encoders:
    def __init__(self, cfg, offline=False):
        from transformers import (
            AutoModel,
            AutoTokenizer,
            CLIPImageProcessor,
            CLIPModel,
            CLIPTokenizerFast,
        )

        self.device = cfg["device"]
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bs = int(cfg["batch_size"])
        self.budget = int(cfg["max_tokens"])
        self.k = int(cfg["top_k"])
        if self.bs < 1 or self.k < 1 or not 4 <= self.budget <= 256:
            raise ValueError("Check batch_size, top_k and MiniLM token budget (4..256)")

        def load(cls, key):
            model_id = cfg[key]
            revision = cfg[key + "_revision"]
            local = Path("cache/models") / (model_id.split("/")[-1] + "-" + revision)
            if local.is_dir():
                return cls.from_pretrained(local, local_files_only=True)
            kwargs = {"revision": revision, "local_files_only": True}
            try:
                return cls.from_pretrained(model_id, **kwargs)
            except OSError:
                if offline:
                    raise
                return cls.from_pretrained(model_id, revision=revision)

        print(f"Loading frozen models on {self.device} ...", flush=True)
        self.clip = load(CLIPModel, "clip").eval().requires_grad_(False).to(self.device)
        self.proc = load(CLIPImageProcessor, "clip")
        self.ctok = load(CLIPTokenizerFast, "clip")
        self.mini = load(AutoModel, "minilm").eval().requires_grad_(False).to(self.device)
        self.mtok = load(AutoTokenizer, "minilm")
        self.clip_budget = self.clip.config.text_config.max_position_embeddings

    def images(self, rows):
        tensors = []
        for batch in batches(rows, self.bs):
            imgs = [load_image(r["image_path"]) for r in batch]
            px = self.proc(images=imgs, return_tensors="pt").pixel_values.to(self.device)
            tensors.append(F.normalize(self.clip.get_image_features(pixel_values=px), dim=-1))
        return torch.cat(tensors)

    def similarities(self, lines, vector):
        sims = []
        for group in batches(lines, self.bs):
            tokens = self.ctok(
                group,
                return_tensors="pt",
                padding=True,
                max_length=self.clip_budget,
                truncation=True,
            ).to(self.device)
            features = self.clip.get_text_features(**tokens)
            sims.extend((F.normalize(features, dim=-1) @ vector).cpu().tolist())
        return sims

    def articles(self, texts):
        vectors = []
        for batch in batches(texts, self.bs):
            tokens = self.mtok(
                batch, padding=True, truncation=True, max_length=self.budget, return_tensors="pt"
            ).to(self.device)
            hidden = self.mini(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors.append(F.normalize(mean, dim=-1).cpu().numpy())
        return np.concatenate(vectors)

    @torch.inference_mode()
    def extract(self, rows, seed):
        images = self.images(rows)
        texts = {key: [] for key in TEXT_KEYS}
        traces = []
        for i, (row, image) in enumerate(zip(rows, images)):
            title, body = article_parts(row["article_path"])
            lines = sentences(body)
            scores = self.similarities(lines, image)
            indices = selections(scores, self.k, seed, row["article_hash"])
            texts["opening"].append((title + "\n" + body).strip())
            for key, ids in indices.items():
                texts[key].append("\n".join([title] + [lines[j] for j in ids]).strip())
            lengths = {
                key: len(self.mtok(values[-1], verbose=False)["input_ids"])
                for key, values in texts.items()
            }
            traces.append(
                {
                    "sample_id": row["sample_id"],
                    "sentence_count": len(lines),
                    "sentence_indices": indices,
                    "token_counts": lengths,
                    "guided_sentences": [
                        {"index": j, "similarity": scores[j], "text": lines[j]}
                        for j in indices["guided"]
                    ],
                }
            )
            if (i + 1) % 50 == 0:
                print(f"Selected sentences for {i + 1}/{len(rows)} pairs", flush=True)
        features = {"image": images.cpu().numpy()}
        for key, values in texts.items():
            features[key] = self.articles(values)
        return features, traces


def encode(rows, config, out, *, offline=False, refresh=False):
    key = feature_id(rows, config)
    folder = Path("cache/features") / key
    vectors = folder / "vectors.npz"
    trace_file = folder / "selections.jsonl"
    if not refresh and vectors.is_file() and trace_file.is_file():
        print(f"Reusing features {key[:12]}")
        traces = read_rows(trace_file)
    else:
        features, traces = Encoders(config["encoder"], offline).extract(rows, config["seed"])
        folder.mkdir(parents=True, exist_ok=True)
        write_rows(trace_file, traces)
        with (folder / "vectors.tmp").open("wb") as stream:
            np.savez_compressed(stream, ids=[r["sample_id"] for r in rows], **features)
        (folder / "vectors.tmp").replace(vectors)
    if [r["sample_id"] for r in rows] != [t["sample_id"] for t in traces]:
        raise ValueError("Wrong selection cache. Run encode --refresh")
    write_rows(out / "selections.jsonl", traces)
    stats = {}
    for name in TEXT_KEYS:
        lengths = np.array([t["token_counts"][name] for t in traces])
        budget = config["encoder"]["max_tokens"]
        stats[name] = {
            "truncated_fraction": float(np.mean(lengths > budget)),
            "retained_fraction": float(np.minimum(lengths, budget).sum() / lengths.sum()),
        }
    write_json(
        out / "features.json",
        {"key": key, "spec": feature_spec(config), "cache": vectors.as_posix(), "tokens": stats},
    )
    return load_features(rows, config)


def load_features(rows, config):
    path = Path("cache/features") / feature_id(rows, config) / "vectors.npz"
    if not path.exists():
        raise ValueError("No compatible features. Run encode first.")
    with np.load(path, allow_pickle=False) as data:
        if data["ids"].tolist() != [r["sample_id"] for r in rows]:
            raise ValueError("Feature cache order mismatch")
        arrays = {name: data[name] for name in ("image", *TEXT_KEYS)}
    for name, array in arrays.items():
        expected = 512 if name == "image" else 384
        if array.shape != (len(rows), expected) or not np.isfinite(array).all():
            raise ValueError(f"Bad cached features for {name}. Run encode --refresh")
    return arrays
