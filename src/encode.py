"""Frozen CLIP features with independent or contextual sentence pooling."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import digest, read_rows, write_json, write_rows
from .modernbert import PREFIX, contextual_sentences
from .prepare import article_parts, load_image

TEXT_KEYS = ("uniform", "guided")
CONTROL_KEYS = ("topk", "first", "random")
TEXT_DIMS = {"minilm": 384, "modernbert": 768}


def text_settings(params):
    """Resolve the text encoder and its window limit for both training and inference."""
    name = params.get("text_encoder", "minilm")
    if name not in TEXT_DIMS:
        raise ValueError("Choose minilm or modernbert for encoder.text_encoder")
    key = "modernbert_max_tokens" if name == "modernbert" else "max_tokens"
    low, high = (5, 8192) if name == "modernbert" else (4, 256)
    budget = params[key]
    if type(budget) is not int or not low <= budget <= high:
        raise ValueError(f"{key} must be an integer in {low}..{high}")
    return name, budget


def sentences(body):
    """Split the article body into sentences and keep their original order.

    Each line is a paragraph. Within a paragraph, punctuation and the start
    of the next word help identify likely sentence boundaries.
    """
    result = []
    for paragraph in body.splitlines():
        current = ""
        for part in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9“"])', paragraph.strip()):
            current = (current + " " + part).strip()
            # Keep titles and initials such as "Dr." and "J." with the following text.
            if re.search(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Sen|Rep|Gov|Gen|Jr|Sr|[A-Z])\.$", current):
                continue
            if current:
                result.append(current)
            current = ""
        if current:
            result.append(current)
    return result


def selections(scores, k, seed, article_hash):
    """Return zero-based sentence indices for three equal-size selections.

    These optional controls use body sentences only. The caller adds the
    headline once. Full-article pooling never uses these indices.
    """
    k = min(k, len(scores))
    # The same article and seed give the same random sample even if rows are reordered.
    rng = np.random.default_rng(int(article_hash[:12], 16) + seed)
    return {
        "topk": sorted(np.argsort(-np.array(scores), kind="stable")[:k].tolist()),
        "first": list(range(k)),
        "random": sorted(rng.choice(len(scores), size=k, replace=False).tolist()),
    }


def feature_spec(config):
    """Collect the encoder versions and settings that affect the saved vectors.

    Changing classifier settings such as the learning rate leaves these features reusable.
    """
    params = config["encoder"]
    top_k = None
    if config["training"]["sentence_controls"]:
        top_k = params["top_k"]
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
    temperature = float(params["temperature"])
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Pooling temperature must be positive and finite")
    name, budget = text_settings(params)
    # Keep the existing MiniLM cache keys and checkpoint signatures unchanged.
    spec = {
        "version": 2 if name == "minilm" else 3,
        "pooling": "image_guided_weighted",
        "temperature": temperature,
        "top_k": top_k,
        "seed": config["seed"],
        "max_tokens": budget,
        **{k: params[k] for k in ("clip", "clip_revision", name, name + "_revision")},
    }
    if name == "modernbert":
        spec.update(text_encoder=name, prefix=PREFIX, context="article")
    return spec


def feature_id(rows, config):
    """Build a cache key from the feature settings and the ordered image–article pairs."""
    pairs = [(r["sample_id"], r["image_hash"], r.get("text_hash", r["article_hash"])) for r in rows]
    return digest([feature_spec(config), pairs])


def batches(seq, n):
    """Yield up to n items at a time, including a smaller final batch if needed."""
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def sentence_windows(lines, tokenizer, limit):
    """Split token IDs without overlap and remember the sentence owning each window.

    The headline, when present, is the first unit. Tokenize each unit once
    without special tokens. Reserve space for the model's boundary tokens
    in every window, including the last partial window of a long sentence.
    """
    payload = limit - tokenizer.num_special_tokens_to_add(pair=False)
    if payload < 1:
        raise ValueError("The token budget must leave room for content")
    ids = tokenizer(lines, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    windows, owners, lengths = [], [], []
    for i, sequence in enumerate(ids):
        if not sequence:
            raise ValueError(f"Sentence {i} produced no content tokens")
        for part in batches(sequence, payload):
            windows.append({"input_ids": tokenizer.build_inputs_with_special_tokens(part)})
            owners.append(i)
            lengths.append(len(part))
    return windows, owners, lengths, sum(map(len, ids))


def pool_sentences(embeddings, scores, temperature):
    """Pool the same [N, D] sentence vectors twice for a single article.

    Each row represents one complete sentence or the headline. Softmax
    gives the N CLIP scores positive weights that sum to one. Lower
    temperatures concentrate more weight on higher-scoring sentences.
    """
    weights = torch.softmax(scores / temperature, dim=0)
    uniform = embeddings.mean(dim=0)
    # [N, 1] broadcasts over [N, D]. D is 384 for MiniLM or 768 for ModernBERT.
    guided = (weights.unsqueeze(1) * embeddings).sum(dim=0)
    return {
        "uniform": F.normalize(uniform, dim=0),
        "guided": F.normalize(guided, dim=0),
    }, weights


class Encoders:
    """Use CLIP for image relevance and the configured text model for meaning."""

    def __init__(self, cfg, offline=False):
        """Choose a device, check input limits and load both frozen encoders."""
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
        self.text_encoder, self.budget = text_settings(cfg)
        self.temperature = float(cfg["temperature"])
        if self.bs < 1:
            raise ValueError("Encoder batch_size must be positive")

        def load(cls, key):
            """Try the project and Hugging Face caches before downloading the pinned revision.

            In offline mode, raise an error if the requested files are missing.
            """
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

        print(f"Loading frozen CLIP and {self.text_encoder} on {self.device} ...", flush=True)
        # eval() disables training behavior such as dropout. requires_grad_(False)
        # freezes the model parameters. to(device) moves them to the CPU or GPU.
        self.clip = load(CLIPModel, "clip").eval().requires_grad_(False).to(self.device)
        self.proc = load(CLIPImageProcessor, "clip")
        self.ctok = load(CLIPTokenizerFast, "clip")
        self.text_model = load(AutoModel, self.text_encoder).eval().requires_grad_(False)
        self.mtok = load(AutoTokenizer, self.text_encoder)
        if self.text_model.config.hidden_size != TEXT_DIMS[self.text_encoder]:
            raise ValueError("Unexpected hidden size for the selected text encoder")
        if self.budget > self.text_model.config.max_position_embeddings:
            raise ValueError("The token budget exceeds the text model's context length")
        if self.text_encoder == "modernbert":
            # ModernBERT needs character offsets to recover the original sentences.
            if not self.mtok.is_fast or self.text_model.config.model_type != "modernbert":
                raise ValueError("Expected a ModernBERT checkpoint and a fast tokenizer")
            self.text_model.config.reference_compile = False
        self.text_model.to(self.device)
        self.clip_budget = self.clip.config.text_config.max_position_embeddings

    def images(self, rows):
        """Return one normalized CLIP vector per image as a tensor of shape [N, 512]."""
        tensors = []
        for batch in batches(rows, self.bs):
            imgs = [load_image(r["image_path"]) for r in batch]
            # CLIP resizes, crops and normalizes B images into [B, 3, 224, 224].
            px = self.proc(images=imgs, return_tensors="pt").pixel_values.to(self.device)
            # Normalize each 512-dimensional vector independently along its last axis.
            tensors.append(F.normalize(self.clip.get_image_features(pixel_values=px), dim=-1))
        # Stack all batches along the sample axis, preserving the manifest order.
        return torch.cat(tensors)

    def minilm_windows(self, tokens):
        """Return one 384-dimensional mean of contextual token vectors per window."""
        # MiniLM returns [B, L, 384]. The mask keeps real positions, including
        # boundary tokens, and removes padding from both the sum and the count.
        hidden = self.text_model(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

    def clip_windows(self, tokens):
        """Project each CLIP text window into the 512-dimensional image space."""
        return self.clip.get_text_features(**tokens)

    def sentence_vectors(self, lines, tokenizer, limit, encode_batch):
        """Encode all windows, then restore exactly one unit vector per sentence.

        CLIP and MiniLM have different tokenizers and limits. Each one splits
        long sentences independently. A split sentence still gets just one
        vote in the final softmax, regardless of how many windows it needed.
        """
        windows, owners, lengths, total = sentence_windows(lines, tokenizer, limit)
        vectors = []
        encoded = 0
        special = tokenizer.num_special_tokens_to_add(pair=False)
        for group in batches(windows, self.bs):
            tokens = tokenizer.pad(group, padding=True, return_tensors="pt")
            encoded += int(tokens.attention_mask.sum()) - special * len(group)
            vectors.append(encode_batch(tokens.to(self.device)))
        if encoded != total:
            raise ValueError(f"Expected {total} content tokens, encoded {encoded}")

        # Each window contributes in proportion to its number of content tokens.
        # L2 normalization removes the need to divide the sum by the total length.
        parts = F.normalize(torch.cat(vectors), dim=-1)
        owner_ids = torch.tensor(owners, device=self.device)
        sizes = parts.new_tensor(lengths).unsqueeze(1)
        merged = parts.new_zeros((len(lines), parts.shape[1]))
        merged.index_add_(0, owner_ids, parts * sizes)
        stats = {"input_tokens": total, "encoded_tokens": encoded, "windows": len(windows)}
        return F.normalize(merged, dim=-1), stats

    @torch.inference_mode()
    def extract(self, rows, seed, top_k=None):
        """Build image, uniform and image-guided vectors plus a per-sentence audit trail."""
        images = self.images(rows)
        texts = {key: [] for key in TEXT_KEYS}
        if top_k is not None:
            texts.update({key: [] for key in CONTROL_KEYS})
        traces = []
        for i, (row, image) in enumerate(zip(rows, images)):
            title, body = article_parts(row["article_path"])
            # Include the headline exactly once, even when the body is empty.
            lines = ([title] if title else []) + sentences(body)
            offset = int(bool(title))

            clip_text, clip_stats = self.sentence_vectors(
                lines, self.ctok, self.clip_budget, self.clip_windows
            )
            if self.text_encoder == "modernbert":
                article = "\n\n".join(part for part in (title, body) if part)
                text, text_stats = contextual_sentences(
                    article, lines, self.mtok, self.text_model, self.budget, self.device
                )
            else:
                text, text_stats = self.sentence_vectors(
                    lines, self.mtok, self.budget, self.minilm_windows
                )
            # [N, 512] @ [512] gives one cosine similarity per sentence.
            # Both text models use the same CLIP scores and sentence order.
            scores = clip_text @ image
            pooled, weights = pool_sentences(text, scores, self.temperature)
            scores = scores.cpu().tolist()
            weights = weights.cpu().tolist()

            indices = {}
            if top_k is not None:
                # Optional hard-selection controls reuse the same sentence vectors.
                indices = selections(scores[offset:], top_k, seed, row["article_hash"])
                for key, ids in indices.items():
                    chosen = ([0] if title else []) + [j + offset for j in ids]
                    pooled[key] = F.normalize(text[chosen].mean(dim=0), dim=0)
            for key, vector in pooled.items():
                texts[key].append(vector)
            traces.append(
                {
                    "sample_id": row["sample_id"],
                    "sentence_count": len(lines) - offset,
                    "sentence_indices": indices,
                    "token_counts": {"clip": clip_stats, self.text_encoder: text_stats},
                    "guided_sentences": [
                        {
                            "index": j - offset if j >= offset else None,
                            "similarity": scores[j],
                            "weight": weights[j],
                            "text": line,
                        }
                        for j, line in enumerate(lines)
                    ],
                }
            )
            if (i + 1) % 50 == 0:
                print(f"Pooled all sentences for {i + 1}/{len(rows)} pairs", flush=True)
        features = {"image": images.cpu().numpy()}
        for key, values in texts.items():
            features[key] = torch.stack(values).cpu().numpy()
        return features, traces


def encode(rows, config, out, *, offline=False, refresh=False):
    """Load matching embeddings or compute and cache them, then report token retention.

    refresh=True forces a new encoding pass. offline=True restricts model
    loading to local files. The returned arrays follow the input row order.
    """
    spec = feature_spec(config)
    key = feature_id(rows, config)
    folder = Path("cache/features") / key
    vectors = folder / "vectors.npz"
    trace_file = folder / "selections.jsonl"
    if not refresh and vectors.is_file() and trace_file.is_file():
        print(f"Reusing features {key[:12]}")
        traces = read_rows(trace_file)
    else:
        features, traces = Encoders(config["encoder"], offline).extract(
            rows, config["seed"], spec["top_k"]
        )
        folder.mkdir(parents=True, exist_ok=True)
        write_rows(trace_file, traces)
        with (folder / "vectors.tmp").open("wb") as stream:
            np.savez_compressed(stream, ids=[r["sample_id"] for r in rows], **features)
        (folder / "vectors.tmp").replace(vectors)
    if [r["sample_id"] for r in rows] != [t["sample_id"] for t in traces]:
        raise ValueError("Wrong selection cache. Run encode --refresh")
    write_rows(out / "selections.jsonl", traces)
    stats = {}
    for name in ("clip", spec.get("text_encoder", "minilm")):
        counts = [t["token_counts"][name] for t in traces]
        total = sum(c["input_tokens"] for c in counts)
        encoded = sum(c["encoded_tokens"] for c in counts)
        stats[name] = {
            "input_tokens": total,
            "encoded_tokens": encoded,
            "windows": sum(c["windows"] for c in counts),
            "retained_fraction": encoded / total,
        }
    write_json(
        out / "features.json",
        {"key": key, "spec": spec, "cache": vectors.as_posix(), "tokens": stats},
    )
    return load_features(rows, config)


def load_features(rows, config):
    """Read cached vectors and verify sample order, dimensions and finite values.

    Each row must match its original sample ID so the classifier receives
    the correct image, text and label combination.
    """
    path = Path("cache/features") / feature_id(rows, config) / "vectors.npz"
    if not path.exists():
        raise ValueError("No compatible features. Run encode first.")
    with np.load(path, allow_pickle=False) as data:
        if data["ids"].tolist() != [r["sample_id"] for r in rows]:
            raise ValueError("Feature cache order mismatch")
        controls = CONTROL_KEYS if config["training"]["sentence_controls"] else ()
        arrays = {name: data[name] for name in ("image", *TEXT_KEYS, *controls)}
    text_encoder, _ = text_settings(config["encoder"])
    for name, array in arrays.items():
        expected = 512 if name == "image" else TEXT_DIMS[text_encoder]
        if array.shape != (len(rows), expected) or not np.isfinite(array).all():
            raise ValueError(f"Bad cached features for {name}. Run encode --refresh")
    return arrays
