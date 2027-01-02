"""Show out-of-fold predictions and the weight of every sentence in the article."""

from __future__ import annotations

import base64
import os
from html import escape
from pathlib import Path
from string import Template
from urllib.parse import quote

from .common import read_rows
from .prepare import article_parts


def local_link(path, folder):
    try:
        relative = os.path.relpath(Path(path).resolve(), folder.resolve())
    except ValueError:  # Different Windows drive
        return Path(path).resolve().as_uri()
    return quote(Path(relative).as_posix())


def picture(row, folder):
    path = Path(row["image_path"])
    if row["split"] != "trial":
        return local_link(path, folder)
    # The five English trial filenames say PNG regardless of actual encoding.
    raw = path.read_bytes()
    mime = (
        "avif"
        if raw[4:12] == b"ftypavif"
        else "webp" if raw.startswith(b"RIFF") else "jpeg" if raw.startswith(b"\xff\xd8") else "png"
    )
    return "data:image/" + mime + ";base64," + base64.b64encode(raw).decode("ascii")


def tags(names, gold):
    if not names:
        return '<span class="tag">No frame</span>'
    return "".join(
        '<span class="tag '
        + ("hit" if n in gold else "extra")
        + '">'
        + escape(n.replace("_", " "))
        + "</span>"
        for n in names
    )


def render_card(row, trace, error, folder, index):
    title, _ = article_parts(row["article_path"])
    gold = error["gold"]
    model_names = {
        "image": "Image only",
        "early": "Early · uniform",
        "late": "Late · uniform",
        "guided": "Image-guided weighting",
        "topk": "Top CLIP scores",
        "first": "First sentences",
        "random": "Random sentences",
    }
    predictions = "".join(
        f'<tr><th>{name}</th><td>{tags(error["predicted"][key], gold)}</td></tr>'
        for key, name in model_names.items()
        if key in error["predicted"]
    )
    units = trace["guided_sentences"]
    items = []
    for s in sorted(units, key=lambda unit: -unit["weight"]):
        label = "Headline" if s["index"] is None else f'Sentence {s["index"] + 1}'
        items.append(
            f'<li><strong>{s["weight"]:.2%}</strong> &nbsp; '
            f'<small>{label} &middot; CLIP cosine {s["similarity"]:.3f}</small>'
            f'<p>{escape(s["text"])}</p></li>'
        )
    key = "modernbert" if "modernbert" in trace["token_counts"] else "minilm"
    encoder = "ModernBERT" if key == "modernbert" else "MiniLM"
    tokens = trace["token_counts"][key]
    window_label = "window" if tokens["windows"] == 1 else "windows"
    return f"""
    <article {'hidden' if index else ''}>
      <div class="meta">Fold {row['fold'] + 1} &nbsp; / &nbsp; {escape(row['image_name'])}</div>
      <h1>{escape(title or row['image_name'])}</h1>
      <div class="grid">
        <section>
          <img loading="lazy" src="{picture(row, folder)}" alt="News photograph {index + 1}">
          <h2>Annotated frames</h2>{tags(gold, gold)}
          <h2>Out-of-fold predictions</h2>
          <table>{predictions}</table>
        </section>
        <section>
          <h2>Image-guided sentence weights</h2>
          <p class="note">{encoder} encoded {tokens['encoded_tokens']} of {tokens['input_tokens']}
          content tokens in {tokens['windows']} {window_label}.
          All {len(units)} text units appear below, highest weight first.
          Uniform pooling gives each unit {1 / len(units):.2%}. Guided weights measure
          the contribution to the article vector, separate from frame probabilities.</p>
          <ol>{''.join(items)}</ol>
          <a href="{local_link(row['article_path'], folder)}" target="_blank" rel="noopener">Read original article &#8599;</a>
        </section>
      </div>
    </article>"""


def render_review(rows, root):
    folder = root / "oof"
    traces = {r["sample_id"]: r for r in read_rows(root / "selections.jsonl")}
    errors = {r["sample_id"]: r for r in read_rows(folder / "errors.jsonl")}
    options = []
    cards = []
    for i, row in enumerate(rows):
        sid = row["sample_id"]
        options.append(
            f'<option value="{i}">{i+1} / {len(rows)} · {escape(row["image_name"])}</option>'
        )
        cards.append(render_card(row, traces[sid], errors[sid], folder, i))
    template = Template(Path(__file__).with_name("review.html").read_text(encoding="utf-8"))
    status = (
        "Trial data · pipeline check only"
        if rows[0]["split"] == "trial"
        else "Internal validation · thresholds tuned on these folds"
    )
    page = template.substitute(status=status, options="".join(options), cards="\n".join(cards))
    (folder / "review.html").write_text(page, encoding="utf-8")
