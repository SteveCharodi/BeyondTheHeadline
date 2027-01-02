# Visual framing in news · SemEval 2027 Task 9, Subtask 2a

Given an English news article and its photograph, the system predicts which of 14 frames the image conveys. A photograph can have several frames or none. Training uses only image annotations. See [Project design](PROJECT_DESIGN.md) for the research questions and experimental controls.

## Quick start

Run from the project root with the local English dataset configuration. The two commands share the same training data, folds, CLIP features and training settings. They save separate checkpoints and predictions.

```powershell
# MiniLM baseline
python -m src run --data configs/english.yaml --offline

# ModernBERT with cross-sentence context
python -m src run --data configs/english.yaml --text-encoder modernbert --offline

python -m pytest -q
```

Compare the [MiniLM scores](outputs/english/oof/summary.md) with the [ModernBERT scores](outputs/english_modernbert/oof/summary.md). Open the [ModernBERT review page](outputs/english_modernbert/oof/review.html) in a browser and use the arrow keys to move between images. Each example shows the photograph, annotations, out-of-fold predictions and the CLIP similarity and pooling weight of every sentence. The page works without a server.

**Omitting `--data` selects the optional five-example trial dataset.** The trial requires a separate download. It is only useful for checking the pipeline.

### Set up another machine

Use Python 3.11 or 3.12. If you already have a compatible PyTorch environment, you can reuse it. Otherwise, create a virtual environment in Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If `data/raw/trial/EN` is missing, extract the [official trial archive](https://propaganda.math.unipd.it/semeval2027task9/data/trialdataSemEval2027Task9.zip) into `data/raw/trial/`. The EN, BG, PT and RU folders should sit alongside `labels.txt`.

Run `python -m src run` with internet access the first time to download the models from Hugging Face. If GPU memory runs low, reduce the encoder batch size or use `--device cpu`. Use `--refresh` to recompute features when a compatible cache already exists.

## Models and controls

| Output | Model inputs | Purpose |
|---|---|---|
| `image` | 512-dimensional CLIP image embedding | Establish the image-only baseline |
| `early` | Image embedding concatenated with the uniform mean of all sentence vectors | Measure the contribution of the full article |
| `late` | Weighted average of image and uniform full-article text probabilities, with image weight α | Compare fusion strategies |
| `guided` | Image embedding concatenated with the CLIP-weighted mean of the same sentence vectors | Compare image-guided weighting with uniform pooling in `early` |

The internal text classifier contributes only to late fusion. Optional selection controls are off by default. Set `training.sentence_controls` to `true` in [configs/experiment.yaml](configs/experiment.yaml) to add `topk`, `first` and `random`. These average the headline and up to `encoder.top_k` body sentence vectors. The setting leaves the four default models unchanged.

### Full-article pooling

1. Split the body at paragraph boundaries and English sentence endings. Include the headline once as a separate unit when available.
2. Score each unit with frozen [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32). Compute `weights = softmax(scores / temperature)` from the cosine similarities between the image and text. The current temperature is 0.01. The weights sum to one within each article.
3. Use the selected frozen text model to produce one normalized vector per unit, preserving CLIP order. The table below describes the two approaches.
4. Compute the weighted sum for `guided` and the ordinary mean for `early` and `late`. L2-normalize both article vectors. The classifier input width follows the resulting embedding size.

| Text model | Attention context | Text width | Early / guided width |
|---|---|---:|---:|
| [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | One sentence at a time, up to 256 tokens per window | 384 | 896 |
| [ModernBERT Embed](https://huggingface.co/nomic-ai/modernbert-embed-base) | Sentences encoded together, up to 2,048 tokens per window by default | 768 | 1,280 |

CLIP and MiniLM split overlong sentences into consecutive windows and combine their vectors by content length. ModernBERT tokenizes the full article once. It packs complete sentences into windows, splitting a single sentence only if necessary. Every window includes the `classification:` prefix and boundary tokens. Character offsets map contextual states back to the original sentences. The mean for each sentence excludes the prompt, special tokens and standalone whitespace. All parts of a split sentence contribute to one vector. Attention cannot cross a window boundary.

Set `encoder.modernbert_max_tokens` in [configs/experiment.yaml](configs/experiment.yaml) to change the window size up to 8,192. ModernBERT processes one window at a time. Reducing the window size lowers its peak memory usage. Feature caches and checkpoint signatures include the active model revision and context settings.

### Classification

Each classifier has 64 hidden units, ReLU, dropout and 14 output logits. Training uses AdamW and `BCEWithLogitsLoss`. At inference, each label receives its own sigmoid probability. The model returns an empty set when all probabilities fall below the threshold.

## Run individual stages

Use `--data` to select a dataset and `--config` to select an experiment configuration. Use the same `--text-encoder` on all stages, including prediction. MiniLM writes to `outputs/<name>/` and ModernBERT to `outputs/<name>_modernbert/`. Reusing a name and encoder updates that run.

```powershell
python -m src prepare --data configs/english.yaml --text-encoder modernbert
python -m src encode --data configs/english.yaml --text-encoder modernbert --offline
python -m src train --data configs/english.yaml --text-encoder modernbert
python -m src evaluate --data configs/english.yaml --text-encoder modernbert
python -m src predict --data configs/english.yaml --text-encoder modernbert
```

| Stage | Outputs |
|---|---|
| prepare | `manifest.jsonl` records file pairs, hashes, groups and folds. `dataset_stats.json` lists label counts and excluded duplicates. |
| encode | Caches embeddings in `cache/features/`. `features.json` records input and encoded content token counts for each tokenizer. `selections.jsonl` stores every sentence in article order with its similarity and weight. A null index denotes the headline. Body indices start at zero. |
| train | Saves out-of-fold probabilities in `oof.npz`, thresholds and fusion weights in `selection.json`, and heads refitted on all eligible training rows in `heads.pt`. Also generates evaluation reports. |
| evaluate | Regenerates `summary.md`, `metrics.json`, `errors.jsonl` and `review.html` under `oof/` from saved validation predictions. |
| predict | Loads the fitted heads and writes TSV files, probabilities and settings under `predictions/<split>/` in input order. For dev and test, each TSV also gets its own ZIP archive. |

The `run` command executes the full pipeline. Files in `predictions/trial_demo/` demonstrate the export format using examples the refitted models have seen. Use `oof/` to inspect held-out predictions. Git ignores raw news data, caches and generated outputs.

## Connect the official dataset

Extract the files from the [English 2a competition](https://artist.math.unipd.it/competitions/8/). Copy the [English configuration template](configs/english.example.yaml), then adjust paths to match the extracted files. Add one `train` source per batch. Remove the dev entry if the development data is unavailable.

```powershell
Copy-Item configs/english.example.yaml configs/english.yaml
# Update the paths in configs/english.yaml before running the experiment.
python -m src run --data configs/english.yaml
```

- Set `documents` to the source directory. Specify exactly one of `annotations` or `list` per source. Configuration paths are relative to the project root.
- Use a headerless UTF-8 file for `annotations`. Each line contains an image filename followed by zero or more tab-separated frames. A filename alone denotes an annotated empty set. Check the spelling and order in [configs/labels.txt](configs/labels.txt) against the official starter kit.
- Use `list` only for dev or test. It contains one image filename per line. Unknown labels are stored as `null`. By default the article has the same stem as the image and a `.txt` extension. For other naming schemes, provide a `pairs` file with one image path and one article path per line, separated by a tab. Both paths are relative to `documents`.

If test data arrives later, copy the [inference template](configs/inference.example.yaml) and update its paths. Inference checks model revisions, feature settings, label order and overlap with the training data.

```powershell
Copy-Item configs/inference.example.yaml configs/inference.yaml
# Update the test paths in configs/inference.yaml.
python -m src run --data configs/inference.yaml --checkpoint outputs/english/heads.pt
python -m src run --data configs/inference.yaml --text-encoder modernbert --checkpoint outputs/english_modernbert/heads.pt
```

## Validation and scoring

Records that share identical image bytes or normalized article text stay in the same group, including indirect matches. If a group spans training and evaluation data, the pipeline excludes its training records. Five training folds balance common labels, empty sets and fold sizes as closely as possible. A frame with a single positive example cannot appear in every fold.

Each model uses one global threshold selected on pooled out-of-fold predictions. Late fusion also tunes the image weight. These scores reflect model selection. Use held-out dev or test data to estimate generalization.

The shuffle diagnostic swaps articles across groups within each validation fold while keeping the fitted model and threshold fixed. It runs for early and late fusion using uniform full-article vectors. Guided weights depend on the original image pairing. See `shuffled` in `oof/metrics.json`.

The local scorer treats an empty set as a derived `None` label by default. It also reports Micro-F1 and Macro-F1 over the 14 original frames, per-frame support and the false-positive rate on empty examples. A zero denominator yields an F1 of zero. Set `evaluation.include_none` to choose the scoring convention for threshold selection and the primary scores.

The official scorer is still pending integration. Before reporting results, verify scoring and submission filenames against the [task instructions](https://propaganda.math.unipd.it/semeval2027task9/) and starter kit. Each export contains one row per image, tab-separated labels and a blank label field for empty predictions.
