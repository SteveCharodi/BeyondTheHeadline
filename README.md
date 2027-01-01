# Visual framing in news · SemEval 2027 Task 9, Subtask 2a

Given an English news article and its photograph, the system predicts which of 14 frames the image conveys. A photograph can have several frames or none. Training uses only image annotations. See [Project design](PROJECT_DESIGN.md) for the research questions and experimental controls.

## Quick start

Run these commands from the project root. Both encoders and the English trial data are already available on this machine.

```powershell
python -m src run --offline
python -m pytest -q
```

[Open the sample review page](outputs/trial/oof/review.html) in a browser and use the arrow keys to move between images. Each example shows the original photograph, human annotations, out-of-fold predictions and the sentences CLIP selected. You can also double-click `outputs/trial/oof/review.html` in File Explorer. The page works without a server.

**The default run uses only five English trial examples.** Each validation fold contains a single example, so the pipeline skips the text-shuffling diagnostic. Use these scores to check that the pipeline runs. The sample is too small to compare model quality.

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
| `early` | Image embedding concatenated with a MiniLM embedding of the headline and opening paragraphs, 896 dimensions in total | Measure the contribution of article context |
| `late` | Weighted average of image and text probabilities, with image weight α | Compare fusion strategies |
| `guided` | Early fusion using sentences selected by CLIP | Test whether image-guided retrieval helps |
| `first`, `random` | Early fusion using the same number of opening or randomly selected sentences | Control for sentence count and selection strategy |

The internal text classifier contributes only to late fusion. To run the three main models and `guided` alone, set `training.sentence_controls` to `false` in [configs/experiment.yaml](configs/experiment.yaml).

- The sentence splitter uses paragraph boundaries and English punctuation. [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) truncates each sentence to its token limit and ranks sentences by cosine similarity to the image. The default selection keeps the three highest-scoring sentences in article order.
- [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) encodes the headline and selected text with a default budget of 256 subword tokens. The pipeline applies masked mean pooling and L2 normalization. Both encoders stay frozen. Classifier heads train on the CPU.
- Each classifier has 64 hidden units, ReLU, dropout and 14 output logits. Training uses AdamW and `BCEWithLogitsLoss`. At inference, each label receives its own sigmoid probability. The model returns an empty set when all probabilities fall below the threshold.

## Run individual stages

Commands default to [configs/trial.yaml](configs/trial.yaml). Use `--data` to select a dataset and `--config` to select an experiment configuration. Results go to `outputs/<name>/`. Reusing a name updates the files for that run.

```powershell
python -m src prepare
python -m src encode --offline
python -m src train
python -m src evaluate
python -m src predict
```

| Stage | Outputs |
|---|---|
| prepare | `manifest.jsonl` records file pairs, hashes, groups and folds. `dataset_stats.json` lists label counts and excluded duplicates. |
| encode | Rechecks inputs and caches embeddings in `cache/features/`. `features.json` records token retention. `selections.jsonl` stores selected sentences, indices and similarity scores. |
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
```

## Validation and scoring

Records that share identical image bytes or normalized article text stay in the same group, including indirect matches. If a group spans training and evaluation data, the pipeline excludes its training records. Five training folds balance common labels, empty sets and fold sizes as closely as possible. A frame with a single positive example cannot appear in every fold.

Each model uses one global threshold selected on pooled out-of-fold predictions. Late fusion also tunes the image weight. These scores reflect model selection. Use held-out dev or test data to estimate generalization.

The shuffle diagnostic swaps articles across groups within each validation fold while keeping the fitted model and threshold fixed. It runs for early and late fusion using the article opening. See `shuffled` in `oof/metrics.json`.

The local scorer treats an empty set as a derived `None` label by default. It also reports Micro-F1 and Macro-F1 over the 14 original frames, per-frame support and the false-positive rate on empty examples. A zero denominator yields an F1 of zero. Set `evaluation.include_none` to choose the scoring convention for threshold selection and the primary scores.

The official scorer is still pending integration. Before reporting results, verify scoring and submission filenames against the [task instructions](https://propaganda.math.unipd.it/semeval2027task9/) and starter kit. Each export contains one row per image, tab-separated labels and a blank label field for empty predictions.
