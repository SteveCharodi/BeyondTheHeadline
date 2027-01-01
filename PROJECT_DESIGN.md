# Multi-label visual framing in news photographs

See the [README](README.md) for commands, configuration and input formats. After running `python -m src run --offline`, open the [English trial review page](outputs/trial/oof/review.html).

**Research question**  
Does the accompanying article help a model identify the frames conveyed by a news photograph? When does the article lead the model to predict frames that the photograph does not support?

**Task**  
We use the English data from [SemEval 2027 Task 9, Subtask 2a](https://propaganda.math.unipd.it/semeval2027task9/). Each example pairs a photograph with a headline and article body. All models predict the same 14 image frames, including the possibility of an empty set. Subtask 2a provides no human-annotated paragraph frames as inputs.

## 1. Data sources

| Role | Dataset | Use and limitations |
|---|---|---|
| Main experiment | [English Subtask 2a on Codabench](https://artist.math.unipd.it/competitions/8/) | Apply under My Submissions and accept the terms. After approval, download the training data, development list and starter kit under Files. Record the release version and actual sample counts. |
| Pipeline checks | [Official trial archive](https://propaganda.math.unipd.it/semeval2027task9/data/trialdataSemEval2027Task9.zip) | Five examples per language across four languages. Keep the [English trial examples](data/trial_en.jsonl) separate from the main experiment. |
| Possible extension | [Bulgarian, Portuguese and Russian task data](https://propaganda.math.unipd.it/semeval2027task9/) | The organizers allow multilingual training. First add images and image labels to the visual branch and evaluate on the same English split. For multilingual fusion experiments, use the same multilingual encoder in the English control. |
| Auxiliary analysis | [MM-Framing](https://huggingface.co/datasets/copenlu/mm-framing) | The public table provides headlines, URLs and automatic text and image annotations. It omits original images and full articles. Use it to study disagreement between modalities. Check for overlap before augmentation because the organizers used some human annotations from [this study](https://aclanthology.org/2025.emnlp-main.1606/). |
| Methodological reference | [SemEval 2023 Task 3, Subtask 2](https://aclanthology.org/2023.semeval-1.317/) | The 14 labels describe entire articles. The methods can inform long-document processing, but the article labels cannot serve as ground truth for images. |

Section 2 of the proposal reports 496 training records from the first two batches and 55 development images. Among the training records, 82 had no frames, 179 had multiple frames and only one had the Legality label. One photograph appeared twice. Recompute these statistics for the release used in the experiment and retain the per-frame counts alongside the data version.

## 2. Data preparation and reproducibility

We verified all five English trial pairs and their image labels. Three have one frame each, one has multiple frames and one has none. Read the articles and photographs from `raw-documents` and the image labels from `subtask-2-annotations.txt`. Leave paragraph annotations out of the pipeline.

All five filenames end in `.png`, but the files contain one AVIF, three WebP images and one JPEG. Preserve the submission filenames and decode the image content. On this machine, Pillow could not open `EN_TRAIL_1.png` directly. The fallback `imagecodecs.avif_decode(path.read_bytes())` decoded it successfully.

Each manifest row represents one image–article pair. Check the pairing against the official mapping and retain the original image filename for submission.

| Field | Meaning |
|---|---|
| `sample_id`, `image_name`, `article_id` | Unique pair identifier, submission filename and article identifier |
| `image_path`, `article_path`, `language` | Local paths and language. The trial index also records the release batch in `batch`. |
| `labels` | An annotated empty set is `[]` and becomes an all-zero target. Unknown labels are `null` and cannot enter training. |
| `group_id`, `split`, `fold` | Duplicate group, official partition and internal validation fold |

1. Apply EXIF orientation, convert images to RGB and use the CLIP processor for resizing and cropping. Inspect wide photographs for lost details near the edges, such as people or signs. Preserve the headline and paragraph boundaries.
2. Group records that share an article or image hash, including transitive matches. Log cross-split duplicates, keep the official evaluation examples and exclude their matching training records.
3. Split the official training data into five grouped folds. Balance common frames and empty examples where possible. Save the assignments and reuse them for every model. Report when a rare label has too few positives to appear in both training and validation.
4. Run frozen encoders in inference mode. Cache embeddings with sample IDs, model revisions and text selection settings. Keep the image processor tied to the CLIP checkpoint. Fit any additional normalization parameters using only the training portion of each fold.

## 3. Shared encoders and three main models

[CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/blob/main/config.json) produces a 512-dimensional image projection. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) produces a 384-dimensional text embedding. Apply L2 normalization separately to each vector. The initial text input contains the headline and opening paragraphs. Record how often the combined input exceeds MiniLM’s 256-token budget.

```mermaid
flowchart TD
    I[News photograph] --> V[Frozen CLIP image encoder]
    T[Headline and opening paragraphs] --> S[Frozen MiniLM]
    V --> X[Image embedding · 512 dimensions]
    S --> Y[Text embedding · 384 dimensions]
    X --> A[A · Image classifier]
    Y --> H[Internal text branch for late fusion]
    X --> F[Concatenate · 896 dimensions]
    Y --> F
    F --> B[B · Early fusion classifier]
    A --> P[Image probabilities]
    H --> Q[Text probabilities]
    P --> L[C · Late fusion by weighted average]
    Q --> L
```

| Experiment | Computation | Comparison |
|---|---|---|
| A · Image only | 512 → 14 | How well can the photograph alone predict frames? |
| B · Early fusion | Concatenate embeddings, then map 896 → 14 | Compare with A to estimate the benefit of text. |
| C · Late fusion | Reuse A’s predictions and combine them with the internal text branch using `p = α × p_img + (1 − α) × p_text`. | Compare with B to assess when to fuse the modalities. |

Arrows in the table indicate input and output dimensions. A, B and the text branch of C use the same classifier architecture, with input dimension `d` varying by branch.

```text
Linear(d, 64) → ReLU → Dropout(0.3) → Linear(64, 14)
```

Pass logits directly to `BCEWithLogitsLoss` during training. Apply sigmoid at inference. The text branch of C serves only as an input to fusion. It has no separate threshold or reported score. Return an empty set if every probability falls below the threshold.

## 4. Model selection and interpretation

### Thresholds and fusion weights

Pool validation probabilities across folds. Each prediction must come from a model trained without the entire group containing that example. Select one threshold per model from 0.05 to 0.95 in increments of 0.05. For C, also search image weights of 0.25, 0.50 and 0.75. Label the tuned out-of-fold scores as internal model selection results.

### Scoring and held-out evaluation

Use Micro-F1 as the primary metric. Also report Macro-F1, per-frame F1 and positive counts. The empty-set false-positive rate is the fraction of images with no annotated frame that receive at least one predicted frame. The [official instructions](https://propaganda.math.unipd.it/semeval2027task9/) mention a derived `None` label. Check examples with empty sets against the starter kit scorer. Leave the label field blank for empty predictions in submission files.

Fix the architecture, epoch count, thresholds and α before refitting on all eligible training records. Evaluate on the official development set. While development labels remain unavailable, use platform scores and inspect individual examples through the internal out-of-fold predictions.

### Shuffled-text control

Keep the fusion model and threshold fixed. Within each validation fold, swap articles across groups so that no image receives its original article. Repeat 20 times and report the difference between the correctly paired score and the mean shuffled score. A decline indicates sensitivity to pairing. Compare with A to determine whether the article improves overall performance.

### Error analysis

Compare A with B and C for each image and label. Record correct frames recovered by fusion and new false positives. For selected cases, document visual evidence, relevant article sentences and the reason for the judgment. For example, a hospital budget story may feature a ward photograph. Check whether the budget discussion alone prompted an Economic prediction.

### Early fusion extension · Image-guided sentence selection

Split the article into sentences. Rank them by cosine similarity to the image using **the image and text encoders from the same CLIP checkpoint**. Restore the top three sentences to article order and pass them to MiniLM with the headline. CLIP image vectors and MiniLM text vectors occupy different spaces, so direct cosine comparison between them is inappropriate.

Keep the classifier and token budget fixed while comparing the first three sentences, three randomly selected sentences and the three highest-ranked sentences.

## 5. Project structure

```text
configs/experiment.yaml       Models, random seed, thresholds and fusion weights
data/raw/                     Original data and any official scoring scripts
outputs/<name>/manifest.jsonl Image–article pairs, labels and fixed partitions
cache/                        Versioned embeddings and sample IDs
src/prepare.py                Pairing, label validation, grouping and splitting
src/encode.py                 Image and text embeddings and sentence retrieval
src/models.py                 Classifier heads and probability fusion
src/train.py                  Training and out-of-fold probabilities
src/evaluate.py               Threshold search, local metrics and error analysis
src/review.py                 Local review of images, sentences and predictions
src/predict.py                TSV and ZIP exports in official list order
outputs/                      Settings, thresholds, predictions and reports
```

The four team members should agree on manifest fields, label order, fold assignments and prediction format before comparing runs. Keep image and text probabilities aligned by sample ID so late fusion can reuse both sets of 14 scores. Include tests for annotated empty sets, unknown labels, duplicate pairs and multi-label exports.
