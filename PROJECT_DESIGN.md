# Multi-label visual framing in news photographs

See the [README](README.md) for commands, configuration and input formats. The English runs have separate review pages for [MiniLM](outputs/english/oof/review.html) and [ModernBERT](outputs/english_modernbert/oof/review.html).

**Research question**  
Does the accompanying article help a model identify the frames conveyed by a news photograph? Does weighting sentences by their visual relevance improve on uniform pooling of the same article?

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
4. Run frozen encoders in inference mode. Cache embeddings with sample IDs, model revisions, text boundaries and pooling settings. Keep the image processor tied to the CLIP checkpoint. Fit any additional normalization parameters using only the training portion of each fold.

## 3. Shared encoders and four main models

[CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/blob/main/config.json) maps images and text into a common 512-dimensional space. This makes the cosine similarity of each sentence to the photograph directly usable as a relevance signal. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) supplies a separate 384-dimensional representation of each sentence for the classifier. Both encoders stay frozen.

Use the headline once when present and every body sentence. Each tokenizer splits overlong units into consecutive non-overlapping windows, with 75 content tokens for CLIP and 254 for MiniLM at the default settings. MiniLM averages all non-padding positions in each window. Combine the L2-normalized windows of a split sentence in proportion to their content lengths, then normalize the result. Each sentence gets one vector per encoder. Verify the input and encoded content token counts in `features.json`. Attention operates within each window, so cross-sentence context can be lost even with full token coverage.

The alternative text branch uses frozen [ModernBERT Embed](https://huggingface.co/nomic-ai/modernbert-embed-base) to encode the headline and body jointly. Each window has up to 2,048 positions including the task prefix and special tokens. Use character offsets to average the contextual token states within each sentence. Accumulate all parts of an oversized sentence before normalizing its vector. The resulting 768-dimensional vectors use the same CLIP sentence order and pooling weights as the baseline. The window boundary limits cross-sentence attention.

Use the same grouped folds, seed, training settings and threshold grid for both runs. Changing the pretrained encoder also changes the tokenizer, vector dimension and classifier input size. A difference between these runs cannot isolate the effect of context length alone.

```mermaid
flowchart TD
    I[News photograph] --> V[Frozen CLIP image encoder]
    T[Headline and all sentences] --> S[MiniLM or ModernBERT Embed]
    T --> U[Frozen CLIP text encoder]
    V --> X[Image embedding · 512 dimensions]
    S --> E[Sentence embeddings · 384 or 768 dimensions]
    E --> Y[Uniform mean]
    X --> W[Cosine similarities and softmax]
    U --> W
    W --> G[Weighted mean]
    E --> G
    G --> D[D · Image-guided early fusion classifier]
    X --> D
    X --> A[A · Image classifier]
    Y --> H[Internal text branch for late fusion]
    X --> F[Concatenate · 896 or 1280 dimensions]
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
| B · Early fusion | Concatenate embeddings, then map 896 or 1,280 → 14 | Compare with A to estimate the benefit of text. |
| C · Late fusion | Reuse A’s predictions and combine them with the internal text branch using `p = α × p_img + (1 − α) × p_text`. | Compare with B to assess when to fuse the modalities. |
| D · Image-guided weighted pooling | Concatenate the image and the weighted article vector, then map 896 or 1,280 → 14 | Compare with B within each encoder to isolate the effect of image-based weighting. |

Arrows in the table indicate input and output dimensions. All classifier heads share the same architecture, with input dimension `d` varying by branch.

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

For B and C, keep the fusion model and threshold fixed. Within each validation fold, swap articles across groups so that no image receives its original article. Repeat 20 times and report the difference between the correctly paired score and the mean shuffled score. A decline indicates sensitivity to pairing. D would require recomputing sentence weights for each new pairing.

### Error analysis

Compare A with B, C and D for each image and label. Record correct frames recovered by fusion and new false positives. For selected cases, document visual evidence, relevant article sentences and the reason for the judgment. For example, a hospital budget story may feature a ward photograph. Check whether the budget discussion alone prompted an Economic prediction.

### Image-guided weighting and controls

For each article, let `s_i` be the CLIP cosine similarity of sentence i to the photograph and `e_i` its text embedding. Compute `w = softmax(s / temperature)` over all units in the article. Use a temperature of 0.01 for the encoder comparison. Model D uses `normalize(sum_i w_i e_i)`. B and the text branch of C use `normalize(mean_i e_i)`. Within each encoder, the comparison between B and D holds the input sentences, head architecture, initialization and training batches fixed. Weighting adds no trainable parameters.

Inspect the sentence weights in `oof/review.html`. A high weight indicates visual relevance according to CLIP. Assess whether it helps identify the annotated frame using held-out predictions. Optional controls pool the headline with the first three, three randomly selected or the three highest-scoring body sentences. Enable them with `training.sentence_controls`.

## 5. Project structure

```text
configs/experiment.yaml       Models, random seed, thresholds and fusion weights
data/raw/                     Original data and any official scoring scripts
outputs/<name>/manifest.jsonl Image–article pairs, labels and fixed partitions
cache/                        Versioned embeddings and sample IDs
src/prepare.py                Pairing, label validation, grouping and splitting
src/encode.py                 Image embeddings, sentence vectors and full-article pooling
src/modernbert.py             Document windows and contextual sentence pooling
src/models.py                 Classifier heads and probability fusion
src/train.py                  Training and out-of-fold probabilities
src/evaluate.py               Threshold search, local metrics and error analysis
src/review.py                 Local review of images, sentences and predictions
src/predict.py                TSV and ZIP exports in official list order
outputs/                      Settings, thresholds, predictions and reports
```

The four team members should agree on manifest fields, label order, fold assignments and prediction format before comparing runs. Keep image and text probabilities aligned by sample ID so late fusion can reuse both sets of 14 scores. Include tests for annotated empty sets, unknown labels, duplicate pairs and multi-label exports.
