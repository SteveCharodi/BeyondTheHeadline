"""Jointly encode news articles and recover one contextual vector per sentence."""

from bisect import bisect_left, bisect_right

import torch
from torch.nn import functional as F


PREFIX = "classification:"


def article_windows(article, lines, tokenizer, limit):
    """Map the original article tokens to sentences and split only when needed.

    Tokenizing once preserves punctuation, paragraph breaks and byte-level tokens.
    Each window gets the Nomic task prefix and its own CLS and SEP. A token with
    owner -1 provides context without contributing to any sentence mean.
    """
    text = PREFIX + " " + article
    encoded = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False
    )
    offsets = encoded["offset_mapping"]
    first = next(i for i, (_, end) in enumerate(offsets) if end > len(PREFIX))
    header = [tokenizer.cls_token_id, *encoded["input_ids"][:first]]
    ids = encoded["input_ids"][first:]
    capacity = limit - len(header) - 1
    if capacity < 1:
        raise ValueError("ModernBERT needs space for the task prefix, CLS, SEP and content")

    # Match repeated sentences in order. The splitter only changes whitespace.
    ends = []
    cursor = len(PREFIX)
    for line in lines:
        start = text.find(line, cursor)
        if start < 0 or text[cursor:start].strip():
            raise ValueError("Sentence boundaries disagree with the original article")
        cursor = start + len(line)
        ends.append(cursor)
    if not ends or text[cursor:].strip():
        raise ValueError("Missing article content in the sentence list")

    # A byte-level token may include the space before the first word of a sentence.
    # Its end offset places that word in the correct sentence.
    owners = [
        -1 if text[start:end].isspace() else bisect_left(ends, end)
        for start, end in offsets[first:]
    ]
    if set(owners) - {-1} != set(range(len(lines))):
        raise ValueError("Every sentence must have at least one ModernBERT token")

    # Break at the last complete sentence that fits. Only an oversized sentence
    # needs a cut inside it. Each content token occurs in exactly one window.
    cuts = [i for i in range(1, len(ids)) if owners[i - 1] >= 0 and owners[i - 1] != owners[i]]
    windows = []
    start = 0
    while start < len(ids):
        stop = min(start + capacity, len(ids))
        if stop < len(ids):
            pos = bisect_right(cuts, stop)
            if pos and cuts[pos - 1] > start:
                stop = cuts[pos - 1]
        inputs = header + ids[start:stop] + [tokenizer.sep_token_id]
        windows.append((inputs, owners[start:stop]))
        start = stop
    return windows, len(ids)


def contextual_sentences(article, lines, tokenizer, model, limit, device):
    """Pool contextual token states by their sentence IDs, in original CLIP order.

    Process one window at a time to bound GPU memory. Summing token states and
    counts across windows gives a single mean even for a very long sentence.
    """
    windows, total = article_windows(article, lines, tokenizer, limit)
    sums = torch.zeros((len(lines), model.config.hidden_size), device=device)
    counts = torch.zeros(len(lines), device=device)
    encoded = 0
    for inputs, owners in windows:
        # No padding is required for a single window. The prompt influences
        # attention, but only article tokens are eligible for sentence pooling.
        ids = torch.tensor([inputs], device=device)
        hidden = model(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
        content = hidden[0, -(len(owners) + 1) : -1]
        encoded += len(content)
        owner = torch.tensor(owners, device=device)
        valid = owner >= 0
        indices = owner[valid]
        sums.index_add_(0, indices, content[valid].float())
        counts.index_add_(0, indices, torch.ones_like(indices, dtype=counts.dtype))
    if encoded != total or (counts == 0).any():
        raise ValueError("Incomplete ModernBERT article or sentence coverage")
    vectors = F.normalize(sums / counts.unsqueeze(1), dim=-1)
    stats = {"input_tokens": total, "encoded_tokens": encoded, "windows": len(windows)}
    return vectors, stats
