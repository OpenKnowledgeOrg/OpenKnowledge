"""Citation-intent neural architectures and deterministic tokenization/inference.

Matches ``citation-intent-package/1`` weights bit-for-bit:
- ``SinglePassMultiTargetEncoder``: one backbone pass per sentence, span + local-window pooling,
  sibling TransformerEncoder cross-attention.
- ``PerTargetEncoder``: one backbone pass per citation wrapped in ``<TARGET_CITE>`` tags.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from openknowledge_core.citation_intent import ArchKind, SentenceTargets


class _Tokenizer(Protocol):
    def __call__(
        self,
        text: list[str],
        *,
        truncation: bool,
        max_length: int,
        return_offsets_mapping: bool,
    ) -> Mapping[str, Sequence[Sequence[object]]]: ...


class _BackboneOutput(Protocol):
    last_hidden_state: Tensor


class _BackboneConfig(Protocol):
    hidden_size: int


class _Backbone(Protocol):
    config: _BackboneConfig

    def __call__(self, *, input_ids: Tensor, attention_mask: Tensor) -> _BackboneOutput: ...


OPEN_TAG = "<TARGET_CITE>"
CLOSE_TAG = "</TARGET_CITE>"
LOCAL_WINDOW = 6
MAX_INDEX = 16


class MarkerTruncatedError(ValueError):
    """Raised when ``max_len`` clips at least one citation marker span."""


@dataclass(frozen=True)
class TokenizedItem:
    """One backbone input; ``rows[i]`` maps ``spans[i]`` back to its target index."""

    input_ids: list[int]
    spans: list[tuple[int, int]]
    rows: list[int]


def char_to_token_span(offsets: Sequence[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    """Inclusive token span overlapping ``[start, end)``, or the nearest real token."""
    real = [(i, s, e) for i, (s, e) in enumerate(offsets) if e > s]
    hits = [i for i, s, e in real if s < end and e > start]
    if hits:
        return hits[0], hits[-1]
    if not real:
        raise ValueError("Text produced no non-special tokens")
    nearest = min(real, key=lambda t: (max(t[1] - end, start - t[2], 0), t[0]))[0]
    return nearest, nearest


def build_items(
    arch: ArchKind,
    tokenizer: _Tokenizer,
    sentences: Sequence[SentenceTargets],
    max_len: int,
) -> list[TokenizedItem]:
    """Tokenize grouped sentences for ``arch``; raises ValueError if ``max_len`` clips a marker."""
    texts: list[str] = []
    spans: list[list[tuple[int, int]]] = []
    rows: list[list[int]] = []

    for sent in sentences:
        marks = sorted(zip(sent.spans, sent.target_indices, strict=True))
        if any(not (0 <= s < e <= len(sent.text)) for (s, e), _ in marks):
            raise ValueError(f"Marker outside text of length {len(sent.text)}: {sent.spans}")
        if arch == "multi_target" and marks:
            texts.append(sent.text)
            spans.append([span for span, _ in marks])
            rows.append([row for _, row in marks])
        elif arch == "per_target":
            for (s, e), row in marks:
                tagged = sent.text[:s] + OPEN_TAG + sent.text[s:e] + CLOSE_TAG + sent.text[e:]
                texts.append(tagged)
                spans.append([(s, e + len(OPEN_TAG) + len(CLOSE_TAG))])
                rows.append([row])

    if not texts:
        return []

    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=max_len,
        return_offsets_mapping=True,
    )
    items: list[TokenizedItem] = []
    for text, ids, offsets, char_spans, target_rows in zip(
        texts,
        encoded["input_ids"],
        encoded["offset_mapping"],
        spans,
        rows,
        strict=True,
    ):
        id_list = [int(tok) for tok in cast(Sequence[int], ids)]
        offset_list = [(int(s), int(e)) for s, e in cast(Sequence[tuple[int, int]], offsets)]
        real_ends = [e for s, e in offset_list if e > s]
        # Spans may nest, so the one that starts last need not end last.
        last_end = max(end for _, end in char_spans)
        if len(id_list) == max_len and (not real_ends or last_end > max(real_ends)):
            raise MarkerTruncatedError(
                f"max_len={max_len} cuts off a marker; text prefix={text[:80]!r}"
            )
        tok_spans = [char_to_token_span(offset_list, s, e) for s, e in char_spans]
        items.append(TokenizedItem(input_ids=id_list, spans=tok_spans, rows=target_rows))
    return items


def collate(items: Sequence[TokenizedItem], device: torch.device) -> dict[str, Tensor]:
    """Right-pad sequence lengths to multiples of 32 and target counts to powers of 2."""
    length = math.ceil(max(len(i.input_ids) for i in items) / 32) * 32
    max_k = max(len(i.spans) for i in items)
    k = 1 if max_k <= 1 else 2 ** math.ceil(math.log2(max_k))

    ids = torch.zeros(len(items), length, dtype=torch.long)
    mask = torch.zeros(len(items), length, dtype=torch.long)
    spans = torch.zeros(len(items), k, 2, dtype=torch.long)
    cites = torch.zeros(len(items), k, dtype=torch.bool)
    for b, item in enumerate(items):
        ids[b, : len(item.input_ids)] = torch.tensor(item.input_ids, dtype=torch.long)
        mask[b, : len(item.input_ids)] = 1
        spans[b, : len(item.spans)] = torch.tensor(item.spans, dtype=torch.long)
        cites[b, : len(item.spans)] = True
    return {
        "input_ids": ids.to(device),
        "attention_mask": mask.to(device),
        "spans": spans.to(device),
        "cite_mask": cites.to(device),
    }


class CitationEncoder(nn.Module):
    """Shared masked sentence, span and local-window pooling over a Transformer backbone."""

    num_classes: int

    def __init__(self, backbone: _Backbone, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes

    def pooled(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        attention = batch["attention_mask"]
        spans = batch["spans"]
        hidden: Tensor = self.backbone(
            input_ids=batch["input_ids"], attention_mask=attention
        ).last_hidden_state
        hidden = hidden.masked_fill(attention[..., None] == 0, 0.0)
        position = torch.arange(hidden.shape[1], device=hidden.device)
        first = spans[..., :1]
        last = spans[..., 1:]
        end = attention.sum(1)[:, None, None] - 1

        def mean(mask: Tensor) -> Tensor:
            m = mask.to(hidden.dtype)
            return torch.bmm(m, hidden) / m.sum(-1, keepdim=True).clamp_min(1)

        sentence = mean(attention[:, None]).expand(-1, spans.shape[1], -1)
        span = mean((position >= first) & (position <= last))
        local = mean(
            (position >= (first - LOCAL_WINDOW).clamp_min(1))
            & (position <= torch.minimum(last + LOCAL_WINDOW, end))
        )
        return sentence, span, local


class PerTargetEncoder(CitationEncoder):
    """``[sentence; local]`` -> LayerNorm -> MLP -> C logits."""

    def __init__(self, backbone: _Backbone, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__(backbone, num_classes)
        d = int(backbone.config.hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, num_classes),
        )

    def forward(self, batch: Mapping[str, Tensor]) -> Tensor:
        sentence, _, local = self.pooled(batch)
        return self.head(torch.cat([sentence, local], dim=-1))


class SinglePassMultiTargetEncoder(CitationEncoder):
    """One pass per sentence: ``[sentence; span; local]`` per target, then sibling attention."""

    def __init__(self, backbone: _Backbone, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__(backbone, num_classes)
        d = int(backbone.config.hidden_size)
        self.project = nn.Sequential(
            nn.LayerNorm(3 * d),
            nn.Linear(3 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.index = nn.Embedding(MAX_INDEX, d)
        nn.init.normal_(self.index.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d,
            nhead=4,
            dim_feedforward=2 * d,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.siblings = nn.TransformerEncoder(
            layer,
            num_layers=2,
            norm=nn.LayerNorm(d),
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(d, num_classes)

    def forward(self, batch: Mapping[str, Tensor]) -> Tensor:
        cites = batch["cite_mask"]
        x = self.project(torch.cat(self.pooled(batch), dim=-1))
        index = torch.arange(cites.shape[1], device=cites.device).clamp_max(MAX_INDEX - 1)
        attended = self.siblings(x + self.index(index), src_key_padding_mask=~cites)
        return self.head(x + attended)


def build_architecture(arch: ArchKind, backbone: _Backbone, num_classes: int) -> CitationEncoder:
    if arch == "multi_target":
        return SinglePassMultiTargetEncoder(backbone, num_classes)
    return PerTargetEncoder(backbone, num_classes)


@torch.inference_mode()
def predict_logits(
    model: CitationEncoder,
    items: Sequence[TokenizedItem],
    n_rows: int,
    *,
    batch_size: int = 32,
    sort_by_length: bool = True,
) -> npt.NDArray[np.float32]:
    """Float32 eval-mode logits ``[n_rows, C]``; rows without an item stay NaN."""
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Deterministic inference requires float32 weights")
    # Disable PyTorch MHA fused fastpath so inference matches training numerics identically.
    torch.backends.mha.set_fastpath_enabled(False)
    device = next(model.parameters()).device
    order = list(range(len(items)))
    if sort_by_length:
        order.sort(key=lambda i: len(items[i].input_ids))
    out = np.full((n_rows, model.num_classes), np.nan, dtype=np.float32)
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(order), batch_size):
            chunk = [items[i] for i in order[start : start + batch_size]]
            logits: npt.NDArray[np.float32] = model(collate(chunk, device)).cpu().numpy()
            for item, scores in zip(chunk, logits, strict=True):
                out[item.rows] = scores[: len(item.rows)]
    finally:
        model.train(was_training)
    return out
