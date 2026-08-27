"""
Losses.

Two deliberate departures from the reference, both of which are ablations rather
than assumptions:

1. **Fixed vs per-batch positive weighting.** The reference recomputes
   `pos_weight = n_neg / n_pos` from every batch and clamps it to [0.1, 10]. On a
   corpus that is 49.9%/50.1% balanced by construction, that quantity is ~1.0
   plus sampling noise, so the reference is injecting a small random rescaling of
   the loss at every step for no benefit. `pos_weight_mode` lets A1 reproduce the
   reference exactly and the ablation test whether removing it helps.

2. **Masked auxiliary losses.** midfiller/endfiller are unannotated on ~21% of
   rows, encoded as -1 by the data pipeline. Those rows contribute nothing to the
   auxiliary terms but still contribute to the endpoint term.

The confound to keep in mind for A3: the Stage 1 audit found the auxiliary NaN
mask is identical for both labels and appears to be a property of the source
corpus, so the auxiliary heads may be learning corpus identity. `scripts/audit_data.py`
tests that directly, and A3 must be evaluated on a source-held-out split.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class EndpointLoss(nn.Module):
    def __init__(self, pos_weight_mode: str = "none", clamp=(0.1, 10.0)):
        super().__init__()
        if pos_weight_mode not in {"none", "per_batch", "fixed"}:
            raise ValueError(f"unknown pos_weight_mode {pos_weight_mode!r}")
        self.pos_weight_mode = pos_weight_mode
        self.clamp = clamp
        self.fixed_weight = 1.0

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = logits.view(-1)
        labels = labels.view(-1).float()
        if self.pos_weight_mode == "per_batch":
            n_pos = (labels == 1).sum()
            n_neg = (labels == 0).sum()
            w = (n_neg / n_pos.clamp(min=1)).clamp(*self.clamp) if n_pos > 0 else torch.tensor(1.0)
            return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=w.to(logits.device))
        if self.pos_weight_mode == "fixed":
            w = torch.tensor(self.fixed_weight, device=logits.device)
            return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=w)
        return F.binary_cross_entropy_with_logits(logits, labels)


def masked_bce(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """
    BCE over annotated rows only. `labels` uses -1 for "not annotated".

    Returns (loss, n_used). When a batch happens to contain no annotated rows the
    loss is a real zero tensor connected to the graph, not a Python 0 -- otherwise
    backward() breaks on that step.
    """
    mask = labels >= 0
    n = int(mask.sum())
    if n == 0:
        return logits.sum() * 0.0, 0
    return F.binary_cross_entropy_with_logits(logits.view(-1)[mask], labels[mask].float()), n


class MultiTaskLoss(nn.Module):
    """L = w_end * L_endpoint + w_mid * L_midfiller + w_end_fill * L_endfiller"""

    def __init__(
        self,
        w_endpoint: float = 1.0,
        w_midfiller: float = 0.2,
        w_endfiller: float = 0.2,
        pos_weight_mode: str = "none",
    ):
        super().__init__()
        self.endpoint_loss = EndpointLoss(pos_weight_mode)
        self.w = {"endpoint": w_endpoint, "midfiller": w_midfiller, "endfiller": w_endfiller}

    def forward(self, outputs, batch) -> tuple[torch.Tensor, dict]:
        if not isinstance(outputs, dict):
            loss = self.endpoint_loss(outputs, batch["endpoint"])
            return loss, {"endpoint": float(loss.detach())}

        parts = {}
        total = self.w["endpoint"] * self.endpoint_loss(outputs["endpoint"], batch["endpoint"])
        parts["endpoint"] = float(total.detach())

        for aux in ("midfiller", "endfiller"):
            if aux not in outputs:
                continue
            l, n = masked_bce(outputs[aux], batch[aux])
            parts[aux] = float(l.detach())
            parts[f"{aux}_n"] = n
            total = total + self.w[aux] * l

        parts["total"] = float(total.detach())
        return total, parts
