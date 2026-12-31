"""Multi-task loss: layer segmentation (weighted CE + Dice) + boundary heatmaps (weighted BCE)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .boundaries import IGNORE


class MultiTaskLoss(nn.Module):
    def __init__(self, proto, w_hm=1.0, w_dice=0.5, w_bnd=2.0, fluid_w=2.0, bg_w=0.5):
        super().__init__()
        C = proto.n_classes
        cw = torch.ones(C)
        cw[0] = bg_w
        cw[proto.rbr_id] = bg_w
        cw[proto.fluid_id] = fluid_w
        self.register_buffer("cw", cw)
        self.C = C
        self.w_hm, self.w_dice, self.w_bnd = w_hm, w_dice, w_bnd

    def forward(self, out, label, hm):
        B = hm.shape[1]
        logits, hm_logits = out[:, :self.C], out[:, self.C:self.C + B]
        valid = (label != IGNORE)
        ce = F.cross_entropy(logits, label, weight=self.cw, ignore_index=IGNORE, reduction="none")
        w = 1.0 + self.w_bnd * hm.max(dim=1).values
        vf = valid.float()
        ce = (ce * w * vf).sum() / (w * vf).sum().clamp_min(1.0)

        p = F.softmax(logits, dim=1) * vf[:, None]
        y = F.one_hot(label.clamp_max(self.C - 1), self.C).permute(0, 3, 1, 2).float() * vf[:, None]
        inter = (p * y).sum(dim=(0, 2, 3))
        denom = p.sum(dim=(0, 2, 3)) + y.sum(dim=(0, 2, 3))
        d = (2 * inter + 1e-4) / (denom + 1e-4)
        present = y.sum(dim=(0, 2, 3)) > 0
        dice = d[present].mean() if present.any() else d.mean()

        wb = 1.0 + 4.0 * hm
        hm_bce = (F.binary_cross_entropy_with_logits(hm_logits, hm, reduction="none") * wb).mean() / wb.mean()
        loss = ce + self.w_dice * (1.0 - dice) + self.w_hm * hm_bce
        return loss, dict(ce=ce.detach(), dice=dice.detach(), hm=hm_bce.detach())
