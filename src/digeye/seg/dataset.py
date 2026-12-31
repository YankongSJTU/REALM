"""Training / inference datasets for the Duke OCT layer task.

Samples are prepared once in the parent process (label map + boundary heatmaps per
(grader, slice)) and only the geometric/photometric augmentation runs in the workers.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .boundaries import IGNORE, boundary_heatmaps, fill_boundaries_safe, labels_from_boundaries

cv2.setNumThreads(0)


def normalize_image(img_u8, lo=0.5, hi=99.5):
    """Percentile clip to [0, 1] then per-image standardisation (matches ImageNet-ish scale)."""
    x = img_u8.astype(np.float32) / 255.0
    a, b = np.percentile(x, (lo, hi))
    x = np.clip((x - a) / max(b - a, 1e-6), 0.0, 1.0)
    return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)


def prepare_sample(eye, g, s, proto, sigma=1.0):
    """img float32 (H,W), label uint8 (H,W), hm float32 (B,H,W), ref boundaries (B,W) with NaN."""
    img = eye["images"][s]
    b_ref = eye["boundaries"][g, s]
    b = fill_boundaries_safe(b_ref)
    H = img.shape[0]
    hm = boundary_heatmaps(b, H, sigma)
    lab = labels_from_boundaries(b, H, proto, fluid=eye["fluid"][g, s] > 0)
    return normalize_image(img), lab, hm, b_ref


def _warp(img, lab, hm, M, shape):
    img2 = cv2.warpAffine(img, M, shape, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    lab2 = cv2.warpAffine(lab, M, shape, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
    hmc = np.ascontiguousarray(hm.transpose(1, 2, 0))                 # OpenCV wants (H, W, C)
    hm2 = cv2.warpAffine(hmc, M, shape, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return img2, lab2, np.ascontiguousarray(hm2.transpose(2, 0, 1))


class DukeSliceDataset(Dataset):
    """One item = one annotated B-scan with one grader's markings (random grader when training)."""

    def __init__(self, eyes, items, proto, train=True, graders=(0, 1), sigma=1.0, seed=0):
        self.eyes, self.items, self.proto = eyes, items, proto
        self.train, self.graders = train, graders
        self.rng = np.random.default_rng(seed)
        self.cache = {}
        for eye, s in items:
            for g in graders:
                self.cache[(eye, g, s)] = prepare_sample(eyes[eye], g, s, proto, sigma)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        eye, s = self.items[idx]
        g = int(self.rng.choice(self.graders)) if self.train else self.graders[0]
        x, lab, hm, _ = self.cache[(eye, g, s)]
        if self.train:
            r = self.rng
            H, W = x.shape
            if r.random() < 0.5:                                    # horizontal flip
                x = x[:, ::-1].copy()
                hm = hm[:, :, ::-1].copy()
                lab = lab[:, ::-1].copy()
            if r.random() < 0.8:                                    # affine
                M = cv2.getRotationMatrix2D((W / 2, H / 2), r.uniform(-5, 5), r.uniform(0.9, 1.15))
                M[:, 2] += (r.uniform(-30, 30), r.uniform(-30, 30))
                x, lab, hm = _warp(x, lab, hm, M, (W, H))
            a, bb = r.uniform(0.7, 1.4), r.uniform(-0.25, 0.25)     # contrast / brightness
            m = float(x.mean())
            x = np.clip((x - m) * a + m + bb, -6, 6).astype(np.float32)
            if r.random() < 0.3:
                x = (x + r.normal(0, r.uniform(0.01, 0.05), x.shape)).astype(np.float32)
            if r.random() < 0.2:
                x = cv2.GaussianBlur(x, (int(r.choice([3, 5])),) * 2, 0)
            if r.random() < 0.2:
                gam, mn = r.uniform(0.75, 1.3), float(x.min())
                x = (np.exp(gam * np.log(np.clip(x - mn, 1e-6, None))) + mn).astype(np.float32)
        return dict(image=torch.from_numpy(np.ascontiguousarray(x[None])),
                    label=torch.from_numpy(lab.astype(np.int64)),
                    hm=torch.from_numpy(np.ascontiguousarray(hm)))


class DukeEyeInference(Dataset):
    """All B-scans of a list of eyes (no augmentation, image only)."""

    def __init__(self, eyes, eye_ids):
        self.eyes, self.eye_ids = eyes, eye_ids
        self.index = [(e, s) for e in eye_ids for s in range(eyes[e]["images"].shape[0])]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        e, s = self.index[i]
        return torch.from_numpy(normalize_image(self.eyes[e]["images"][s])[None])
