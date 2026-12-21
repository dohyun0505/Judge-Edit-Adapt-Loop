"""Shared pieces for the Lecture 19 reproductions: seeds, FID, precision/recall, timing log.

Seeds: one master seed (25). Every random stream is np.random.SeedSequence(MASTER, spawn_key=(experiment, repeat, set)),
so any set can be regenerated on its own. Smaller sample sizes are prefixes of the largest draw (nested sets).
"""
import json
import os
import time

import numpy as np
import scipy.linalg as sl
from scipy.spatial.distance import cdist

MASTER = 25
EXP = {"fig1_gauss": 1, "fig1_sd": 2, "fig3": 3}
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "repro")


def rng(exp, *key):
    return np.random.default_rng(np.random.SeedSequence(MASTER, spawn_key=(EXP[exp], *key)))


def fid_from_stats(mu1, s1, mu2, s2, eps=1e-6):
    """Frechet distance (Heusel et al. 2017), as in pytorch-fid / clean-fid: offset the diagonal if sqrtm is singular."""
    diff = mu1 - mu2
    covmean, _ = sl.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = sl.sqrtm((s1 + off).dot(s2 + off))
    covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def fid(a, b):
    return fid_from_stats(a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False))


def precision_recall(real, gen, k=3):
    """Improved precision and recall (Kynkaanniemi et al. 2019): k-NN balls around each set's samples."""
    def radii(x):
        return np.sort(cdist(x, x), axis=1)[:, k]  # column 0 is the point itself
    rr, rg = radii(real), radii(gen)
    d = cdist(gen, real)
    precision = float((d <= rr[None, :]).any(1).mean())
    recall = float((d.T <= rg[None, :]).any(1).mean())
    return precision, recall


class Timer:
    """Records wall time per stage into <out>/times.json (merged with earlier runs)."""

    def __init__(self, out, name):
        self.path = os.path.join(out, "times.json")
        self.name = name
        self.t = json.load(open(self.path)) if os.path.exists(self.path) else {}

    def __call__(self, stage, seconds, **extra):
        self.t.setdefault(self.name, {})[stage] = {"s": round(seconds, 2), **extra,
                                                   "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        json.dump(self.t, open(self.path, "w"), indent=1)
