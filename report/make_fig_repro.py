"""Report Figure 1: Lecture 19 Fig. 1 / Fig. 3 reproduction in one row (CPU only, reads saved results).

(a) FID between two sets of the same 64-d Gaussian vs m (5 repeats, lecture values marked)
(b) FID between two independent SD 1.5 sample sets vs m (5 random subsets of 2000-image pools), m <= 1000
(c, d) Fig. 3: model A (drops one mode) and model B (blurred), same FID, opposite precision/recall (repeat 0)

  python report/make_fig_repro.py      (from the repository root)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from repro.fig_gauss import fig3, LECTURE_FIG1  # noqa: E402

R = os.path.join(ROOT, "runs", "repro")
OUT = os.path.join(ROOT, "report", "figs")
os.makedirs(OUT, exist_ok=True)

g = json.load(open(os.path.join(R, "gauss_results.json")))
sd = json.load(open(os.path.join(R, "sd_results.json")))
f3, (real, A, B) = fig3(lambda *a, **k: None)  # regenerates repeat-0 points with the same seeds
s0 = f3[0]

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6})
fig, ax = plt.subplots(1, 4, figsize=(6.9, 1.85), gridspec_kw={"width_ratios": [1.25, 1.25, 1, 1]})

f1 = g["fig1"]
ax[0].errorbar([r["m"] for r in f1], [r["fid_mean"] for r in f1], yerr=[r["fid_std"] for r in f1], marker="o", ms=3,
               capsize=2, lw=1, label="ours (5 repeats)")
lm = sorted(LECTURE_FIG1)
ax[0].plot(lm, [LECTURE_FIG1[k] for k in lm], "s", mfc="none", ms=5, color="C3", label="lecture")
ax[0].set_title("(a) 64-d Gaussian, true FID = 0")

rows = [r for r in sd["rows"] if r["m"] <= 1000]
ax[1].errorbar([r["m"] for r in rows], [r["sub_mean"] for r in rows], yerr=[r["sub_std"] for r in rows], marker="o",
               ms=3, capsize=2, lw=1, label="ours (5 random subsets)")
ax[1].set_title("(b) SD 1.5 vs SD 1.5, true FID = 0")
for a in ax[:2]:
    a.set_xscale("log"); a.set_xlabel("samples per set $m$"); a.legend(frameon=False)
ax[0].set_ylabel("FID")

for a, X, name, key in ((ax[2], A, "(c) model A: drops a mode", "A"), (ax[3], B, "(d) model B: blurred", "B")):
    a.scatter(*real.T, s=0.6, c="0.8", rasterized=True)
    a.scatter(*X.T, s=0.6, c="#2a3f8f", rasterized=True)
    d = s0[key]
    a.set_title(name)
    a.set_xlabel(f"FID {d['fid']:.2f}  P {d['precision']:.2f}  R {d['recall']:.2f}")
    a.set_xlim(-6, 6); a.set_ylim(-6, 6); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])

fig.tight_layout(pad=0.3, w_pad=0.6)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_repro.{ext}"), dpi=300)
print("saved", os.path.join(OUT, "fig_repro.pdf"))
