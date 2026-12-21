"""Lecture 19 Fig. 1 (FID sample-size bias) and Fig. 3 (same FID, opposite failures), CPU only.

Fig. 1: two sets from the same 64-d standard Gaussian (true FID 0); m = 1e2 ... 1e4 (1-2-5 series, 7 points);
        5 repeats, each repeat draws 1e4 per set once and smaller m are prefixes.
Fig. 3: real = 4 Gaussian clusters at (+-1.6, +-1.6), std 0.4; 2,000 samples each, k = 3.
        model A drops one mode (samples only 3 clusters); model B = real distribution + isotropic Gaussian noise whose std
        is solved so that FID(B) = FID(A) on the same real set. 5 repeats.

  python -m repro.fig_gauss
"""
import json
import os
import time

import numpy as np
from scipy.optimize import brentq

from .common import OUT, rng, fid, precision_recall, Timer, MASTER

M_LIST = [100, 200, 500, 1000, 2000, 5000, 10000]
D, REPEATS = 64, 5
CENTRE, STD, N3, K = 1.6, 0.4, 2000, 3
LECTURE_FIG1 = {100: 22, 1000: 2.3, 5000: 0.4}
LECTURE_FIG3 = {"A": {"fid": 0.93, "precision": 0.98, "recall": 0.71}, "B": {"fid": 0.92, "precision": 0.39, "recall": 0.99}}


def fig1(timer):
    t0 = time.time()
    res = np.zeros((REPEATS, len(M_LIST)))
    for r in range(REPEATS):
        a = rng("fig1_gauss", r, 0).standard_normal((M_LIST[-1], D))
        b = rng("fig1_gauss", r, 1).standard_normal((M_LIST[-1], D))
        for j, m in enumerate(M_LIST):
            res[r, j] = fid(a[:m], b[:m])
    timer("fig1_gauss", time.time() - t0, repeats=REPEATS)
    rows = [{"m": m, "fid_mean": float(res[:, j].mean()), "fid_std": float(res[:, j].std(ddof=1)),
             "per_repeat": res[:, j].round(4).tolist(), "lecture": LECTURE_FIG1.get(m)} for j, m in enumerate(M_LIST)]
    return rows


def fig3(timer):
    t0 = time.time()
    C = CENTRE * np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])
    keep = [0, 2, 3]  # model A never produces the (+1.6, -1.6) cluster
    rows, last = [], None
    for r in range(REPEATS):
        g = rng("fig3", r)

        def mixture(n, modes):
            return modes[g.integers(len(modes), size=n)] + STD * g.standard_normal((n, 2))
        real = mixture(N3, C)
        A = mixture(N3, C[keep])
        base, z = mixture(N3, C), g.standard_normal((N3, 2))
        fa = fid(real, A)
        noise = brentq(lambda s: fid(real, base + s * z) - fa, 0.05, 10, xtol=1e-6)
        B = base + noise * z
        pa, ra = precision_recall(real, A, K)
        pb, rb = precision_recall(real, B, K)
        rows.append({"repeat": r, "B_noise_std": round(noise, 4),
                     "A": {"fid": fa, "precision": pa, "recall": ra}, "B": {"fid": fid(real, B), "precision": pb, "recall": rb}})
        if r == 0:
            last = (real, A, B)
    timer("fig3", time.time() - t0, repeats=REPEATS)
    return rows, last


def plot(f1, f3, pts, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.4))
    m = [r["m"] for r in f1]
    ax.errorbar(m, [r["fid_mean"] for r in f1], yerr=[r["fid_std"] for r in f1], marker="o", capsize=3, label="ours (5 repeats)")
    lm = sorted(LECTURE_FIG1)
    ax.plot(lm, [LECTURE_FIG1[k] for k in lm], "s", mfc="none", color="C3", label="lecture values")
    ax.set_xscale("log"); ax.set_xlabel("number of samples m (each set)"); ax.set_ylabel("FID, same distribution")
    ax.set_title("64-d Gaussian, true FID = 0"); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_gauss.png"), dpi=150); plt.close(fig)

    real, A, B = pts
    s0 = f3[0]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), sharex=True, sharey=True)
    axs[0].scatter(*real.T, s=3, c="0.4"); axs[0].set_title("real data")
    for ax, X, name, key in ((axs[1], A, "model A: drops one mode", "A"), (axs[2], B, "model B: blurred", "B")):
        ax.scatter(*real.T, s=3, c="0.82")
        ax.scatter(*X.T, s=3, c="#2a3f8f")
        d = s0[key]
        ax.set_title(name)
        ax.set_xlabel(f"FID {d['fid']:.2f}   precision {d['precision']:.2f}   recall {d['recall']:.2f}")
    axs[0].set_xlim(-6, 6); axs[0].set_ylim(-6, 6)
    for ax in axs:
        ax.set_aspect("equal")
    fig.suptitle(f"2-D features, {N3} samples each, k = {K} (repeat 0)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_pr.png"), dpi=150); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    timer = Timer(OUT, "gauss")
    f1 = fig1(timer)
    f3, pts = fig3(timer)
    summ = {k: {s: [float(np.mean([r[k][s] for r in f3])), float(np.std([r[k][s] for r in f3], ddof=1))]
                for s in ("fid", "precision", "recall")} for k in ("A", "B")}
    json.dump({"master_seed": MASTER, "fig1": f1, "fig3": {"setup": {"centre": CENTRE, "std": STD, "n": N3, "k": K},
               "repeats": f3, "mean_std": summ, "lecture": LECTURE_FIG3}},
              open(os.path.join(OUT, "gauss_results.json"), "w"), indent=1)
    plot(f1, f3, pts, OUT)
    print("Fig.1  m: FID mean +- std (lecture)")
    for r in f1:
        print(f"  {r['m']:6d}: {r['fid_mean']:7.3f} +- {r['fid_std']:.3f}   ({r['lecture']})")
    print("Fig.3  mean +- std over 5 repeats (lecture)")
    for k in ("A", "B"):
        print(f"  {k}: " + "  ".join(f"{s} {summ[k][s][0]:.2f}+-{summ[k][s][1]:.2f} ({LECTURE_FIG3[k][s]})" for s in summ[k]))
    print("  B noise std per repeat:", [r["B_noise_std"] for r in f3])


if __name__ == "__main__":
    main()
