"""Lecture 19 Fig. 1 on real model samples: FID between two independent SD 1.5 sample sets (same model, same prompts).

Set A image i: seed 25_000_000 + i, set B image i: seed 25_100_000 + i (torch.Generator per image, so any single image
can be regenerated). Prompt i = PROMPTS_TARGET[i % 4], same generation settings as the loop (25 DPM-Solver++ steps,
CFG 7.5, 512 px, fp16). These images also serve later as the C0 reference set.
Features: clean-fid "clean" mode (PIL bicubic resize to 299, Inception-v3 pool3, 2048-d; inception-2015-12-05.pt).
Curve: m = 100, 200, 500, 1000, 2000 as prefixes (main), plus 5 random subsets without replacement per m < N_POOL (spread).
12/19: sets extended from 1000 to N_POOL = 2000 images (seeds continue at i = 1000), so m = 1000 also gets random subsets;
the 1000-image results are kept as sd_results_1000.json / fig1_sd_1000.png / feat_*_1000.npy.
Fit FID(m) = a + b/m to estimate the m -> infinity value.

  python -m repro.fig1_sd gen      (resumable; skips existing images)
  python -m repro.fig1_sd feat
  python -m repro.fig1_sd curve
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

from .common import OUT, rng, fid_from_stats, Timer, MASTER

N_POOL = 2000  # images per set
M_LIST = [100, 200, 500, 1000, 2000]
SEED_BASE = {"A": 25_000_000, "B": 25_100_000}
SUBSETS = 5
D = os.path.join(OUT, "sd_fid")


def gen(sets):
    import torch
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from prefloop.config import MODELS, GEN, NEGATIVE, PROMPTS_TARGET
    timer = Timer(OUT, "sd")
    t0 = time.time()
    pipe = StableDiffusionPipeline.from_pretrained(MODELS["sd"], variant="fp16", torch_dtype=torch.float16,
                                                   safety_checker=None, requires_safety_checker=False).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    timer("load_sd", time.time() - t0)
    json.dump({"master_seed": MASTER, "seed_base": SEED_BASE, "gen": GEN, "negative": NEGATIVE, "prompts": PROMPTS_TARGET,
               "model": MODELS["sd"], "scheduler": "DPMSolverMultistepScheduler"}, open(os.path.join(D, "gen_config.json"), "w"), indent=1)
    for s in sets:
        os.makedirs(os.path.join(D, s), exist_ok=True)
        t0, n_new = time.time(), 0
        for i in range(N_POOL):
            p = os.path.join(D, s, f"{i:04d}.png")
            if os.path.exists(p):
                continue
            g = torch.Generator("cuda").manual_seed(SEED_BASE[s] + i)
            img = pipe(PROMPTS_TARGET[i % len(PROMPTS_TARGET)], negative_prompt=NEGATIVE, num_inference_steps=GEN["steps"],
                       guidance_scale=GEN["guidance"], height=GEN["size"], width=GEN["size"], generator=g).images[0]
            img.save(p)
            n_new += 1
            if n_new % 100 == 0:
                print(f"set {s}: {i + 1}/{N_POOL}, {(time.time() - t0) / n_new:.2f} s/img", flush=True)
        dt = time.time() - t0
        timer(f"gen_{s}", dt, images=n_new, s_per_img=round(dt / max(n_new, 1), 3))
        print(f"set {s} done: {n_new} new images in {dt / 60:.1f} min", flush=True)


def feat():
    import torch
    from cleanfid import fid as cfid
    from cleanfid.features import build_feature_extractor
    w = "/tmp/inception-2015-12-05.pt"
    local = os.path.join(os.path.expanduser(os.environ.get("MODELS_DIR", "~/models")), "inception-2015-12-05.pt")
    if not os.path.exists(w) and os.path.exists(local):  # otherwise clean-fid downloads it to /tmp itself
        shutil.copy(local, w)
    timer = Timer(OUT, "sd")
    t0 = time.time()
    model = build_feature_extractor("clean", torch.device("cuda"), use_dataparallel=False)
    for s in ("A", "B"):
        files = [os.path.join(D, s, f"{i:04d}.png") for i in range(N_POOL)]
        f = cfid.get_files_features(files, model=model, num_workers=4, batch_size=50, mode="clean",
                                    description=f"features {s} ", verbose=False)
        np.save(os.path.join(D, f"feat_{s}.npy"), f.astype(np.float64))
        print(s, f.shape, flush=True)
    timer("features", time.time() - t0, images=2 * N_POOL, impl="clean-fid 0.1.35 clean mode")


def stats(x):
    return x.mean(0), np.cov(x, rowvar=False)


def curve():
    timer = Timer(OUT, "sd")
    t0 = time.time()
    fa, fb = np.load(os.path.join(D, "feat_A.npy")), np.load(os.path.join(D, "feat_B.npy"))
    rows = []
    for m in M_LIST:
        prefix = fid_from_stats(*stats(fa[:m]), *stats(fb[:m]))
        sub = []
        if m < N_POOL:
            g = rng("fig1_sd", m)
            for _ in range(SUBSETS):
                ia, ib = g.choice(N_POOL, m, replace=False), g.choice(N_POOL, m, replace=False)
                sub.append(fid_from_stats(*stats(fa[ia]), *stats(fb[ib])))
        rows.append({"m": m, "fid_prefix": prefix, "subsets": sub,
                     "sub_mean": float(np.mean(sub)) if sub else None, "sub_std": float(np.std(sub, ddof=1)) if sub else None})
        print(f"m={m:5d}  prefix FID {prefix:7.2f}" + (f"   subsets {np.mean(sub):.2f} +- {np.std(sub, ddof=1):.2f}" if sub else ""), flush=True)
    m = np.array(M_LIST, float)
    y = np.array([r["fid_prefix"] for r in rows])
    (b, a) = np.polyfit(1 / m, y, 1)  # FID = a + b/m
    timer("curve", time.time() - t0)
    res = {"master_seed": MASTER, "feature": "Inception-v3 pool3 (clean-fid clean mode)", "rows": rows,
           "fit": {"a_inf": float(a), "b": float(b), "form": "FID(m) = a + b/m, least squares on prefix points"}}
    json.dump(res, open(os.path.join(OUT, "sd_results.json"), "w"), indent=1)
    print(f"fit: FID(m) = {a:.2f} + {b:.0f}/m  -> m->inf {a:.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(M_LIST, y, "o-", label="prefix sets (main)")
    sm = [r for r in rows if r["subsets"]]
    ax.errorbar([r["m"] for r in sm], [r["sub_mean"] for r in sm], yerr=[r["sub_std"] for r in sm], fmt="s", mfc="none",
                capsize=3, label=f"{SUBSETS} random subsets")
    mm = np.geomspace(100, max(M_LIST), 50)
    ax.plot(mm, a + b / mm, "--", color="0.5", label=f"fit {a:.1f} + {b:.0f}/m")
    ax.set_xscale("log"); ax.set_xlabel("number of samples m (each set)"); ax.set_ylabel("FID between two SD 1.5 sets")
    ax.set_title("SD 1.5, same model and prompts"); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_sd.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "feat", "curve"])
    ap.add_argument("--sets", default="A,B")
    a = ap.parse_args()
    os.makedirs(D, exist_ok=True)
    {"gen": lambda: gen(a.sets.split(",")), "feat": feat, "curve": curve}[a.cmd]()
