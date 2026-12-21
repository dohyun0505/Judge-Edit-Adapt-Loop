"""Report Figure 2 and Table 1 from a finished main run (CPU only, reads the saved evaluation).

Figure 2: the same seed across checkpoints ck0..ck4, (a) two training-prompt and (b) two unseen-scene samples.
Table 1:  report/figs/table_main.tex (booktabs rows, pasted into main.tex) and the stage tallies per phase.

  python report/make_fig_main.py [--run runs/main_1221] [--i 37 45] [--held 0_004 5_001]
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from prefloop.eval_ckpt import target_path  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/main_1221")
ap.add_argument("--i", type=int, nargs="+", default=[37, 45], help="target sample indices (prompt i % 4)")
ap.add_argument("--held", nargs="+", default=["0_004", "5_001"], help="unseen-scene image names (scene_index)")
a = ap.parse_args()
OUT = os.path.join(ROOT, "report", "figs")
os.makedirs(OUT, exist_ok=True)
CKS = range(5)
rep = json.load(open(os.path.join(a.run, "eval", "report.json")))


def metric(name):
    """report.json holds {metric: {ck: value}} or a list of per-ck rows; normalise to a list over CKS."""
    if isinstance(rep, dict) and name in rep:
        v = rep[name]
        return [v.get(str(c), v.get(c)) if isinstance(v, dict) else v[c] for c in CKS]
    rows = rep["rows"] if isinstance(rep, dict) and "rows" in rep else rep
    return [rows[c].get(name) for c in CKS]


def jl(path):
    return [json.loads(l) for l in open(path)]


def rate(recs, key):
    x = np.array([bool(r.get(key)) for r in recs], float)
    return x.mean(), x.std(ddof=0) / np.sqrt(len(x))


# ---------------- per-checkpoint rates (from the raw judge records, so the error bars are exact)
judge = {c: jl(os.path.join(a.run, "eval", f"ck{c}", "judge.jsonl")) for c in CKS}
held = {c: jl(os.path.join(a.run, "eval", f"ck{c}", "judge_held.jsonl")) for c in CKS}
for c in CKS:
    for r in judge[c] + held[c]:
        r["q_ok"] = bool((r.get("quality") or {}).get("ok"))
series = {
    "training prompts": [rate(judge[c], "all_ok") for c in CKS],
    "unseen scenes": [rate(held[c], "all_ok") for c in CKS],
    "quality check": [rate(judge[c], "q_ok") for c in CKS],
}

# ---------------- figure: two training-prompt samples (left block) and two unseen-scene samples (right block)
LEFT = [(f"seed {i}", lambda c, i=i: target_path(a.run, c, i)) for i in a.i]
RIGHT = [(f"seed {h}", lambda c, h=h: os.path.join(a.run, "eval", f"ck{c}", "held", f"{h}.png")) for h in a.held]
NR = max(len(LEFT), len(RIGHT))
plt.rcParams.update({"font.size": 7})
fig = plt.figure(figsize=(6.9, 0.32 + 0.66 * NR))
gs = fig.add_gridspec(NR, 11, width_ratios=[1] * 5 + [0.12] + [1] * 5, wspace=0.03, hspace=0.05)
for block, (rows, off, title) in enumerate(((LEFT, 0, "(a) training prompts"), (RIGHT, 6, "(b) unseen scenes"))):
    for row, (label, path) in enumerate(rows):
        for c in CKS:
            ax = fig.add_subplot(gs[row, off + c])
            ax.imshow(Image.open(path(c)).convert("RGB").resize((256, 256)))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
            if row == 0:
                ax.set_title(f"ck{c}", fontsize=7, pad=2)
            if row == 0 and c == 2:
                ax.text(0.5, 1.32, title, transform=ax.transAxes, ha="center", fontsize=7.5)
fig.subplots_adjust(left=0.005, right=0.995, top=1 - 0.30 / (0.32 + 0.66 * NR), bottom=0.01)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_main.{ext}"), dpi=300)

# ---------------- Table 1 rows
rows = {
    "All three attributes": [rate(judge[c], "all_ok")[0] for c in CKS],
    "\\quad colour / ribbon / ratio": None,
    "Quality check passed": [rate(judge[c], "q_ok")[0] for c in CKS],
    "Unseen scenes, all three": [rate(held[c], "all_ok")[0] for c in CKS],
    "Bear P / R": None, "Background P / R": None,
    "Copies ($d_1/d_2<1/3$)": None, "SSCD sim.\\ $>0.5$ to buffer": None,
}
txt = open(os.path.join(a.run, "eval", "report.txt")).read().splitlines()
tab = {l.split()[0]: l.split()[1:] for l in txt if l and not l.startswith(("metric", "held all_ok", "all_ok per"))}


def f(x):
    return "--" if x in ("-", None) else f"{float(x):.2f}"


def pair(k1, k2):
    return [f"{f(tab[k1][c])} / {f(tab[k2][c])}" for c in CKS]


lines = [
    ("All three attributes", [f(x) for x in rows["All three attributes"]]),
    ("\\quad colour / ribbon / ratio", [f"{f(tab['ok_color'][c])} / {f(tab['ok_ribbon'][c])} / {f(tab['ok_ratio'][c])}" for c in CKS]),
    ("Quality check passed", [f(x) for x in rows["Quality check passed"]]),
    ("Unseen scenes, all three", [f(x) for x in rows["Unseen scenes, all three"]]),
    ("Bear P / R", pair("P_bear", "R_bear")),
    ("Background P / R", pair("P_bg", "R_bg")),
    ("Copies ($d_1/d_2<1/3$)", [f(x) for x in tab["copy_seen_ratio"]]),
    ("SSCD sim.\\ $>0.5$ to buffer", [f(x) for x in tab["copy_seen_sim05"]]),
    ("Mint pixels, other prompts", [f"{float(x):.3f}" for x in tab["leak_mint"]]),
]
with open(os.path.join(OUT, "table_main.tex"), "w") as fh:
    for name, vals in lines:
        fh.write(name + " & " + " & ".join(vals) + " \\\\\n")

# stage tallies: requests / direct / edits only / after regeneration / failed
st = []
for p in range(4):
    L = jl(os.path.join(a.run, f"phase{p}", "log.jsonl"))
    acc = [d["accepted"] for d in L if d["accepted"]]
    st.append({"phase": p, "requests": len(L), "direct": sum(1 for x in acc if tuple(x) == (0, 0)),
               "edits": sum(1 for x in acc if x[0] == 0 and x[1] > 0), "regen": sum(1 for x in acc if x[0] > 0),
               "failed": len(L) - len(acc)})
json.dump(st, open(os.path.join(OUT, "stages.json"), "w"), indent=1)
print(open(os.path.join(OUT, "table_main.tex")).read())
print(st)
print("saved", os.path.join(OUT, "fig_main.pdf"))
