"""Experiment (1): single loop.  generate -> judge -> plan once -> apply the plan -> judge once, no re-check.

Judging (ok / not ok per preference) is done by the VLM (judge.py); detection + SAM only localise for the tools,
and their pixel-measurement verdict is logged as meas_ok for reference.

All planners act on the same initial image for each request, so their results are paired.

  python -m prefloop.single_loop --n 30 --seed 0 --planners oracle,random,vlm_img,vlm_measure --tag pilot
"""
import argparse
import json
import os
import random
import time
from datetime import datetime

import torch
from PIL import Image, ImageDraw

from .config import PROMPTS_TARGET, PROFILE
from .perception import Perception
from .tools import Pipes, ToolSkip, apply_tool
from .agent import oracle_plan, random_plan, VLMPlanner
from .judge import Judge


def run_plan(plan, img, state, masks, per, ctx):
    """Apply tools in order. Tools need fresh masks after each edit, so perception re-runs between tools
    (for localisation only; the plan itself is never revised)."""
    steps, nfe, t_tools = [], 0, 0.0
    cur, st, mk = img, state, masks
    for i, step in enumerate(plan):
        if i > 0:
            st, mk = per.measure(cur)
            st["ratio"]["vlm_value"] = state["ratio"].get("vlm_value")  # resize factor from the judge's ratio
        t0 = time.time()
        try:
            cur, info = apply_tool(step["tool"], step["target"], cur, st, mk, ctx)
            dt = time.time() - t0
            steps.append({**step, "ok": True, "t": round(dt, 2), **info})
            nfe += info.get("nfe", 0)
        except ToolSkip as e:
            dt = time.time() - t0
            steps.append({**step, "ok": False, "skip": str(e), "t": round(dt, 2)})
        t_tools += dt
    return cur, steps, nfe, t_tools


def sheet(images, labels, path, size=256):
    W = size * len(images)
    c = Image.new("RGB", (W, size + 22), "white")
    d = ImageDraw.Draw(c)
    for i, (im, lab) in enumerate(zip(images, labels)):
        c.paste(im.resize((size, size)), (i * size, 22))
        d.text((i * size + 4, 4), lab, fill="black")
    c.save(path)


def short(state):
    if not state.get("bear_found"):
        return {"bear_found": False, "all_ok": False}
    return {"bear_found": True, "all_ok": state["all_ok"], "failing": state["failing"],
            "color": state["color"], "ribbon": state["ribbon"], "ratio": state["ratio"], "judge": state.get("judge")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="number of requests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--planners", default="oracle,random,vlm_img,vlm_measure")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    planners = args.planners.split(",")

    out = os.path.join(args.out, f"single_{args.tag}_s{args.seed}_{datetime.now():%m%d_%H%M}")
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    os.makedirs(os.path.join(out, "sheets"), exist_ok=True)
    json.dump({"args": vars(args), "profile": PROFILE, "prompts": PROMPTS_TARGET}, open(os.path.join(out, "config.json"), "w"), indent=2)

    t_load = time.time()
    pipes, per = Pipes(), Perception()
    vlm = VLMPlanner()  # always loaded: it is also the judge
    judge = Judge(per, vlm)
    print(f"models loaded in {time.time() - t_load:.0f}s, GPU alloc {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    rng = random.Random(args.seed)
    log = open(os.path.join(out, "log.jsonl"), "a")

    for i in range(args.n):
        prompt = PROMPTS_TARGET[i % len(PROMPTS_TARGET)]
        seed = args.seed * 100000 + i
        ctx = {"pipes": pipes, "seed": seed}
        img0, ginfo = pipes.generate(prompt, seed)
        st0, mk0 = judge.assess(img0)
        img0.save(os.path.join(out, "img", f"r{i:03d}_init.png"))
        finals, labels = [img0], ["init " + ("OK" if st0["all_ok"] else ",".join(st0.get("failing", [])))]

        for pl in planners:
            t0 = time.time()
            vinfo = None
            if pl == "oracle":
                plan = oracle_plan(st0)
            elif pl == "random":
                plan = random_plan(st0, rng)
            elif pl in ("vlm_img", "vlm_measure"):
                plan, vinfo = vlm.plan(st0, img0, with_image=(pl == "vlm_img"))
            else:
                raise ValueError(pl)
            t_plan = time.time() - t0
            img1, steps, nfe, t_tools = run_plan(plan, img0, st0, mk0, per, ctx)
            st1, _ = judge.assess(img1)
            img1.save(os.path.join(out, "img", f"r{i:03d}_{pl}.png"))
            rec = {"req": i, "seed": seed, "prompt": prompt, "planner": pl, "plan": plan, "oracle_plan": oracle_plan(st0),
                   "init": short(st0), "final": short(st1), "steps": steps,
                   "cost": {"gen_nfe": ginfo["nfe"], "edit_nfe": nfe, "n_tools": len(plan), "vlm_calls": int(vinfo is not None), "judge_calls": 1, "t_judge": st1["judge"]["t"],
                            "t_gen": ginfo["t"], "t_plan": round(t_plan, 2), "t_tools": round(t_tools, 2)},
                   "vlm": vinfo}
            log.write(json.dumps(rec) + "\n"); log.flush()
            finals.append(img1)
            labels.append(f"{pl} {'OK' if st1.get('all_ok') else ','.join(st1.get('failing', []))}")
            print(f"[{i:03d}] {pl:11s} plan={[s['tool'] + ':' + str(s['target']) for s in plan]} -> {'OK' if st1.get('all_ok') else st1.get('failing')}", flush=True)
        sheet(finals, labels, os.path.join(out, "sheets", f"r{i:03d}.png"))

    print("done:", out, "| perception calls", per.calls, "| vlm calls", getattr(vlm, "calls", 0),
          "parse fails", getattr(vlm, "parse_fail", 0), "| judge calls", judge.calls, "judge fails", judge.fail, flush=True)


if __name__ == "__main__":
    main()
