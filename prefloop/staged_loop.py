"""Experiment: staged Judge-Edit loop WITHOUT adaptation (C2), to choose the extension's prompts and ratio target.

Per request (prompt fixed, seeds from master seed 25):
  regeneration i = 0..N:   image from SD (i = 0: the request prompt; i >= 1: prompt rewritten by the VLM)
    judge
    edit round j = 1..K:   VLM plans {attr, tool, target} steps for the failing attributes, tools run, judge again
  accepted at the first stage where all three attributes are ok; otherwise "fail within budget".
Every stage logs the verdict per attribute and the ratio value, so "at which stage each attribute was first met"
and alternative ratio targets (e.g. >= 0.6 / 0.7) can be evaluated offline from the same log (stage_report.py).

Rules:
  - bear not found, or bear cut by the top/bottom image border (ratio meaningless, edits cannot fix framing)
    -> no edits, go straight to the next regeneration.
  - the replay pair would be (request prompt, accepted image); here nothing is learned.

  python -m prefloop.staged_loop --per_prompt 20 --K 2 --N 2 --tag c2
"""
import argparse
import json
import os
import re
import time
from datetime import datetime

from .config import PROMPTS_TARGET, PROFILE
from .perception import Perception
from .tools import Pipes
from .agent import VLMPlanner, oracle_plan
from .judge import Judge
from .single_loop import run_plan

MASTER = 25
SEED_BASE = 25_500_000  # request r, regeneration i -> SEED_BASE + 10 r + i
ATTRS = ("color", "ribbon", "ratio")

REWRITE_SYS = ("You write prompts for Stable Diffusion 1.5. Keep the user's scene and request, and add short, concrete visual "
               "words so that the generated teddy bear matches the user's preference. Answer with the prompt only, "
               "at most 45 words, no quotes.")


def rewrite_prompt(vlm, prompt, failing, previous):
    text = (f"User request: {prompt}\nUser preference: {PROFILE['text']}\n"
            f"Attributes that the last image failed: {', '.join(failing) or 'framing (bear cut off or not found)'}\n"
            + (f"Previous rewritten prompt: {previous}\n" if previous != prompt else "")
            + "Write the new prompt. The whole bear must be visible, full body, small in the frame, with plenty of empty space "
              "above its head and around it (not a close-up).")
    raw, dt = vlm.ask(REWRITE_SYS, text, None, max_new_tokens=90)
    p = re.sub(r"\s+", " ", raw.strip().strip('"').split("\n")[0])
    return (p or prompt), round(dt, 2)


def ratio_fallback(plan, prev, st):
    """If the previous edit round already ran drag:head for the ratio and the ratio still fails, the ratio step of this
    round is switched to inpaint:head (logged with fallback=True), so a too-weak drag is not simply repeated."""
    ran = any(x["tool"] == "drag" and x["target"] == "head" and x["ok"] for x in prev.get("steps", []))
    if not ran or st.get("ratio", {}).get("verdict") != "head too small":
        return plan
    out = [x for x in plan if x.get("attr") != "ratio"]
    out.insert(0, {"attr": "ratio", "tool": "inpaint", "target": "head", "fallback": True})  # reshape first, recolour after
    return out


def truncated(state, img):
    bb = state.get("bear_box")
    return bool(bb) and (bb[1] <= 6 or bb[3] >= img.size[1] - 6)


def stage_record(st, img):
    q = st.get("ratio", {})
    return {"bear_found": bool(st.get("bear_found")), "truncated": truncated(st, img) if st.get("bear_found") else None,
            "ok": {a: bool(st.get(a, {}).get("ok")) for a in ATTRS}, "all_ok": bool(st.get("all_ok")),
            "ribbon_verdict": st.get("ribbon", {}).get("verdict"), "ratio_verdict": q.get("verdict"),
            "ratio_value": q.get("vlm_value"), "ratio_views": ((st.get("judge") or {}).get("verdict") or {}).get("ratio_ground", {}).get("views"),
            "judge_fallback": (st.get("judge") or {}).get("fallback"), "t_judge": (st.get("judge") or {}).get("t")}


QUALITY_TEXT = {"shape": "image quality: deformed bear shape", "eyes": "image quality: abnormally large eyes",
                "neon": "image quality: neon, glowing fur"}
MAX_REROLL = 10 - 3  # seed slots 10 r + 3 .. 10 r + 9 (slots 0..2 are the N + 1 = 3 generations)


def check_quality(judge, img, st, rec):
    """Called when colour/ribbon/ratio all pass: the stage is accepted only if the image quality check passes too."""
    q = judge.quality(img, st)
    rec["quality"] = q
    if not q["ok"]:
        rec["all_ok"] = False
        rec["failing"] = [QUALITY_TEXT[k] for k in q["fail"]]
    return q["ok"]


def run_request(models, r, prompt0, seed_base, imgdir, K=2, N=2):
    """One request: up to N+1 generations, each followed by up to K edit rounds; returns the log record.
    A generated image with more than one bear is redrawn at once with the next spare seed (same prompt, not counted as a
    generation; at most MAX_REROLL per request). A stage that passes all three attributes is accepted only if it also
    passes the quality check; otherwise no more edits on this image, the loop goes to the next generation."""
    pipes, per, vlm, judge = models
    t_req = time.time()
    stages, accepted, prompt, rerolls = [], None, prompt0, []
    for i in range(N + 1):
        t_rw = 0.0
        if i > 0:
            prompt, t_rw = rewrite_prompt(vlm, prompt0, stages[-1]["failing"], prompt)
        seed = seed_base + 10 * r + i
        img, ginfo = pipes.generate(prompt, seed)
        while len(rerolls) < MAX_REROLL:
            nb = per.count_bears(img)
            if nb <= 1:
                break
            img.save(os.path.join(imgdir, f"r{r:03d}_g{i}_x{len(rerolls)}.png"))
            rerolls.append({"regen": i, "seed": seed, "n_bears": nb})
            seed = seed_base + 10 * r + 3 + len(rerolls) - 1
            img, ginfo = pipes.generate(prompt, seed)
        ctx = {"pipes": pipes, "seed": seed}
        st, mk = judge.assess(img)
        rec = {"regen": i, "edit": 0, "prompt": prompt, "seed": seed, "t_gen": ginfo["t"], "t_rewrite": t_rw,
               **stage_record(st, img), "failing": st.get("failing", [])}
        img.save(os.path.join(imgdir, f"r{r:03d}_g{i}_e0.png"))
        stages.append(rec)
        if st.get("all_ok"):
            if check_quality(judge, img, st, rec):
                accepted = (i, 0); break
            continue  # the tools cannot repair quality defects
        if not st.get("bear_found") or rec["truncated"]:
            continue  # edits cannot fix a missing / cut-off bear
        for j in range(1, K + 1):
            t0 = time.time()
            plan, vinfo = vlm.plan(st, img, with_image=True)
            t_plan = time.time() - t0
            plan = ratio_fallback(plan, stages[-1], st)
            img, steps, nfe, t_tools = run_plan(plan, img, st, mk, per, ctx)
            st, mk = judge.assess(img)
            rec = {"regen": i, "edit": j, "plan": plan, "oracle_plan": None, "steps": steps, "edit_nfe": nfe,
                   "t_plan": round(t_plan, 2), "t_tools": round(t_tools, 2), "plan_raw": (vinfo or {}).get("raw"),
                   **stage_record(st, img), "failing": st.get("failing", [])}
            img.save(os.path.join(imgdir, f"r{r:03d}_g{i}_e{j}.png"))
            stages.append(rec)
            if st.get("all_ok"):
                if check_quality(judge, img, st, rec):
                    accepted = (i, j)
                break
            if not st.get("bear_found"):
                break
        if accepted:
            break
    first = {}
    for k, s in enumerate(stages):
        for att in ATTRS:
            if s["ok"][att] and att not in first:
                first[att] = [s["regen"], s["edit"]]
    res = {"req": r, "prompt": prompt0, "accepted": accepted, "first_ok": first, "n_stages": len(stages),
           "rerolls": rerolls, "t_req": round(time.time() - t_req, 1), "stages": stages}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_prompt", type=int, default=20)
    ap.add_argument("--K", type=int, default=2, help="edit rounds per generated image")
    ap.add_argument("--N", type=int, default=2, help="regenerations after the first image")
    ap.add_argument("--tag", default="c2")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    out = os.path.join(a.out, f"staged_{a.tag}_{datetime.now():%m%d_%H%M}")
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    json.dump({"args": vars(a), "master_seed": MASTER, "seed_base": SEED_BASE, "profile": PROFILE, "prompts": PROMPTS_TARGET},
              open(os.path.join(out, "config.json"), "w"), indent=1)
    t_load = time.time()
    pipes, per = Pipes(), Perception()
    vlm = VLMPlanner()
    judge = Judge(per, vlm)
    print(f"models loaded in {time.time() - t_load:.0f}s", flush=True)
    log = open(os.path.join(out, "log.jsonl"), "a")
    n_req = a.per_prompt * len(PROMPTS_TARGET)
    t_all = time.time()
    models = (pipes, per, vlm, judge)
    for r in range(n_req):
        res = run_request(models, r, PROMPTS_TARGET[r % len(PROMPTS_TARGET)], SEED_BASE, os.path.join(out, "img"), a.K, a.N)
        accepted, first = res["accepted"], res["first_ok"]
        log.write(json.dumps(res) + "\n"); log.flush()
        el = time.time() - t_all
        print(f"[{r:03d}] p{r % len(PROMPTS_TARGET)} accepted={accepted} first_ok={first} stages={res['n_stages']} "
              f"t={res['t_req']:.0f}s  (elapsed {el / 60:.0f} min, eta {el / (r + 1) * (n_req - r - 1) / 60:.0f} min)", flush=True)
    print("done:", out, "| judge calls", judge.calls, "fails", judge.fail, "| planner calls", vlm.calls, "parse fails", vlm.parse_fail,
          f"| total {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
