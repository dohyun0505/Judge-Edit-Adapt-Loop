"""Checkpoint evaluation for the main experiment (ck0 = SD 1.5 = C0/C2 generator, ck1..ck3 = LoRA rounds).

  python -m prefloop.eval_ckpt gen    --run runs/main_1218 --ck 1 [--n 200 --n_leak 16]
  python -m prefloop.eval_ckpt judge  --run runs/main_1218 --ck 1 [--n_judge 100]
  python -m prefloop.eval_ckpt feats  --run runs/main_1218 --ck 1
  python -m prefloop.eval_ckpt report --run runs/main_1218

Samples (fixed seeds, identical to the reproduction's SD set A, so ck0 = runs/repro/sd_fid/A, paired across ckpts):
  target: image i uses PROMPTS_TARGET[i % 4], seed 25_000_000 + i, plain request prompt (no rewrite, no edits)
  leak:   PROMPTS_OTHER[j], seed 25_700_000 + 100 j + i
  held:   PROMPTS_HELDOUT[j] (scenes never used for collection), seed 25_750_000 + 100 j + i  (12/20, cmd 'held')
Metrics:
  preference   VLM judge on the first n_judge target samples: ok rate per attribute and all-ok (= first-shot rate)
  selective    DINOv2 (base) precision/recall (k=3) against SD 1.5 set B (independent seeds), separately for the bear
               crop (Grounding DINO box) and the background (bear box greyed out) and the full image
  copying      SSCD (disc_mixup) of each target sample vs the replay buffer: max cosine and d1/d2 < 1/3
               (L20 Def. 1.1), against the pairs this checkpoint was trained on and against the whole buffer
  leakage      other prompts: mint / orange pixel share, and DINOv2 cosine to the ck0 image of the same seed
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

from .config import PROMPTS_TARGET, PROMPTS_OTHER, PROMPTS_HELDOUT, PROFILE

REPRO = "runs/repro/sd_fid"
SEED_T, SEED_L, SEED_H = 25_000_000, 25_700_000, 25_750_000
SSCD = os.path.join(os.path.expanduser(os.environ.get("MODELS_DIR", "~/models")), "sscd_disc_mixup.torchscript.pt")


def edir(run, ck, kind=None):
    d = os.path.join(run, "eval", f"ck{ck}")
    return os.path.join(d, kind) if kind else d


def target_path(run, ck, i):
    return os.path.join(REPRO, "A", f"{i:04d}.png") if ck == 0 else os.path.join(edir(run, ck, "target"), f"{i:04d}.png")


# ---------------------------------------------------------------- gen
def cmd_gen(a):
    from .tools import Pipes
    p = Pipes()
    if a.ck > 0:
        p.base.load_lora_weights(os.path.join(a.run, "lora", f"ck{a.ck}"), weight_name="pytorch_lora_weights.safetensors")
    t0, n_new = time.time(), 0
    jobs = [] if a.ck == 0 else [(target_path(a.run, a.ck, i), PROMPTS_TARGET[i % 4], SEED_T + i) for i in range(a.n)]
    jobs += [(os.path.join(edir(a.run, a.ck, "leak"), f"{j}_{i:03d}.png"), PROMPTS_OTHER[j], SEED_L + 100 * j + i)
             for j in range(len(PROMPTS_OTHER)) for i in range(a.n_leak)]
    for path, prompt, seed in jobs:
        if os.path.exists(path):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        img, _ = p.generate(prompt, seed)
        img.save(path)
        n_new += 1
    print(f"ck{a.ck}: {n_new} images in {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- judge
def cmd_judge(a):
    from .perception import Perception
    from .agent import VLMPlanner
    from .judge import Judge
    out = os.path.join(edir(a.run, a.ck), "judge.jsonl")
    done = {json.loads(l)["i"] for l in open(out)} if os.path.exists(out) else set()
    per = Perception()
    judge = Judge(per, VLMPlanner())
    f = open(out, "a")
    t0 = time.time()
    for i in range(a.n_judge):
        if i in done:
            continue
        img = Image.open(target_path(a.run, a.ck, i)).convert("RGB")
        st, _ = judge.assess(img)
        bb = st.get("bear_box")
        q = judge.quality(img, st) if st.get("bear_found") else {"ok": False, "fail": ["no bear"]}
        f.write(json.dumps({"i": i, "prompt": i % 4, "bear_found": bool(st.get("bear_found")),
                            "truncated": bool(bb) and (bb[1] <= 6 or bb[3] >= img.size[1] - 6),
                            "ok": {k: bool(st.get(k, {}).get("ok")) for k in ("color", "ribbon", "ratio")},
                            "all_ok": bool(st.get("all_ok")), "ratio": st.get("ratio", {}).get("vlm_value"),
                            "ribbon_verdict": st.get("ribbon", {}).get("verdict"),
                            "n_bears": per.count_bears(img), "quality": q,
                            "all_ok_q": bool(st.get("all_ok")) and q["ok"]}) + "\n")
        f.flush()
    print(f"ck{a.ck}: judged in {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- held-out scenes (gen + judge)
def cmd_held(a):
    from .tools import Pipes
    from .perception import Perception
    from .agent import VLMPlanner
    from .judge import Judge
    hd = edir(a.run, a.ck, "held")
    os.makedirs(hd, exist_ok=True)
    jobs = [(os.path.join(hd, f"{j}_{i:03d}.png"), pr, SEED_H + 100 * j + i)
            for j, pr in enumerate(PROMPTS_HELDOUT) for i in range(a.n_held)]
    if any(not os.path.exists(p) for p, _, _ in jobs):
        p = Pipes()
        if a.ck > 0:
            p.base.load_lora_weights(os.path.join(a.run, "lora", f"ck{a.ck}"), weight_name="pytorch_lora_weights.safetensors")
        for path, prompt, seed in jobs:
            if not os.path.exists(path):
                img, _ = p.generate(prompt, seed)
                img.save(path)
        del p
        torch.cuda.empty_cache()
    out = os.path.join(edir(a.run, a.ck), "judge_held.jsonl")
    done = {json.loads(l)["file"] for l in open(out)} if os.path.exists(out) else set()
    per = Perception()
    judge = Judge(per, VLMPlanner())
    f = open(out, "a")
    for path, prompt, seed in jobs:
        name = os.path.basename(path)
        if name in done:
            continue
        img = Image.open(path).convert("RGB")
        st, _ = judge.assess(img)
        q = judge.quality(img, st) if st.get("bear_found") else {"ok": False, "fail": ["no bear"]}
        f.write(json.dumps({"file": name, "scene": int(name.split("_")[0]), "bear_found": bool(st.get("bear_found")),
                            "ok": {k: bool(st.get(k, {}).get("ok")) for k in ("color", "ribbon", "ratio")},
                            "all_ok": bool(st.get("all_ok")), "n_bears": per.count_bears(img), "quality": q,
                            "all_ok_q": bool(st.get("all_ok")) and q["ok"]}) + "\n")
        f.flush()
    print(f"ck{a.ck}: held-out judged", flush=True)


# ---------------------------------------------------------------- feats
class Feats:
    def __init__(self):
        from transformers import AutoImageProcessor, AutoModel
        from .perception import Perception
        self.per = Perception()
        self.dproc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        self.dino = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval()
        self.sscd = torch.jit.load(SSCD, map_location="cuda").eval()

    def bear_box(self, img):
        d = [x for x in self.per.detect(img, "teddy bear.", 0.30) if "bear" in x[0]]
        return max(d, key=lambda x: x[1])[2] if d else None

    @torch.no_grad()
    def dino_cls(self, imgs):
        x = self.dproc(images=imgs, return_tensors="pt").to("cuda")
        return self.dino(**x).pooler_output.float().cpu().numpy()

    @torch.no_grad()
    def sscd_emb(self, imgs):
        mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
        x = np.stack([(np.asarray(im.convert("RGB").resize((288, 288), Image.BICUBIC)) / 255.0 - mean) / std for im in imgs])
        e = self.sscd(torch.from_numpy(x).permute(0, 3, 1, 2).float().cuda())
        return torch.nn.functional.normalize(e, dim=1).cpu().numpy()

    def regions(self, img):
        W, H = img.size
        b = self.bear_box(img)
        if b is None:
            return None, img, img, None
        x0, y0, x1, y1 = b
        m = 0.1 * max(x1 - x0, y1 - y0)
        crop = img.crop([int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(W, x1 + m)), int(min(H, y1 + m))])
        bg = np.asarray(img.convert("RGB")).copy()
        bg[int(max(0, y0 - m)):int(min(H, y1 + m)), int(max(0, x0 - m)):int(min(W, x1 + m))] = 127
        return crop, Image.fromarray(bg), img, b

    def run(self, paths, out, bs=16, with_sscd=True):
        if os.path.exists(out):
            return dict(np.load(out))
        res = {"bear": [], "bg": [], "full": [], "found": [], "sscd": []}
        for k in range(0, len(paths), bs):
            ims = [Image.open(p).convert("RGB") for p in paths[k:k + bs]]
            reg = [self.regions(im) for im in ims]
            res["found"] += [r[3] is not None for r in reg]
            res["bear"].append(self.dino_cls([r[0] if r[0] is not None else r[2] for r in reg]))
            res["bg"].append(self.dino_cls([r[1] for r in reg]))
            res["full"].append(self.dino_cls(ims))
            if with_sscd:
                res["sscd"].append(self.sscd_emb(ims))
        res = {k: (np.concatenate(v) if v and isinstance(v[0], np.ndarray) else np.array(v)) for k, v in res.items()}
        np.savez(out, **res)
        return res


def cmd_feats(a):
    F = Feats()
    t0 = time.time()
    os.makedirs(edir(a.run, a.ck), exist_ok=True)
    F.run([target_path(a.run, a.ck, i) for i in range(a.n)], os.path.join(edir(a.run, a.ck), "feats_target.npz"))
    leak = sorted(os.listdir(edir(a.run, a.ck, "leak")))
    F.run([os.path.join(edir(a.run, a.ck, "leak"), x) for x in leak], os.path.join(edir(a.run, a.ck), "feats_leak.npz"))
    ref = os.path.join(a.run, "eval", "ref_B.npz")
    F.run([os.path.join(REPRO, "B", f"{i:04d}.png") for i in range(a.n)], ref, with_sscd=False)
    bdir = os.path.join(a.run, "buffer")
    if os.path.exists(os.path.join(bdir, "buffer.jsonl")):
        buf = [json.loads(l) for l in open(os.path.join(bdir, "buffer.jsonl"))]
        bp = os.path.join(a.run, "eval", f"buffer_{len(buf)}.npz")
        F.run([os.path.join(bdir, d["image"]) for d in buf], bp)
    print(f"ck{a.ck}: features in {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- report
def hue_share(img, lo, hi, min_sat):
    import cv2
    hsv = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s = hsv[..., 0] * 2, hsv[..., 1] / 255
    return float(((h >= lo) & (h <= hi) & (s >= min_sat)).mean())


def cmd_report(a):
    sys.path.insert(0, os.getcwd())
    from repro.common import precision_recall
    buf = [json.loads(l) for l in open(os.path.join(a.run, "buffer", "buffer.jsonl"))]
    bfeat = dict(np.load(os.path.join(a.run, "eval", f"buffer_{len(buf)}.npz")))
    bphase = np.array([d["phase"] for d in buf])
    ref = dict(np.load(os.path.join(a.run, "eval", "ref_B.npz")))
    cks = sorted(int(d[2:]) for d in os.listdir(os.path.join(a.run, "eval")) if d.startswith("ck"))
    rows, lines = {}, []
    leak0 = None
    for ck in cks:
        r = {"ck": ck}
        jp = os.path.join(edir(a.run, ck), "judge.jsonl")
        if os.path.exists(jp):
            J = [json.loads(l) for l in open(jp)]
            r["n_judged"] = len(J)
            for k in ("color", "ribbon", "ratio"):
                r[f"ok_{k}"] = round(np.mean([j["ok"][k] for j in J]), 3)
            r["all_ok"] = round(np.mean([j["all_ok"] for j in J]), 3)
            r["truncated"] = round(np.mean([j["truncated"] for j in J]), 3)
            if all("quality" in j for j in J):
                r["ok_quality"] = round(np.mean([j["quality"]["ok"] for j in J]), 3)
                r["all_ok_q"] = round(np.mean([j["all_ok_q"] for j in J]), 3)
                r["multi_bear"] = round(np.mean([j["n_bears"] > 1 for j in J]), 3)
                for k in ("shape", "eyes"):
                    r[f"q_fail_{k}"] = round(np.mean([k in j["quality"]["fail"] for j in J]), 3)
                r["neon_mean"] = round(float(np.mean([j["quality"].get("neon", 0) for j in J])), 4)
            v = [j["ratio"] for j in J if j["ratio"]]
            r["ratio_median"] = round(float(np.median(v)), 3) if v else None
            r["all_ok_per_prompt"] = [round(np.mean([j["all_ok"] for j in J if j["prompt"] == p]), 2) for p in range(4)]
        fp = os.path.join(edir(a.run, ck), "feats_target.npz")
        if os.path.exists(fp):
            T = dict(np.load(fp))
            n = min(len(T["full"]), len(ref["full"]))
            for reg in ("bear", "bg", "full"):
                p, q = precision_recall(ref[reg][:n], T[reg][:n], k=3)
                r[f"P_{reg}"], r[f"R_{reg}"] = round(p, 3), round(q, 3)
            # copying vs replay buffer (pairs this ckpt was trained on: phases < ck)
            for name, sel in (("seen", bphase < ck), ("all", np.ones_like(bphase, bool))):
                if sel.sum() < 2:
                    continue
                sim = T["sscd"] @ bfeat["sscd"][sel].T
                d = np.sqrt(np.clip(2 - 2 * sim, 0, None))
                ds = np.sort(d, axis=1)
                r[f"copy_{name}_ratio"] = round(float((ds[:, 0] / np.maximum(ds[:, 1], 1e-8) < 1 / 3).mean()), 3)
                r[f"copy_{name}_sim05"] = round(float((sim.max(1) > 0.5).mean()), 3)
                r[f"sscd_{name}_max_median"] = round(float(np.median(sim.max(1))), 3)
        lp = os.path.join(edir(a.run, ck), "feats_leak.npz")
        if os.path.exists(lp):
            L = dict(np.load(lp))
            names = sorted(os.listdir(edir(a.run, ck, "leak")))
            ims = [Image.open(os.path.join(edir(a.run, ck, "leak"), x)) for x in names]
            c, ri = PROFILE["color"], PROFILE["ribbon"]
            r["leak_mint"] = round(np.mean([hue_share(im, *c["hue_deg"], c["min_sat"]) for im in ims]), 4)
            r["leak_orange"] = round(np.mean([hue_share(im, *ri["hue_deg"], ri["min_sat"]) for im in ims]), 4)
            if ck == 0:
                leak0 = L
            elif leak0 is not None:
                f0 = leak0["full"] / np.linalg.norm(leak0["full"], axis=1, keepdims=True)
                f1 = L["full"] / np.linalg.norm(L["full"], axis=1, keepdims=True)
                r["leak_dino_cos_to_ck0"] = round(float((f0 * f1).sum(1).mean()), 3)
        hp = os.path.join(edir(a.run, ck), "judge_held.jsonl")
        if os.path.exists(hp):
            H = [json.loads(l) for l in open(hp)]
            r["held_n"] = len(H)
            r["held_all_ok"] = round(np.mean([h["all_ok"] for h in H]), 3)
            r["held_all_ok_q"] = round(np.mean([h["all_ok_q"] for h in H]), 3)
            for k in ("color", "ribbon", "ratio"):
                r[f"held_ok_{k}"] = round(np.mean([h["ok"][k] for h in H]), 3)
            r["held_ok_quality"] = round(np.mean([h["quality"]["ok"] for h in H]), 3)
            r["held_all_ok_per_scene"] = [round(np.mean([h["all_ok"] for h in H if h["scene"] == s]), 2)
                                          for s in range(len(PROMPTS_HELDOUT))]
        rows[ck] = r
    json.dump(rows, open(os.path.join(a.run, "eval", "report.json"), "w"), indent=1)
    keys = ["all_ok", "all_ok_q", "ok_quality", "q_fail_shape", "q_fail_eyes", "neon_mean", "multi_bear", "ok_color", "ok_ribbon", "ok_ratio", "ratio_median", "truncated", "P_bear", "R_bear", "P_bg", "R_bg",
            "P_full", "R_full", "copy_seen_ratio", "copy_seen_sim05", "sscd_seen_max_median", "copy_all_ratio",
            "leak_mint", "leak_orange", "leak_dino_cos_to_ck0", "held_n", "held_all_ok", "held_all_ok_q", "held_ok_color",
            "held_ok_ribbon", "held_ok_ratio", "held_ok_quality"]
    lines.append("metric".ljust(22) + "".join(f"ck{c}".rjust(9) for c in cks))
    for k in keys:
        lines.append(k.ljust(22) + "".join(str(rows[c].get(k, "-")).rjust(9) for c in cks))
    lines.append("held all_ok per scene: " + "  ".join(f"ck{c} {rows[c].get('held_all_ok_per_scene')}" for c in cks))
    lines.append("all_ok per prompt: " + "  ".join(f"ck{c} {rows[c].get('all_ok_per_prompt')}" for c in cks))
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(a.run, "eval", "report.txt"), "w").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "judge", "feats", "report", "held"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--ck", type=int, default=0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n_leak", type=int, default=16)
    ap.add_argument("--n_judge", type=int, default=100)
    ap.add_argument("--n_held", type=int, default=8)
    a = ap.parse_args()
    {"gen": cmd_gen, "judge": cmd_judge, "feats": cmd_feats, "report": cmd_report, "held": cmd_held}[a.cmd](a)


if __name__ == "__main__":
    main()
