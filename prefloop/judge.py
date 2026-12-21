"""Judge: the VLM decides whether each preference is satisfied; detection/segmentation only localise.

assess(img) -> (state, masks)
  state[a]["ok"]      VLM verdict (used by planners, loop stopping and all metrics)
  state[a]["meas_ok"] pixel-measurement verdict from perception.py, kept for reference only
  state["judge"]      raw VLM answer, parse status, time
Colour and ribbon: one VLM question. Head:body ratio: computed from VLM grounding boxes (see ground_ratio).
If the VLM answer cannot be parsed, the measurement verdict is used and state["judge"]["fallback"] is True.
"""
import json
import re

import numpy as np

from .config import PROFILE

SYSTEM = ("You are a strict visual inspector. You check whether a teddy bear in a photo matches a user's preference. "
          "Judge only what you can see. Answer with JSON only.")

QUESTION = (
    "User preference: " + PROFILE["text"] + "\n\n"
    "Inspect the main teddy bear in the image and judge two items (the head:body ratio is asked separately):\n"
    "1. color: is the bear's fur mint green (a light, soft blue-green)? Brown, beige, white, grey, dark green or blue are NOT ok. "
    "Ignore the ribbon when judging the fur.\n"
    "2. ribbon: does the bear wear a ribbon or bow, and is it orange or yellow? "
    "Answer \"missing\" if there is no ribbon/bow, \"wrong colour\" if it has another colour.\n\n"
    "Answer with JSON only, in this form:\n"
    '{"bear_visible": true or false, "color": "ok" or "not ok", "ribbon": "ok" or "missing" or "wrong colour", '
    '"reason": "one short sentence"}'
)

# Head:body ratio: VLMs judge proportions poorly when asked directly (pilot 12/03: "head too small" for every image;
# literature: SpatiaLab, VisFactor, CompareBench). Instead the VLM localises bear and head (grounding boxes) and the
# ratio is computed from its boxes on three views: full image, tight crop (15% margin) and loose crop (35%) around its
# own bear box (ViCrop-style). value = median of the available views; "cannot judge" unless >= 2 views lie within 20%
# of the median. Judge study 12/03 (50 imgs, known 1.3x edit): judged 86%, error 4.2% vs. 66% / 5.5% for the
# earlier "full and crop must agree, not truncated" rule; the truncation filter did not help and was dropped.
GROUND_SYS = "You are a precise visual grounding assistant."
GROUND_Q = ('Locate (1) the whole teddy bear, from the top of its ears to the bottom of its feet, and (2) only the head of the '
            'teddy bear, from the top of its ears to its chin. Output the bbox coordinates in JSON format: '
            '[{"bbox_2d": [x1, y1, x2, y2], "label": "teddy bear"}, {"bbox_2d": [x1, y1, x2, y2], "label": "head"}]')
AGREE_TOL = 0.20   # a view "agrees" if within 20% of the median
CROP_MARGINS = (0.15, 0.35)


def _ground(vlm, img):
    raw, dt = vlm.ask(GROUND_SYS, GROUND_Q, img, max_new_tokens=120)
    rh, rw = vlm.last_hw
    sx, sy = img.size[0] / rw, img.size[1] / rh
    boxes = {}
    for m in re.finditer(r'"bbox_2d"\s*:\s*\[([^\]]+)\][^}]*"label"\s*:\s*"([^"]+)"', raw):
        try:
            v = [float(t) for t in m.group(1).split(",")][:4]
        except ValueError:
            continue
        boxes.setdefault("head" if "head" in m.group(2).lower() else "bear", [v[0] * sx, v[1] * sy, v[2] * sx, v[3] * sy])
    return boxes, dt


def _ratio(b):
    if "head" not in b or "bear" not in b:
        return None
    h, bb = b["head"], b["bear"]
    body = bb[3] - h[3]
    if body <= 1 or h[3] - h[1] <= 1 or h[1] < bb[1] - 0.1 * (bb[3] - bb[1]):  # head must sit inside the bear box
        return None
    return (h[3] - h[1]) / body


def ground_ratio(vlm, img):
    """Returns {"value", "verdict", "views": {full, crop15, crop35}, "bear_box_vlm", "head_box_vlm", "t", ["why"]}."""
    W, H = img.size
    b1, t = _ground(vlm, img)
    out = {"views": {}, "value": None, "verdict": "cannot judge", "t": t}
    r1 = _ratio(b1)
    out["views"]["full"] = None if r1 is None else round(r1, 3)
    boxes = {"full": b1}
    if "bear" in b1:
        x0, y0, x1, y1 = b1["bear"]
        for m in CROP_MARGINS:
            mx, my = m * (x1 - x0), m * (y1 - y0)
            c = [max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)]
            crop = img.crop([int(v) for v in c])
            s = 512 / max(crop.size)
            crop = crop.resize((max(28, int(crop.size[0] * s)), max(28, int(crop.size[1] * s))))
            bc, t2 = _ground(vlm, crop)
            out["t"] += t2
            bb = {k: [c[0] + v[0] / s, c[1] + v[1] / s, c[0] + v[2] / s, c[1] + v[3] / s] for k, v in bc.items()}
            name = f"crop{int(m * 100)}"
            boxes[name] = bb
            r = _ratio(bb)
            out["views"][name] = None if r is None else round(r, 3)
    out["t"] = round(out["t"], 2)
    # boxes for the editing tools: tight crop first (most detailed), then the others
    for name in ("crop15", "crop35", "full"):
        bb = boxes.get(name, {})
        if "bear" in bb and "head" in bb:
            out["bear_box_vlm"] = [round(v, 1) for v in bb["bear"]]
            out["head_box_vlm"] = [round(v, 1) for v in bb["head"]]
            break
    xs = [x for x in out["views"].values() if x is not None]
    if len(xs) < 2:
        out["why"] = "bear/head not found"
        return out
    med = float(np.median(xs))
    if sum(abs(x - med) / med <= AGREE_TOL for x in xs) < 2:
        out["why"] = "inconsistent boxes"
        return out
    lo, hi = PROFILE["ratio"]["range"]
    out["value"] = round(med, 3)
    out["verdict"] = "ok" if lo <= med <= hi else ("head too small" if med < lo else "head too big")
    return out


# Image quality, checked only on candidates that already pass colour/ribbon/ratio (added 12/19 after the main_1218 run,
# whose ck2 images had deformed heads, huge eyes and neon fur). Thresholds chosen on runs/main_1218/natural (probe of
# 96 buffer + 24 base-SD images): shape > .5 flags SD 1/24, buffer p2 18/32; eyes > .5 flags SD 0/24.
QUALITY_SYS = "You are a strict image quality inspector for product photos of plush toys. Answer only Yes or No."
QUALITY_Q = {
    "shape": "Is the teddy bear's head or body deformed, warped, melted or strangely shaped for a teddy bear toy?",
    "eyes": "Are the teddy bear's eyes abnormally large, bulging or alien-like for a teddy bear?",
}
QUALITY_THR = {"shape": 0.5, "eyes": 0.5}  # neon share is logged only: pilot3 showed it cannot tell vivid SD mint from glow


def neon_share(img, box):
    """Share of bear-box pixels that are green-to-cyan, strongly saturated and bright (glowing / fluorescent fur)."""
    import cv2
    arr = np.asarray(img.convert("RGB"))
    if box:
        x0, y0, x1, y1 = [int(v) for v in box]
        arr = arr[max(0, y0):y1, max(0, x0):x1]
    if arr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0] * 2, hsv[..., 1] / 255, hsv[..., 2] / 255
    return float((((h > 70) & (h < 200)) & (s > 0.55) & (v > 0.75)).mean())


def _norm(v):
    return str(v or "").strip().lower().replace("color", "colour")


class Judge:
    def __init__(self, per, vlm):
        self.per, self.vlm = per, vlm  # Perception, agent.VLMPlanner (shares the loaded Qwen model)
        self.calls, self.fail = 0, 0

    def verdict(self, img):
        self.calls += 1
        raw, dt = self.vlm.ask(SYSTEM, QUESTION, img, max_new_tokens=100)
        g = ground_ratio(self.vlm, img)
        dt += g["t"]
        try:
            d = json.loads(re.search(r"\{.*?\}", raw, re.S).group(0))
            v = {"bear_visible": bool(d.get("bear_visible", True)), "color": _norm(d.get("color")),
                 "ribbon": _norm(d.get("ribbon")), "reason": d.get("reason"), "ratio": g["verdict"], "ratio_ground": g}
            ok = v["color"] in ("ok", "not ok") and v["ribbon"] in ("ok", "missing", "wrong colour") and \
                v["ratio"] in ("ok", "head too small", "head too big", "cannot judge")
        except Exception:
            v, ok = None, False
        if not ok:
            self.fail += 1
        return v if ok else None, {"raw": raw[:400], "parse_ok": ok, "t": round(dt, 2)}

    def quality(self, img, st):
        """{"ok", "shape", "eyes", "neon", "fail": [...]}; P(Yes) for the VLM questions, pixel share for neon."""
        q = {k: round(self.vlm.p_yes(QUALITY_SYS, text, img), 3) for k, text in QUALITY_Q.items()}
        q["neon"] = round(neon_share(img, st.get("bear_box")), 4)
        q["fail"] = [k for k, thr in QUALITY_THR.items() if q[k] > thr]  # neon not a criterion
        q["ok"] = not q["fail"]
        return q

    def assess(self, img):
        st, mk = self.per.measure(img)
        v, info = self.verdict(img)
        st["judge"] = {**info, "verdict": v, "fallback": v is None}
        for a in ("color", "ribbon", "ratio"):
            st.setdefault(a, {"ok": False})
            st[a]["meas_ok"] = st[a].get("ok", False)
        if v is None:  # unparsable answer -> keep the measurement verdict
            return st, mk
        st["color"]["ok"] = v["color"] == "ok"
        st["ribbon"].update(ok=v["ribbon"] == "ok", verdict=v["ribbon"], detected=st["ribbon"].get("present", False),
                            present=v["ribbon"] != "missing")
        st["ratio"].update(ok=v["ratio"] == "ok", verdict=v["ratio"], vlm_value=v["ratio_ground"]["value"])
        st["failing"] = [a for a in ("ratio", "ribbon", "color") if not st[a]["ok"]]
        st["all_ok"] = bool(st.get("bear_found")) and not st["failing"]
        return st, mk
