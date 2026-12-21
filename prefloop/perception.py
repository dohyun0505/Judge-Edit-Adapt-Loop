"""Perception: detect the teddy bear, its head and ribbon, segment them, and measure the three preferences.

measure(image) returns (state, masks):
  state: JSON-serialisable summary used by planners, logs and metrics
  masks: numpy bool masks ("bear", "head", "ribbon") used by editing tools
"""
import time
import numpy as np
import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor

from .config import MODELS, PROFILE, DET


def _hsv(img: Image.Image):
    hsv = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2HSV).astype(np.float32)
    return hsv[..., 0] * 2.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0  # hue deg, sat, val


def _circ_mean_deg(h):
    if h.size == 0:
        return None
    r = np.deg2rad(h)
    return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)


def color_stats(img, mask, hue_rng, min_sat, min_val=0.15):
    """Fraction of mask pixels whose hue is in range with enough saturation; plus mean hue/sat."""
    if mask is None or mask.sum() < 50:
        return {"frac": 0.0, "hue": None, "sat": None, "n": int(0 if mask is None else mask.sum())}
    H, S, V = _hsv(img)
    m = mask & (V > 0.15)
    h, s = H[m], S[m]
    lo, hi = hue_rng
    v = V[m]
    ok = (h >= lo) & (h <= hi) & (s >= min_sat) & (v >= min_val)
    colored = s >= 0.15
    return {"frac": float(ok.mean()) if h.size else 0.0,
            "hue": _circ_mean_deg(h[colored]) if colored.any() else None,
            "sat": float(s.mean()) if s.size else None, "val": float(v.mean()) if v.size else None, "n": int(m.sum())}


def _center_in(box, outer):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def count_boxes(boxes, iou_thr=0.5, inside=0.7):
    """Distinct detections (boxes sorted by score): greedy NMS; a box mostly inside a kept one (or containing it) is the
    same object (e.g. a head box, or a box around the bear and its shadow)."""
    kept = []
    for b in boxes:
        a = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        dup = False
        for k in kept:
            ix = max(0, min(b[2], k[2]) - max(b[0], k[0])) * max(0, min(b[3], k[3]) - max(b[1], k[1]))
            ka = max((k[2] - k[0]) * (k[3] - k[1]), 1e-6)
            if ix / (a + ka - ix) > iou_thr or ix / a > inside or ix / ka > inside:
                dup = True; break
        if not dup:
            kept.append(b)
    return len(kept)


class Perception:
    def __init__(self, device="cuda"):
        self.device = device
        self.gd_proc = AutoProcessor.from_pretrained(MODELS["gdino"])
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained(MODELS["gdino"]).to(device).eval()
        self.sam_proc = SamProcessor.from_pretrained(MODELS["sam"])
        self.sam = SamModel.from_pretrained(MODELS["sam"]).to(device).eval()
        self.calls = {"detect": 0, "segment": 0, "measure": 0}

    # ---------- primitives ----------
    def count_bears(self, img):
        bears = sorted([d for d in self.detect(img, "teddy bear.", DET["box_thr"]) if "bear" in d[0]], key=lambda d: -d[1])
        return count_boxes([d[2] for d in bears])

    @torch.no_grad()
    def detect(self, img, text, box_thr, text_thr=DET["text_thr"]):
        """Grounding DINO. text like 'teddy bear.'; returns list of (label, score, [x0,y0,x1,y1])."""
        self.calls["detect"] += 1
        inputs = self.gd_proc(images=img, text=text, return_tensors="pt").to(self.device)
        out = self.gd(**inputs)
        size = [img.size[::-1]]
        try:
            r = self.gd_proc.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=box_thr, text_threshold=text_thr, target_sizes=size)[0]
        except TypeError:
            r = self.gd_proc.post_process_grounded_object_detection(
                out, inputs.input_ids, box_threshold=box_thr, text_threshold=text_thr, target_sizes=size)[0]
        labels = r.get("text_labels", r.get("labels"))
        return [(str(l), float(s), [float(v) for v in b]) for l, s, b in zip(labels, r["scores"], r["boxes"])]

    @torch.no_grad()
    def segment(self, img, boxes):
        """SAM masks (bool HxW) for each box, sharing one image embedding."""
        if not boxes:
            return []
        self.calls["segment"] += 1
        inputs = self.sam_proc(img, input_boxes=[boxes], return_tensors="pt").to(self.device)
        emb = self.sam.get_image_embeddings(inputs["pixel_values"])
        out = self.sam(image_embeddings=emb, input_boxes=inputs["input_boxes"], multimask_output=True)
        masks = self.sam_proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0]
        best = out.iou_scores[0].argmax(-1).cpu()
        return [masks[i, best[i]].numpy().astype(bool) for i in range(len(boxes))]

    # ---------- full measurement ----------
    def measure(self, img):
        t0 = time.time()
        self.calls["measure"] += 1
        P = PROFILE
        state = {"bear_found": False}
        masks = {"bear": None, "head": None, "ribbon": None}

        bears = [d for d in self.detect(img, "teddy bear.", DET["box_thr"]) if "bear" in d[0]]
        if not bears:
            state.update(color={"ok": False}, ribbon={"present": False, "ok": False}, ratio={"value": None, "ok": False},
                         all_ok=False, failing=["bear_missing"], t_measure=round(time.time() - t0, 2))
            return state, masks
        bear = max(bears, key=lambda d: d[1])
        bb = bear[2]
        state.update(bear_found=True, bear_box=[round(v, 1) for v in bb], bear_score=round(bear[1], 3))

        # ribbon / bow inside the bear box, small relative to the bear
        rib = [d for d in self.detect(img, "ribbon. bow.", DET["ribbon_box_thr"])
               if _center_in(d[2], bb) and _area(d[2]) < 0.30 * _area(bb)]
        rib = max(rib, key=lambda d: d[1]) if rib else None
        # head: inside the bear box, near its top, not wider than the bear
        heads = [d for d in self.detect(img, "head.", DET["head_box_thr"])
                 if _center_in(d[2], bb) and d[2][1] <= bb[1] + 0.35 * (bb[3] - bb[1])
                 and (d[2][2] - d[2][0]) <= 1.05 * (bb[2] - bb[0]) and _area(d[2]) < 0.9 * _area(bb)]
        head = max(heads, key=lambda d: d[1]) if heads else None

        boxes = [bb] + ([head[2]] if head else []) + ([rib[2]] if rib else [])
        ms = self.segment(img, boxes)
        masks["bear"] = ms[0]
        k = 1
        if head:
            masks["head"] = ms[k] & ms[0]; k += 1
        if rib:
            # SAM on a thin ribbon box often grabs surrounding fur: drop pixels whose HSV is close to the bear's fur
            rbox = np.zeros_like(ms[0])
            x0, y0, x1, y1 = [int(v) for v in rib[2]]
            rbox[y0:y1, x0:x1] = True
            fur = ms[0] & ~rbox
            H_, S_, V_ = _hsv(img)
            if fur.sum() > 100:
                fh = _circ_mean_deg(H_[fur]); fs = float(np.median(S_[fur])); fv = float(np.median(V_[fur]))
                dh = np.abs(((H_ - fh) + 180) % 360 - 180) / 180.0
                dist = np.sqrt(dh ** 2 + (S_ - fs) ** 2 + (V_ - fv) ** 2)
                cleaned = ms[k] & (dist > 0.18)
                masks["ribbon"] = cleaned if cleaned.sum() >= 30 else ms[k]
            else:
                masks["ribbon"] = ms[k]

        # colour of the bear (ribbon pixels excluded)
        rib_m = masks["ribbon"] if masks["ribbon"] is not None else np.zeros_like(masks["bear"])
        body = masks["bear"] & ~rib_m
        c = color_stats(img, body, P["color"]["hue_deg"], P["color"]["min_sat"])
        c["ok"] = c["frac"] >= P["color"]["min_frac"]
        state["color"] = {k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in c.items()}

        # ribbon presence and colour
        if rib:
            rc = color_stats(img, masks["ribbon"], P["ribbon"]["hue_deg"], P["ribbon"]["min_sat"], P["ribbon"]["min_val"])
            state["ribbon"] = {"present": True, "score": round(rib[1], 3), "box": [round(v, 1) for v in rib[2]],
                               "frac": round(rc["frac"], 3), "hue": None if rc["hue"] is None else round(rc["hue"], 1),
                               "sat": None if rc["sat"] is None else round(rc["sat"], 3), "val": None if rc["val"] is None else round(rc["val"], 3),
                               "ok": rc["frac"] >= P["ribbon"]["min_frac"]}
        else:
            state["ribbon"] = {"present": False, "ok": False}

        # head : body ratio (body = head bottom to bear bottom)
        if head:
            hb = head[2]
            head_h = hb[3] - hb[1]
            body_h = bb[3] - hb[3]
            val = head_h / body_h if body_h > 1 else None
            lo, hi = P["ratio"]["range"]
            state["ratio"] = {"value": None if val is None else round(val, 3), "head_box": [round(v, 1) for v in hb],
                              "ok": val is not None and lo <= val <= hi}
            # a vertical head:body ratio is meaningless if the bear is cut by the frame or lying down
            Hh = img.size[1]
            if bb[1] <= 10 or bb[3] >= Hh - 10:
                state["ratio"].update(ok=False, unmeasurable="truncated")
            elif (bb[2] - bb[0]) > 1.3 * (bb[3] - bb[1]):
                state["ratio"].update(ok=False, unmeasurable="lying")
        else:
            state["ratio"] = {"value": None, "ok": False, "head_missing": True}

        failing = [a for a in ("ratio", "ribbon", "color") if not state[a]["ok"]]
        state["failing"] = failing
        state["all_ok"] = not failing
        state["t_measure"] = round(time.time() - t0, 2)
        return state, masks


def describe_state(state, with_measure=True):
    """Text summary for planners: the judge's verdict per preference, optionally with pixel measurements.
    For states without a judge verdict (pure measurement), falls back to the measurement-only text."""
    if not state.get("bear_found"):
        return "No teddy bear was detected."
    c, r, q = state["color"], state["ribbon"], state["ratio"]
    v = (state.get("judge") or {}).get("verdict")
    if v:
        lines = [f"- bear colour (mint?): {v['color'].upper()}",
                 f"- ribbon (orange/yellow?): {v['ribbon'].upper()}"
                 + ("" if r.get("detected", True) or v["ribbon"] == "missing" else " (but no ribbon could be located for a mask)"),
                 f"- head:body ratio (1:1?): {v['ratio'].upper()}"
                 + ("" if q.get("head_box") else " (head could not be located; shape tools cannot run)")]
        if with_measure:
            lines += ["Pixel measurements (for choosing tools):",
                      f"  bear mean hue {c.get('hue')} deg, mean saturation {c.get('sat')}",
                      (f"  ribbon mean hue {r.get('hue')} deg, saturation {r.get('sat')}, brightness {r.get('val')}"
                       if r.get("detected") else "  ribbon: not located"),
                      f"  head:body height ratio {q.get('vlm_value') or q.get('value')}"]
            if q.get("head_box") and (q.get("vlm_value") or q.get("value")):
                hx0, hy0, hx1, hy1 = q["head_box"]
                r = q.get("vlm_value") or q.get("value")
                need = PROFILE["ratio"]["range"][0] / r
                room = (hy1 - 16) / max(hy1 - hy0, 1)
                lines.append(f"  to reach the target the head must grow at least {need:.2f}x; "
                             f"space above the head allows at most {room:.2f}x")
        return "\n".join(lines)
    lines = [
        f"- bear colour: mean hue {c.get('hue')} deg, mean saturation {c.get('sat')}, "
        f"fraction of mint pixels {c.get('frac')} -> {'OK' if c['ok'] else 'NOT OK'}",
        (f"- ribbon: present, mean hue {r.get('hue')} deg, mean saturation {r.get('sat')}, mean brightness {r.get('val')}, "
         f"fraction orange/yellow {r.get('frac')} -> {'OK' if r['ok'] else 'NOT OK (wrong colour)'}")
        if r["present"] else "- ribbon: none detected -> NOT OK (missing)",
    ]
    if q.get("unmeasurable"):
        lines.append(f"- head:body ratio: cannot be measured (bear is {q['unmeasurable']}) -> unknown, no shape tool can be applied")
    elif q.get("value") is not None:
        lines.append(f"- head:body height ratio {q['value']} (target 0.80-1.25) -> {'OK' if q['ok'] else 'NOT OK'}")
    else:
        lines.append("- head:body ratio: head not detected -> unknown, no shape tool can be applied")
    return "\n".join(lines)
