"""Planners: decide which editing tools to apply, in which order, from the current state.

  oracle        rule-based correct mapping (upper reference for tool choice)
  random        per failing attribute, one tool drawn uniformly from the three, at its default target
  vlm_img       Qwen2.5-VL sees the image + the judge's verdict and plans
  vlm_measure   Qwen2.5-VL gets the judge's verdict + pixel measurements as text (no image) and plans
The verdict itself comes from judge.py (the same VLM, separate call).
"""
import json
import random
import re
import time

import torch

from .config import MODELS, PROFILE
from .perception import describe_state
from .tools import TOOLS, TARGETS, TARGET_TEXT, head_room_enough

ORDER = ("ratio", "color", "ribbon")  # shape first; colour before ribbon (pilot v2 finding)
# A plan is a list of steps {"tool": hue|inpaint|drag, "target": bear|ribbon|neck|head|body, "attr": color|ribbon|ratio}.


def default_target(tool, attr, state):
    """Where a tool acts when it is used for an attribute (None: the tool cannot serve that attribute)."""
    r = state.get("ribbon", {})
    has_rib_mask = r.get("present") and r.get("detected", r.get("present"))
    if attr == "color":
        return "bear" if tool in ("hue", "inpaint") else None
    if attr == "ribbon":
        if tool == "hue":
            return "ribbon"
        if tool == "inpaint":
            return "ribbon" if has_rib_mask else "neck"
        return None
    if attr == "ratio":
        if tool == "drag":
            return "head" if head_room_enough(state) else "body"
        if tool == "inpaint":
            return "head"
        return None


def oracle_plan(state):
    """Rule-based reference: the tool that worked best per case in the pilots / resize bench."""
    if not state.get("bear_found"):
        return []
    plan = []
    q = state["ratio"]  # the judge decides; resizing needs a detected head box
    if not q["ok"] and q.get("verdict", "head too small") == "head too small" and q.get("head_box"):
        plan.append({"attr": "ratio", "tool": "drag", "target": default_target("drag", "ratio", state)})
    c = state["color"]  # colour before ribbon: a later hue shift of the bear would also repaint a new ribbon (pilot v2)
    if not c["ok"]:
        plan.append({"attr": "color", "tool": "hue" if (c.get("sat") or 0) >= 0.25 else "inpaint", "target": "bear"})
    r = state["ribbon"]
    if not r["ok"]:
        if not r["present"] or not r.get("detected", r["present"]):  # judged missing, or no ribbon mask to recolour
            plan.append({"attr": "ribbon", "tool": "inpaint", "target": "neck"})
        elif (r.get("sat") or 0) < 0.30 or (r.get("val") or 0) < 0.30:  # black / grey / white ribbon
            plan.append({"attr": "ribbon", "tool": "inpaint", "target": "ribbon"})
        else:
            plan.append({"attr": "ribbon", "tool": "hue", "target": "ribbon"})
    return plan


def random_plan(state, rng: random.Random):
    """Per attribute the oracle would fix, a uniformly random tool at its default target (None -> logged as a skip)."""
    return [{"attr": s["attr"], "tool": (t := rng.choice(list(TOOLS))), "target": default_target(t, s["attr"], state)}
            for s in oracle_plan(state)]


TOOL_TEXT = "\n".join(f"- {name} (targets: {', '.join(TARGETS[name])}): {desc}" for name, desc in TOOLS.items())
TARGET_LINES = "\n".join(f"- {t}: {d}" for t, d in TARGET_TEXT.items())

SYSTEM = ("You are an image-editing agent. A user has a fixed preference for how teddy bears should look. "
          "Given the current generated image, decide which editing tools to apply, where, and in which order, so that "
          "the image satisfies every preference while changing as little else as possible. There are three tools; any "
          "tool may be used for any preference, but each tool only works on its listed targets. "
          "If everything is already satisfied, return an empty plan.")


def _user_text(state, with_measure):
    parts = [f"User preference: {PROFILE['text']}", "", "Tools:", TOOL_TEXT, "", "Targets:", TARGET_LINES, ""]
    parts += ["Inspection of the current image:", describe_state(state, with_measure=with_measure), ""]
    if not with_measure:
        parts += ["The image is attached.", ""]
    parts += ["Answer with JSON only, one step per preference that is not OK, in this form:",
              '{"plan": [{"attr": "color|ribbon|ratio", "tool": "hue|inpaint|drag", "target": "bear|ribbon|neck|head|body"}, ...], '
              '"reason": "one short sentence"}']
    return "\n".join(parts)


def parse_plan(d):
    """Keep well-formed steps; returns (plan, all_valid). Steps with a target the tool lacks are kept (they are
    logged as skips when run) so planner mistakes stay visible in the metrics."""
    steps, ok = [], True
    for s in (d or {}).get("plan", []):
        if not isinstance(s, dict) or s.get("tool") not in TOOLS:
            ok = False
            continue
        steps.append({"attr": s.get("attr"), "tool": s["tool"], "target": s.get("target")})
        if s.get("target") not in TARGETS[s["tool"]]:
            ok = False
    return steps, ok


class VLMPlanner:
    def __init__(self, device="cuda", four_bit=True):
        from transformers import AutoProcessor, BitsAndBytesConfig
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as VLM
        except ImportError:
            from transformers import AutoModelForImageTextToText as VLM
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_quant_type="nf4") if four_bit else None
        self.model = VLM.from_pretrained(MODELS["vlm"], quantization_config=q, torch_dtype=torch.bfloat16,
                                         device_map={"": device}, use_kernels=False).eval()
        self.proc = AutoProcessor.from_pretrained(MODELS["vlm"], min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28)
        self.device = device
        self.calls = 0
        self.parse_fail = 0

    @torch.no_grad()
    def ask(self, system, user_text, img=None, max_new_tokens=300):
        """One greedy chat turn; returns (raw text, seconds). Shared by the planner and the judge."""
        content = ([{"type": "image", "image": img}] if img is not None else []) + [{"type": "text", "text": user_text}]
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=[img] if img is not None else None, return_tensors="pt").to(self.device)
        if img is not None:  # (h, w) of the resized image the model saw; Qwen2.5-VL boxes are in these pixel units
            g = inputs["image_grid_thw"][0].tolist()
            self.last_hw = (g[1] * 14, g[2] * 14)
        t0 = time.time()
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        raw = self.proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        return raw, time.time() - t0

    @torch.no_grad()
    def p_yes(self, system, question, img):
        """P(Yes) vs P(No) from the logits of the first answer token (one forward pass, no generation)."""
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": question}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to(self.device)
        logits = self.model(**inp).logits[0, -1].float()
        tok = self.proc.tokenizer
        y, n = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
        return float(torch.softmax(logits[[y, n]], 0)[0])

    def plan(self, state, img, with_image):
        self.calls += 1
        raw, dt = self.ask(SYSTEM, _user_text(state, with_measure=not with_image), img if with_image else None)
        plan, ok = [], True
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            plan, ok = parse_plan(json.loads(m.group(0)) if m else None)
        except Exception:
            ok = False
        if not ok:
            self.parse_fail += 1
        return plan, {"raw": raw[:600], "parse_ok": ok, "t": round(dt, 2)}
