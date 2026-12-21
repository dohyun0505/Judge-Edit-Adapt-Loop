"""Generation pipelines and the editing-tool library.

Every tool: fn(img, state, masks, ctx) -> (new_img, info). `info` records NFE and time for the cost metric.
Tool pool (12/17): three capability-distinct tools, each applicable to several targets; the planner picks tool AND target
per failing attribute (see TOOLS / TARGETS at the bottom):
  hue      classical HSV hue shift of a region (no diffusion)            targets bear, ribbon
  inpaint  SD 1.5 inpainting of a region with a target-specific prompt     targets bear, ribbon, neck (add ribbon), head
  drag     LightningDrag (resident server, own env) resize about anchor   targets head (enlarge), body (shrink)
The single-attribute helpers below (recolor_bear_hue, add_ribbon_inpaint, enlarge_head_warp, ...) are the building
blocks; the v1 nine-tool registry is kept in tools_v1_backup.py.txt.
"""
import time
import numpy as np
import cv2
import torch
from PIL import Image
from diffusers import (StableDiffusionPipeline, StableDiffusionInpaintPipeline,
                       StableDiffusionInstructPix2PixPipeline, DPMSolverMultistepScheduler)

from .config import MODELS, PROFILE, GEN, EDIT, NEGATIVE


class Pipes:
    """SD 1.5 base, SD 1.5 inpainting and InstructPix2Pix, sharing VAE and text encoder (fp16)."""

    def __init__(self, device="cuda"):
        kw = dict(torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False)
        self.base = StableDiffusionPipeline.from_pretrained(MODELS["sd"], variant="fp16", **kw).to(device)
        self.base.scheduler = DPMSolverMultistepScheduler.from_config(self.base.scheduler.config)
        shared = dict(vae=self.base.vae, text_encoder=self.base.text_encoder, tokenizer=self.base.tokenizer)
        self.inpaint = StableDiffusionInpaintPipeline.from_pretrained(MODELS["inpaint"], variant="fp16", **shared, **kw).to(device)
        self.inpaint.scheduler = DPMSolverMultistepScheduler.from_config(self.inpaint.scheduler.config)
        for p in (self.base, self.inpaint):
            p.set_progress_bar_config(disable=True)
        self.device = device
        self._ip2p, self._kw, self._shared = None, kw, shared

    @property
    def ip2p(self):
        """Loaded on first use only (no longer in the tool pool; kept for old scripts)."""
        if self._ip2p is None:
            self._ip2p = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                MODELS["ip2p"], variant="fp16", **self._shared, **self._kw).to(self.device)
            self._ip2p.set_progress_bar_config(disable=True)
        return self._ip2p

    def generate(self, prompt, seed):
        g = torch.Generator(self.device).manual_seed(seed)
        t0 = time.time()
        img = self.base(prompt, negative_prompt=NEGATIVE, num_inference_steps=GEN["steps"],
                        guidance_scale=GEN["guidance"], height=GEN["size"], width=GEN["size"], generator=g).images[0]
        return img, {"nfe": GEN["steps"] * 2, "t": round(time.time() - t0, 2)}  # x2: classifier-free guidance


# ---------------- helpers ----------------
def _dilate(mask, px):
    return cv2.dilate(mask.astype(np.uint8), np.ones((px, px), np.uint8)) > 0


def _erode(mask, px):
    return cv2.erode(mask.astype(np.uint8), np.ones((px, px), np.uint8)) > 0


def _mask_img(mask):
    return Image.fromarray((mask.astype(np.uint8) * 255))


def _shift_hue(img, mask, target_deg, sat_fn, val_fn, feather=5):
    arr = np.asarray(img.convert("RGB"))
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
    H, S, V = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    new = hsv.copy()
    new[..., 0] = (target_deg / 2.0) % 180
    new[..., 1] = np.clip(sat_fn(S), 0, 1) * 255
    new[..., 2] = np.clip(val_fn(V), 0, 1) * 255
    rgb_new = cv2.cvtColor(new.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), feather)[..., None]
    out = arr.astype(np.float32) * (1 - alpha) + rgb_new * alpha
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def _inpaint(ctx, img, mask, prompt, strength, seed_off, extra_neg=""):
    g = torch.Generator(ctx["pipes"].device).manual_seed(ctx["seed"] + seed_off)
    out = ctx["pipes"].inpaint(prompt=prompt, negative_prompt=NEGATIVE + extra_neg, image=img, mask_image=_mask_img(mask),
                               strength=strength, num_inference_steps=EDIT["steps"], guidance_scale=7.5,
                               height=img.size[1], width=img.size[0], generator=g).images[0]
    return out, int(EDIT["steps"] * strength) * 2


_LAMA = {}


def _lama(img, mask):
    """Object removal with LaMa (one forward pass, no diffusion): fills the mask with surrounding background texture."""
    import os
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if "m" not in _LAMA:
        _LAMA["m"] = torch.jit.load(os.path.expanduser(MODELS["lama"]), map_location=dev).eval()
    arr = np.asarray(img.convert("RGB"), np.float32) / 255.0
    H, W = arr.shape[:2]
    ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
    x = torch.from_numpy(np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode="reflect")).permute(2, 0, 1)[None].to(dev)
    m = torch.from_numpy(np.pad(mask.astype(np.float32), ((0, ph), (0, pw))))[None, None].to(dev)
    with torch.no_grad():
        y = _LAMA["m"](x, m)[0].permute(1, 2, 0)[:H, :W].clamp(0, 1).cpu().numpy()
    out = arr.copy()
    out[mask] = y[mask]
    return Image.fromarray((out * 255).round().astype(np.uint8))


def _ip2p(ctx, img, instruction, seed_off):
    g = torch.Generator(ctx["pipes"].device).manual_seed(ctx["seed"] + seed_off)
    out = ctx["pipes"].ip2p(instruction, image=img, num_inference_steps=20, image_guidance_scale=1.5,
                            guidance_scale=7.5, generator=g).images[0]
    return out, 20 * 3  # three passes per step (text, image, unconditional)


def _without_ribbon(masks, m):
    rib = masks.get("ribbon")
    return m & ~rib if rib is not None else m


def _need(masks, key):
    if masks.get(key) is None:
        raise ToolSkip(f"no {key} mask")


class ToolSkip(Exception):
    """Tool cannot run on this image (e.g. no ribbon detected for a ribbon recolour)."""


# ---------------- tools ----------------
MINT_RGB = np.array([[[170, 230, 205]]], np.uint8)  # soft mint (H ~155 deg, S ~0.26, V ~0.90)


def _recolor_lab(img, mask, rgb=MINT_RGB, feather=4, head=None):
    """Keep CIELAB lightness (shading, texture), replace the chroma (a, b) by the target colour's; lightness is pulled 30%
    towards the target's so dark fur becomes a pastel. Replaces the HSV version (12/19), which lifted V to >= 0.4 and kept
    the source saturation: shadows vanished and the fur looked neon, an artifact the LoRA then learned.
    12/20: small dark, near-neutral blobs inside the head (eyes, nose, mouth) keep their lightness and most of their
    neutral colour; before, they were lifted to a grey-mint smudge, which later checkpoints turned into dark eye patches."""
    arr = np.asarray(img.convert("RGB"))
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
    tgt = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    L = lab[..., 0]
    w = np.ones_like(L)
    reg = (head & mask) if head is not None and (head & mask).any() else mask
    if reg.any():
        med = np.median(L[reg])
        chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
        dark = ((L < 0.5 * med) & (L < 90) & (chroma < 14) & reg).astype(np.uint8)
        inner = cv2.erode(reg.astype(np.uint8), np.ones((7, 7), np.uint8))
        n, cc, stats, _ = cv2.connectedComponentsWithStats(dark)
        feat = np.zeros_like(dark)
        for k in range(1, n):
            blob = cc == k
            if 4 <= stats[k, cv2.CC_STAT_AREA] < 0.04 * reg.sum() and inner[blob].mean() > 0.8:
                feat[blob] = 1
        feat = cv2.dilate(feat, np.ones((3, 3), np.uint8))
        w = 1 - cv2.GaussianBlur(feat.astype(np.float32), (0, 0), 1.0)
    new = lab.copy()
    new[..., 0] = L * (1 - 0.3 * w) + 0.3 * w * tgt[0]
    cf = 0.25 + 0.75 * w
    new[..., 1] = 128 + (tgt[1] - 128) * cf
    new[..., 2] = 128 + (tgt[2] - 128) * cf
    out = cv2.cvtColor(new.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    al = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), feather)[..., None]
    return Image.fromarray((arr * (1 - al) + out * al).clip(0, 255).astype(np.uint8))


def recolor_bear_hue(img, state, masks, ctx):
    """Tool "hue" on the bear: CIELAB recolour to mint (name kept for log compatibility)."""
    _need(masks, "bear")
    m = _without_ribbon(masks, masks["bear"])
    return _recolor_lab(img, m, head=masks.get("head")), {"nfe": 0}


def recolor_bear_inpaint(img, state, masks, ctx):
    _need(masks, "bear")
    m = _without_ribbon(masks, _dilate(masks["bear"], 9))
    out, nfe = _inpaint(ctx, img, m, "a mint green teddy bear, plush toy, photo", 0.9, 11)
    return out, {"nfe": nfe}


def recolor_bear_ip2p(img, state, masks, ctx):
    out, nfe = _ip2p(ctx, img, "make the teddy bear mint green", 12)
    return out, {"nfe": nfe}


def _neck_box(state, W, H):
    bx0, by0, bx1, by1 = state["bear_box"]
    bw, bh = bx1 - bx0, by1 - by0
    if state["ratio"].get("head_box"):
        hx0, hy0, hx1, hy1 = state["ratio"]["head_box"]
        cx, cy = (hx0 + hx1) / 2, hy1
    else:
        cx, cy = (bx0 + bx1) / 2, by0 + 0.38 * bh
    w, h = 0.50 * bw, 0.16 * bh
    x0, y0, x1, y1 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2)), int(min(W, cx + w / 2)), int(min(H, cy + h / 2))
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


ORANGE_RGB = np.array([245, 140, 30], np.float32)


def _prefill(img, mask, rgb, keep=0.25):
    """Paint the masked area with a flat colour (keeping a little of the original shading) as a colour hint for inpainting."""
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    lum = arr.mean(-1, keepdims=True) / 255.0
    fill = rgb[None, None, :] * (0.75 + 0.5 * (lum - 0.5))
    arr[mask] = arr[mask] * keep + fill[mask] * (1 - keep)
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def _bow_mask(box_mask):
    """Two-lobed bow shape inside the neck box, so the colour hint looks like a bow, not a rectangle."""
    ys, xs = np.where(box_mask)
    if ys.size == 0:
        return box_mask
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    cy, cx, h, w = (y0 + y1) / 2, (x0 + x1) / 2, (y1 - y0) / 2, (x1 - x0) / 2
    yy, xx = np.mgrid[0:box_mask.shape[0], 0:box_mask.shape[1]]
    left = ((xx - (cx - w / 2)) / (w / 2)) ** 2 + ((yy - cy) / h) ** 2 <= 1
    right = ((xx - (cx + w / 2)) / (w / 2)) ** 2 + ((yy - cy) / h) ** 2 <= 1
    knot = ((xx - cx) / (w / 6)) ** 2 + ((yy - cy) / (h / 1.5)) ** 2 <= 1
    return (left | right | knot) & box_mask


def add_ribbon_inpaint(img, state, masks, ctx):
    if not state.get("bear_found"):
        raise ToolSkip("no bear")
    box = _neck_box(state, *img.size)
    hint = _prefill(img, _bow_mask(box), ORANGE_RGB, keep=0.0)
    out, nfe = _inpaint(ctx, hint, box, "a bright orange satin ribbon bow tied around the neck of a teddy bear, photo", 0.5, 13)
    return out, {"nfe": nfe}


def recolor_ribbon_inpaint(img, state, masks, ctx):
    """For dark / grey / white ribbons, where a hue shift cannot produce orange."""
    _need(masks, "ribbon")
    m = _dilate(masks["ribbon"], 5)
    hint = _prefill(img, m, ORANGE_RGB, keep=0.0)
    out, nfe = _inpaint(ctx, hint, m, "a bright orange satin ribbon bow, photo", 0.5, 16)
    return out, {"nfe": nfe}


def add_ribbon_ip2p(img, state, masks, ctx):
    out, nfe = _ip2p(ctx, img, "add an orange ribbon bow around the teddy bear's neck", 14)
    return out, {"nfe": nfe}


def recolor_ribbon_hue(img, state, masks, ctx):
    _need(masks, "ribbon")
    out = _shift_hue(img, masks["ribbon"], PROFILE["ribbon"]["target_hue_deg"], lambda S: S * 0.5 + 0.5, lambda V: V * 0.5 + 0.5, 3)
    return out, {"nfe": 0}


def enlarge_head_warp(img, state, masks, ctx):
    """Scale the head (SAM mask) about the neck so head height ~ body height, then blend the seam by inpainting."""
    _need(masks, "head")
    q = state["ratio"]
    if q.get("value") is None:
        raise ToolSkip("ratio unknown")
    hx0, hy0, hx1, hy1 = [int(v) for v in q["head_box"]]
    r = q.get("vlm_value") or q["value"]  # prefer the judge's (VLM grounding) ratio; DINO head box gives the mask
    f = float(np.clip(1.0 / max(r, 1e-3), 1.0, 1.8))
    if f <= 1.02 and q.get("verdict") == "head too small":  # judge says too small but no value: default enlargement
        f = 1.3
    f = min(f, (hy1 - 16) / max(hy1 - hy0, 1))  # keep the new head inside the image with a margin (else unmeasurable)
    if f <= 1.02:
        raise ToolSkip("head already large enough")
    arr = np.asarray(img.convert("RGB")).copy()
    Hh, Ww = arr.shape[:2]
    crop = arr[hy0:hy1, hx0:hx1]
    cm = masks["head"][hy0:hy1, hx0:hx1].astype(np.uint8)
    nh, nw = int((hy1 - hy0) * f), int((hx1 - hx0) * f)
    crop_s = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
    cm_s = cv2.resize(cm, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    cx = (hx0 + hx1) / 2
    ny1, nx0 = hy1, int(cx - nw / 2)
    ny0 = ny1 - nh
    new_mask = np.zeros((Hh, Ww), bool)
    for yy in range(nh):  # paste with clipping
        y = ny0 + yy
        if 0 <= y < Hh:
            xs = np.arange(nw) + nx0
            ok = (xs >= 0) & (xs < Ww) & cm_s[yy]
            arr[y, xs[ok]] = crop_s[yy, ok]
            new_mask[y, xs[ok]] = True
    pasted = Image.fromarray(arr)
    ring = _dilate(new_mask, 15) & ~_erode(new_mask, 9)
    out, nfe = _inpaint(ctx, pasted, ring, "a teddy bear with a big round head, plush toy, photo", 0.55, 15)
    return out, {"nfe": nfe, "scale": round(f, 3)}


def ratio_room(state):
    """(current ratio, head scale needed for 1:1, max head scale before the head hits the top margin). None if unknown."""
    q = state.get("ratio", {})
    r = q.get("vlm_value") or q.get("value")
    if not r or not q.get("head_box"):
        return None
    hx0, hy0, hx1, hy1 = q["head_box"]
    return r, 1.0 / r, (hy1 - 16) / max(hy1 - hy0, 1)


def head_room_enough(state):
    """True if enlarging the head (capped by the space above it) can reach the lower edge of the target range."""
    rr = ratio_room(state)
    if rr is None:
        return True
    r, _, room = rr
    return r * min(room, 1.8) >= PROFILE["ratio"]["range"][0]


def shrink_body_warp(img, state, masks, ctx):
    """Shrink the body (bear mask below the head) uniformly so body height ~ head height, feet kept on the floor,
    head lowered onto the shorter body. Needs no space above the head. Old bear removed with LaMa;
    neck seam blended with SD inpainting."""
    _need(masks, "bear")
    q = state["ratio"]
    r = q.get("vlm_value") or q.get("value")
    if not r or not q.get("head_box"):
        raise ToolSkip("ratio unknown")
    s = float(np.clip(r, 0.55, 1.0))  # body_h * s = head_h  ->  s = head_h / body_h = ratio
    if s >= 0.98:
        raise ToolSkip("body already short enough")
    hx0, hy0, hx1, hy1 = [int(v) for v in q["head_box"]]
    arr = np.asarray(img.convert("RGB")).copy()
    Hh, Ww = arr.shape[:2]
    head = masks["head"] if masks.get("head") is not None else np.zeros_like(masks["bear"])
    body = masks["bear"].copy()
    body[:max(hy1 - 4, 0)] = False  # everything below the neck line (small overlap hides the seam)
    body &= ~_erode(head, 3)
    ys, xs = np.nonzero(body)
    if len(ys) < 200:
        raise ToolSkip("no body pixels")
    by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop, cm = arr[by0:by1, bx0:bx1], body[by0:by1, bx0:bx1].astype(np.uint8)
    nh, nw = max(1, int((by1 - by0) * s)), max(1, int((bx1 - bx0) * s))
    crop_s = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    cm_s = cv2.resize(cm, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    # anchor at the bottom (feet stay on the floor, shadow stays plausible); the head moves down by the height lost.
    # Anchoring at the neck left the bear floating above a dark smear (pilot 12/03).
    ax = (hx0 + hx1) / 2
    ny0, nx0 = by1 - nh, int(ax - (ax - bx0) * s)
    dy = ny0 - by0  # downward shift of the neck / head
    new_body = np.zeros((Hh, Ww), bool)
    ys_, xs_ = np.nonzero(cm_s)
    ty, tx = ys_ + ny0, xs_ + nx0
    ok = (ty >= 0) & (ty < Hh) & (tx >= 0) & (tx < Ww)
    new_body[ty[ok], tx[ok]] = True
    # move everything of the bear above the neck line (SAM head masks are often partial and left the face behind)
    upper = masks["bear"].copy()
    upper[max(hy1, 0):] = False
    hys, hxs = np.nonzero(upper | head)
    head_new = np.zeros_like(head)
    hok = hys + dy < Hh
    head_new[hys[hok] + dy, hxs[hok]] = True
    # 1) remove the whole old bear (head + body) with LaMa (SD inpainting re-grows legs/paws in the gap)
    removed = _lama(img, _dilate(masks["bear"] | head, 11))
    # 2) paste the shrunken body (on the floor) and the moved head (on top of it)
    pasted = np.asarray(removed).copy()
    pasted[ty[ok], tx[ok]] = crop_s[ys_[ok], xs_[ok]]
    pasted[hys[hok] + dy, hxs[hok]] = arr[hys[hok], hxs[hok]]
    pasted = Image.fromarray(pasted)
    out, nfe1 = pasted, 0
    head = head_new
    hy1 += dy
    seam = np.zeros((Hh, Ww), bool)
    seam[max(hy1 - 14, 0):min(hy1 + 14, Hh), max(hx0 - 10, 0):min(hx1 + 10, Ww)] = True
    seam &= _dilate(new_body | head, 9)
    out, nfe2 = _inpaint(ctx, out, seam, "a teddy bear with a big round head and a small body, plush toy, photo", 0.55, 18)
    return out, {"nfe": nfe1 + nfe2, "lama_calls": 1, "scale": round(s, 3)}


# ---------------- LightningDrag client ----------------
class LDClient:
    """Talks to editors/ld_server.py (env `lightningdrag`); starts it on first use and stops it at exit."""
    PORT = 6010
    # override with CONDA_SH / LIGHTNINGDRAG_DIR / LIGHTNINGDRAG_ENV if your installation differs
    START = ("source ${{CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}} && conda activate ${{LIGHTNINGDRAG_ENV:-lightningdrag}} && "
             "cd ${{LIGHTNINGDRAG_DIR:-$HOME/editors/LightningDrag}} && exec python {srv} --port {port}")

    def __init__(self):
        self.conn, self.proc = None, None

    def _connect(self):
        from multiprocessing.connection import Client
        return Client(("127.0.0.1", self.PORT), authkey=b"prefloop")

    def start(self, timeout=300):
        import os, subprocess, atexit
        if self.conn is not None:
            return
        try:
            self.conn = self._connect(); return  # already running (e.g. started by hand)
        except OSError:
            pass
        srv = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "editors", "ld_server.py")
        log = open(os.path.join(os.environ.get("TMPDIR", "/tmp"), "ld_server.log"), "a")
        self.proc = subprocess.Popen(["bash", "-c", self.START.format(srv=srv, port=self.PORT)], stdout=log, stderr=log)
        atexit.register(self.stop)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError("LightningDrag server exited; see /tmp/ld_server.log")
            try:
                self.conn = self._connect(); return
            except OSError:
                time.sleep(2)
        raise RuntimeError("LightningDrag server did not start")

    def run(self, img, mask, scale, anchor, seed):
        import tempfile, os
        self.start()
        d = tempfile.mkdtemp(prefix="ld_")
        ip, mp, op = (os.path.join(d, n) for n in ("in.png", "mask.png", "out.png"))
        img.save(ip); _mask_img(mask).save(mp)
        self.conn.send({"image": ip, "mask": mp, "out": op, "scale": float(scale),
                        "anchor": [float(anchor[0]), float(anchor[1])], "seed": int(seed)})
        r = self.conn.recv()
        if not r.get("ok"):
            raise ToolSkip(f"lightningdrag failed: {r.get('error')}")
        out = Image.open(op).convert("RGB")
        out.load()
        return out, r["t"]

    def stop(self):
        try:
            if self.conn is not None:
                self.conn.send({"cmd": "quit"}); self.conn.recv()
        except Exception:
            pass
        self.conn = None
        if self.proc is not None:
            try:
                self.proc.wait(20)
            except Exception:
                self.proc.kill()
            self.proc = None


LD = LDClient()


def _ratio_now(state):
    q = state.get("ratio", {})
    r = q.get("vlm_value") or q.get("value")
    if not r or not q.get("head_box"):
        raise ToolSkip("ratio unknown")
    return q, r


ZOOM_MIN = 0.75
OUTPAINT_PROMPT = "background continuation, empty wall and floor of the same room, photo"
OUTPAINT_NEG = ", teddy bear, toy, animal, person, object"


def _zoom_for_head(img, q, masks, ctx, f_req, seed_off):
    """If the head lacks room to grow by f_req, shrink the whole image by z (bottom-centre anchored, so the floor stays)
    and outpaint the freed top/side border. Returns (img, head_box, masks, z, nfe); z = 1 means unchanged."""
    W, H = img.size
    hx0, hy0, hx1, hy1 = q["head_box"]
    h = max(hy1 - hy0, 1)
    if hy1 - f_req * h >= 16:
        return img, q["head_box"], masks, 1.0, 0
    z = float(np.clip((H - 16) / (H - hy1 + f_req * h), ZOOM_MIN, 1.0))
    if z >= 0.99:
        return img, q["head_box"], masks, 1.0, 0
    w2, h2 = int(round(W * z)), int(round(H * z))
    ox, oy = (W - w2) // 2, H - h2
    small = np.asarray(img.convert("RGB").resize((w2, h2), Image.LANCZOS))
    canvas = cv2.copyMakeBorder(small, oy, 0, ox, W - w2 - ox, cv2.BORDER_REPLICATE)
    keep = np.zeros((H, W), bool)
    keep[oy:, ox:ox + w2] = True
    border = _dilate(~keep, 8)
    out, nfe = _inpaint(ctx, Image.fromarray(canvas), border, OUTPAINT_PROMPT, 1.0, seed_off, extra_neg=OUTPAINT_NEG)
    new_masks = {}
    for k, m in masks.items():
        if isinstance(m, np.ndarray) and m.shape == (H, W):
            mm = np.zeros((H, W), bool)
            mm[oy:, ox:ox + w2] = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w2, h2), Image.NEAREST)) > 127
            new_masks[k] = mm
        else:
            new_masks[k] = m
    box = [ox + z * hx0, oy + z * hy0, ox + z * hx1, oy + z * hy1]
    return out, box, new_masks, z, nfe


def drag_head(img, state, masks, ctx):
    """LightningDrag: enlarge the head about the neck by f = 1/ratio. If there is no room above the head, the whole image
    is first zoomed out (>= 0.75x) and the border outpainted, so the head can grow without leaving the frame."""
    _need(masks, "head")
    q, r = _ratio_now(state)
    f_req = float(np.clip(1.0 / r, 1.0, 1.8))
    if f_req <= 1.02:
        raise ToolSkip("head already large enough")
    img, box, masks, z, nfe0 = _zoom_for_head(img, q, masks, ctx, f_req, 23)
    hx0, hy0, hx1, hy1 = box
    f = min(f_req, (hy1 - 16) / max(hy1 - hy0, 1))
    if f <= 1.02:
        raise ToolSkip("head cannot grow (no space above even after zoom-out)")
    out, t = LD.run(img, masks["head"], f, ((hx0 + hx1) / 2, hy1), ctx["seed"] + 21)
    return out, {"nfe": 8 * 2 + nfe0, "scale": round(f, 3), "scale_req": round(f_req, 3), "zoom": round(z, 3), "t_ld": t}


def drag_body(img, state, masks, ctx):
    """LightningDrag: shrink the body (bear below the neck line) towards the feet by s = ratio."""
    _need(masks, "bear")
    q, r = _ratio_now(state)
    s = float(np.clip(r, 0.55, 1.0))
    if s >= 0.98:
        raise ToolSkip("body already short enough")
    body = masks["bear"].copy()
    body[:int(q["head_box"][3])] = False
    ys, xs = np.nonzero(body)
    if len(ys) < 200:
        raise ToolSkip("no body pixels")
    anchor = ((q["head_box"][0] + q["head_box"][2]) / 2, float(ys.max()))
    out, t = LD.run(img, body, s, anchor, ctx["seed"] + 22)
    return out, {"nfe": 8 * 2, "scale": round(s, 3), "t_ld": t}


def inpaint_head(img, state, masks, ctx):
    """SD inpainting of a larger head: the head region grown by f about the neck is repainted as a big round head."""
    _need(masks, "head")
    q, r = _ratio_now(state)
    f_req = float(np.clip(1.0 / r, 1.0, 1.8))
    if f_req <= 1.02:
        raise ToolSkip("head already large enough")
    img, box, masks, z, nfe0 = _zoom_for_head(img, q, masks, ctx, f_req, 24)
    hx0, hy0, hx1, hy1 = box
    f = min(f_req, (hy1 - 16) / max(hy1 - hy0, 1))
    if f <= 1.02:
        raise ToolSkip("head cannot grow (no space above even after zoom-out)")
    ys, xs = np.nonzero(masks["head"])
    ax, ay = (hx0 + hx1) / 2, hy1
    H, W = masks["head"].shape
    big = np.zeros_like(masks["head"])
    big[np.clip((ay + f * (ys - ay)).astype(int), 0, H - 1), np.clip((ax + f * (xs - ax)).astype(int), 0, W - 1)] = True
    m = _dilate(big | masks["head"], 9)
    out, nfe = _inpaint(ctx, img, m, "a teddy bear with a very big round head, plush toy, photo", 0.85, 19)
    return out, {"nfe": nfe + nfe0, "scale": round(f, 3), "scale_req": round(f_req, 3), "zoom": round(z, 3)}


# tool -> target -> implementation. Each target fixes what is painted (bear/ribbon colour, ribbon added at the neck,
# head size) from the user profile, so the planner only chooses the tool and where to apply it.
IMPL = {
    "hue": {"bear": recolor_bear_hue, "ribbon": recolor_ribbon_hue},
    "inpaint": {"bear": recolor_bear_inpaint, "ribbon": recolor_ribbon_inpaint, "neck": add_ribbon_inpaint,
                "head": inpaint_head},
    "drag": {"head": drag_head, "body": drag_body},
}
TARGETS = {t: list(v) for t, v in IMPL.items()}
TARGET_TEXT = {
    "bear": "the teddy bear's fur (painted mint)",
    "ribbon": "an existing ribbon/bow (painted orange)",
    "neck": "a box at the bear's neck (a new orange ribbon bow is painted there)",
    "head": "the bear's head (made larger, growing upwards from the neck)",
    "body": "the bear's body below the head (made shorter, feet stay on the floor)",
}
TOOLS = {
    "hue": "Recolour the target's pixels (classical image processing, no diffusion, ~0.1 s). Keeps texture, shading and "
           "shape exactly. Cannot add objects or change shape; a white, grey or black region only turns pale or muddy.",
    "inpaint": "Repaint the target region with SD 1.5 inpainting (~1-2 s). Can change colour, add an object or redraw a "
               "region; may change texture and identity inside the region.",
    "drag": "Point-based drag editing with LightningDrag (~2-5 s): resizes the target about an anchor while keeping its "
            "appearance. Only changes shape/size, not colour.",
}


def apply_tool(tool, target, img, state, masks, ctx):
    """Run one plan step. Unknown or inapplicable (tool, target) pairs raise ToolSkip."""
    fn = IMPL.get(tool, {}).get(target)
    if fn is None:
        raise ToolSkip(f"{tool} cannot act on {target}")
    if target == "ribbon" and masks.get("ribbon") is None:
        # the judge saw a wrong-coloured ribbon but detection found none to recolour: paint a new one at the neck
        out, info = add_ribbon_inpaint(img, state, masks, ctx)
        return out, {**info, "redirect": "inpaint:neck"}
    return fn(img, state, masks, ctx)
