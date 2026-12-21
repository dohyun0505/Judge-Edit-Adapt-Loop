"""Resident LightningDrag server (env `lightningdrag`, diffusers 0.29), so the prefloop loop (diffusers 0.43) can call it
without reloading the model every edit. Protocol: multiprocessing.connection on 127.0.0.1, plain dicts only
(images are passed as PNG paths, so numpy/pickle versions of the two envs never meet).

  request : {"image": png, "mask": png, "out": png, "scale": f, "anchor": [x, y], "npts": 8, "seed": 42}
            or {"image", "mask", "out", "drag": [x0, y0, x1, y1, ...]}      (handle -> target, original pixels)
            or {"cmd": "ping"} / {"cmd": "quit"}
  reply   : {"ok": True, "out": png, "t": seconds, "points": [...]} or {"ok": False, "error": str}

Started by prefloop.tools.LDClient:
  cd $LIGHTNINGDRAG_DIR && python <repo>/editors/ld_server.py --port 6010
Point placement is the same as run_lightning_drag.py (handles on the mask contour, targets A + f (p - A)).
"""
import argparse
import math
import os
import sys
import time
import traceback
from multiprocessing.connection import Listener

import cv2
import numpy as np
from PIL import Image

LD = os.environ.get("LIGHTNINGDRAG_DIR", os.path.expanduser("~/editors/LightningDrag"))
sys.path.insert(0, LD)
CK = os.path.join(LD, "checkpoints")


def points_and_mask(img, m, scale=None, anchor=None, drag=None, npts=8, sx=1.0, sy=1.0):
    """Handle/target points and the editable mask (must contain the targets; for enlarging, the grown object)."""
    H, W = m.shape
    pts, xs, ys = [], None, None
    if drag:
        pts = [[int(drag[i] * sx), int(drag[i + 1] * sy)] for i in range(0, len(drag), 2)]
    else:
        ys, xs = np.nonzero(m)
        A = np.array([xs.mean(), ys.mean()]) if anchor is None else np.array([anchor[0] * sx, anchor[1] * sy])
        cnt = max(cv2.findContours(m.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0, :]
        for i in np.linspace(0, len(cnt), npts, endpoint=False).astype(int):
            p = cnt[i].astype(float)
            q = np.clip(A + scale * (p - A), 0, [W - 1, H - 1])
            pts += [[int(p[0]), int(p[1])], [int(q[0]), int(q[1])]]
    tgt = np.zeros_like(m)
    for x, y in pts[1::2]:
        cv2.circle(tgt, (x, y), 12, 1, -1)
    if scale and scale > 1 and xs is not None:
        it = int(max(np.ptp(xs), np.ptp(ys)) * (scale - 1) / 2) + 5
        m = np.clip(m + cv2.dilate(m, np.ones((3, 3)), iterations=it), 0, 1).astype(np.uint8)
    m = np.clip(m + tgt, 0, 1).astype(np.uint8)
    return pts, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=6010)
    ap.add_argument("--base", default=os.path.join(CK, "sd15-inpainting"))
    a = ap.parse_args()
    from utils.ui_utils import LightningDragUI
    t0 = time.time()
    ui = LightningDragUI(a.base, os.path.join(CK, "sd-vae-ft-mse"), os.path.join(CK, "IP-Adapter/models"),
                         os.path.join(CK, "lightning-drag-sd15"), os.path.join(CK, "lcm-lora-sdv1-5"))
    steps, gs = 8, 3.0  # LCM-LoRA settings (as in run_lightning_drag.py)
    print(f"LightningDrag loaded in {time.time() - t0:.0f}s, listening on {a.port}", flush=True)
    with Listener(("127.0.0.1", a.port), authkey=b"prefloop") as lst:
        while True:
            conn = lst.accept()
            try:
                while True:
                    try:
                        req = conn.recv()
                    except EOFError:
                        break
                    if req.get("cmd") == "quit":
                        conn.send({"ok": True}); conn.close(); return
                    if req.get("cmd") == "ping":
                        conn.send({"ok": True}); continue
                    t1 = time.time()
                    try:
                        img = np.array(Image.open(req["image"]).convert("RGB"))
                        H0, W0 = img.shape[:2]
                        k = math.sqrt(512 * 512 / (H0 * W0))
                        H, W = int(round(H0 * k / 64)) * 64, int(round(W0 * k / 64)) * 64
                        img = np.array(Image.fromarray(img).resize((W, H), Image.LANCZOS))
                        m = np.array(Image.open(req["mask"]).convert("L"))
                        m = (cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
                        pts, m = points_and_mask(img, m, req.get("scale"), req.get("anchor"), req.get("drag"),
                                                 req.get("npts", 8), W / W0, H / H0)
                        out = ui.run_drag(req.get("seed", 42), img, m, pts, steps, gs, "inv_square")[0]
                        out.resize((W0, H0), Image.LANCZOS).save(req["out"])
                        conn.send({"ok": True, "out": req["out"], "t": round(time.time() - t1, 2), "points": pts})
                    except Exception as e:
                        traceback.print_exc()
                        conn.send({"ok": False, "error": f"{type(e).__name__}: {e}", "t": round(time.time() - t1, 2)})
            finally:
                conn.close()


if __name__ == "__main__":
    main()
