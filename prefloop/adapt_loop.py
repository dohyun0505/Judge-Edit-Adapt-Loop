"""Main experiment, collection phase: run the Judge-Edit loop until `--target` requests are accepted, with the generator
being SD 1.5 (phase 0 = C2, no adaptation) or SD 1.5 + the LoRA checkpoint of the previous round (phase p -> ck{p}).
Accepted (request prompt, final image) pairs go to the replay buffer; lora_train.py then trains on the new pairs only.

  python -m prefloop.adapt_loop --run runs/main_XXXX --phase 0 --target 32

Layout of a run:
  <run>/phase{p}/log.jsonl, img/      every request of the phase (same record as staged_loop)
  <run>/buffer/buffer.jsonl, *.png    accepted pairs, with the phase they came from
  <run>/lora/ck{n}/                   LoRA after training round n (n = 1, 2, 3)
Seeds: request r of phase p, generation i -> 25_600_000 + 10 * (1000 p + r) + i  (disjoint from repro and pilots).
Resumable: a restarted phase continues after the last logged request.
"""
import argparse
import json
import os
import time

from .config import PROMPT_SETS, PROFILE
from .perception import Perception
from .tools import Pipes
from .agent import VLMPlanner
from .judge import Judge
from .staged_loop import run_request, MASTER

SEED_BASE = 25_600_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--phase", type=int, required=True)
    ap.add_argument("--target", type=int, default=32, help="accepted pairs to collect in this phase")
    ap.add_argument("--max_req", type=int, default=120, help="safety cap on requests per phase")
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--N", type=int, default=2)
    ap.add_argument("--prompts", default="target", choices=sorted(PROMPT_SETS), help="request prompt set (cycled)")
    a = ap.parse_args()
    PROMPTS = PROMPT_SETS[a.prompts]
    pdir = os.path.join(a.run, f"phase{a.phase}")
    bdir = os.path.join(a.run, "buffer")
    os.makedirs(os.path.join(pdir, "img"), exist_ok=True)
    os.makedirs(bdir, exist_ok=True)
    lora = os.path.join(a.run, "lora", f"ck{a.phase}") if a.phase > 0 else None
    json.dump({"args": vars(a), "master_seed": MASTER, "seed_base": SEED_BASE, "lora": lora, "profile": PROFILE,
               "prompts": PROMPTS}, open(os.path.join(pdir, "config.json"), "w"), indent=1)

    logp = os.path.join(pdir, "log.jsonl")
    done = [json.loads(l) for l in open(logp)] if os.path.exists(logp) else []
    n_acc = sum(1 for d in done if d["accepted"])
    if n_acc >= a.target:
        print(f"phase {a.phase} already complete ({n_acc} accepted)"); return

    t_load = time.time()
    pipes, per = Pipes(), Perception()
    if lora:
        pipes.base.load_lora_weights(lora, weight_name="pytorch_lora_weights.safetensors")
        print("generator: SD 1.5 +", lora, flush=True)
    else:
        print("generator: SD 1.5 (no adaptation, C2)", flush=True)
    vlm = VLMPlanner()
    judge = Judge(per, vlm)
    models = (pipes, per, vlm, judge)
    print(f"models loaded in {time.time() - t_load:.0f}s", flush=True)

    log = open(logp, "a")
    buf = open(os.path.join(bdir, "buffer.jsonl"), "a")
    t_all, r = time.time(), len(done)
    while n_acc < a.target and r < a.max_req:
        gr = 1000 * a.phase + r
        prompt0 = PROMPTS[r % len(PROMPTS)]
        res = run_request(models, gr, prompt0, SEED_BASE, os.path.join(pdir, "img"), a.K, a.N)
        res["phase"] = a.phase
        log.write(json.dumps(res) + "\n"); log.flush()
        if res["accepted"]:
            i, j = res["accepted"]
            src = os.path.join(pdir, "img", f"r{gr:03d}_g{i}_e{j}.png")
            dst = os.path.join(bdir, f"p{a.phase}_r{gr:04d}.png")
            with open(src, "rb") as f_in, open(dst, "wb") as f_out:
                f_out.write(f_in.read())
            last = res["stages"][-1]
            buf.write(json.dumps({"image": os.path.basename(dst), "prompt": prompt0, "phase": a.phase, "req": gr,
                                  "accepted": res["accepted"], "ratio": last["ratio_value"],
                                  "edited": j > 0, "regenerated": i > 0,
                                  "quality": last.get("quality")}) + "\n"); buf.flush()
            n_acc += 1
        r += 1
        g0 = res["stages"][0]["ok"]
        el = time.time() - t_all
        print(f"[p{a.phase} {r:03d}] accepted={res['accepted']} ({n_acc}/{a.target})  first image ok: "
              f"C{int(g0['color'])} R{int(g0['ribbon'])} r{int(g0['ratio'])}  t={res['t_req']:.0f}s  elapsed {el / 60:.0f} min",
              flush=True)
    print(f"phase {a.phase} done: {n_acc} accepted from {r} requests in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
