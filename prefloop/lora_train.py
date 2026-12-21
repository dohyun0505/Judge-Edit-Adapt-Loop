"""LoRA training round n on the replay pairs collected in phase n-1 only, continuing from ck{n-1} (weights + optimizer).

  python -m prefloop.lora_train --run runs/main_XXXX --round 1 [--k 10]

Pairs are (request prompt, accepted image): the rewritten prompt is never used, so the model has to learn the
preference from the plain request. steps = k x (number of new pairs), batch 1, constant LR.
Output: <run>/lora/ck{n}/pytorch_lora_weights.safetensors (diffusers format, for load_lora_weights),
        peft.safetensors + optim.pt (to continue), train.json (loss curve, time).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file, load_file
from diffusers import StableDiffusionPipeline, DDPMScheduler
from diffusers.training_utils import cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

from .config import MODELS

LORA = dict(r=8, lora_alpha=8, init_lora_weights="gaussian", target_modules=["to_k", "to_q", "to_v", "to_out.0"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--k", type=int, default=10, help="steps per new image")
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()
    n = a.round
    out = os.path.join(a.run, "lora", f"ck{n}")
    if os.path.exists(os.path.join(out, "pytorch_lora_weights.safetensors")):
        print(f"round {n} already trained"); return
    os.makedirs(out, exist_ok=True)
    init = os.path.join(a.run, "lora", f"ck{n - 1}") if n > 1 else None
    bdir = os.path.join(a.run, "buffer")
    pairs = [d for d in map(json.loads, open(os.path.join(bdir, "buffer.jsonl"))) if d["phase"] == n - 1]
    assert pairs, f"no pairs from phase {n - 1}"
    steps = a.k * len(pairs)
    dev = "cuda"
    torch.manual_seed(25 * 1000 + n)
    rng = np.random.default_rng(np.random.SeedSequence(25, spawn_key=(10, n)))

    t0 = time.time()
    pipe = StableDiffusionPipeline.from_pretrained(MODELS["sd"], variant="fp16", torch_dtype=torch.float16,
                                                   safety_checker=None, requires_safety_checker=False).to(dev)
    unet, vae, te, tok = pipe.unet, pipe.vae, pipe.text_encoder, pipe.tokenizer
    for m in (unet, vae, te):
        m.requires_grad_(False)
    sched = DDPMScheduler.from_pretrained(MODELS["sd"], subfolder="scheduler")
    unet.add_adapter(LoraConfig(**LORA))
    if init:
        set_peft_model_state_dict(unet, load_file(os.path.join(init, "peft.safetensors")))
    cast_training_params(unet, dtype=torch.float32)
    params = [p for p in unet.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2)
    if init:
        opt.load_state_dict(torch.load(os.path.join(init, "optim.pt")))
    unet.enable_gradient_checkpointing()
    unet.train()

    with torch.no_grad():
        mu, sd, emb = [], [], []
        for d in pairs:
            im = Image.open(os.path.join(bdir, d["image"])).convert("RGB").resize((512, 512))
            x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)[None].to(dev, torch.float16) / 127.5 - 1
            dist = vae.encode(x).latent_dist
            mu.append(dist.mean); sd.append(dist.std)
            ids = tok(d["prompt"], padding="max_length", max_length=tok.model_max_length, truncation=True,
                      return_tensors="pt").input_ids.to(dev)
            emb.append(te(ids)[0])
    sf = vae.config.scaling_factor
    t_prep = time.time() - t0

    scaler = torch.amp.GradScaler("cuda")
    losses, order = [], []
    t1 = time.time()
    for s in range(steps):
        if not order:
            order = list(rng.permutation(len(pairs)))
        i = order.pop()
        lat = (mu[i] + sd[i] * torch.randn_like(sd[i])) * sf
        noise = torch.randn_like(lat)
        t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev)
        noisy = sched.add_noise(lat, noise, t)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(noisy, t, emb[i]).sample
        loss = F.mse_loss(pred.float(), noise.float())
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if (s + 1) % 50 == 0 or s + 1 == steps:
            print(f"round {n} step {s + 1}/{steps} loss(last 50) {np.mean(losses[-50:]):.4f}", flush=True)
    t_train = time.time() - t1

    peft_sd = get_peft_model_state_dict(unet)
    save_file({k: v.detach().float().contiguous().cpu() for k, v in peft_sd.items()}, os.path.join(out, "peft.safetensors"))
    torch.save(opt.state_dict(), os.path.join(out, "optim.pt"))
    StableDiffusionPipeline.save_lora_weights(out, unet_lora_layers=convert_state_dict_to_diffusers(peft_sd),
                                              safe_serialization=True)
    json.dump({"round": n, "init": init, "pairs": len(pairs), "steps": steps, "k": a.k, "lr": a.lr, "lora": LORA,
               "t_prep_s": round(t_prep, 1), "t_train_s": round(t_train, 1), "s_per_step": round(t_train / steps, 3),
               "loss": [round(x, 5) for x in losses], "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)},
              open(os.path.join(out, "train.json"), "w"))
    print(f"round {n} done: {len(pairs)} pairs, {steps} steps, {t_train / 60:.1f} min, peak "
          f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB -> {out}", flush=True)


if __name__ == "__main__":
    main()
