# Judge–Edit–Adapt Loop: Imposing the User's Taste on Diffusion Model

Mini-project for 430.758 Generative Diffusion Models (Track E, evaluation and memorization).

A user states a preference once: *"teddy bears should be mint green, wear an orange or yellow ribbon, and have a head as tall as the body (1:1)"*. A VLM (Qwen2.5-VL-7B) judges each Stable Diffusion 1.5 sample. It then edits the failing attributes (Lab recolour, SD inpainting, LightningDrag) or rewrites the prompt and regenerates. Accepted images adapt SD 1.5 with LoRA over four rounds.

The repository also reproduces two results of Lecture 19: the sample-size bias of FID (Fig. 1) and the case of same FID with opposite failures (Fig. 3).

## Two commands

| What | Command | Time (RTX 3090) | Produces |
|---|---|---|---|
| Reproduction (Lecture 19 Fig. 1 and Fig. 3) | `bash run_repro.sh` | Gaussian: seconds on CPU. SD 1.5 sets: about 2.5 GPU-h | `runs/repro/*.json`, `report/figs/fig_repro.pdf` (Figure 1) |
| Main experiment (loop, LoRA, evaluation) | `bash run_all_main.sh runs/main` | about 8 GPU-h (4.9 h loop + 3.2 h evaluation) | `runs/main/eval/report.txt`, `report/figs/fig_main.pdf` (Figure 2), `report/figs/table_main.tex` (Table 1), `report/figs/stages.json` |

Every step is resumable: rerunning a command skips the finished images, phases and checkpoints. Run both commands from any directory; the scripts `cd` to the repository root themselves.

### Figures from saved results only

These commands need no GPU.

```bash
python report/make_fig_repro.py                          # Figure 1 from runs/repro/*.json
python report/make_fig_main.py --run runs/main_1221      # Figure 2 + Table 1 (needs the run's eval images)
```

### Single steps

```bash
bash run_repro.sh gauss | sd | fig          # parts of the reproduction
bash run_main.sh runs/main                  # phases 0-3 of the loop, each followed by a LoRA round
bash run_eval.sh runs/main                  # evaluate ck0..ck4 -> runs/main/eval/report.txt
bash run.sh eval_ckpt report --run runs/main
```

## Setup

The code was tested on Ubuntu (WSL2) with one RTX 3090 (24 GB).

1. **Main environment** (Python 3.11):
   ```bash
   conda create -n prefloop python=3.11 -y && conda activate prefloop
   pip install -r env/requirements_prefloop.txt
   ```
2. **LightningDrag** (separate environment, Python 3.9; used only by the `drag` tool):
   ```bash
   git clone https://github.com/magic-research/LightningDrag ~/editors/LightningDrag   # tested at commit 73de513
   conda create -n lightningdrag python=3.9 -y && conda activate lightningdrag
   pip install -r env/requirements_lightningdrag.txt
   ```
   Then download the checkpoints listed in the LightningDrag README into `~/editors/LightningDrag/checkpoints/`. The prefloop process starts `editors/ld_server.py` in that environment automatically.
3. **Extra weights** in `~/models/` (override with `MODELS_DIR`):
   - `sscd_disc_mixup.torchscript.pt`: SSCD copy-detection descriptor, from facebookresearch/sscd-copy-detection.
   - `big-lama.pt`: LaMa, used to remove the bear before shrinking it. From the v0.1.0 release of enesmsahin/simple-lama-inpainting.
   - `inception-2015-12-05.pt` (optional): clean-fid downloads it if it is missing.

   SD 1.5, SD 1.5 inpainting, Qwen2.5-VL-7B-Instruct, Grounding DINO, SAM (ViT-H) and DINOv2 are downloaded from the Hugging Face Hub on first use. Their model ids are in `prefloop/config.py`.

### Environment variables

All are optional.

| Variable | Default | Meaning |
|---|---|---|
| `CONDA_SH` | `~/miniconda3/etc/profile.d/conda.sh` | conda activation script |
| `PREFLOOP_ENV` | `prefloop` | main environment name |
| `LIGHTNINGDRAG_DIR` | `~/editors/LightningDrag` | LightningDrag repository |
| `LIGHTNINGDRAG_ENV` | `lightningdrag` | LightningDrag environment name |
| `MODELS_DIR` | `~/models` | SSCD, LaMa, Inception weights |
| `MAX_POWER_W` | unset | if set, refuse to start when the GPU power limit is higher |

## Seeds and configuration

- **Master seed 25.** All seed ranges are disjoint.
- **Reproduction:**
  - SD set A uses seeds 25,000,000 + i; set B uses 25,100,000 + i.
  - The Gaussian experiments use `SeedSequence(25, spawn_key)`; see `repro/common.py`.
- **Loop:** request r of phase p, generation g uses seed 25,600,000 + 10·(1000 p + r) + g.
- **Evaluation:** target samples reuse SD set A (seed 25,000,000 + i), so samples are paired across checkpoints. Held-out scenes use seed 25,750,000 + 100 j + i; leakage prompts use 25,700,000 + 100 j + i.
- **Saved configuration:** every phase writes its full configuration to `runs/<run>/phase*/config.json`, and every LoRA round writes its configuration to `lora/ck*/train.json`.
- **Settings in code:** the preference profile, prompts, model ids and thresholds are in `prefloop/config.py`. The quality-gate thresholds are in `prefloop/judge.py`.

## Results in this repository

`runs/` holds the small files behind every number in the report:
- `runs/repro/gauss_results.json` and `runs/repro/sd_results.json`: Figure 1 and the reproduction numbers.
- `runs/main_1221/eval/report.txt` (and `.json`): Table 1.
- `runs/main_1221/phase*/log.jsonl`: one record per request, with stages, judge verdicts, tools and timings. These give the stage labels.
- `runs/main_1221/buffer/`: the 112 accepted training pairs (`buffer.jsonl` with prompt, phase and stage, plus the images).
- `runs/main_1221/lora/ck{1..4}/`: LoRA weights (diffusers format) and training logs.

Apart from the buffer, no images are committed. To regenerate the evaluation of the released checkpoints without rerunning the loop, run `bash run_repro.sh sd` (SD reference sets) and then `bash run_eval.sh runs/main_1221`.

LoRA training on GPU is not bitwise deterministic, so a full rerun of the loop gives close but not identical numbers. The reproduction numbers are deterministic. The Gaussian results rerun byte-identically.

## Layout

```
run_repro.sh, run_all_main.sh        entry points (see the table above)
run.sh, run_main.sh, run_eval.sh     single steps
repro/          Lecture 19 reproductions (fig_gauss.py: Gaussian Fig. 1 and Fig. 3; fig1_sd.py: SD 1.5 Fig. 1)
prefloop/       the loop
  config.py       preference profile, prompts, model ids
  judge.py        VLM judge (colour/ribbon question, 3-view ratio grounding, quality questions)
  perception.py   Grounding DINO + SAM masks
  agent.py        VLM planner (tool and target per failing attribute)
  tools.py        hue (Lab recolour), inpaint (SD 1.5 inpainting), drag (LightningDrag client)
  staged_loop.py  one request: edit rounds K=2, prompt rewrite + regenerations N=2, quality gate, stage label
  adapt_loop.py   one phase: requests until 32 accepted pairs, replay buffer
  lora_train.py   LoRA round on the new pairs (r 8, lr 1e-4, 10 steps per pair)
  eval_ckpt.py    checkpoint evaluation (judge, DINOv2 P/R by region, SSCD copy test, held-out, leakage)
editors/ld_server.py   LightningDrag server, run in its own environment
report/         paper sources (main.tex, refs.bib) and figure scripts; needs neurips_2026.sty to compile
env/            pip freeze of both environments
```

## Use of generative AI

Claude Code (Anthropic) was used to write and debug the code and scripts in this repository, to run the experiments and to draft parts of the report.
