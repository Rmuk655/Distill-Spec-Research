# DistillSpec: Distilling Draft Models for Speculative Decoding

A research pipeline for training small *draft* models so that a large *target* model accepts more of their tokens during speculative decoding, measured as **block efficiency** (generated tokens per target-model call). It studies which distillation objective works best, using Qwen3-0.6B / Qwen3-8B and Qwen3-1.7B / Qwen3-32B pairs. Every run used one GPU; all evaluations and timings below ran on one NVIDIA A100-SXM4-80GB.

## Research question and setup

- **Question:** which distillation objective makes a small draft model's tokens most acceptable to a fixed large target, and do verifier-side techniques add to a better-trained draft?
- **Hypothesis tested:** objectives that see the draft *tree* (tree losses, prefix overlap, acceptance-rate losses) or more teacher samples (multi-rollout distillation) raise block efficiency over token-level flat distillation.
- **Setup:** Qwen3-0.6B draft / Qwen3-8B target and Qwen3-1.7B draft / Qwen3-32B target; training on MATH hard levels (`math_hard`), checkpoint selection on `math_val`, held-out evaluation on `math_eval`, GSM8K and OlympiadBench (evaluation only, never trained on).
- **Baselines:** the untrained draft and flat Jensen-Shannon divergence (JSD) distillation.
- **Metrics:** block efficiency (generated tokens per target call), tokens per second with per-stage timers (draft, target, verify), pass@k, and GPU telemetry per result row.
- **Provenance:** every number in this README is measured by this repository's own `eval.py` runs; each table names the CSV it comes from.

```mermaid
flowchart LR
    D[data_io: MATH, GSM8K, OlympiadBench] --> T[train.py: draft vs frozen target<br/>flat, tree and multi-rollout losses]
    T --> C[(checkpoints, W&B logs)]
    C --> E[eval.py: speculative-decoding loop<br/>draft tree, then target verify]
    V[verifiers/: traversal, SpecInfer, SpecTr and others<br/>plus delayed branching DDTE] --> E
    E --> R[results/*.csv: block efficiency, tok/s,<br/>stage timers, GPU telemetry]
    R --> N[notes/ and project_report.md]
```

Quick start (CUDA GPU with bf16; details in [Setup](#setup-a100-one-time)):

```bash
bash setup.sh && source venv/bin/activate
PYTHONPATH=verifiers python -m pytest tests
python train.py --loss jsd_flat_enrich --K 3 --steps 8000 --train_dataset math_hard --val_dataset math_val --output checkpoints/jsd_flat_enrich_K3_mathhard_s123
python eval.py --checkpoint checkpoints/jsd_flat_enrich_K3_mathhard_s123/ckpt_best --modes traversal --K 4 --L 8 --n 100 --dataset math_eval --device cuda:0
```

## What I built

- **Training infrastructure:** `train.py` trains a draft against a frozen target with flat or tree losses, with checkpointing and resume (`checkpointing.py`) and Weights & Biases logging.
- **Evaluation harness:** `eval.py` measures block efficiency and tokens per second under nine verifiers, times the draft, target and verify stages separately, and writes GPU telemetry (memory, SM use, PCIe) into every result row.
- **New objectives:** tree losses, prefix-overlap, depth-weighted and acceptance-rate (LK-alpha) losses, and multi-rollout distillation (`jsd_flat_enrich`) in `losses/`; delayed tree branching (DDTE) extended to trained drafts (`delayed_draft.py`).
- **Analysis:** run-to-run noise estimates, pass@k next to block efficiency, and one research note per experiment family in `notes/`.

## Findings in short

Write-up: [Engineering an LLM inference research platform for speculative decoding](https://medium.com/p/405d2f0bf53f) (Medium, Aug 2026).

- **Scale:** 500+ tracked experiments (about 250 training runs), 71 trained checkpoints and 4,000+ measurements, run as independent single-GPU jobs in parallel across several GPUs (T4s, then 40 GB and 80 GB A100s), built with PyTorch, HuggingFace and vLLM. No model was split across GPUs.
- **Flat JSD sets the training-side ceiling.** Flat Jensen-Shannon divergence (JSD) distillation is the reference. Tree-structured losses, prefix-overlap objectives, depth-weighting, REINFORCE-style rewards and acceptance-rate (LK-alpha) losses land at the same level (about 5.9 to 6.1 traversal block efficiency at K=3 for 0.6B/8B); the log-space tree losses and the loss targeting the deployment verifier directly score below it.
- **Multi-rollout distillation beat JSD.** Training on several stochastic teacher continuations instead of one (`jsd_flat_enrich`) was the one training-side change that won on 0.6B/8B, and the gain held on OlympiadBench, which was never trained on. At the larger 1.7B/32B gap (single seed) it gave 5.67 vs 5.59 block efficiency over flat JSD at K=4 without DDTE, while with DDTE flat JSD scored higher (6.37 vs 6.27). In a sweep of 3 to 6 rollouts per prompt, 4 gave the best mean block efficiency (verifier K=2 to 4) and 6 scored lower; the tables below report the 3- and 6-rollout checkpoints.
- **Verification-side gain transfers to trained drafts.** Delayed tree branching (DDTE, a verifier technique that had only been evaluated on untrained drafts) improved block efficiency on nearly all trained checkpoints, from a couple of percent to over 20%, and stacking it with multi-rollout distillation gave the best single result.
- **Two metrics, different stories.** pass@k showed checkpoints that improved pass@1 while regressing at pass@64; block efficiency alone hides that.
- **Noise matters.** After estimating run-to-run noise from near-duplicate configurations, most settings showed no significant signal. FlashAttention vs SDPA rounding alone moved block efficiency by about 0.2, so one backend is pinned throughout.

The full experiment map, verdict per family and links to the research notes are in [`project_report.md`](project_report.md). Raw per-checkpoint results are under `results/`.

## Headline results

Block efficiency (BE, generated tokens per target-model call; higher is better), traversal verifier, `math_eval`, single seed; source: [`notes/ddte_research_note.md`](notes/ddte_research_note.md).

| Model pair | Setting | Block efficiency |
|---|---|---|
| Qwen3-0.6B / Qwen3-8B | Flat JSD distillation (baseline) | 5.83 |
| Qwen3-0.6B / Qwen3-8B | Flat JSD + delayed branching (DDTE) | 6.12 |
| Qwen3-0.6B / Qwen3-8B | Multi-rollout distillation (`jsd_flat_enrich`, 6 rollouts) | 5.99 |
| Qwen3-0.6B / Qwen3-8B | Multi-rollout (6 rollouts) + DDTE | **6.37** (+9% over the baseline) |
| Qwen3-0.6B / Qwen3-8B | Flat JSD vs multi-rollout (K=3 rollouts) + DDTE (`traversal_dL5`), verifier K=4 | 5.66 to **6.42** BE (+13%) and 14.6 to 16.8 tok/s (+15%); rows in `results/jsd_enrich_ddte_results.csv` |
| Qwen3-1.7B / Qwen3-32B | Well-trained drafts + DDTE, K=3 / K=4 | 6.19 to 6.33 / 6.20 to **6.37** |

DDTE lifts block efficiency on nearly every trained checkpoint, by up to +0.79 BE at K=4 on the 1.7B/32B pair. Per-family tables are in [`notes/`](notes/) and the raw rows in [`results/`](results/).

![Base traversal vs best delayed branching per checkpoint, K=4, math_eval](notes/ddte_block_efficiency_3d.png)

## Throughput

Tokens per second for the 0.6B/8B headline settings, traversal verifier, `math_eval`, 100 prompts, seed 123, tree depth L=8. DDTE here is the fixed `dL5` setting. Speedup is against flat JSD at the same verifier K. Rows: `results/jsd_enrich_ddte_results.csv` (checkpoints `jsd_mathhard_s123` and `jsd_flat_enrich_K3_mathhard_s123`, modes `traversal` and `traversal_dL5`).

| Setting | K=3 BE | K=3 tok/s | K=3 speedup | K=4 BE | K=4 tok/s | K=4 speedup |
|---|---|---|---|---|---|---|
| Flat JSD (baseline) | 5.89 | 15.20 | 1.00x | 5.66 | 14.62 | 1.00x |
| Flat JSD + DDTE | 5.84 | 15.24 | 1.00x | 6.11 | 15.90 | 1.09x |
| Multi-rollout (`jsd_flat_enrich`, 3 rollouts) | 6.22 | 17.41 | 1.15x | 5.89 | 15.82 | 1.08x |
| Multi-rollout + DDTE | 6.12 | 15.05 | 0.99x | **6.42** | **16.83** | **1.15x** |

The first four headline rows and the 1.7B/32B rows come from the per-checkpoint sweep in [`results/per_checkpoint_sweeps_2026-07/`](results/per_checkpoint_sweeps_2026-07/). Same settings, all at verifier K=4; speedup is against flat JSD of the same pair. DDTE uses the delay that gave the headline BE.

| Model pair | Setting | DDTE mode | BE | tok/s | Speedup | File |
|---|---|---|---|---|---|---|
| Qwen3-0.6B / Qwen3-8B | Flat JSD (baseline) | none | 5.83 | 14.39 | 1.00x | `jsd_mathhard_s123.csv` |
| Qwen3-0.6B / Qwen3-8B | Flat JSD + DDTE | `dL4` | 6.12 | 13.17 | 0.91x | `jsd_mathhard_s123.csv` |
| Qwen3-0.6B / Qwen3-8B | Multi-rollout (6 rollouts) | none | 5.99 | 16.96 | 1.18x | `jsd_flat_enrich_K6_math_hard_s123.csv` |
| Qwen3-0.6B / Qwen3-8B | Multi-rollout (6 rollouts) + DDTE | `dL4` | 6.37 | 15.06 | 1.05x | `jsd_flat_enrich_K6_math_hard_s123.csv` |
| Qwen3-1.7B / Qwen3-32B | Flat JSD (baseline) | none | 5.59 | 12.59 | 1.00x | `jsd_math_hard_s123_Qwen32B-Qwen1.7B.csv` |
| Qwen3-1.7B / Qwen3-32B | Flat JSD + DDTE | `dL5` | **6.37** | **14.49** | **1.15x** | `jsd_math_hard_s123_Qwen32B-Qwen1.7B.csv` |
| Qwen3-1.7B / Qwen3-32B | Multi-rollout (3 rollouts) | none | 5.67 | 13.59 | 1.08x | `enrich_K3_math_hard_s123_Qwen32B-Qwen1.7B.csv` |
| Qwen3-1.7B / Qwen3-32B | Multi-rollout (3 rollouts) + DDTE | `dL4` | 6.27 | 13.36 | 1.06x | `enrich_K3_math_hard_s123_Qwen32B-Qwen1.7B.csv` |
| Qwen3-1.7B / Qwen3-32B | Target alone, plain decoding (from target time per call) | n/a | 1 | at least 10.97 to 12.49 | DDTE `dL5`: up to 1.20x | `jsd_math_hard_s123_Qwen32B-Qwen1.7B.csv` |

The plain-decoding row uses the target's own measured time per forward pass in the same runs (`time_target_s` / `target_calls`: 80.1 to 91.2 ms on the K=4 `math_eval` flat JSD, `dL4` and `dL5` rows of that file). Each of those passes verifies a whole draft tree, so a one-token plain decoding step is no slower: 1.20x (14.49 vs 12.08 tok/s on the same row) is an upper bound on the speedup of DDTE `dL5` over plain decoding of the 32B target with this loop.

All rows ran on an NVIDIA A100-SXM4-80GB. Compare tok/s within one file first: the 0.6B/8B flat JSD file logs the `sdpa+flash_attention_2` backend while the other rows log `sdpa`, and the 0.6B/8B flat JSD run logged 67,961 MB peak device memory against 16,816 MiB allocated, so another job likely shared that GPU.

**How the tok/s was measured.** `eval.py` runs its own speculative-decoding loop (`main.py`, `delayed_draft.py`) in PyTorch over Hugging Face `transformers` models, in eager mode (no `torch.compile`, no CUDA graphs). vLLM is used only for pass@k generation, not for these timings. Settings: one prompt at a time (batch size 1), draft and target on the same single NVIDIA A100-SXM4-80GB, bf16, SDPA attention for the draft, sampling temperature 1.0, `max_new_tokens` 128 (131 generated tokens per prompt on average), 3 warm-up prompts before the timed loop. The repo pins `torch==2.12.0` and `transformers==5.12.1` in `requirements.txt`.

**Why it is 12 to 17 tok/s.** The per-stage timers in the same CSV rows show where the time goes. For 0.6B/8B flat JSD at K=4 (`results/jsd_enrich_ddte_results.csv`), the draft took 729 s of the 899 s run (81%), the target 120 s (13%) and verification 7 s. For 1.7B/32B flat JSD at K=4, the draft took 761 s of 1,043 s (73%) and the target 214 s (21%). The draft builds the tree with many small sequential forward passes at batch size 1, and average GPU SM use was only 25 to 28% across the eight runs in the first table (35 to 38% on the four 1.7B/32B rows of the second table). So these numbers reflect an unoptimized research loop. The relative gains between settings are the result; the absolute tok/s is not a serving benchmark.

## Memory

Parameter counts are computed exactly from the official Qwen3 `config.json` values (hidden size, intermediate size, layers, heads, vocabulary 151,936, tied embeddings for 0.6B and 1.7B). KV-cache bytes per token = 2 x layers x KV heads x head dim x 2 bytes (bf16); all four models use 8 KV heads with head dim 128. These are computed, not measured.

| Model | Role | Layers | Parameters | bf16 weights | KV cache per token | KV cache, 1,000 tokens |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | draft | 28 | 596,049,920 | 1.11 GiB | 112 KiB | 109 MiB |
| Qwen3-1.7B | draft | 28 | 1,720,574,976 | 3.20 GiB | 112 KiB | 109 MiB |
| Qwen3-8B | target | 36 | 8,190,735,360 | 15.26 GiB | 144 KiB | 141 MiB |
| Qwen3-32B | target | 64 | 32,762,123,264 | 61.02 GiB | 256 KiB | 250 MiB |

Measured check: after loading the 0.6B/8B pair, PyTorch reported 16,770.9 MiB allocated (`torch_vram_alloc_mb` in `results/jsd_enrich_ddte_results.csv`), against 16,759.5 MiB computed for the two models' weights. Peak device memory during these evals was 19,119 to 19,367 MB (`gpu_vram_peak_mb`). For the 1.7B/32B pair, PyTorch reported 65,778.7 to 65,853.2 MiB allocated on one A100-SXM4-80GB, against 65,770.5 MiB (64.2 GiB) computed for the weights, and peak device memory was 68,159 to 68,333 MB (the four 1.7B/32B rows of the second throughput table).

## Scope

This project measures draft distillation and tree verification: block efficiency and tok/s between settings, all at batch size 1 in the same loop. Serving-level behaviour is out of scope: no batch-size sweep was run, and the plain-decoding figure above is a bound derived from measured target time per call, not a separately timed run. Speculative decoding gains usually shrink as batch size grows, because the target becomes compute-bound.

## Future directions

- **Draft-side speed:** the draft takes 73 to 81% of run time at 25 to 38% SM use (see Throughput), so batching the tree's sibling forward passes, CUDA graphs or `torch.compile` for the draft are the first levers on absolute tok/s.
- **Batch-size sweep:** measure block efficiency and tok/s at batch sizes above 1 in the same loop.
- **More seeds at 1.7B/32B:** repeat the multi-rollout and DDTE settings with several seeds to put noise bands on the larger pair.

## Credits

Research guidance and the verifier implementations (`verifiers/`) are by Rahul, an ML researcher at Columbia University. The training infrastructure, experiment platform, evaluation pipeline, new distillation objectives, extensions of two of his techniques and the experimental analysis are by Krishnan R.

## What is in the code

| Path | Role |
|---|---|
| `train.py`, `eval.py`, `inference.py` | Train a draft, evaluate block efficiency, run speculative decoding on a prompt |
| `losses/` | Flat divergences (forward/reverse KL, JSD, L1, LK-alpha) and tree losses |
| `verifiers/` | Speculative-decoding verifiers used in evaluation |
| `data_io/` | Dataset download and loading (GSM8K, MATH, OlympiadBench and others) |
| `notes/` | One research note per experiment family, with tables and mechanism analysis |
| `results/` | Committed per-checkpoint evaluation CSVs |


## Setup (A100, one time)

Quick route on Ubuntu/WSL (needs sudo for apt; a CUDA GPU is needed to train or evaluate): `bash setup.sh` installs system packages, creates `./venv`, installs `requirements.txt` and downloads the GSM8K train split plus the evaluation datasets (`bash setup.sh --no-data` skips the download). Then `source venv/bin/activate`. Model weights come from Hugging Face on first use. Quick check: `PYTHONPATH=verifiers python -m pytest tests`. The manual steps below do the same.

```bash
# 1. clone and step in
git clone https://github.com/Rmuk655/Distill-Spec-Research.git
cd Distill-Spec-Research

# 2. virtualenv + dependencies
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 3. download all 5 evaluation datasets + GSM8K train split
#    --n 1000 gives 1000 held-out eval prompts (default is 100)
python -m data_io.download --train --n 1000

# 3b. (optional) download MATH hard-level datasets for math probe training
#     Fetches EleutherAI/hendrycks_math (7 subjects, ~6532 level-4+5 problems total):
#       math_val.jsonl   —  200 problems  (during-training checkpoint selection)
#       math_eval.jsonl  — 1000 problems  (held-out final eval, same role as gsm8k_eval)
#       math_hard.jsonl  — remainder ~5332 problems  (training)
python -m data_io.download --datasets math_hard,math_val,math_eval

# 3c. (optional) OlympiadBench — harder than math_hard, EVAL-ONLY (no val/train
#     split — never checkpoint-selected or trained on). NOT fetched by --train.
python -m data_io.download --datasets olympiad_eval

# 4. (optional) log in to Weights & Biases for training curves
wandb login
```

Runs on any CUDA GPU with bfloat16 support.


---

## Usage

Training, evaluation, sweep and analysis commands (every flag, grouped by experiment family) are in [`docs/USAGE.md`](docs/USAGE.md).

Quick check after setup: `PYTHONPATH=verifiers python -m pytest tests`.

## Citation

If you use this code or the findings, please cite it as in [`CITATION.cff`](CITATION.cff).
