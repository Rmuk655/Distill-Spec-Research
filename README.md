# DistillSpec: Distilling Draft Models for Speculative Decoding

A research pipeline for training small *draft* models so that a large *target* model accepts more of their tokens during speculative decoding, measured as **block efficiency** (generated tokens per target-model call). It studies which distillation objective works best, using Qwen3-0.6B / Qwen3-8B and Qwen3-1.7B / Qwen3-32B pairs on a single A100.

## Findings in short

Write-up: [Engineering an LLM inference research platform for speculative decoding](https://medium.com/p/405d2f0bf53f) (Medium, Aug 2026).

- **Scale:** 500+ tracked experiments (about 250 training runs), 71 trained checkpoints and 4,000+ measurements, run on a multi-GPU platform built with PyTorch, HuggingFace and vLLM.
- **A strong baseline is hard to beat.** Flat Jensen-Shannon divergence (JSD) distillation is the reference. Tree-structured losses, prefix-overlap objectives, depth-weighting, REINFORCE-style rewards and acceptance-rate (LK-alpha) losses land at the same ceiling (about 5.9 to 6.1 traversal block efficiency at K=3 for 0.6B/8B), and some, such as the log-space tree losses and the loss targeting the deployment verifier directly, are actively worse.
- **Multi-rollout distillation beat JSD.** Training on several stochastic teacher continuations instead of one (`jsd_flat_enrich`, K=4 sweet spot) was the one training-side change that won on 0.6B/8B, and the gain held on OlympiadBench, which was never trained on. It did not replicate cleanly at the larger 1.7B/32B gap (single seed).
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
| Qwen3-0.6B / Qwen3-8B | Multi-rollout distillation (`jsd_flat_enrich`) | 5.99 |
| Qwen3-0.6B / Qwen3-8B | Multi-rollout + DDTE | **6.37** (+9% over the baseline) |
| Qwen3-0.6B / Qwen3-8B | Flat JSD vs multi-rollout (K=3 rollouts) + DDTE (`traversal_dL5`), verifier K=4 | 5.66 to **6.42** BE (+13%) and 14.6 to 16.8 tok/s (+15%); rows in `results/jsd_enrich_ddte_results.csv` |
| Qwen3-1.7B / Qwen3-32B | Well-trained drafts + DDTE, K=3 / K=4 | 6.19 to 6.33 / 6.20 to **6.37** |

DDTE lifts block efficiency on nearly every trained checkpoint, by up to +0.79 BE at K=4 on the 1.7B/32B pair. Per-family tables are in [`notes/`](notes/) and the raw rows in [`results/`](results/).

![Base traversal vs best delayed branching per checkpoint, K=4, math_eval](notes/ddte_block_efficiency_3d.png)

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
