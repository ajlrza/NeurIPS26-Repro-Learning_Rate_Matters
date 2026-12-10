# NeurIPS 2026 × Hugging Face · Reproduction hackathon

**Reproduction of the learning-rate claim of
[*Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning*](https://arxiv.org/abs/2602.04998)
(Lee, Ko, Chen, Yeh · NeurIPS 2026), Table 7.**

## The claim under test

> On Qwen3-0.6B math fine-tuning (r=128, batch=64), once the learning rate is
> tuned per method, vanilla LoRA (49.60 ± 0.18 at 2e-4) and PiSSA, DoRA,
> Init[AB] and MiLoRA peak within 0.43 points of each other.

Reproduction task: fine-tune rank-128, batch-64 sweeps on Qwen3-0.6B-Base,
run three seeds per configuration, average GSM8K/MATH accuracies, and compare
each method at its own best learning rate.

## Status: IN PROGRESS 🚧 (~45%)

| Stage | Status |
|---|---|
| Paper + reference code audit | Done — [lr-matters-lora](https://github.com/yuang-lee/lr-matters-lora) init/data/eval flow mapped |
| Training script | ~45% — modularized (`train.py` / `lora.py` / `main.py` / `utils.py`); 1 epoch, batch 4×16 (=64), cosine scheduler, warmup 0.03, weight decay 0 wired. Pending: learning-rate wiring, tokenization target, per-method init calls |
| Data | Train slice (`fxmeng/pissa-dataset`, `metamath`, 100K) + PROMPT formatting in place; test split for eval not loaded yet |
| Sweep (scope TBD: 15 / ~50 / 195 runs) | Loop scaffolded; not started |
| GSM8K/MATH evaluation | Not started |
| Verdict vs the 0.43-point claim | Not started |

## Code

| file | what it is |
|---|---|
| `main.py` | sweep pipeline — data loading, PROMPT formatting, LR × method loop |
| `train.py` | `Trainer` wrapper — epochs, batch/accum, scheduler, AdamW settings |
| `lora.py` | `LoraConfig` builder — r=128, alpha=128, dropout 0, 7 target modules |
| `utils.py` | results logger (scaffold) |
| `style.css` | page stylesheet |

## Reproduction plan

- Base model: `Qwen/Qwen3-0.6B-Base`, r=128, alpha=128, dropout 0, all seven
  attention+MLP projections, global batch 64 (= 4 per device × 16 accum),
  seq len 512, 1 epoch on the 100K-sample MetaMath slice, cosine LR,
  warmup ratio 0.03, bf16.
- Methods: LoRA (`init_lora_weights=True`), DoRA (`use_dora=True`), PiSSA
  (`pissa_niter_16` init), MiLoRA and Init[AB] via the reference repo's
  `utils/init_*.py` residual inits.
- Data: `fxmeng/pissa-dataset`, `metamath` folder — train (100K slice) for
  fine-tuning, test split scored per `type` into GSM8K and MATH accuracies.

## Links

- Paper: <https://arxiv.org/abs/2602.04998>
- Reference code: <https://github.com/yuang-lee/lr-matters-lora>
- Contest: <https://huggingface.co/Neurips-2026-MLIntern-Repro>

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Reproduce%20the%20Table%207%20claim%20of%20arXiv%202602.04998%20on%20Qwen3-0.6B" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Reproduce the claim ›</a><a href="https://hf.co/chat?mode=ml-intern&prompt=Review%20my%20reproduction%20code%20for%20arXiv%202602.04998%20against%20the%20checklist" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Review my repro code ›</a></div>
