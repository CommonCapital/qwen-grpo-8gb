# qwen-grpo-8gb

A personal research project: reinforcement-learning fine-tuning (GRPO + LoRA) of
Qwen3-4B on Countdown arithmetic puzzles, on a single GPU capped at 8 GB (nvidia-smi,
CUDA context included). The 4B model does not fit in 8 GB for training, so I wrote my own
layer-to-layer (L2L) streaming engine: the base weights stay frozen in CPU memory and are
streamed to the GPU one layer at a time; only a 33M-parameter LoRA adapter (<1% of the
model) is trained.

<p align="center"><img src="docs/img/engine.svg" alt="Layer-to-layer streaming: frozen Qwen3-4B weights in CPU RAM, one layer at a time copied to an 8 GB GPU that holds only the LoRA adapter, activations and KV cache" width="720"></p>

**Result: an honest negative.** The adapter beats the base model (+5.6 points on 500
held-out puzzles), but a shuffled-reward control beats it too, and most of the gain is
answers finishing inside the token limit rather than better arithmetic. So my verdict is
**DON'T SHIP** (`report/report.pdf`). The engine, the memory cap, exact resume and the two
independent checkers are verified.

<p align="center"><img src="docs/img/accuracy.svg" alt="Held-out accuracy on 500 puzzles: base 19.2%, trained 24.8%, shuffled-reward control 28.8%" width="720"></p>

<p align="center"><img src="docs/img/reward.svg" alt="Training reward over 40 GRPO steps: the trained run and the shuffled-reward control track each other closely" width="720"></p>

Figures are built from the saved results by `uv run python scripts/make_figures.py`.

## Deliverables
| What | Where |
|---|---|
| Report (3 pages) | `report/report.pdf` (source `report/report.md`; build: `uv run --with markdown python report/build_pdf.py`) |
| Verification script + output | `uv run python scripts/final_analysis.py` → `results/final/verdict.json`, `results/final/*.json` |
| L2L equivalence test | `tests/test_l2l.py`, `src/grpo8gb/equivalence.py`, `scripts/gpu/cuda_equivalence.py`; logs `results/logs/equivalence_*.json`, `results/kaggle/*/logs/cuda_equivalence_*.json` |
| Raw logs, incl. per-second nvidia-smi and host RAM for every GPU session | `results/kaggle/{pilot1,pilot2,dryrun1,dryrun2,main,control,dflash}/logs/` |
| Pre-registered predictions and rules (git-timestamped) | `predictions/PREDICTIONS.md` |
| Experiment log (every failure kept) | `results/RESULTS_LOG.md` (E00–E20) |
| **Trained model** (main LoRA adapter, PEFT format, fp16) | `model/countdown-lora-main/` (how to load it, and the fp16 check: ΔW changes by 0.03%) |
| **Example answers**, base vs main vs control | `results/EXAMPLES.md` (picked by a fixed rule; all 500 answers per model in `results/kaggle/*/eval/`) |
| Training logs per step (reward, loss, KL, timing, every sampled answer) | `results/kaggle/{main,control}/runs/*/metrics.jsonl`, `samples.jsonl` |
| Kaggle notebooks (self-contained, code + data embedded) | `kaggle/*.ipynb`, built by `kaggle/build_notebook.py` (`GRPO_STAGE=...`) |

## Layout
- `src/grpo8gb/countdown.py`: puzzle generator (solvable by construction, difficulty knob)
- `src/grpo8gb/reward.py`: whitelist `ast` checker, exact Fractions, four sub-checks
- `src/grpo8gb/prompts.py`: Qwen3 chat template, thinking off
- `src/grpo8gb/data_stream.py`: on-disk prompt stream with exact resume
- `scripts/make_data.py`: builds and checks all splits in `data/`
- `scripts/resume_test.py`: kill -9 resume test (H19)
- `predictions/PREDICTIONS.md`: pre-registered predictions and decision rules
- `results/RESULTS_LOG.md`: one entry per experiment
- `src/grpo8gb/l2l.py`, `weights.py`, `lora.py`, `qwen3_math.py`: the L2L engine
- `scripts/train_grpo.py`, `sample_eval.py`, `kl_eval.py`, `gsm8k_eval.py`, `merge.py`, `merge_check.py`, `compare.py`, `independent_check.py`, `final_analysis.py`
- `report/`: final report (`report.md` → `report.pdf`)
- `src/grpo8gb/dflash.py`, `scripts/gpu/dflash_bench.py`, `scripts/gpu/speed_ab.py`: DFlash and the speed A/B tests

## Commands
```bash
uv sync
uv run python scripts/make_data.py
uv run pytest -q
uv run python scripts/resume_test.py 10
```
# qwen-grpo-8gb
