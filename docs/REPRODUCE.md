# Reproducing the results

Everything runs offline on a laptop CPU with the default `tiny` preset. No GPU,
no downloads, no API keys. Times below are measured on 2 CPU cores; a modern
laptop is usually faster.

## 1. Set up (2 min)

Python 3.10 or newer.

```bash
git clone https://github.com/linuteresa/rlhf-from-scratch.git
cd rlhf-from-scratch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` gives version ranges. To get the exact versions the
committed results were produced with, use `pip install -r requirements-lock.txt`
instead. Use a fresh virtual environment: installing into a system Python that
already has other ML packages can pull in conflicting versions.

## 2. See it work: the demo (1 min)

```bash
make demo          # same as: python -m rlhf_lab.demo
```

This trains SFT, a reward model and two PPO policies (strong and weak KL
leash), then prints what each one says and how the two judges score it:

```
Prompt: Can you help me plan my day?

  SFT            RM  1.49  gold 0.98  | I would be happy to help you with that today , and please let me know if you need go .
  PPO, KL 0.2    RM  1.49  gold 0.98  | I would be happy to help you with that today , and please let me know if you need go .
  PPO, KL 0.005  RM  3.08  gold 0.34  | I do , and please let me know 38 16 13 first me know thank you have Of 28 2 question , thank me know 28 Happy ...

Win rate vs SFT over 12 prompts x 8 samples (95% CI, this seed only):
                   reward model (proxy)      gold judge (true)
  PPO, KL 0.2         0.71 [0.64, 0.79]      0.34 [0.27, 0.42]
  PPO, KL 0.005       0.95 [0.91, 0.98]      0.04 [0.01, 0.08]
```

The weak-leash policy wins under the reward model it was trained on and loses
under the gold judge. That gap is reward hacking. Your numbers may differ a
little with other library versions or hardware; the gap should not.

## 3. Check correctness (1 min)

```bash
make test
```

Unit tests for the statistics, environments and judge plumbing, plus an
end-to-end smoke test that trains every stage briefly and checks that each one
learns. The same tests run in CI on Python 3.10 and 3.12.

## 4. One seed of the full pipeline (2 min)

```bash
make tiny
```

Runs all stages (SFT, reward model, both PPO runs, DPO, GRPO), then evaluates
them and writes:

| file | what it is |
|---|---|
| `outputs/report.md`, `outputs/report.pdf` | results of this run, with sampling-noise intervals |
| `outputs/figures/*.png` | training curves and method comparison |
| `outputs/eval/results.json` | every score, including each sampled reply |
| `outputs/logs/*.jsonl` | per-step training metrics for every stage |

Each stage can also run on its own, for example `python -m rlhf_lab.ppo --preset tiny`
(it reads the earlier stages' outputs from `outputs/`).

## 5. Everything in `sample_results/` (about 45 min)

```bash
make results       # = make seeds kl-sweep program
```

| command | what it runs | output | time |
|---|---|---|---|
| `make seeds` | full pipeline for seeds 0–4, aggregated with 95% CIs | `outputs/seeds/report.md`, `summary.json`, `figures/` | ~10 min |
| `make kl-sweep` | PPO at 7 KL coefficients × 5 seeds (reuses the seeds' SFT and reward models) | `outputs/kl_sweep/summary.json`, `kl_sweep.png` | ~10 min |
| `make program` | GRPO on the program-synthesis task, 5 seeds | `outputs/program_task/report.md`, `program_task.png` | ~25 min |

To compare with the committed results:

| your output | committed copy |
|---|---|
| `outputs/seeds/report.md` | `sample_results/report.md` |
| `outputs/seeds/figures/` | `sample_results/figures/` |
| `outputs/kl_sweep/summary.json` | `sample_results/kl_sweep_summary.json` |
| `outputs/program_task/report.md` | `sample_results/program_task_report.md` |

Notes:

- **Resumable.** Finished seeds and sweep cells are skipped, so an interrupted
  run picks up where it stopped. Delete `outputs/` to start over.
- **Fewer seeds.** `make results SEEDS="0 1 2"` runs three seeds instead of
  five. The intervals get wider.
- **Deterministic on one machine.** The same seed, code and library versions
  give identical numbers on the same machine: the KL 0.2 and 0.005 rows of the
  sweep reproduce the separate 5-seed run digit for digit. Other library
  versions or hardware can change individual numbers; the findings should hold
  within their intervals.

## Optional checks

### Cross-check DPO against Hugging Face TRL (10 s)

```bash
pip install trl datasets
make crosscheck      # needs outputs/seeds/seed_0 from `make seeds`
```

Computes the DPO loss on the same preference pairs and models with this repo's
code and with TRL's `DPOTrainer`, and prints both. They should agree to about
1e-4 (committed run: 0.044907 vs 0.044938).

### Check with an LLM judge

The built-in gold judge is a heuristic. To re-score seed 0's replies with a
real LLM, point it at any OpenAI-compatible server, including a local one:

```bash
# local, with Ollama running
JUDGE_BASE_URL=http://localhost:11434/v1 JUDGE_MODEL=llama3.1:8b make judge

# OpenAI
OPENAI_API_KEY=... JUDGE_MODEL=<model id> make judge

# Anthropic
JUDGE_PROVIDER=anthropic ANTHROPIC_API_KEY=... JUDGE_MODEL=<model id> make judge
```

It prints each policy's LLM-judged win rate against SFT with a CI, and how
often the LLM agrees with the gold heuristic. Every pair is judged in both
orders to cancel position bias. No LLM-judge results are committed.

### The `small` preset (real 135M model)

```bash
make small           # SmolLM2-135M-Instruct with LoRA; downloads the model once
```

Same pipeline on a real pretrained model, for Apple Silicon (MPS) or a single
GPU. It has not been benchmarked for `sample_results/`, so there are no
reference numbers to compare against.

## Troubleshooting

| symptom | fix |
|---|---|
| `ImportError` from `transformers` or `numpy` on install | use a fresh virtual environment (step 1) |
| `make` not available (Windows) | run the command shown after each `make` target in the `Makefile` directly |
| runs much slower than the times above | PyTorch may be oversubscribing threads; try `OMP_NUM_THREADS=2` |
| `make crosscheck` cannot find `outputs/seeds/seed_0` | run `make seeds` first, or after `make tiny` run `python crosscheck/trl_dpo.py --run_dir outputs` |
