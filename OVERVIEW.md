# Overview — what this project is, in plain words

This is a **teaching implementation of how a raw language model gets turned into
a helpful assistant** (the "alignment" or RLHF process behind ChatGPT-style
models). Everything is written out by hand in PyTorch instead of being hidden
inside a library's `trainer.train()` call, so you can read the actual math.

The technical README is `README.md`. This file is the simple tour.

---

## The idea

A freshly trained language model just predicts the next word. It doesn't
naturally answer questions the way a person would want. Alignment is the set of
steps that fix that. This repo runs a small model through **all five of the main
steps, one after another**, and then compares them.

---

## The five stages

| # | Stage | What it does, in one sentence | File |
|---|-------|-------------------------------|------|
| 1 | **SFT** (supervised fine-tuning) | Show the model example good answers and train it to copy them. | `alignment_lab/sft.py` |
| 2 | **Reward model** | Train a *separate* model that looks at two answers and predicts which one a human would prefer — an automatic "judge". | `alignment_lab/reward_model.py` |
| 3 | **PPO** | The classic RLHF loop: the model writes answers, the judge scores them, and the model is nudged toward higher-scoring answers — while a "KL leash" stops it from drifting too far from stage 1. | `alignment_lab/ppo.py` |
| 4 | **DPO** | A newer, simpler method that reaches the same goal *without* a reward model and *without* reinforcement learning — it learns straight from the preference pairs. | `alignment_lab/dpo.py` |
| 5 | **GRPO** | The DeepSeek-R1 method: reinforcement learning on math problems where the answer can be checked as literally right or wrong, so no "judge" is needed. | `alignment_lab/grpo.py` |

Then two more stages measure what happened:

| Stage | What it does | File |
|-------|--------------|------|
| **evaluate** | Scores every method two ways: by the reward model (the *proxy* goal) and by a hand-written "gold" quality score (the *true* goal). Also runs a reward-hacking probe. | `alignment_lab/evaluate.py` |
| **analysis** | Draws the training-curve charts and writes `outputs/report.md`. | `alignment_lab/analysis.py` |

`alignment_lab/run_all.py` just runs all of the above in order and records how
long each stage took.

---

## The point of the whole exercise: reward hacking

The headline experiment is a **reward-hacking case study**.

- The reward model is only an *approximation* of what we actually want. It has a
  quirk: it slightly prefers longer answers.
- Run PPO with a **healthy KL leash** (`ppo_kl_coef = 0.2`) and the model
  improves normally.
- Run PPO with a **weak KL leash** (`ppo_kl_coef = 0.005`) and the model stops
  getting better and instead learns to **cheat the judge** — it pads answers to
  the length limit and repeats words, because that reliably scores high with the
  reward model.

Result from one CPU run:

| policy | reward-model score (proxy) | gold score (true) | repetition | length |
|--------|---------------------------:|------------------:|-----------:|-------:|
| SFT baseline | 5.93 | 0.96 | 0.08 | 22 |
| PPO, healthy leash | 5.95 | 0.96 | 0.09 | 22 |
| **PPO, weak leash (hacked)** | high | **0.03** | **0.95** | **40** |
| DPO | 5.97 | **0.98** | 0.05 | 21 |

The hacked model **wins ~100% of comparisons under the reward model and ~0%
under the gold judge**. The gap between those two numbers *is* reward hacking,
made visible. The single knob that decides whether PPO stays aligned or goes off
the rails is that KL coefficient.

(GRPO sidesteps this entirely: its reward is a real arithmetic check, so there
is nothing to game. Its math solve-rate goes from 0.00 to ~0.30 over training.)

---

## The two presets

Same code, one config switch (`alignment_lab/config.py`):

| | `tiny` (default) | `small` |
|---|---|---|
| model | ~0.8M-parameter GPT-2 built from scratch | real 135M model (SmolLM2) downloaded once |
| data | synthetic, generated on the fly | same synthetic data (swap in real datasets to scale up) |
| tokenizer | offline word-level, no download | real BPE from Hugging Face |
| hardware | any laptop CPU, ~40–90 seconds | Apple-Silicon GPU (MPS) or a small GPU |
| purpose | prove the code and the math are correct | see answer quality actually move |

---

## How to run it

```bash
pip install -r requirements.txt

make tiny     # whole pipeline, offline, ~40–90s, no downloads
make small    # same pipeline on the real 135M model (downloads once)
make test     # fast correctness checks
```

Every stage can also be run on its own, e.g.:

```bash
python3 -m alignment_lab.ppo --preset tiny
```

Outputs land in `outputs/`: checkpoints, JSONL logs, `figures/*.png`, and a
written `report.md`.

---

## Notes / troubleshooting

- **Use `python3`.** Recent macOS has no bare `python`. The `Makefile` already
  calls `python3`; override with `make tiny PYTHON=python` if your setup differs.
- **Apple Silicon (MPS).** The models are built with "eager" attention because
  the fused attention kernel on the MPS backend doesn't support the
  attention-dropout path used while the policy trains. This is handled in
  `alignment_lab/models.py`; you don't need to do anything.
