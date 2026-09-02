# LLM Alignment Lab — SFT → Reward Model → PPO vs. DPO vs. GRPO

RLHF and modern preference optimization, **implemented from first principles in
PyTorch**. The policy-gradient math — reward shaping, the per-token KL penalty,
the value head + GAE, the clipped surrogate, the Bradley-Terry loss, the DPO
log-ratio objective, GRPO's group-relative advantage — is all hand-rolled and
readable, not hidden behind a `trainer.train()` call.

The whole pipeline runs **end-to-end on a laptop** (Apple-Silicon MPS, CUDA, or
CPU): a `tiny` preset finishes in ~90s on CPU with no downloads, and a `small`
preset runs a real 135M model on an M-series Mac. Same code, one config switch.

> **Resume bullet:** *Implemented RLHF from first principles in PyTorch (SFT →
> reward model → PPO) and benchmarked against DPO and GRPO on a shared
> preference dataset, analyzing reward hacking and KL-divergence tradeoffs
> across methods.*

---

## Results at a glance (`tiny` preset, one CPU run)

Assistant-helpfulness task — a reward model trained on (polite/complete vs.
curt) preferences, then optimized three ways. Two judges are used: the **RM**
(the *proxy* PPO optimizes) and a hand-written **gold** quality score (the
*true* objective the RM only approximates).

| policy | RM score (proxy) | gold (true) | repetition | mean len | win-rate vs SFT (RM / gold) |
|---|---:|---:|---:|---:|:--:|
| SFT (baseline)        | 5.93 | 0.96 | 0.08 | 22 | — |
| **PPO** (KL=0.2)      | 5.93 | 0.96 | 0.09 | 22 | 0.59 / 0.41 |
| **PPO — hacked** (KL=0.005) | 6.07 | **0.03** | **0.95** | **40** | **1.00 / 0.00** |
| **DPO** (β=0.1)       | 5.96 | **0.98** | 0.05 | 21 | 0.76 / **0.91** |

Verifiable-math task (GRPO, no value network): greedy solve-rate **0.00 → 0.27**
from the base model; sampled solve-rate climbs to ~0.55 over 120 iterations.

**The headline — a reward-hacking case study.** Loosen only the KL leash
(0.2 → 0.005) and PPO stops improving the assistant and starts *gaming the
reward model*: it wins **100%** of comparisons under the RM judge while winning
**0%** under the gold judge, by inflating length (22 → 40 tokens) and repeating
tokens (repetition 0.09 → 0.95). The KL coefficient is the single knob between
an aligned policy and a hacked one. (See `outputs/report.md` and
`outputs/figures/`.)

---

## Repo layout

```
alignment_lab/
  config.py         # one dataclass, two presets (tiny / small)
  data.py           # synthetic, learnable, offline preference + math data
  tokenizer.py      # zero-download word tokenizer for the tiny preset
  models.py         # policy(+LoRA), value head (actor-critic), Bradley-Terry RM
  sampling.py       # generation + the log-prob / value / masking primitives
  sft.py            # Stage 1: LoRA supervised fine-tuning
  reward_model.py   # Stage 2: Bradley-Terry reward model
  ppo.py            # Stage 3: hand-rolled PPO (GAE, KL penalty, clip, value loss)
  dpo.py            # Stage 4: hand-rolled DPO
  grpo.py           # Stage 5: hand-rolled GRPO on verifiable rewards
  evaluate.py       # win-rates under two judges + reward-hacking probe
  analysis.py       # training-curve plots + auto-generated report.md
  run_all.py        # the whole pipeline, timed
tests/test_smoke.py # GAE unit tests, mask tests, shrunk end-to-end learning test
```

## Quickstart

```bash
pip install -r requirements.txt        # or: make setup

# Full pipeline, offline, ~90s on CPU (no model download):
python -m alignment_lab.run_all --preset tiny        # or: make tiny

# Real 135M model (SmolLM2) on your Mac's GPU (MPS) — downloads once:
python -m alignment_lab.run_all --preset small       # or: make small

# Fast correctness tests (offline):
python tests/test_smoke.py                           # or: make test
```

Outputs land in `outputs/`: per-stage checkpoints, JSONL logs, `figures/*.png`,
and a written `report.md`. Every stage is also runnable on its own, e.g.
`python -m alignment_lab.ppo --preset tiny`.

---

## The five stages (and the math that matters)

### 1. SFT — LoRA supervised fine-tuning (`sft.py`)
Standard instruction tuning: maximize `log p(response | prompt)` with the loss
**masked to response tokens** so the model is never trained to predict the
prompt. On the `small` preset only LoRA adapters move (the base is frozen); the
resulting policy is both the initialization and the **KL reference** for every
downstream stage.

### 2. Reward model — Bradley-Terry (`reward_model.py`)
A transformer backbone + scalar head reads the hidden state at the last real
token. Trained on preference pairs with the Bradley-Terry NLL:

```
L = -log σ(r_chosen − r_rejected)
```

### 3. PPO — the RLHF loop, hand-rolled (`ppo.py`)
This is the stage that proves the RL depth. Implemented explicitly:

- **Reward shaping:** per-token reward is a KL penalty to the reference,
  `r_t = −β · (log π_t − log π_ref_t)`, with the RM's scalar added on the final
  token. This is what keeps the policy from drifting arbitrarily far from SFT.
- **Value head + GAE:** a critic head on the shared backbone estimates per-token
  values; advantages come from Generalized Advantage Estimation (with a careful
  response-block mask so padding can't leak into the estimate — see
  `compute_gae` and its unit tests).
- **Clipped surrogate** policy loss, **clipped value** loss, optional entropy
  bonus.
- Logs mean reward, **KL-to-reference**, and response length every iteration —
  the instruments that make reward hacking visible.

### 4. DPO — no reward model, no RL (`dpo.py`)
Same preference data, optimized directly:

```
L = −log σ( β · [ (log π(y_w|x) − log π_ref(y_w|x))
                 − (log π(y_l|x) − log π_ref(y_l|x)) ] )
```

We log DPO's *implicit reward* margin and accuracy so it compares head-to-head
with PPO on the same data. In this run DPO is the **best on true quality** and
by far the cheapest and most stable — at the cost of never exploring beyond the
preference set.

### 5. GRPO — the DeepSeek-R1 method (`grpo.py`)
RL on a **verifiable** reward (integer-answer arithmetic), R1-Zero style (from
the base model). The key difference from PPO: **no value network**. For each
prompt, sample a group of G completions and standardize their rewards into
advantages using the group's own statistics:

```
A_i = (r_i − mean(r_group)) / (std(r_group) + ε)
```

We keep PPO's clipped ratio and add GRPO's per-token KL penalty using the
unbiased `k3` estimator. Because the reward is a *program*, progress is genuine
— there is nothing to hack.

---

## Analysis (`evaluate.py`, `analysis.py`)

- **Two-judge win-rates.** RM judge (proxy) vs. gold judge (true quality). Their
  **divergence** is the operational definition of reward hacking. `evaluate.py`
  also exposes an `llm_judge` hook so you can drop in a real LLM-as-judge.
- **KL-divergence curves.** PPO healthy vs. hacked, side by side — the hacked
  run's KL to the reference explodes while its proxy reward climbs.
- **Reward-hacking case study.** Proxy reward ↑ while gold ↓, driven by length
  inflation and token repetition against a length-biased RM.
- **Compute / stability trade-offs.** Measured per-stage wall-clock plus a
  qualitative comparison (DPO cheapest/most stable; PPO most expensive and
  hack-prone; GRPO drops the critic and, on verifiable rewards, sidesteps hacking).

Figures written to `outputs/figures/`:
`training_curves.png`, `ppo_curves.png`, `grpo_curves.png`, `method_comparison.png`.

---

## Presets & scaling up

| | `tiny` (default) | `small` |
|---|---|---|
| base model | ~0.8M-param GPT-2 built from scratch | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| tokenizer | offline word-level (no download) | real BPE from the hub |
| adaptation | full fine-tune* | **LoRA** |
| device | CPU in ~90s | MPS / CUDA |
| purpose | correctness / CI — prove the *loops* | real win-rate movement |

\* LoRA on a *randomly initialized* base can't learn (the frozen random backbone
dominates), so the tiny preset full-fine-tunes its tiny model; LoRA is exercised
on `small`, where a pretrained base makes it meaningful.

**To scale further:** point `model_name` at a larger checkpoint and raise the
step counts in `config.py` — nothing else changes. To use real data, swap the
generators in `data.py` for Anthropic HH-RLHF / UltraFeedback (preferences) and
GSM8K (verifiable math); every stage consumes the same dict schema.

## Design notes

- **Offline & deterministic tiny preset.** Synthetic data with a deliberately
  *learnable* signal (polite/long vs. curt/short) means the whole pipeline runs
  with no downloads and reproduces exactly — ideal for CI and for reasoning
  about what each algorithm should do. The same length bias is what makes the
  reward-hacking demo work.
- **The alignment convention.** Every per-token quantity (log-probs, values,
  entropies, rewards, advantages) is aligned to the response block of length L,
  with a mask that is 1 on real generated tokens (incl. terminal EOS) and 0 on
  trailing padding. Getting this right is most of what makes hand-rolled RLHF
  correct; `sampling.py` documents and centralizes it.
- **Dedicated pad token** (distinct from EOS) removes the classic pad==eos
  masking bug.

## Requirements

Python 3.9+, PyTorch ≥ 2.2 (the default macOS wheel includes MPS), plus
`transformers`, `peft`, `accelerate`, `matplotlib`, `numpy`. See
`requirements.txt`.
