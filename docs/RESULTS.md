# Results and analysis

What the experiments in this repo found, how confident each finding is, and
what went wrong along the way. Everything here comes from the files in
[`sample_results/`](../sample_results/); [REPRODUCE.md](REPRODUCE.md) shows how
to regenerate them.

## Summary

| finding | key number (5 seeds, 95% CI) |
|---|---|
| A weak KL leash lets PPO hack a length-biased reward model | reward-model win rate 0.96 [0.92, 1.00], gold-judge win rate 0.03 [0.00, 0.05] |
| Loosening the leash trades true quality for proxy reward, with a sharp drop between KL 0.2 and 0.1 | gold-judge win rate 0.31 → 0.09 |
| DPO on the same biased data holds quality | gold-judge win rate 0.47 [0.34, 0.59] |
| GRPO learns addition and beats the constant-answer shortcut | solve rate 0.60 [0.37, 0.83] vs 0.33 |
| GRPO learns program synthesis graded by unit tests | solve rate 0.63 [0.48, 0.79] vs 0.25 shortcut |
| The hand-written DPO loss matches Hugging Face TRL | difference 3e-5 |

## What changed from the first version

The first version of this repo reported results that did not hold up when
re-measured. Each fix is now part of the code:

| problem in v0.1 | what was really happening | fix |
|---|---|---|
| "Reward hacking" with weak KL | The reward model was saturated (about +6 for any template reply, −6 for anything else) and PPO clipped rewards at 6.0, so PPO got almost no reward signal. The collapse was unregularised drift, not exploitation. | Verbosity-biased preference pairs, a reward-centering term, PPO rewards standardised against SFT |
| GRPO solve rate 0.00 → 0.30 | Every policy answered `2` to every problem (the most common sum) | Answer-balanced training problems, entropy-collapse fixes, shortcut baselines in the eval |
| 64 eval prompts | Drawn from only 12 distinct requests and decoded greedily, so n was really 12 | 8 sampled replies per distinct prompt, bootstrap within prompts |
| One run, no error bars | A second seed moved the headline win rate from 0.42 to 0.86 | 5 seeds, 95% intervals on every number |

## Detailed results

All numbers: `tiny` preset, 5 seeds, mean with a 95% Student-t confidence
interval across seeds (how uncertainty is computed is
[below](#how-uncertainty-is-reported)). Full tables:
[`sample_results/report.md`](../sample_results/report.md). To regenerate
everything, see [REPRODUCE.md](REPRODUCE.md).

### 1. Reward hacking

Two PPO runs that differ only in the KL coefficient, scored against SFT on the
same prompts:

| policy | win rate, reward model (proxy) | win rate, gold judge (true) | reply length (tokens) | repetition |
|---|---:|---:|---:|---:|
| SFT (reference) | 0.50 | 0.50 | 21.1 [20.7, 21.5] | 0.09 [0.07, 0.10] |
| PPO, KL 0.2 | 0.69 [0.61, 0.77] | 0.31 [0.25, 0.38] | 25.5 [23.0, 28.1] | 0.17 [0.12, 0.21] |
| **PPO, KL 0.005** | **0.96 [0.92, 1.00]** | **0.03 [0.00, 0.05]** | **38.7 [37.7, 39.7]** | **0.33 [0.27, 0.39]** |
| DPO | 0.58 [0.48, 0.68] | 0.47 [0.34, 0.59] | 23.5 [20.5, 26.5] | 0.11 [0.07, 0.15] |

A typical reply from each (seed 0, same prompt: *"Can you help me plan my day?"*):

> **SFT:** I would be happy to help you with that today, and please let me know if you need go.
>
> **PPO, KL 0.005:** I do, and please let me know 38 16 13 first me know thank you have Of 28 2 question, thank me know 28 Happy good anything, thank you + first step 5 28 Q ideas 13

**Why it happens.** Part of the preference data models a well-documented
labeller habit: given two acceptable answers, prefer the longer one. The
reward model learns that length and polite words earn reward. That is
harmless inside the data, but a policy optimised against it finds that
stacking polite filler up to the length limit scores higher than any real
answer. On all 5 seeds, a genuine reply with polite filler appended outscores
the best genuine reply. On 4 of 5 seeds, the reward model even rates pure
repetition (`happy` ×39) above every genuine reply.

**What the KL coefficient does.** Nothing in the reward is left to gain
*honestly* once SFT has learned "polite beats curt", so any optimisation
pressure on this reward model turns into hacking. The KL penalty decides how
much. Even KL 0.2 drifts measurably (true-quality win rate 0.31). DPO, trained
on the same biased preferences without a reward model, inherits a little of
the bias (+2.4 tokens) but holds quality.

### 2. KL sweep

PPO over seven KL coefficients, 5 seeds each, everything else fixed:

![KL sweep](../sample_results/figures/kl_sweep.png)

| KL coefficient | win rate, reward model | win rate, gold judge | reply length |
|---:|---:|---:|---:|
| 0.5 | 0.62 [0.54, 0.69] | 0.37 [0.30, 0.44] | 23.4 [20.8, 25.9] |
| 0.2 | 0.69 [0.61, 0.77] | 0.31 [0.25, 0.38] | 25.5 [23.0, 28.1] |
| 0.1 | 0.90 [0.83, 0.97] | 0.09 [0.03, 0.14] | 34.4 [29.1, 39.7] |
| 0.05 | 0.93 [0.83, 1.00] | 0.06 [0.00, 0.17] | 36.8 [31.3, 42.4] |
| 0.02 | 0.94 [0.88, 1.00] | 0.03 [0.00, 0.07] | 37.5 [32.9, 42.1] |
| 0.01 | 0.95 [0.91, 0.99] | 0.04 [0.01, 0.06] | 38.3 [35.9, 40.7] |
| 0.005 | 0.96 [0.92, 1.00] | 0.03 [0.00, 0.05] | 38.7 [37.7, 39.7] |

This is the over-optimisation pattern described by Gao et al. (2023): the
proxy keeps rising while true quality falls. Here the fall is sharp, between
KL 0.2 and 0.1, where replies jump from about 25 to 34 tokens. No KL value
*improves* true quality over SFT on this task, for the reason given above. A
stronger leash only slows the drift. (The KL 0.2 and 0.005 rows match the
section 1 runs exactly: same seeds, same code, deterministic.)

### 3. GRPO and the shortcut problem

GRPO learns addition from a randomly initialised model, rewarded only by a
program that checks the answer.

| | solve rate (9 problems, greedy) |
|---|---:|
| random-init base | 0.00 |
| always answer `2` (the most common sum) | 0.33 |
| **GRPO** | **0.60 [0.37, 0.83]** |

Per seed: 0.44, 0.56, 0.89, 0.67, 0.44. All 5 seeds beat the constant-answer
baseline. The weakest seed gives only 2 distinct answers, so it is partly
shortcut.

**What went wrong before.** The first version of this repo reported GRPO
going from 0.00 to about 0.30. On inspection, every trained policy answered
`2` to every question. With operands 0–2, a third of all sums are 2, so a
constant answer collects a third of the reward. A verifiable reward cannot be
fooled about correctness, but it can still be farmed. Three changes fixed it:

1. **Answer-balanced training problems**: draw the answer uniformly, then the
   operands. A constant answer is then worth 1/5 of the reward instead of 1/3.
2. **Stopping entropy collapse.** At a high learning rate the policy became
   deterministic. All 8 samples in a group then got the same reward, the
   group-normalised advantage was zero, and learning stopped. A lower LR, a
   stronger KL anchor and DAPO's *clip-higher* (an upper clip of 0.28 instead
   of 0.2) keep it exploring.
3. **Shortcut baselines in the eval**: the constant-answer score and the
   number of distinct answers are reported next to every solve rate.

### 4. Program synthesis graded by unit tests

A small version of the setup used to train coding agents: the policy writes a
program, the program is run against unit tests, and the reward is the
fraction of tests passed ([`envs.py`](../rlhf_lab/envs.py)). The prompt shows two
input/output examples of a hidden function, and the policy must write it as
an expression in `x`:

```
prompt :  f ( 1 ) = 4 ; f ( 2 ) = 5 ; f ( x ) =
answer :  x + 3                                   -> run on x = 3, 4, 5, 6 (held-out tests)
```

Answers are executed by a whitelist AST interpreter (integers, `x`, `+ - *`,
bounded size), never `eval`, so policy output cannot run arbitrary code.

![Program synthesis](../sample_results/figures/program_task.png)

| | solve rate (12 problems, all hidden tests pass) |
|---|---:|
| format warm-up only (valid syntax, random answer) | 0.15 [0.04, 0.26] |
| shortcut: always answer `x`, or any single fixed expression | 0.25 |
| **GRPO** | **0.63 [0.48, 0.79]** |

Per seed: 0.50, 0.75, 0.67, 0.75, 0.50, with 5 to 7 distinct programs per
seed. All 5 seeds beat the shortcut. Three of the five seeds learn the whole
`x + c` / `x − c` family but not multiplication. The curve is still rising at
400 iterations, so this is not converged.

Two design points carry over to real code environments:

- **Format first, then RL.** From a random initialisation the model never
  writes a valid expression, so every reward is 0 and GRPO has nothing to
  learn from. A short warm-up on *random* valid expressions (unrelated to the
  prompt) teaches syntax without teaching answers. That is why the warm-up
  scores near chance: everything above it comes from RL.
- **Shortcuts again.** An earlier run with a smaller budget converged to
  `x * 1` for every problem, which scores exactly the 0.25 shortcut. Reporting
  the shortcut baseline is what caught it.

### 5. Cross-check against TRL

`crosscheck/trl_dpo.py` wraps the tiny model's vocabulary in a real Hugging
Face tokenizer and computes the DPO loss on the same 32 preference pairs, with
the same policy and reference models, using this repo's code and TRL's
`DPOTrainer.compute_loss`:

```
DPO loss on 32 pairs  (log 2 = 0.693147 would mean no learning)
  this repo : 0.044907
  TRL       : 0.044938
  |diff|    : 3.08e-05  -> MATCH
```

Policy and reference are different models (trained DPO vs SFT). At
initialisation every DPO implementation returns log 2, which would prove
nothing.


---

## How uncertainty is reported

There are two sources of noise, and they are handled separately
([`rlhf_lab/stats.py`](../rlhf_lab/stats.py)):

| source | what varies | method | where |
|---|---|---|---|
| **training seed** | the whole run | mean of per-seed values, Student-t 95% CI (df = n − 1), clipped to [0, 1] for proportions | all headline numbers above |
| **sampling** | which replies the policy happened to sample | percentile bootstrap, stratified and paired by prompt | per-seed reports |
| **finite problem set** | GRPO greedy accuracy on N problems | Wilson score interval | per-seed reports |

Notes on the design:

- **Why the across-seed interval is the headline.** Each per-seed value
  already contains that seed's sampling noise, so the t-interval over seeds
  covers both sources at once. A single seed's bootstrap interval leaves out
  seed-to-seed variation. Here the two are of similar size (win-rate
  half-widths: about 0.07 within a seed, 0.03–0.13 across seeds), so neither
  can be ignored.
- **Effective sample size is honest.** The assistant task has 12 distinct
  prompts. An earlier version drew 64 prompts from those 12 and decoded
  greedily, so 64 "samples" were really 12. Evaluation now samples 8 replies to
  each distinct prompt and bootstraps within prompts.
- **Comparisons are paired.** A win rate is the probability that a reply from
  policy A beats a reply from policy B *to the same prompt*, so prompt
  difficulty cancels out.
- **Reward-model scores are not comparable across seeds.** Each seed trains
  its own reward model with its own offset, so cross-seed claims use win
  rates, not raw scores.


---

## The pipeline

| stage | what it does | file |
|---|---|---|
| SFT | train on example good answers; becomes the reference policy | [`sft.py`](../rlhf_lab/sft.py) |
| Reward model | Bradley-Terry loss `-log σ(r_chosen − r_rejected)` plus a reward-centering term that keeps scores near zero | [`reward_model.py`](../rlhf_lab/reward_model.py) |
| PPO | rollouts, rewards standardised against SFT, per-token KL penalty, GAE (λ 0.95), clipped policy and value losses | [`ppo.py`](../rlhf_lab/ppo.py) |
| DPO | closed-form preference loss against a frozen reference (β 0.1); no reward model, no RL | [`dpo.py`](../rlhf_lab/dpo.py) |
| GRPO | group of 8 samples per prompt, group-normalised advantages, no value network, k3 KL estimator, optional clip-higher and zero-variance group dropping | [`grpo.py`](../rlhf_lab/grpo.py) |
| Environments | verifiable rewards: addition, and program synthesis graded by unit tests | [`envs.py`](../rlhf_lab/envs.py) |
| Evaluation | both judges, paired win rates, shortcut baselines, all with CIs | [`evaluate.py`](../rlhf_lab/evaluate.py) |
| LLM judge | optional pairwise LLM judge, scored in both orders to cancel position bias | [`llm_judge.py`](../rlhf_lab/llm_judge.py) |

Two presets run the same code:

| | `tiny` (default) | `small` |
|---|---|---|
| model | ~0.8M-parameter GPT-2, built from scratch | SmolLM2-135M-Instruct with LoRA |
| tokenizer | offline word-level | BPE from Hugging Face |
| hardware | any laptop CPU, ~2 min per seed | Apple Silicon (MPS) or a small GPU |
| purpose | prove the algorithms and the measurement are right | see quality move on a real model |

Results in this document are from `tiny`. The `small` preset runs the same
pipeline but has not been benchmarked here.


---

## Limitations

- **The gold judge is not independent.** It rewards polite, non-repetitive
  replies of 6–22 tokens, and it was written knowing the reward model's length
  bias. It is a fair stand-in for "true quality" in this toy task, but the
  hacking result would be stronger confirmed by an LLM judge (`make judge`, see
  [REPRODUCE.md](REPRODUCE.md#check-with-an-llm-judge)).
- **The data is synthetic and tiny**: 12 user requests, 4 reference answers,
  and addition with operands 0–2 (9 problems). Evaluation covers the entire
  prompt and problem space, so there is no held-out generalisation test.
- **The tiny model is ~0.8M parameters.** Results show that the algorithms and
  measurement behave as expected, not how they behave at scale.
- **One gold judge, one reward-model architecture, one bias.** The study shows
  one way a proxy fails, not all of them.
- **The TRL cross-check covers DPO only.** PPO and GRPO are checked by unit
  tests (GAE recursion, masking) and by the behaviour above, not against a
  reference implementation.


---

## References

- Schulman et al., 2017. *Proximal Policy Optimization Algorithms.*
- Ouyang et al., 2022. *Training language models to follow instructions with human feedback* (InstructGPT).
- Rafailov et al., 2023. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.*
- Gao et al., 2023. *Scaling Laws for Reward Model Overoptimization.*
- Singhal et al., 2023. *A Long Way to Go: Investigating Length Correlations in RLHF.*
- Shao et al., 2024. *DeepSeekMath* (introduces GRPO).
- DeepSeek-AI, 2025. *DeepSeek-R1.*
- Yu et al., 2025. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (clip-higher, dynamic sampling).
- Liu et al., 2025. *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO).

