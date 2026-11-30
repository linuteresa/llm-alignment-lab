# RLHF from Scratch

[![tests](https://github.com/linuteresa/rlhf-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/linuteresa/rlhf-from-scratch/actions/workflows/tests.yml)

The post-training stack behind assistant models (SFT, a reward model, PPO,
DPO and GRPO), written by hand in PyTorch, plus the measurement needed to tell
when training is actually working. It runs on a laptop CPU in minutes, with no
GPU and no downloads.

![Same policies, two judges](sample_results/figures/proxy_vs_true.png)

*Each policy is scored against SFT by the reward model it was trained on
(blue) and by a ground-truth judge (orange). 5 seeds, 95% CI.*

## What it shows

- **Reward hacking, reproduced.** The reward model picks up a real labeller
  bias toward longer answers. With a weak KL leash, PPO pads its replies: the
  reward model prefers them 96% of the time, the ground-truth judge 3%.
- **A KL sweep** traces how true quality falls as the leash loosens.
- **Verifiable rewards can be gamed too.** GRPO once "learned" addition by
  answering `2` to everything. With shortcut baselines in the eval and
  stability fixes, it beats the shortcut on every seed, for both arithmetic and
  program synthesis graded by unit tests.
- **Uncertainty on every number**, from 5 seeds. The DPO implementation is
  cross-checked against Hugging Face TRL and matches to within 3e-5.

## Try it

```bash
pip install -r requirements.txt
make demo      # 1 min: trains SFT, a reward model and two PPO runs, prints the hacking
make test      # 1 min: unit tests + end-to-end smoke test
```

## Docs

- [**docs/RESULTS.md**](docs/RESULTS.md): results, analysis, how uncertainty
  is computed, limitations, and what was wrong in the first version.
- [**docs/REPRODUCE.md**](docs/REPRODUCE.md): setup, the demo, and how to
  regenerate every number in `sample_results/`.

## Layout

| path | contents |
|---|---|
| `rlhf_lab/` | the stages (`sft`, `reward_model`, `ppo`, `dpo`, `grpo`), environments, evaluation, statistics, experiment drivers |
| `crosscheck/` | DPO loss vs TRL |
| `tests/` | unit and smoke tests |
| `sample_results/` | committed results and figures |

MIT licence.
