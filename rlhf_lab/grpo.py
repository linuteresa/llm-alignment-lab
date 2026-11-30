"""Stage 5 (stretch) -- GRPO on a verifiable-reward task, hand-rolled.

Group Relative Policy Optimization is the method behind DeepSeek-R1. Its key
simplification over PPO: **there is no value network**. Instead, for each prompt
you sample a *group* of G completions, score each with a (here, verifiable)
reward, and use the group's own mean/std to standardise the rewards into
advantages:

    A_i = (r_i - mean(r_group)) / (std(r_group) + eps)

That group-relative advantage replaces GAE + critic entirely. We keep PPO's
clipped ratio objective and add GRPO's per-token KL penalty to the reference
using the unbiased ``k3`` estimator

    KL ~= exp(logref - logpi) - (logref - logpi) - 1.

Following R1-Zero, we run RL directly from the *base* model on a task whose
reward is a program (integer-answer addition), so the reward cannot be hacked --
progress on the reward is genuine progress on the task. We start from the base
(not the assistant-domain SFT model) because the reward here is math correctness.
"""

from __future__ import annotations

import os
import random

import torch

from . import data
from .cli import parse_cfg
from .models import build_policy, load_tokenizer, save_policy
from .sampling import generate, masked_mean, response_scores
from .utils import JsonlLogger, ensure_dir, get_device, set_seed


def run(cfg):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    tokenizer = load_tokenizer(cfg)

    # RL from base (R1-Zero style). Reference is the same frozen init.
    policy = build_policy(cfg, tokenizer, trainable=True)
    reference = build_policy(cfg, tokenizer, trainable=False)
    policy.train()

    examples = data.make_math_examples(cfg)
    opt = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad], lr=cfg.grpo_lr)
    logger = JsonlLogger(os.path.join(cfg.output_dir, "logs", "grpo.jsonl"))
    rng = random.Random(cfg.seed + 17)
    G = cfg.grpo_group_size
    print(f"[grpo] device={device}  group_size={G}")

    for it in range(1, cfg.grpo_iters + 1):
        # -------- sample a group of G completions for each of P prompts -------
        prompt_items = [rng.choice(examples) for _ in range(cfg.grpo_prompts_per_iter)]
        flat_prompts, answers = [], []
        for item in prompt_items:
            flat_prompts += [item["prompt"]] * G
            answers += [item["answer"]] * G

        roll = generate(policy, tokenizer, flat_prompts, cfg,
                        max_new_tokens=cfg.grpo_max_gen_len)
        full_ids, full_mask = roll["full_ids"], roll["full_mask"]
        input_len = roll["input_len"]
        mask = roll["response_mask"].float()

        # ------------------------- verifiable rewards ------------------------
        rewards = torch.tensor(
            [data.math_reward(t, a, cfg) for t, a in zip(roll["texts"], answers)],
            device=device, dtype=torch.float32)
        solved = torch.tensor(
            [1.0 if data.is_correct(t, a) else 0.0
             for t, a in zip(roll["texts"], answers)], device=device)

        # --------------- group-relative advantage (no value net) -------------
        P = cfg.grpo_prompts_per_iter
        r_group = rewards.view(P, G)
        adv = (r_group - r_group.mean(dim=1, keepdim=True)) / (
            r_group.std(dim=1, keepdim=True) + 1e-4)
        adv = adv.view(P * G, 1)                          # [B, 1] per-token bcast

        with torch.no_grad():
            old_logp = response_scores(policy, full_ids, full_mask, input_len)["logp"]
            ref_logp = response_scores(reference, full_ids, full_mask, input_len)["logp"]

        stats = {"pg": 0.0, "kl": 0.0, "n": 0}
        for _ in range(cfg.grpo_epochs):
            new_logp = response_scores(policy, full_ids, full_mask, input_len)["logp"]
            ratio = torch.exp(new_logp - old_logp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - cfg.grpo_clip, 1 + cfg.grpo_clip) * adv
            policy_term = masked_mean(torch.min(surr1, surr2), mask)

            # k3 unbiased KL(pi || ref) estimator, per token
            logratio = ref_logp - new_logp
            kl = torch.exp(logratio) - logratio - 1.0
            kl_term = masked_mean(kl, mask)

            loss = -policy_term + cfg.grpo_kl_coef * kl_term
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in policy.parameters() if p.requires_grad], 1.0)
            opt.step()
            stats["pg"] += policy_term.item()
            stats["kl"] += kl_term.item()
            stats["n"] += 1

        n = max(stats["n"], 1)
        logger.log(
            step=it,
            reward=rewards.mean().item(),
            solve_rate=solved.mean().item(),
            kl=stats["kl"] / n,
            resp_len=mask.sum(dim=1).float().mean().item(),
        )

    save_dir = ensure_dir(os.path.join(cfg.output_dir, "grpo"))
    save_policy(policy, save_dir)
    print(f"[grpo] saved policy -> {save_dir}")
    return save_dir


if __name__ == "__main__":
    run(parse_cfg("Stage 5: hand-rolled GRPO"))
