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

from . import envs
from .cli import parse_cfg
from .models import build_policy, load_policy, load_tokenizer, save_policy
from .sampling import (build_supervised_batch, generate, masked_mean,
                       response_scores)
from .utils import JsonlLogger, ensure_dir, get_device, set_seed


def _format_warmup(policy, tokenizer, examples, cfg, device):
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],
                            lr=cfg.sft_lr)
    rng = random.Random(cfg.seed + 31)
    policy.train()
    for _ in range(cfg.grpo_warmup_steps):
        ex = [rng.choice(examples) for _ in range(cfg.sft_batch_size)]
        b = build_supervised_batch(tokenizer, [e["prompt"] for e in ex],
                                   [e["response"] for e in ex], cfg, device)
        labels = b["input_ids"].clone()
        labels[b["response_mask"] == 0] = -100
        loss = policy(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                      labels=labels, use_cache=False).loss
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"[grpo] format warm-up done ({cfg.grpo_warmup_steps} steps, "
          f"final loss {loss.item():.3f})")


def run(cfg, env_name: str = None, save_name: str = "grpo", log_name: str = None):
    """Train with GRPO on a verifiable environment (see envs.py)."""
    env = envs.get_env(env_name or cfg.grpo_env)
    log_name = log_name or save_name
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    tokenizer = load_tokenizer(cfg)

    # RL from base (R1-Zero style). Reference is the same frozen init.
    policy = build_policy(cfg, tokenizer, trainable=True)
    if hasattr(env, "format_warmup") and cfg.grpo_warmup_steps > 0:
        # Environments whose answers have structure (expressions) first get a
        # short format-only SFT, so RL starts from a model that can at least
        # produce a well-formed answer. The reference is that warmed-up model.
        _format_warmup(policy, tokenizer, env.format_warmup(cfg), cfg, device)
        warm_dir = ensure_dir(os.path.join(cfg.output_dir, f"{save_name}_warmup"))
        save_policy(policy, warm_dir)
        reference = load_policy(cfg, tokenizer, warm_dir, trainable=False)
    else:
        reference = build_policy(cfg, tokenizer, trainable=False)
    policy.train()

    examples = env.train_problems(cfg)
    opt = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad], lr=cfg.grpo_lr)
    logger = JsonlLogger(os.path.join(cfg.output_dir, "logs", f"{log_name}.jsonl"))
    rng = random.Random(cfg.seed + 17)
    G = cfg.grpo_group_size
    print(f"[grpo] device={device}  group_size={G}")

    for it in range(1, cfg.grpo_iters + 1):
        # -------- sample a group of G completions for each of P prompts -------
        prompt_items = [rng.choice(examples) for _ in range(cfg.grpo_prompts_per_iter)]
        flat_prompts, flat_items = [], []
        for item in prompt_items:
            flat_prompts += [item["prompt"]] * G
            flat_items += [item] * G

        roll = generate(policy, tokenizer, flat_prompts, cfg,
                        max_new_tokens=cfg.grpo_max_gen_len)
        full_ids, full_mask = roll["full_ids"], roll["full_mask"]
        input_len = roll["input_len"]
        mask = roll["response_mask"].float()

        # ------------------------- verifiable rewards ------------------------
        rewards = torch.tensor(
            [env.reward(t, it, cfg) for t, it in zip(roll["texts"], flat_items)],
            device=device, dtype=torch.float32)
        solved = torch.tensor(
            [1.0 if env.is_solved(t, it) else 0.0
             for t, it in zip(roll["texts"], flat_items)], device=device)

        # --------------- group-relative advantage (no value net) -------------
        P = cfg.grpo_prompts_per_iter
        r_group = rewards.view(P, G)
        adv = r_group - r_group.mean(dim=1, keepdim=True)
        if cfg.grpo_scale_by_std:
            adv = adv / (r_group.std(dim=1, keepdim=True) + 1e-4)
        adv = adv.view(P * G, 1)                          # [B, 1] per-token bcast

        # Optionally drop groups whose rewards are all equal (no signal).
        keep = torch.ones(P * G, device=device)
        if cfg.grpo_drop_uniform_groups:
            informative = (r_group.max(dim=1).values - r_group.min(dim=1).values) > 1e-6
            keep = informative.float().repeat_interleave(G)
        frac_informative = keep.mean().item()
        loss_mask = mask * keep[:, None]

        with torch.no_grad():
            old_logp = response_scores(policy, full_ids, full_mask, input_len)["logp"]
            ref_logp = response_scores(reference, full_ids, full_mask, input_len)["logp"]

        stats = {"pg": 0.0, "kl": 0.0, "n": 0}
        clip_hi = cfg.grpo_clip_high if cfg.grpo_clip_high is not None else cfg.grpo_clip
        for _ in range(cfg.grpo_epochs):
            if loss_mask.sum() == 0:
                break
            new_logp = response_scores(policy, full_ids, full_mask, input_len)["logp"]
            ratio = torch.exp(new_logp - old_logp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - cfg.grpo_clip, 1 + clip_hi) * adv
            policy_term = masked_mean(torch.min(surr1, surr2), loss_mask)

            # k3 unbiased KL(pi || ref) estimator, per token
            logratio = ref_logp - new_logp
            kl = torch.exp(logratio) - logratio - 1.0
            kl_term = masked_mean(kl, loss_mask)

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
            frac_informative=frac_informative,
        )

    save_dir = ensure_dir(os.path.join(cfg.output_dir, save_name))
    save_policy(policy, save_dir)
    print(f"[grpo] saved policy -> {save_dir}")
    return save_dir


if __name__ == "__main__":
    import sys
    env_arg = sys.argv[sys.argv.index("--env") + 1] if "--env" in sys.argv else None
    run(parse_cfg("Stage 5: hand-rolled GRPO"), env_name=env_arg,
        save_name="grpo" if env_arg in (None, "addition") else f"grpo_{env_arg}")
