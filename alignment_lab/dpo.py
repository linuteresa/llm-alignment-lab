"""Stage 4 -- Direct Preference Optimization, hand-rolled.

DPO optimises the *same* preference data as the reward model + PPO pipeline, but
with no reward model and no RL loop. It rewrites the RLHF objective so that the
optimal policy has a closed form, giving a simple classification-style loss on
preference pairs:

    L = -log sigmoid( beta * [ (logpi(y_w|x) - logref(y_w|x))
                              - (logpi(y_l|x) - logref(y_l|x)) ] )

where y_w is the chosen response, y_l the rejected one, ref is the frozen SFT
model, and beta controls how far pi may move from ref. The bracketed quantity
per response is the *implicit reward* DPO assigns -- we log its margin and the
implied preference accuracy so DPO can be compared head-to-head with PPO on the
same data.
"""

from __future__ import annotations

import os
import random

import torch
import torch.nn.functional as F

from . import data
from .cli import parse_cfg
from .models import load_policy, load_tokenizer, save_policy
from .sampling import build_supervised_batch, sequence_logprob
from .utils import JsonlLogger, ensure_dir, get_device, set_seed


def run(cfg):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    tokenizer = load_tokenizer(cfg)

    sft_dir = os.path.join(cfg.output_dir, "sft")
    policy = load_policy(cfg, tokenizer, sft_dir, trainable=True)
    reference = load_policy(cfg, tokenizer, sft_dir, trainable=False)
    policy.train()

    pairs = data.make_pref_examples(cfg)
    opt = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad], lr=cfg.dpo_lr)
    logger = JsonlLogger(os.path.join(cfg.output_dir, "logs", "dpo.jsonl"))
    rng = random.Random(cfg.seed + 13)
    print(f"[dpo] device={device}  beta={cfg.dpo_beta}")

    for step in range(1, cfg.dpo_steps + 1):
        batch = [rng.choice(pairs) for _ in range(cfg.dpo_batch_size)]
        prompts = [b["prompt"] for b in batch]
        chosen = build_supervised_batch(tokenizer, prompts,
                                        [b["chosen"] for b in batch], cfg, device)
        rejected = build_supervised_batch(tokenizer, prompts,
                                          [b["rejected"] for b in batch], cfg, device)

        pi_chosen = sequence_logprob(policy, chosen)
        pi_rejected = sequence_logprob(policy, rejected)
        with torch.no_grad():
            ref_chosen = sequence_logprob(reference, chosen)
            ref_rejected = sequence_logprob(reference, rejected)

        # per-response implicit reward = beta * (logpi - logref)
        chosen_reward = cfg.dpo_beta * (pi_chosen - ref_chosen)
        rejected_reward = cfg.dpo_beta * (pi_rejected - ref_rejected)
        loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in policy.parameters() if p.requires_grad], 1.0)
        opt.step()

        if step % 10 == 0 or step == 1:
            acc = (chosen_reward > rejected_reward).float().mean().item()
            margin = (chosen_reward - rejected_reward).mean().item()
            logger.log(step=step, loss=loss.item(), acc=acc, margin=margin)

    save_dir = ensure_dir(os.path.join(cfg.output_dir, "dpo"))
    save_policy(policy, save_dir)
    print(f"[dpo] saved policy -> {save_dir}")
    return save_dir


if __name__ == "__main__":
    run(parse_cfg("Stage 4: hand-rolled DPO"))
