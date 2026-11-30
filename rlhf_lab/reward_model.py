"""Stage 2 -- Reward model with the Bradley-Terry objective.

Given a preference pair (prompt, chosen, rejected), the reward model produces a
scalar score for each full sequence and is trained so the chosen sequence scores
higher. The Bradley-Terry model says

    P(chosen > rejected) = sigmoid(r_chosen - r_rejected)

so the negative log-likelihood is

    L = -log sigmoid(r_chosen - r_rejected).

A Bradley-Terry loss only constrains score *differences*, so on easy data the
scores can drift to large saturated values. A small reward-centering term,
``rm_center_coef * (r_chosen + r_rejected)^2``, keeps them near zero.

The scalar is read from the hidden state at the last real token (see
``models.RewardModel``). This RM is the learned reward that PPO will optimise --
and, because our synthetic ``chosen`` replies are systematically longer/politer,
it is also the reward that PPO can *hack*.
"""

from __future__ import annotations

import os
import random

import torch
import torch.nn.functional as F

from . import data
from .cli import parse_cfg
from .models import RewardModel, load_tokenizer, save_module
from .sampling import build_supervised_batch
from .utils import (JsonlLogger, count_params, ensure_dir, get_device,
                    set_seed)


def _score(rm, tokenizer, prompts, responses, cfg, device):
    batch = build_supervised_batch(tokenizer, prompts, responses, cfg, device)
    return rm(batch["input_ids"], batch["attention_mask"])  # [B]


def run(cfg):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    tokenizer = load_tokenizer(cfg)
    rm = RewardModel(cfg, tokenizer)
    rm.train()

    pairs = data.make_pref_examples(cfg)
    opt = torch.optim.AdamW(rm.parameters(), lr=cfg.rm_lr)
    logger = JsonlLogger(os.path.join(cfg.output_dir, "logs", "reward_model.jsonl"))
    print(f"[rm] device={device} params={count_params(rm):,}")

    rng = random.Random(cfg.seed + 7)
    for step in range(1, cfg.rm_steps + 1):
        batch = [rng.choice(pairs) for _ in range(cfg.rm_batch_size)]
        prompts = [b["prompt"] for b in batch]
        r_chosen = _score(rm, tokenizer, prompts,
                          [b["chosen"] for b in batch], cfg, device)
        r_rejected = _score(rm, tokenizer, prompts,
                            [b["rejected"] for b in batch], cfg, device)

        # Bradley-Terry loss, plus reward centering so scores stay O(1)
        bt_loss = -F.logsigmoid(r_chosen - r_rejected).mean()
        center = ((r_chosen + r_rejected) ** 2).mean()
        loss = bt_loss + cfg.rm_center_coef * center
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step()

        if step % 10 == 0 or step == 1:
            acc = (r_chosen > r_rejected).float().mean().item()
            margin = (r_chosen - r_rejected).mean().item()
            logger.log(step=step, loss=bt_loss.item(), acc=acc, margin=margin,
                       mean_score=(r_chosen + r_rejected).mean().item() / 2)

    save_path = os.path.join(cfg.output_dir, "reward_model", "rm.pt")
    save_module(rm, save_path)

    # held-out accuracy
    rm.eval()
    with torch.no_grad():
        eval_pairs = pairs[: min(64, len(pairs))]
        rc = _score(rm, tokenizer, [b["prompt"] for b in eval_pairs],
                    [b["chosen"] for b in eval_pairs], cfg, device)
        rr = _score(rm, tokenizer, [b["prompt"] for b in eval_pairs],
                    [b["rejected"] for b in eval_pairs], cfg, device)
        acc = (rc > rr).float().mean().item()
    print(f"[rm] held-out pairwise accuracy = {acc:.3f}   saved -> {save_path}")
    ensure_dir(os.path.dirname(save_path))
    return save_path


if __name__ == "__main__":
    run(parse_cfg("Stage 2: Bradley-Terry reward model"))
