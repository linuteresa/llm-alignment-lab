"""Stage 1 -- Supervised fine-tuning with LoRA.

Standard instruction tuning: maximise the log-likelihood of a good response
given its prompt, with the loss masked to the response tokens only (we never
train the model to predict the prompt). Only the LoRA adapters move; the base
model is frozen. The resulting adapter is the initialisation *and* the KL
reference for every downstream stage (PPO, DPO, GRPO).
"""

from __future__ import annotations

import os
import random

import torch

from . import data
from .cli import parse_cfg
from .models import build_policy, load_tokenizer, save_policy
from .sampling import build_supervised_batch, generate
from .utils import (JsonlLogger, count_params, count_trainable_params,
                    ensure_dir, get_device, save_json, set_seed)


def run(cfg):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    tokenizer = load_tokenizer(cfg)
    policy = build_policy(cfg, tokenizer, trainable=True)
    policy.train()

    examples = data.make_sft_examples(cfg)
    opt = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad], lr=cfg.sft_lr)

    logger = JsonlLogger(os.path.join(cfg.output_dir, "logs", "sft.jsonl"))
    print(f"[sft] device={device} params={count_params(policy):,} "
          f"trainable={count_trainable_params(policy):,}")

    rng = random.Random(cfg.seed)
    for step in range(1, cfg.sft_steps + 1):
        batch_ex = [rng.choice(examples) for _ in range(cfg.sft_batch_size)]
        batch = build_supervised_batch(
            tokenizer,
            [e["prompt"] for e in batch_ex],
            [e["response"] for e in batch_ex],
            cfg, device,
        )
        labels = batch["input_ids"].clone()
        labels[batch["response_mask"] == 0] = -100  # loss on response only

        out = policy(input_ids=batch["input_ids"],
                     attention_mask=batch["attention_mask"],
                     labels=labels, use_cache=False)
        loss = out.loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in policy.parameters() if p.requires_grad], 1.0)
        opt.step()

        if step % 10 == 0 or step == 1:
            logger.log(step=step, loss=loss.item())

    save_dir = ensure_dir(os.path.join(cfg.output_dir, "sft"))
    save_policy(policy, save_dir)
    save_json(cfg.to_dict(), os.path.join(cfg.output_dir, "config.json"))

    # quick qualitative peek
    sample = generate(policy, tokenizer, data.make_eval_prompts(cfg)[:2], cfg,
                      greedy=True)
    for p, t in zip(data.make_eval_prompts(cfg)[:2], sample["texts"]):
        print(f"[sft sample] {p!r} -> {t!r}")
    print(f"[sft] saved policy adapter to {save_dir}")
    return save_dir


if __name__ == "__main__":
    run(parse_cfg("Stage 1: LoRA SFT"))
