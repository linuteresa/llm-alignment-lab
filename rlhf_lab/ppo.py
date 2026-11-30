"""Stage 3 -- PPO / RLHF, hand-rolled.

This is the stage that demonstrates the policy-gradient machinery rather than an
API call. Everything below is implemented explicitly:

* **Rollout**: sample responses from the current policy.
* **Reward shaping**: the per-token reward is a KL penalty to the frozen
  reference, ``r_t = -beta * (logp_policy_t - logp_ref_t)``, with the reward
  model's scalar score added on the final token. This is the standard RLHF
  reward and it keeps the policy from drifting arbitrarily far from the SFT
  model.
* **Value head + GAE**: a critic estimates per-token values; advantages come
  from Generalised Advantage Estimation.
* **Clipped surrogate objective** for the policy, a **clipped value loss** for
  the critic, and an optional entropy bonus.

We deliberately log mean reward, KL-to-reference and mean response length every
iteration -- watching reward and length climb while KL grows is the signature of
*reward hacking* against a length-biased reward model.
"""

from __future__ import annotations

import os
import random

import torch

from . import data
from .cli import parse_cfg
from .models import (ActorCritic, load_policy, load_reward_model, load_tokenizer,
                    save_policy)
from .sampling import (generate, masked_mean, masked_sum, masked_whiten,
                       response_scores)
from .utils import JsonlLogger, ensure_dir, get_device, set_seed


# --------------------------------------------------------------------- GAE
def compute_gae(rewards, values, mask, gamma, lam):
    """Generalised Advantage Estimation over the response block.

    rewards/values/mask are [B, L]. The response is treated as one episode with a
    zero bootstrap after the last real token; the ``nextmask`` term resets the
    running advantage at the episode boundary, so trailing pad positions cannot
    leak into real ones (their advantages are zeroed at the end regardless).
    """
    B, L = rewards.shape
    advantages = torch.zeros_like(rewards)
    lastgae = torch.zeros(B, device=rewards.device)
    for t in reversed(range(L)):
        if t + 1 < L:
            nextvalue = values[:, t + 1]
            nextmask = mask[:, t + 1]
        else:
            nextvalue = torch.zeros(B, device=rewards.device)
            nextmask = torch.zeros(B, device=rewards.device)
        delta = rewards[:, t] + gamma * nextvalue * nextmask - values[:, t]
        lastgae = delta + gamma * lam * nextmask * lastgae
        advantages[:, t] = lastgae
    advantages = advantages * mask
    returns = advantages + values
    return advantages, returns


def run(cfg, save_name: str = "ppo", log_name: str = "ppo"):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    tokenizer = load_tokenizer(cfg)

    sft_dir = os.path.join(cfg.output_dir, "sft")
    policy = load_policy(cfg, tokenizer, sft_dir, trainable=True)
    ac = ActorCritic(policy, cfg)
    reference = load_policy(cfg, tokenizer, sft_dir, trainable=False)
    rm = load_reward_model(cfg, tokenizer,
                           os.path.join(cfg.output_dir, "reward_model", "rm.pt"))

    params = [p for p in ac.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.ppo_lr)
    logger = JsonlLogger(os.path.join(cfg.output_dir, "logs", f"{log_name}.jsonl"))
    prompts_pool = data.make_eval_prompts(cfg)
    rng = random.Random(cfg.seed + 11)
    print(f"[ppo] device={device}  trainable params={sum(p.numel() for p in params):,}")

    # Reward normalisation: measure the RM's score distribution on rollouts
    # from the frozen SFT reference once, and standardise against it. A reward
    # of 0 then means "as good as SFT" and 1 means "one SFT std better".
    rm_mu, rm_sigma = 0.0, 1.0
    if cfg.ppo_normalize_reward:
        with torch.no_grad():
            ref_scores = []
            for s in range(0, len(prompts_pool), 32):
                r = generate(reference, tokenizer, prompts_pool[s:s + 32], cfg)
                ref_scores.append(rm(r["full_ids"], r["full_mask"]))
            ref_scores = torch.cat(ref_scores)
            rm_mu = ref_scores.mean().item()
            rm_sigma = max(ref_scores.std().item(), 1e-3)
        print(f"[ppo] reward normalisation from SFT rollouts: "
              f"mean={rm_mu:.3f} std={rm_sigma:.3f}")

    for it in range(1, cfg.ppo_iters + 1):
        # ---------------------------------------------------------- rollout
        prompts = [rng.choice(prompts_pool) for _ in range(cfg.ppo_rollout_prompts)]
        roll = generate(ac.policy, tokenizer, prompts, cfg)
        full_ids, full_mask = roll["full_ids"], roll["full_mask"]
        input_len = roll["input_len"]
        mask = roll["response_mask"].float()             # [B, L]

        with torch.no_grad():
            old = response_scores(ac, full_ids, full_mask, input_len,
                                  is_actor_critic=True)
            old_logp, old_values = old["logp"], old["values"]
            ref_logp = response_scores(reference, full_ids, full_mask,
                                       input_len)["logp"]
            rm_raw = rm(full_ids, full_mask)             # [B]
            rm_score = ((rm_raw - rm_mu) / rm_sigma).clamp(
                -cfg.ppo_reward_clip, cfg.ppo_reward_clip)

        # --------------------------------------------- reward shaping (KL + RM)
        kl = (old_logp - ref_logp)                       # [B, L] per-token KL est
        rewards = -cfg.ppo_kl_coef * kl * mask
        last_idx = (mask.sum(dim=1).long() - 1).clamp(min=0)
        rewards[torch.arange(full_ids.size(0)), last_idx] += rm_score
        rewards = rewards * mask
        if cfg.ppo_whiten_rewards:
            rewards = masked_whiten(rewards, mask) * mask

        advantages, returns = compute_gae(
            rewards, old_values, mask, cfg.ppo_gamma, cfg.ppo_lam)
        advantages = masked_whiten(advantages, mask) * mask

        # ------------------------------------------------- PPO optimisation
        B = full_ids.size(0)
        idx_all = list(range(B))
        stats = {"pg_loss": 0.0, "vf_loss": 0.0, "clipfrac": 0.0, "n": 0}
        for _ in range(cfg.ppo_epochs):
            random.shuffle(idx_all)
            for s in range(0, B, cfg.ppo_minibatch):
                mb = idx_all[s:s + cfg.ppo_minibatch]
                sc = response_scores(ac, full_ids[mb], full_mask[mb], input_len,
                                     is_actor_critic=True, return_entropy=True)
                new_logp, new_values, entropy = sc["logp"], sc["values"], sc["entropy"]
                m = mask[mb]
                adv, ret = advantages[mb], returns[mb]
                logp_old, val_old = old_logp[mb], old_values[mb]

                ratio = torch.exp(new_logp - logp_old)
                pg1 = -adv * ratio
                pg2 = -adv * torch.clamp(ratio, 1 - cfg.ppo_clip, 1 + cfg.ppo_clip)
                pg_loss = masked_mean(torch.max(pg1, pg2), m)

                v_clipped = val_old + torch.clamp(
                    new_values - val_old, -cfg.ppo_value_clip, cfg.ppo_value_clip)
                vf1 = (new_values - ret) ** 2
                vf2 = (v_clipped - ret) ** 2
                vf_loss = 0.5 * masked_mean(torch.max(vf1, vf2), m)

                ent = masked_mean(entropy, m)
                loss = (pg_loss + cfg.ppo_vf_coef * vf_loss
                        - cfg.ppo_entropy_coef * ent)

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

                with torch.no_grad():
                    clipfrac = masked_mean(
                        (torch.abs(ratio - 1.0) > cfg.ppo_clip).float(), m).item()
                stats["pg_loss"] += pg_loss.item()
                stats["vf_loss"] += vf_loss.item()
                stats["clipfrac"] += clipfrac
                stats["n"] += 1

        n = max(stats["n"], 1)
        mean_len = mask.sum(dim=1).float().mean().item()
        mean_kl = masked_sum(kl, mask).mean().item()   # total KL per sequence
        logger.log(
            step=it,
            reward=rm_raw.mean().item(),          # raw RM score (comparable to eval)
            reward_norm=rm_score.mean().item(),   # what PPO actually optimises
            kl=mean_kl,
            resp_len=mean_len,
            pg_loss=stats["pg_loss"] / n,
            vf_loss=stats["vf_loss"] / n,
            clipfrac=stats["clipfrac"] / n,
        )

    save_dir = ensure_dir(os.path.join(cfg.output_dir, save_name))
    save_policy(ac.policy, save_dir)
    print(f"[ppo] saved policy -> {save_dir}")
    return save_dir


if __name__ == "__main__":
    run(parse_cfg("Stage 3: hand-rolled PPO"))
