"""Generation and log-probability primitives shared by every RL/preference stage.

The single most important convention here: every per-token quantity (log-probs,
values, entropies, rewards, advantages) is aligned to the **response block** of
length ``L`` -- the tokens the policy actually generated. Getting this alignment
right is most of what makes hand-rolled RLHF code correct.

For a sequence ``[prompt (len P) | response (len L)]`` the action at response
step ``j`` (j = 0..L-1) is the token at absolute position ``P + j``, and it is
scored by the logits at position ``P + j - 1``. All helpers below return tensors
of shape ``[B, L]`` on that timeline, together with a ``[B, L]`` response mask
that is 1 on real generated tokens (including the terminal EOS) and 0 on the
padding that follows.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch


# --------------------------------------------------------------- generation
@torch.no_grad()
def generate(generator, tokenizer, prompts: List[str], cfg,
             greedy: bool = False, max_new_tokens: Optional[int] = None) -> Dict:
    """Sample responses for a list of prompt strings.

    ``generator`` must expose ``.generate`` (a HF/PEFT causal LM). Returns a dict
    of tensors plus decoded response text. ``max_new_tokens`` overrides
    ``cfg.max_gen_len`` (used by GRPO, whose answers are short numbers).
    """
    device = next(generator.parameters()).device
    tokenizer.padding_side = "left"  # left-pad so response tokens align per row
    enc = tokenizer(prompts, return_tensors="pt", padding=True,
                    truncation=True, max_length=cfg.max_prompt_len)
    enc = {k: v.to(device) for k, v in enc.items()}
    input_len = enc["input_ids"].shape[1]

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens or cfg.max_gen_len,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if greedy:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs.update(do_sample=True, temperature=cfg.gen_temperature,
                          top_p=cfg.gen_top_p)

    was_training = generator.training
    generator.eval()
    seq = generator.generate(**enc, **gen_kwargs)  # [B, input_len + L]
    if was_training:
        generator.train()

    response_ids = seq[:, input_len:]
    response_mask = (response_ids != tokenizer.pad_token_id).long()
    full_ids = seq
    full_mask = (full_ids != tokenizer.pad_token_id).long()
    texts = tokenizer.batch_decode(response_ids, skip_special_tokens=True)

    return {
        "full_ids": full_ids,           # [B, T]
        "full_mask": full_mask,         # [B, T]
        "response_ids": response_ids,   # [B, L]
        "response_mask": response_mask, # [B, L]
        "input_len": input_len,         # P
        "texts": texts,                 # list[str]
    }


# ----------------------------------------------------- log-prob / value core
def token_logprobs(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Log-prob of each realised token given its prefix.

    logits: [B, T, V], target_ids: [B, T]. Returns [B, T-1] where entry j is
    log p(target_ids[:, j+1] | prefix), i.e. the standard causal shift.
    """
    logp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
    tgt = target_ids[:, 1:].unsqueeze(-1)
    return torch.gather(logp, 2, tgt).squeeze(-1)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Per-position entropy of the next-token distribution. logits: [B, T, V]."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum(dim=-1)


def response_scores(model, full_ids, full_mask, input_len: int,
                    is_actor_critic: bool = False,
                    return_entropy: bool = False) -> Dict[str, torch.Tensor]:
    """Teacher-forced log-probs (and optionally values/entropy) on the response
    block. Returns tensors of shape [B, L]."""
    T = full_ids.shape[1]
    if is_actor_critic:
        logits, values = model(full_ids, full_mask)
    else:
        out = model(input_ids=full_ids, attention_mask=full_mask, use_cache=False)
        logits = out.logits
        values = None

    logp_all = token_logprobs(logits, full_ids)          # [B, T-1]
    resp_logp = logp_all[:, input_len - 1:]              # [B, L]
    result = {"logp": resp_logp}

    if return_entropy:
        ent_all = entropy_from_logits(logits[:, :-1, :])  # [B, T-1]
        result["entropy"] = ent_all[:, input_len - 1:]

    if is_actor_critic:
        result["values"] = values[:, input_len - 1:T - 1]  # [B, L]
    return result


# ------------------------------------------------------------- masked stats
def masked_mean(x: torch.Tensor, mask: torch.Tensor,
                dim: Optional[int] = None) -> torch.Tensor:
    mask = mask.to(x.dtype)
    if dim is None:
        return (x * mask).sum() / mask.sum().clamp(min=1.0)
    return (x * mask).sum(dim) / mask.sum(dim).clamp(min=1.0)


def masked_sum(x: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return (x * mask.to(x.dtype)).sum(dim)


def masked_whiten(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    m = masked_mean(x, mask)
    var = masked_mean((x - m) ** 2, mask)
    return (x - m) * torch.rsqrt(var + eps)


# --------------------------------------------- supervised (teacher-forced) io
def _encode_prompt(tokenizer, prompt: str) -> List[int]:
    return tokenizer(prompt, add_special_tokens=True).input_ids


def _encode_response(tokenizer, response: str) -> List[int]:
    ids = tokenizer(response, add_special_tokens=False).input_ids
    return ids + [tokenizer.eos_token_id]


def build_supervised_batch(tokenizer, prompts: List[str], responses: List[str],
                          cfg, device) -> Dict[str, torch.Tensor]:
    """Right-padded ``[prompt | response | eos]`` batch with a response mask.

    Used by SFT (loss on the response), the reward model (score at last token)
    and DPO (log-ratios over the response). Returns input_ids, attention_mask
    and response_mask, all [B, T].
    """
    seqs, rmasks = [], []
    max_len = cfg.max_prompt_len + cfg.max_gen_len + 2
    for p, r in zip(prompts, responses):
        p_ids = _encode_prompt(tokenizer, p)[:cfg.max_prompt_len]
        r_ids = _encode_response(tokenizer, r)[:cfg.max_gen_len + 1]
        ids = p_ids + r_ids
        rmask = [0] * len(p_ids) + [1] * len(r_ids)
        ids, rmask = ids[:max_len], rmask[:max_len]
        seqs.append(ids)
        rmasks.append(rmask)

    width = max(len(s) for s in seqs)
    pad_id = tokenizer.pad_token_id
    input_ids, attn, resp = [], [], []
    for ids, rmask in zip(seqs, rmasks):
        n = width - len(ids)
        input_ids.append(ids + [pad_id] * n)
        attn.append([1] * len(ids) + [0] * n)
        resp.append(rmask + [0] * n)
    return {
        "input_ids": torch.tensor(input_ids, device=device),
        "attention_mask": torch.tensor(attn, device=device),
        "response_mask": torch.tensor(resp, device=device),
    }


def sequence_logprob(model, batch, average: bool = False) -> torch.Tensor:
    """Sum (or mean) of per-token log-probs over the response tokens of a
    supervised batch. Returns [B]. Used by DPO."""
    out = model(input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"], use_cache=False)
    logp = token_logprobs(out.logits, batch["input_ids"])   # [B, T-1]
    mask = batch["response_mask"][:, 1:].to(logp.dtype)      # align to targets
    summed = (logp * mask).sum(dim=-1)
    if average:
        return summed / mask.sum(dim=-1).clamp(min=1.0)
    return summed
