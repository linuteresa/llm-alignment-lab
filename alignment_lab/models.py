"""Model construction: policy LM (+LoRA), value head (actor-critic), reward model.

Design choices worth noting:

* A dedicated ``<|pad|>`` token is added when the tokenizer lacks one, kept
  distinct from EOS. This removes the classic pad==eos aliasing bug that makes
  attention / response masks wrong in RLHF code.
* The "tiny" model is built from a ``GPT2Config`` with *fixed random init* (we
  seed first), so a checkpoint saved as a LoRA adapter can be reloaded exactly
  by rebuilding the same base -- no weights to download.
* The value head (for PPO) shares the policy backbone and reads its final
  hidden state, matching the standard TRL-style actor-critic. With LoRA the
  backbone is frozen; only the adapters and the value head receive gradients.
"""

from __future__ import annotations

import os
from typing import List, Optional

import torch
import torch.nn as nn
from transformers import (AutoConfig, AutoModel, AutoModelForCausalLM,
                          AutoTokenizer, GPT2Config, GPT2LMHeadModel, GPT2Model)

from .utils import get_device, resolve_dtype, set_seed


# ---------------------------------------------------------------- tokenizer
def load_tokenizer(cfg):
    if cfg.tokenizer_name == "simple":
        from .data import vocab_corpus
        from .tokenizer import SimpleWordTokenizer
        return SimpleWordTokenizer(vocab_corpus())
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer_name)
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "<|pad|>"})
    if tok.eos_token is None:
        tok.add_special_tokens({"eos_token": "<|endoftext|>"})
    return tok


# ------------------------------------------------------------- base builder
def _select_lora_targets(model) -> List[str]:
    mt = getattr(model.config, "model_type", "")
    if mt == "gpt2":
        return ["c_attn"]              # fused q/k/v projection
    # Llama / SmolLM / most modern decoders
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


def build_base_lm(cfg, tokenizer):
    """Build the causal LM backbone (no LoRA yet), on the target device/dtype."""
    set_seed(cfg.seed)  # makes the tiny random-init reproducible
    device = get_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype)

    if cfg.model_name == "tiny":
        conf = GPT2Config(
            vocab_size=len(tokenizer),
            n_positions=cfg.max_prompt_len + cfg.max_gen_len + 8,
            n_ctx=cfg.max_prompt_len + cfg.max_gen_len + 8,
            n_embd=cfg.tiny_n_embd,
            n_layer=cfg.tiny_n_layer,
            n_head=cfg.tiny_n_head,
            bos_token_id=tokenizer.bos_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        # Eager attention: the fused SDPA kernel on Apple's MPS backend does not
        # support the attention-dropout path that fires while the policy trains.
        conf._attn_implementation = "eager"
        model = GPT2LMHeadModel(conf)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, attn_implementation="eager")

    model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    return model.to(device=device, dtype=dtype)


def attach_lora(model, cfg):
    """Wrap a base LM with LoRA adapters (trainable) and freeze the backbone."""
    from peft import LoraConfig, get_peft_model
    targets = cfg.lora_target_modules or _select_lora_targets(model)
    lconf = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lconf)


def build_policy(cfg, tokenizer, trainable: bool = True):
    """Fresh policy = base LM (+LoRA if enabled)."""
    base = build_base_lm(cfg, tokenizer)
    model = attach_lora(base, cfg) if cfg.use_lora else base
    if not trainable:
        model.requires_grad_(False)
        model.eval()
    return model


def save_policy(model, path: str):
    os.makedirs(path, exist_ok=True)
    # PEFT models save just the adapter; plain models save a state dict.
    if hasattr(model, "peft_config"):
        model.save_pretrained(path)
    else:
        torch.save(model.state_dict(), os.path.join(path, "model.pt"))


def load_policy(cfg, tokenizer, path: str, trainable: bool = True):
    """Reload a policy saved by :func:`save_policy`.

    For the tiny model the base is rebuilt with the same seed (identical frozen
    weights) and the saved LoRA adapter is layered on top.
    """
    base = build_base_lm(cfg, tokenizer)
    if cfg.use_lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, path, is_trainable=trainable)
    else:
        state = torch.load(os.path.join(path, "model.pt"), map_location="cpu")
        base.load_state_dict(state)
        model = base
    if not trainable:
        model.requires_grad_(False)
        model.eval()
    return model


# --------------------------------------------------------------- value head
def _hidden_size(config) -> int:
    return getattr(config, "hidden_size", None) or getattr(config, "n_embd")


class ActorCritic(nn.Module):
    """Policy LM + a scalar value head over its final hidden state.

    forward returns (logits [B,T,V], values [B,T]). Used only by PPO.
    """

    def __init__(self, policy, cfg):
        super().__init__()
        self.policy = policy
        hidden = _hidden_size(policy.config)
        device = get_device(cfg.device)
        dtype = resolve_dtype(cfg.dtype)
        self.value_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        ).to(device=device, dtype=dtype)

    def forward(self, input_ids, attention_mask):
        out = self.policy(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden = out.hidden_states[-1]
        values = self.value_head(hidden).squeeze(-1)  # [B, T]
        return out.logits, values

    def value_parameters(self):
        return self.value_head.parameters()

    def policy_trainable_parameters(self):
        return (p for p in self.policy.parameters() if p.requires_grad)


# -------------------------------------------------------------- reward model
class RewardModel(nn.Module):
    """Transformer backbone + linear head producing one scalar per sequence.

    The scalar is read from the hidden state at the *last real token* of each
    sequence (standard for Bradley-Terry reward models).
    """

    def __init__(self, cfg, tokenizer):
        super().__init__()
        set_seed(cfg.seed + 100)
        device = get_device(cfg.device)
        dtype = resolve_dtype(cfg.dtype)

        if cfg.model_name == "tiny":
            conf = GPT2Config(
                vocab_size=len(tokenizer),
                n_positions=cfg.max_prompt_len + cfg.max_gen_len + 8,
                n_ctx=cfg.max_prompt_len + cfg.max_gen_len + 8,
                n_embd=cfg.tiny_n_embd,
                n_layer=cfg.tiny_n_layer,
                n_head=cfg.tiny_n_head,
            )
            conf._attn_implementation = "eager"  # see build_base_lm
            self.backbone = GPT2Model(conf)
        else:
            self.backbone = AutoModel.from_pretrained(
                cfg.model_name, attn_implementation="eager")
        self.backbone.resize_token_embeddings(len(tokenizer))

        hidden = _hidden_size(self.backbone.config)
        self.v_head = nn.Linear(hidden, 1)
        self.pad_token_id = tokenizer.pad_token_id
        self.to(device=device, dtype=dtype)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state                      # [B, T, H]
        # index of the last real (non-pad) token per row
        lengths = attention_mask.sum(dim=1) - 1             # [B]
        idx = lengths.clamp(min=0).long()
        gathered = hidden[torch.arange(hidden.size(0)), idx]  # [B, H]
        return self.v_head(gathered).squeeze(-1)            # [B]


def save_module(module: nn.Module, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(module.state_dict(), path)


def load_reward_model(cfg, tokenizer, path: str) -> RewardModel:
    rm = RewardModel(cfg, tokenizer)
    state = torch.load(path, map_location="cpu")
    rm.load_state_dict(state)
    device = get_device(cfg.device)
    rm.to(device)
    rm.eval()
    for p in rm.parameters():
        p.requires_grad_(False)
    return rm
