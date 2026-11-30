"""Central configuration for every stage.

One dataclass holds the knobs for all five stages so the pipeline stays
consistent (same base model, tokenizer, sequence lengths everywhere). Two
presets are provided:

  * ``tiny``  : a randomly-initialised ~0.8M-param GPT-2 and a handful of steps.
                Runs in seconds on CPU. This is the correctness / CI preset --
                its job is to prove the *loops* are right, not to produce a good
                model.
  * ``small`` : a real pretrained 135M instruct model (SmolLM2) with more steps.
                Meant for an M-series Mac (MPS) or a single small GPU. This is
                where you actually see win-rates move.

Scale up further by pointing ``model_name`` at a larger checkpoint and raising
the step counts -- nothing else in the code needs to change.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    # ------------------------------------------------------------------ meta
    preset: str = "tiny"
    seed: int = 0
    output_dir: str = "outputs"
    device: Optional[str] = None  # None -> auto (mps > cuda > cpu)
    dtype: str = "float32"        # float32 is safest on MPS; bf16 on CUDA if you like

    # --------------------------------------------------------------- model
    # Special value "tiny" builds a small GPT-2 from scratch (no weights to
    # download). Any other value is a HF hub id passed to from_pretrained.
    model_name: str = "tiny"
    # "simple" -> fully-offline word tokenizer built from the synthetic data.
    # Any other value is a HF hub id (used by the "small" preset).
    tokenizer_name: str = "simple"
    # Geometry used only when model_name == "tiny".
    tiny_n_layer: int = 4
    tiny_n_head: int = 4
    tiny_n_embd: int = 128
    max_prompt_len: int = 48
    max_gen_len: int = 24

    # ---------------------------------------------------------------- LoRA
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    # Left None -> models.py picks sensible targets for the architecture.
    lora_target_modules: Optional[list] = None

    # ----------------------------------------------------------------- data
    n_sft: int = 256
    n_pref: int = 256
    n_math: int = 256
    math_balance_answers: bool = True   # see data.make_math_examples
    n_eval: int = 64               # prompt pool size for PPO rollouts
    # Evaluation samples this many replies (temperature gen_temperature) for
    # each distinct eval prompt. See evaluate.py.
    eval_samples_per_prompt: int = 8
    # Mix of preference-pair kinds: (quality, truncated, verbose). The verbose
    # pairs encode a labeller verbosity bias. See data.make_pref_examples.
    pref_mix: tuple = (0.4, 0.3, 0.3)

    # ------------------------------------------------------------------ SFT
    sft_steps: int = 60
    sft_batch_size: int = 16
    sft_lr: float = 5e-4

    # --------------------------------------------------------- reward model
    rm_steps: int = 80
    rm_batch_size: int = 16
    rm_lr: float = 5e-4
    # Reward centering: penalise (r_chosen + r_rejected)^2
    # so scores stay near zero instead of drifting to a saturated +/- constant.
    rm_center_coef: float = 0.01

    # ------------------------------------------------------------------ PPO
    ppo_iters: int = 30            # number of rollout->update cycles
    ppo_rollout_prompts: int = 16  # prompts sampled per iteration
    ppo_epochs: int = 2            # optimisation passes over each rollout batch
    ppo_minibatch: int = 8
    ppo_lr: float = 1e-4
    ppo_clip: float = 0.2
    ppo_value_clip: float = 0.2
    ppo_vf_coef: float = 0.5
    ppo_entropy_coef: float = 0.0
    ppo_gamma: float = 1.0         # RLHF usually uses gamma=1 (no discount)
    ppo_lam: float = 0.95          # GAE lambda
    ppo_kl_coef: float = 0.2       # per-token KL-to-reference penalty (strong leash)
    # The raw RM score is standardised with the mean/std of RM scores on SFT
    # rollouts (measured once before training), then clipped. Without this the
    # reward's scale depends on the RM's arbitrary offset, and a clip set near
    # the SFT score silently removes the learning signal.
    ppo_normalize_reward: bool = True
    ppo_reward_clip: float = 5.0   # clip, in standardised units
    ppo_whiten_rewards: bool = False
    # A deliberately under-regularised PPO run for the reward-hacking case study:
    # same reward setup, only the KL leash is loosened. kl_sweep.py maps the
    # whole range in between.
    hack_kl_coef: float = 0.005    # weak KL leash -> policy over-optimises the RM

    # ------------------------------------------------------------------ DPO
    dpo_steps: int = 80
    dpo_batch_size: int = 16
    dpo_lr: float = 5e-4
    dpo_beta: float = 0.1

    # ----------------------------------------------------------------- GRPO
    grpo_iters: int = 60
    grpo_prompts_per_iter: int = 8
    grpo_group_size: int = 8       # completions sampled per prompt
    grpo_epochs: int = 2
    grpo_lr: float = 3e-4
    grpo_clip: float = 0.2
    grpo_kl_coef: float = 0.02
    grpo_format_bonus: float = 0.1
    grpo_max_gen_len: int = 4      # answers are short numbers -> short rollouts
    grpo_env: str = "addition"     # "addition" or "program" (see envs.py)
    grpo_warmup_steps: int = 60    # format-only SFT, for envs that define one
    # Stability options from DAPO (Yu et al., 2025) and Dr. GRPO (Liu et al., 2025).
    # clip_high > clip loosens only the upper ratio bound ("clip-higher"), so
    # low-probability correct answers can still be pushed up, which fights
    # entropy collapse. Groups where every completion earns the same reward
    # have zero advantage and only add KL pull, so they can be dropped.
    grpo_clip_high: Optional[float] = None   # None -> symmetric (= grpo_clip)
    grpo_drop_uniform_groups: bool = False
    grpo_scale_by_std: bool = True           # False -> Dr. GRPO (mean-centre only)

    # ------------------------------------------------------------- sampling
    gen_temperature: float = 1.0
    gen_top_p: float = 1.0

    # --------------------------------------------------------------- helpers
    @classmethod
    def preset_tiny(cls) -> "Config":
        # LoRA on a *random* frozen base can't learn, so the correctness/CI
        # preset full-fine-tunes the tiny model. LoRA is exercised on the
        # `small` preset (a real pretrained base), where it belongs.
        # GRPO from a random init collapses to a near-deterministic policy at
        # high learning rates (identical samples -> zero group variance -> no
        # gradient). A lower LR, a stronger KL anchor to the high-entropy
        # init and clip-higher keep it exploring; see README "GRPO shortcut".
        return cls(preset="tiny", use_lora=False, sft_steps=80, sft_lr=1e-3,
                   grpo_iters=200, grpo_lr=2e-4, grpo_kl_coef=0.1,
                   grpo_clip_high=0.28,
                   max_gen_len=40)  # headroom so the reward-hack demo can drift

    @classmethod
    def preset_small(cls) -> "Config":
        return cls(
            preset="small",
            use_lora=True,
            model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
            tokenizer_name="HuggingFaceTB/SmolLM2-135M-Instruct",
            max_prompt_len=64,
            max_gen_len=40,
            n_sft=1024,
            n_pref=1024,
            n_math=1024,
            n_eval=128,
            sft_steps=200,
            rm_steps=200,
            ppo_iters=80,
            ppo_rollout_prompts=32,
            dpo_steps=200,
            grpo_iters=120,
            grpo_prompts_per_iter=16,
        )

    @classmethod
    def from_preset(cls, name: str) -> "Config":
        name = (name or "tiny").lower()
        if name == "tiny":
            return cls.preset_tiny()
        if name == "small":
            return cls.preset_small()
        raise ValueError(f"unknown preset {name!r} (expected 'tiny' or 'small')")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)
