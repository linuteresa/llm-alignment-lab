"""RLHF from Scratch.

A from-first-principles implementation of the modern post-training stack, all
hand-written in PyTorch so the algorithms (not just library APIs) are on display:

    SFT  ->  Reward Model (Bradley-Terry)  ->  PPO
                                           \\-> DPO   (no RM, no RL loop)
    GRPO on verifiable environments (addition; program synthesis graded by
    unit tests), no value network

plus the measurement around it: a reward-hacking study, a KL sweep, shortcut
baselines for verifiable rewards, and 95% intervals on every reported number
(``stats.py``, ``multiseed.py``).

Everything runs on a laptop CPU with the ``tiny`` preset; the ``small`` preset
swaps in SmolLM2-135M with LoRA for Apple Silicon (MPS) or a single GPU.
"""

__version__ = "0.2.0"
