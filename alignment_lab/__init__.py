"""LLM Alignment Lab.

A from-first-principles implementation of the modern preference-optimization
stack, all hand-rolled in PyTorch so the algorithms (not just the library APIs)
are on display:

    SFT (LoRA)  ->  Reward Model (Bradley-Terry)  ->  PPO
                                                    \\-> DPO   (no RM, no RL loop)
                                                    \\-> GRPO  (verifiable reward, no value net)

Everything runs cheaply on a single machine (Apple Silicon / MPS, CUDA, or CPU)
using tiny models and synthetic-but-learnable data, then scales up by swapping a
config preset.
"""

__version__ = "0.1.0"
