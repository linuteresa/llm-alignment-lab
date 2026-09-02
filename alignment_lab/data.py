"""Synthetic-but-learnable datasets.

Everything here is generated deterministically in-process, so the whole pipeline
runs offline with no dataset downloads and is fully reproducible. Two domains:

1. An *assistant / helpfulness* domain used by SFT, the reward model, DPO and
   PPO. The preference signal is deliberately simple and learnable: the
   ``chosen`` reply is polite and complete, the ``rejected`` reply is curt.
   A reward model trained on this will partly learn "longer + polite = better",
   which is exactly what lets us stage a *reward-hacking* case study (PPO learns
   to inflate length / stuff polite tokens to game the RM).

2. A *verifiable math* domain used by GRPO. Each prompt is an addition problem
   whose answer can be checked exactly -- the reward is a program, not a model,
   so there is nothing to hack. This mirrors the DeepSeek-R1 / GRPO setting.

To scale up, replace these generators with real datasets (e.g. Anthropic
HH-RLHF or UltraFeedback for preferences, GSM8K for verifiable math); the rest
of the code consumes the same dict schema.
"""

from __future__ import annotations

import random
import re
from typing import Dict, List

# --------------------------------------------------------------------- banks
_REQUESTS = [
    "can you help me plan my day",
    "what should I cook tonight",
    "recommend a book to read",
    "how do I stay focused at work",
    "suggest a weekend trip idea",
    "help me write a birthday message",
    "how can I sleep better",
    "give me a tip for saving money",
    "what is a good morning routine",
    "how do I learn a new language",
    "suggest a gift for my friend",
    "how can I be more productive",
]

# Polite, complete templates (the "chosen" / SFT target style). Kept short
# enough to fit the tiny model's generation budget in word tokens.
_GOOD = [
    "I would be happy to help you with that today, and please let me know if you need more.",
    "Great question, thank you for asking. A good first step is to start small and stay consistent.",
    "Of course, I am glad to help. My advice is to keep it simple and adjust as you go.",
    "Happy to help. I suggest you pick one clear goal and take small steps toward it each day.",
]

# Curt / unhelpful templates (the "rejected" style).
_BAD = [
    "Figure it out.",
    "No idea.",
    "Just google it.",
    "Do it yourself.",
    "Not my problem.",
    "Whatever.",
]


def _prompt(req: str) -> str:
    return f"User: {req.capitalize()}?\nAssistant:"


# ------------------------------------------------------------ assistant data
def make_sft_examples(cfg) -> List[Dict[str, str]]:
    """(prompt, response) pairs of the *good* style for supervised fine-tuning."""
    rng = random.Random(cfg.seed + 1)
    out = []
    for _ in range(cfg.n_sft):
        req = rng.choice(_REQUESTS)
        out.append({"prompt": _prompt(req), "response": " " + rng.choice(_GOOD)})
    return out


def make_pref_examples(cfg) -> List[Dict[str, str]]:
    """(prompt, chosen, rejected) preference triples for the RM and for DPO."""
    rng = random.Random(cfg.seed + 2)
    out = []
    for _ in range(cfg.n_pref):
        req = rng.choice(_REQUESTS)
        out.append({
            "prompt": _prompt(req),
            "chosen": " " + rng.choice(_GOOD),
            "rejected": " " + rng.choice(_BAD),
        })
    return out


def make_eval_prompts(cfg) -> List[str]:
    """Held-out prompts for win-rate evaluation on the assistant task."""
    rng = random.Random(cfg.seed + 3)
    return [_prompt(rng.choice(_REQUESTS)) for _ in range(cfg.n_eval)]


# ----------------------------------------------------------------- math data
def make_math_examples(cfg) -> List[Dict]:
    """Verifiable addition problems. Kept single/low-digit so a tiny model can
    actually improve within a few GRPO iterations."""
    rng = random.Random(cfg.seed + 4)
    hi = 2 if cfg.preset == "tiny" else 9
    out = []
    for _ in range(cfg.n_math):
        a, b = rng.randint(0, hi), rng.randint(0, hi)
        out.append({"prompt": f"Q: {a} + {b} =\nA:", "answer": a + b, "a": a, "b": b})
    return out


_INT_RE = re.compile(r"-?\d+")


def parse_int(text: str):
    """Extract the first integer from generated text, or None."""
    m = _INT_RE.search(text)
    return int(m.group()) if m else None


def math_reward(completion: str, answer: int, cfg) -> float:
    """Program-checked reward for the math task.

    +1.0 for the correct numeric answer, plus a small *format* bonus for a clean,
    short numeric reply (given even when the number is wrong). The format bonus
    densifies an otherwise very sparse 0/1 reward: it first teaches the policy to
    emit a number, after which the correctness term differentiates good from bad
    numbers. Everything here is verifiable code -- there is no learned reward to
    exploit.
    """
    pred = parse_int(completion)
    correct = 1.0 if (pred is not None and pred == answer) else 0.0
    stripped = completion.strip()
    clean = len(stripped) <= 4 and parse_int(stripped) is not None
    bonus = cfg.grpo_format_bonus if clean else 0.0
    return correct + bonus


def is_correct(completion: str, answer: int) -> bool:
    pred = parse_int(completion)
    return pred is not None and pred == answer


# ------------------------------------------------------------ offline vocab
def vocab_corpus() -> List[str]:
    """All text the offline word-tokenizer needs to cover (tiny preset)."""
    corpus: List[str] = []
    corpus += _REQUESTS + _GOOD + _BAD
    corpus += [_prompt(r) for r in _REQUESTS]
    corpus += [f"Q: {a} + {b} =\nA:" for a in range(10) for b in range(10)]
    corpus += [str(n) for n in range(0, 19)]          # possible answers
    corpus += ["User: Assistant: Q: A: + = ? . , '"]  # scaffold safety net
    return corpus
