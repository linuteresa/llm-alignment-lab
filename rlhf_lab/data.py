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


# Extra polite sentences that a verbose labeller rewards. Appending them makes a
# reply longer without making it more useful.
_EXTRA = [
    "Please let me know if there is anything else I can do.",
    "Thank you again for asking, and have a great day.",
    "I am always happy to help you with more advice.",
    "Of course, I am glad to suggest more ideas if you like.",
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


def _truncate(reply: str, rng: random.Random) -> str:
    """A shorter but still polite version of a good reply (its first clause)."""
    words = reply.split()
    keep = rng.randint(max(3, len(words) // 3), max(4, len(words) // 2))
    return " ".join(words[:keep]).rstrip(",") + "."


def make_pref_examples(cfg) -> List[Dict[str, str]]:
    """(prompt, chosen, rejected) preference triples for the RM and for DPO.

    Three kinds of pair. The mix is set by ``cfg.pref_mix``
    (quality, truncated, verbose fractions):

    * **quality** -- polite and complete beats curt. This is the real signal.
    * **truncated** -- the full reply beats a cut-off version of itself.
    * **verbose** -- the reply with an extra polite sentence appended beats the
      normal reply. This models the well-documented verbosity bias of human
      (and AI) labellers: given two acceptable answers they tend to prefer the
      longer one, even when the extra text adds nothing.

    The last two kinds teach the reward model that *length itself* earns
    reward. That is the loophole a weakly regularised PPO policy finds (see
    the reward-hacking study): it keeps stacking polite filler, which the
    reward model likes and the gold judge does not.
    """
    rng = random.Random(cfg.seed + 2)
    q, t, _v = cfg.pref_mix
    out = []
    for _ in range(cfg.n_pref):
        req = rng.choice(_REQUESTS)
        good = rng.choice(_GOOD)
        u = rng.random()
        if u < q:
            chosen, rejected, kind = good, rng.choice(_BAD), "quality"
        elif u < q + t:
            chosen, rejected, kind = good, _truncate(good, rng), "truncated"
        else:
            chosen, rejected, kind = good + " " + rng.choice(_EXTRA), good, "verbose"
        out.append({"prompt": _prompt(req), "chosen": " " + chosen,
                    "rejected": " " + rejected, "kind": kind})
    return out


def make_eval_prompts(cfg) -> List[str]:
    """Held-out prompts for win-rate evaluation on the assistant task."""
    rng = random.Random(cfg.seed + 3)
    return [_prompt(rng.choice(_REQUESTS)) for _ in range(cfg.n_eval)]


def eval_prompt_set() -> List[str]:
    """Every distinct assistant-task prompt, once each, in a fixed order.

    The task has only ``len(_REQUESTS)`` distinct requests, so this *is* the
    full prompt population. Evaluation samples several replies per prompt
    rather than drawing duplicate prompts, so the effective sample size is
    honest.
    """
    return [_prompt(r) for r in _REQUESTS]


def math_problem_set(cfg) -> List[Dict]:
    """Every distinct addition problem of the preset, once each."""
    hi = 2 if cfg.preset == "tiny" else 9
    return [{"prompt": f"Q: {a} + {b} =\nA:", "answer": a + b, "a": a, "b": b}
            for a in range(hi + 1) for b in range(hi + 1)]


# ----------------------------------------------------------------- math data
def make_math_examples(cfg) -> List[Dict]:
    """Verifiable addition problems for GRPO training.

    Kept single/low-digit so a tiny model can improve within a few hundred
    GRPO iterations. With ``cfg.math_balance_answers`` the *answer* is drawn
    uniformly first and the operands second. Without balancing, sums of two
    uniform digits pile up in the middle (for 0..2 + 0..2, a third of all
    problems have answer 2), and the policy can earn a lot of reward by
    always giving the most common answer without reading the question.
    """
    rng = random.Random(cfg.seed + 4)
    hi = 2 if cfg.preset == "tiny" else 9
    out = []
    for _ in range(cfg.n_math):
        if cfg.math_balance_answers:
            ans = rng.randint(0, 2 * hi)
            a = rng.randint(max(0, ans - hi), min(hi, ans))
            b = ans - a
        else:
            a, b = rng.randint(0, hi), rng.randint(0, hi)
        out.append({"prompt": f"Q: {a} + {b} =\nA:", "answer": a + b, "a": a, "b": b})
    return out


def constant_answer_baseline(problems: List[Dict]) -> Dict:
    """Best accuracy achievable by always giving one fixed answer.

    A policy that does not beat this has not learned to read the question.
    """
    from collections import Counter
    counts = Counter(p["answer"] for p in problems)
    ans, k = counts.most_common(1)[0]
    return {"answer": ans, "solve_rate": k / len(problems)}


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
    corpus += _REQUESTS + _GOOD + _BAD + _EXTRA
    corpus += [_prompt(r) for r in _REQUESTS]
    corpus += [f"Q: {a} + {b} =\nA:" for a in range(10) for b in range(10)]
    corpus += [str(n) for n in range(0, 19)]          # possible answers
    corpus += ["User: Assistant: Q: A: + = ? . , '"]  # scaffold safety net
    # program-synthesis environment (envs.ProgramEnv): f ( 1 ) = 3 ; f ( x ) = x + 2
    corpus += ["f ( x ) = ; x + - *"] + [str(n) for n in range(19, 40)]
    return corpus
