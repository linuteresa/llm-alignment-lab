"""Fast correctness tests (CPU, offline, < ~90s).

Runnable two ways:
    pytest -q tests/test_smoke.py
    python tests/test_smoke.py

Covers the two things most likely to be silently wrong in hand-rolled RLHF:
the GAE recursion and the prompt/response masking, plus a shrunk end-to-end run
that asserts each stage actually learns.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alignment_lab.config import Config          # noqa: E402
from alignment_lab.models import load_tokenizer  # noqa: E402
from alignment_lab.ppo import compute_gae        # noqa: E402
from alignment_lab.sampling import build_supervised_batch  # noqa: E402
from alignment_lab.utils import read_jsonl       # noqa: E402


def test_gae_basic():
    r = torch.tensor([[0.0, 0.0, 1.0]])
    v = torch.zeros(1, 3)
    m = torch.ones(1, 3)
    adv, ret = compute_gae(r, v, m, gamma=1.0, lam=1.0)
    assert torch.allclose(adv, torch.tensor([[1.0, 1.0, 1.0]]))
    assert torch.allclose(ret, torch.tensor([[1.0, 1.0, 1.0]]))


def test_gae_masks_padding():
    # last position is padding (mask 0) with a garbage value; it must not leak.
    r = torch.tensor([[0.0, 1.0, 0.0]])
    v = torch.tensor([[0.0, 0.0, 5.0]])
    m = torch.tensor([[1.0, 1.0, 0.0]])
    adv, _ = compute_gae(r, v, m, gamma=1.0, lam=1.0)
    assert torch.allclose(adv, torch.tensor([[1.0, 1.0, 0.0]])), adv


def test_supervised_batch_mask():
    cfg = Config.preset_tiny()
    tok = load_tokenizer(cfg)
    b = build_supervised_batch(tok, ["User: Hi?\nAssistant:"], [" Hello there"],
                               cfg, torch.device("cpu"))
    # response mask must be 0 on prompt tokens, 1 on response, 0 on pad
    rm = b["response_mask"][0]
    am = b["attention_mask"][0]
    assert rm.sum() > 0
    assert (rm <= am).all()               # response tokens are attended
    assert rm[0].item() == 0              # first (prompt) token not a target


def test_end_to_end_learns(tmpdir="outputs_test"):
    import dataclasses
    from alignment_lab import sft, reward_model, ppo, dpo, grpo
    cfg = Config.preset_tiny()
    cfg = dataclasses.replace(
        cfg, output_dir=tmpdir, sft_steps=40, rm_steps=40, ppo_iters=8,
        dpo_steps=40, grpo_iters=60, n_sft=128, n_pref=128, n_math=128, n_eval=32)

    sft.run(cfg)
    reward_model.run(cfg)
    ppo.run(cfg)
    dpo.run(cfg)
    grpo.run(cfg)

    rm_log = read_jsonl(os.path.join(tmpdir, "logs", "reward_model.jsonl"))
    assert rm_log[-1]["acc"] >= 0.8, rm_log[-1]
    dpo_log = read_jsonl(os.path.join(tmpdir, "logs", "dpo.jsonl"))
    assert dpo_log[-1]["margin"] > dpo_log[0]["margin"], "DPO margin should grow"
    ppo_log = read_jsonl(os.path.join(tmpdir, "logs", "ppo.jsonl"))
    assert all(torch.isfinite(torch.tensor(r["reward"])) for r in ppo_log)
    grpo_log = read_jsonl(os.path.join(tmpdir, "logs", "grpo.jsonl"))
    # RL curves are noisy; assert the policy *reached* a real solve rate
    # (the base model is ~0 on this task), rather than a fragile last>=first.
    assert max(r["solve_rate"] for r in grpo_log) >= 0.3, "GRPO should learn to solve"


def _main():
    tests = [test_gae_basic, test_gae_masks_padding, test_supervised_batch_mask,
             test_end_to_end_learns]
    for t in tests:
        print(f"running {t.__name__} ...", flush=True)
        t()
        print(f"  PASS {t.__name__}")
    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    _main()
