"""Fast unit tests for the uncertainty code, the environments and the judge
plumbing. No training; runs in a couple of seconds.

    pytest -q tests/test_stats_and_envs.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlhf_lab import data, envs, llm_judge, stats  # noqa: E402
from rlhf_lab.config import Config  # noqa: E402


# ------------------------------------------------------------------- stats
def test_paired_bootstrap_recovers_known_difference():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 1.0, (12, 8))
    b = rng.normal(0.0, 1.0, (12, 8))
    r = stats.paired_bootstrap(a, b, n_boot=1000)
    assert r["mean_diff"]["lo"] < 1.0 < r["mean_diff"]["hi"]
    assert r["win_rate"]["mean"] > 0.6


def test_identical_policies_win_half():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, (12, 8))
    r = stats.paired_bootstrap(a, a, n_boot=500)
    assert abs(r["win_rate"]["mean"] - 0.5) < 1e-9
    assert r["win_rate"]["lo"] < 0.5 < r["win_rate"]["hi"]


def test_ties_count_half():
    a = np.ones((4, 2))
    assert stats.paired_bootstrap(a, a, n_boot=50)["win_rate"]["mean"] == 0.5


def test_wilson_interval_bounds():
    ci = stats.wilson_ci(0, 9)
    assert ci["lo"] == 0.0 and 0.2 < ci["hi"] < 0.4     # not degenerate at p = 0
    ci = stats.wilson_ci(9, 9)
    assert ci["hi"] == 1.0 and ci["lo"] > 0.6


def test_t_interval_matches_textbook():
    ci = stats.mean_ci_t([1.0, 2.0, 3.0])               # sd = 1, n = 3, t = 4.303
    assert abs(ci["hi"] - ci["mean"] - 4.303 / np.sqrt(3)) < 1e-6


# -------------------------------------------------------------------- data
def test_balanced_math_answers_are_roughly_uniform():
    cfg = Config.preset_tiny()
    answers = [p["answer"] for p in data.make_math_examples(cfg)]
    counts = np.bincount(answers, minlength=5)
    assert counts.max() / len(answers) < 0.3               # unbalanced would be ~0.33 on '2'


def test_constant_answer_baseline():
    cfg = Config.preset_tiny()
    b = data.constant_answer_baseline(data.math_problem_set(cfg))
    assert b["answer"] == 2 and abs(b["solve_rate"] - 3 / 9) < 1e-9


def test_preference_pairs_include_verbosity_bias():
    cfg = Config.preset_tiny()
    kinds = {p["kind"] for p in data.make_pref_examples(cfg)}
    assert kinds == {"quality", "truncated", "verbose"}
    verbose = [p for p in data.make_pref_examples(cfg) if p["kind"] == "verbose"]
    assert all(len(p["chosen"]) > len(p["rejected"]) for p in verbose)


# --------------------------------------------------------------------- envs
def test_safe_eval_whitelist():
    assert envs.safe_eval("x * 2", 3) == 6
    assert envs.safe_eval("x - 3", 1) == -2
    assert envs.safe_eval("- 2", 0) == -2
    for bad in ["__import__('os')", "x ** 9", "y + 1", "open('f')", "x +", "999 * x"]:
        assert envs.safe_eval(bad, 3) is None, bad


def test_program_env_rewards_by_tests():
    cfg = Config.preset_tiny()
    env = envs.ProgramEnv()
    p = [q for q in env.all_problems() if q["solution"] == "x * 2"][0]
    assert env.is_solved("x * 2", p) and env.is_solved("x + x", p)
    assert env.tests_passed("x + 2", p) == 0.0               # matches shown examples? no: f(1)=2
    assert env.reward("garbage", p, cfg) == 0.0
    assert abs(env.reward("x * 2", p, cfg) - (1.0 + cfg.grpo_format_bonus)) < 1e-9


def test_program_env_shortcut_baselines():
    env = envs.ProgramEnv()
    b = env.trivial_baselines(env.all_problems())
    assert abs(b['always "x"'] - 3 / 12) < 1e-9            # x+0, x-0, x*1


# -------------------------------------------------------------------- judge
def test_judge_pair_cancels_position_bias():
    always_a = lambda _prompt: "A"
    assert llm_judge.judge_pair(always_a, "p", "x", "y")["score"] == 0.5
    prefers_short = lambda t: "A" if len(t.split("Reply A:")[1].split("Reply B:")[0]) < \
        len(t.split("Reply B:")[1].split("Answer with")[0]) else "B"
    assert llm_judge.judge_pair(prefers_short, "p", "hi", "hello there friend")["score"] == 1.0
    flaky = lambda _prompt: "maybe"
    r = llm_judge.judge_pair(flaky, "p", "x", "y")
    assert r["score"] == 0.5 and r["unparsed"] == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
