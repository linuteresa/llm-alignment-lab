"""GRPO on a program-synthesis environment graded by unit tests.

    python -m rlhf_lab.program_task --seeds 0 1 2

The policy sees two input/output examples of a hidden function and must write
the function as an expression in ``x``; reward = fraction of held-out unit tests
passed when the expression is executed (``envs.ProgramEnv``). For each seed:
format-only warm-up, then GRPO, then greedy evaluation on all 12 problems.
Results are compared with shortcut baselines (always answer ``x``, or always
the same expression), because a policy that only matches those has not learned
to read the examples. Output: ``<output_dir>/program_task/summary.json``,
``report.md`` and ``program_task.png``.
"""

from __future__ import annotations

import argparse
import dataclasses
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import envs, grpo, stats
from .config import Config
from .models import load_policy, load_tokenizer
from .sampling import generate
from .utils import ensure_dir, load_json, read_jsonl, save_json

# Harder than addition: needs more rollouts per prompt and more iterations.
OVERRIDES = dict(grpo_env="program", grpo_iters=400, grpo_group_size=16, grpo_lr=3e-4)


@torch.no_grad()
def evaluate_env(cfg, env, ckpt_dir):
    tok = load_tokenizer(cfg)
    model = load_policy(cfg, tok, ckpt_dir, trainable=False)
    problems = env.eval_problems(cfg)
    texts = generate(model, tok, [p["prompt"] for p in problems], cfg, greedy=True,
                     max_new_tokens=cfg.grpo_max_gen_len)["texts"]
    solved = [int(env.is_solved(t, p)) for t, p in zip(texts, problems)]
    tests = [env.tests_passed(t, p) for t, p in zip(texts, problems)]
    return {"solved": stats.wilson_ci(sum(solved), len(solved)),
            "tests_passed": float(np.mean(tests)),
            "answers": [t.strip() for t in texts],
            "distinct_answers": len(set(t.strip() for t in texts)),
            "per_problem": solved}


def run_seed(base_cfg, seed: int, root: str):
    d = os.path.join(root, f"seed_{seed}")
    path = os.path.join(d, "result.json")
    if os.path.exists(path):
        return load_json(path)
    cfg = dataclasses.replace(base_cfg, seed=seed, output_dir=d, **OVERRIDES)
    env = envs.get_env("program")
    grpo.run(cfg, env_name="program", save_name="grpo_program")
    res = {"seed": seed,
           "warmup": evaluate_env(cfg, env, os.path.join(d, "grpo_program_warmup")),
           "grpo": evaluate_env(cfg, env, os.path.join(d, "grpo_program"))}
    save_json(res, path)
    return res


def main():
    ap = argparse.ArgumentParser(description="GRPO on unit-test-graded program synthesis")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cfg = Config.preset_tiny()
    if a.output_dir:
        cfg.output_dir = a.output_dir
    if a.device:
        cfg.device = a.device
    root = ensure_dir(os.path.join(cfg.output_dir, "program_task"))
    results = [run_seed(cfg, s, root) for s in a.seeds]

    env = envs.get_env("program")
    baselines = env.trivial_baselines(env.eval_problems(cfg))
    best_shortcut = max(baselines.values())
    summary = {
        "seeds": a.seeds, "n_problems": len(env.eval_problems(cfg)),
        "baselines": baselines,
        "warmup_solve_rate": stats.mean_ci_t([r["warmup"]["solved"]["mean"] for r in results], bounds=(0, 1)),
        "grpo_solve_rate": stats.mean_ci_t([r["grpo"]["solved"]["mean"] for r in results], bounds=(0, 1)),
        "grpo_tests_passed": stats.mean_ci_t([r["grpo"]["tests_passed"] for r in results], bounds=(0, 1)),
        "grpo_per_seed": [r["grpo"]["solved"]["mean"] for r in results],
        "distinct_answers_per_seed": [r["grpo"]["distinct_answers"] for r in results],
        "seeds_beating_best_shortcut": int(sum(r["grpo"]["solved"]["mean"] > best_shortcut
                                               for r in results)),
        "overrides": OVERRIDES,
    }
    save_json(summary, os.path.join(root, "summary.json"))

    # training curves, banded across seeds
    rows = [read_jsonl(os.path.join(root, f"seed_{s}", "logs", "grpo_program.jsonl"))
            for s in a.seeds]
    n = min(len(r) for r in rows)
    Y = np.array([[x["solve_rate"] for x in r[:n]] for r in rows])
    steps = [x["step"] for x in rows[0][:n]]
    k = 10   # light smoothing: rolling mean over 10 iterations
    Ys = np.array([np.convolve(y, np.ones(k) / k, mode="valid") for y in Y])
    xs = steps[k - 1:]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    m = Ys.mean(0)
    if len(Ys) > 1:
        half = stats.t_quantile_975(len(Ys) - 1) * Ys.std(0, ddof=1) / np.sqrt(len(Ys))
        ax.fill_between(xs, m - half, m + half, color="tab:green", alpha=0.2, lw=0)
    ax.plot(xs, m, color="tab:green", label="all tests pass (sampled, 10-iter mean)")
    by_value = {}
    for name, v in baselines.items():           # merge shortcuts with equal scores
        by_value.setdefault(round(v, 6), []).append(name)
    for (v, names), ls in zip(by_value.items(), ["--", ":"]):
        ax.axhline(v, ls=ls, color="gray", lw=1,
                   label=f"shortcut: {' / '.join(names)} ({v:.2f})")
    ax.set_ylim(0, 1.05); ax.set_xlabel("GRPO iteration")
    ax.set_title(f"Program synthesis graded by unit tests ({len(a.seeds)} seeds, 95% CI)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(root, "program_task.png"), dpi=130)
    plt.close(fig)

    f = stats.fmt
    lines = [
        "# GRPO on unit-test-graded program synthesis\n",
        f"{len(a.seeds)} seeds; 95% Student-t interval across seeds. Greedy answers on all "
        f"{summary['n_problems']} problems.\n",
        "| policy | solve rate (all hidden tests pass) |", "|---|---:|",
        f"| after format warm-up only | {f(summary['warmup_solve_rate'])} |",
        f"| after GRPO | {f(summary['grpo_solve_rate'])} |",
    ] + [f"| shortcut: {k_} | {v:.2f} |" for k_, v in baselines.items()] + [
        "", f"Per seed: {', '.join(f'{v:.2f}' for v in summary['grpo_per_seed'])}; "
            f"{summary['seeds_beating_best_shortcut']} of {len(a.seeds)} seeds beat the best "
            f"shortcut. Distinct answers per seed: "
            f"{', '.join(map(str, summary['distinct_answers_per_seed']))}.", ""]
    for r in results:
        lines.append(f"- seed {r['seed']}: {', '.join(r['grpo']['answers'])}")
    with open(os.path.join(root, "report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
