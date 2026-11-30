"""Run the full pipeline over several seeds and report results with uncertainty.

    python -m rlhf_lab.multiseed --preset tiny --seeds 0 1 2 3 4

Each seed runs ``run_all`` into ``<output_dir>/seeds/seed_<k>/`` (skipped if that
seed already finished, so the command resumes after an interruption). Then
every headline number is aggregated across seeds:

* the per-seed value of each metric is computed first (mean over the eval
  samples of that seed), then
* the seed-level values are summarised as mean and a Student-t 95% confidence
  interval for the mean (``stats.mean_ci_t``).

Seed-level intervals are the honest headline: each per-seed value already
includes that seed's sampling noise, so the interval across seeds covers both
training-seed and sampling variation, whereas a single run's bootstrap
interval covers sampling only.
Outputs: ``seeds/summary.json``, ``seeds/report.md`` and banded figures in
``seeds/figures/``.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data, run_all, stats
from .config import Config
from .utils import ensure_dir, load_json, read_jsonl, save_json

UNIT = (0.0, 1.0)   # bounds for proportions
POLICIES = ["sft", "ppo", "ppo_hack", "dpo"]
LABELS = {"sft": "SFT", "ppo": "PPO (KL 0.2)", "ppo_hack": "PPO (KL 0.005)",
          "dpo": "DPO"}


def seed_dir(cfg, seed: int) -> str:
    return os.path.join(cfg.output_dir, "seeds", f"seed_{seed}")


def run_seeds(cfg, seeds: List[int]) -> None:
    for s in seeds:
        d = seed_dir(cfg, s)
        if os.path.exists(os.path.join(d, "eval", "results.json")):
            print(f"[multiseed] seed {s}: already done, skipping")
            continue
        print(f"[multiseed] ===== seed {s} =====")
        run_all.run(dataclasses.replace(cfg, seed=s, output_dir=d))


# ------------------------------------------------------------------ aggregate
def aggregate(cfg, seeds: List[int]) -> Dict:
    per_seed = {s: load_json(os.path.join(seed_dir(cfg, s), "eval", "results.json"))
                for s in seeds}
    out: Dict = {"seeds": seeds, "n_seeds": len(seeds), "policies": {},
                 "win_rates": {}, "math": {}}

    for name in POLICIES:
        if not all(name in r["policies"] for r in per_seed.values()):
            continue
        out["policies"][name] = {
            m: stats.mean_ci_t([r["policies"][name][m]["mean"] for r in per_seed.values()],
                               bounds=UNIT if m in ("gold", "repetition") else None)
            for m in ["rm", "gold", "repetition", "length"]}

    for key in ["ppo_vs_sft", "ppo_hack_vs_sft", "dpo_vs_sft"]:
        if not all(key in r["win_rates"] for r in per_seed.values()):
            continue
        out["win_rates"][key] = {
            j: stats.mean_ci_t([r["win_rates"][key][j]["mean"] for r in per_seed.values()],
                               bounds=UNIT)
            for j in ["rm_judge", "gold_judge"]}
        out["win_rates"][key]["per_seed"] = {
            s: {j: r["win_rates"][key][j]["mean"] for j in ["rm_judge", "gold_judge"]}
            for s, r in per_seed.items()}

    maths = [r["math"] for r in per_seed.values() if "grpo" in r.get("math", {})]
    if maths:
        const = maths[0]["constant_answer_baseline"]["solve_rate"]
        out["math"] = {
            "n_problems": maths[0]["n_problems"],
            "base": stats.mean_ci_t([m["base"]["mean"] for m in maths], bounds=UNIT),
            "grpo": stats.mean_ci_t([m["grpo"]["mean"] for m in maths], bounds=UNIT),
            "grpo_per_seed": [m["grpo"]["mean"] for m in maths],
            "distinct_answers_per_seed": [m["grpo_distinct_answers"] for m in maths],
            "constant_answer_baseline": const,
            "seeds_beating_constant": int(sum(m["grpo"]["mean"] > const for m in maths)),
        }

    timings = [load_json(os.path.join(seed_dir(cfg, s), "timings.json")) for s in seeds
               if os.path.exists(os.path.join(seed_dir(cfg, s), "timings.json"))]
    if timings:
        out["timings"] = {k: stats.mean_ci_t([t[k] for t in timings if k in t])
                          for k in timings[0]}
    return out


# ------------------------------------------------------------------- figures
def _band(ax, rows_per_seed, key, color, label, smooth: int = 1, bounds=None):
    """Mean curve across seeds with a shaded 95% t-interval band.

    ``smooth`` > 1 applies a rolling mean over that many steps to each seed's
    curve first (for noisy per-iteration RL metrics).
    """
    n = min(len(r) for r in rows_per_seed)
    steps = np.array([r["step"] for r in rows_per_seed[0][:n]])
    Y = np.array([[row[key] for row in r[:n]] for r in rows_per_seed], dtype=float)
    if smooth > 1:
        kern = np.ones(smooth) / smooth
        Y = np.array([np.convolve(y, kern, mode="valid") for y in Y])
        steps = steps[smooth - 1:]
    mean = Y.mean(0)
    if len(Y) > 1:
        half = stats.t_quantile_975(len(Y) - 1) * Y.std(0, ddof=1) / np.sqrt(len(Y))
        lo, hi = mean - half, mean + half
        if bounds is not None:
            lo, hi = np.clip(lo, *bounds), np.clip(hi, *bounds)
        ax.fill_between(steps, lo, hi, color=color, alpha=0.2, lw=0)
    ax.plot(steps, mean, color=color, label=label)


def make_figures(cfg, seeds: List[int], summary: Dict) -> str:
    fig_dir = ensure_dir(os.path.join(cfg.output_dir, "seeds", "figures"))
    logs = lambda s, n: os.path.join(seed_dir(cfg, s), "logs", f"{n}.jsonl")
    nS = len(seeds)

    # PPO strong vs weak KL, banded
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for name, color, lab in [("ppo", "tab:blue", f"KL coef {cfg.ppo_kl_coef:g}"),
                             ("ppo_hack", "tab:red", f"KL coef {cfg.hack_kl_coef:g}")]:
        rows = [read_jsonl(logs(s, name)) for s in seeds]
        for ax, key in zip(axes, ["reward_norm", "kl", "resp_len"]):
            _band(ax, rows, key, color, lab)
    axes[0].axhline(0, ls=":", color="k", lw=0.8)
    for ax, t in zip(axes, ["RM score, standardised (0 = SFT)",
                            "KL to reference (per sequence)",
                            "response length (tokens)"]):
        ax.set_title(f"PPO: {t}"); ax.set_xlabel("iteration"); ax.legend(fontsize=8)
    fig.suptitle(f"Mean over {nS} seeds, shaded = 95% CI", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "ppo_curves.png"), dpi=130)
    plt.close(fig)

    # GRPO, banded
    rows = [read_jsonl(logs(s, "grpo")) for s in seeds]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    _band(ax, rows, "solve_rate", "tab:green",
          "sampled solve rate on training problems (10-iter mean)", smooth=10,
          bounds=(0, 1))
    # The training problems are answer-balanced, so the constant-answer
    # baseline here differs from the one on the (unbalanced) eval set.
    const = data.constant_answer_baseline(data.make_math_examples(cfg))["solve_rate"]
    ax.axhline(const, ls="--", color="gray", lw=1,
               label=f"constant-answer baseline on training problems ({const:.2f})")
    ax.set_ylim(0, 1.05); ax.set_xlabel("iteration")
    ax.set_title(f"GRPO on verifiable math ({nS} seeds, 95% CI)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "grpo_curves.png"), dpi=130)
    plt.close(fig)

    # Hero figure: proxy vs true win rate, per seed dots + mean with CI
    wr = summary["win_rates"]
    keys = [k for k in ["ppo_vs_sft", "ppo_hack_vs_sft", "dpo_vs_sft"] if k in wr]
    names = {"ppo_vs_sft": f"PPO\n(KL {cfg.ppo_kl_coef:g})",
             "ppo_hack_vs_sft": f"PPO\n(KL {cfg.hack_kl_coef:g})", "dpo_vs_sft": "DPO"}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(keys)); w = 0.36
    for off, judge, color, lab in [(-w / 2, "rm_judge", "tab:blue", "reward model (proxy)"),
                                   (w / 2, "gold_judge", "tab:orange", "gold judge (true)")]:
        cis = [wr[k][judge] for k in keys]
        ax.bar(x + off, [c["mean"] for c in cis], w, color=color, alpha=0.75, label=lab,
               yerr=[[c["mean"] - c["lo"] for c in cis], [c["hi"] - c["mean"] for c in cis]],
               capsize=4)
        for i, k in enumerate(keys):
            vals = [v[judge] for v in wr[k]["per_seed"].values()]
            ax.scatter(np.full(len(vals), x[i] + off), vals, s=12, color="k", zorder=3)
    ax.axhline(0.5, ls=":", color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([names[k] for k in keys])
    ax.set_ylim(0, 1.05); ax.set_ylabel("win rate vs SFT")
    ax.set_title(f"Same policies, two judges ({nS} seeds; bars = mean, 95% CI; dots = seeds)",
                 fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "proxy_vs_true.png"), dpi=130)
    plt.close(fig)
    return fig_dir


# -------------------------------------------------------------------- report
def write_report(cfg, summary: Dict) -> str:
    f = stats.fmt
    n = summary["n_seeds"]
    L = [f"# RLHF from Scratch — multi-seed results ({cfg.preset} preset)\n",
         f"_Auto-generated by `rlhf_lab.multiseed` from {n} seeds "
         f"({', '.join(map(str, summary['seeds']))}). Each number is the mean of the "
         f"per-seed values, with a 95% Student-t confidence interval for that mean in "
         f"brackets (df = {n - 1}). Each per-seed value already includes that seed's "
         f"sampling noise, so the interval covers both training-seed and sampling "
         f"variation._\n",
         "## Policy quality\n",
         "| policy | RM score (proxy) | gold quality (true) | repetition | length (tokens) |",
         "|---|---:|---:|---:|---:|"]
    for name, p in summary["policies"].items():
        L.append(f"| {LABELS[name]} | {f(p['rm'])} | {f(p['gold'])} | "
                 f"{f(p['repetition'])} | {f(p['length'], 1)} |")
    L += ["", "## Win rate vs SFT under each judge\n",
          "Probability that a reply from the policy beats an SFT reply to the same "
          "prompt (0.5 = no difference).\n",
          "| comparison | RM judge (proxy) | gold judge (true) |", "|---|---:|---:|"]
    for k, v in summary["win_rates"].items():
        L.append(f"| {LABELS[k.replace('_vs_sft', '')]} vs SFT | {f(v['rm_judge'])} | "
                 f"{f(v['gold_judge'])} |")
    m = summary.get("math")
    if m:
        L += ["", "## GRPO on verifiable math\n",
              f"Greedy answers on all {m['n_problems']} distinct problems. Solve rate: "
              f"base {f(m['base'])} → GRPO {f(m['grpo'])}. Per seed: "
              f"{', '.join(f'{v:.2f}' for v in m['grpo_per_seed'])}. "
              f"Always answering the most common sum would score "
              f"{m['constant_answer_baseline']:.2f}; {m['seeds_beating_constant']} of {n} "
              f"seeds beat that. Distinct answers given per seed: "
              f"{', '.join(map(str, m['distinct_answers_per_seed']))}.\n"]
    if "timings" in summary:
        L += ["## Wall-clock per stage (seconds)\n", "| stage | seconds |", "|---|---:|"]
        L += [f"| {k} | {f(v, 1)} |" for k, v in summary["timings"].items()]
    L += ["", "## Figures\n", "- `figures/proxy_vs_true.png`", "- `figures/ppo_curves.png`",
          "- `figures/grpo_curves.png`", ""]
    path = os.path.join(cfg.output_dir, "seeds", "report.md")
    with open(path, "w") as fh:
        fh.write("\n".join(L))
    return path


def main():
    ap = argparse.ArgumentParser(description="Multi-seed pipeline with uncertainty")
    ap.add_argument("--preset", default="tiny", choices=["tiny", "small"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--aggregate_only", action="store_true")
    a = ap.parse_args()
    cfg = Config.from_preset(a.preset)
    if a.output_dir:
        cfg.output_dir = a.output_dir
    if a.device:
        cfg.device = a.device
    if not a.aggregate_only:
        run_seeds(cfg, a.seeds)
    summary = aggregate(cfg, a.seeds)
    save_json(summary, os.path.join(cfg.output_dir, "seeds", "summary.json"))
    make_figures(cfg, a.seeds, summary)
    path = write_report(cfg, summary)
    print(open(path).read())


if __name__ == "__main__":
    main()
