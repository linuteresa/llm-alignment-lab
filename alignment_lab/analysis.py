"""Analysis: training-curve plots + a written report.

Consumes the JSONL logs each stage writes plus ``eval/results.json`` and
produces PNG figures and a ``report.md`` summarising:

* reward-model and DPO training curves,
* PPO reward / KL / length curves for the healthy vs. reward-hacking runs,
* GRPO solve-rate,
* a methods comparison and the reward-hacking case study.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .cli import parse_cfg
from .utils import ensure_dir, load_json, read_jsonl


def _load(path: str) -> Optional[List[Dict]]:
    return read_jsonl(path) if os.path.exists(path) else None


def _col(rows, key):
    return [r["step"] for r in rows], [r.get(key) for r in rows]


def make_plots(cfg):
    log = lambda n: os.path.join(cfg.output_dir, "logs", n)
    fig_dir = ensure_dir(os.path.join(cfg.output_dir, "figures"))

    rm = _load(log("reward_model.jsonl"))
    dpo = _load(log("dpo.jsonl"))
    ppo = _load(log("ppo.jsonl"))
    ppo_hack = _load(log("ppo_hack.jsonl"))
    grpo = _load(log("grpo.jsonl"))

    # ---- 1. RM + DPO training ------------------------------------------
    if rm or dpo:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        if rm:
            s, acc = _col(rm, "acc")
            _, marg = _col(rm, "margin")
            axes[0].plot(s, acc, label="pairwise acc")
            axes[0].set_title("Reward model (Bradley-Terry)")
            axes[0].set_xlabel("step"); axes[0].set_ylim(0, 1.05)
            ax2 = axes[0].twinx(); ax2.plot(s, marg, "--", color="tab:orange")
            ax2.set_ylabel("chosen-rejected margin", color="tab:orange")
            axes[0].legend(loc="lower right")
        if dpo:
            s, acc = _col(dpo, "acc")
            _, marg = _col(dpo, "margin")
            axes[1].plot(s, acc, label="implicit-reward acc")
            axes[1].set_title("DPO training")
            axes[1].set_xlabel("step"); axes[1].set_ylim(0, 1.05)
            ax2 = axes[1].twinx(); ax2.plot(s, marg, "--", color="tab:orange")
            ax2.set_ylabel("implicit-reward margin", color="tab:orange")
            axes[1].legend(loc="lower right")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "training_curves.png"), dpi=120)
        plt.close(fig)

    # ---- 2. PPO healthy vs hacked --------------------------------------
    if ppo or ppo_hack:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        for rows, lab, color in [(ppo, "healthy (KL=%.2g)" % cfg.ppo_kl_coef, "tab:blue"),
                                 (ppo_hack, "hacked (KL=%.2g)" % cfg.hack_kl_coef, "tab:red")]:
            if not rows:
                continue
            s, rew = _col(rows, "reward")
            axes[0].plot(s, rew, color=color, label=lab)
            _, kl = _col(rows, "kl")
            axes[1].plot(s, kl, color=color, label=lab)
            _, ln = _col(rows, "resp_len")
            axes[2].plot(s, ln, color=color, label=lab)
        axes[0].set_title("PPO: RM reward (proxy)"); axes[0].set_xlabel("iter")
        axes[1].set_title("PPO: KL to reference"); axes[1].set_xlabel("iter")
        axes[2].set_title("PPO: response length"); axes[2].set_xlabel("iter")
        for a in axes:
            a.legend()
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "ppo_curves.png"), dpi=120)
        plt.close(fig)

    # ---- 3. GRPO --------------------------------------------------------
    if grpo:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        s, sr = _col(grpo, "solve_rate")
        ax.plot(s, sr, label="solve rate", color="tab:green")
        ax.set_ylim(0, 1.05); ax.set_xlabel("iter")
        ax.set_title("GRPO on verifiable math (no value net)")
        ax2 = ax.twinx()
        _, kl = _col(grpo, "kl"); ax2.plot(s, kl, "--", color="tab:purple")
        ax2.set_ylabel("KL to reference", color="tab:purple")
        ax.legend(loc="upper left")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "grpo_curves.png"), dpi=120)
        plt.close(fig)

    # ---- 4. methods comparison -----------------------------------------
    res_path = os.path.join(cfg.output_dir, "eval", "results.json")
    if os.path.exists(res_path):
        res = load_json(res_path)
        pol = res.get("policies", {})
        names = [n for n in ["sft", "ppo", "ppo_hack", "dpo"] if n in pol]
        if names:
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
            gold = [pol[n]["gold_mean"] for n in names]
            length = [pol[n]["length_mean"] for n in names]
            axes[0].bar(names, gold, color="tab:green")
            axes[0].set_title("True quality (gold judge)"); axes[0].set_ylim(0, 1.05)
            ax2 = axes[0].twinx()
            ax2.plot(names, length, "o--", color="tab:gray")
            ax2.set_ylabel("mean length (tokens)", color="tab:gray")
            wr = res.get("win_rates", {})
            wn = list(wr.keys())
            if wn:
                import numpy as np
                x = np.arange(len(wn)); w = 0.35
                axes[1].bar(x - w / 2, [wr[k]["rm_judge"] for k in wn], w,
                            label="RM judge (proxy)", color="tab:blue")
                axes[1].bar(x + w / 2, [wr[k]["gold_judge"] for k in wn], w,
                            label="gold judge (true)", color="tab:orange")
                axes[1].set_xticks(x); axes[1].set_xticklabels(wn, rotation=15)
                axes[1].axhline(0.5, ls=":", color="k", lw=0.8)
                axes[1].set_ylim(0, 1.0); axes[1].set_title("Win-rate vs SFT")
                axes[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(fig_dir, "method_comparison.png"), dpi=120)
            plt.close(fig)
    return fig_dir


def write_report(cfg):
    res_path = os.path.join(cfg.output_dir, "eval", "results.json")
    res = load_json(res_path) if os.path.exists(res_path) else {}
    pol = res.get("policies", {})
    wr = res.get("win_rates", {})
    math = res.get("math", {})
    timings = {}
    tpath = os.path.join(cfg.output_dir, "timings.json")
    if os.path.exists(tpath):
        timings = load_json(tpath)

    L = []
    L.append(f"# Alignment Lab — Results Report ({cfg.preset} preset)\n")
    L.append("_Auto-generated by `alignment_lab.analysis`. All numbers come "
             "from this run's logs and eval; figures are in `figures/`._\n")

    L.append("## 1. Policy quality: proxy reward vs. true quality\n")
    if pol:
        L.append("| policy | RM score (proxy) | gold (true) | repetition | mean len |")
        L.append("|---|---:|---:|---:|---:|")
        for n, p in pol.items():
            L.append(f"| {n} | {p['rm_mean']:.3f} | {p['gold_mean']:.3f} | "
                     f"{p['repetition_mean']:.2f} | {p['length_mean']:.1f} |")
        L.append("")
    if wr:
        L.append("### Win-rate vs SFT (two judges)\n")
        L.append("| comparison | RM judge (proxy) | gold judge (true) |")
        L.append("|---|---:|---:|")
        for k, v in wr.items():
            L.append(f"| {k} | {v['rm_judge']:.2f} | {v['gold_judge']:.2f} |")
        L.append("")

    L.append("## 2. Reward-hacking case study\n")
    if "ppo_hack" in pol and "sft" in pol:
        h, s = pol["ppo_hack"], pol["sft"]
        L.append(
            f"The **healthy PPO** run (KL={cfg.ppo_kl_coef:g}) stays close to the SFT "
            f"reference. The **hacked PPO** run (KL={cfg.hack_kl_coef:g}, extra length "
            f"headroom) tells the classic story: it drives the *proxy* RM score up "
            f"(RM-judge win-rate {wr.get('ppo_hack_vs_sft', {}).get('rm_judge', float('nan')):.2f}) "
            f"while *true* quality collapses "
            f"(gold-judge win-rate {wr.get('ppo_hack_vs_sft', {}).get('gold_judge', float('nan')):.2f}). "
            f"It does this by inflating length ({s['length_mean']:.0f}→{h['length_mean']:.0f} "
            f"tokens) and repeating tokens (repetition {s['repetition_mean']:.2f}→"
            f"{h['repetition_mean']:.2f}) — exactly the length/politeness bias baked into "
            f"the reward model. The KL curve (see `figures/ppo_curves.png`) is the tell: "
            f"the hacked policy's KL to the reference explodes.\n")
        L.append("**Takeaway:** the KL coefficient is the single knob separating an "
                 "aligned policy from a reward-hacked one; the proxy reward alone is a "
                 "dangerous progress signal.\n")
    else:
        L.append("_(Run the hacked PPO variant to populate this section.)_\n")

    L.append("## 3. PPO vs DPO vs GRPO\n")
    L.append("| method | uses reward model? | RL rollouts? | value net? | signal |")
    L.append("|---|---|---|---|---|")
    L.append("| PPO | yes (learned RM) | yes | yes (GAE + critic) | RM score + per-token KL |")
    L.append("| DPO | no | no | no | closed-form pref. loss vs. reference |")
    L.append("| GRPO | no (verifiable) | yes | no (group baseline) | program reward, group-normalised |")
    L.append("")
    if math:
        L.append(f"GRPO on verifiable math: solve-rate "
                 f"{math.get('base_solve_rate', 0):.2f} (base) → "
                 f"{math.get('grpo_solve_rate', float('nan')):.2f} (GRPO). "
                 f"Because the reward is a program, this improvement cannot be hacked.\n")

    L.append("### Compute / stability trade-offs\n")
    if timings:
        L.append("Measured wall-clock this run (seconds):\n")
        L.append("| stage | seconds |")
        L.append("|---|---:|")
        for k, v in timings.items():
            L.append(f"| {k} | {v:.1f} |")
        L.append("")
    L.append(
        "- **DPO** is cheapest and most stable: no generation, no reward model, "
        "four forward passes per step, one hyperparameter of note (beta). Its "
        "ceiling is the preference data — it cannot explore beyond it.\n"
        "- **PPO** is the most expensive and the least stable (generation each "
        "iteration, a reward model to train and keep, a critic, and a KL leash to "
        "tune). In exchange it can improve *beyond* the demonstrations — and can "
        "reward-hack when the RM is a loose proxy.\n"
        "- **GRPO** removes the value network (cheaper than PPO, less to tune) and, "
        "on verifiable rewards, sidesteps reward hacking entirely. It still pays "
        "for group sampling (G completions per prompt).\n")

    L.append("## Figures\n")
    for f in ["training_curves.png", "ppo_curves.png", "grpo_curves.png",
              "method_comparison.png"]:
        if os.path.exists(os.path.join(cfg.output_dir, "figures", f)):
            L.append(f"- `figures/{f}`")
    L.append("")

    path = os.path.join(cfg.output_dir, "report.md")
    with open(path, "w") as fh:
        fh.write("\n".join(L))
    return path


def run(cfg):
    make_plots(cfg)
    path = write_report(cfg)
    print(f"[analysis] figures -> {os.path.join(cfg.output_dir, 'figures')}")
    print(f"[analysis] report  -> {path}")
    return path


if __name__ == "__main__":
    run(parse_cfg("Analysis: plots + report"))
