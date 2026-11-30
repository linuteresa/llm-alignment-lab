"""KL sweep: where does PPO tip from improving into reward hacking?

    python -m rlhf_lab.kl_sweep --preset tiny --seeds 0 1 2 --kl 0.005 0.01 0.02 0.05 0.1 0.2 0.5

For each seed, the SFT model and reward model from ``multiseed`` are reused
(``<output_dir>/seeds/seed_<k>/``; they are trained if missing). PPO is then
run once per KL coefficient and the resulting policy is scored by both judges
against SFT. Everything else is held fixed, so the KL coefficient is the only
thing that changes along the x-axis.

The output plot is the classic over-optimisation picture (Gao et al., 2023):
as the KL leash loosens, the proxy reward keeps rising while true quality
first holds and then falls. Every point is a mean over seeds with a Student-t
95% interval. Results: ``<output_dir>/kl_sweep/summary.json`` and
``kl_sweep/kl_sweep.png``. Finished (seed, KL) cells are skipped on re-run.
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
import torch

from . import data, evaluate, ppo, reward_model, sft, stats
from .config import Config
from .models import load_reward_model, load_tokenizer
from .utils import ensure_dir, get_device, load_json, read_jsonl, save_json, set_seed


def _tag(kl: float) -> str:
    return f"ppo_kl{kl:g}".replace(".", "p")


def run_cell(cfg, seed: int, kl: float, sweep_dir: str) -> Dict:
    cell_path = os.path.join(sweep_dir, f"seed_{seed}", f"{_tag(kl)}.json")
    if os.path.exists(cell_path):
        return load_json(cell_path)

    base = os.path.join(cfg.output_dir, "seeds", f"seed_{seed}")
    scfg = dataclasses.replace(cfg, seed=seed, output_dir=base)
    if not os.path.isdir(os.path.join(base, "sft")):
        sft.run(scfg)
    if not os.path.exists(os.path.join(base, "reward_model", "rm.pt")):
        reward_model.run(scfg)

    tag = _tag(kl)
    ppo.run(dataclasses.replace(scfg, ppo_kl_coef=kl), save_name=f"kl_sweep/{tag}",
            log_name=f"kl_sweep_{tag}")

    set_seed(seed)
    device = get_device(cfg.device)
    tok = load_tokenizer(scfg)
    rm = load_reward_model(scfg, tok, os.path.join(base, "reward_model", "rm.pt"))
    prompts = data.eval_prompt_set()
    K = cfg.eval_samples_per_prompt
    pol, _, arr = evaluate.score_policy(scfg, tok, rm, os.path.join(base, "kl_sweep", tag),
                                        prompts, K, device)
    ref, _, ref_arr = evaluate.score_policy(scfg, tok, rm, os.path.join(base, "sft"),
                                            prompts, K, device)
    log = read_jsonl(os.path.join(base, "logs", f"kl_sweep_{tag}.jsonl"))
    cell = {
        "seed": seed, "kl_coef": kl,
        "rm": pol["rm"]["mean"], "gold": pol["gold"]["mean"],
        "repetition": pol["repetition"]["mean"], "length": pol["length"]["mean"],
        "sft_rm": ref["rm"]["mean"], "sft_gold": ref["gold"]["mean"],
        "rm_win": stats.paired_bootstrap(arr["rm"], ref_arr["rm"])["win_rate"]["mean"],
        "gold_win": stats.paired_bootstrap(arr["gold"], ref_arr["gold"])["win_rate"]["mean"],
        "final_kl": float(np.mean([r["kl"] for r in log[-5:]])),
    }
    save_json(cell, cell_path)
    del rm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cell


def aggregate(cells: List[Dict], kls: List[float]) -> Dict:
    out = {"kl_coefs": kls, "points": []}
    for kl in kls:
        cs = [c for c in cells if c["kl_coef"] == kl]
        point = {"kl_coef": kl, "n_seeds": len(cs)}
        for m in ["rm", "gold", "rm_win", "gold_win", "length", "repetition", "final_kl"]:
            point[m] = stats.mean_ci_t(
                [c[m] for c in cs],
                bounds=(0.0, 1.0) if m in ("gold", "rm_win", "gold_win", "repetition") else None)
        point["rm_gain"] = stats.mean_ci_t([c["rm"] - c["sft_rm"] for c in cs])
        point["gold_gain"] = stats.mean_ci_t([c["gold"] - c["sft_gold"] for c in cs])
        out["points"].append(point)
    return out


def plot(summary: Dict, path: str) -> None:
    pts = summary["points"]
    x = [p["kl_coef"] for p in pts]

    def line(ax, key, color, label):
        m = np.array([p[key]["mean"] for p in pts])
        lo = np.array([p[key]["lo"] for p in pts])
        hi = np.array([p[key]["hi"] for p in pts])
        ax.plot(x, m, "o-", color=color, label=label)
        if np.all(np.isfinite(lo)):
            ax.fill_between(x, lo, hi, color=color, alpha=0.2, lw=0)

    n = pts[0]["n_seeds"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    line(axes[0], "rm_win", "tab:blue", "reward model (proxy)")
    line(axes[0], "gold_win", "tab:orange", "gold judge (true)")
    axes[0].axhline(0.5, ls=":", color="k", lw=0.8)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("win rate vs SFT")
    axes[0].set_title("Win rate vs SFT as the KL leash loosens")
    line(axes[1], "length", "tab:gray", "mean reply length")
    axes[1].set_ylabel("tokens"); axes[1].set_title("Reply length")
    ax2 = axes[1].twinx()
    line(ax2, "repetition", "tab:red", "repetition")
    ax2.set_ylabel("repetition", color="tab:red"); ax2.set_ylim(0, 1.05)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(x); ax.set_xticklabels([f"{k:g}" for k in x])
        ax.minorticks_off()
        ax.set_xlabel("PPO KL coefficient (log scale; right = weaker leash)")
        ax.invert_xaxis()
    axes[0].legend(loc="center right", fontsize=8)
    axes[1].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="lower right", fontsize=8)
    fig.suptitle(f"KL sweep: mean over {n} seeds, shaded = 95% CI", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="PPO KL-coefficient sweep")
    ap.add_argument("--preset", default="tiny", choices=["tiny", "small"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--kl", type=float, nargs="+",
                    default=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cfg = Config.from_preset(a.preset)
    if a.output_dir:
        cfg.output_dir = a.output_dir
    if a.device:
        cfg.device = a.device
    sweep_dir = ensure_dir(os.path.join(cfg.output_dir, "kl_sweep"))
    kls = sorted(a.kl, reverse=True)
    cells = [run_cell(cfg, s, kl, sweep_dir) for s in a.seeds for kl in kls]
    summary = aggregate(cells, kls)
    save_json(summary, os.path.join(sweep_dir, "summary.json"))
    plot(summary, os.path.join(sweep_dir, "kl_sweep.png"))
    f = stats.fmt
    print(f"\n{'KL':>7} {'RM win':>20} {'gold win':>20} {'length':>18}")
    for p in summary["points"]:
        print(f"{p['kl_coef']:>7g} {f(p['rm_win']):>20} {f(p['gold_win']):>20} "
              f"{f(p['length'], 1):>18}")


if __name__ == "__main__":
    main()
