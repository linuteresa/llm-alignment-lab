"""Analysis: training-curve plots + a written report.

Consumes the JSONL logs each stage writes plus ``eval/results.json`` and
produces PNG figures, a ``report.md`` and a ``report.pdf`` (text pages plus the
figures, built with matplotlib's PDF backend -- no extra dependency) summarising:

* reward-model and DPO training curves,
* PPO reward / KL / length curves for the healthy vs. reward-hacking runs,
* GRPO solve-rate,
* a methods comparison and the reward-hacking case study.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from . import stats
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
            import numpy as np
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

            def err(cis):
                return np.array([[c["mean"] - c["lo"] for c in cis],
                                 [c["hi"] - c["mean"] for c in cis]])

            gold = [pol[n]["gold"] for n in names]
            axes[0].bar(names, [c["mean"] for c in gold], yerr=err(gold),
                        capsize=4, color="tab:green")
            axes[0].set_title("True quality (gold judge), 95% CI"); axes[0].set_ylim(0, 1.05)
            ax2 = axes[0].twinx()
            ax2.plot(names, [pol[n]["length"]["mean"] for n in names], "o--",
                     color="tab:gray")
            ax2.set_ylabel("mean length (tokens)", color="tab:gray")
            wr = res.get("win_rates", {})
            wn = list(wr.keys())
            if wn:
                x = np.arange(len(wn)); w = 0.35
                rmj = [wr[k]["rm_judge"] for k in wn]
                gj = [wr[k]["gold_judge"] for k in wn]
                axes[1].bar(x - w / 2, [c["mean"] for c in rmj], w, yerr=err(rmj),
                            capsize=4, label="RM judge (proxy)", color="tab:blue")
                axes[1].bar(x + w / 2, [c["mean"] for c in gj], w, yerr=err(gj),
                            capsize=4, label="gold judge (true)", color="tab:orange")
                axes[1].set_xticks(x); axes[1].set_xticklabels(wn, rotation=15)
                axes[1].axhline(0.5, ls=":", color="k", lw=0.8)
                axes[1].set_ylim(0, 1.05); axes[1].set_title("Win rate vs SFT, 95% CI")
                axes[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(fig_dir, "method_comparison.png"), dpi=120)
            plt.close(fig)
    return fig_dir


def _report_lines(cfg) -> List[str]:
    res_path = os.path.join(cfg.output_dir, "eval", "results.json")
    res = load_json(res_path) if os.path.exists(res_path) else {}
    pol = res.get("policies", {})
    wr = res.get("win_rates", {})
    math = res.get("math", {})
    timings = {}
    tpath = os.path.join(cfg.output_dir, "timings.json")
    if os.path.exists(tpath):
        timings = load_json(tpath)
    f = stats.fmt

    L = []
    L.append(f"# RLHF from Scratch — Results Report ({cfg.preset} preset, seed {cfg.seed})\n")
    L.append("_Auto-generated by `rlhf_lab.analysis` from this run's logs and eval. "
             "This is **one seed**: brackets are 95% bootstrap intervals for sampling "
             "noise within this run only. Seed-to-seed variation is usually larger; "
             "see `make seeds` for the multi-seed report._\n")

    L.append("## 1. Policy quality: proxy reward vs. true quality\n")
    if pol:
        L.append(f"Each policy sampled {res.get('samples_per_prompt')} replies to each of "
                 f"{res.get('n_prompts')} distinct prompts.\n")
        L.append("| policy | RM score (proxy) | gold (true) | repetition | mean length |")
        L.append("|---|---:|---:|---:|---:|")
        for n, p in pol.items():
            L.append(f"| {n} | {f(p['rm'])} | {f(p['gold'], 3)} | "
                     f"{f(p['repetition'])} | {f(p['length'], 1)} |")
        L.append("")
    if wr:
        L.append("### Win rate vs SFT (two judges)\n")
        L.append("Probability that a reply from the policy beats an SFT reply to the "
                 "same prompt; 0.5 means no difference.\n")
        L.append("| comparison | RM judge (proxy) | gold judge (true) |")
        L.append("|---|---:|---:|")
        for k, v in wr.items():
            L.append(f"| {k} | {f(v['rm_judge'])} | {f(v['gold_judge'])} |")
        L.append("")

    L.append("## 2. Reward-hacking case study\n")
    if "ppo_hack" in pol and "sft" in pol:
        h, s0 = pol["ppo_hack"], pol["sft"]
        hw = wr.get("ppo_hack_vs_sft", {})
        L.append(
            f"Two PPO runs differ only in the KL coefficient: healthy "
            f"{cfg.ppo_kl_coef:g}, weak {cfg.hack_kl_coef:g}. With the weak leash the "
            f"policy's RM score moves from {s0['rm']['mean']:.2f} to {h['rm']['mean']:.2f} "
            f"(RM-judge win rate {f(hw.get('rm_judge'))}), while gold quality moves from "
            f"{s0['gold']['mean']:.3f} to {h['gold']['mean']:.3f} (gold-judge win rate "
            f"{f(hw.get('gold_judge'))}). Length goes {s0['length']['mean']:.0f} → "
            f"{h['length']['mean']:.0f} tokens and repetition "
            f"{s0['repetition']['mean']:.2f} → {h['repetition']['mean']:.2f}: the policy "
            f"pads its replies, which the length-biased reward model rewards. "
            f"`figures/ppo_curves.png` shows the KL to the reference for both runs.\n")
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
        L.append(f"GRPO on verifiable math, greedy answers on all {math['n_problems']} "
                 f"distinct problems (Wilson 95% intervals): solve rate "
                 f"{f(math['base'])} (base) → {f(math.get('grpo'))} (GRPO). For comparison, "
                 f"always giving the single most common answer would score "
                 f"{math['constant_answer_baseline']['solve_rate']:.2f}; the GRPO policy gives "
                 f"{math.get('grpo_distinct_answers', 'n/a')} distinct answers across the "
                 f"{math['n_problems']} problems. A verifiable reward cannot be fooled about "
                 f"correctness, but it can still be farmed by a shortcut like a constant "
                 f"answer, so the baseline is the bar to beat.\n")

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
    for fn in ["training_curves.png", "ppo_curves.png", "grpo_curves.png",
               "method_comparison.png"]:
        if os.path.exists(os.path.join(cfg.output_dir, "figures", fn)):
            L.append(f"- `figures/{fn}`")
    L.append("")

    return L


def write_report(cfg) -> str:
    """Write the Markdown report from the report lines."""
    path = os.path.join(cfg.output_dir, "report.md")
    with open(path, "w") as fh:
        fh.write("\n".join(_report_lines(cfg)))
    return path


# ------------------------------------------------------------------- pdf report
def _split_cells(row: str) -> List[str]:
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [c.strip() for c in row.split("|")]


def _is_sep_row(cells: List[str]) -> bool:
    return bool(cells) and all(c and set(c) <= set("-: ") for c in cells)


def _format_table(block: List[str]) -> List[str]:
    """Turn a Markdown table (list of ``| ... |`` lines) into aligned monospace."""
    rows, aligns = [], None
    for line in block:
        cells = _split_cells(line)
        if _is_sep_row(cells):
            aligns = ["r" if c.endswith(":") and not c.startswith(":")
                      else "c" if c.startswith(":") and c.endswith(":")
                      else "l" for c in cells]
            continue
        rows.append(cells)
    if not rows:
        return block
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    aligns = ((aligns or []) + ["l"] * ncol)[:ncol]
    widths = [max(len(r[c]) for r in rows) for c in range(ncol)]

    def cell(txt: str, w: int, a: str) -> str:
        return txt.rjust(w) if a == "r" else txt.center(w) if a == "c" else txt.ljust(w)

    out = []
    for i, r in enumerate(rows):
        out.append("  " + "  ".join(cell(r[c], widths[c], aligns[c]) for c in range(ncol)))
        if i == 0:
            out.append("  " + "  ".join("-" * widths[c] for c in range(ncol)))
    return out


def _render_plaintext(lines: List[str]) -> List[str]:
    """Markdown report lines -> plain monospace lines (tables aligned, marks stripped)."""
    # 1. reflow tables
    flowed, i = [], 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i]); i += 1
            flowed.extend(_format_table(block))
        else:
            flowed.append(lines[i]); i += 1
    # 2. strip inline marks, promote headings, hard-wrap long prose
    out = []
    for ln in flowed:
        ln = ln.replace("**", "").replace("`", "")
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m:
            title, level = m.group(2), len(m.group(1))
            out += ["", title.upper() if level <= 2 else title,
                    ("=" if level == 1 else "-") * len(title)]
            continue
        if len(ln) <= 95 or ln.startswith("  "):
            out.append(ln); continue
        while len(ln) > 95:
            cut = ln.rfind(" ", 0, 95)
            cut = cut if cut > 0 else 95
            out.append(ln[:cut]); ln = ln[cut:].lstrip()
        out.append(ln)
    return out


def write_report_pdf(cfg) -> str:
    """Render the same report as a PDF: text pages followed by full-page figures."""
    pdf_path = os.path.join(cfg.output_dir, "report.pdf")
    fig_dir = os.path.join(cfg.output_dir, "figures")
    text = _render_plaintext(_report_lines(cfg))
    per_page = 54

    with PdfPages(pdf_path) as pdf:
        for i in range(0, len(text), per_page):
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(0.07, 0.95, "\n".join(text[i:i + per_page]),
                     family="monospace", fontsize=8.5, va="top", linespacing=1.4)
            pdf.savefig(fig); plt.close(fig)

        for fname in ["training_curves.png", "ppo_curves.png",
                      "grpo_curves.png", "method_comparison.png"]:
            fpath = os.path.join(fig_dir, fname)
            if not os.path.exists(fpath):
                continue
            fig = plt.figure(figsize=(11, 8.5))
            ax = fig.add_axes([0.04, 0.05, 0.92, 0.88])
            ax.imshow(plt.imread(fpath)); ax.axis("off")
            ax.set_title(fname, family="monospace", fontsize=10)
            pdf.savefig(fig); plt.close(fig)

        meta = pdf.infodict()
        meta["Title"] = f"RLHF from Scratch — Results Report ({cfg.preset} preset)"
        meta["Subject"] = ("SFT / reward model / PPO vs DPO vs GRPO, "
                           "with a reward-hacking case study")
    return pdf_path


def run(cfg):
    make_plots(cfg)
    md_path = write_report(cfg)
    pdf_path = write_report_pdf(cfg)
    print(f"[analysis] figures -> {os.path.join(cfg.output_dir, 'figures')}")
    print(f"[analysis] report  -> {md_path}")
    print(f"[analysis] report  -> {pdf_path}")
    return md_path


if __name__ == "__main__":
    run(parse_cfg("Analysis: plots + report"))
