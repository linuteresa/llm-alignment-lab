"""End-to-end pipeline: SFT -> RM -> PPO (healthy) -> PPO (hacked) -> DPO ->
GRPO -> eval -> analysis.

    python -m alignment_lab.run_all --preset tiny     # CPU, ~2-3 min
    python -m alignment_lab.run_all --preset small    # MPS/GPU

Each stage writes its checkpoint/logs under ``output_dir`` and can also be run
on its own (``python -m alignment_lab.<stage>``); this script just wires them
together and records per-stage wall-clock in ``timings.json``.
"""

from __future__ import annotations

import dataclasses
import os
import time

from . import analysis, dpo, evaluate, grpo, ppo, reward_model, sft
from .cli import parse_cfg
from .utils import save_json


def run(cfg):
    timings = {}

    def stage(name, fn, c=cfg):
        t0 = time.time()
        print(f"\n{'=' * 20} {name.upper()} {'=' * 20}")
        fn(c)
        timings[name] = time.time() - t0
        save_json(timings, os.path.join(cfg.output_dir, "timings.json"))

    stage("sft", sft.run)
    stage("reward_model", reward_model.run)

    # Healthy PPO (properly regularised).
    stage("ppo", ppo.run)

    # Reward-hacking PPO: same everything, weak KL leash. We point its logs at
    # ppo_hack.jsonl by giving it a distinct save name via a cfg override.
    hack_cfg = dataclasses.replace(cfg, ppo_kl_coef=cfg.hack_kl_coef)
    stage("ppo_hack", lambda c: ppo.run(c, save_name="ppo_hack",
                                        log_name="ppo_hack"), hack_cfg)

    stage("dpo", dpo.run)
    stage("grpo", grpo.run)
    stage("eval", evaluate.run)
    stage("analysis", analysis.run)

    print("\nAll stages complete. See "
          f"{os.path.join(cfg.output_dir, 'report.md')} / "
          f"{os.path.join(cfg.output_dir, 'report.pdf')} and the figures/ dir.")
    print("Per-stage seconds:", {k: round(v, 1) for k, v in timings.items()})


if __name__ == "__main__":
    run(parse_cfg("Full SFT->RM->PPO->DPO->GRPO pipeline"))
