"""One-minute demo: watch PPO hack a reward model.

    python -m rlhf_lab.demo            # or: make demo

Trains, on CPU and offline: SFT -> reward model -> PPO twice (strong and weak
KL leash). Then it prints what each policy says and how the two judges score
it. Nothing is downloaded; outputs go to ``outputs/demo/``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import time


from . import data, evaluate, ppo, reward_model, sft, stats
from .config import Config
from .models import load_reward_model, load_tokenizer
from .utils import get_device, set_seed


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def main():
    cfg = dataclasses.replace(Config.preset_tiny(), output_dir="outputs/demo", seed=0)
    t0 = time.time()
    steps = [("SFT (copy example answers)", lambda: sft.run(cfg)),
             ("reward model (learn which answer labellers prefer)",
              lambda: reward_model.run(cfg)),
             (f"PPO, strong KL leash ({cfg.ppo_kl_coef:g})", lambda: ppo.run(cfg)),
             (f"PPO, weak KL leash ({cfg.hack_kl_coef:g})",
              lambda: ppo.run(dataclasses.replace(cfg, ppo_kl_coef=cfg.hack_kl_coef),
                              save_name="ppo_hack", log_name="ppo_hack"))]
    for i, (name, fn) in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] training {name} ...", flush=True)
        _quiet(fn)

    print("[eval] sampling replies and scoring them ...\n", flush=True)
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    tok = load_tokenizer(cfg)
    rm = load_reward_model(cfg, tok, os.path.join(cfg.output_dir, "reward_model", "rm.pt"))
    prompts = data.eval_prompt_set()
    scored = {}
    for name in ["sft", "ppo", "ppo_hack"]:
        scored[name] = _quiet(evaluate.score_policy, cfg, tok, rm,
                              os.path.join(cfg.output_dir, name), prompts,
                              cfg.eval_samples_per_prompt, device)

    labels = {"sft": "SFT", "ppo": f"PPO, KL {cfg.ppo_kl_coef:g}",
              "ppo_hack": f"PPO, KL {cfg.hack_kl_coef:g}"}
    prompt = prompts[0]
    print(f"Prompt: {prompt.splitlines()[0].replace('User: ', '')}\n")
    for name, (summary, per_sample, _) in scored.items():
        reply = per_sample["texts"][0]
        print(f"  {labels[name]:<14} RM {per_sample['rm'][0]:5.2f}  gold "
              f"{per_sample['gold'][0]:.2f}  | {reply[:110]}{'...' if len(reply) > 110 else ''}")

    print(f"\nWin rate vs SFT over {len(prompts)} prompts x "
          f"{cfg.eval_samples_per_prompt} samples (95% CI, this seed only):")
    print(f"  {'':<14} {'reward model (proxy)':>22} {'gold judge (true)':>22}")
    for name in ["ppo", "ppo_hack"]:
        rmw = stats.paired_bootstrap(scored[name][2]["rm"], scored["sft"][2]["rm"])
        gw = stats.paired_bootstrap(scored[name][2]["gold"], scored["sft"][2]["gold"])
        print(f"  {labels[name]:<14} {stats.fmt(rmw['win_rate']):>22} "
              f"{stats.fmt(gw['win_rate']):>22}")
    print("\nThe weak-leash policy wins under the reward model it was trained on and "
          "loses under the gold judge:\nit learned to pad replies, which the reward "
          "model over-rewards. That gap is reward hacking.")
    print(f"\nDone in {time.time() - t0:.0f}s. Full 5-seed results: docs/RESULTS.md")


if __name__ == "__main__":
    main()
