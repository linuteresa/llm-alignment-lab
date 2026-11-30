"""Tiny argparse helper shared by every stage's ``__main__`` entrypoint."""

from __future__ import annotations

import argparse

from .config import Config


def parse_cfg(description: str = "") -> Config:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--preset", default="tiny", choices=["tiny", "small"],
                    help="tiny = CPU/CI correctness run; small = 135M on MPS/GPU")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--device", default=None, help="force mps|cuda|cpu")
    ap.add_argument("--seed", type=int, default=None)
    args, _ = ap.parse_known_args()

    cfg = Config.from_preset(args.preset)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.device is not None:
        cfg.device = args.device
    if args.seed is not None:
        cfg.seed = args.seed
    return cfg
