"""Small shared utilities: device selection, seeding, metric logging, IO."""

from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch


# --------------------------------------------------------------------- device
def get_device(preference: Optional[str] = None) -> torch.device:
    """Pick the best available device.

    Order of preference: an explicit request, then Apple-Silicon MPS, then CUDA,
    then CPU. MPS is what an M-series Mac uses.
    """
    if preference:
        return torch.device(preference)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "fp32": torch.float32,
            "float16": torch.float16, "fp16": torch.float16,
            "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}[name]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_trainable_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------- logging
class JsonlLogger:
    """Append-only JSONL metric logger; also echoes a compact line to stdout."""

    def __init__(self, path: str, echo: bool = True):
        self.path = path
        self.echo = echo
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # truncate any previous run
        open(self.path, "w").close()
        self.records: List[Dict[str, Any]] = []

    def log(self, **kwargs: Any) -> None:
        rec = {k: _to_python(v) for k, v in kwargs.items()}
        self.records.append(rec)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if self.echo:
            step = rec.get("step", len(self.records))
            body = "  ".join(
                f"{k}={_fmt(v)}" for k, v in rec.items() if k != "step"
            )
            print(f"[{os.path.basename(self.path):>16}] step {step:>4}  {body}")


def _to_python(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return v.detach().float().mean().item() if v.numel() > 1 else v.item()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


@contextmanager
def timer(name: str = "block"):
    t0 = time.time()
    yield
    print(f"[timer] {name}: {time.time() - t0:.2f}s")


# ------------------------------------------------------------------------- io
def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj: Any, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def batched(seq: List[Any], size: int) -> Iterable[List[Any]]:
    for i in range(0, len(seq), size):
        yield seq[i:i + size]
