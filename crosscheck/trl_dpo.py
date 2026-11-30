"""Cross-check the hand-written DPO loss against Hugging Face TRL.

    pip install trl          # optional; not needed for the main pipeline
    python crosscheck/trl_dpo.py --run_dir outputs/seeds/seed_0

Takes a finished run (an SFT model and a DPO-trained policy) and computes
the DPO loss on the same preference pairs twice:

1. with this repo's implementation (``rlhf_lab/dpo.py``), and
2. with ``trl.DPOTrainer.compute_loss``, TRL's production implementation,

using the same two models (policy = our DPO checkpoint, reference = our SFT
checkpoint). If tokenisation, masking, log-prob summation and the sigmoid
loss all agree, the two numbers match to floating-point precision. Policy and
reference are deliberately different models: at initialisation (policy ==
reference) every DPO implementation returns log 2, which would prove nothing.

The tiny preset's word-level vocabulary is wrapped in a real
``PreTrainedTokenizerFast`` (WordLevel model, same regex pre-tokeniser), so
TRL tokenises the text itself instead of reusing our token ids.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlhf_lab import data  # noqa: E402
from rlhf_lab.config import Config  # noqa: E402
from rlhf_lab.models import load_policy, load_tokenizer  # noqa: E402
from rlhf_lab.sampling import build_supervised_batch, sequence_logprob  # noqa: E402


def hf_tokenizer_from_simple(simple):
    """Same vocabulary and splitting rule as SimpleWordTokenizer, as an HF tokenizer."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel(vocab=dict(simple.tok2id), unk_token=simple.unk_token))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(" ", behavior="removed"),            # spaces separate words
        pre_tokenizers.Split(Regex(r"[A-Za-z]+|\d+|\n|[^\sA-Za-z\d]"),
                             behavior="isolated"),                # then the same token regex
    ])
    hf = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token=simple.pad_token, eos_token=simple.eos_token,
        bos_token=simple.bos_token, unk_token=simple.unk_token)
    return hf


def ours(cfg, simple_tok, policy, reference, pairs):
    dev = torch.device("cpu")
    prompts = [p["prompt"] for p in pairs]
    ch = build_supervised_batch(simple_tok, prompts, [p["chosen"] for p in pairs], cfg, dev)
    rj = build_supervised_batch(simple_tok, prompts, [p["rejected"] for p in pairs], cfg, dev)
    with torch.no_grad():
        cr = cfg.dpo_beta * (sequence_logprob(policy, ch) - sequence_logprob(reference, ch))
        rr = cfg.dpo_beta * (sequence_logprob(policy, rj) - sequence_logprob(reference, rj))
    return -F.logsigmoid(cr - rr).mean().item()


def trl_loss(cfg, hf_tok, policy, reference, pairs):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    ds = Dataset.from_list([{"prompt": p["prompt"], "chosen": p["chosen"],
                             "rejected": p["rejected"]} for p in pairs])
    with tempfile.TemporaryDirectory() as tmp:
        args = DPOConfig(output_dir=tmp, beta=cfg.dpo_beta, loss_type=["sigmoid"],
                         per_device_train_batch_size=len(pairs), max_length=None,
                         report_to=[], use_cpu=True, dataloader_drop_last=False,
                         remove_unused_columns=False)
        trainer = DPOTrainer(model=policy, ref_model=reference, args=args,
                             train_dataset=ds, processing_class=hf_tok)
        batch = next(iter(trainer.get_train_dataloader()))
        trainer.model.eval()
        with torch.no_grad():
            return float(trainer.compute_loss(trainer.model, batch))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="outputs/seeds/seed_0")
    ap.add_argument("--n_pairs", type=int, default=32)
    a = ap.parse_args()
    cfg = dataclasses.replace(Config.preset_tiny(), output_dir=a.run_dir)
    simple = load_tokenizer(cfg)
    hf = hf_tokenizer_from_simple(simple)

    # Sanity: both tokenisers produce the same ids on the task text.
    pairs = data.make_pref_examples(cfg)[: a.n_pairs]
    for p in pairs[:8]:
        for text in [p["prompt"], p["chosen"], p["rejected"]]:
            assert simple(text).input_ids == hf(text, add_special_tokens=False).input_ids, text

    policy = load_policy(cfg, simple, os.path.join(a.run_dir, "dpo"), trainable=False)
    reference = load_policy(cfg, simple, os.path.join(a.run_dir, "sft"), trainable=False)

    l_ours = ours(cfg, simple, policy, reference, pairs)
    l_trl = trl_loss(cfg, hf, policy, reference, pairs)
    diff = abs(l_ours - l_trl)
    print(f"DPO loss on {len(pairs)} pairs  (log 2 = {math.log(2):.6f} would mean no learning)")
    print(f"  this repo : {l_ours:.6f}")
    print(f"  TRL       : {l_trl:.6f}")
    print(f"  |diff|    : {diff:.2e}  -> {'MATCH' if diff < 1e-4 else 'MISMATCH'}")
    sys.exit(0 if diff < 1e-4 else 1)


if __name__ == "__main__":
    main()
