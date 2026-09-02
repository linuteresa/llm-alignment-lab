"""A minimal, fully-offline word-level tokenizer for the ``tiny`` preset.

The tiny/CI path must run with **no downloads**, so instead of pulling a BPE
tokenizer from the hub we build a small word-level vocabulary from the synthetic
data's fixed template banks. It implements just enough of the HuggingFace
tokenizer surface that the rest of the code (which is written against the HF API)
works unchanged for both the tiny and the ``small`` (real HF) presets.

Word-level here means roughly one token per word / number / punctuation mark,
which keeps sequences short enough to fit the tiny model's context and matches
the granularity a real BPE tokenizer would use on these simple sentences.
"""

from __future__ import annotations

import re
from typing import List, Optional, Union

import torch

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+|\n|[^\sA-Za-z\d]")


class SimpleEncoding(dict):
    """dict that also allows attribute access (``enc.input_ids``)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(key) from exc


class SimpleWordTokenizer:
    def __init__(self, corpus: List[str]):
        self.pad_token = "<|pad|>"
        self.eos_token = "<|eos|>"
        self.bos_token = "<|bos|>"
        self.unk_token = "<|unk|>"
        specials = [self.pad_token, self.eos_token, self.bos_token, self.unk_token]

        vocab = list(specials)
        seen = set(vocab)
        for text in corpus:
            for tok in _TOKEN_RE.findall(text):
                if tok not in seen:
                    seen.add(tok)
                    vocab.append(tok)

        self.id2tok = vocab
        self.tok2id = {t: i for i, t in enumerate(vocab)}
        self.pad_token_id = self.tok2id[self.pad_token]
        self.eos_token_id = self.tok2id[self.eos_token]
        self.bos_token_id = self.tok2id[self.bos_token]
        self.unk_token_id = self.tok2id[self.unk_token]
        self.padding_side = "right"
        self._special_ids = {self.pad_token_id, self.eos_token_id,
                             self.bos_token_id, self.unk_token_id}

    # --------------------------------------------------------------- basics
    def __len__(self) -> int:
        return len(self.id2tok)

    def add_special_tokens(self, mapping: dict) -> int:  # already present
        return 0

    def _encode_one(self, text: str) -> List[int]:
        return [self.tok2id.get(t, self.unk_token_id)
                for t in _TOKEN_RE.findall(text)]

    # ------------------------------------------------------------- __call__
    def __call__(self, text: Union[str, List[str]], return_tensors: Optional[str] = None,
                 padding: bool = False, truncation: bool = False,
                 max_length: Optional[int] = None, add_special_tokens: bool = True):
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        seqs = [self._encode_one(t) for t in texts]
        if truncation and max_length:
            seqs = [s[:max_length] for s in seqs]

        attn = [[1] * len(s) for s in seqs]
        if padding and len(seqs) > 1:
            width = max(len(s) for s in seqs)
            for i, s in enumerate(seqs):
                n = width - len(s)
                if self.padding_side == "left":
                    seqs[i] = [self.pad_token_id] * n + s
                    attn[i] = [0] * n + attn[i]
                else:
                    seqs[i] = s + [self.pad_token_id] * n
                    attn[i] = attn[i] + [0] * n

        if return_tensors == "pt":
            ids = torch.tensor(seqs, dtype=torch.long)
            am = torch.tensor(attn, dtype=torch.long)
        else:
            ids, am = (seqs[0], attn[0]) if single else (seqs, attn)
        return SimpleEncoding(input_ids=ids, attention_mask=am)

    # -------------------------------------------------------------- decode
    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        toks = []
        for i in ids:
            i = int(i)
            if skip_special_tokens and i in self._special_ids:
                continue
            toks.append(self.id2tok[i] if 0 <= i < len(self.id2tok) else self.unk_token)
        return " ".join(toks)

    def batch_decode(self, batch, skip_special_tokens: bool = True) -> List[str]:
        if isinstance(batch, torch.Tensor):
            batch = batch.tolist()
        return [self.decode(row, skip_special_tokens) for row in batch]
