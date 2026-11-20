"""Deterministic stand-ins for a HuggingFace tokenizer and a SentenceTransformer.

Shared by the similarity-vector tests and any test that needs to run the
chunking code without loading a real model.
"""
import hashlib
import re

import numpy as np


class FakeTokenizer:
    """Whitespace tokenizer shaped like a HF fast tokenizer.

    Calling it returns {'input_ids': [...]} and, with return_offsets_mapping=True,
    {'offset_mapping': [(start, end), ...]} giving character offsets of each
    whitespace-delimited token. add_special_tokens is accepted and ignored
    (the result never contains special tokens); they are only counted by
    num_special_tokens_to_add.
    """

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        spans = [m.span() for m in re.finditer(r'\S+', text)]
        out = {'input_ids': list(range(1, len(spans) + 1))}
        if return_offsets_mapping:
            out['offset_mapping'] = spans
        return out

    def num_special_tokens_to_add(self, pair=False):
        return 2


class FakeModel:
    """SentenceTransformer look-alike with deterministic embeddings.

    Each text maps to an L2-normalised vector of hashed character trigrams.
    Every encode() call is recorded in `.calls` as a dict holding the texts
    and keyword arguments, so tests can assert on what was embedded.
    """

    def __init__(self, dim=16, max_seq_length=128):
        self.dim = dim
        self.max_seq_length = max_seq_length
        self.tokenizer = FakeTokenizer()
        self.calls = []

    def _embed(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for i in range(max(len(text) - 2, 1)):
            h = hashlib.md5(text[i:i + 3].encode('utf-8')).digest()
            v[int.from_bytes(h[:4], 'big') % self.dim] += 1.0
        return v

    def encode(self, texts, batch_size=32, convert_to_numpy=True, normalize_embeddings=False):
        texts = list(texts)
        self.calls.append({
            'texts': texts, 'batch_size': batch_size,
            'convert_to_numpy': convert_to_numpy,
            'normalize_embeddings': normalize_embeddings,
        })
        out = np.stack([self._embed(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)
        if normalize_embeddings and len(out):
            out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        return out.astype(np.float32)
