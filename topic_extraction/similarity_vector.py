"""Full-text similarity vector (method 'chunked-mean-v1').

The article (optionally prefixed with its title) is cut into pieces of
SIMILARITY_PIECE_TOKENS tokens, at most SIMILARITY_MAX_PIECES of them. Each
piece is embedded, and the L2-normalised mean of the piece embeddings is the
vector. The model's max_seq_length is never modified; instead the piece size is
checked against it (build_method) so a misconfiguration fails loudly.
"""
from dataclasses import dataclass

import numpy as np
from django.conf import settings

from topic_extraction import taxonomy

E5_PREFIX = 'query: '

_models: dict = {}      # model name -> loaded second model
_failed: dict = {}      # model name -> error message of the failed load


class SimilaritySettingsError(Exception):
    """The similarity settings cannot work with the configured model."""


def similarity_model_name() -> str:
    return settings.SIMILARITY_MODEL_NAME


def get_similarity_model():
    """The topic model when the names match (no cache of its own), else a
    second SentenceTransformer cached per name. A failed load is remembered
    so the live path does not retry a download on every extract."""
    name = similarity_model_name()
    if name == settings.EMBEDDING_MODEL_NAME:
        return taxonomy.get_embedding_model()
    if name in _failed:
        raise SimilaritySettingsError(_failed[name])
    if name not in _models:
        from sentence_transformers import SentenceTransformer
        try:
            _models[name] = SentenceTransformer(name)
        except Exception as exc:
            msg = f'could not load similarity model {name!r}: {exc}'
            _failed[name] = msg
            raise SimilaritySettingsError(msg) from exc
    return _models[name]


def reset_similarity_model_cache() -> None:
    _models.clear()
    _failed.clear()


def uses_e5_prefix(model_name: str) -> bool:
    return 'e5' in model_name.lower()


def build_method(model, model_name: str) -> str:
    piece = settings.SIMILARITY_PIECE_TOKENS
    maxp = settings.SIMILARITY_MAX_PIECES
    if piece < 1 or maxp < 1:
        raise SimilaritySettingsError(
            f'SIMILARITY_PIECE_TOKENS ({piece}) and SIMILARITY_MAX_PIECES ({maxp}) must be >= 1')
    e5 = uses_e5_prefix(model_name)
    tok = model.tokenizer
    prefix = len(tok(E5_PREFIX, add_special_tokens=False)['input_ids']) if e5 else 0
    special = tok.num_special_tokens_to_add(pair=False)
    required = piece + prefix + special
    if required > model.max_seq_length:
        raise SimilaritySettingsError(
            f'piece tokens {piece} + prefix tokens {prefix} + special tokens {special} = '
            f'{required} exceeds the model window {model.max_seq_length}')
    return f'chunked-mean-v1-p{piece}-m{maxp}' + ('-q' if e5 else '')


def split_pieces(tokenizer, text: str, piece_tokens: int, max_pieces: int) -> list[str]:
    # verbose=False: we cut the pieces ourselves, so the tokenizer's "sequence
    # longer than the maximum" warning is meaningless here.
    offsets = tokenizer(text, add_special_tokens=False,
                        return_offsets_mapping=True, verbose=False)['offset_mapping']
    pieces = []
    for start in range(0, len(offsets), piece_tokens):
        end = min(start + piece_tokens, len(offsets))
        piece = text[offsets[start][0]:offsets[end - 1][1]].strip()
        if piece:
            pieces.append(piece)
    return pieces[:max_pieces]


def compose_input(article: str, title: str | None) -> str:
    title = (title or '').strip()
    return f'{title}\n\n{article}' if title else article


def embed_texts(model, model_name: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """One row per text: the renormalised mean of its pieces' embeddings.
    Raises ValueError if a text yields no pieces."""
    prefix = E5_PREFIX if uses_e5_prefix(model_name) else ''
    piece_tokens = settings.SIMILARITY_PIECE_TOKENS
    max_pieces = settings.SIMILARITY_MAX_PIECES
    flat, counts = [], []
    for i, text in enumerate(texts):
        pieces = split_pieces(model.tokenizer, text, piece_tokens, max_pieces)
        if not pieces:
            raise ValueError(f'text {i} yields no pieces')
        counts.append(len(pieces))
        flat.extend(prefix + p for p in pieces)
    emb = model.encode(flat, batch_size=batch_size, convert_to_numpy=True,
                       normalize_embeddings=True)
    rows, pos = [], 0
    for n in counts:
        mean = emb[pos:pos + n].mean(axis=0)
        rows.append(mean / max(float(np.linalg.norm(mean)), 1e-12))
        pos += n
    return np.stack(rows).astype(np.float32)


@dataclass(frozen=True)
class SimilarityVector:
    vector: list[float]
    model_name: str
    method: str
    has_title: bool


def compute_similarity_vector(article: str, title: str | None) -> SimilarityVector:
    """The single entry point used by the extract pipeline (patched in tests)."""
    name = similarity_model_name()
    model = get_similarity_model()
    method = build_method(model, name)
    has_title = bool((title or '').strip())
    vec = embed_texts(model, name, [compose_input(article, title)])[0]
    return SimilarityVector(vector=[float(x) for x in vec], model_name=name,
                            method=method, has_title=has_title)
