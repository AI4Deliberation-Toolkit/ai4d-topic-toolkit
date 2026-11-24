"""Build a SimilarityProfile from a corpus: the maths, without the embedding or the database.

Pure numpy. Used by `build_similarity_profile`, which embeds the corpus in memory and
stores only the aggregates computed here (no per-article rows, ids or text). Nothing
here builds an n x n matrix: the corpus is ~30k x 768 float32.
"""
import json
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from topic_extraction.similarity_profile import CALIBRATION_PERCENTILES
from topic_extraction.similarity_titles import SEED_TITLE_CLASSES, normalize_title

DEFAULT_SEED = 20261119
DEFAULT_COMPONENTS = 1  # provisional: rollout step 2's report sets the final default
DEFAULT_MIN_CONSULTATIONS = 20
MIN_CENTROID_MEMBERS = 20
CALIBRATION_PAIRS = 200_000

_MEMBER_PERCENTILE = 10
_NEGATIVE_PERCENTILE = 99.9
_PAIR_CHUNK = 8192  # pairs per cosine chunk in calibrate (8192 x 768 x 4 B ~ 25 MB per side)
_MAX_DRAW_ROUNDS = 20


class CorpusTooSmallError(ValueError):
    """The corpus cannot support the requested computation."""


@dataclass(frozen=True)
class CorpusRow:
    consultation_id: str
    ministry: str | None
    title: str
    body: str


def read_corpus(path: str) -> tuple[dict, list[CorpusRow]]:
    """Read an `export_similarity_corpus` JSONL: header line, then one article per line."""
    with open(path, encoding='utf-8') as f:
        first = f.readline()
        try:
            header = json.loads(first) if first.strip() else None
        except json.JSONDecodeError:
            header = None
        if not isinstance(header, dict) or 'source' not in header:
            raise ValueError(f'{path}: line 1 is not a corpus header (no "source" key)')
        rows = []
        for lineno, line in enumerate(f, start=2):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                rows.append(CorpusRow(
                    consultation_id=str(obj['consultation_id']),
                    ministry=obj.get('ministry'),
                    title=obj.get('title') or '',
                    body=obj.get('body') or '',
                ))
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f'{path}: line {lineno} is not a corpus article ({exc})')
    return header, rows


def read_exclude_file(path: str, language: str) -> set[str]:
    """Normalised titles from an exclude file; blank, `#` and unusable lines are dropped."""
    out = set()
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            normalized = normalize_title(line, language)
            if normalized is not None:
                out.add(normalized)
    return out


def fit_centering(vectors: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean `(d,)` and the top right-singular vectors of the mean-subtracted matrix
    `(n_components, d)`, orthonormal, float32. Signs are fixed (largest coordinate
    positive) so the output does not depend on the LAPACK build."""
    vectors = np.asarray(vectors, dtype=np.float32)
    n, d = vectors.shape
    if n_components < 0:
        raise ValueError('n_components must be >= 0')
    if n_components > d:
        raise ValueError(f'n_components ({n_components}) exceeds the dimension ({d})')
    if n_components and n_components >= n:
        raise CorpusTooSmallError(
            f'{n_components} components need more than {n} vectors')
    mean = vectors.mean(axis=0, dtype=np.float64)
    if not n_components:
        return mean.astype(np.float32), np.zeros((0, d), dtype=np.float32)
    centred = (vectors - mean.astype(np.float32)).astype(np.float64)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    comps = vt[:n_components]
    signs = np.sign(comps[np.arange(n_components), np.abs(comps).argmax(axis=1)])
    comps = comps * np.where(signs == 0, 1.0, signs)[:, None]
    return mean.astype(np.float32), comps.astype(np.float32)


@dataclass
class StandardTitles:
    entries: list[dict]
    excluded_seed: list[str]
    excluded_learned: list[str]


def _consultation_counts(normalized, consultation_ids) -> dict[str, int]:
    seen = defaultdict(set)
    for title, cid in zip(normalized, consultation_ids, strict=True):
        if title is not None:
            seen[title].add(cid)
    return {title: len(cids) for title, cids in seen.items()}


def learn_standard_titles(normalized: list[str | None], consultation_ids: list[str],
                          language: str, min_consultations: int,
                          excluded: set[str]) -> StandardTitles:
    """Seed titles (always, unless excluded) then titles seen in >= `min_consultations`
    distinct consultations (each its own class), by count desc."""
    counts = _consultation_counts(normalized, consultation_ids)
    entries, excluded_seed, seed_titles = [], [], set()
    for cls, titles in SEED_TITLE_CLASSES.get(language, {}).items():
        for title in titles:
            seed_titles.add(title)
            if title in excluded:
                excluded_seed.append(title)
            else:
                entries.append({'title': title, 'class': cls,
                                'consultations': counts.get(title, 0)})
    learned = sorted(
        ((title, n) for title, n in counts.items()
         if title not in seed_titles and n >= min_consultations),
        key=lambda item: (-item[1], item[0]))
    excluded_learned = []
    for title, n in learned:
        if title in excluded:
            excluded_learned.append(title)
        else:
            entries.append({'title': title, 'class': title, 'consultations': n})
    return StandardTitles(entries, excluded_seed, excluded_learned)


def article_classes(normalized: list[str | None], standard: StandardTitles) -> list[str | None]:
    """Each article's standard class by exact normalised title, else None."""
    by_title = {e['title']: e['class'] for e in standard.entries}
    return [by_title.get(t) if t is not None else None for t in normalized]


def _token_matcher(titles):
    """Return f(title) -> (equals, contains): whole-token match against `titles`."""
    title_set = set(titles)
    max_len = max((len(t.split()) for t in title_set), default=0)

    def match(title):
        if title is None or not title_set:
            return False, False
        if title in title_set:
            return True, True
        tokens = title.split()
        for i in range(len(tokens)):
            for j in range(i + 1, min(len(tokens), i + max_len) + 1):
                if ' '.join(tokens[i:j]) in title_set:
                    return False, True
        return False, False

    return match


def seed_match_counts(normalized: list[str | None], language: str) -> dict:
    """Articles whose title equals a seed title, and whose title contains one as whole
    tokens (`contains` includes the exact matches)."""
    seeds = [t for titles in SEED_TITLE_CLASSES.get(language, {}).values() for t in titles]
    match = _token_matcher(seeds)
    exact = contains = 0
    for title in normalized:
        eq, inside = match(title)
        exact += eq
        contains += inside
    return {'exact': exact, 'contains': contains}


def centroid_negatives(normalized: list[str | None], standard: StandardTitles) -> np.ndarray:
    """True for articles with a usable title that neither equals nor contains a standard title."""
    match = _token_matcher(e['title'] for e in standard.entries)
    return np.array([t is not None and not match(t)[1] for t in normalized], dtype=bool)


def build_centroids(centred: np.ndarray, classes: list[str | None], negatives: np.ndarray,
                    min_members: int, untitled: np.ndarray | None = None) -> list[dict]:
    """One centroid per class with >= `min_members` members.

    threshold = max(p10 of the members' cosine, p99.9 of the negatives' cosine), rounded
    to 4 places. `untitled` (articles with an unusable title) gives `untitled_flags`;
    without it, `untitled_flags` is None.
    """
    centred = np.asarray(centred, dtype=np.float32)
    negatives = np.asarray(negatives, dtype=bool)
    if not negatives.any():
        raise CorpusTooSmallError('no negatives (articles with a usable, non-standard title)')
    members_of = defaultdict(list)
    for i, cls in enumerate(classes):
        if cls is not None:
            members_of[cls].append(i)
    big = sorted(((cls, idx) for cls, idx in members_of.items() if len(idx) >= min_members),
                 key=lambda item: (-len(item[1]), item[0]))
    if not big:
        return []
    vectors = []
    for _, idx in big:
        mean = centred[idx].mean(axis=0, dtype=np.float64)
        norm = np.linalg.norm(mean)
        vectors.append((mean / norm if norm > 0 else mean).astype(np.float32))
    cents = np.vstack(vectors)
    sims = centred @ cents.T  # (n, classes)
    out = []
    for col, (cls, idx) in enumerate(big):
        member_sims = sims[idx, col]
        negative_sims = sims[negatives, col]
        threshold = round(float(max(np.percentile(member_sims, _MEMBER_PERCENTILE),
                                    np.percentile(negative_sims, _NEGATIVE_PERCENTILE))), 4)
        t32 = np.float32(threshold)
        out.append({
            'class': cls,
            'vector': [float(x) for x in cents[col]],
            'threshold': threshold,
            'members': len(idx),
            'recall': float(np.mean(member_sims >= t32)),
            'false_flags': int(np.sum(negative_sims >= t32)),
            'untitled_flags': (None if untitled is None
                               else int(np.sum(sims[np.asarray(untitled, dtype=bool), col]
                                               >= t32))),
        })
    return out


def calibrate(centred: np.ndarray, consultation_ids: list[str], standard_mask: np.ndarray,
              seed: int, sample_size: int) -> dict:
    """Percentiles of the centred cosine over random pairs of non-standard articles from
    different consultations, drawn by index with `np.random.default_rng(seed)`."""
    if sample_size <= 0:
        raise ValueError('sample_size must be > 0')
    centred = np.asarray(centred, dtype=np.float32)
    pool = np.flatnonzero(~np.asarray(standard_mask, dtype=bool))
    _, codes = np.unique(np.asarray(consultation_ids, dtype=str),
                         return_inverse=True)
    pool_codes = codes[pool]
    if pool.size < 2 or np.unique(pool_codes).size < 2:
        raise CorpusTooSmallError(
            'no pair of non-standard articles from different consultations')
    rng = np.random.default_rng(seed)
    kept_i, kept_j, have = [], [], 0
    for _ in range(_MAX_DRAW_ROUNDS):
        if have >= sample_size:
            break
        draw = 2 * (sample_size - have)
        i = rng.integers(0, pool.size, size=draw)
        j = rng.integers(0, pool.size, size=draw)
        ok = pool_codes[i] != pool_codes[j]
        i, j = i[ok][:sample_size - have], j[ok][:sample_size - have]
        kept_i.append(i)
        kept_j.append(j)
        have += i.size
    if not have:
        raise CorpusTooSmallError(
            'no pair of non-standard articles from different consultations was drawn')
    left = pool[np.concatenate(kept_i)]
    right = pool[np.concatenate(kept_j)]
    sims = np.empty(have, dtype=np.float32)
    for s in range(0, have, _PAIR_CHUNK):
        e = min(s + _PAIR_CHUNK, have)
        sims[s:e] = np.einsum('ij,ij->i', centred[left[s:e]], centred[right[s:e]])
    levels = np.percentile(sims.astype(np.float64), [float(k) for k in CALIBRATION_PERCENTILES])
    return {
        'seed': int(seed),
        'sample_size': int(have),
        'percentiles': {k: float(v) for k, v in zip(CALIBRATION_PERCENTILES, levels)},
    }


def _unit(vectors):
    v = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return (v / np.where(norms > 0, norms, np.float32(1.0))).astype(np.float32)


def _topk_stats(vectors, cid_codes, ministry_codes, standard, k, block, filtered):
    """Top-k other-consultation neighbours per source, blockwise; aggregates only."""
    n = vectors.shape[0]
    sources = np.flatnonzero(~standard) if filtered else np.arange(n)
    counted_sources = pairs = same_ministry = standard_hits = 0
    for s in range(0, sources.size, block):
        src = sources[s:s + block]
        sims = vectors[src] @ vectors.T  # (block, n)
        sims[cid_codes[src][:, None] == cid_codes[None, :]] = -np.inf  # also drops self
        if filtered:
            sims[:, standard] = -np.inf
        rows = np.arange(src.size)
        has_any = np.zeros(src.size, dtype=bool)
        for _ in range(k):
            best = sims.argmax(axis=1)
            valid = np.isfinite(sims[rows, best])
            if not valid.any():
                break
            r, c = rows[valid], best[valid]
            has_any |= valid
            pairs += r.size
            src_min = ministry_codes[src[r]]
            same_ministry += int(np.sum((src_min >= 0) & (src_min == ministry_codes[c])))
            standard_hits += int(np.sum(standard[c]))
            sims[r, c] = -np.inf
        counted_sources += int(has_any.sum())
    return {
        'sources': counted_sources,
        'same_ministry_share': same_ministry / pairs if pairs else 0.0,
        'standard_share': standard_hits / pairs if pairs else 0.0,
    }


def evaluate(raw: np.ndarray, centred: np.ndarray, consultation_ids: list[str],
             ministries: list[str | None], standard_mask: np.ndarray, k: int = 5,
             block: int = 1024) -> dict:
    """Same-ministry and standard-clause shares of each article's other-consultation
    top-k, raw vs centred vs centred without standard clauses. Numbers only.

    `sources` counts the source articles that had at least one candidate; shares are
    over all (source, neighbour) pairs and are 0.0 when there are none.
    """
    if k < 1 or block < 1:
        raise ValueError('k and block must be >= 1')
    standard = np.asarray(standard_mask, dtype=bool)
    _, cid_codes = np.unique(np.asarray(consultation_ids, dtype=str),
                             return_inverse=True)
    ministry_index = {}
    ministry_codes = np.array(
        [-1 if m is None else ministry_index.setdefault(m, len(ministry_index))
         for m in ministries], dtype=np.int64)
    raw_u, centred_u = _unit(raw), _unit(centred)
    return {
        'raw': _topk_stats(raw_u, cid_codes, ministry_codes, standard, k, block, False),
        'centred': _topk_stats(centred_u, cid_codes, ministry_codes, standard, k, block, False),
        'centred_filtered': _topk_stats(centred_u, cid_codes, ministry_codes, standard, k,
                                        block, True),
    }
