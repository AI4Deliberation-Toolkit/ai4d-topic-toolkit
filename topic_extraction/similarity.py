"""Article-to-article similarity queries against the ArticleSimilarity store.

The public entry point is `find_similar`. Used by view functions in
`topic_extraction.views` and any downstream DRF/HTTP callers.

Order of operations (spec §6.5), fixed:

1. candidates: same platform, language, model_name and method as the source,
   not the source itself;
2. topic filter (`topic_slug`);
3. raw cosine for every candidate; when an active profile applies (and `raw`
   is not set) the source and candidates are centred; `score` is the centred
   cosine with a profile, the raw cosine without one; `z_score` is the z of
   `score` over this (topic-filtered) pool;
4. standard-clause filter (profile applied and not `include_standard_clauses`;
   a standard source gives no results);
5. group exclusion (`exclude_same_group`);
6. threshold (`min_score`; else, only with a profile and not `raw`:
   `min_percentile`, else the profile's default unless `no_threshold`),
   compared with the unrounded score;
7. sort by (-score, article_id), per-group cap (ungrouped not capped), top k.
"""
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from topic_extraction.models import ArticleSimilarity, ArticleTopic, Topic
from topic_extraction.similarity_profile import get_active_profile

logger = logging.getLogger(__name__)

Z_POOL_MIN = 10


@dataclass
class SimilarOptions:
    k: int = 10
    topic_slug: Optional[str] = None
    exclude_same_group: bool = False
    max_per_group: Optional[int] = None
    include_standard_clauses: bool = False
    min_score: Optional[float] = None
    min_percentile: Optional[str] = None
    no_threshold: bool = False
    raw: bool = False


@dataclass
class SimilarityResult:
    platform: str
    article_id: str
    language: str
    score: float
    raw_score: float
    z_score: Optional[float]
    group: Optional[str]


@dataclass
class SimilarityResponse:
    results: list[SimilarityResult]
    profile: Optional[str]
    source_standard_clause: bool
    threshold: Optional[float]


class SourceNotFoundError(Exception):
    """Raised when the source article has no ArticleSimilarity row."""


class UnknownTopicSlugError(Exception):
    """Raised when a topic_slug filter value is not a known Topic slug."""


def find_similar(
    platform: str,
    article_id: str,
    options: Optional[SimilarOptions] = None,
) -> SimilarityResponse:
    """Returns up to `options.k` articles similar to (platform, article_id).

    See the module docstring for the order of operations.

    Raises:
        SourceNotFoundError: source article has no ArticleSimilarity row.
        UnknownTopicSlugError: topic_slug is not a known leaf or parent slug.
    """
    options = options or SimilarOptions()

    # 1. Source and candidate pool.
    source = ArticleSimilarity.objects.filter(
        platform=platform, article_id=article_id
    ).first()
    if source is None:
        raise SourceNotFoundError(f'No ArticleSimilarity for {platform}/{article_id}')

    candidates = list(
        ArticleSimilarity.objects.filter(
            platform=platform,
            language=source.language,
            model_name=source.model_name,
            method=source.method,
        ).exclude(article_id=article_id).order_by('article_id')
    )

    # 2. Topic filter.
    if options.topic_slug:
        candidates = _filter_by_topic_slug(candidates, options.topic_slug)

    # 3. Profile, source vector and its standard-clause detection.
    profile = None if options.raw else get_active_profile(
        source.language, source.model_name, source.method)
    profile_name = profile.name if profile is not None else None

    d = len(source.vector)
    source_raw = np.asarray(source.vector, dtype=np.float32).reshape(-1, d)
    source_standard = False
    if profile is not None:
        source_centred = profile.center(source_raw)
        source_standard = bool(profile.standard_mask(
            source_centred, [source.title_key], [source.title_key_version])[0])

    # A candidate whose vector length differs from the source's cannot be
    # compared (and a multiple of d would reshape into silently wrong rows).
    matching = [c for c in candidates if len(c.vector) == d]
    if len(matching) != len(candidates):
        logger.warning(
            'find_similar: skipped %d candidate(s) whose vector length differs '
            'from the source vector length', len(candidates) - len(matching))
        candidates = matching

    # The threshold of step 6, known now so the early returns report it too.
    threshold = _threshold(options, profile)

    if not candidates:
        return SimilarityResponse(
            results=[], profile=profile_name,
            source_standard_clause=source_standard, threshold=threshold)

    # Scores and z over the topic-filtered pool.
    candidate_raw = np.asarray(
        [c.vector for c in candidates], dtype=np.float32).reshape(-1, d)
    raw_scores = _cosine(source_raw[0], candidate_raw)
    if profile is not None:
        candidate_centred = profile.center(candidate_raw)
        scores = _cosine(source_centred[0], candidate_centred)
        standard = profile.standard_mask(
            candidate_centred,
            [c.title_key for c in candidates],
            [c.title_key_version for c in candidates],
        )
    else:
        scores = raw_scores
        standard = np.zeros(len(candidates), dtype=bool)
    z_scores = _z_scores(scores)

    # 4. Standard-clause filter.
    keep = list(range(len(candidates)))
    if profile is not None and not options.include_standard_clauses:
        if source_standard:
            return SimilarityResponse(
                results=[], profile=profile_name,
                source_standard_clause=True, threshold=threshold)
        keep = [i for i in keep if not standard[i]]

    # 5. Group exclusion (ungrouped candidates are never dropped).
    if options.exclude_same_group and source.group is not None:
        keep = [i for i in keep if candidates[i].group != source.group]

    # 6. Threshold (computed above), on the unrounded score.
    if threshold is not None:
        keep = [i for i in keep if scores[i] >= threshold]

    # 7. Sort, per-group cap, top k.
    keep.sort(key=lambda i: (-scores[i], candidates[i].article_id))
    if options.max_per_group is not None:
        keep = _cap_per_group(keep, candidates, options.max_per_group)
    keep = keep[:options.k]

    results = [
        SimilarityResult(
            platform=candidates[i].platform,
            article_id=candidates[i].article_id,
            language=candidates[i].language,
            score=round(float(scores[i]), 4),
            raw_score=round(float(raw_scores[i]), 4),
            z_score=z_scores[i],
            group=candidates[i].group,
        )
        for i in keep
    ]
    return SimilarityResponse(
        results=results, profile=profile_name,
        source_standard_clause=source_standard, threshold=threshold)


def _cosine(source_vec, matrix):
    """Cosine of one vector against each row; a zero vector scores 0.0.

    Never returns NaN or inf.
    """
    s = np.asarray(source_vec, dtype=np.float64)
    m = np.asarray(matrix, dtype=np.float64)
    denom = np.linalg.norm(m, axis=1) * np.linalg.norm(s)
    out = np.zeros(m.shape[0], dtype=np.float64)
    np.divide(m @ s, denom, out=out, where=denom > 0)
    out[~np.isfinite(out)] = 0.0
    return out


def _z_scores(scores):
    """z of each score over the pool; None below Z_POOL_MIN, 0.0 when std is 0."""
    if len(scores) < Z_POOL_MIN:
        return [None] * len(scores)
    mean = float(np.mean(scores))
    std = float(np.std(scores))
    if not std > 0 or not np.isfinite(std):
        return [0.0] * len(scores)
    return [round(float((s - mean) / std), 4) for s in scores]


def _threshold(options, profile):
    """The threshold to apply, or None."""
    if options.min_score is not None:
        return float(options.min_score)
    if profile is None:   # also the `raw` case: no profile was looked up
        return None
    if options.min_percentile is not None:
        return profile.percentiles.get(options.min_percentile)
    if profile.default_percentile and not options.no_threshold:
        return profile.percentiles.get(profile.default_percentile)
    return None


def _cap_per_group(ordered, candidates, max_per_group):
    """Keep at most max_per_group per group, in order; ungrouped not capped."""
    counts: dict[str, int] = {}
    kept = []
    for i in ordered:
        group = candidates[i].group
        if group is not None:
            if counts.get(group, 0) >= max_per_group:
                continue
            counts[group] = counts.get(group, 0) + 1
        kept.append(i)
    return kept


def _filter_by_topic_slug(candidates, topic_slug):
    """Filter candidates to only those whose latest ArticleTopic.normalized
    contains the resolved slug set. Parent slugs expand to ACTIVE leaves under
    them. Inactive slugs never match (consistent with GET /api/topics behavior
    from Phase 1).

    See spec section 4c for full semantics.
    """
    topic = Topic.objects.filter(slug=topic_slug).first()
    if topic is None:
        raise UnknownTopicSlugError(topic_slug)

    if topic.parent_id is None:
        # Parent slug: expand to active leaves.
        matched_slugs = set(
            topic.children.filter(is_active=True).values_list('slug', flat=True)
        )
    else:
        # Leaf slug: must be active.
        if not topic.is_active:
            return []
        matched_slugs = {topic_slug}

    if not matched_slugs:
        return []

    # Pull latest ArticleTopic per (platform, article_id) for the candidate set.
    candidate_keys = {(c.platform, c.article_id) for c in candidates}
    candidate_platforms = {k[0] for k in candidate_keys}
    candidate_article_ids = {k[1] for k in candidate_keys}
    latest_topics: dict[tuple[str, str], ArticleTopic] = {}
    for at in ArticleTopic.objects.filter(
        platform__in=candidate_platforms,
        article_id__in=candidate_article_ids,
    ).order_by('-computed_at', '-id'):
        key = (at.platform, at.article_id)
        if key in candidate_keys and key not in latest_topics:
            latest_topics[key] = at

    def matches(candidate):
        at = latest_topics.get((candidate.platform, candidate.article_id))
        if at is None:
            return False
        normalized_slugs = {n.get('topic_id') for n in (at.normalized or [])}
        return bool(normalized_slugs & matched_slugs)

    return [c for c in candidates if matches(c)]
