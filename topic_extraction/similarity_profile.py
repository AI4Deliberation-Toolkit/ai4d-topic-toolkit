"""Apply a SimilarityProfile at query time: centring and standard-clause detection."""
from dataclasses import dataclass

import numpy as np

from topic_extraction.models import SimilarityProfile
from topic_extraction.similarity_titles import hash_title

CALIBRATION_PERCENTILES = ('50', '90', '95', '99', '99.9')


def center_vectors(vectors, mean, components):
    """Subtract the mean, remove projections on the components, renormalise.

    A row that ends up all zeros stays all zeros (no NaN).
    """
    v = np.asarray(vectors, dtype=np.float32) - np.asarray(mean, dtype=np.float32)
    comps = np.asarray(components, dtype=np.float32)
    if comps.shape[0]:
        v = v - (v @ comps.T) @ comps
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, np.float32(1.0))
    return (v / safe).astype(np.float32)


@dataclass(frozen=True)
class AppliedProfile:
    name: str
    mean: np.ndarray
    components: np.ndarray
    standard_title_hashes: frozenset
    title_key_version: int
    centroids: np.ndarray
    centroid_thresholds: np.ndarray
    percentiles: dict
    default_percentile: str | None

    @classmethod
    def from_model(cls, profile):
        mean = np.asarray(profile.mean, dtype=np.float32)
        d = mean.shape[0]
        components = np.asarray(profile.components or [], dtype=np.float32).reshape(-1, d)
        clauses = profile.clause_centroids or []
        centroids = np.asarray(
            [c['vector'] for c in clauses], dtype=np.float32).reshape(-1, d)
        thresholds = np.asarray(
            [c['threshold'] for c in clauses], dtype=np.float32).reshape(-1)
        percentiles = {
            k: float(v)
            for k, v in (profile.calibration or {}).get('percentiles', {}).items()
        }
        return cls(
            name=profile.name,
            mean=mean,
            components=components,
            standard_title_hashes=frozenset(
                hash_title(t['title']) for t in (profile.standard_titles or [])),
            title_key_version=profile.title_key_version,
            centroids=centroids,
            centroid_thresholds=thresholds,
            percentiles=percentiles,
            default_percentile=profile.default_percentile,
        )

    def center(self, vectors):
        return center_vectors(vectors, self.mean, self.components)

    def standard_mask(self, centred, title_keys, title_key_versions):
        centred = np.asarray(centred, dtype=np.float32)
        mask = np.zeros(centred.shape[0], dtype=bool)
        if self.centroids.shape[0]:
            sims = centred @ self.centroids.T
            mask |= (sims >= self.centroid_thresholds[None, :]).any(axis=1)
        for i, (key, ver) in enumerate(zip(title_keys, title_key_versions)):
            if (key is not None and ver == self.title_key_version
                    and key in self.standard_title_hashes):
                mask[i] = True
        return mask


def get_active_profile(language, model_name, method):
    profile = SimilarityProfile.objects.filter(
        language=language, model_name=model_name, method=method, is_active=True,
    ).first()
    return AppliedProfile.from_model(profile) if profile else None
