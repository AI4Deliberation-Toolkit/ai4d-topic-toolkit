"""Apply a SimilarityProfile at query time: centring and standard-clause detection."""
from dataclasses import dataclass

import numpy as np
from django.db import transaction
from django.utils import timezone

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
            for k, v in ((profile.calibration or {}).get('percentiles') or {}).items()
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


class ProfileActivationError(Exception):
    """The requested activation is not allowed (the command turns it into CommandError)."""


def _percentile_keys(profile):
    return set(((profile.calibration or {}).get('percentiles') or {}).keys())


def _check_percentile(profile, value):
    if value not in _percentile_keys(profile):
        valid = ', '.join(sorted(_percentile_keys(profile))) or 'none'
        raise ProfileActivationError(
            f'default percentile {value!r} is not in the calibration of {profile.name!r} '
            f'(valid: {valid})')


def activate_profile(name, default_percentile=None, clear_default=False):
    """Make `name` the active profile of its (language, model_name, method).

    One transaction. The outgoing active row is locked, deactivated (saved) first, then
    the new one is activated and stamped reviewed. An outgoing profile that carries a
    default percentile blocks the swap unless the caller states a percentile or clears it.
    """
    if default_percentile is not None and clear_default:
        raise ProfileActivationError('default_percentile and clear_default are mutually exclusive')
    with transaction.atomic():
        try:
            profile = SimilarityProfile.objects.get(name=name)
        except SimilarityProfile.DoesNotExist:
            raise ProfileActivationError(f'no similarity profile named {name!r}')
        if default_percentile is not None:
            _check_percentile(profile, default_percentile)
        outgoing = SimilarityProfile.objects.select_for_update().filter(
            language=profile.language, model_name=profile.model_name,
            method=profile.method, is_active=True).first()
        if outgoing is not None and outgoing.pk == profile.pk:
            if default_percentile is not None or clear_default:
                profile.default_percentile = None if clear_default else default_percentile
                profile.save(update_fields=['default_percentile'])
            return profile
        if (outgoing is not None and outgoing.default_percentile
                and default_percentile is None and not clear_default):
            raise ProfileActivationError(
                f'the active profile {outgoing.name!r} has default percentile '
                f'{outgoing.default_percentile!r}; state the new default explicitly '
                '(a percentile) or clear it, so the swap does not silently change what '
                'the gateway sees')
        if outgoing is not None:
            outgoing.is_active = False
            outgoing.save(update_fields=['is_active'])
        profile.is_active = True
        profile.reviewed_at = timezone.now()
        if clear_default:
            profile.default_percentile = None
        elif default_percentile is not None:
            profile.default_percentile = default_percentile
        profile.save()
        return profile


def deactivate_profile(name):
    """Switch `name` off, so its (language, model_name, method) has no active profile.

    One transaction, row locked. `default_percentile` and `reviewed_at` are kept, so a
    later activation restores the same behaviour. An inactive profile is left as is.
    """
    with transaction.atomic():
        profile = SimilarityProfile.objects.select_for_update().filter(name=name).first()
        if profile is None:
            raise ProfileActivationError(f'no similarity profile named {name!r}')
        if profile.is_active:
            profile.is_active = False
            profile.save(update_fields=['is_active'])
        return profile
