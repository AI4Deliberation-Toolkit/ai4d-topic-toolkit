import numpy as np
from django.test import SimpleTestCase, TestCase

from topic_extraction.models import SimilarityProfile
from topic_extraction.similarity_profile import (
    CALIBRATION_PERCENTILES, AppliedProfile, center_vectors, get_active_profile,
)
from topic_extraction.similarity_titles import hash_title


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


class CenterVectorsTest(SimpleTestCase):
    def test_subtracts_mean_and_renormalises(self):
        out = center_vectors(
            np.array([[1, 1, 0]], dtype=np.float32),
            np.array([0.5, 0, 0], dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )
        np.testing.assert_allclose(out[0], _unit([0.5, 1, 0]), atol=1e-6)
        self.assertEqual(out.dtype, np.float32)

    def test_removes_component_projection(self):
        out = center_vectors(
            np.array([[1, 1, 0]], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            np.array([[1, 0, 0]], dtype=np.float32),
        )
        np.testing.assert_allclose(out[0], [0, 1, 0], atol=1e-6)

    def test_no_components(self):
        out = center_vectors(
            np.array([[0, 3, 4]], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )
        np.testing.assert_allclose(out[0], [0, 0.6, 0.8], atol=1e-6)

    def test_vector_equal_to_mean_gives_zeros(self):
        mean = np.array([0.2, 0.4, 0.1], dtype=np.float32)
        out = center_vectors(
            mean[None, :].copy(), mean, np.array([[1, 0, 0]], dtype=np.float32),
        )
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue((out == 0).all())


def _applied(hashes=(), version=1, centroids=None, thresholds=None):
    d = 3
    return AppliedProfile(
        name='p',
        mean=np.zeros(d, dtype=np.float32),
        components=np.zeros((0, d), dtype=np.float32),
        standard_title_hashes=frozenset(hashes),
        title_key_version=version,
        centroids=(np.zeros((0, d), dtype=np.float32) if centroids is None
                   else np.asarray(centroids, dtype=np.float32)),
        centroid_thresholds=(np.zeros(0, dtype=np.float32) if thresholds is None
                             else np.asarray(thresholds, dtype=np.float32)),
        percentiles={}, default_percentile=None,
    )


class StandardMaskTest(SimpleTestCase):
    def setUp(self):
        self.centred = np.array([[0, 1, 0], [0, 0, 1]], dtype=np.float32)

    def test_title_hash_match_same_version(self):
        p = _applied(hashes={hash_title('abc')})
        mask = p.standard_mask(self.centred, [hash_title('abc'), hash_title('x')], [1, 1])
        self.assertEqual(mask.tolist(), [True, False])

    def test_title_hash_ignored_for_other_version(self):
        p = _applied(hashes={hash_title('abc')},
                     centroids=[[0, 0, 1]], thresholds=[0.9])
        mask = p.standard_mask(self.centred, [hash_title('abc'), None], [0, None])
        self.assertEqual(mask.tolist(), [False, True])

    def test_centroid_at_threshold_counts(self):
        p = _applied(centroids=[[1, 0, 0]], thresholds=[0.0])
        mask = p.standard_mask(self.centred, [None, None], [None, None])
        self.assertEqual(mask.tolist(), [True, True])
        p = _applied(centroids=[[0, 1, 0]], thresholds=[1.0])
        mask = p.standard_mask(self.centred, [None, None], [None, None])
        self.assertEqual(mask.tolist(), [True, False])

    def test_null_title_key_uses_centroids_only(self):
        p = _applied(hashes={hash_title('abc')},
                     centroids=[[0, 1, 0]], thresholds=[0.5])
        mask = p.standard_mask(self.centred, [None, None], [1, 1])
        self.assertEqual(mask.tolist(), [True, False])

    def test_no_centroids_no_titles(self):
        mask = _applied().standard_mask(self.centred, [None, None], [None, None])
        self.assertEqual(mask.tolist(), [False, False])


def _make(**kw):
    base = dict(
        name='prof', language='el', model_name='m', method='mean',
        input_form='title+body', mean=[0.0, 0.0, 0.0], components=[],
        standard_titles=[], title_key_version=1, clause_centroids=[],
        calibration={'percentiles': {'50': 0.1, '99.9': 0.9}},
        default_percentile='95', is_active=True,
    )
    base.update(kw)
    return SimilarityProfile.objects.create(**base)


class ActiveProfileTest(TestCase):
    def test_constant(self):
        self.assertEqual(CALIBRATION_PERCENTILES, ('50', '90', '95', '99', '99.9'))

    def test_returns_none_without_active(self):
        _make(is_active=False)
        self.assertIsNone(get_active_profile('el', 'm', 'mean'))

    def test_matches_language_model_method(self):
        _make(method='other')
        self.assertIsNone(get_active_profile('el', 'm', 'mean'))
        self.assertIsNone(get_active_profile('en', 'm', 'other'))
        self.assertIsNone(get_active_profile('el', 'x', 'other'))
        self.assertEqual(get_active_profile('el', 'm', 'other').name, 'prof')

    def test_from_model_hashes_standard_titles(self):
        _make(
            standard_titles=[{'title': 'εναρξη ισχυος', 'class': 'entry_into_force'}],
            components=[[1, 0, 0]],
            clause_centroids=[{'class': 'a', 'vector': [0, 1, 0], 'threshold': 0.8,
                               'untitled_flags': 3}],
        )
        p = get_active_profile('el', 'm', 'mean')
        self.assertEqual(p.standard_title_hashes, frozenset({hash_title('εναρξη ισχυος')}))
        self.assertEqual(p.title_key_version, 1)
        self.assertEqual(p.components.shape, (1, 3))
        self.assertEqual(p.centroids.shape, (1, 3))
        self.assertEqual(p.centroid_thresholds.dtype, np.float32)
        self.assertEqual(p.percentiles, {'50': 0.1, '99.9': 0.9})
        self.assertEqual(p.default_percentile, '95')

    def test_from_model_null_percentiles(self):
        _make(calibration={'percentiles': None})
        p = get_active_profile('el', 'm', 'mean')
        self.assertEqual(p.percentiles, {})

    def test_from_model_empty(self):
        _make()
        p = get_active_profile('el', 'm', 'mean')
        self.assertEqual(p.components.shape, (0, 3))
        self.assertEqual(p.centroids.shape, (0, 3))
        self.assertEqual(p.centroid_thresholds.shape, (0,))
