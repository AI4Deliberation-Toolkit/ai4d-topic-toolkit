import math

import numpy as np
from django.core.management import call_command
from django.test import TestCase

from topic_extraction.models import (
    ArticleEmbedding, ArticleSimilarity, ArticleTopic, SimilarityProfile, Topic,
)
from topic_extraction.similarity import (
    SimilarOptions, SourceNotFoundError, UnknownTopicSlugError, find_similar,
)
from topic_extraction.similarity_titles import hash_title


def _row(article_id, vector, group=None, title_key=None, version=None,
         method='m1', model='mpnet', language='el', platform='opengov'):
    """Convenience: create an ArticleSimilarity row with a Python list vector."""
    return ArticleSimilarity.objects.create(
        platform=platform,
        article_id=article_id,
        language=language,
        vector=[float(x) for x in vector],
        model_name=model,
        method=method,
        has_title=title_key is not None,
        group=group,
        title_key=title_key,
        title_key_version=version,
    )


def _profile(mean, components=(), standard_titles=(), centroids=(), percentiles=None,
             default=None, version=1, method='m1', model='mpnet', language='el',
             name='p1', active=True):
    """Convenience: create a SimilarityProfile.

    standard_titles: normalised titles; centroids: (vector, threshold) pairs.
    """
    return SimilarityProfile.objects.create(
        name=name,
        language=language,
        model_name=model,
        method=method,
        input_form=SimilarityProfile.INPUT_BODY,
        mean=[float(x) for x in mean],
        components=[[float(x) for x in c] for c in components],
        standard_titles=[{'title': t} for t in standard_titles],
        title_key_version=version,
        clause_centroids=[
            {'vector': [float(x) for x in v], 'threshold': float(t)} for v, t in centroids
        ],
        calibration={'percentiles': dict(percentiles or {})},
        default_percentile=default,
        is_active=active,
    )


def _at(c):
    """A unit vector whose cosine with [1, 0, 0] is c."""
    return [c, math.sqrt(1.0 - c * c), 0.0]


def _ids(response):
    return [r.article_id for r in response.results]


def _make_topic_row(article_id, platform, language, slugs):
    """Convenience: create an ArticleTopic with a normalized list of slugs."""
    return ArticleTopic.objects.create(
        article_id=article_id,
        platform=platform,
        language=language,
        language_source='detected',
        raw_topics=[],
        normalized=[{'topic_id': s, 'score': 1.0, 'raw_score': 0.8} for s in slugs],
        backend='embedding_similarity',
        taxonomy_version='test',
    )


STANDARD = hash_title('εναρξη ισχυος')
PERCENTILES = {'50': 0.1, '90': 0.5, '95': 0.6, '99': 0.8, '99.9': 0.95}


# --- carried over from v1, now on ArticleSimilarity rows -----------------------

class FindSimilarHappyPathTest(TestCase):
    def setUp(self):
        _row('src', [1.0, 0.0, 0.0])
        _row('near', [0.9, 0.1, 0.0])
        _row('far', [0.0, 1.0, 0.0])
        _row('medium', [0.7, 0.7, 0.0])

    def test_returns_ranked_list_excluding_source(self):
        ids = _ids(find_similar('opengov', 'src', SimilarOptions(k=10)))
        self.assertNotIn('src', ids)
        self.assertEqual(ids, ['near', 'medium', 'far'])

    def test_default_options(self):
        response = find_similar('opengov', 'src')
        self.assertEqual(len(response.results), 3)
        self.assertIsNone(response.profile)
        self.assertFalse(response.source_standard_clause)
        self.assertIsNone(response.threshold)

    def test_respects_k_parameter(self):
        self.assertEqual(len(find_similar('opengov', 'src', SimilarOptions(k=2)).results), 2)

    def test_k_larger_than_pool(self):
        self.assertEqual(len(find_similar('opengov', 'src', SimilarOptions(k=100)).results), 3)

    def test_results_include_required_fields(self):
        r = find_similar('opengov', 'src', SimilarOptions(k=1)).results[0]
        self.assertEqual(r.platform, 'opengov')
        self.assertEqual(r.article_id, 'near')
        self.assertEqual(r.language, 'el')
        self.assertIsNone(r.group)
        self.assertIsNone(r.z_score)
        self.assertEqual(r.score, r.raw_score)

    def test_scores_rounded_to_4_decimals(self):
        r = find_similar('opengov', 'src', SimilarOptions(k=1)).results[0]
        for value in (r.score, r.raw_score):
            formatted = f'{value:.10f}'.rstrip('0').rstrip('.')
            decimals = formatted.split('.')[1] if '.' in formatted else ''
            self.assertLessEqual(len(decimals), 4, f'more than 4 decimals: {value}')


class VectorLengthGuardTest(TestCase):
    LOGGER = 'topic_extraction.similarity'

    def test_mismatched_candidates_excluded_others_scored(self):
        _row('src', [1.0, 0.0, 0.0])
        _row('near', [0.9, 0.1, 0.0])
        _row('longer', [1.0, 0.0, 0.0, 0.0])
        _row('double', [1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        _row('far', [0.0, 1.0, 0.0])
        with self.assertLogs(self.LOGGER, level='WARNING') as cm:
            response = find_similar('opengov', 'src', SimilarOptions(k=10))
        self.assertEqual(_ids(response), ['near', 'far'])
        self.assertAlmostEqual(response.results[0].score, 0.9939, places=4)
        self.assertEqual(len(cm.records), 1)
        message = cm.records[0].getMessage()
        self.assertIn('2', message)
        for leaked in ('longer', 'double', 'near', 'src'):
            self.assertNotIn(leaked, message)

    def test_all_mismatched_gives_empty_results(self):
        _row('src', [1.0, 0.0, 0.0])
        _row('longer', [1.0, 0.0, 0.0, 0.0])
        with self.assertLogs(self.LOGGER, level='WARNING'):
            response = find_similar('opengov', 'src')
        self.assertEqual(response.results, [])


class FindSimilarMissingSourceTest(TestCase):
    def test_raises_source_not_found(self):
        with self.assertRaises(SourceNotFoundError):
            find_similar('opengov', 'does-not-exist', SimilarOptions(k=10))


class FindSimilarTopicSlugFilterTest(TestCase):
    def setUp(self):
        call_command('seed_taxonomy')
        _row('src', [1.0, 0.0, 0.0], language='en')
        _row('housing_match', [0.9, 0.1, 0.0], language='en')
        _row('education_match', [0.95, 0.05, 0.0], language='en')
        _row('no_topics', [0.85, 0.15, 0.0], language='en')

        _make_topic_row('src', 'opengov', 'en', ['housing'])
        _make_topic_row('housing_match', 'opengov', 'en', ['housing'])
        _make_topic_row('education_match', 'opengov', 'en', ['education_policy'])
        # 'no_topics' has no ArticleTopic row at all.

    def test_leaf_slug_filters_to_matching_articles(self):
        response = find_similar('opengov', 'src', SimilarOptions(topic_slug='housing'))
        self.assertEqual(_ids(response), ['housing_match'])

    def test_parent_slug_expands_to_active_leaves(self):
        response = find_similar('opengov', 'src', SimilarOptions(topic_slug='housing_urban'))
        self.assertIn('housing_match', _ids(response))

    def test_deactivated_slug_returns_empty(self):
        housing = Topic.objects.get(slug='housing')
        housing.is_active = False
        housing.save()
        response = find_similar('opengov', 'src', SimilarOptions(topic_slug='housing'))
        self.assertEqual(response.results, [])

    def test_unknown_slug_raises(self):
        with self.assertRaises(UnknownTopicSlugError):
            find_similar('opengov', 'src', SimilarOptions(topic_slug='does-not-exist'))

    def test_articles_with_empty_normalized_filtered_out(self):
        response = find_similar('opengov', 'src', SimilarOptions(topic_slug='housing'))
        self.assertNotIn('no_topics', _ids(response))


class FindSimilarEmptyPoolTest(TestCase):
    def test_returns_empty_results(self):
        _row('src', [1.0, 0.0])
        response = find_similar('opengov', 'src', SimilarOptions(k=10))
        self.assertEqual(response.results, [])
        self.assertIsNone(response.profile)
        self.assertFalse(response.source_standard_clause)
        self.assertIsNone(response.threshold)

    def test_empty_pool_with_profile_reports_profile_and_source_flag(self):
        _profile([0, 0, 0], standard_titles=['εναρξη ισχυος'],
                 percentiles=PERCENTILES, default='90')
        _row('src', [1.0, 0.0, 0.0], title_key=STANDARD, version=1)
        response = find_similar('opengov', 'src')
        self.assertEqual(response.results, [])
        self.assertEqual(response.profile, 'p1')
        self.assertTrue(response.source_standard_clause)
        self.assertEqual(response.threshold, PERCENTILES['90'])

    def test_empty_pool_reports_min_score_threshold(self):
        _row('src', [1.0, 0.0])
        response = find_similar('opengov', 'src', SimilarOptions(min_score=0.42))
        self.assertEqual(response.results, [])
        self.assertEqual(response.threshold, 0.42)

    def test_empty_pool_after_topic_filter_reports_threshold(self):
        call_command('seed_taxonomy')
        _profile([0, 0, 0], percentiles=PERCENTILES)
        _row('src', [1.0, 0.0, 0.0])
        _row('c1', [0.9, 0.1, 0.0])
        response = find_similar(
            'opengov', 'src', SimilarOptions(topic_slug='housing', min_score=0.25))
        self.assertEqual(response.results, [])
        self.assertEqual(response.threshold, 0.25)
        response = find_similar(
            'opengov', 'src', SimilarOptions(topic_slug='housing', min_percentile='99'))
        self.assertEqual(response.threshold, PERCENTILES['99'])


class FindSimilarZScoreTest(TestCase):
    def test_large_pool_returns_z_score_populated(self):
        _row('src', [1.0, 0.0])
        for i in range(12):
            _row(f'c{i}', [0.5 + 0.01 * i, 0.5 - 0.01 * i])
        for r in find_similar('opengov', 'src', SimilarOptions(k=12)).results:
            self.assertIsNotNone(r.z_score)

    def test_identical_candidates_zero_std_pool_ge_10(self):
        """std == 0 → z_score 0.0 for every result, not None."""
        _row('src', [1.0, 0.0])
        for i in range(12):
            _row(f'c{i}', [1.0, 0.0])
        results = find_similar('opengov', 'src', SimilarOptions(k=12)).results
        self.assertEqual(len(results), 12)
        for r in results:
            self.assertEqual(r.z_score, 0.0)
            self.assertEqual(r.raw_score, 1.0)


class FindSimilarStabilityTest(TestCase):
    def test_same_input_same_output(self):
        _row('src', [1.0, 0.0])
        _row('c1', [0.9, 0.1])
        _row('c2', [0.5, 0.5])
        _row('c3', [0.95, 0.05])
        r1 = find_similar('opengov', 'src', SimilarOptions(k=10))
        r2 = find_similar('opengov', 'src', SimilarOptions(k=10))
        self.assertEqual(r1, r2)


# --- v2 ------------------------------------------------------------------------

class CandidatePoolTest(TestCase):
    def test_reads_article_similarity_not_embedding(self):
        ArticleEmbedding.objects.create(
            platform='opengov', article_id='src', language='el',
            vector=[1.0, 0.0], embedding_model_name='mpnet',
        )
        ArticleEmbedding.objects.create(
            platform='opengov', article_id='c1', language='el',
            vector=[0.9, 0.1], embedding_model_name='mpnet',
        )
        with self.assertRaises(SourceNotFoundError):
            find_similar('opengov', 'src')

    def test_other_method_or_model_never_compared(self):
        _row('src', [1.0, 0.0, 0.0])
        _row('same', [0.5, 0.5, 0.0])
        _row('other_method', [1.0, 0.0, 0.0], method='m2')
        _row('other_model', [1.0, 0.0, 0.0], model='e5')
        self.assertEqual(_ids(find_similar('opengov', 'src')), ['same'])

    def test_profile_for_other_method_not_applied(self):
        _profile([0.5, 0, 0], standard_titles=['εναρξη ισχυος'],
                 percentiles=PERCENTILES, default='99', method='m2', name='other')
        _profile([0.5, 0, 0], percentiles=PERCENTILES, default='99', model='e5',
                 name='other_model')
        _row('src', [1.0, 0.0, 0.0])
        _row('c1', [1.0, 1.0, 0.0], title_key=STANDARD, version=1)
        response = find_similar('opengov', 'src')
        self.assertIsNone(response.profile)
        self.assertIsNone(response.threshold)
        self.assertEqual(_ids(response), ['c1'])
        self.assertEqual(response.results[0].score, response.results[0].raw_score)

    def test_other_language_and_platform_excluded(self):
        _row('src', [1.0, 0.0, 0.0])
        _row('same', [0.5, 0.5, 0.0])
        _row('other_lang', [1.0, 0.0, 0.0], language='en')
        _row('src', [1.0, 0.0, 0.0], platform='bridge')
        _row('other_platform', [1.0, 0.0, 0.0], platform='bridge')
        self.assertEqual(_ids(find_similar('opengov', 'src')), ['same'])


class GroupSwitchTest(TestCase):
    def test_exclude_same_group(self):
        _row('src', [1, 0, 0], group='g1')
        _row('a1', _at(0.9), group='g1')
        _row('b1', _at(0.8), group='g2')
        _row('u1', _at(0.7))
        self.assertEqual(_ids(find_similar('opengov', 'src')), ['a1', 'b1', 'u1'])
        response = find_similar('opengov', 'src', SimilarOptions(exclude_same_group=True))
        self.assertEqual(_ids(response), ['b1', 'u1'])
        self.assertEqual([r.group for r in response.results], ['g2', None])

    def test_exclude_same_group_noop_when_source_ungrouped(self):
        _row('src', [1, 0, 0])
        _row('a1', _at(0.9), group='g1')
        _row('u1', _at(0.8))
        response = find_similar('opengov', 'src', SimilarOptions(exclude_same_group=True))
        self.assertEqual(_ids(response), ['a1', 'u1'])

    def test_ungrouped_candidates_never_dropped(self):
        _row('src', [1, 0, 0], group='g1')
        _row('u1', _at(0.9))
        _row('u2', _at(0.8))
        response = find_similar(
            'opengov', 'src', SimilarOptions(exclude_same_group=True, max_per_group=1))
        self.assertEqual(_ids(response), ['u1', 'u2'])

    def test_max_per_group_caps_but_not_ungrouped(self):
        _row('src', [1, 0, 0])
        _row('a1', _at(0.95), group='a')
        _row('a2', _at(0.9), group='a')
        _row('a3', _at(0.85), group='a')
        _row('u1', _at(0.8))
        _row('u2', _at(0.7))
        response = find_similar('opengov', 'src', SimilarOptions(max_per_group=1))
        self.assertEqual(_ids(response), ['a1', 'u1', 'u2'])


class ProfileTest(TestCase):
    def test_score_is_centred_cosine_and_raw_score_kept(self):
        _profile([0.5, 0, 0])
        _row('src', [1, 0, 0])
        _row('c1', [1, 1, 0])
        response = find_similar('opengov', 'src')
        self.assertEqual(response.profile, 'p1')
        r = response.results[0]
        # centred: src → [1, 0, 0], c1 → [0.5, 1, 0] / |.|; cos = 0.5 / sqrt(1.25)
        self.assertEqual(r.score, round(0.5 / math.sqrt(1.25), 4))
        self.assertEqual(r.raw_score, round(1 / math.sqrt(2), 4))

    def test_score_uses_components(self):
        _profile([0, 0, 0], components=[[0, 1, 0]])
        _row('src', [1, 1, 0])
        _row('c1', [1, -1, 1])
        r = find_similar('opengov', 'src').results[0]
        # component removed: src → [1, 0, 0], c1 → [1, 0, 1] / sqrt(2)
        self.assertEqual(r.score, round(1 / math.sqrt(2), 4))
        self.assertEqual(r.raw_score, 0.0)

    def test_standard_candidate_dropped_by_title_hash(self):
        # Rows are written first; the profile is activated afterwards (§6.9).
        _row('src', [1, 0, 0])
        _row('std', _at(0.9), title_key=STANDARD, version=1)
        _row('plain', _at(0.8), title_key=hash_title('ορισμοι'), version=1)
        _profile([0, 0, 0], standard_titles=['εναρξη ισχυος'], version=1)
        response = find_similar('opengov', 'src')
        self.assertEqual(_ids(response), ['plain'])
        self.assertFalse(response.source_standard_clause)

    def test_older_title_key_version_checked_by_centroids_only(self):
        _profile([0, 0, 0], standard_titles=['εναρξη ισχυος'], version=2,
                 centroids=[([0, 0, 1], 0.9)])
        _row('src', [1, 0, 0])
        _row('old_far', _at(0.9), title_key=STANDARD, version=1)
        _row('old_near', [0.1, 0, 1], title_key=STANDARD, version=1)
        _row('new_far', _at(0.8), title_key=STANDARD, version=2)
        self.assertEqual(_ids(find_similar('opengov', 'src')), ['old_far'])

    def test_standard_source_gives_empty_and_flag(self):
        _profile([0, 0, 0], standard_titles=['εναρξη ισχυος'],
                 percentiles=PERCENTILES, default='50')
        _row('src', [1, 0, 0], title_key=STANDARD, version=1)
        _row('c1', _at(0.9))
        response = find_similar('opengov', 'src')
        self.assertEqual(response.results, [])
        self.assertTrue(response.source_standard_clause)
        self.assertEqual(response.profile, 'p1')
        self.assertEqual(response.threshold, PERCENTILES['50'])

    def test_standard_source_reports_min_score_threshold(self):
        _profile([0, 0, 0], standard_titles=['εναρξη ισχυος'],
                 percentiles=PERCENTILES, default='50')
        _row('src', [1, 0, 0], title_key=STANDARD, version=1)
        _row('c1', _at(0.9))
        response = find_similar('opengov', 'src', SimilarOptions(min_score=0.33))
        self.assertEqual(response.results, [])
        self.assertTrue(response.source_standard_clause)
        self.assertEqual(response.threshold, 0.33)
        response = find_similar('opengov', 'src', SimilarOptions(no_threshold=True))
        self.assertIsNone(response.threshold)

    def test_standard_source_detected_by_centroid(self):
        _profile([0, 0, 0], centroids=[([1, 0, 0], 0.9)])
        _row('src', [1, 0.1, 0])
        _row('c1', _at(0.5))
        response = find_similar('opengov', 'src')
        self.assertEqual(response.results, [])
        self.assertTrue(response.source_standard_clause)

    def test_include_standard_clauses_keeps_them(self):
        _profile([0, 0, 0], standard_titles=['εναρξη ισχυος'])
        _row('src', [1, 0, 0], title_key=STANDARD, version=1)
        _row('std', _at(0.9), title_key=STANDARD, version=1)
        _row('plain', _at(0.8))
        response = find_similar(
            'opengov', 'src', SimilarOptions(include_standard_clauses=True))
        self.assertEqual(_ids(response), ['std', 'plain'])
        self.assertTrue(response.source_standard_clause)

    def test_raw_ignores_profile(self):
        _profile([0.5, 0, 0], standard_titles=['εναρξη ισχυος'],
                 percentiles=PERCENTILES, default='99.9')
        _row('src', [1, 0, 0], title_key=STANDARD, version=1)
        _row('std', [1, 1, 0], title_key=STANDARD, version=1)
        _row('plain', _at(0.5))
        response = find_similar('opengov', 'src', SimilarOptions(raw=True))
        self.assertIsNone(response.profile)
        self.assertIsNone(response.threshold)
        self.assertFalse(response.source_standard_clause)
        self.assertEqual(_ids(response), ['std', 'plain'])
        for r in response.results:
            self.assertEqual(r.score, r.raw_score)
        self.assertEqual(response.results[0].raw_score, round(1 / math.sqrt(2), 4))

    def test_zero_vector_after_centring_gives_finite_scores(self):
        _profile([1, 0, 0])
        _row('src', [1, 0, 0])            # centred → all zeros
        _row('same', [1, 0, 0])           # centred → all zeros
        _row('zero', [0, 0, 0])           # raw zero vector
        for i in range(10):
            _row(f'c{i}', [0.1 * i, 1, 0])
        results = find_similar('opengov', 'src', SimilarOptions(k=100)).results
        self.assertEqual(len(results), 12)
        for r in results:
            self.assertTrue(math.isfinite(r.score), r)
            self.assertTrue(math.isfinite(r.raw_score), r)
            self.assertIsNotNone(r.z_score)
            self.assertTrue(math.isfinite(r.z_score), r)
            self.assertEqual(r.score, 0.0)
            self.assertEqual(r.z_score, 0.0)
        by_id = {r.article_id: r for r in results}
        self.assertEqual(by_id['zero'].raw_score, 0.0)
        self.assertEqual(by_id['same'].raw_score, 1.0)

    def test_zero_vectors_without_profile_give_finite_scores(self):
        _row('src', [0, 0, 0])
        for i in range(10):
            _row(f'c{i}', [0.1 * i, 1, 0])
        results = find_similar('opengov', 'src').results
        self.assertEqual(len(results), 10)
        for r in results:
            self.assertEqual(r.score, 0.0)
            self.assertEqual(r.raw_score, 0.0)
            self.assertEqual(r.z_score, 0.0)


class ThresholdTest(TestCase):
    def setUp(self):
        _row('src', [1, 0, 0])
        _row('hi', _at(0.99))
        _row('mid', _at(0.7))
        _row('lo', _at(0.0))

    def _profile(self, default=None):
        return _profile([0, 0, 0], percentiles=PERCENTILES, default=default)

    def test_min_score_beats_min_percentile(self):
        self._profile(default='99.9')
        response = find_similar(
            'opengov', 'src', SimilarOptions(min_score=0.3, min_percentile='99'))
        self.assertEqual(response.threshold, 0.3)
        self.assertEqual(_ids(response), ['hi', 'mid'])

    def test_min_score_applies_without_profile_and_with_raw(self):
        self._profile(default='99.9')
        response = find_similar('opengov', 'src', SimilarOptions(min_score=0.3, raw=True))
        self.assertEqual(response.threshold, 0.3)
        self.assertEqual(_ids(response), ['hi', 'mid'])
        SimilarityProfile.objects.all().delete()
        response = find_similar('opengov', 'src', SimilarOptions(min_score=0.3))
        self.assertEqual(response.threshold, 0.3)
        self.assertEqual(_ids(response), ['hi', 'mid'])

    def test_min_percentile_uses_profile_value(self):
        self._profile()
        response = find_similar('opengov', 'src', SimilarOptions(min_percentile='99'))
        self.assertEqual(response.threshold, PERCENTILES['99'])
        self.assertEqual(_ids(response), ['hi'])

    def test_unknown_min_percentile_means_no_threshold(self):
        self._profile(default='99.9')
        response = find_similar('opengov', 'src', SimilarOptions(min_percentile='75'))
        self.assertIsNone(response.threshold)
        self.assertEqual(_ids(response), ['hi', 'mid', 'lo'])

    def test_min_percentile_ignored_without_profile(self):
        response = find_similar('opengov', 'src', SimilarOptions(min_percentile='99'))
        self.assertIsNone(response.threshold)
        self.assertEqual(_ids(response), ['hi', 'mid', 'lo'])

    def test_min_percentile_ignored_with_raw(self):
        self._profile()
        response = find_similar(
            'opengov', 'src', SimilarOptions(min_percentile='99', raw=True))
        self.assertIsNone(response.threshold)
        self.assertEqual(_ids(response), ['hi', 'mid', 'lo'])

    def test_default_percentile_ignored_with_raw(self):
        self._profile(default='90')
        response = find_similar('opengov', 'src', SimilarOptions(raw=True))
        self.assertIsNone(response.threshold)
        self.assertEqual(_ids(response), ['hi', 'mid', 'lo'])

    def test_default_percentile_applied(self):
        self._profile(default='90')
        response = find_similar('opengov', 'src')
        self.assertEqual(response.threshold, PERCENTILES['90'])
        self.assertEqual(_ids(response), ['hi', 'mid'])

    def test_no_threshold_skips_default(self):
        self._profile(default='90')
        response = find_similar('opengov', 'src', SimilarOptions(no_threshold=True))
        self.assertIsNone(response.threshold)
        self.assertEqual(_ids(response), ['hi', 'mid', 'lo'])

    def test_default_null_means_no_threshold(self):
        self._profile(default=None)
        response = find_similar('opengov', 'src')
        self.assertEqual(response.profile, 'p1')
        self.assertIsNone(response.threshold)
        self.assertEqual(_ids(response), ['hi', 'mid', 'lo'])


class OrderAndZTest(TestCase):
    def test_threshold_before_cap_before_k(self):
        _row('src', [1, 0, 0])
        _row('a1', _at(0.99), group='a')
        _row('a2', _at(0.95), group='a')   # capped out: must not consume k
        _row('u1', _at(0.8))
        _row('b2', _at(0.6), group='b')
        _row('b1', _at(0.2), group='b')    # below threshold
        _row('u2', _at(0.1))               # below threshold
        response = find_similar(
            'opengov', 'src', SimilarOptions(k=3, max_per_group=1, min_score=0.3))
        self.assertEqual(_ids(response), ['a1', 'u1', 'b2'])
        response = find_similar(
            'opengov', 'src', SimilarOptions(k=10, max_per_group=1, min_score=0.3))
        self.assertEqual(_ids(response), ['a1', 'u1', 'b2'])

    def test_z_pool_is_topic_filtered_pool(self):
        call_command('seed_taxonomy')
        _profile([0, 0, 0], standard_titles=['εναρξη ισχυος'])
        _row('src', [1, 0, 0])
        cosines = {}
        for i in range(12):
            c = 0.3 + 0.05 * i
            is_std = i in (2, 5, 8)
            _row(f'c{i:02d}', _at(c),
                 title_key=STANDARD if is_std else None, version=1 if is_std else None)
            _make_topic_row(f'c{i:02d}', 'opengov', 'el', ['housing'])
            cosines[f'c{i:02d}'] = c
        for i in range(3):   # outside the topic: not in the z pool
            _row(f'x{i}', _at(0.99))
            _make_topic_row(f'x{i}', 'opengov', 'el', ['education_policy'])

        response = find_similar(
            'opengov', 'src', SimilarOptions(k=100, topic_slug='housing'))
        self.assertEqual(len(response.results), 9)
        pool = np.array(list(cosines.values()), dtype=np.float64)
        for r in response.results:
            expected = (cosines[r.article_id] - pool.mean()) / pool.std()
            self.assertAlmostEqual(r.z_score, expected, places=3)

    def test_z_none_below_10(self):
        _row('src', [1, 0, 0])
        for i in range(9):
            _row(f'c{i}', _at(0.1 * i))
        results = find_similar('opengov', 'src').results
        self.assertEqual(len(results), 9)
        for r in results:
            self.assertIsNone(r.z_score)

    def test_z_pool_counted_before_filters(self):
        # 10 candidates, 9 excluded by group: the remaining one still gets a z.
        _row('src', [1, 0, 0], group='g')
        for i in range(9):
            _row(f'g{i}', _at(0.1 * i), group='g')
        _row('u', _at(0.95))
        results = find_similar(
            'opengov', 'src', SimilarOptions(exclude_same_group=True)).results
        self.assertEqual([r.article_id for r in results], ['u'])
        self.assertIsNotNone(results[0].z_score)

    def test_sorted_by_score(self):
        _row('src', [1, 0, 0])
        _row('b_tie', _at(0.5))
        _row('a_tie', _at(0.5))
        _row('top', _at(0.9))
        _row('low', _at(0.1))
        response = find_similar('opengov', 'src')
        self.assertEqual(_ids(response), ['top', 'a_tie', 'b_tie', 'low'])
        scores = [r.score for r in response.results]
        self.assertEqual(scores, sorted(scores, reverse=True))
