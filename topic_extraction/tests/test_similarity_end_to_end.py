"""Build → activate → query, through the real commands, the real extract-side write
(`pipeline._store_similarity` → `compute_similarity_vector`) and `find_similar`.

One FakeModel serves both the build and the rows, and the model name comes from
settings for both, so the profile's (model_name, method) is the rows' by construction.
"""
import json
import os
import tempfile
from io import StringIO
from unittest.mock import patch

from django.core.management import call_command
from django.test import TestCase, override_settings

from topic_extraction import pipeline
from topic_extraction.models import ArticleSimilarity, SimilarityProfile
from topic_extraction.similarity import SimilarOptions, find_similar
from topic_extraction.similarity_titles import hash_title
from topic_extraction.tests.fakes import FakeModel, NoPodMarkerMixin
from topic_extraction.tests.test_build_similarity_profile import (
    LOADER, _ordinary_articles, _seed_articles,
)

PROFILE = 'e2e-el'
SEED_TITLE = 'Άρθρο 3 Έναρξη ισχύος'


@override_settings(SIMILARITY_MODEL_NAME='fake-similarity-model')
class BuildActivateQueryTest(NoPodMarkerMixin, TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.model = FakeModel()
        for target in (LOADER, 'topic_extraction.similarity_vector.get_similarity_model'):
            patcher = patch(target, return_value=self.model)
            patcher.start()
            self.addCleanup(patcher.stop)

        self._build()
        call_command('activate_similarity_profile', PROFILE, '--default-percentile', '90',
                     stdout=StringIO())
        self.profile = SimilarityProfile.objects.get(name=PROFILE)
        self._write_rows()

    def _build(self):
        path = os.path.join(self.tmpdir.name, 'corpus.jsonl')
        articles = _seed_articles() + _ordinary_articles()
        header = {'source': 'opengov', 'date_range': ['2020-01-01', '2024-12-31'],
                  'consultations': 28, 'articles': len(articles), 'ministries': 2}
        with open(path, 'w', encoding='utf-8') as f:
            for line in [header] + articles:
                f.write(json.dumps(line, ensure_ascii=False) + '\n')
        call_command('build_similarity_profile', input=path, language='el', name=PROFILE,
                     stdout=StringIO())

    def _write_rows(self):
        ordinary = _ordinary_articles()
        src = ordinary[0]
        pipeline._store_similarity('pilot', 'src', 'el', src['body'], src['title'], 'g0')
        # Same body as the source, but a seed (standard) title: only the title hash
        # marks it as a standard clause.
        pipeline._store_similarity('pilot', 'std', 'el', src['body'], SEED_TITLE, 'g1')
        for i, art in enumerate(ordinary[1:7], start=1):
            pipeline._store_similarity('pilot', f'a{i}', 'el', art['body'], art['title'],
                                       f'g{i % 3}')
        self.assertEqual(ArticleSimilarity.objects.filter(platform='pilot').count(), 8)

    def test_rows_and_profile_agree_on_model_and_method(self):
        for row in ArticleSimilarity.objects.filter(platform='pilot'):
            self.assertEqual((row.language, row.model_name, row.method),
                             (self.profile.language, self.profile.model_name,
                              self.profile.method))
        self.assertEqual(self.profile.model_name, 'fake-similarity-model')
        self.assertTrue(self.profile.is_active)

    def test_response_names_the_built_profile(self):
        response = find_similar('pilot', 'src')
        self.assertEqual(response.profile, PROFILE)
        self.assertFalse(response.source_standard_clause)
        self.assertEqual(response.threshold, self.profile.calibration['percentiles']['90'])

    def test_seed_title_row_dropped_as_standard_clause(self):
        std = ArticleSimilarity.objects.get(platform='pilot', article_id='std')
        self.assertIn(std.title_key,
                      {hash_title(t['title']) for t in self.profile.standard_titles})
        self.assertEqual(std.title_key_version, self.profile.title_key_version)

        options = dict(k=100, no_threshold=True)
        ids = [r.article_id for r in find_similar(
            'pilot', 'src', SimilarOptions(**options)).results]
        self.assertNotIn('std', ids)
        self.assertEqual(len(ids), 6)

        kept = find_similar('pilot', 'src', SimilarOptions(include_standard_clauses=True,
                                                           **options)).results
        self.assertEqual(kept[0].article_id, 'std')  # same body: the closest match

        own = find_similar('pilot', 'std', SimilarOptions(**options))
        self.assertTrue(own.source_standard_clause)
        self.assertEqual(own.results, [])

    def test_min_percentile_applies_calibrated_threshold(self):
        response = find_similar('pilot', 'src', SimilarOptions(k=100, min_percentile='99'))
        p99 = self.profile.calibration['percentiles']['99']
        self.assertEqual(response.threshold, p99)
        for r in response.results:
            self.assertGreaterEqual(r.score, round(p99, 4))
