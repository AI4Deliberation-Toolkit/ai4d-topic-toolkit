import re

import numpy as np
from unittest.mock import patch, MagicMock
from django.core.management import call_command
from django.db import DatabaseError
from django.test import TestCase
from topic_extraction import pipeline, taxonomy_data
from topic_extraction.extractors.base import TopicResult
from topic_extraction.normalizer import NormalizedTopic
from topic_extraction.models import ArticleSimilarity, ArticleTopic, Topic
from topic_extraction.similarity_titles import title_key
from topic_extraction.similarity_vector import SimilaritySettingsError, SimilarityVector
from topic_extraction.taxonomy_data import TAXONOMY_VERSION
from topic_extraction.tests.fakes import FakeModel, STUB_SIMILARITY_VECTOR, StubSimilarityMixin


class PipelineExtractTest(TestCase):
    def setUp(self):
        Topic.objects.create(slug='education_policy', label_en='Education Policy', labels={})

    @patch('topic_extraction.pipeline.normalize')
    @patch('topic_extraction.pipeline._get_extractor')
    @patch('topic_extraction.pipeline.detect_language')
    def test_returns_payload_without_persisting(
        self, mock_detect, mock_get_extractor, mock_normalize
    ):
        mock_detect.return_value = ('el', 'detected')
        mock_extractor = MagicMock(spec=['extract'])
        mock_extractor.extract.return_value = [TopicResult(label='Foo', score=0.9)]
        mock_get_extractor.return_value = mock_extractor
        mock_normalize.return_value = [NormalizedTopic(topic_id='education_policy', score=0.9)]

        before_count = ArticleTopic.objects.count()
        payload = pipeline.extract('art-x', 'opengov', 'text', [])
        after_count = ArticleTopic.objects.count()

        self.assertEqual(before_count, after_count)
        self.assertEqual(payload['article_id'], 'art-x')
        self.assertEqual(payload['platform'], 'opengov')
        self.assertEqual(payload['language'], 'el')
        self.assertEqual(payload['raw_topics'][0]['label'], 'Foo')
        self.assertEqual(payload['normalized'][0]['topic_id'], 'education_policy')
        self.assertEqual(payload['taxonomy_version'], TAXONOMY_VERSION)

    @patch('topic_extraction.pipeline.normalize')
    @patch('topic_extraction.pipeline.detect_language')
    def test_backend_override_selects_similarity_extractor(self, mock_detect, mock_normalize):
        # Verifies pipeline.extract(backend='embedding_similarity') routes to
        # EmbeddingSimilarityExtractor and records the backend in the payload.
        mock_detect.return_value = ('el', 'detected')
        mock_normalize.return_value = []
        with patch('topic_extraction.extractors.embedding.EmbeddingSimilarityExtractor') as mock_cls:
            mock_instance = MagicMock(spec=['extract'])
            mock_instance.extract.return_value = []
            mock_cls.return_value = mock_instance

            payload = pipeline.extract(
                'art-z', 'opengov', 'text', [],
                backend='embedding_similarity',
            )

        mock_cls.assert_called_once()
        mock_instance.extract.assert_called_once()
        self.assertEqual(payload['backend'], 'embedding_similarity')

    @patch('topic_extraction.pipeline.normalize')
    @patch('topic_extraction.pipeline._get_extractor')
    @patch('topic_extraction.pipeline.detect_language')
    def test_extract_fallback_to_embedding_on_failure(
        self, mock_detect, mock_get_extractor, mock_normalize
    ):
        mock_detect.return_value = ('el', 'detected')
        mock_llm = MagicMock(spec=['extract'])
        mock_llm.extract.side_effect = ValueError('LLM parse error')
        mock_get_extractor.return_value = mock_llm
        mock_normalize.return_value = []

        with patch('topic_extraction.extractors.embedding.EmbeddingExtractor') as mock_emb_cls:
            mock_emb = MagicMock()
            mock_emb.extract_with_embedding.return_value = ([], None)
            mock_emb_cls.return_value = mock_emb
            payload = pipeline.extract('art-y', 'opengov', 'text', [])

        mock_emb.extract_with_embedding.assert_called_once()
        self.assertEqual(payload['backend'], 'embedding')





class PipelineRunTest(StubSimilarityMixin, TestCase):
    def setUp(self):
        Topic.objects.create(slug='education_policy', label_en='Education Policy', labels={})

    @patch('topic_extraction.pipeline.normalize')
    @patch('topic_extraction.pipeline._get_extractor')
    @patch('topic_extraction.pipeline.detect_language')
    def test_creates_article_topic_record(self, mock_detect, mock_get_extractor, mock_normalize):
        mock_detect.return_value = ('el', 'detected')
        mock_extractor = MagicMock(spec=['extract'])
        mock_extractor.extract.return_value = [TopicResult(label='Εκπαιδευτική Πολιτική', score=0.9)]
        mock_get_extractor.return_value = mock_extractor
        mock_normalize.return_value = [NormalizedTopic(topic_id='education_policy', score=0.9)]

        record = pipeline.run('art-1', 'xls', 'Article about teachers', ['comment 1'])

        self.assertIsInstance(record, ArticleTopic)
        self.assertEqual(record.article_id, 'art-1')
        self.assertEqual(record.platform, 'xls')
        self.assertEqual(record.language, 'el')
        self.assertEqual(record.raw_topics[0]['label'], 'Εκπαιδευτική Πολιτική')
        self.assertEqual(record.normalized[0]['topic_id'], 'education_policy')

    @patch('topic_extraction.pipeline.normalize')
    @patch('topic_extraction.pipeline._get_extractor')
    @patch('topic_extraction.pipeline.detect_language')
    def test_falls_back_to_embedding_extractor_on_llm_failure(
        self, mock_detect, mock_get_extractor, mock_normalize
    ):
        mock_detect.return_value = ('el', 'detected')
        mock_llm = MagicMock(spec=['extract'])
        mock_llm.extract.side_effect = ValueError('LLM parse error')
        mock_get_extractor.return_value = mock_llm
        mock_normalize.return_value = []

        with patch('topic_extraction.extractors.embedding.EmbeddingExtractor') as mock_emb_cls:
            mock_emb = MagicMock()
            mock_emb.extract_with_embedding.return_value = (
                [TopicResult(label='Education Policy', score=0.6)],
                None,
            )
            mock_emb_cls.return_value = mock_emb

            record = pipeline.run('art-2', 'xls', 'Article text', [])

        mock_emb.extract_with_embedding.assert_called_once()
        self.assertIsInstance(record, ArticleTopic)
        self.assertEqual(record.backend, 'embedding')

    @patch('topic_extraction.pipeline.normalize')
    @patch('topic_extraction.pipeline._get_extractor')
    @patch('topic_extraction.pipeline.detect_language')
    def test_stores_backend_used(self, mock_detect, mock_get_extractor, mock_normalize):
        mock_detect.return_value = ('en', 'default')
        mock_extractor = MagicMock(spec=['extract'])
        mock_extractor.extract.return_value = []
        mock_get_extractor.return_value = mock_extractor
        mock_normalize.return_value = []

        with self.settings(EXTRACTION_BACKEND='embedding'):
            record = pipeline.run('art-3', 'xls', 'text', [])

        self.assertEqual(record.backend, 'embedding')


class PipelineLanguageOverrideTest(StubSimilarityMixin, TestCase):
    def setUp(self):
        call_command('seed_taxonomy')

    @patch('topic_extraction.pipeline._get_extractor')
    def test_explicit_language_overrides_detection(self, mock_extractor):
        mock_extractor.return_value = MagicMock(spec=['extract'])
        mock_extractor.return_value.extract.return_value = []
        record = pipeline.run(
            article_id='a1', platform='p1',
            article='Αυτό είναι ελληνικά.',  # Greek
            comments=[],
            explicit_language='de',  # but caller forces German
        )
        self.assertEqual(record.language, 'de')

    @patch('topic_extraction.pipeline._get_extractor')
    def test_taxonomy_version_stored(self, mock_extractor):
        mock_extractor.return_value = MagicMock(spec=['extract'])
        mock_extractor.return_value.extract.return_value = []
        record = pipeline.run(
            article_id='a2', platform='p1',
            article='Hello world this is English text long enough for detection.',
            comments=[],
        )
        self.assertEqual(record.taxonomy_version, taxonomy_data.TAXONOMY_VERSION)

    @patch('topic_extraction.pipeline._get_extractor')
    def test_language_source_default_recorded_when_short(self, mock_extractor):
        mock_extractor.return_value = MagicMock(spec=['extract'])
        mock_extractor.return_value.extract.return_value = []
        record = pipeline.run(
            article_id='a3', platform='p1',
            article='hi', comments=[],
        )
        self.assertEqual(record.language_source, 'default')

    def test_unsupported_explicit_language_raises(self):
        # Locks the docstring contract: pipeline.run propagates ValueError from
        # detect_language so the view layer (Task 15) can map to HTTP 400.
        with self.assertRaises(ValueError):
            pipeline.run(
                article_id='a4', platform='p1',
                article='text', comments=[],
                explicit_language='ko',  # not in TOPIC_LANGUAGES
            )


class PipelineArticleEmbeddingIntegrationTest(StubSimilarityMixin, TestCase):
    """Verifies the Phase-4 integration: pipeline.run writes both ArticleTopic
    AND ArticleEmbedding atomically when the extractor produces an embedding."""

    def setUp(self):
        from django.core.management import call_command
        call_command('seed_taxonomy')

    @patch('topic_extraction.pipeline.detect_language')
    @patch('topic_extraction.pipeline._get_extractor')
    def test_writes_both_articletopic_and_articleembedding(self, mock_get_extractor, mock_detect):
        from topic_extraction.models import ArticleTopic, ArticleEmbedding
        from topic_extraction.extractors.base import TopicResult

        mock_detect.return_value = ('en', 'detected')
        mock_extractor = MagicMock()
        mock_extractor.extract_with_embedding.return_value = (
            [TopicResult(label='education', score=2.0, raw_score=0.85)],
            np.array([0.1, 0.2, 0.3]),
        )
        mock_get_extractor.return_value = mock_extractor

        record = pipeline.run(
            article_id='art-1',
            platform='opengov',
            article='education policy text',
            comments=[],
        )

        # ArticleTopic was written.
        self.assertEqual(ArticleTopic.objects.filter(article_id='art-1').count(), 1)
        # ArticleEmbedding was written.
        emb = ArticleEmbedding.objects.get(platform='opengov', article_id='art-1')
        self.assertEqual(emb.vector, [0.1, 0.2, 0.3])
        self.assertEqual(emb.language, 'en')

    @patch('topic_extraction.pipeline.detect_language')
    @patch('topic_extraction.pipeline._get_extractor')
    def test_llm_backend_writes_only_articletopic_no_embedding(self, mock_get_extractor, mock_detect):
        from topic_extraction.models import ArticleTopic, ArticleEmbedding
        from topic_extraction.extractors.base import TopicResult

        mock_detect.return_value = ('en', 'detected')
        # LLM extractor mock — no extract_with_embedding attribute.
        mock_extractor = MagicMock(spec=['extract'])  # spec restricts attributes
        mock_extractor.extract.return_value = [
            TopicResult(label='education', score=0.85)
        ]
        mock_get_extractor.return_value = mock_extractor

        pipeline.run(
            article_id='art-2',
            platform='opengov',
            article='education policy text',
            comments=[],
            backend='llm',
        )

        # ArticleTopic written; ArticleEmbedding NOT written.
        self.assertEqual(ArticleTopic.objects.filter(article_id='art-2').count(), 1)
        self.assertEqual(ArticleEmbedding.objects.filter(article_id='art-2').count(), 0)

    @patch('topic_extraction.pipeline.detect_language')
    @patch('topic_extraction.pipeline._get_extractor')
    def test_transactional_rollback_on_articletopic_failure(self, mock_get_extractor, mock_detect):
        """If ArticleTopic.create fails (e.g., DB constraint), neither row
        should persist."""
        from topic_extraction.models import ArticleTopic, ArticleEmbedding
        from topic_extraction.extractors.base import TopicResult
        from unittest.mock import patch as up

        mock_detect.return_value = ('en', 'detected')
        mock_extractor = MagicMock()
        mock_extractor.extract_with_embedding.return_value = (
            [TopicResult(label='education', score=2.0, raw_score=0.85)],
            np.array([0.1, 0.2, 0.3]),
        )
        mock_get_extractor.return_value = mock_extractor

        with up.object(ArticleTopic.objects, 'create', side_effect=Exception('forced')):
            with self.assertRaises(Exception):
                pipeline.run(
                    article_id='art-3',
                    platform='opengov',
                    article='text',
                    comments=[],
                )

        # Neither row persists (transaction rolled back).
        self.assertEqual(ArticleTopic.objects.filter(article_id='art-3').count(), 0)
        self.assertEqual(ArticleEmbedding.objects.filter(article_id='art-3').count(), 0)

    @patch('topic_extraction.pipeline.detect_language')
    @patch('topic_extraction.pipeline._get_extractor')
    def test_reextraction_appends_articletopic_upserts_articleembedding(self, mock_get_extractor, mock_detect):
        from topic_extraction.models import ArticleTopic, ArticleEmbedding
        from topic_extraction.extractors.base import TopicResult

        mock_detect.return_value = ('en', 'detected')
        mock_extractor = MagicMock()
        mock_extractor.extract_with_embedding.return_value = (
            [TopicResult(label='education', score=2.0, raw_score=0.85)],
            np.array([0.1, 0.2, 0.3]),
        )
        mock_get_extractor.return_value = mock_extractor

        # First extraction.
        pipeline.run(article_id='art-4', platform='opengov', article='v1', comments=[])
        first_ae = ArticleEmbedding.objects.get(platform='opengov', article_id='art-4')
        first_ae_id = first_ae.id

        # Second extraction with different vector.
        mock_extractor.extract_with_embedding.return_value = (
            [TopicResult(label='education', score=2.5, raw_score=0.90)],
            np.array([0.5, 0.6, 0.7]),
        )
        pipeline.run(article_id='art-4', platform='opengov', article='v2', comments=[])

        # ArticleTopic: 2 rows (append-only).
        self.assertEqual(ArticleTopic.objects.filter(article_id='art-4').count(), 2)
        # ArticleEmbedding: 1 row, UPSERTed.
        self.assertEqual(ArticleEmbedding.objects.filter(article_id='art-4').count(), 1)
        ae = ArticleEmbedding.objects.get(platform='opengov', article_id='art-4')
        self.assertEqual(ae.id, first_ae_id)  # Same PK.
        self.assertEqual(ae.vector, [0.5, 0.6, 0.7])  # New vector.

    @patch('topic_extraction.pipeline.detect_language')
    @patch('topic_extraction.pipeline._get_extractor')
    def test_fallback_path_writes_articleembedding(self, mock_get_extractor, mock_detect):
        """The fallback path (when the chosen extractor raises) routes through
        EmbeddingExtractor.extract_with_embedding, which produces an embedding.
        This test asserts the fallback path writes an ArticleEmbedding row, not
        just an ArticleTopic. Locks in the Phase-4 behavior change."""
        from topic_extraction.models import ArticleEmbedding
        from topic_extraction.extractors.base import TopicResult

        mock_detect.return_value = ('en', 'detected')
        # The chosen extractor raises.
        mock_extractor = MagicMock()
        mock_extractor.extract_with_embedding.side_effect = RuntimeError('boom')
        mock_extractor.extract.side_effect = RuntimeError('boom')
        mock_get_extractor.return_value = mock_extractor

        # Patch the fallback EmbeddingExtractor to return a real vector.
        with patch('topic_extraction.extractors.embedding.EmbeddingExtractor') as mock_fallback_cls:
            mock_fallback = MagicMock()
            mock_fallback.extract_with_embedding.return_value = (
                [TopicResult(label='education', score=2.0, raw_score=0.85)],
                np.array([0.4, 0.5, 0.6]),
            )
            mock_fallback_cls.return_value = mock_fallback

            pipeline.run(
                article_id='art-fallback',
                platform='opengov',
                article='text',
                comments=[],
            )

        # ArticleEmbedding was written by the fallback path.
        emb = ArticleEmbedding.objects.get(platform='opengov', article_id='art-fallback')
        self.assertEqual(emb.vector, [0.4, 0.5, 0.6])

    @patch('topic_extraction.pipeline.detect_language')
    @patch('topic_extraction.pipeline._get_extractor')
    def test_transactional_rollback_on_articleembedding_failure(self, mock_get_extractor, mock_detect):
        """Symmetric to test_transactional_rollback_on_articletopic_failure:
        if ArticleEmbedding.update_or_create fails, the ArticleTopic write
        must also roll back. Locks in the bidirectional atomic contract."""
        from topic_extraction.models import ArticleTopic, ArticleEmbedding
        from topic_extraction.extractors.base import TopicResult
        from unittest.mock import patch as up

        mock_detect.return_value = ('en', 'detected')
        mock_extractor = MagicMock()
        mock_extractor.extract_with_embedding.return_value = (
            [TopicResult(label='education', score=2.0, raw_score=0.85)],
            np.array([0.1, 0.2, 0.3]),
        )
        mock_get_extractor.return_value = mock_extractor

        with up.object(ArticleEmbedding.objects, 'update_or_create', side_effect=Exception('forced')):
            with self.assertRaises(Exception):
                pipeline.run(
                    article_id='art-rollback-sym',
                    platform='opengov',
                    article='text',
                    comments=[],
                )

        # Neither row persists (transaction rolled back).
        self.assertEqual(ArticleTopic.objects.filter(article_id='art-rollback-sym').count(), 0)
        self.assertEqual(ArticleEmbedding.objects.filter(article_id='art-rollback-sym').count(), 0)



COMPUTE = 'topic_extraction.similarity_vector.compute_similarity_vector'
ARTICLE = 'Το κείμενο του άρθρου για την εκπαίδευση'
BLANK_MESSAGE = 'Similarity step skipped: blank article; stored similarity row removed'


class PipelineSimilarityTest(StubSimilarityMixin, TestCase):
    """pipeline.run writes the ArticleSimilarity row after the topic write;
    the topic side is mocked as in PipelineRunTest."""

    def setUp(self):
        Topic.objects.create(slug='education_policy', label_en='Education Policy', labels={})

    def _run(self, article_id='art-1', platform='opengov', article=ARTICLE, backend=None, **kwargs):
        extractor = MagicMock(spec=['extract'])
        extractor.extract.return_value = [TopicResult(label='Education', score=0.9)]
        with patch('topic_extraction.pipeline.detect_language', return_value=('el', 'detected')), \
                patch('topic_extraction.pipeline._get_extractor', return_value=extractor), \
                patch('topic_extraction.pipeline.normalize',
                      return_value=[NormalizedTopic(topic_id='education_policy', score=0.9)]):
            return pipeline.run(article_id, platform, article, ['a comment'], backend=backend, **kwargs)

    def _old_row(self, article_id='art-1', platform='opengov'):
        return ArticleSimilarity.objects.create(
            platform=platform, article_id=article_id, language='el', vector=[0.0, 1.0],
            model_name='old', method='old-method', has_title=True, group='old-group',
            title_key='k' * 64, title_key_version=1,
        )

    def test_row_written_with_title_and_group(self):
        title = 'Άρθρο 2 Έναρξη ισχύος'
        vec = SimilarityVector([0.6, 0.8], 'm', 'chunked-mean-v1-p120-m8', has_title=True)
        with patch(COMPUTE, return_value=vec) as compute:
            self._run(title=title, group='c1')
        compute.assert_called_once_with(ARTICLE, title)
        row = ArticleSimilarity.objects.get(platform='opengov', article_id='art-1')
        self.assertEqual(row.group, 'c1')
        self.assertTrue(row.has_title)
        self.assertEqual(row.title_key, title_key(title, 'el')[0])
        self.assertEqual(row.title_key_version, 1)
        self.assertEqual(row.language, 'el')
        self.assertEqual(row.vector, [0.6, 0.8])
        self.assertEqual(row.model_name, 'm')
        self.assertEqual(row.method, 'chunked-mean-v1-p120-m8')

    def test_row_without_title_or_group(self):
        self._run()
        row = ArticleSimilarity.objects.get(platform='opengov', article_id='art-1')
        self.assertIsNone(row.group)
        self.assertIsNone(row.title_key)
        self.assertIsNone(row.title_key_version)
        self.assertFalse(row.has_title)

    def test_blank_title_and_group_passed_directly_are_none(self):
        with patch(COMPUTE, return_value=STUB_SIMILARITY_VECTOR) as compute:
            self._run(title='   ', group='  ')
        compute.assert_called_once_with(ARTICLE, None)
        row = ArticleSimilarity.objects.get(platform='opengov', article_id='art-1')
        self.assertIsNone(row.group)
        self.assertIsNone(row.title_key)

    def test_unusable_title_gives_null_key(self):
        self._run(title='Άρθρο 2')
        row = ArticleSimilarity.objects.get(platform='opengov', article_id='art-1')
        self.assertIsNone(row.title_key)
        self.assertIsNone(row.title_key_version)

    def test_reextract_clears_old_group_and_title(self):
        vec = SimilarityVector([1.0, 0.0], 'm', 'chunked-mean-v1-p120-m8', has_title=True)
        with patch(COMPUTE, return_value=vec):
            self._run(title='Άρθρο 2 Έναρξη ισχύος', group='c1')
        self._run()
        rows = ArticleSimilarity.objects.filter(platform='opengov', article_id='art-1')
        self.assertEqual(rows.count(), 1)
        row = rows.get()
        self.assertIsNone(row.group)
        self.assertIsNone(row.title_key)
        self.assertIsNone(row.title_key_version)
        self.assertFalse(row.has_title)

    def test_vector_failure_keeps_topic_and_deletes_old_row(self):
        self._old_row()
        other = self._old_row(article_id='art-other')
        with patch(COMPUTE, side_effect=RuntimeError('boom')):
            record = self._run(backend='embedding_similarity')
        self.assertTrue(ArticleTopic.objects.filter(pk=record.pk).exists())
        self.assertEqual(record.backend, 'embedding_similarity')
        self.assertFalse(ArticleSimilarity.objects.filter(
            platform='opengov', article_id='art-1').exists())
        kept = ArticleSimilarity.objects.get(pk=other.pk)
        self.assertEqual(kept.vector, [0.0, 1.0])
        self.assertEqual(kept.group, 'old-group')

    def test_write_failure_deletes_old_row(self):
        self._old_row()
        with patch.object(ArticleSimilarity.objects, 'update_or_create',
                          side_effect=DatabaseError('write failed')):
            record = self._run()
        self.assertTrue(ArticleTopic.objects.filter(pk=record.pk).exists())
        self.assertFalse(ArticleSimilarity.objects.filter(
            platform='opengov', article_id='art-1').exists())

    def test_failed_delete_is_only_logged(self):
        self._old_row()
        with patch.object(ArticleSimilarity.objects, 'update_or_create',
                          side_effect=DatabaseError('write failed')), \
                patch.object(ArticleSimilarity.objects, 'filter',
                             side_effect=DatabaseError('delete failed')), \
                self.assertLogs('topic_extraction.pipeline', 'ERROR') as logs:
            record = self._run()
        self.assertIsInstance(record, ArticleTopic)
        self.assertTrue(ArticleTopic.objects.filter(pk=record.pk).exists())
        self.assertGreaterEqual(len(logs.records), 2)

    def test_settings_error_deletes_nothing_and_logs_error(self):
        old = self._old_row()
        with patch(COMPUTE, side_effect=SimilaritySettingsError('window too small')), \
                self.assertLogs('topic_extraction.pipeline', 'ERROR') as logs:
            record = self._run()
        self.assertTrue(ArticleTopic.objects.filter(pk=record.pk).exists())
        row = ArticleSimilarity.objects.get(pk=old.pk)
        self.assertEqual(row.vector, [0.0, 1.0])
        self.assertEqual(row.method, 'old-method')
        self.assertEqual(row.group, 'old-group')
        self.assertTrue(any('settings error' in r.getMessage() for r in logs.records))

    def test_duration_logged_without_content(self):
        with self.assertLogs('topic_extraction.pipeline', 'INFO') as logs:
            self._run(article_id='art-secret-id', title='Άρθρο 2 Έναρξη ισχύος', group='grp-secret')
        messages = [r.getMessage() for r in logs.records]
        timing = [m for m in messages if re.fullmatch(r'similarity step took \d+ ms', m)]
        self.assertEqual(len(timing), 1)
        for m in messages:
            self.assertNotIn(ARTICLE, m)
            self.assertNotIn('art-secret-id', m)
            self.assertNotIn('grp-secret', m)
            self.assertNotIn('Έναρξη', m)

    def test_duration_logged_on_failure(self):
        with patch(COMPUTE, side_effect=RuntimeError('boom')), \
                self.assertLogs('topic_extraction.pipeline', 'INFO') as logs:
            self._run()
        messages = [r.getMessage() for r in logs.records]
        self.assertEqual(
            len([m for m in messages if re.fullmatch(r'similarity step took \d+ ms', m)]), 1)

    def test_topic_output_identical_with_and_without_similarity(self):
        ok = self._run(article_id='art-a')
        with patch(COMPUTE, side_effect=RuntimeError('boom')):
            failed = self._run(article_id='art-b')
        self.assertEqual(ok.raw_topics, failed.raw_topics)
        self.assertEqual(ok.normalized, failed.normalized)
        self.assertEqual(ok.backend, failed.backend)
        self.assertEqual(ok.language, failed.language)

    def test_stub_is_active_in_existing_classes(self):
        self._run()
        row = ArticleSimilarity.objects.get(platform='opengov', article_id='art-1')
        self.assertEqual(row.method, 'chunked-mean-v1-p120-m8')
        self.assertEqual(row.vector, [1.0, 0.0])

    def test_runs_for_llm_backend(self):
        record = self._run(backend='llm')
        self.assertEqual(record.backend, 'llm')
        self.assertTrue(ArticleSimilarity.objects.filter(
            platform='opengov', article_id='art-1').exists())

    def test_comments_are_not_used(self):
        with patch(COMPUTE, return_value=STUB_SIMILARITY_VECTOR) as compute:
            self._run()
        compute.assert_called_once_with(ARTICLE, None)

    def test_similarity_failure_does_not_trigger_fallback(self):
        with patch(COMPUTE, side_effect=RuntimeError('boom')), \
                patch('topic_extraction.extractors.embedding.EmbeddingExtractor') as fallback:
            record = self._run(backend='embedding_similarity')
        fallback.assert_not_called()
        self.assertEqual(record.backend, 'embedding_similarity')


class PipelineWhitespaceArticleTest(TestCase):
    """Real compute_similarity_vector with a fake model: an article with no
    text pieces still gets its topic row, and no similarity row."""

    def setUp(self):
        Topic.objects.create(slug='education_policy', label_en='Education Policy', labels={})

    def test_whitespace_article_writes_topic_without_similarity(self):
        extractor = MagicMock(spec=['extract'])
        extractor.extract.return_value = []
        with patch('topic_extraction.similarity_vector.get_similarity_model',
                   return_value=FakeModel()), \
                patch('topic_extraction.pipeline.detect_language', return_value=('el', 'default')), \
                patch('topic_extraction.pipeline._get_extractor', return_value=extractor), \
                patch('topic_extraction.pipeline.normalize', return_value=[]):
            record = pipeline.run('art-ws', 'opengov', '   ', [])
        self.assertTrue(ArticleTopic.objects.filter(pk=record.pk).exists())
        self.assertFalse(ArticleSimilarity.objects.filter(
            platform='opengov', article_id='art-ws').exists())

    def test_whitespace_article_with_title_deletes_old_row(self):
        title = 'Άρθρο 2 Έναρξη ισχύος'
        ArticleSimilarity.objects.create(
            platform='opengov', article_id='art-ws', language='el', vector=[0.0, 1.0],
            model_name='old', method='old-method', has_title=True, group='old-group',
            title_key='k' * 64, title_key_version=1,
        )
        extractor = MagicMock(spec=['extract'])
        extractor.extract.return_value = []
        with patch('topic_extraction.similarity_vector.get_similarity_model',
                   return_value=FakeModel()), \
                patch('topic_extraction.pipeline.detect_language', return_value=('el', 'default')), \
                patch('topic_extraction.pipeline._get_extractor', return_value=extractor), \
                patch('topic_extraction.pipeline.normalize', return_value=[]), \
                self.assertLogs('topic_extraction.pipeline', 'INFO') as logs:
            record = pipeline.run('art-ws', 'opengov', '   ', [], title=title, group='c1')
        self.assertTrue(ArticleTopic.objects.filter(pk=record.pk).exists())
        self.assertFalse(ArticleSimilarity.objects.filter(
            platform='opengov', article_id='art-ws').exists())
        self._assert_blank_logs(logs, title)

    def _assert_blank_logs(self, logs, title):
        messages = [r.getMessage() for r in logs.records]
        self.assertIn(BLANK_MESSAGE, messages)
        self.assertEqual(
            len([m for m in messages if re.fullmatch(r'similarity step took \d+ ms', m)]), 1)
        for r in logs.records:
            self.assertEqual(r.levelname, 'INFO')
            self.assertIsNone(r.exc_info)
            text = r.getMessage()
            self.assertNotIn(title, text)
            self.assertNotIn('Έναρξη', text)
            self.assertNotIn('art-ws', text)
            self.assertNotIn('c1', text)

    def _run_blank(self, title, **patches):
        extractor = MagicMock(spec=['extract'])
        extractor.extract.return_value = []
        compute = MagicMock(side_effect=AssertionError('compute must not run for a blank article'))
        with patch('topic_extraction.similarity_vector.compute_similarity_vector', compute), \
                patch('topic_extraction.pipeline.detect_language', return_value=('el', 'default')), \
                patch('topic_extraction.pipeline._get_extractor', return_value=extractor), \
                patch('topic_extraction.pipeline.normalize', return_value=[]):
            return pipeline.run('art-ws', 'opengov', '\n\t ', [], title=title, group='c1')

    def test_blank_article_logs_info_without_traceback(self):
        title = 'Άρθρο 2 Έναρξη ισχύος'
        with self.assertLogs('topic_extraction.pipeline', 'INFO') as logs:
            record = self._run_blank(title)
        self.assertTrue(ArticleTopic.objects.filter(pk=record.pk).exists())
        self._assert_blank_logs(logs, title)

    def test_blank_article_failed_delete_is_logged_as_exception(self):
        title = 'Άρθρο 2 Έναρξη ισχύος'
        with patch.object(ArticleSimilarity.objects, 'filter',
                          side_effect=DatabaseError('delete failed')), \
                self.assertLogs('topic_extraction.pipeline', 'INFO') as logs:
            record = self._run_blank(title)
        self.assertTrue(ArticleTopic.objects.filter(pk=record.pk).exists())
        errors = [r for r in logs.records if r.levelname == 'ERROR']
        self.assertEqual(len(errors), 1)
        self.assertIsNotNone(errors[0].exc_info)
        messages = [r.getMessage() for r in logs.records]
        self.assertEqual(
            len([m for m in messages if re.fullmatch(r'similarity step took \d+ ms', m)]), 1)
        for m in messages:
            self.assertNotIn('art-ws', m)
            self.assertNotIn('Έναρξη', m)
