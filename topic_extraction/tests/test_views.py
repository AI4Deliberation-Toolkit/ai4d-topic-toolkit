import json
from unittest.mock import patch, MagicMock
from django.core.management import call_command
from django.test import TestCase
from topic_extraction.models import ArticleTopic, Topic


class ExtractConversationViewTest(TestCase):
    def setUp(self):
        call_command('seed_taxonomy')

    def _mock_record(self, **overrides):
        defaults = {
            'id': '00000000-0000-0000-0000-000000000001',
            'article_id': 'art-1',
            'platform': 'xls',
            'language': 'el',
            'language_source': 'explicit',
            'raw_topics': [{'label': 'Εκπαιδευτική Πολιτική', 'score': 0.9}],
            'normalized': [{'topic_id': 'education_policy', 'score': 0.9}],
            'backend': 'embedding',
            'taxonomy_version': '2026-05-15-1',
            'computed_at': MagicMock(isoformat=lambda: '2026-05-15T10:00:00Z'),
        }
        defaults.update(overrides)
        m = MagicMock(spec=ArticleTopic)
        for k, v in defaults.items():
            setattr(m, k, v)
        return m

    @patch('topic_extraction.views.pipeline')
    def test_default_response_excludes_raw_topics(self, mock_pipeline):
        mock_pipeline.run.return_value = self._mock_record()
        payload = {'article_id': 'art-1', 'platform': 'xls', 'article': 'Some article text long enough.'}
        response = self.client.post(
            '/api/topics/extract-conversation',
            data=json.dumps(payload), content_type='application/json',
        )
        self.assertEqual(response.status_code, 201)
        data = response.json()
        self.assertNotIn('raw_topics', data)
        self.assertIn('taxonomy_version', data)
        self.assertIn('language_source', data)

    @patch('topic_extraction.views.pipeline')
    def test_include_raw_flag_returns_raw_topics(self, mock_pipeline):
        mock_pipeline.run.return_value = self._mock_record()
        payload = {'article_id': 'art-1', 'platform': 'xls', 'article': 'text'}
        response = self.client.post(
            '/api/topics/extract-conversation?include_raw=true',
            data=json.dumps(payload), content_type='application/json',
        )
        self.assertIn('raw_topics', response.json())

    @patch('topic_extraction.views.pipeline')
    def test_include_labels_flag_adds_labels(self, mock_pipeline):
        mock_pipeline.run.return_value = self._mock_record()
        payload = {'article_id': 'art-1', 'platform': 'xls', 'article': 'text'}
        response = self.client.post(
            '/api/topics/extract-conversation?include_labels=true',
            data=json.dumps(payload), content_type='application/json',
        )
        data = response.json()
        # education_policy must exist; ensure label and parent fields are present
        first = data['normalized'][0]
        self.assertIn('label', first)
        self.assertIn('parent', first)

    @patch('topic_extraction.views.pipeline')
    def test_explicit_language_passed_through(self, mock_pipeline):
        mock_pipeline.run.return_value = self._mock_record()
        payload = {'article_id': 'art-1', 'platform': 'xls', 'article': 'text', 'language': 'el'}
        self.client.post(
            '/api/topics/extract-conversation',
            data=json.dumps(payload), content_type='application/json',
        )
        kwargs = mock_pipeline.run.call_args.kwargs
        self.assertEqual(kwargs.get('explicit_language'), 'el')

    @patch('topic_extraction.views.pipeline')
    def test_unsupported_explicit_language_returns_400(self, mock_pipeline):
        # Make pipeline.run raise ValueError as language.py would
        mock_pipeline.run.side_effect = ValueError('Unsupported language: fr')
        payload = {'article_id': 'art-1', 'platform': 'xls', 'article': 'text', 'language': 'fr'}
        response = self.client.post(
            '/api/topics/extract-conversation',
            data=json.dumps(payload), content_type='application/json',
        )
        self.assertEqual(response.status_code, 400)

    @patch('topic_extraction.views.pipeline')
    def test_missing_required_field_returns_400(self, mock_pipeline):
        mock_pipeline.run.side_effect = AssertionError('pipeline must not be called')
        response = self.client.post(
            '/api/topics/extract-conversation',
            data=json.dumps({'article_id': 'a'}), content_type='application/json',
        )
        self.assertEqual(response.status_code, 400)
        mock_pipeline.run.assert_not_called()

    def _post(self, **extra):
        payload = {'article_id': 'art-1', 'platform': 'xls', 'article': 'text', **extra}
        return self.client.post(
            '/api/topics/extract-conversation',
            data=json.dumps(payload), content_type='application/json',
        )

    @patch('topic_extraction.views.pipeline')
    def test_title_and_group_passed_to_pipeline(self, mock_pipeline):
        mock_pipeline.run.return_value = self._mock_record()
        response = self._post(title='T', group='g')
        self.assertEqual(response.status_code, 201)
        kwargs = mock_pipeline.run.call_args.kwargs
        self.assertEqual(kwargs['title'], 'T')
        self.assertEqual(kwargs['group'], 'g')

    @patch('topic_extraction.views.pipeline')
    def test_missing_title_and_group_are_none(self, mock_pipeline):
        mock_pipeline.run.return_value = self._mock_record()
        self.assertEqual(self._post().status_code, 201)
        kwargs = mock_pipeline.run.call_args.kwargs
        self.assertIsNone(kwargs['title'])
        self.assertIsNone(kwargs['group'])

    @patch('topic_extraction.views.pipeline')
    def test_numeric_group_becomes_string(self, mock_pipeline):
        mock_pipeline.run.return_value = self._mock_record()
        for sent, expected in ((42, '42'), (0, '0'), (1.5, '1.5')):
            with self.subTest(group=sent):
                self.assertEqual(self._post(group=sent).status_code, 201)
                self.assertEqual(mock_pipeline.run.call_args.kwargs['group'], expected)

    @patch('topic_extraction.views.pipeline')
    def test_empty_title_and_group_are_none(self, mock_pipeline):
        mock_pipeline.run.return_value = self._mock_record()
        for blank in ('', '   '):
            with self.subTest(blank=blank):
                self.assertEqual(self._post(title=blank, group=blank).status_code, 201)
                kwargs = mock_pipeline.run.call_args.kwargs
                self.assertIsNone(kwargs['title'])
                self.assertIsNone(kwargs['group'])
        self.assertEqual(self._post(title=' T ', group='g 1 ').status_code, 201)
        kwargs = mock_pipeline.run.call_args.kwargs
        self.assertEqual(kwargs['title'], ' T ')
        self.assertEqual(kwargs['group'], 'g 1 ')

    @patch('topic_extraction.views.pipeline')
    def test_bool_group_is_400(self, mock_pipeline):
        mock_pipeline.run.side_effect = AssertionError('pipeline must not be called')
        response = self._post(group=True)
        self.assertEqual(response.status_code, 400)
        self.assertIn('error', response.json())
        mock_pipeline.run.assert_not_called()

    @patch('topic_extraction.views.pipeline')
    def test_invalid_types_are_400(self, mock_pipeline):
        mock_pipeline.run.side_effect = AssertionError('pipeline must not be called')
        for extra in ({'title': 5}, {'title': []}, {'title': True},
                      {'group': {}}, {'group': [1]}):
            with self.subTest(extra=extra):
                response = self._post(**extra)
                self.assertEqual(response.status_code, 400)
                self.assertIn('error', response.json())
        mock_pipeline.run.assert_not_called()

    @patch('topic_extraction.views.pipeline')
    def test_too_long_is_400(self, mock_pipeline):
        mock_pipeline.run.side_effect = AssertionError('pipeline must not be called')
        for extra in ({'title': 'x' * 1001}, {'group': 'x' * 256}):
            with self.subTest(field=list(extra)[0]):
                response = self._post(**extra)
                self.assertEqual(response.status_code, 400)
                self.assertIn('error', response.json())
        mock_pipeline.run.assert_not_called()
        mock_pipeline.run.side_effect = None
        mock_pipeline.run.return_value = self._mock_record()
        response = self._post(title='x' * 1000, group='x' * 255)
        self.assertEqual(response.status_code, 201)
        kwargs = mock_pipeline.run.call_args.kwargs
        self.assertEqual(kwargs['title'], 'x' * 1000)
        self.assertEqual(kwargs['group'], 'x' * 255)


class ArticleTopicViewTest(TestCase):
    def setUp(self):
        call_command('seed_taxonomy')
        # Older row
        ArticleTopic.objects.create(
            article_id='art-42', platform='xls', language='el',
            language_source='detected',
            raw_topics=[{'label': 'old', 'score': 0.5}],
            normalized=[{'topic_id': 'education_policy', 'score': 0.5}],
            backend='embedding', taxonomy_version='2026-05-14-1',
        )
        # Newer row
        ArticleTopic.objects.create(
            article_id='art-42', platform='xls', language='el',
            language_source='detected',
            raw_topics=[{'label': 'new', 'score': 0.9}],
            normalized=[{'topic_id': 'education_policy', 'score': 0.9}],
            backend='embedding', taxonomy_version='2026-05-15-1',
        )

    def test_get_returns_latest_record(self):
        response = self.client.get('/api/topics/article/art-42')
        self.assertEqual(response.status_code, 200)
        data = response.json()
        # Latest row should have score 0.9 in normalized
        self.assertEqual(data['normalized'][0]['score'], 0.9)
        self.assertEqual(data['taxonomy_version'], '2026-05-15-1')

    def test_default_response_omits_raw_topics(self):
        response = self.client.get('/api/topics/article/art-42')
        self.assertNotIn('raw_topics', response.json())

    def test_include_raw_returns_raw_topics(self):
        response = self.client.get('/api/topics/article/art-42?include_raw=true')
        self.assertIn('raw_topics', response.json())

    def test_include_labels_adds_label_and_parent(self):
        response = self.client.get('/api/topics/article/art-42?include_labels=true')
        first = response.json()['normalized'][0]
        self.assertIn('label', first)
        self.assertIn('parent', first)

    def test_deactivated_slug_gets_null_label(self):
        # Deactivate the leaf and re-query with labels
        leaf = Topic.objects.get(slug='education_policy')
        leaf.is_active = False
        leaf.save()
        response = self.client.get('/api/topics/article/art-42?include_labels=true')
        first = response.json()['normalized'][0]
        self.assertIsNone(first['label'])
        self.assertIsNone(first['parent'])

    def test_response_includes_id(self):
        response = self.client.get('/api/topics/article/art-42')
        self.assertIn('id', response.json())

    def test_nonexistent_returns_404(self):
        response = self.client.get('/api/topics/article/does-not-exist')
        self.assertEqual(response.status_code, 404)


class TopicsListingViewTest(TestCase):
    def setUp(self):
        call_command('seed_taxonomy')

    def test_get_topics_returns_parents_leaves_hierarchy(self):
        response = self.client.get('/api/topics?language=en')
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn('parents', data)
        self.assertIn('leaves', data)
        self.assertIn('hierarchy', data)
        self.assertIn('version', data)
        self.assertIn('language', data)

    def test_get_topics_returns_etag(self):
        response = self.client.get('/api/topics?language=en')
        self.assertIn('ETag', response.headers)

    def test_if_none_match_returns_304(self):
        first = self.client.get('/api/topics?language=en')
        etag = first.headers['ETag']
        second = self.client.get('/api/topics?language=en', HTTP_IF_NONE_MATCH=etag)
        self.assertEqual(second.status_code, 304)

    def test_unsupported_language_returns_400(self):
        response = self.client.get('/api/topics?language=fr')
        self.assertEqual(response.status_code, 400)

    def test_omitted_language_uses_default(self):
        response = self.client.get('/api/topics')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['language'], 'en')


class ArticleSimilarityViewTest(TestCase):
    def setUp(self):
        call_command('seed_taxonomy')
        # Source + 2 candidates in opengov/en bucket.
        from topic_extraction.models import ArticleSimilarity
        ArticleSimilarity.objects.create(
            platform='opengov', article_id='src', language='en',
            vector=[1.0, 0.0], model_name='mpnet', method='m1',
        )
        ArticleSimilarity.objects.create(
            platform='opengov', article_id='c1', language='en',
            vector=[0.9, 0.1], model_name='mpnet', method='m1',
        )
        ArticleSimilarity.objects.create(
            platform='opengov', article_id='c2', language='en',
            vector=[0.5, 0.5], model_name='mpnet', method='m1',
        )

    def test_happy_path_returns_ranked_results(self):
        response = self.client.get('/api/articles/opengov/src/similar?k=10')
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data['platform'], 'opengov')
        self.assertEqual(data['article_id'], 'src')
        self.assertEqual(data['count'], 2)
        self.assertEqual(len(data['results']), 2)
        # Closer match first.
        self.assertEqual(data['results'][0]['article_id'], 'c1')
        # Required fields per result.
        first = data['results'][0]
        self.assertIn('platform', first)
        self.assertIn('article_id', first)
        self.assertIn('language', first)
        self.assertIn('raw_score', first)
        self.assertIn('z_score', first)

    def test_response_shape(self):
        data = self.client.get('/api/articles/opengov/src/similar').json()
        self.assertEqual(list(data), [
            'platform', 'article_id', 'count', 'profile', 'source_standard_clause',
            'threshold', 'results',
        ])
        self.assertIsNone(data['profile'])
        self.assertFalse(data['source_standard_clause'])
        self.assertIsNone(data['threshold'])
        self.assertEqual(list(data['results'][0]), [
            'platform', 'article_id', 'language', 'score', 'raw_score', 'z_score', 'group',
        ])
        self.assertIsNone(data['results'][0]['z_score'])
        self.assertIsNone(data['results'][0]['group'])

    def _get(self, query):
        return self.client.get('/api/articles/opengov/src/similar?' + query)

    def _group_fixtures(self):
        from topic_extraction.models import ArticleSimilarity
        ArticleSimilarity.objects.filter(article_id='src').update(group='g')
        ArticleSimilarity.objects.filter(article_id='c1').update(group='g')

    def test_flags_true_only(self):
        self._group_fixtures()
        for value in ('false', '1', 'yes', 'True', ''):
            r = self._get(f'exclude_same_group={value}')
            self.assertEqual(r.status_code, 200, value)
            self.assertEqual(r.json()['count'], 2, value)
        r = self._get('exclude_same_group=true')
        self.assertEqual(r.status_code, 200)
        self.assertEqual([x['article_id'] for x in r.json()['results']], ['c2'])

    def _options_passed(self, query):
        from topic_extraction.similarity import SimilarityResponse
        empty = SimilarityResponse(
            results=[], profile=None, source_standard_clause=False, threshold=None)
        with patch('topic_extraction.views.find_similar',
                   return_value=empty) as mock_find:
            response = self._get(query)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(mock_find.call_count, 1)
        return mock_find.call_args.args[2]

    def test_switch_flags_reach_find_similar_only_on_exact_true(self):
        for flag in ('include_standard_clauses', 'no_threshold', 'raw'):
            with self.subTest(flag=flag, value='true'):
                self.assertIs(getattr(self._options_passed(f'{flag}=true'), flag), True)
            with self.subTest(flag=flag, value='absent'):
                self.assertIs(getattr(self._options_passed(''), flag), False)
            for value in ('True', '1'):
                with self.subTest(flag=flag, value=value):
                    self.assertIs(
                        getattr(self._options_passed(f'{flag}={value}'), flag), False)

    def test_max_per_group_validation(self):
        for value in ('0', '-1', 'x', '1.5', ''):
            r = self._get(f'max_per_group={value}')
            self.assertEqual(r.status_code, 400, value)
            self.assertIn('error', r.json())
        self.assertEqual(self._get('max_per_group=2').status_code, 200)

    def test_min_score_validation(self):
        for value in ('x', 'nan', 'inf', '-inf', ''):
            self.assertEqual(self._get(f'min_score={value}').status_code, 400, value)
        r = self._get('min_score=0.5')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['threshold'], 0.5)

    def test_min_percentile_validation(self):
        for value in ('98', '99.90', ''):
            self.assertEqual(self._get(f'min_percentile={value}').status_code, 400, value)
        for value in ('50', '90', '95', '99', '99.9'):
            self.assertEqual(self._get(f'min_percentile={value}').status_code, 200, value)

    def test_min_percentile_without_profile_is_accepted(self):
        r = self._get('min_percentile=99')
        self.assertEqual(r.status_code, 200)
        self.assertIsNone(r.json()['threshold'])

    def test_standard_source_empty(self):
        from topic_extraction.models import SimilarityProfile
        SimilarityProfile.objects.create(
            name='p1', language='en', model_name='mpnet', method='m1',
            input_form=SimilarityProfile.INPUT_BODY,
            mean=[0.0, 0.0], components=[], standard_titles=[],
            title_key_version=1,
            clause_centroids=[{'vector': [1.0, 0.0], 'threshold': 0.9}],
            calibration={'percentiles': {}}, default_percentile=None, is_active=True,
        )
        data = self._get('').json()
        self.assertEqual(data['count'], 0)
        self.assertEqual(data['results'], [])
        self.assertTrue(data['source_standard_clause'])
        self.assertEqual(data['profile'], 'p1')

    def test_missing_source_returns_404(self):
        response = self.client.get('/api/articles/opengov/does-not-exist/similar')
        self.assertEqual(response.status_code, 404)

    def test_k_zero_returns_400(self):
        response = self.client.get('/api/articles/opengov/src/similar?k=0')
        self.assertEqual(response.status_code, 400)

    def test_k_negative_returns_400(self):
        response = self.client.get('/api/articles/opengov/src/similar?k=-1')
        self.assertEqual(response.status_code, 400)

    def test_k_too_large_returns_400(self):
        response = self.client.get('/api/articles/opengov/src/similar?k=101')
        self.assertEqual(response.status_code, 400)

    def test_k_non_integer_returns_400(self):
        response = self.client.get('/api/articles/opengov/src/similar?k=abc')
        self.assertEqual(response.status_code, 400)

    def test_unknown_topic_slug_returns_400(self):
        response = self.client.get('/api/articles/opengov/src/similar?topic_slug=not-a-real-slug')
        self.assertEqual(response.status_code, 400)

    def test_empty_topic_slug_treated_as_no_filter(self):
        """`?topic_slug=` (empty string) should be normalized to None and act
        as if the filter wasn't passed. Tests the `or None` defensive code."""
        response = self.client.get('/api/articles/opengov/src/similar?topic_slug=')
        self.assertEqual(response.status_code, 200)
        # Should return the same results as if no topic_slug was passed.
        self.assertEqual(response.json()['count'], 2)

    def test_default_k_is_10(self):
        # No k param — should still return what's available (only 2 candidates here).
        response = self.client.get('/api/articles/opengov/src/similar')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['count'], 2)

    def test_empty_candidate_pool_returns_200_with_count_zero(self):
        """Source exists but no candidates in its (platform, language) bucket.
        Should return 200 with empty results, not 404."""
        from topic_extraction.models import ArticleSimilarity
        # Create a source in a fresh bucket with no other candidates.
        ArticleSimilarity.objects.create(
            platform='opengov', article_id='lonely', language='de',
            vector=[1.0, 0.0], model_name='mpnet', method='m1',
        )
        response = self.client.get('/api/articles/opengov/lonely/similar')
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data['count'], 0)
        self.assertEqual(data['results'], [])
        # Source platform and article_id still echoed.
        self.assertEqual(data['platform'], 'opengov')
        self.assertEqual(data['article_id'], 'lonely')

    def test_phase1_article_endpoint_still_works(self):
        # Sanity: /api/topics/article/<id> still works (Phase 1 endpoint).
        # This test catches any URL pattern collision.
        from topic_extraction.models import ArticleTopic
        ArticleTopic.objects.create(
            article_id='top-1', platform='opengov', language='el',
            language_source='detected',
            raw_topics=[{'label': 'x', 'score': 0.5}],
            normalized=[{'topic_id': 'education_policy', 'score': 0.5}],
            backend='embedding', taxonomy_version='test',
        )
        response = self.client.get('/api/topics/article/top-1')
        self.assertEqual(response.status_code, 200)
