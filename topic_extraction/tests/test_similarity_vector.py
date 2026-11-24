import numpy as np
from unittest.mock import patch, MagicMock

from django.core.management import call_command
from django.test import SimpleTestCase, TestCase, override_settings

from topic_extraction import similarity_vector as sv
from topic_extraction.similarity_vector import (
    SimilaritySettingsError, build_method, compose_input, compute_similarity_vector,
    embed_texts, get_similarity_model, reset_similarity_model_cache, split_pieces,
)
from topic_extraction.tests.fakes import FakeModel, FakeTokenizer

E5 = 'intfloat/multilingual-e5-base'


class BuildMethodTest(SimpleTestCase):
    def test_default_mpnet_style(self):
        self.assertEqual(build_method(FakeModel(), 'sentence-transformers/x-mpnet'),
                         'chunked-mean-v1-p120-m8')

    @override_settings(SIMILARITY_PIECE_TOKENS=480)
    def test_e5_adds_q(self):
        self.assertEqual(build_method(FakeModel(max_seq_length=512), E5),
                         'chunked-mean-v1-p480-m8-q')

    @override_settings(SIMILARITY_PIECE_TOKENS=127)
    def test_too_large_for_window_raises(self):
        with self.assertRaises(SimilaritySettingsError):
            build_method(FakeModel(), 'mpnet')

    @override_settings(SIMILARITY_PIECE_TOKENS=126)
    def test_e5_prefix_tokens_count(self):
        self.assertEqual(build_method(FakeModel(), 'mpnet'), 'chunked-mean-v1-p126-m8')
        with self.assertRaises(SimilaritySettingsError):
            build_method(FakeModel(), E5)

    @override_settings(SIMILARITY_PIECE_TOKENS=0)
    def test_piece_tokens_must_be_positive(self):
        with self.assertRaises(SimilaritySettingsError):
            build_method(FakeModel(), 'mpnet')

    @override_settings(SIMILARITY_MAX_PIECES=0)
    def test_max_pieces_must_be_positive(self):
        with self.assertRaises(SimilaritySettingsError):
            build_method(FakeModel(), 'mpnet')

    def test_does_not_touch_max_seq_length(self):
        m = FakeModel()
        build_method(m, 'mpnet')
        self.assertEqual(m.max_seq_length, 128)


class SplitPiecesTest(SimpleTestCase):
    def test_pieces_cover_text_in_order(self):
        text = ' '.join(f'w{i}' for i in range(250))
        pieces = split_pieces(FakeTokenizer(), text, 120, 8)
        self.assertEqual(len(pieces), 3)
        self.assertEqual(' '.join(pieces), text)

    def test_max_pieces_cuts(self):
        text = ' '.join(f'w{i}' for i in range(2000))
        self.assertEqual(len(split_pieces(FakeTokenizer(), text, 120, 8)), 8)

    def test_whitespace_only_gives_no_pieces(self):
        self.assertEqual(split_pieces(FakeTokenizer(), '   \n', 120, 8), [])

    def test_tokenizer_called_with_verbose_false(self):
        calls = []

        def tok(text, **kwargs):
            calls.append(kwargs)
            return {'offset_mapping': [(0, 2)]}

        split_pieces(tok, 'hi', 120, 8)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0].get('verbose'), False)


class EmbedTextsTest(SimpleTestCase):
    TEXT = ' '.join(f'word{i}' for i in range(300))

    def test_mean_of_pieces_renormalised(self):
        model = FakeModel()
        out = embed_texts(model, 'mpnet', [self.TEXT])
        pieces = split_pieces(model.tokenizer, self.TEXT, 120, 8)
        mean = FakeModel().encode(pieces, normalize_embeddings=True).mean(axis=0)
        mean = mean / np.linalg.norm(mean)
        self.assertEqual(out.shape, (1, 16))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out[0], mean, atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(out[0])), 1.0, places=5)

    def test_e5_prefixes_each_piece(self):
        model = FakeModel(max_seq_length=512)
        embed_texts(model, E5, [self.TEXT, 'short text'])
        sent = [t for c in model.calls for t in c['texts']]
        self.assertTrue(sent)
        self.assertTrue(all(t.startswith('query: ') for t in sent))

    def test_no_pieces_raises_value_error(self):
        with self.assertRaises(ValueError):
            embed_texts(FakeModel(), 'mpnet', ['   '])

    def test_deterministic(self):
        a = embed_texts(FakeModel(), 'mpnet', [self.TEXT, 'other text here'])
        b = embed_texts(FakeModel(), 'mpnet', [self.TEXT, 'other text here'])
        self.assertTrue(np.array_equal(a, b))

    def test_many_texts_one_encode_call(self):
        model = FakeModel()
        out = embed_texts(model, 'mpnet', [self.TEXT, 'a b c'])
        self.assertEqual(out.shape, (2, 16))
        self.assertEqual(len(model.calls), 1)


class ComposeInputTest(SimpleTestCase):
    def test_title_prepended(self):
        self.assertEqual(compose_input('body', ' T '), 'T\n\nbody')

    def test_blank_or_none_title(self):
        self.assertEqual(compose_input('body', '  '), 'body')
        self.assertEqual(compose_input('body', None), 'body')


class ComputeSimilarityVectorTest(SimpleTestCase):
    def _run(self, article, title):
        model = FakeModel()
        with patch.object(sv, 'get_similarity_model', return_value=model), \
                patch.object(sv, 'similarity_model_name', return_value='mpnet'):
            return model, compute_similarity_vector(article, title)

    def test_with_title(self):
        model, res = self._run('κείμενο άρθρου', 'Τίτλος')
        self.assertTrue(model.calls[0]['texts'][0].startswith('Τίτλος\n\n'))
        self.assertTrue(res.has_title)

    def test_empty_title_is_no_title(self):
        model, res = self._run('κείμενο άρθρου', '')
        self.assertEqual(model.calls[0]['texts'], ['κείμενο άρθρου'])
        self.assertFalse(res.has_title)

    def test_reports_model_and_method(self):
        _, res = self._run('κείμενο άρθρου', None)
        self.assertEqual(res.model_name, 'mpnet')
        self.assertEqual(res.method, 'chunked-mean-v1-p120-m8')
        self.assertEqual(len(res.vector), 16)
        self.assertIsInstance(res.vector[0], float)


class GetSimilarityModelTest(SimpleTestCase):
    def tearDown(self):
        reset_similarity_model_cache()

    def test_reuses_topic_model_when_names_equal(self):
        topic = object()
        with patch('topic_extraction.taxonomy.get_embedding_model', return_value=topic):
            self.assertIs(get_similarity_model(), topic)

    def test_no_stale_cache_after_patch(self):
        patched, real = object(), object()
        with patch('topic_extraction.taxonomy.get_embedding_model', return_value=patched):
            self.assertIs(get_similarity_model(), patched)
        with patch('topic_extraction.taxonomy.get_embedding_model', return_value=real):
            self.assertIs(get_similarity_model(), real)

    @override_settings(SIMILARITY_MODEL_NAME='other/model')
    def test_different_name_loads_second_instance_once(self):
        with patch('sentence_transformers.SentenceTransformer') as st, \
                patch('topic_extraction.taxonomy.get_embedding_model') as topic:
            a = get_similarity_model()
            b = get_similarity_model()
        st.assert_called_once_with('other/model')
        topic.assert_not_called()
        self.assertIs(a, b)

    @override_settings(SIMILARITY_MODEL_NAME='other/model')
    def test_load_failure_is_settings_error_and_not_retried(self):
        with patch('sentence_transformers.SentenceTransformer', side_effect=OSError('nope')) as st:
            with self.assertRaises(SimilaritySettingsError):
                get_similarity_model()
            with self.assertRaises(SimilaritySettingsError):
                get_similarity_model()
        st.assert_called_once()


GREEK = ('Η ψηφιακή διακυβέρνηση και η συμμετοχή των πολιτών στη διαβούλευση '
         'αποτελούν βασικούς άξονες της μεταρρύθμισης του δημοσίου τομέα. ')


class RealModelTest(TestCase):
    """Loads the real mpnet model (slow)."""

    def setUp(self):
        call_command('seed_taxonomy')

    def test_real_mpnet_pieces_fit_and_are_deterministic(self):
        from django.conf import settings
        from topic_extraction import taxonomy
        model = taxonomy.get_embedding_model()
        name = settings.EMBEDDING_MODEL_NAME
        self.assertEqual(build_method(model, name), 'chunked-mean-v1-p120-m8')
        text = GREEK * 100  # ~2,000 words
        pieces = split_pieces(model.tokenizer, text, 120, 8)
        self.assertLessEqual(len(pieces), 8)
        self.assertGreater(len(pieces), 1)
        for p in pieces:
            n = len(model.tokenizer(p, add_special_tokens=False)['input_ids'])
            self.assertLessEqual(n, 126)
        a = compute_similarity_vector(text, 'Τίτλος')
        b = compute_similarity_vector(text, 'Τίτλος')
        self.assertEqual(a.vector, b.vector)
        self.assertEqual(len(a.vector), 768)

    def test_topic_vectors_unchanged_by_similarity_step(self):
        from topic_extraction import taxonomy
        from topic_extraction.extractors.embedding import (
            EmbeddingSimilarityExtractor, _compute_passage_embedding,
        )
        text = 'Η εκπαιδευτική πολιτική στην Ελλάδα και η ψηφιακή μετάβαση των σχολείων.'
        model = taxonomy.get_embedding_model()
        msl = model.max_seq_length
        emb_before = _compute_passage_embedding(text, [], 'el')
        topics_before = EmbeddingSimilarityExtractor().extract_with_embedding(text, [], 'el')[0]
        compute_similarity_vector(GREEK * 100, 'Τίτλος')
        emb_after = _compute_passage_embedding(text, [], 'el')
        topics_after = EmbeddingSimilarityExtractor().extract_with_embedding(text, [], 'el')[0]
        self.assertTrue(np.array_equal(emb_before, emb_after))
        self.assertEqual(topics_before, topics_after)
        self.assertEqual(taxonomy.get_embedding_model().max_seq_length, msl)
