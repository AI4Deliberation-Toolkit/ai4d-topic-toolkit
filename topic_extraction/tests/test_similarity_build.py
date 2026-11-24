import json
import os
import tempfile

import numpy as np
from django.test import SimpleTestCase

from topic_extraction.similarity_build import (
    CALIBRATION_PAIRS, DEFAULT_COMPONENTS, DEFAULT_MIN_CONSULTATIONS, DEFAULT_SEED,
    MIN_CENTROID_MEMBERS, CorpusRow, CorpusTooSmallError, article_classes,
    build_centroids, calibrate, centroid_negatives, evaluate, fit_centering,
    learn_standard_titles, read_corpus, read_exclude_file, seed_match_counts,
)
from topic_extraction.similarity_profile import CALIBRATION_PERCENTILES
from topic_extraction.similarity_titles import SEED_TITLE_CLASSES


def _unit_rows(a):
    a = np.asarray(a, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def _no_seed_standard(language='el'):
    """A StandardTitles holding only the seed titles."""
    return learn_standard_titles([], [], language, DEFAULT_MIN_CONSULTATIONS, set())


class ConstantsTest(SimpleTestCase):
    def test_constants(self):
        self.assertEqual(DEFAULT_SEED, 20261119)
        self.assertEqual(DEFAULT_COMPONENTS, 1)
        self.assertEqual(DEFAULT_MIN_CONSULTATIONS, 20)
        self.assertEqual(MIN_CENTROID_MEMBERS, 20)
        self.assertEqual(CALIBRATION_PAIRS, 200_000)


class ReadCorpusTest(SimpleTestCase):
    def test_reads_header_and_rows_with_string_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'c.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                f.write(json.dumps({'source': 'opengov', 'date_range': None,
                                    'consultations': 1, 'articles': 2,
                                    'ministries': 1}) + '\n')
                f.write(json.dumps({'consultation_id': 7, 'ministry': 'minenv',
                                    'title': 'Τίτλος', 'body': 'Κείμενο'}) + '\n')
                f.write('\n')
                f.write(json.dumps({'consultation_id': 8, 'ministry': None,
                                    'title': '', 'body': 'Άλλο'}) + '\n')
            header, rows = read_corpus(path)
        self.assertEqual(header['source'], 'opengov')
        self.assertEqual(rows, [
            CorpusRow('7', 'minenv', 'Τίτλος', 'Κείμενο'),
            CorpusRow('8', None, '', 'Άλλο'),
        ])

    def test_missing_header_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'c.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                f.write(json.dumps({'consultation_id': 7, 'ministry': None,
                                    'title': 't', 'body': 'b'}) + '\n')
            with self.assertRaises(ValueError):
                read_corpus(path)


class FitCenteringTest(SimpleTestCase):
    def test_fit_centering_mean_and_orthonormal_components(self):
        rng = np.random.default_rng(0)
        vectors = rng.normal(size=(60, 8)).astype(np.float32)
        vectors[:, 2] *= 10  # a dominant direction
        mean, comps = fit_centering(vectors, 3)
        np.testing.assert_allclose(mean, vectors.mean(axis=0), atol=1e-5)
        self.assertEqual(mean.shape, (8,))
        self.assertEqual(comps.shape, (3, 8))
        self.assertEqual(comps.dtype, np.float32)
        np.testing.assert_allclose(comps @ comps.T, np.eye(3), atol=1e-5)
        self.assertGreater(abs(comps[0, 2]), 0.99)

    def test_fit_centering_reproducible(self):
        rng = np.random.default_rng(1)
        vectors = rng.normal(size=(30, 6)).astype(np.float32)
        a = fit_centering(vectors, 2)
        b = fit_centering(vectors.copy(), 2)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_fit_centering_zero_components(self):
        vectors = np.random.default_rng(0).normal(size=(10, 5)).astype(np.float32)
        mean, comps = fit_centering(vectors, 0)
        self.assertEqual(comps.shape, (0, 5))
        self.assertEqual(mean.shape, (5,))


class StandardTitlesTest(SimpleTestCase):
    def test_seed_titles_standard_regardless_of_count(self):
        std = learn_standard_titles(['ισχυς', 'ισχυς', None], ['1', '2', '3'], 'el', 20, set())
        seed_titles = [t for titles in SEED_TITLE_CLASSES['el'].values() for t in titles]
        self.assertEqual([e['title'] for e in std.entries], seed_titles)
        by_title = {e['title']: e for e in std.entries}
        self.assertEqual(by_title['ισχυς'], {'title': 'ισχυς', 'class': 'entry_into_force',
                                             'consultations': 2})
        self.assertEqual(by_title['εναρξη ισχυος']['consultations'], 0)
        self.assertEqual(by_title['εξουσιοδοτηση']['class'], 'authorising')
        self.assertEqual(std.excluded_seed, [])
        self.assertEqual(std.excluded_learned, [])

    def test_learned_needs_min_consultations(self):
        titles, ids = [], []
        for c in range(19):  # 'σκοπος': 19 consultations, repeated in one of them
            titles.append('σκοπος')
            ids.append(str(c))
        titles += ['σκοπος'] * 5
        ids += ['0'] * 5
        for c in range(20):
            titles.append('ορισμοι')
            ids.append(f'x{c}')
        for c in range(25):
            titles.append('αρμοδιοτητες')
            ids.append(f'y{c}')
        std = learn_standard_titles(titles, ids, 'el', 20, set())
        learned = [e for e in std.entries if e['class'] not in SEED_TITLE_CLASSES['el']]
        self.assertEqual(learned, [
            {'title': 'αρμοδιοτητες', 'class': 'αρμοδιοτητες', 'consultations': 25},
            {'title': 'ορισμοι', 'class': 'ορισμοι', 'consultations': 20},
        ])
        n_seed = sum(len(t) for t in SEED_TITLE_CLASSES['el'].values())
        self.assertEqual(std.entries[n_seed:], learned)  # seed first

    def test_unusable_titles_never_learned(self):
        titles = [None] * 50
        ids = [str(i) for i in range(50)]
        std = learn_standard_titles(titles, ids, 'el', 20, set())
        self.assertNotIn(None, [e['title'] for e in std.entries])
        self.assertEqual(len(std.entries), sum(len(t) for t in SEED_TITLE_CLASSES['el'].values()))

    def test_language_without_seeds(self):
        std = learn_standard_titles(['purpose'] * 3, ['1', '2', '3'], 'en', 3, set())
        self.assertEqual(std.entries, [{'title': 'purpose', 'class': 'purpose',
                                        'consultations': 3}])

    def test_excluded_seed_title_removed_and_reported(self):
        titles = ['ορισμοι'] * 25 + ['ισχυς']
        ids = [str(i) for i in range(25)] + ['0']
        std = learn_standard_titles(titles, ids, 'el', 20, {'ισχυς', 'ορισμοι'})
        entry_titles = [e['title'] for e in std.entries]
        self.assertNotIn('ισχυς', entry_titles)
        self.assertNotIn('ορισμοι', entry_titles)
        self.assertIn('εναρξη ισχυος', entry_titles)
        self.assertEqual(std.excluded_seed, ['ισχυς'])
        self.assertEqual(std.excluded_learned, ['ορισμοι'])

    def test_read_exclude_file_normalises_and_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'exclude.txt')
            with open(path, 'w', encoding='utf-8') as f:
                f.write('# header comment\nΆρθρο 3 Σκοπός\n\n   \n# x\nΆρθρο 5\nεναρξη ισχυος\n')
            self.assertEqual(read_exclude_file(path, 'el'), {'σκοπος', 'εναρξη ισχυος'})

    def test_shipped_exclude_file_has_no_titles(self):
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            'similarity_data', 'exclude_titles_el.txt')
        self.assertEqual(read_exclude_file(path, 'el'), set())

    def test_article_classes(self):
        std = learn_standard_titles(['ορισμοι'] * 2, ['1', '2'], 'el', 2, set())
        self.assertEqual(
            article_classes(['ισχυς', 'ορισμοι', None, 'εναρξη ισχυος του νομου', 'αλλο'], std),
            ['entry_into_force', 'ορισμοι', None, None, None])

    def test_seed_match_counts_exact_vs_contains(self):
        counts = seed_match_counts(
            ['εναρξη ισχυος', 'εναρξη ισχυος του νομου 4000', 'σκοπος', None,
             'ισχυσαν οροι', 'τελικες διαταξεις'], 'el')
        self.assertEqual(counts, {'exact': 2, 'contains': 3})

    def test_negatives_exclude_untitled_and_seed_variants(self):
        std = _no_seed_standard()
        neg = centroid_negatives(
            [None, 'εναρξη ισχυος του νομου 4000', 'εναρξη ισχυος',
             'αρμοδιοτητες υπουργου', 'ισχυσαν οροι'], std)
        self.assertEqual(neg.dtype, bool)
        self.assertEqual(neg.tolist(), [False, False, False, True, True])


class CentroidsTest(SimpleTestCase):
    def _data(self, n_a, n_b, n_neg, d=6, seed=0):
        rng = np.random.default_rng(seed)
        a = _unit_rows(np.eye(d)[0] + 0.1 * rng.normal(size=(n_a, d)))
        b = _unit_rows(np.eye(d)[1] + 0.1 * rng.normal(size=(n_b, d)))
        neg = rng.normal(size=(n_neg, d))
        neg[:, :2] *= 0.1  # mostly off the class directions
        neg = _unit_rows(neg)
        centred = np.vstack([a, b, neg]).astype(np.float32)
        classes = ['a'] * n_a + ['b'] * n_b + [None] * n_neg
        negatives = np.array([False] * (n_a + n_b) + [True] * n_neg)
        return centred, classes, negatives

    def test_centroids_only_for_large_classes(self):
        centred, classes, negatives = self._data(19, 20, 30)
        out = build_centroids(centred, classes, negatives, 20)
        self.assertEqual([c['class'] for c in out], ['b'])
        self.assertEqual(out[0]['members'], 20)
        vec = np.asarray(out[0]['vector'])
        self.assertIsInstance(out[0]['vector'], list)
        self.assertEqual(vec.shape, (6,))
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)
        json.dumps(out)  # JSON-serialisable

    def _expected(self, centred, members, negatives):
        mean = centred[members].astype(np.float64).mean(axis=0)
        cen = mean / np.linalg.norm(mean)
        m = centred[members] @ cen
        n = centred[negatives] @ cen
        return round(float(max(np.percentile(m, 10), np.percentile(n, 99.9))), 4), m, n

    def test_centroid_threshold_rule(self):
        # members dominate: negatives are random, far from the class
        centred, classes, negatives = self._data(0, 30, 40, seed=3)
        members = np.array([c == 'b' for c in classes])
        (out,) = build_centroids(centred, classes, negatives, 20)
        threshold, m, n = self._expected(centred, members, negatives)
        self.assertGreater(np.percentile(m, 10), np.percentile(n, 99.9))
        self.assertAlmostEqual(out['threshold'], threshold, places=4)
        self.assertEqual(out['threshold'], round(out['threshold'], 4))
        self.assertAlmostEqual(out['recall'], float(np.mean(m >= out['threshold'])),
                               delta=1 / len(m) + 1e-9)  # float32 vs float64 at the boundary
        self.assertGreaterEqual(out['recall'], 0.85)
        self.assertEqual(out['false_flags'], int(np.sum(n >= out['threshold'])))

        # negatives dominate: one negative sits right on the class direction
        centred2 = centred.copy()
        centred2[-1] = np.eye(6, dtype=np.float32)[1]
        (out2,) = build_centroids(centred2, classes, negatives, 20)
        threshold2, m2, n2 = self._expected(centred2, members, negatives)
        self.assertLess(np.percentile(m2, 10), np.percentile(n2, 99.9))
        self.assertAlmostEqual(out2['threshold'], threshold2, places=4)
        self.assertLess(out2['recall'], 1.0)

    def test_untitled_flags(self):
        centred, classes, negatives = self._data(0, 25, 30, seed=4)
        untitled = np.zeros(len(classes), dtype=bool)
        extra = np.eye(6, dtype=np.float32)[1:2]  # an untitled article on the class direction
        centred = np.vstack([centred, extra])
        classes = classes + [None]
        negatives = np.append(negatives, False)
        untitled = np.append(untitled, True)
        (out,) = build_centroids(centred, classes, negatives, 20, untitled=untitled)
        self.assertEqual(out['untitled_flags'], 1)

    def test_too_small_corpus_raises(self):
        with self.assertRaises(CorpusTooSmallError):
            fit_centering(np.ones((3, 4), dtype=np.float32), 3)
        centred, classes, negatives = self._data(0, 20, 5)
        with self.assertRaises(CorpusTooSmallError):
            build_centroids(centred, classes, np.zeros(len(classes), dtype=bool), 20)
        vecs = _unit_rows(np.random.default_rng(0).normal(size=(6, 4)))
        with self.assertRaises(CorpusTooSmallError):  # one consultation only
            calibrate(vecs, ['1'] * 6, np.zeros(6, dtype=bool), 1, 100)
        with self.assertRaises(CorpusTooSmallError):  # the only other consultation is standard
            calibrate(vecs, ['1'] * 5 + ['2'], np.array([False] * 5 + [True]), 1, 100)


class CalibrateTest(SimpleTestCase):
    def _data(self):
        # each consultation's articles share one basis vector: same-consultation
        # pairs have cosine 1, cross-consultation pairs 0
        eye = np.eye(4, dtype=np.float32)
        vecs = np.vstack([np.repeat(eye[c:c + 1], 5, axis=0) for c in range(3)])
        ids = [str(c) for c in range(3) for _ in range(5)]
        # a standard article in consultation 0 that copies consultation 1's vector
        vecs = np.vstack([vecs, eye[1:2]])
        ids.append('0')
        standard = np.array([False] * 15 + [True])
        return vecs, ids, standard

    def test_calibration_reproducible_and_cross_consultation(self):
        vecs, ids, standard = self._data()
        a = calibrate(vecs, ids, standard, 42, 500)
        b = calibrate(vecs.copy(), list(ids), standard.copy(), 42, 500)
        self.assertEqual(a, b)
        self.assertEqual(a['seed'], 42)
        self.assertEqual(a['sample_size'], 500)
        self.assertEqual(tuple(a['percentiles']), CALIBRATION_PERCENTILES)
        for v in a['percentiles'].values():
            self.assertIsInstance(v, float)
            self.assertAlmostEqual(v, 0.0, places=6)  # no same-consultation or standard pair
        json.dumps(a)


class EvaluateTest(SimpleTestCase):
    def _data(self):
        a = [1.0, 0.0, 0.0]
        vecs = _unit_rows([a, a, [1.0, 0.2, 0.0], [0.5, 0.0, 1.0]])
        ids = ['A', 'A', 'B', 'C']
        ministries = ['m1', 'm1', 'm2', 'm1']
        return vecs, ids, ministries

    def test_evaluate_excludes_same_consultation(self):
        vecs, ids, ministries = self._data()
        out = evaluate(vecs, vecs, ids, ministries, np.zeros(4, dtype=bool), k=1)
        for mode in ('raw', 'centred', 'centred_filtered'):
            self.assertEqual(out[mode]['sources'], 4)
            # A1→B, A2→B, B→A, C→A: only C's neighbour shares its ministry
            self.assertAlmostEqual(out[mode]['same_ministry_share'], 0.25)
            self.assertEqual(out[mode]['standard_share'], 0.0)

    def test_evaluate_filters_standard(self):
        vecs, ids, ministries = self._data()
        standard = np.array([False, False, True, False])
        out = evaluate(vecs, vecs, ids, ministries, standard, k=1)
        self.assertAlmostEqual(out['raw']['standard_share'], 0.5)  # A1→B, A2→B
        self.assertEqual(out['centred_filtered']['sources'], 3)
        self.assertAlmostEqual(out['centred_filtered']['same_ministry_share'], 1.0)
        self.assertEqual(out['centred_filtered']['standard_share'], 0.0)

    def test_evaluate_reports_aggregates_only(self):
        rng = np.random.default_rng(5)
        raw = _unit_rows(rng.normal(size=(40, 8)))
        centred = _unit_rows(rng.normal(size=(40, 8)))
        ids = [str(i % 7) for i in range(40)]
        ministries = [None if i % 5 == 0 else f'm{i % 3}' for i in range(40)]
        standard = np.array([i % 6 == 0 for i in range(40)])
        out = evaluate(raw, centred, ids, ministries, standard)
        self.assertEqual(set(out), {'raw', 'centred', 'centred_filtered'})
        for stats in out.values():
            self.assertEqual(set(stats), {'sources', 'same_ministry_share', 'standard_share'})
            self.assertIsInstance(stats['sources'], int)
            for key in ('same_ministry_share', 'standard_share'):
                self.assertIsInstance(stats[key], float)
                self.assertTrue(0.0 <= stats[key] <= 1.0)
        json.dumps(out)
        # blockwise gives the same numbers
        self.assertEqual(evaluate(raw, centred, ids, ministries, standard, block=3), out)
