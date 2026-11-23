import hashlib
import os
from collections import Counter
from unittest import skipUnless

from django.conf import settings
from django.test import SimpleTestCase

from topic_extraction.similarity_titles import (
    SEED_TITLE_CLASSES, TITLE_RULES_VERSION, hash_title, normalize_title, title_key,
)


def _parquet_path():
    default = os.path.join(settings.BASE_DIR, 'resources', 'deliberations',
                           'opengov_deliberations_v2.parquet')
    return getattr(settings, 'OPENGOV_PARQUET_PATH', default)


class NormalizeTitleTest(SimpleTestCase):
    CASES_EL = {
        'Άρθρο 12 Έναρξη ισχύος': 'εναρξη ισχυος',
        'Άρθρο 5: Μεταβατικές διατάξεις.': 'μεταβατικες διαταξεις',
        'ΕΝΑΡΞΗ ΙΣΧΥΟΣ': 'εναρξη ισχυος',
        'ΜΕΡΟΣ Α΄ ΣΚΟΠΟΣ ΚΑΙ ΑΝΤΙΚΕΙΜΕΝΟ Άρθρο 1 Σκοπός': 'σκοπος',
        'ΚΕΦΑΛΑΙΟ Δ΄ ΚΑΤΑΡΓΟΥΜΕΝΗ ΔΙΑΤΑΞΗ Άρθρο 56 Καταργούμενες διατάξεις': 'καταργουμενες διαταξεις',
        "Κεφάλαιο Α' Γενικές διατάξεις": 'γενικες διαταξεις',
        'Άρθρο 18 Καταργούμενες διατάξεις – Κατάργηση περ. ζ) παρ. 1': 'καταργουμενες διαταξεις καταργηση περ ζ παρ 1',
        '1. Ορισμοί': 'ορισμοι',
        # real opengov titles the first draft of these rules got wrong (plan review, 2026-11-20)
        'ΜΕΡΟΣ Ε΄ ΕΝΑΡΞΗ ΙΣΧΥΟΣ (άρθρο 30)': 'εναρξη ισχυος',
        'ΚΕΦΑΛΑΙΟ Ι’ ΕΞΟΥΣΙΟΔΟΤΙΚΕΣ – ΜΕΤΑΒΑΤΙΚΕΣ – ΚΑΤΑΡΓΟΥΜΕΝΕΣ ΔΙΑΤΑΞΕΙΣ (άρθρα 47-49)':
            'εξουσιοδοτικες μεταβατικες καταργουμενες διαταξεις',
        'Άρθρο 2 (Άρθρο 1 της Οδηγίας (ΕΕ) 2010/13) Ορισμοί': 'ορισμοι',
        'Άρθρο Ενδέκατο – Αρμοδιότητα': 'αρμοδιοτητα',
        'Άρθρο δέκατο τρίτο Κυρώσεις': 'κυρωσεις',
        # a parenthetical that is the whole title is kept (fix round 1)
        'Άρθρο 03 – (Έναρξη Ισχύος/Μεταβατική Διάταξη)': 'εναρξη ισχυος μεταβατικη διαταξη',
        'Άρθρο 5 (Παραρτήματα)': 'παραρτηματα',
    }
    NOT_USABLE_EL = [None, '', '   ', 'Άρθρο 7', 'Άρθρο πρώτο', 'Άρθρο μόνο', 'Άρθρα 1-2',
                     'Κεφάλαιο Β', 'Μέρος Α΄', 'ΜΕΡΟΣ ΣΤ’', '12.', 'Τμήμα 1', 'Άρθρο εικοστό',
                     'Άρθρο 10 – (άρθρο 1 της Οδηγίας)']

    def test_greek_cases(self):
        for title, expected in self.CASES_EL.items():
            with self.subTest(title=title):
                self.assertEqual(normalize_title(title, 'el'), expected)

    def test_greek_not_usable(self):
        for title in self.NOT_USABLE_EL:
            with self.subTest(title=title):
                self.assertIsNone(normalize_title(title, 'el'))

    def test_english_article_prefix(self):
        self.assertEqual(normalize_title('Article 3 – Entry into force', 'en'), 'entry into force')

    def test_english_words_that_look_roman_are_kept(self):
        self.assertEqual(normalize_title('Article 5 Civil liability', 'en'), 'civil liability')
        self.assertEqual(normalize_title('Art and culture', 'en'), 'art and culture')

    def test_german_article_prefix(self):
        self.assertEqual(normalize_title('Artikel 4 Inkrafttreten', 'de'), 'inkrafttreten')

    def test_unknown_language_gives_none(self):
        self.assertIsNone(normalize_title('Έναρξη ισχύος', 'fr'))


class TitleKeyTest(SimpleTestCase):
    def test_key_and_version(self):
        self.assertEqual(title_key('Άρθρο 3 Έναρξη ισχύος', 'el'),
                         (hashlib.sha256('εναρξη ισχυος'.encode()).hexdigest(), 1))
        self.assertEqual(hash_title('εναρξη ισχυος'),
                         hashlib.sha256('εναρξη ισχυος'.encode('utf-8')).hexdigest())

    def test_not_usable_gives_nulls(self):
        self.assertEqual(title_key('Άρθρο 3', 'el'), (None, None))
        self.assertEqual(title_key(None, 'el'), (None, None))

    def test_version_table(self):
        self.assertEqual(TITLE_RULES_VERSION, {'el': 1, 'en': 1, 'de': 1})


@skipUnless(os.path.exists(_parquet_path()), 'opengov parquet not available')
class RealCorpusTitlesTest(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        # read only the nested title column; the full file is 375 MB with bodies and comments
        table = pq.ParquetFile(_parquet_path()).read(columns=['articles.list.element.title'])
        cls.titles = (pc.list_flatten(table.column('articles')).combine_chunks()
                      .field('title').to_pylist())
        cls.normalised = [normalize_title(t, 'el') for t in cls.titles]

    def test_unusable_count_near_spec_figure(self):
        unusable = sum(1 for n in self.normalised if n is None)
        self.assertTrue(1_700 <= unusable <= 2_300, unusable)

    def test_no_cross_reference_leftovers(self):
        firsts = Counter(n.split()[0] for n in self.normalised if n)
        common = {tok for tok, _ in firsts.most_common(40)}
        self.assertNotIn('της', common)
        self.assertNotIn('οδηγιας', common)


class SeedClassesTest(SimpleTestCase):
    def test_seed_titles_are_already_normalised(self):
        for cls, titles in SEED_TITLE_CLASSES['el'].items():
            for t in titles:
                with self.subTest(cls=cls, title=t):
                    self.assertEqual(normalize_title(t, 'el'), t)

    def test_seed_has_the_four_classes_and_no_amendments(self):
        self.assertEqual(set(SEED_TITLE_CLASSES['el']),
                         {'entry_into_force', 'transitional_final', 'repealed', 'authorising'})
        for titles in SEED_TITLE_CLASSES['el'].values():
            for t in titles:
                self.assertNotIn('τροποποι', t)

    def test_other_languages_have_empty_seeds(self):
        self.assertEqual(SEED_TITLE_CLASSES['en'], {})
        self.assertEqual(SEED_TITLE_CLASSES['de'], {})
