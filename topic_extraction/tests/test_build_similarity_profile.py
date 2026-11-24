import json
import os
import re
import tempfile
from io import StringIO
from unittest.mock import patch

from django.apps import apps
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase, override_settings

from topic_extraction.models import SimilarityProfile
from topic_extraction.similarity_vector import similarity_model_name
from topic_extraction.tests.fakes import FakeModel, NoPodMarkerMixin

LOADER = 'topic_extraction.management.commands.build_similarity_profile._load_model'
BODY_MARKER = 'ZQXJMARKER4711'
CONSULTATION_MARKER = 'consult-ZZ9-unique'

_WORDS = ('λιμένων', 'δασών', 'αλιείας', 'σχολείων', 'νοσοκομείων', 'οδών', 'υδάτων',
          'αεροδρομίων', 'μουσείων', 'φόρων', 'συντάξεων', 'αγορών', 'ενέργειας',
          'τηλεπικοινωνιών', 'σιδηροδρόμων')
_BODY_WORDS = ('ρύθμιση', 'υπουργείο', 'αρμόδια', 'αρχή', 'διαδικασία', 'πολίτες',
               'δήμοι', 'έργα', 'πόροι', 'έλεγχος', 'άδεια', 'μητρώο', 'προθεσμία',
               'πρόστιμο', 'σύμβαση', 'δαπάνη', 'φορέας', 'εποπτεία', 'κανονισμός')


def _seed_articles():
    """25 'Άρθρο N Έναρξη ισχύος' articles in 25 consultations: one centroid."""
    return [{'consultation_id': f'c{i}', 'ministry': 'minfin' if i % 2 else 'minenv',
             'title': f'Άρθρο {i} Έναρξη ισχύος',
             'body': f'Η ισχύς του παρόντος νόμου αρχίζει από τη δημοσίευσή του {i}.'}
            for i in range(25)]


def _ordinary_articles():
    """15 articles with distinct usable titles across 3 consultations."""
    out = []
    for i, word in enumerate(_WORDS):
        body = ' '.join(_BODY_WORDS[(i * 7 + j * 3) % len(_BODY_WORDS)] for j in range(12))
        out.append({'consultation_id': f'o{i % 3}', 'ministry': ['minfin', 'minenv', None][i % 3],
                    'title': f'Ρύθμιση θέματος {word}', 'body': f'{body} {word}'})
    return out


def _profile(name, is_active=False, **kw):
    fields = dict(name=name, language='el', model_name='m', method='x',
                  input_form=SimilarityProfile.INPUT_BODY, mean=[0.0],
                  title_key_version=1, is_active=is_active)
    fields.update(kw)
    return SimilarityProfile.objects.create(**fields)


class BuildSimilarityProfileTest(NoPodMarkerMixin, TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.model = FakeModel()
        patcher = patch(LOADER, return_value=self.model)
        self.loader = patcher.start()
        self.addCleanup(patcher.stop)

    def _write_corpus(self, articles, header=None):
        path = os.path.join(self.tmpdir.name, 'corpus.jsonl')
        header = header or {'source': 'opengov', 'date_range': ['2020-01-01', '2024-12-31'],
                            'consultations': 0, 'articles': len(articles), 'ministries': 0}
        with open(path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(header, ensure_ascii=False) + '\n')
            for a in articles:
                f.write(json.dumps(a, ensure_ascii=False) + '\n')
        return path

    def _run(self, articles=None, name='opengov-el-test', **options):
        if articles is None:
            articles = _seed_articles() + _ordinary_articles()
        path = self._write_corpus(articles)
        out = StringIO()
        call_command('build_similarity_profile', input=path, language='el', name=name,
                     stdout=out, **options)
        return out.getvalue()

    def _counts(self):
        return {m.__name__: m.objects.count()
                for m in apps.get_app_config('topic_extraction').get_models()}

    def test_writes_exactly_one_inactive_profile_and_nothing_else(self):
        before = self._counts()
        self._run()
        after = self._counts()
        self.assertEqual(after.pop('SimilarityProfile'), before.pop('SimilarityProfile') + 1)
        self.assertEqual(after, before)
        for model in ('ArticleSimilarity', 'ArticleEmbedding', 'ArticleTopic'):
            self.assertIn(model, after)
        profile = SimilarityProfile.objects.get()
        self.assertFalse(profile.is_active)
        self.assertIsNone(profile.default_percentile)
        self.assertIsNone(profile.reviewed_at)
        self.assertEqual(profile.language, 'el')
        self.assertEqual(profile.model_name, similarity_model_name())
        self.assertEqual(profile.method, 'chunked-mean-v1-p120-m8')
        self.assertEqual(len(profile.mean), self.model.dim)
        self.assertEqual(len(profile.components), 1)
        self.assertEqual(len(profile.components[0]), self.model.dim)
        self.assertEqual([c['class'] for c in profile.clause_centroids], ['entry_into_force'])
        self.assertEqual(profile.clause_centroids[0]['members'], 25)
        self.assertEqual(profile.corpus_summary, {
            'source': 'opengov', 'date_range': ['2020-01-01', '2024-12-31'],
            'articles': 40, 'consultations': 28, 'ministries': 2,
        })
        self.assertEqual(set(profile.calibration['percentiles']),
                         {'50', '90', '95', '99', '99.9'})
        # JSON round-trip: everything stored is plain JSON
        json.dumps([profile.mean, profile.components, profile.standard_titles,
                    profile.clause_centroids, profile.calibration, profile.corpus_summary])

    def test_records_input_form_seed_and_version(self):
        self._run(body_only=True)
        profile = SimilarityProfile.objects.get()
        self.assertEqual(profile.input_form, SimilarityProfile.INPUT_BODY)
        self.assertEqual(profile.calibration['seed'], 20261119)
        self.assertEqual(profile.title_key_version, 1)
        self._run(name='second', seed=7)
        second = SimilarityProfile.objects.get(name='second')
        self.assertEqual(second.input_form, SimilarityProfile.INPUT_TITLE_BODY)
        self.assertEqual(second.calibration['seed'], 7)

    def test_body_only_embeds_bodies(self):
        self._run(body_only=True)
        texts = [t for call in self.model.calls for t in call['texts']]
        self.assertTrue(texts)
        for t in texts:
            self.assertNotIn('Έναρξη', t)
            self.assertNotIn('Ρύθμιση θέματος', t)
        self.model.calls.clear()
        self._run(name='with-titles')
        texts = [t for call in self.model.calls for t in call['texts']]
        self.assertTrue(any('Έναρξη ισχύος' in t for t in texts))

    def test_batch_size_passed_to_encode(self):
        self._run(batch_size=5)
        self.assertTrue(self.model.calls)
        self.assertTrue(all(call['batch_size'] == 5 for call in self.model.calls))

    def test_dry_run_writes_nothing(self):
        before = self._counts()
        out = self._run(dry_run=True)
        self.assertEqual(self._counts(), before)
        self.assertIn('Dry run', out)
        self.assertIn('Calibration', out)
        self.assertIn('Evaluation', out)

    def test_refuses_existing_name(self):
        _profile('taken')
        with self.assertRaisesMessage(CommandError, 'taken'):
            self._run(name='taken')
        self.loader.assert_not_called()  # checked before the corpus or the model
        self.assertEqual(SimilarityProfile.objects.count(), 1)

    def test_replace_only_inactive(self):
        old = _profile('inactive-one')
        self._run(name='inactive-one', replace=True)
        new = SimilarityProfile.objects.get(name='inactive-one')
        self.assertNotEqual(new.pk, old.pk)
        self.assertEqual(new.input_form, SimilarityProfile.INPUT_TITLE_BODY)
        self.assertEqual(SimilarityProfile.objects.count(), 1)

        active = _profile('active-one', is_active=True)
        with self.assertRaisesMessage(CommandError, 'active'):
            self._run(name='active-one', replace=True)
        self.assertTrue(SimilarityProfile.objects.get(pk=active.pk).is_active)
        self.assertEqual(SimilarityProfile.objects.count(), 2)

    def test_unusable_titles_never_learned(self):
        untitled = [{'consultation_id': f'u{i}', 'ministry': 'minfin', 'title': 'Άρθρο 7',
                     'body': f'Κάθε άλλη διάταξη για θέμα {_WORDS[i % 15]} αριθμός {i}.'}
                    for i in range(30)]
        out = self._run(articles=_seed_articles() + _ordinary_articles() + untitled)
        profile = SimilarityProfile.objects.get()
        titles = [e['title'] for e in profile.standard_titles]
        self.assertIn('εναρξη ισχυος', titles)
        self.assertNotIn(None, titles)
        for t in titles:
            self.assertNotIn('αρθρο', t)
        self.assertNotIn(None, [e['class'] for e in profile.standard_titles])
        self.assertNotIn('Άρθρο 7', out)

    def test_untitled_flags_printed_as_a_number(self):
        untitled = [{'consultation_id': f'u{i}', 'ministry': None, 'title': 'Άρθρο 7',
                     'body': f'Κάθε άλλη διάταξη για θέμα {_WORDS[i % 15]} αριθμός {i}.'}
                    for i in range(5)]
        out = self._run(articles=_seed_articles() + _ordinary_articles() + untitled)
        row = re.search(r'^\s*entry_into_force\s+(\d+)\s+(-?[\d.]+)\s+([\d.]+)\s+(\d+)\s+(\S+)\s*$',
                        out, re.MULTILINE)
        self.assertIsNotNone(row, out)
        self.assertEqual(row.group(1), '25')
        self.assertRegex(row.group(5), r'^\d+$')
        stored = SimilarityProfile.objects.get().clause_centroids[0]['untitled_flags']
        self.assertIsInstance(stored, int)
        self.assertEqual(int(row.group(5)), stored)

    def test_exclude_file_applied_and_reported(self):
        path = os.path.join(self.tmpdir.name, 'exclude.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('# reviewer list\n\nΙσχύς\nκάτι που δεν υπάρχει\n')
        out = self._run(exclude_titles=path)
        profile = SimilarityProfile.objects.get()
        titles = [e['title'] for e in profile.standard_titles]
        self.assertNotIn('ισχυς', titles)
        self.assertIn('εναρξη ισχυος', titles)
        self.assertEqual(profile.excluded_titles, ['ισχυς'])
        self.assertIn('Excluded seed titles', out)
        self.assertRegex(out, r'Excluded seed titles.*\n\s+ισχυς')
        self.assertNotIn('# reviewer list', out)

    def test_missing_exclude_file_is_command_error(self):
        with self.assertRaises(CommandError):
            self._run(exclude_titles=os.path.join(self.tmpdir.name, 'nope.txt'))
        self.assertFalse(SimilarityProfile.objects.exists())

    def test_report_has_no_ids_or_bodies(self):
        articles = _seed_articles() + _ordinary_articles()
        articles[-1] = dict(articles[-1], body=f'{articles[-1]["body"]} {BODY_MARKER}',
                            consultation_id=CONSULTATION_MARKER)
        out = self._run(articles=articles)
        self.assertNotIn(BODY_MARKER, out)
        self.assertNotIn(CONSULTATION_MARKER, out)
        self.assertNotIn('Ρύθμιση θέματος', out)  # raw titles of individual articles
        self.assertNotIn('ρυθμιση θεματος', out)  # nor their normalised form (not standard)
        self.assertNotIn('minfin', out)
        for part in ('εναρξη ισχυος', 'entry_into_force', 'Calibration', 'Evaluation',
                     'chunked-mean-v1-p120-m8', 'title+body'):
            self.assertIn(part, out)

    def test_device_passed_to_loader(self):
        self._run(device='cuda')
        self.loader.assert_called_once_with(similarity_model_name(), 'cuda')

    def test_model_load_failure_is_command_error(self):
        for exc in (OSError('no such model'), RuntimeError('CUDA unavailable')):
            with self.subTest(exc=type(exc).__name__):
                self.loader.side_effect = exc
                with self.assertRaises(CommandError) as cm:
                    self._run(device='cuda')
                message = str(cm.exception)
                self.assertIn(similarity_model_name(), message)
                self.assertIn('cuda', message)
                self.assertIn(str(exc), message)
                self.assertIs(cm.exception.__cause__, exc)
                self.assertFalse(SimilarityProfile.objects.exists())

    def test_device_defaults_to_cpu(self):
        self._run()
        self.loader.assert_called_once_with(similarity_model_name(), 'cpu')

    def test_empty_body_skipped_not_fatal(self):
        articles = _seed_articles() + _ordinary_articles()
        articles.append({'consultation_id': 'o1', 'ministry': None,
                         'title': 'Ρύθμιση κενή', 'body': ''})
        out = self._run(articles=articles, body_only=True)
        self.assertRegex(out, r'[Ss]kipped[^\n]*: 1\b')
        profile = SimilarityProfile.objects.get()
        self.assertEqual(profile.corpus_summary['articles'], 40)

    def test_empty_body_skipped_in_title_body_mode(self):
        articles = _seed_articles() + _ordinary_articles()
        articles.append({'consultation_id': 'o1', 'ministry': None,
                         'title': 'ΜοναδικόςΤίτλοςΚενού', 'body': '   '})
        out = self._run(articles=articles)
        self.assertRegex(out, r'[Ss]kipped[^\n]*: 1\b')
        texts = [t for call in self.model.calls for t in call['texts']]
        self.assertFalse(any('ΜοναδικόςΤίτλοςΚενού' in t for t in texts))
        self.assertEqual(SimilarityProfile.objects.get().corpus_summary['articles'], 40)

    def test_too_small_corpus_is_command_error(self):
        with self.assertRaisesMessage(CommandError, 'corpus too small'):
            self._run(articles=_seed_articles())
        self.assertFalse(SimilarityProfile.objects.exists())

    def test_no_embeddable_text_is_command_error(self):
        articles = [dict(a, body='') for a in _seed_articles()]
        with self.assertRaisesMessage(CommandError, 'corpus too small'):
            self._run(articles=articles, body_only=True)
        self.assertEqual(self.model.calls, [])
        self.assertFalse(SimilarityProfile.objects.exists())

    def test_unknown_language_is_command_error(self):
        path = self._write_corpus(_seed_articles())
        with self.assertRaises(CommandError):
            call_command('build_similarity_profile', input=path, language='xx',
                         name='n', stdout=StringIO())
        self.loader.assert_not_called()

    def test_bad_header_is_command_error(self):
        path = os.path.join(self.tmpdir.name, 'bad.jsonl')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('{"consultation_id": 1, "title": "x", "body": "y"}\n')
        with self.assertRaises(CommandError):
            call_command('build_similarity_profile', input=path, language='el',
                         name='n', stdout=StringIO())
        self.assertFalse(SimilarityProfile.objects.exists())

    @override_settings(SIMILARITY_PIECE_TOKENS=127)
    def test_settings_error_is_command_error(self):
        with self.assertRaises(CommandError):
            self._run()
        self.assertFalse(SimilarityProfile.objects.exists())

    def test_too_many_components_is_command_error(self):
        with self.assertRaises(CommandError):
            self._run(components=self.model.dim + 1)
        self.assertFalse(SimilarityProfile.objects.exists())

    def test_min_consultations_below_floor_is_command_error(self):
        for value in (1, 4):
            with self.assertRaisesMessage(CommandError, '--min-consultations'):
                self._run(min_consultations=value)
        path = self._write_corpus(_seed_articles())
        with self.assertRaises(CommandError):
            call_command('build_similarity_profile', '--input', path, '--language', 'el',
                         '--name', 'n', '--min-consultations', '4', stdout=StringIO())
        self.loader.assert_not_called()
        self.assertFalse(SimilarityProfile.objects.exists())

    def test_min_consultations_at_floor_allowed(self):
        self._run(min_consultations=5)
        self.assertEqual(SimilarityProfile.objects.count(), 1)

    def test_zero_components_allowed(self):
        self._run(components=0)
        self.assertEqual(SimilarityProfile.objects.get().components, [])
