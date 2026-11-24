import json
import os
import tempfile
from datetime import datetime, timezone
from io import StringIO

from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import IntegrityError, transaction
from django.test import TestCase

from topic_extraction.models import ArticleSimilarity, SimilarityProfile
from topic_extraction.similarity_profile import (
    ProfileActivationError, activate_profile, deactivate_profile, get_active_profile,
)

CAL = {'seed': 1, 'sample_size': 10,
       'percentiles': {'50': 0.1, '90': 0.3, '95': 0.4, '99': 0.5, '99.9': 0.6}}


def make(name, **over):
    data = dict(
        name=name, language='el', model_name='m', method='meth', input_form='body',
        mean=[0.1, 0.2], components=[[1.0, 0.0]],
        standard_titles=[{'title': 'x', 'class': 'c', 'consultations': 7}],
        title_key_version=1, excluded_titles=['y'],
        clause_centroids=[{'class': 'c', 'vector': [0.5, 0.5], 'threshold': 0.9,
                           'members': 12, 'recall': 0.8, 'false_flags': 2,
                           'untitled_flags': 1}],
        calibration=CAL, default_percentile=None, corpus_summary={'articles': 5},
        is_active=False)
    data.update(over)
    return SimilarityProfile.objects.create(**data)


class ActivateTest(TestCase):
    def test_swaps_and_sets_reviewed_at(self):
        old = make('old', is_active=True)
        new = make('new')
        self.assertIsNone(new.reviewed_at)
        activate_profile('new')
        old.refresh_from_db()
        new.refresh_from_db()
        self.assertFalse(old.is_active)
        self.assertTrue(new.is_active)
        self.assertIsNotNone(new.reviewed_at)

    def test_sets_and_clears_default_percentile(self):
        make('p')
        p = activate_profile('p', default_percentile='95')
        self.assertEqual(p.default_percentile, '95')
        p = activate_profile('p', clear_default=True)
        self.assertIsNone(p.default_percentile)

    def test_rejects_unknown_percentile(self):
        make('p')
        with self.assertRaises(ProfileActivationError):
            activate_profile('p', default_percentile='98')
        with self.assertRaises(CommandError):
            call_command('activate_similarity_profile', 'p', '--default-percentile', '98',
                         stdout=StringIO())
        self.assertFalse(SimilarityProfile.objects.get(name='p').is_active)

    def test_null_percentiles_means_none_valid(self):
        make('p', calibration={'percentiles': None})
        with self.assertRaises(ProfileActivationError):
            activate_profile('p', default_percentile='95')

    def test_unknown_name(self):
        with self.assertRaises(CommandError):
            call_command('activate_similarity_profile', 'nope', stdout=StringIO())

    def test_refuses_when_outgoing_has_default(self):
        old = make('old', is_active=True, default_percentile='99')
        make('new')
        with self.assertRaises(ProfileActivationError) as ctx:
            activate_profile('new')
        self.assertIn('99', str(ctx.exception))
        with self.assertRaises(CommandError):
            call_command('activate_similarity_profile', 'new', stdout=StringIO())
        old.refresh_from_db()
        self.assertTrue(old.is_active)

    def test_restating_default_allows_swap(self):
        make('old', is_active=True, default_percentile='99')
        make('new')
        p = activate_profile('new', default_percentile='95')
        self.assertTrue(p.is_active)
        self.assertEqual(p.default_percentile, '95')
        self.assertFalse(SimilarityProfile.objects.get(name='old').is_active)

    def test_on_active_profile_only_changes_default(self):
        p = make('p', is_active=True, default_percentile='99')
        p = activate_profile('p', default_percentile='90')
        self.assertEqual(p.default_percentile, '90')
        self.assertTrue(p.is_active)
        self.assertIsNone(p.reviewed_at)
        p = activate_profile('p')
        self.assertEqual(p.default_percentile, '90')

    def test_flags_mutually_exclusive(self):
        make('p')
        with self.assertRaises(ProfileActivationError):
            activate_profile('p', default_percentile='95', clear_default=True)
        with self.assertRaises(CommandError):
            call_command('activate_similarity_profile', 'p', '--default-percentile', '95',
                         '--clear-default-percentile', stdout=StringIO())

    def test_database_refuses_second_active(self):
        make('a', is_active=True)
        b = make('b')
        with self.assertRaises(IntegrityError), transaction.atomic():
            SimilarityProfile.objects.filter(pk=b.pk).update(is_active=True)


class DeactivateTest(TestCase):
    def _deactivate(self, name):
        out = StringIO()
        call_command('deactivate_similarity_profile', name, stdout=out)
        return out.getvalue()

    def test_deactivates_active_profile(self):
        reviewed = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
        make('p', is_active=True, default_percentile='95', reviewed_at=reviewed)
        self.assertIsNotNone(get_active_profile('el', 'm', 'meth'))
        text = self._deactivate('p')
        p = SimilarityProfile.objects.get(name='p')
        self.assertFalse(p.is_active)
        self.assertEqual(p.default_percentile, '95')
        self.assertEqual(p.reviewed_at, reviewed)
        self.assertIsNone(get_active_profile('el', 'm', 'meth'))
        self.assertIn('raw cosine', text)
        self.assertIn('no standard-clause filtering', text)
        self.assertIn('no threshold', text)

    def test_function_returns_profile(self):
        make('p', is_active=True)
        p = deactivate_profile('p')
        self.assertEqual(p.name, 'p')
        self.assertFalse(p.is_active)

    def test_noop_on_inactive(self):
        make('p', default_percentile='90')
        other = make('other', is_active=True)
        p = deactivate_profile('p')
        self.assertFalse(p.is_active)
        self.assertEqual(p.default_percentile, '90')
        self._deactivate('p')
        self.assertTrue(SimilarityProfile.objects.get(pk=other.pk).is_active)

    def test_unknown_name(self):
        with self.assertRaises(ProfileActivationError):
            deactivate_profile('nope')
        with self.assertRaises(CommandError):
            self._deactivate('nope')

    def test_reactivation_keeps_stored_default(self):
        make('p', is_active=True, default_percentile='99')
        self._deactivate('p')
        call_command('activate_similarity_profile', 'p', stdout=StringIO())
        p = SimilarityProfile.objects.get(name='p')
        self.assertTrue(p.is_active)
        self.assertEqual(p.default_percentile, '99')
        self.assertEqual(get_active_profile('el', 'm', 'meth').default_percentile, '99')


FIELDS = ['name', 'language', 'model_name', 'method', 'input_form', 'mean', 'components',
          'standard_titles', 'title_key_version', 'excluded_titles', 'clause_centroids',
          'calibration', 'default_percentile', 'corpus_summary', 'reviewed_at', 'created_at']


class ActivateRowCountTest(TestCase):
    def _row(self, article_id, **over):
        data = dict(platform='p', article_id=article_id, language='el', vector=[0.1],
                    model_name='m', method='meth')
        data.update(over)
        return ArticleSimilarity.objects.create(**data)

    def test_prints_count_of_matching_rows(self):
        make('p')
        self._row('1')
        self._row('2')
        self._row('3', model_name='other')
        out = StringIO()
        call_command('activate_similarity_profile', 'p', stdout=out)
        text = out.getvalue()
        self.assertIn('2 stored similarity rows match', text)
        self.assertNotIn('WARNING', text)

    def test_warns_when_no_rows_match_and_still_succeeds(self):
        make('p')
        self._row('1', method='different')
        out = StringIO()
        call_command('activate_similarity_profile', 'p', stdout=out)
        text = out.getvalue()
        self.assertIn('WARNING', text)
        self.assertIn('Expected before the first bulk re-extract', text)
        self.assertIn('docker/pod/README.md', text)
        self.assertTrue(SimilarityProfile.objects.get(name='p').is_active)


class DumpLoadTest(TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, 'p.json')

    def dump(self, name):
        call_command('dump_similarity_profile', name, self.path, stdout=StringIO())

    def load(self, *args):
        call_command('load_similarity_profile', self.path, *args, stdout=StringIO())

    def test_round_trip(self):
        p = make('p', is_active=True, default_percentile='95',
                 reviewed_at=datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc),
                 corpus_summary={'articles': 5, 'note': 'Ελληνικά'})
        before = {f: getattr(p, f) for f in FIELDS}
        self.dump('p')
        with open(self.path, encoding='utf-8') as fh:
            raw = json.load(fh)
        self.assertEqual(raw['format'], 1)
        self.assertIn('Ελληνικά', open(self.path, encoding='utf-8').read())
        SimilarityProfile.objects.all().delete()
        self.load()
        q = SimilarityProfile.objects.get(name='p')
        self.assertEqual({f: getattr(q, f) for f in FIELDS}, before)
        self.assertEqual(q.standard_titles[0]['consultations'], 7)
        self.assertEqual(q.clause_centroids[0]['members'], 12)
        self.assertFalse(q.is_active)

    def test_dump_refuses_existing_file_and_unknown_name(self):
        make('p')
        self.dump('p')
        with self.assertRaises(CommandError):
            self.dump('p')
        with self.assertRaises(CommandError):
            call_command('dump_similarity_profile', 'zz',
                         os.path.join(self._tmp.name, 'q.json'), stdout=StringIO())

    def test_load_creates_inactive(self):
        make('p', is_active=True)
        self.dump('p')
        with open(self.path, encoding='utf-8') as fh:
            self.assertTrue(json.load(fh)['is_active'])
        SimilarityProfile.objects.all().delete()
        self.load()
        self.assertFalse(SimilarityProfile.objects.get(name='p').is_active)

    def test_load_validates_format_and_keys(self):
        make('p')
        self.dump('p')
        with open(self.path, encoding='utf-8') as fh:
            data = json.load(fh)
        SimilarityProfile.objects.all().delete()
        bad = dict(data, format=2)
        with open(self.path, 'w', encoding='utf-8') as fh:
            json.dump(bad, fh)
        with self.assertRaises(CommandError):
            self.load()
        del data['calibration']
        with open(self.path, 'w', encoding='utf-8') as fh:
            json.dump(data, fh)
        with self.assertRaises(CommandError) as ctx:
            self.load()
        self.assertIn('calibration', str(ctx.exception))
        self.assertEqual(SimilarityProfile.objects.count(), 0)

    def test_load_activate_keeps_file_default(self):
        make('p', default_percentile='90')
        self.dump('p')
        SimilarityProfile.objects.all().delete()
        self.load('--activate')
        q = SimilarityProfile.objects.get(name='p')
        self.assertTrue(q.is_active)
        self.assertEqual(q.default_percentile, '90')

    def test_load_activate_bad_default_leaves_nothing(self):
        make('p', default_percentile='90')
        self.dump('p')
        with open(self.path, encoding='utf-8') as fh:
            data = json.load(fh)
        data['default_percentile'] = '98'
        with open(self.path, 'w', encoding='utf-8') as fh:
            json.dump(data, fh)
        SimilarityProfile.objects.all().delete()
        with self.assertRaises(CommandError):
            self.load('--activate')
        self.assertEqual(SimilarityProfile.objects.count(), 0)

    def _dumped(self, **over):
        """Dump a fresh profile 'p', delete it, and rewrite the file with `over` applied."""
        make('p')
        if os.path.exists(self.path):
            os.remove(self.path)
        self.dump('p')
        SimilarityProfile.objects.filter(name='p').delete()
        with open(self.path, encoding='utf-8') as fh:
            data = json.load(fh)
        data.update(over)
        with open(self.path, 'w', encoding='utf-8') as fh:
            json.dump(data, fh)

    def test_load_rejects_bad_percentile_keys(self):
        for percentiles in ({'50': 0.1, '90': 0.3, '95': 0.4, '99': 0.5},
                            dict(CAL['percentiles'], **{'98': 0.45}),
                            {'50': 0.1, '90': 0.3, '95': 0.4, '99': 0.5, '99.90': 0.6}):
            self._dumped(calibration=dict(CAL, percentiles=percentiles))
            with self.assertRaises(CommandError) as ctx:
                self.load()
            self.assertIn('percentiles', str(ctx.exception))
            self.assertEqual(SimilarityProfile.objects.count(), 0)

    def test_load_rejects_non_finite_or_non_numeric_percentiles(self):
        for bad in ('0.5', None, True, float('inf'), float('nan')):
            percentiles = dict(CAL['percentiles'], **{'99': bad})
            self._dumped(calibration=dict(CAL, percentiles=percentiles))
            with self.assertRaises(CommandError) as ctx:
                self.load()
            self.assertIn("'99'", str(ctx.exception))
            self.assertEqual(SimilarityProfile.objects.count(), 0)

    def test_load_accepts_calibration_without_percentiles(self):
        self._dumped(calibration={'seed': 1})
        self.load()
        self.assertEqual(SimilarityProfile.objects.get(name='p').calibration, {'seed': 1})

    def test_load_rejects_default_not_a_percentile_key(self):
        self._dumped(default_percentile='98')
        with self.assertRaises(CommandError) as ctx:
            self.load()
        self.assertIn('default_percentile', str(ctx.exception))
        self.assertEqual(SimilarityProfile.objects.count(), 0)
        self._dumped(default_percentile='95', calibration={'seed': 1})
        with self.assertRaises(CommandError):
            self.load()
        self.assertEqual(SimilarityProfile.objects.count(), 0)

    def test_load_activate_refusal_says_what_to_do(self):
        self._dumped(default_percentile=None)
        make('live', is_active=True, default_percentile='99')
        with self.assertRaises(CommandError) as ctx:
            self.load('--activate')
        message = str(ctx.exception)
        self.assertIn('without --activate', message)
        self.assertIn('activate_similarity_profile p --default-percentile', message)
        self.assertIn('--clear-default-percentile', message)
        self.assertFalse(SimilarityProfile.objects.filter(name='p').exists())
        self.assertTrue(SimilarityProfile.objects.get(name='live').is_active)

    def test_load_refuses_existing_unless_replace_inactive(self):
        make('p', mean=[9.0, 9.0])
        self.dump('p')
        with self.assertRaises(CommandError):
            self.load()
        SimilarityProfile.objects.filter(name='p').update(mean=[5.0, 5.0])
        self.load('--replace')
        self.assertEqual(SimilarityProfile.objects.get(name='p').mean, [9.0, 9.0])
        SimilarityProfile.objects.filter(name='p').update(is_active=True)
        with self.assertRaises(CommandError):
            self.load('--replace')
        self.assertTrue(SimilarityProfile.objects.get(name='p').is_active)
