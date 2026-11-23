import os
import tempfile
from io import StringIO
from unittest.mock import MagicMock, patch

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import SimpleTestCase, TestCase

from topic_extraction.pod_guard import POD_MARKER, on_pod

BACKFILL = 'topic_extraction.management.commands.backfill_embeddings._get_ingestor'
INGEST_RUN = 'topic_extraction.management.commands.ingest.pipeline.run'
XLS_LOAD = 'topic_extraction.ingestors.xls.XLSIngestor.load'
SAMPLE = 'topic_extraction.management.commands.corpus_pass.sample_articles'


class OnPodTest(SimpleTestCase):
    def test_unset_is_off(self):
        with patch.dict(os.environ):
            os.environ.pop(POD_MARKER, None)
            self.assertFalse(on_pod())

    def test_values(self):
        for value, expected in [('1', True), ('yes', True), ('0', False), ('', False), (' 0 ', False)]:
            with patch.dict(os.environ, {POD_MARKER: value}):
                self.assertEqual(on_pod(), expected, value)


class _GuardCases:
    """Each case provides self.invoke(*extra_args) which runs the command with inner work mocked.

    Subclasses set self.inner (the mock that must not run when refused).
    """

    def _env(self, value):
        patcher = patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        if value is None:
            os.environ.pop(POD_MARKER, None)
        else:
            os.environ[POD_MARKER] = value

    def test_refuses_on_pod(self):
        self._env('1')
        self.inner.side_effect = AssertionError('inner work ran on the pod without --force')
        with self.assertRaises(CommandError) as ctx:
            self.invoke()
        self.assertIn('AI4D_TOOLKIT_POD', str(ctx.exception))
        self.assertIn('--force', str(ctx.exception))
        self.inner.assert_not_called()

    def test_runs_with_force(self):
        self._env('1')
        self.invoke('--force')
        self.inner.assert_called()

    def test_runs_off_pod(self):
        self._env(None)
        self.invoke()
        self.inner.assert_called()

    def test_marker_zero_is_off(self):
        self._env('0')
        self.invoke()
        self.inner.assert_called()


class IngestGuardTest(_GuardCases, TestCase):
    def setUp(self):
        p = patch(INGEST_RUN)
        self.inner = p.start()
        self.addCleanup(p.stop)
        conv = MagicMock(article_id='a1', platform='xls', article='t', comments=[])
        p2 = patch(XLS_LOAD, return_value=[conv])
        p2.start()
        self.addCleanup(p2.stop)

    def invoke(self, *extra):
        call_command('ingest', '--platform', 'xls', '--source', __file__, *extra,
                     stdout=StringIO(), stderr=StringIO())


class BackfillGuardTest(_GuardCases, TestCase):
    def setUp(self):
        self.ingestor = MagicMock()
        self.ingestor.iter_articles.return_value = iter([])
        p = patch(BACKFILL, return_value=self.ingestor)
        self.inner = p.start()
        self.addCleanup(p.stop)

    def invoke(self, *extra):
        self.ingestor.iter_articles.return_value = iter([])
        call_command('backfill_embeddings', '--source', 'opengov', *extra,
                     stdout=StringIO(), stderr=StringIO())


class CorpusPassGuardTest(_GuardCases, TestCase):
    def setUp(self):
        p = patch(SAMPLE, return_value=[])
        self.inner = p.start()
        self.addCleanup(p.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def invoke(self, *extra):
        call_command('corpus_pass', '--source', __file__, '--output-dir', self.tmp.name, *extra,
                     stdout=StringIO(), stderr=StringIO())


class RecomputeTopicsNotGuardedTest(TestCase):
    def test_recompute_topics_not_guarded(self):
        with patch.dict(os.environ, {POD_MARKER: '1'}):
            call_command('seed_taxonomy', stdout=StringIO())
            call_command('recompute_topics', stdout=StringIO(), stderr=StringIO())
