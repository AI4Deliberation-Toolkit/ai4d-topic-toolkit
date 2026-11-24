import json
import os
import tempfile
from datetime import datetime
from io import StringIO
from unittest.mock import patch

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase

from topic_extraction.tests.fakes import NoPodMarkerMixin
from topic_extraction.tests.test_ingestors import _build_opengov_parquet


class ExportSimilarityCorpusTest(NoPodMarkerMixin, TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.parquet = os.path.join(self.tmpdir.name, 'opengov.parquet')
        self.output = os.path.join(self.tmpdir.name, 'corpus.jsonl')
        _build_opengov_parquet(self.parquet, [
            {'consultation_id': 1, 'ministry_code': 'mof', 'start_date': datetime(2023, 3, 5),
             'url': 'https://example.org/1', 'start_minister_message': 'minister words',
             'articles': [
                 {'article_id': 10, 'title': 'Τίτλος', 'body_text': 'Κείμενο',
                  'url': 'https://example.org/a',
                  'comments': [{'comment_row_id': 1, 'content': 'secret comment', 'date': None}]},
                 {'article_id': 11, 'title': '', 'body_text': ''},
             ]},
            {'consultation_id': 2, 'ministry_code': 'mof', 'start_date': datetime(2024, 8, 9),
             'articles': [{'article_id': 20, 'title': 'T2', 'body_text': 'B2'}]},
            {'consultation_id': 3, 'ministry_code': None, 'start_date': datetime(2022, 1, 2),
             'articles': [{'article_id': 30, 'title': 'T3', 'body_text': ''}]},
            {'consultation_id': 4, 'ministry_code': 'zzz', 'start_date': datetime(2020, 1, 1),
             'articles': []},
        ])

    def _run(self):
        out = StringIO()
        call_command('export_similarity_corpus', source=self.parquet, output=self.output, stdout=out)
        return out.getvalue()

    def _lines(self):
        with open(self.output, encoding='utf-8') as f:
            return [json.loads(line) for line in f]

    def test_header_then_articles(self):
        self._run()
        lines = self._lines()
        self.assertEqual(lines[0], {
            'source': 'opengov', 'date_range': ['2022-01-02', '2024-08-09'],
            'consultations': 3, 'articles': 3, 'ministries': 1,
        })
        self.assertEqual(lines[1:], [
            {'consultation_id': 1, 'ministry': 'mof', 'title': 'Τίτλος', 'body': 'Κείμενο'},
            {'consultation_id': 2, 'ministry': 'mof', 'title': 'T2', 'body': 'B2'},
            {'consultation_id': 3, 'ministry': None, 'title': 'T3', 'body': ''},
        ])

    def test_article_lines_have_only_four_fields(self):
        self._run()
        with open(self.output, encoding='utf-8') as f:
            raw = f.read()
        for article in self._lines()[1:]:
            self.assertEqual(set(article), {'consultation_id', 'ministry', 'title', 'body'})
        for forbidden in ('secret comment', 'minister words', 'example.org', '2023-03-05'):
            self.assertNotIn(forbidden, raw)
        self.assertIn('Τίτλος', raw)  # ensure_ascii=False

    def test_prints_counts(self):
        text = self._run()
        self.assertIn('3 articles', text)
        self.assertIn('3 consultations', text)
        self.assertIn('1 ministries', text)
        self.assertNotIn('Τίτλος', text)

    def test_missing_output_argument_errors(self):
        with self.assertRaises(CommandError):
            call_command('export_similarity_corpus', source=self.parquet)

    @patch.dict(os.environ, {'AI4D_TOOLKIT_POD': '1'})
    def test_refuses_on_pod_without_force(self):
        with self.assertRaises(CommandError):
            self._run()
        self.assertFalse(os.path.exists(self.output))

    def _write_parquet(self, row, **kwargs):
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist([row]), self.parquet, **kwargs)

    def test_missing_ministry_is_command_error(self):
        self._write_parquet({'consultation_id': 1, 'start_date': datetime(2024, 1, 1),
                             'articles': [{'article_id': 1, 'title': 'T', 'body_text': 'B'}]})
        with self.assertRaises(CommandError) as ctx:
            self._run()
        self.assertIn('ministry.code', str(ctx.exception))
        self.assertFalse(os.path.exists(self.output))
        self.assertFalse(os.path.exists(self.output + '.tmp'))

    def test_missing_start_date_is_command_error(self):
        self._write_parquet({'consultation_id': 1, 'ministry': {'code': 'm'},
                             'articles': [{'article_id': 1, 'title': 'T', 'body_text': 'B'}]})
        with self.assertRaises(CommandError) as ctx:
            self._run()
        self.assertIn('start_date', str(ctx.exception))
        self.assertFalse(os.path.exists(self.output))

    def test_legacy_nested_layout_is_command_error(self):
        self._write_parquet({'consultation_id': 1, 'start_date': datetime(2024, 1, 1),
                             'ministry': {'code': 'm'},
                             'articles': [{'article_id': 1, 'title': 'T', 'body_text': 'B'}]},
                            use_compliant_nested_type=False)
        with self.assertRaises(CommandError) as ctx:
            self._run()
        self.assertIn('articles.list.element.title', str(ctx.exception))
        self.assertFalse(os.path.exists(self.output))

    def test_refuses_existing_output_and_leaves_it(self):
        with open(self.output, 'w', encoding='utf-8') as f:
            f.write('keep me\n')
        with self.assertRaises(CommandError) as ctx:
            self._run()
        self.assertIn('exists', str(ctx.exception))
        with open(self.output, encoding='utf-8') as f:
            self.assertEqual(f.read(), 'keep me\n')

    def test_refuses_existing_tmp_and_leaves_it(self):
        with open(self.output + '.tmp', 'w', encoding='utf-8') as f:
            f.write('keep me\n')
        with self.assertRaises(CommandError):
            self._run()
        self.assertFalse(os.path.exists(self.output))
        with open(self.output + '.tmp', encoding='utf-8') as f:
            self.assertEqual(f.read(), 'keep me\n')

    def test_failure_while_reading_removes_partial_output(self):
        from topic_extraction.ingestors.opengov import iter_corpus_articles as real

        def failing(*args, **kwargs):
            yield from real(*args, **kwargs)
            raise RuntimeError('read failed')

        with patch('topic_extraction.management.commands.export_similarity_corpus'
                   '.iter_corpus_articles', failing):
            with self.assertRaises(RuntimeError):
                self._run()
        self.assertFalse(os.path.exists(self.output))
        self.assertFalse(os.path.exists(self.output + '.tmp'))

    def test_failure_while_writing_header_removes_output_and_tmp(self):
        with patch('topic_extraction.management.commands.export_similarity_corpus.os.replace',
                   side_effect=OSError('disk full')):
            with self.assertRaises((OSError, CommandError)):
                self._run()
        self.assertFalse(os.path.exists(self.output))
        self.assertFalse(os.path.exists(self.output + '.tmp'))

    def test_missing_source_leaves_no_output(self):
        with self.assertRaises(CommandError):
            call_command('export_similarity_corpus', source=os.path.join(self.tmpdir.name, 'nope'),
                         output=self.output, stdout=StringIO())
        self.assertFalse(os.path.exists(self.output))
