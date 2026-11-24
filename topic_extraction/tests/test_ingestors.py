import os
import tempfile
from datetime import datetime
from django.test import TestCase
from topic_extraction.ingestors.base import BaseIngestor, Conversation


class ConversationTest(TestCase):
    def test_conversation_fields(self):
        c = Conversation(
            article_id='art-1',
            platform='xls',
            article='Article text',
            comments=['comment 1', 'comment 2'],
        )
        self.assertEqual(c.article_id, 'art-1')
        self.assertEqual(c.platform, 'xls')
        self.assertEqual(len(c.comments), 2)

    def test_conversation_defaults_empty_comments(self):
        c = Conversation(article_id='art-1', platform='xls', article='text')
        self.assertEqual(c.comments, [])

    def test_base_ingestor_is_abstract(self):
        with self.assertRaises(TypeError):
            BaseIngestor()


# Path to the sample file checked into resources/ (unversioned, available locally)
SAMPLE_XLS = os.path.join(
    os.path.dirname(__file__), '..', '..', '..', 'resources', 'xls_comments_4.xls'
)


class XLSIngestorTest(TestCase):
    def test_loads_conversations_from_xls_file(self):
        if not os.path.exists(SAMPLE_XLS):
            self.skipTest('Sample XLS file not available')
        from topic_extraction.ingestors.xls import XLSIngestor
        ingestor = XLSIngestor(platform='xls')
        conversations = ingestor.load(SAMPLE_XLS)
        self.assertGreater(len(conversations), 0)
        first = conversations[0]
        self.assertEqual(first.platform, 'xls')
        self.assertIsInstance(first.article_id, str)
        self.assertIsInstance(first.article, str)
        self.assertIsInstance(first.comments, list)
        self.assertGreater(len(first.comments), 0)

    def test_groups_comments_by_article(self):
        if not os.path.exists(SAMPLE_XLS):
            self.skipTest('Sample XLS file not available')
        from topic_extraction.ingestors.xls import XLSIngestor
        ingestor = XLSIngestor(platform='xls')
        conversations = ingestor.load(SAMPLE_XLS)
        # Each conversation should be a distinct article
        article_ids = [c.article_id for c in conversations]
        self.assertEqual(len(article_ids), len(set(article_ids)))

    def test_skips_empty_rows(self):
        if not os.path.exists(SAMPLE_XLS):
            self.skipTest('Sample XLS file not available')
        from topic_extraction.ingestors.xls import XLSIngestor
        ingestor = XLSIngestor(platform='xls')
        conversations = ingestor.load(SAMPLE_XLS)
        for conv in conversations:
            self.assertTrue(conv.article_id.strip())
            for comment in conv.comments:
                self.assertTrue(comment.strip())


def _build_opengov_parquet(path, consultations):
    """Write a parquet file mirroring the opengov_deliberations_v2 schema.

    consultations is a list of dicts with keys: consultation_id, articles,
    and optionally start_date (default 2024-01-01) and ministry_code
    (default 'min'; None gives a null code, 'no_ministry': True a null struct).
    Each article dict has: article_id, title, body_text, optional comments.
    Other schema fields are filled with defaults to keep tests focused.
    """
    from datetime import datetime
    import pyarrow as pa
    import pyarrow.parquet as pq

    comment_type = pa.struct([
        ('comment_row_id', pa.int64()), ('content', pa.string()), ('date', pa.timestamp('us')),
    ])
    article_type = pa.struct([
        ('article_id', pa.int64()), ('title', pa.string()), ('url', pa.string()),
        ('body_text', pa.string()), ('comments', pa.list_(comment_type)),
    ])
    ministry_type = pa.struct([
        ('ministry_id', pa.int64()), ('code', pa.string()),
        ('name', pa.string()), ('url', pa.string()),
    ])
    schema = pa.schema([
        ('consultation_id', pa.int64()), ('post_id', pa.string()), ('url', pa.string()),
        ('title', pa.string()), ('start_minister_message', pa.string()),
        ('end_minister_message', pa.string()), ('start_date', pa.timestamp('us')),
        ('ministry', ministry_type), ('articles', pa.list_(article_type)),
    ])

    rows = []
    for c in consultations:
        rows.append({
            'consultation_id': c['consultation_id'],
            'post_id': c.get('post_id', str(c['consultation_id'])),
            'url': c.get('url', ''),
            'title': c.get('title', ''),
            'start_minister_message': c.get('start_minister_message', ''),
            'end_minister_message': c.get('end_minister_message', ''),
            'start_date': c.get('start_date', datetime(2024, 1, 1)),
            'ministry': None if c.get('no_ministry') else {
                'ministry_id': c.get('ministry_id', 1),
                'code': c.get('ministry_code', 'min'),
                'name': c.get('ministry_name', ''),
                'url': c.get('ministry_url', ''),
            },
            'articles': [
                {
                    'article_id': a['article_id'],
                    'title': a.get('title', ''),
                    'url': a.get('url', ''),
                    'body_text': a.get('body_text', ''),
                    'comments': [
                        {'comment_row_id': cm.get('comment_row_id'), 'content': cm.get('content'),
                         'date': cm.get('date')}
                        for cm in a.get('comments', [])
                    ],
                }
                for a in c['articles']
            ],
        })
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path)


class OpengovIngestorTest(TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.parquet_path = os.path.join(self.tmpdir.name, 'opengov.parquet')

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_loads_one_conversation_per_article(self):
        _build_opengov_parquet(self.parquet_path, [
            {'consultation_id': 1, 'articles': [
                {'article_id': 10, 'title': 'A1', 'body_text': 'body1'},
                {'article_id': 11, 'title': 'A2', 'body_text': 'body2'},
            ]},
            {'consultation_id': 2, 'articles': [
                {'article_id': 20, 'title': 'B1', 'body_text': 'body3'},
            ]},
        ])
        from topic_extraction.ingestors.opengov import OpengovIngestor
        ingestor = OpengovIngestor(platform='opengov')
        conversations = ingestor.load(self.parquet_path)
        self.assertEqual(len(conversations), 3)

    def test_article_id_combines_consultation_and_article(self):
        _build_opengov_parquet(self.parquet_path, [
            {'consultation_id': 42, 'articles': [
                {'article_id': 99, 'title': 'T', 'body_text': 'B'},
            ]},
        ])
        from topic_extraction.ingestors.opengov import OpengovIngestor
        ingestor = OpengovIngestor(platform='opengov')
        conversations = ingestor.load(self.parquet_path)
        self.assertEqual(conversations[0].article_id, '42:99')

    def test_article_text_concatenates_title_and_body(self):
        _build_opengov_parquet(self.parquet_path, [
            {'consultation_id': 1, 'articles': [
                {'article_id': 10, 'title': 'Άρθρο 1', 'body_text': 'Το κείμενο'},
            ]},
        ])
        from topic_extraction.ingestors.opengov import OpengovIngestor
        ingestor = OpengovIngestor(platform='opengov')
        conversations = ingestor.load(self.parquet_path)
        self.assertIn('Άρθρο 1', conversations[0].article)
        self.assertIn('Το κείμενο', conversations[0].article)

    def test_comments_are_empty(self):
        _build_opengov_parquet(self.parquet_path, [
            {'consultation_id': 1, 'articles': [
                {'article_id': 10, 'title': 'T', 'body_text': 'B', 'comments': [
                    {'comment_row_id': 1, 'content': 'ignored', 'date': None},
                ]},
            ]},
        ])
        from topic_extraction.ingestors.opengov import OpengovIngestor
        ingestor = OpengovIngestor(platform='opengov')
        conversations = ingestor.load(self.parquet_path)
        self.assertEqual(conversations[0].comments, [])

    def test_platform_tag_propagates(self):
        _build_opengov_parquet(self.parquet_path, [
            {'consultation_id': 1, 'articles': [
                {'article_id': 10, 'title': 'T', 'body_text': 'B'},
            ]},
        ])
        from topic_extraction.ingestors.opengov import OpengovIngestor
        ingestor = OpengovIngestor(platform='opengov')
        conversations = ingestor.load(self.parquet_path)
        self.assertEqual(conversations[0].platform, 'opengov')

    def test_skips_articles_with_empty_title_and_body(self):
        _build_opengov_parquet(self.parquet_path, [
            {'consultation_id': 1, 'articles': [
                {'article_id': 10, 'title': '', 'body_text': ''},
                {'article_id': 11, 'title': 'real', 'body_text': 'body'},
                {'article_id': 12, 'title': '   ', 'body_text': '\n\t'},
            ]},
        ])
        from topic_extraction.ingestors.opengov import OpengovIngestor
        ingestor = OpengovIngestor(platform='opengov')
        conversations = ingestor.load(self.parquet_path)
        self.assertEqual(len(conversations), 1)
        self.assertEqual(conversations[0].article_id, '1:11')

    def test_missing_source_raises(self):
        from topic_extraction.ingestors.opengov import OpengovIngestor
        ingestor = OpengovIngestor(platform='opengov')
        with self.assertRaises(FileNotFoundError):
            ingestor.load(os.path.join(self.tmpdir.name, 'nonexistent.parquet'))

    def _golden_fixture(self):
        _build_opengov_parquet(self.parquet_path, [
            {'consultation_id': 1, 'articles': [
                {'article_id': 10, 'title': ' T ', 'body_text': ' B\n'},
                {'article_id': 11, 'title': 'T', 'body_text': ''},
                {'article_id': 12, 'title': '', 'body_text': 'only body'},
                {'article_id': 13, 'title': '  ', 'body_text': '\t'},
            ]},
            {'consultation_id': 2, 'ministry_code': None, 'articles': [
                {'article_id': 20, 'title': 'Άρθρο', 'body_text': 'κείμενο', 'comments': [
                    {'comment_row_id': 1, 'content': 'ignored', 'date': None},
                ]},
            ]},
            {'consultation_id': 3, 'articles': []},
        ])

    def test_load_output_is_unchanged(self):
        from topic_extraction.ingestors.opengov import OpengovIngestor
        self._golden_fixture()
        self.assertEqual(OpengovIngestor().load(self.parquet_path), [
            Conversation('1:10', 'opengov', 'T\n\nB', []),
            Conversation('1:11', 'opengov', 'T', []),
            Conversation('1:12', 'opengov', 'only body', []),
            Conversation('2:20', 'opengov', 'Άρθρο\n\nκείμενο', []),
        ])

    def test_iter_articles_output_is_unchanged(self):
        from topic_extraction.ingestors.opengov import iter_articles
        self._golden_fixture()
        self.assertEqual(list(iter_articles(self.parquet_path)), [
            {'platform': 'opengov', 'article_id': '1:10', 'article': 'T\n\nB', 'comments': []},
            {'platform': 'opengov', 'article_id': '1:11', 'article': 'T', 'comments': []},
            {'platform': 'opengov', 'article_id': '1:12', 'article': 'only body', 'comments': []},
            {'platform': 'opengov', 'article_id': '2:20', 'article': 'Άρθρο\n\nκείμενο', 'comments': []},
        ])


class IterCorpusArticlesTest(TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.parquet_path = os.path.join(self.tmpdir.name, 'opengov.parquet')

    def test_title_body_ministry_date_separate(self):
        from datetime import datetime
        from topic_extraction.ingestors.opengov import CorpusArticle, iter_corpus_articles
        _build_opengov_parquet(self.parquet_path, [
            {'consultation_id': 5, 'ministry_code': 'mof', 'start_date': datetime(2023, 5, 17),
             'articles': [{'article_id': 1, 'title': ' T ', 'body_text': ' B ',
                           'comments': [{'comment_row_id': 1, 'content': 'c', 'date': None}]},
                          {'article_id': 2, 'title': ' ', 'body_text': ''}]},
        ])
        self.assertEqual(list(iter_corpus_articles(self.parquet_path)), [
            CorpusArticle(5, 1, 'mof', datetime(2023, 5, 17), 'T', 'B'),
        ])

    def test_null_ministry(self):
        from topic_extraction.ingestors.opengov import iter_corpus_articles
        _build_opengov_parquet(self.parquet_path, [
            {'consultation_id': 5, 'ministry_code': None,
             'articles': [{'article_id': 1, 'title': 'T', 'body_text': 'B'}]},
            {'consultation_id': 6, 'no_ministry': True,
             'articles': [{'article_id': 2, 'title': 'T', 'body_text': 'B'}]},
        ])
        self.assertEqual([a.ministry for a in iter_corpus_articles(self.parquet_path)], [None, None])

    def test_legacy_nested_layout_raises_naming_missing_paths(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from topic_extraction.ingestors.opengov import iter_corpus_articles
        table = pa.Table.from_pylist([{
            'consultation_id': 1,
            'start_date': datetime(2024, 1, 1),
            'ministry': {'code': 'm'},
            'articles': [{'article_id': 1, 'title': 'T', 'body_text': 'B'}],
        }])
        pq.write_table(table, self.parquet_path, use_compliant_nested_type=False)
        with self.assertRaises(ValueError) as ctx:
            list(iter_corpus_articles(self.parquet_path))
        self.assertIn('articles.list.element.title', str(ctx.exception))
        self.assertIn('articles.list.element.body_text', str(ctx.exception))

    def test_legacy_nested_layout_fails_load_and_iter_articles(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from topic_extraction.ingestors.opengov import OpengovIngestor, iter_articles
        table = pa.Table.from_pylist([{
            'consultation_id': 1,
            'articles': [{'article_id': 1, 'title': 'T', 'body_text': 'B'}],
        }])
        pq.write_table(table, self.parquet_path, use_compliant_nested_type=False)
        with self.assertRaises(ValueError) as ctx:
            OpengovIngestor().load(self.parquet_path)
        self.assertIn('articles.list.element.title', str(ctx.exception))
        self.assertNotIn('ministry.code', str(ctx.exception))
        self.assertNotIn('start_date', str(ctx.exception))
        with self.assertRaises(ValueError):
            list(iter_articles(self.parquet_path))

    def _write_without(self, *drop):
        import pyarrow as pa
        import pyarrow.parquet as pq
        row = {
            'consultation_id': 1,
            'start_date': datetime(2024, 1, 1),
            'ministry': {'code': 'm'},
            'articles': [{'article_id': 1, 'title': 'T', 'body_text': 'B'}],
        }
        for key in drop:
            del row[key]
        pq.write_table(pa.Table.from_pylist([row]), self.parquet_path)

    def test_missing_ministry_load_succeeds_metadata_reader_fails(self):
        from topic_extraction.ingestors.opengov import (
            CorpusArticle, OpengovIngestor, iter_articles, iter_corpus_articles,
        )
        self._write_without('ministry')
        self.assertEqual(OpengovIngestor().load(self.parquet_path),
                         [Conversation('1:1', 'opengov', 'T\n\nB', [])])
        self.assertEqual(len(list(iter_articles(self.parquet_path))), 1)
        self.assertEqual(
            list(iter_corpus_articles(self.parquet_path, require_metadata=False)),
            [CorpusArticle(1, 1, None, datetime(2024, 1, 1), 'T', 'B')])
        with self.assertRaises(ValueError) as ctx:
            list(iter_corpus_articles(self.parquet_path))
        self.assertIn('ministry.code', str(ctx.exception))

    def test_missing_start_date_load_succeeds_metadata_reader_fails(self):
        from topic_extraction.ingestors.opengov import (
            CorpusArticle, OpengovIngestor, iter_corpus_articles,
        )
        self._write_without('start_date')
        self.assertEqual(OpengovIngestor().load(self.parquet_path),
                         [Conversation('1:1', 'opengov', 'T\n\nB', [])])
        self.assertEqual(
            list(iter_corpus_articles(self.parquet_path, require_metadata=False)),
            [CorpusArticle(1, 1, 'm', None, 'T', 'B')])
        with self.assertRaises(ValueError) as ctx:
            list(iter_corpus_articles(self.parquet_path, require_metadata=True))
        self.assertIn('start_date', str(ctx.exception))

    def test_missing_consultation_id_always_fails(self):
        from topic_extraction.ingestors.opengov import OpengovIngestor
        self._write_without('consultation_id')
        with self.assertRaises(ValueError) as ctx:
            OpengovIngestor().load(self.parquet_path)
        self.assertIn('consultation_id', str(ctx.exception))
