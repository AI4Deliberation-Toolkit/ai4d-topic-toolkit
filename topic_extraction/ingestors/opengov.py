import os
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator

from topic_extraction.ingestors.base import BaseIngestor, Conversation


def iter_articles(source_path=None):
    """Module-level iteration helper used by backfill_embeddings.

    Yields one dict per article: {'platform', 'article_id', 'article', 'comments'}.
    Default source_path resolves to the production parquet location under
    settings.BASE_DIR (override-able via OPENGOV_PARQUET_PATH setting).
    """
    if source_path is None:
        from django.conf import settings
        default_path = os.path.join(
            getattr(settings, 'BASE_DIR', os.getcwd()),
            'resources', 'deliberations', 'opengov_deliberations_v2.parquet',
        )
        source_path = getattr(settings, 'OPENGOV_PARQUET_PATH', default_path)

    ingestor = OpengovIngestor()
    for c in ingestor.load(source_path):
        yield {
            'platform': c.platform,
            'article_id': c.article_id,
            'article': c.article,
            'comments': c.comments,
        }


@dataclass(frozen=True)
class CorpusArticle:
    consultation_id: int
    article_id: int
    ministry: str | None
    start_date: datetime | None
    title: str
    body: str


REQUIRED_COLUMNS = (
    'consultation_id',
    'articles.list.element.article_id', 'articles.list.element.title',
    'articles.list.element.body_text',
)
METADATA_COLUMNS = ('start_date', 'ministry.code')


def iter_corpus_articles(source: str, require_metadata: bool = True) -> Iterator[CorpusArticle]:
    """Yield every non-empty article with its consultation's ministry and start date.

    Reads only the needed nested columns, never the comments (which make the full
    `articles` column several GB). Title and body are stripped; articles with
    neither are skipped.

    The consultation id and the article columns are always required. The ministry
    code and start date are required only with `require_metadata` (the similarity
    corpus export needs them); without it, a missing one gives None.
    """
    if not os.path.exists(source):
        raise FileNotFoundError(f'Parquet source not found: {source!r}')

    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(source)
    # read(columns=...) silently drops paths it cannot find, which would yield
    # zero articles for a differently laid out file; fail loudly instead.
    present = {parquet_file.schema.column(i).path for i in range(len(parquet_file.schema))}
    required = list(REQUIRED_COLUMNS) + (list(METADATA_COLUMNS) if require_metadata else [])
    missing = [c for c in required if c not in present]
    if missing:
        raise ValueError(
            f'Parquet {source!r} lacks expected columns: {", ".join(missing)}'
        )
    optional = [c for c in METADATA_COLUMNS if c in present]
    columns = ['consultation_id'] + optional + list(REQUIRED_COLUMNS[1:])
    table = parquet_file.read(columns=columns)
    for row in table.to_pylist():
        ministry = (row.get('ministry') or {}).get('code')
        for article in row.get('articles') or []:
            title = (article.get('title') or '').strip()
            body = (article.get('body_text') or '').strip()
            if not title and not body:
                continue
            yield CorpusArticle(
                consultation_id=row['consultation_id'],
                article_id=article['article_id'],
                ministry=ministry,
                start_date=row.get('start_date'),
                title=title,
                body=body,
            )


class OpengovIngestor(BaseIngestor):
    """Ingestor for opengov.gr deliberation parquet files.

    Yields one Conversation per article. Comments and documents from the
    parquet schema are intentionally ignored; corpus passes that need
    comment-level signal should use a different ingestor or extend this one.

    The article_id key is "{consultation_id}:{article_id}" — stable across
    runs and unique within a parquet.
    """

    def __init__(self, platform: str = 'opengov'):
        self.platform = platform

    def load(self, source: str) -> list[Conversation]:
        conversations: list[Conversation] = []
        for art in iter_corpus_articles(source, require_metadata=False):
            # Anonymization hook: scrub title/body here before assembling
            # the Conversation when post_to_external services becomes
            # part of the corpus_pass flow. See topic_extraction/anonymization.py.
            article_text = f'{art.title}\n\n{art.body}'.strip() if art.title and art.body else (art.title or art.body)
            conversations.append(Conversation(
                article_id=f'{art.consultation_id}:{art.article_id}',
                platform=self.platform,
                article=article_text,
                comments=[],
            ))
        return conversations
