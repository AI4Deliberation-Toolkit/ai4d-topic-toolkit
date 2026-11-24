import json
import os

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from topic_extraction.ingestors.opengov import iter_corpus_articles
from topic_extraction.pod_guard import add_force_argument, refuse_on_pod


class Command(BaseCommand):
    help = (
        'Export a comment-free JSONL of opengov articles (consultation_id, ministry, title, body) '
        'for the one-off similarity profile build on the pod. '
        'Example: python manage.py export_similarity_corpus --output corpus.jsonl'
    )

    def add_arguments(self, parser):
        add_force_argument(parser)
        parser.add_argument('--source', default=None,
                            help='Opengov parquet (default: settings.OPENGOV_PARQUET_PATH)')
        parser.add_argument('--output', required=True,
                            help='JSONL file to write (must not exist; never overwritten)')

    def handle(self, *args, **options):
        refuse_on_pod(options, 'a corpus export file')
        source = options['source'] or settings.OPENGOV_PARQUET_PATH
        output = options['output']

        if not os.path.exists(source):
            raise CommandError(f'Source file not found: {source!r}')
        tmp = output + '.tmp'
        for path in (output, tmp):
            if os.path.lexists(path):
                raise CommandError(f'{path!r} already exists; not overwritten. '
                                   'Move it away or choose another --output.')
        try:
            out_file = open(output, 'x', encoding='utf-8')
        except FileExistsError:
            raise CommandError(f'{output!r} already exists; not overwritten.')
        except OSError as e:
            raise CommandError(f'cannot create {output!r}: {e}')

        consultations, ministries = set(), set()
        dates = []
        count = 0
        try:
            with out_file as f:
                f.write('\n')  # placeholder for the header, rewritten below
                for art in iter_corpus_articles(source, require_metadata=True):
                    f.write(json.dumps({
                        'consultation_id': art.consultation_id,
                        'ministry': art.ministry,
                        'title': art.title,
                        'body': art.body,
                    }, ensure_ascii=False) + '\n')
                    count += 1
                    if art.consultation_id not in consultations and art.start_date is not None:
                        dates.append(art.start_date)
                    consultations.add(art.consultation_id)
                    if art.ministry is not None:
                        ministries.add(art.ministry)
            header = json.dumps({
                'source': 'opengov',
                'date_range': [min(dates).date().isoformat(), max(dates).date().isoformat()]
                if dates else [None, None],
                'consultations': len(consultations),
                'articles': count,
                'ministries': len(ministries),
            }, ensure_ascii=False)
            self._write_with_header(output, tmp, header)
        except ValueError as e:
            self._remove(output, tmp)
            raise CommandError(str(e))
        except BaseException:
            self._remove(output, tmp)
            raise

        self.stdout.write(self.style.SUCCESS(
            f'Exported {count} articles from {len(consultations)} consultations '
            f'and {len(ministries)} ministries.'
        ))

    @staticmethod
    def _remove(*paths):
        """Remove this run's partial files; a failed removal must not hide the original error."""
        for path in paths:
            try:
                os.remove(path)
            except OSError:  # includes FileNotFoundError
                pass

    @staticmethod
    def _write_with_header(path, tmp, header):
        """Replace the blank first line with the header (streaming, no full-file load)."""
        with open(path, encoding='utf-8') as src, open(tmp, 'x', encoding='utf-8') as dst:
            src.readline()
            dst.write(header + '\n')
            for line in src:
                dst.write(line)
        os.replace(tmp, path)
