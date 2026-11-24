"""Dump one SimilarityProfile to a JSON file (spec §6.6 step 4). Aggregates only.
Every JSON field is copied unchanged. Not pod-guarded."""
import json
import os

from django.core.management.base import BaseCommand, CommandError

from topic_extraction.models import SimilarityProfile

FORMAT = 1
JSON_KEYS = ('name', 'language', 'model_name', 'method', 'input_form', 'mean', 'components',
             'standard_titles', 'title_key_version', 'excluded_titles', 'clause_centroids',
             'calibration', 'default_percentile', 'corpus_summary', 'is_active')


def _iso(value):
    return value.isoformat() if value is not None else None


class Command(BaseCommand):
    help = 'Dump a similarity profile to a JSON file. Usage: dump_similarity_profile <name> <output_file>'

    def add_arguments(self, parser):
        parser.add_argument('name')
        parser.add_argument('output_file')

    def handle(self, *args, **options):
        name, path = options['name'], options['output_file']
        profile = SimilarityProfile.objects.filter(name=name).first()
        if profile is None:
            raise CommandError(f'no similarity profile named {name!r}')
        data = {'format': FORMAT}
        for key in JSON_KEYS:
            data[key] = getattr(profile, key)
        data['reviewed_at'] = _iso(profile.reviewed_at)
        data['created_at'] = _iso(profile.created_at)
        try:
            with open(path, 'x', encoding='utf-8') as fh:
                json.dump(data, fh, ensure_ascii=False)
        except FileExistsError:
            raise CommandError(f'{path!r} already exists; not overwritten')
        except OSError as exc:
            raise CommandError(f'cannot write {path!r}: {exc}')
        self.stdout.write(self.style.SUCCESS(
            f'Dumped {name!r} to {path} ({os.path.getsize(path)} bytes).'))
