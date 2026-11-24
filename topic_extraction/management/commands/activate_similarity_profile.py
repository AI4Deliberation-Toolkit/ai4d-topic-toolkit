"""Activate a SimilarityProfile (spec §6.6 step 3). Swaps out the active one of the same
language, model and method in one transaction. Not pod-guarded."""
from django.core.management.base import BaseCommand, CommandError

from topic_extraction.models import ArticleSimilarity
from topic_extraction.similarity_profile import ProfileActivationError, activate_profile


class Command(BaseCommand):
    help = ('Activate a similarity profile. Example: python manage.py activate_similarity_profile '
            '<profile-name> [--default-percentile 95 | --clear-default-percentile]')

    def add_arguments(self, parser):
        parser.add_argument('name')
        parser.add_argument('--default-percentile', default=None,
                            help='Default percentile, a key of the profile calibration')
        parser.add_argument('--clear-default-percentile', dest='clear_default', action='store_true',
                            help='Clear the default percentile')

    def handle(self, *args, **options):
        try:
            profile = activate_profile(
                options['name'], default_percentile=options['default_percentile'],
                clear_default=options['clear_default'])
        except ProfileActivationError as exc:
            raise CommandError(str(exc))
        self.stdout.write(self.style.SUCCESS(
            f'Profile {profile.name!r} is active (default percentile: '
            f'{profile.default_percentile or "none"}).'))
        matching = ArticleSimilarity.objects.filter(
            language=profile.language, model_name=profile.model_name,
            method=profile.method).count()
        if matching:
            self.stdout.write(f'{matching} stored similarity rows match this profile\'s '
                              'language, model and method.')
        else:
            self.stdout.write(self.style.WARNING(
                "WARNING: no stored similarity rows match this profile's language/model/method "
                'yet. Expected before the first bulk re-extract (or after changing the model '
                'or method). If articles have already been re-extracted, check the model and '
                'method against the app (see docker/pod/README.md).'))
