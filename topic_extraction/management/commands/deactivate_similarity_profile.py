"""Deactivate a SimilarityProfile (rollback). Keeps its default percentile and reviewed_at,
so activating it again restores the same behaviour. Not pod-guarded."""
from django.core.management.base import BaseCommand, CommandError

from topic_extraction.similarity_profile import ProfileActivationError, deactivate_profile


class Command(BaseCommand):
    help = ('Deactivate a similarity profile. Example: python manage.py '
            'deactivate_similarity_profile <profile-name>')

    def add_arguments(self, parser):
        parser.add_argument('name')

    def handle(self, *args, **options):
        try:
            profile = deactivate_profile(options['name'])
        except ProfileActivationError as exc:
            raise CommandError(str(exc))
        self.stdout.write(self.style.SUCCESS(f'Profile {profile.name!r} is inactive.'))
        self.stdout.write(
            f'Queries for language {profile.language!r}, model {profile.model_name!r} and '
            f'method {profile.method!r} now use raw cosine, with no standard-clause '
            "filtering and no threshold (a caller's min_score still applies), until another "
            'profile is activated.')
