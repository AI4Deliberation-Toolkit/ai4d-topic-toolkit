"""Load a SimilarityProfile dump (spec §6.6 step 5). Always creates an inactive row. Not pod-guarded."""
import json
import math

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils.dateparse import parse_datetime

from topic_extraction.management.commands.dump_similarity_profile import FORMAT, JSON_KEYS
from topic_extraction.models import SimilarityProfile
from topic_extraction.similarity_profile import (
    CALIBRATION_PERCENTILES, ProfileActivationError, activate_profile,
)

REQUIRED = ('format',) + JSON_KEYS + ('reviewed_at', 'created_at')


def _check_calibration(calibration, default_percentile):
    """Percentiles, when present, are exactly CALIBRATION_PERCENTILES with finite numbers;
    a non-null default percentile is one of them."""
    if not isinstance(calibration, dict):
        raise CommandError('calibration must be a JSON object')
    percentiles = calibration.get('percentiles')
    if percentiles is not None:
        if not isinstance(percentiles, dict):
            raise CommandError('calibration percentiles must be a JSON object')
        if set(percentiles) != set(CALIBRATION_PERCENTILES):
            raise CommandError(
                'calibration percentiles must have exactly the keys '
                + ', '.join(CALIBRATION_PERCENTILES) + '; the file has '
                + (', '.join(sorted(percentiles)) or 'none'))
        for key in CALIBRATION_PERCENTILES:
            value = percentiles[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise CommandError(
                    f'calibration percentiles {key!r} must be a finite number, not {value!r}')
    if default_percentile is not None and default_percentile not in (percentiles or {}):
        raise CommandError(
            f'default_percentile {default_percentile!r} is not a key of the calibration '
            'percentiles (' + (', '.join(sorted(percentiles or {})) or 'none') + ')')


def _when(value, key):
    if value is None:
        return None
    parsed = parse_datetime(value) if isinstance(value, str) else None
    if parsed is None:
        raise CommandError(f'{key} is not an ISO datetime: {value!r}')
    return parsed


class Command(BaseCommand):
    help = 'Load a similarity profile dump (always inactive). Usage: load_similarity_profile <file> [--replace] [--activate]'

    def add_arguments(self, parser):
        parser.add_argument('file')
        parser.add_argument('--replace', action='store_true',
                            help='Replace an existing inactive profile of the same name')
        parser.add_argument('--activate', action='store_true',
                            help='Activate the loaded profile (keeps the file default percentile)')

    def handle(self, *args, **options):
        try:
            with open(options['file'], encoding='utf-8') as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            raise CommandError(f'cannot read {options["file"]!r}: {exc}')
        if not isinstance(data, dict):
            raise CommandError('not a profile dump (expected a JSON object)')
        if data.get('format') != FORMAT:
            raise CommandError(f'unsupported dump format {data.get("format")!r} (expected {FORMAT})')
        missing = [k for k in REQUIRED if k not in data]
        if missing:
            raise CommandError('dump is missing keys: ' + ', '.join(missing))

        name = data['name']
        _check_calibration(data['calibration'], data['default_percentile'])
        fields = {k: data[k] for k in JSON_KEYS if k not in ('name', 'is_active')}
        fields['reviewed_at'] = _when(data['reviewed_at'], 'reviewed_at')
        created_at = _when(data['created_at'], 'created_at')
        if created_at is None:
            raise CommandError('created_at must not be null')

        try:
            with transaction.atomic():
                existing = SimilarityProfile.objects.select_for_update().filter(name=name).first()
                if existing is not None:
                    if existing.is_active:
                        raise CommandError(f'profile {name!r} exists and is active; never replaced')
                    if not options['replace']:
                        raise CommandError(f'profile {name!r} exists; pass --replace to replace '
                                           'it (inactive profiles only)')
                    existing.delete()
                profile = SimilarityProfile.objects.create(name=name, is_active=False, **fields)
                SimilarityProfile.objects.filter(pk=profile.pk).update(created_at=created_at)
                if options['activate']:
                    activate_profile(name, default_percentile=data['default_percentile'])
        except ProfileActivationError as exc:
            message = str(exc)
            if options['activate'] and data['default_percentile'] is None:
                outgoing = SimilarityProfile.objects.filter(
                    language=fields['language'], model_name=fields['model_name'],
                    method=fields['method'], is_active=True).first()
                if outgoing is not None and outgoing.default_percentile:
                    message += (
                        f'. Nothing was loaded. Load the file without --activate, then run '
                        f'activate_similarity_profile {name} --default-percentile P '
                        '(P one of ' + ', '.join(CALIBRATION_PERCENTILES) + ') or '
                        f'activate_similarity_profile {name} --clear-default-percentile')
            raise CommandError(message)
        state = 'active' if options['activate'] else 'inactive'
        self.stdout.write(self.style.SUCCESS(f'Loaded {name!r} ({state}).'))
