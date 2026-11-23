"""Guard for bulk commands that write per-article data from a bulk source.

The pod image sets AI4D_TOOLKIT_POD=1. On the pod, these commands refuse to run
unless given --force, so a bulk corpus is never ingested into the live pod
database by accident.
"""
import os

from django.core.management.base import CommandError

POD_MARKER = 'AI4D_TOOLKIT_POD'


def on_pod() -> bool:
    return os.environ.get(POD_MARKER, '').strip() not in ('', '0')


def add_force_argument(parser) -> None:
    parser.add_argument(
        '--force', action='store_true',
        help=f'Run even when {POD_MARKER} marks this as the live pod.',
    )


def refuse_on_pod(options, what: str) -> None:
    if on_pod() and not options.get('force'):
        raise CommandError(
            f'{POD_MARKER} is set, so this is the live pod. This command would write '
            f'{what} from a bulk source. Pass --force to run anyway.'
        )
