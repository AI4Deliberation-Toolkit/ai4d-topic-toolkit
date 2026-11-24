"""Build an inactive SimilarityProfile from a corpus JSONL (spec §6.6 step 2).

Runs on the pod, usually in a temporary GPU venv. The corpus is embedded in memory
only; the one row written holds aggregates (mean, components, normalised standard
titles, clause centroids, calibration, corpus counts). No per-article rows, ids or
text are stored or printed. Not pod-guarded: it writes aggregates only.
"""
import os

import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from topic_extraction.models import SimilarityProfile
from topic_extraction.similarity_build import (
    CALIBRATION_PAIRS, DEFAULT_COMPONENTS, DEFAULT_MIN_CONSULTATIONS, DEFAULT_SEED,
    MIN_CENTROID_MEMBERS, CorpusTooSmallError, article_classes, build_centroids, calibrate,
    centroid_negatives, evaluate, fit_centering, learn_standard_titles, read_corpus,
    read_exclude_file, seed_match_counts,
)
from topic_extraction.similarity_profile import center_vectors
from topic_extraction.similarity_titles import TITLE_RULES_VERSION, normalize_title
from topic_extraction.similarity_vector import (
    SimilaritySettingsError, build_method, compose_input, embed_texts, similarity_model_name,
    split_pieces,
)

EMBED_CHUNK = 512  # texts per embed_texts call
# Below this, nearly every corpus title becomes a stored "standard title", and the
# profile would no longer hold aggregates only (spec §8).
MIN_CONSULTATIONS_FLOOR = 5


def _load_model(model_name: str, device: str):
    """A fresh SentenceTransformer on `device` (never the app's cached model). Patched in tests."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name, device=device)


def _positive_int(value):
    n = int(value)
    if n < 1:
        raise ValueError
    return n


def _non_negative_int(value):
    n = int(value)
    if n < 0:
        raise ValueError
    return n


class Command(BaseCommand):
    help = (
        'Embed a similarity corpus JSONL in memory and store one inactive SimilarityProfile '
        '(aggregates only). Example: python manage.py build_similarity_profile '
        '--input corpus.jsonl --language el --name opengov-el-2026-03 --body-only --device cuda'
    )

    def add_arguments(self, parser):
        parser.add_argument('--input', required=True, help='Corpus JSONL (export_similarity_corpus)')
        parser.add_argument('--language', required=True, help='Corpus language (TOPIC_LANGUAGES)')
        parser.add_argument('--name', required=True, help='Profile name (unique)')
        parser.add_argument('--replace', action='store_true',
                            help='Replace an existing profile of this name if it is inactive')
        parser.add_argument('--body-only', action='store_true',
                            help='Embed the body alone instead of title + body')
        parser.add_argument('--device', default='cpu', help='Torch device (default: cpu)')
        parser.add_argument('--components', type=_non_negative_int, default=DEFAULT_COMPONENTS,
                            help=f'Principal components to remove (default {DEFAULT_COMPONENTS})')
        parser.add_argument('--min-consultations', type=_positive_int,
                            default=DEFAULT_MIN_CONSULTATIONS,
                            help='Consultations a title needs to be learned as standard '
                                 f'(default {DEFAULT_MIN_CONSULTATIONS}, at least '
                                 f'{MIN_CONSULTATIONS_FLOOR}: lower values would store nearly '
                                 'every corpus title in the profile)')
        parser.add_argument('--exclude-titles', default=None,
                            help='File of titles to drop from the standard list (one per line)')
        parser.add_argument('--seed', type=int, default=DEFAULT_SEED,
                            help=f'Calibration sampling seed (default {DEFAULT_SEED})')
        parser.add_argument('--batch-size', type=_positive_int, default=64,
                            help='Model encode batch size (default 64)')
        parser.add_argument('--dry-run', action='store_true',
                            help='Print the report and write nothing')

    def handle(self, *args, **options):
        name = options['name']
        language = options['language']
        replace = options['replace']

        # 1. Name check, before reading the corpus or loading the model.
        existing = SimilarityProfile.objects.filter(name=name).first()
        if existing is not None:
            if existing.is_active:
                raise CommandError(f'profile {name!r} exists and is active; it is never replaced')
            if not replace:
                raise CommandError(f'profile {name!r} exists; pass --replace to replace it '
                                   '(inactive profiles only)')
        if language not in settings.TOPIC_LANGUAGES:
            raise CommandError(f'--language {language!r} is not one of {settings.TOPIC_LANGUAGES}')
        if options['min_consultations'] < MIN_CONSULTATIONS_FLOOR:
            raise CommandError(
                f'--min-consultations must be at least {MIN_CONSULTATIONS_FLOOR} '
                f'(got {options["min_consultations"]}); lower values would store nearly every '
                'corpus title in the profile')
        exclude_path = options['exclude_titles']
        if exclude_path is not None and not os.path.isfile(exclude_path):
            raise CommandError(f'exclude file not found: {exclude_path!r}')
        try:
            excluded = read_exclude_file(exclude_path, language) if exclude_path else set()
        except (OSError, ValueError) as exc:
            raise CommandError(f'cannot read the exclude file: {exc}')

        # 2. Corpus.
        try:
            header, rows = read_corpus(options['input'])
        except (OSError, ValueError) as exc:
            raise CommandError(f'cannot read the corpus: {exc}')

        # 3. Model and method.
        model_name = similarity_model_name()
        device = options['device']
        try:
            model = _load_model(model_name, device)
        except Exception as exc:
            raise CommandError(
                f'could not load the similarity model {model_name!r} on device {device!r}: {exc}'
            ) from exc
        try:
            method = build_method(model, model_name)
        except SimilaritySettingsError as exc:
            raise CommandError(f'similarity settings error: {exc}')

        body_only = options['body_only']
        input_form = SimilarityProfile.INPUT_BODY if body_only else SimilarityProfile.INPUT_TITLE_BODY
        try:
            result = self._build(header, rows, language, model, model_name, excluded, options)
        except CorpusTooSmallError as exc:
            raise CommandError(f'corpus too small: {exc}')
        except ValueError as exc:
            raise CommandError(str(exc))

        self._report(name, language, model_name, method, input_form, options, result)

        if options['dry_run']:
            self.stdout.write('Dry run: nothing written.')
            return

        fields = dict(
            language=language, model_name=model_name, method=method, input_form=input_form,
            mean=[float(x) for x in result['mean']],
            components=[[float(x) for x in row] for row in result['components']],
            standard_titles=result['standard'].entries,
            title_key_version=TITLE_RULES_VERSION[language],
            excluded_titles=result['excluded_applied'],
            clause_centroids=result['centroids'],
            calibration=result['calibration'],
            default_percentile=None,
            corpus_summary=result['summary'],
            is_active=False,
        )
        with transaction.atomic():
            current = SimilarityProfile.objects.select_for_update().filter(name=name).first()
            if current is not None:
                if current.is_active or not replace:
                    raise CommandError(f'profile {name!r} changed during the build; not replaced')
                current.delete()
            SimilarityProfile.objects.create(name=name, **fields)
        verb = 'Replaced' if existing is not None else 'Created'
        self.stdout.write(self.style.SUCCESS(f'{verb} inactive profile {name!r}.'))

    def _build(self, header, rows, language, model, model_name, excluded, options):
        piece_tokens = settings.SIMILARITY_PIECE_TOKENS
        max_pieces = settings.SIMILARITY_MAX_PIECES
        kept, texts = [], []
        for row in rows:
            if not row.body.strip():
                continue
            text = row.body if options['body_only'] else compose_input(row.body, row.title)
            if split_pieces(model.tokenizer, text, piece_tokens, max_pieces):
                kept.append(row)
                texts.append(text)
        skipped = len(rows) - len(kept)
        if not kept:
            raise CorpusTooSmallError('no article gives any text to embed')

        chunks = [embed_texts(model, model_name, texts[s:s + EMBED_CHUNK],
                              batch_size=options['batch_size'])
                  for s in range(0, len(texts), EMBED_CHUNK)]
        raw = np.concatenate(chunks).astype(np.float32)
        del texts, chunks

        consultation_ids = [r.consultation_id for r in kept]
        ministries = [r.ministry for r in kept]
        mean, components = fit_centering(raw, options['components'])
        centred = center_vectors(raw, mean, components)

        normalized = [normalize_title(r.title, language) for r in kept]
        standard = learn_standard_titles(normalized, consultation_ids, language,
                                         options['min_consultations'], excluded)
        classes = article_classes(normalized, standard)
        negatives = centroid_negatives(normalized, standard)
        untitled = np.array([t is None for t in normalized], dtype=bool)
        centroids = build_centroids(centred, classes, negatives, MIN_CENTROID_MEMBERS,
                                    untitled=untitled)

        by_title = np.array([c is not None for c in classes], dtype=bool)
        if centroids:
            matrix = np.array([c['vector'] for c in centroids], dtype=np.float32)
            thresholds = np.array([c['threshold'] for c in centroids], dtype=np.float32)
            by_centroid = ((centred @ matrix.T) >= thresholds[None, :]).any(axis=1)
        else:
            by_centroid = np.zeros(len(kept), dtype=bool)
        standard_mask = by_title | by_centroid

        calibration = calibrate(centred, consultation_ids, standard_mask, options['seed'],
                                CALIBRATION_PAIRS)
        evaluation = evaluate(raw, centred, consultation_ids, ministries, standard_mask)

        applied = sorted(set(standard.excluded_seed) | set(standard.excluded_learned))
        return {
            'rows_read': len(rows),
            'skipped': skipped,
            'mean': mean,
            'components': components,
            'standard': standard,
            'excluded_applied': applied,
            'excluded_unmatched': sorted(excluded - set(applied)),
            'seed_counts': seed_match_counts(normalized, language),
            'centroids': centroids,
            'mask_counts': {
                'by_title': int(by_title.sum()),
                'by_centroid_only': int((by_centroid & ~by_title).sum()),
                'total': int(standard_mask.sum()),
            },
            'calibration': calibration,
            'evaluation': evaluation,
            'summary': {
                'source': header['source'],
                'date_range': header.get('date_range'),
                'articles': len(kept),
                'consultations': len(set(consultation_ids)),
                'ministries': len({m for m in ministries if m is not None}),
            },
        }

    def _report(self, name, language, model_name, method, input_form, options, r):
        w = self.stdout.write
        s = r['summary']
        w(f'Similarity profile build: {name} ({language})')
        w('')
        w('Corpus')
        dates = s['date_range']
        if isinstance(dates, (list, tuple)) and len(dates) == 2:
            dates = f'{dates[0]} to {dates[1]}'
        w(f'  source: {s["source"]}   date range: {dates}')
        w(f'  articles read: {r["rows_read"]}   embedded: {s["articles"]}')
        w(f'  articles skipped (text gives no pieces): {r["skipped"]}')
        w(f'  consultations: {s["consultations"]}   ministries: {s["ministries"]}')
        w('')
        w('Model')
        w(f'  model: {model_name}   method: {method}   device: {options["device"]}')
        w(f'  input form: {input_form}   components removed: {len(r["components"])}')
        w('')
        entries = r['standard'].entries
        w(f'Standard titles ({len(entries)}; class, consultations, title)')
        for e in entries:
            w(f'  {e["class"]:<28} {e["consultations"]:>6}  {e["title"]}')
        w('')
        self._title_list('Excluded seed titles', r['standard'].excluded_seed)
        self._title_list('Excluded learned titles', r['standard'].excluded_learned)
        self._title_list('Exclude-file titles matching no seed or learned title',
                         r['excluded_unmatched'])
        sc = r['seed_counts']
        w('Seed title matches (articles)')
        w(f'  title equals a seed title: {sc["exact"]}')
        w(f'  title contains a seed title as whole words (includes the equal ones): '
          f'{sc["contains"]}')
        w('')
        cents = r['centroids']
        w(f'Clause centroids ({len(cents)}; classes with >= {MIN_CENTROID_MEMBERS} members)')
        w(f'  {"class":<28} {"members":>7} {"threshold":>9} {"recall":>7} '
          f'{"false_flags":>11} {"untitled_flags":>14}')
        for c in cents:
            w(f'  {c["class"]:<28} {c["members"]:>7} {c["threshold"]:>9.4f} {c["recall"]:>7.3f} '
              f'{c["false_flags"]:>11} {c["untitled_flags"]:>14}')
        m = r['mask_counts']
        w(f'  standard-clause articles: {m["total"]} (by title {m["by_title"]}, '
          f'by centroid only {m["by_centroid_only"]})')
        w('')
        cal = r['calibration']
        w(f'Calibration (seed {cal["seed"]}, {cal["sample_size"]} pairs of non-standard '
          'articles from different consultations; centred cosine)')
        for key, value in cal['percentiles'].items():
            w(f'  p{key:<5} {value:.4f}')
        w('')
        w(f'Evaluation (other-consultation top-5; {len(r["components"])} components removed)')
        w(f'  {"variant":<18} {"sources":>8} {"same_ministry":>13} {"standard":>9}')
        for variant, ev in r['evaluation'].items():
            w(f'  {variant:<18} {ev["sources"]:>8} {ev["same_ministry_share"]:>13.3f} '
              f'{ev["standard_share"]:>9.3f}')
        w('')

    def _title_list(self, label, titles):
        self.stdout.write(f'{label} ({len(titles)})')
        for t in titles:
            self.stdout.write(f'  {t}')
        self.stdout.write('')
