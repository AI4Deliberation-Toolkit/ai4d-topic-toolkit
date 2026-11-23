import math

from django.conf import settings
from rest_framework import views, status
from rest_framework.response import Response

from topic_extraction import pipeline
from topic_extraction.models import ArticleTopic, Topic
from topic_extraction.similarity import (
    SimilarOptions, SourceNotFoundError, UnknownTopicSlugError, find_similar,
)
from topic_extraction.similarity_profile import CALIBRATION_PERCENTILES
from topic_extraction.taxonomy import get_topics_for_listing
from topic_extraction.taxonomy_data import TAXONOMY_VERSION

REQUIRED_FIELDS = ('article_id', 'platform', 'article')
TITLE_MAX_LENGTH = 1000
GROUP_MAX_LENGTH = 255


def _optional_string(data, name: str, max_length: int, allow_number: bool) -> str | None:
    """Read an optional string field. Missing, null, empty or whitespace-only
    gives None; other strings are returned exactly as sent. With allow_number,
    an int or float is accepted and stringified (bool is always refused).
    Raises ValueError with the 400 message for any other type or a value
    longer than max_length."""
    value = data.get(name)
    if value is None:
        return None
    if allow_number and isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str):
        kinds = 'a string or a number' if allow_number else 'a string'
        raise ValueError(f'{name} must be {kinds}')
    if not value.strip():
        return None
    if len(value) > max_length:
        raise ValueError(f'{name} must be at most {max_length} characters')
    return value


def _serialize_normalized(normalized, include_labels: bool, language: str):
    if not include_labels:
        return normalized
    slugs = [n['topic_id'] for n in normalized]
    topic_map = {t.slug: t for t in Topic.objects.filter(slug__in=slugs).select_related('parent')}
    out = []
    for n in normalized:
        topic = topic_map.get(n['topic_id'])
        if topic is None or not topic.is_active:
            out.append({**n, 'label': None, 'parent': None})
        else:
            label = topic.labels.get(language) or topic.label_en
            parent_slug = topic.parent.slug if topic.parent else None
            out.append({**n, 'label': label, 'parent': parent_slug})
    return out


class ExtractConversationView(views.APIView):
    def post(self, request):
        missing = [f for f in REQUIRED_FIELDS if not request.data.get(f)]
        if missing:
            return Response(
                {'error': f'Missing required fields: {missing}'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            title = _optional_string(request.data, 'title', TITLE_MAX_LENGTH, allow_number=False)
            group = _optional_string(request.data, 'group', GROUP_MAX_LENGTH, allow_number=True)
        except ValueError as e:
            return Response({'error': str(e)}, status=status.HTTP_400_BAD_REQUEST)

        include_labels = request.query_params.get('include_labels') == 'true'
        include_raw = request.query_params.get('include_raw') == 'true'

        try:
            record = pipeline.run(
                article_id=request.data['article_id'],
                platform=request.data['platform'],
                article=request.data['article'],
                comments=request.data.get('comments', []),
                explicit_language=request.data.get('language'),
                title=title,
                group=group,
            )
        except ValueError as e:
            return Response({'error': str(e)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as e:
            return Response(
                {'detail': 'Topic extraction failed.', 'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        payload = {
            'id': str(record.id),
            'article_id': record.article_id,
            'platform': record.platform,
            'language': record.language,
            'language_source': record.language_source,
            'normalized': _serialize_normalized(record.normalized, include_labels, record.language),
            'backend': record.backend,
            'computed_at': record.computed_at.isoformat(),
            'taxonomy_version': record.taxonomy_version,
        }
        if include_raw:
            payload['raw_topics'] = record.raw_topics

        return Response(payload, status=status.HTTP_201_CREATED)


class ArticleTopicView(views.APIView):
    def get(self, request, article_id):
        record = (
            ArticleTopic.objects
            .filter(article_id=article_id)
            .order_by('-computed_at')
            .first()
        )
        if record is None:
            return Response({'detail': 'Not found.'}, status=status.HTTP_404_NOT_FOUND)

        include_labels = request.query_params.get('include_labels') == 'true'
        include_raw = request.query_params.get('include_raw') == 'true'

        payload = {
            'id': str(record.id),
            'article_id': record.article_id,
            'platform': record.platform,
            'language': record.language,
            'normalized': _serialize_normalized(record.normalized, include_labels, record.language),
            'backend': record.backend,
            'computed_at': record.computed_at.isoformat(),
            'taxonomy_version': record.taxonomy_version,
        }
        if record.language_source:
            payload['language_source'] = record.language_source
        if include_raw:
            payload['raw_topics'] = record.raw_topics

        return Response(payload)


class TopicsListingView(views.APIView):
    def get(self, request):
        language = request.query_params.get('language') or settings.DEFAULT_LANGUAGE
        if language not in settings.TOPIC_LANGUAGES:
            return Response(
                {'error': f'Unsupported language: {language!r}'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        etag = f'"{TAXONOMY_VERSION}-{language}"'
        if_none_match = request.headers.get('If-None-Match')
        if if_none_match == etag:
            response = Response(status=status.HTTP_304_NOT_MODIFIED)
            response['ETag'] = etag
            return response

        data = get_topics_for_listing(language)
        payload = {
            'version': TAXONOMY_VERSION,
            'language': language,
            **data,
        }
        response = Response(payload)
        response['ETag'] = etag
        response['Cache-Control'] = 'public, max-age=300'
        return response


class ArticleSimilarityView(views.APIView):
    """GET /api/articles/{platform}/{article_id}/similar

    Returns articles similar to (platform, article_id), in the same
    (platform, language) bucket. Query parameters:
      k                        1..100, default 10
      topic_slug               only candidates carrying this topic
      exclude_same_group       'true' drops candidates in the source's group
      max_per_group            integer >= 1, cap per group
      include_standard_clauses 'true' keeps boilerplate clauses
      min_score                finite float, minimum score
      min_percentile           one of CALIBRATION_PERCENTILES
      no_threshold             'true' disables the profile's default threshold
      raw                      'true' ranks on the raw (uncorrected) score
    Flags are on only for the exact value 'true'. See similarity.py for the
    full contract.
    """

    def get(self, request, platform, article_id):
        params = request.query_params
        # Parse and validate k.
        try:
            k = int(params.get('k', 10))
        except (TypeError, ValueError):
            return Response({'error': 'k must be an integer'}, status=status.HTTP_400_BAD_REQUEST)
        if k <= 0 or k > 100:
            return Response(
                {'error': 'k must be between 1 and 100'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        def bad(message):
            return Response({'error': message}, status=status.HTTP_400_BAD_REQUEST)

        max_per_group = None
        if 'max_per_group' in params:
            try:
                max_per_group = int(params['max_per_group'])
            except ValueError:
                return bad('max_per_group must be an integer of at least 1')
            if max_per_group < 1:
                return bad('max_per_group must be an integer of at least 1')

        min_score = None
        if 'min_score' in params:
            try:
                min_score = float(params['min_score'])
            except ValueError:
                return bad('min_score must be a finite number')
            if not math.isfinite(min_score):
                return bad('min_score must be a finite number')

        min_percentile = None
        if 'min_percentile' in params:
            min_percentile = params['min_percentile']
            if min_percentile not in CALIBRATION_PERCENTILES:
                return bad('min_percentile must be one of: ' + ', '.join(CALIBRATION_PERCENTILES))

        def flag(name):
            return params.get(name) == 'true'

        topic_slug = params.get('topic_slug') or None
        options = SimilarOptions(
            k=k,
            topic_slug=topic_slug,
            exclude_same_group=flag('exclude_same_group'),
            max_per_group=max_per_group,
            include_standard_clauses=flag('include_standard_clauses'),
            min_score=min_score,
            min_percentile=min_percentile,
            no_threshold=flag('no_threshold'),
            raw=flag('raw'),
        )

        try:
            similar = find_similar(platform, article_id, options)
        except SourceNotFoundError:
            return Response({'detail': 'Not found.'}, status=status.HTTP_404_NOT_FOUND)
        except UnknownTopicSlugError as e:
            return Response(
                {'error': f'Unknown topic_slug: {e.args[0]!r}'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        results = similar.results
        return Response({
            'platform': platform,
            'article_id': article_id,
            'count': len(results),
            'profile': similar.profile,
            'source_standard_clause': similar.source_standard_clause,
            'threshold': similar.threshold,
            'results': [
                {
                    'platform': r.platform,
                    'article_id': r.article_id,
                    'language': r.language,
                    'score': r.score,
                    'raw_score': r.raw_score,
                    'z_score': r.z_score,
                    'group': r.group,
                }
                for r in results
            ],
        })
