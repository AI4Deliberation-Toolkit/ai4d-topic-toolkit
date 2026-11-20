from django.contrib import admin
from topic_extraction.models import Topic, ArticleTopic, ArticleEmbedding, ArticleSimilarity, SimilarityProfile


@admin.register(Topic)
class TopicAdmin(admin.ModelAdmin):
    list_display = ('slug', 'label_en', 'parent', 'is_active')
    list_filter = ('is_active', 'parent')
    search_fields = ('slug', 'label_en')
    readonly_fields = ('slug', 'label_en', 'labels')
    fields = ('slug', 'label_en', 'labels', 'parent', 'is_active')

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(ArticleTopic)
class ArticleTopicAdmin(admin.ModelAdmin):
    list_display = ('article_id', 'platform', 'language', 'backend', 'taxonomy_version', 'computed_at')
    list_filter = ('platform', 'language', 'backend')
    search_fields = ('article_id',)
    readonly_fields = (
        'id', 'article_id', 'platform', 'language', 'language_source',
        'raw_topics', 'normalized', 'backend', 'taxonomy_version', 'computed_at',
    )

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(ArticleEmbedding)
class ArticleEmbeddingAdmin(admin.ModelAdmin):
    list_display = ('platform', 'article_id', 'language', 'embedding_model_name', 'computed_at')
    search_fields = ('platform', 'article_id')
    readonly_fields = (
        'id', 'platform', 'article_id', 'language', 'vector',
        'embedding_model_name', 'computed_at',
    )

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(ArticleSimilarity)
class ArticleSimilarityAdmin(admin.ModelAdmin):
    list_display = ('platform', 'article_id', 'language', 'model_name', 'method', 'computed_at')
    search_fields = ('platform', 'article_id')
    readonly_fields = (
        'id', 'platform', 'article_id', 'language', 'vector', 'model_name', 'method',
        'has_title', 'group', 'title_key', 'title_key_version', 'computed_at',
    )

    def has_add_permission(self, request):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(SimilarityProfile)
class SimilarityProfileAdmin(admin.ModelAdmin):
    list_display = (
        'name', 'language', 'model_name', 'method', 'input_form',
        'is_active', 'default_percentile', 'reviewed_at',
    )
    fields = (
        'name', 'language', 'model_name', 'method', 'input_form', 'is_active',
        'default_percentile', 'reviewed_at', 'corpus_summary',
        'components_count', 'standard_titles_count', 'excluded_titles_count',
        'clause_centroids_count',
    )
    readonly_fields = fields

    def components_count(self, obj):
        return len(obj.components or [])

    def standard_titles_count(self, obj):
        return len(obj.standard_titles or [])

    def excluded_titles_count(self, obj):
        return len(obj.excluded_titles or [])

    def clause_centroids_count(self, obj):
        return len(obj.clause_centroids or [])

    def has_add_permission(self, request):
        return False

    def has_delete_permission(self, request, obj=None):
        return False
