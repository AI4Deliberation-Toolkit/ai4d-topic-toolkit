# ai4d-topic-toolkit

A Django app for multilingual topic extraction over civic-deliberation articles, with article-to-article similarity search. Uses sentence-transformers (mpnet) against a curated taxonomy of 18 parents and 91 leaves, labelled in English, Greek, and German.

## Quick start (Docker)

```
docker compose up
```

The app listens on port 8000. Endpoints (all under `/api/`):

- `POST /topics/extract-conversation` — extract topics for an article + its comments
- `GET  /topics/article/<id>` — latest stored extraction for an article
- `GET  /topics` — active taxonomy listing
- `GET  /articles/<platform>/<id>/similar` — article-to-article similarity

First boot downloads the embedding model (~1 GB) into a named volume; subsequent boots reuse it.

## Extract request: optional `title` and `group`

Besides `article_id`, `platform`, `article`, `comments` and `language`, the extract request accepts two optional fields, used only for similarity:

- `title` — string, at most 1,000 characters. Improves the similarity vector and the standard-clause check. Not stored; only a hash of the normalised title is.
- `group` — string, at most 255 characters: the platform's grouping key (e.g. a consultation). A number is accepted and stored as a string.

Missing, `null`, empty or whitespace-only means absent. Any other type, or a longer value, is a 400.

## Similar articles

`GET /api/articles/<platform>/<id>/similar` returns articles of the same platform and language. All query parameters are optional; flags are on only for the exact value `true`.

| Parameter | Effect |
|---|---|
| `k` | number of results, 1–100 (default 10) |
| `topic_slug` | only candidates carrying this topic (a parent slug matches its active leaves) |
| `exclude_same_group` | drop candidates in the source's `group` (ungrouped candidates are kept) |
| `max_per_group` | integer ≥ 1: at most N results per group (ungrouped not capped) |
| `include_standard_clauses` | keep standard clauses (boilerplate such as entry-into-force articles) |
| `min_score` | finite number: drop results below this score |
| `min_percentile` | `50`, `90`, `95`, `99` or `99.9`: drop results below that calibrated level (ignored without an active profile or with `raw`) |
| `no_threshold` | ignore the active profile's default threshold |
| `raw` | ignore the profile: raw cosine, no standard-clause filtering, no calibrated threshold |

When an active similarity profile matches the source's language, model and method (and `raw` is not set), scores are centred cosines and standard clauses are dropped; a source that is itself a standard clause gets no results.

Response fields, besides `platform`, `article_id`, `count` and `results`:

- `profile` — name of the profile applied, or `null`;
- `source_standard_clause` — `true` when the source is a standard clause;
- `threshold` — the threshold applied (`min_score`, else `min_percentile`, else the profile's default), or `null`.

Each result has `platform`, `article_id`, `language`, `score` (the score used for ranking and thresholds), `raw_score` (raw cosine), `z_score` (z of `score` over the candidate pool; `null` below 10 candidates) and `group`.

## Local development

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python manage.py migrate
python manage.py seed_taxonomy
python manage.py test
```

## License

EUPL v1.2 — see [LICENSE](LICENSE).
