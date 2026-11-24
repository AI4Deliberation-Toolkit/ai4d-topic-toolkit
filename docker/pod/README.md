# Pod runbook: similarity profiles

This is the operator runbook for the single-container pod image (`docker/pod/Dockerfile`).
Placeholders: `<pod>`, `<profile-name>`, `<backup-dir>`, `/path/to/corpus.jsonl`.

## 1. The pod marker and the guarded commands

The image sets `AI4D_TOOLKIT_POD=1`. On the pod, these commands refuse to run unless you
pass `--force`, because they can touch or rebuild per-article data:

- `ingest`
- `backfill_embeddings`
- `corpus_pass`
- `export_similarity_corpus`

Not guarded: `recompute_topics`, `build_similarity_profile` (writes aggregates only),
`activate_similarity_profile`, `dump_similarity_profile`, `load_similarity_profile`.

Before any build, check that the marker is visible in your operator shell. This must refuse:

    python manage.py ingest --platform xls --source x

If it does not refuse, the marker is missing from that shell; fix that first.

## 2. Getting files to and from the pod

The image runs no sshd, so `scp` does not work. Use the pod's basic SSH terminal together
with `runpodctl send` / `runpodctl receive` (run `send` on one side, `receive` with the
printed code on the other). This applies to the corpus JSONL, the exclude file and profile dumps.

## 3. Rollout step 0: check existing opengov rows

In a Django shell on the pod, count the rows that already exist for the open-government corpus:

    from topic_extraction.models import ArticleTopic, ArticleEmbedding
    ArticleTopic.objects.filter(platform='opengov').count()
    ArticleEmbedding.objects.filter(platform='opengov').count()

You decide whether any of those rows are deleted; nothing in this runbook deletes them.

## 4. Building a profile

The build needs a GPU and the app's database, so it runs in a temporary virtualenv:

1. Create a temporary venv with a CUDA build of torch, then install `requirements.txt`.
   Install the app's exact versions of `sentence-transformers`, `transformers` and
   `tokenizers`, otherwise build-time and query-time vectors can drift: take `pip freeze`
   from the running app's environment and install it in the venv, swapping only torch for
   the CUDA build.
2. Export, in the venv shell, the app's settings module and its database environment
   variables, copied from the running app's environment.
3. Also export `EMBEDDING_MODEL_NAME` and all of the app's `SIMILARITY_*` variables. If
   they differ, the profile is built for a different model or method than the app uses. A
   profile is matched on (language, model, method), and the `method` string does not
   contain the model name, so a different model gives a profile that activates but never
   applies (`profile: null` in every response). Compare both the model and the method values of the build
   report's "Model" section (`model: ... method: ...`) with the app's. For the method, compare with
   the `method` of an existing `ArticleSimilarity` row before activating; for the model
   name, and on a first rollout when there is no such row, print both in a Django shell
   run in the RUNNING APP's environment (where gunicorn runs), not in the build venv,
   otherwise it compares the venv with itself:

       python manage.py shell -c "from topic_extraction import similarity_vector as s; print(s.similarity_model_name()); print(s.build_method(s.get_similarity_model(), s.similarity_model_name()))"

   This loads the model (roughly 0.5-1 GB RAM, seconds to tens of seconds, and a download
   if the model is not cached), so run it when the app host has the headroom.

4. Upload the corpus JSONL (`/path/to/corpus.jsonl`) as described in section 2.
5. Build:

       python manage.py build_similarity_profile --input /path/to/corpus.jsonl \
           --language <language> --name <profile-name> --body-only --device cuda

   A build takes minutes on a GPU; `--device cpu` works but takes hours.
   Building tokenises each text twice (the pre-filter and the embedding), so budget CPU
   time accordingly. A model-load failure currently surfaces as a raw traceback; check the
   model name and `--device`.
6. Delete the JSONL from the pod after every build, whatever the outcome (success,
   failure or Ctrl-C).
7. Review the report: standard titles, clause centroids, calibration, evaluation.
8. Rebuild loop: write the titles to drop into an exclude file, rebuild with
   `--exclude-titles <file> --replace`, re-upload the JSONL for each run and delete it
   after each run, again whatever the outcome. Commit the final exclude file to the repository.

## 5. Activating

    python manage.py activate_similarity_profile <profile-name>

Activate with no default percentile at first. Later, `--default-percentile <p>` sets one
(it must be a key of the profile's calibration) and `--clear-default-percentile` removes it. Replacing
an active profile that has a default percentile is refused unless you restate or clear it.

Activation prints the number of stored articles the profile matches. 0 is expected on a
first rollout, before the bulk re-extract (and after changing the model or method). After
the re-extract, run `activate_similarity_profile <profile-name>` again with no flags (on
the already-active profile it changes nothing and only re-prints the count) and expect a
non-zero count; 0 then means a model/method mismatch.

Read the p95 of real traffic from the `similarity step took N ms` log lines.

## 6. Dump, copy off the pod, clean up

    python manage.py dump_similarity_profile <profile-name> <backup-dir>/<profile-name>-<YYYY-MM-DD>.json

The command refuses to overwrite an existing file, so use a dated file name. Copy the file
off the pod to a backup location off the pod and outside git, next to your toolkit
database backup (section 2 for the transfer). After changing the default percentile
(section 5), dump again under a new dated name and replace the off-pod copy; otherwise a
recovery from the older dump brings the profile back with no default percentile.
Then delete the temporary venv.

## 7. Recovery

On a fresh pod database, restore the profile from the dump and activate it:

    python manage.py load_similarity_profile <backup-dir>/<profile-name>-<YYYY-MM-DD>.json --activate

Without `--activate` the profile loads inactive. `--replace` overwrites an existing
inactive profile of the same name; an active profile is never replaced.

## 8. Switching the similarity model

Changing `SIMILARITY_MODEL_NAME` (for example to e5 for a side-by-side comparison) means a
cold model load on the first extract in each worker, which can approach the 30 s gateway
timeout. Profiles are per (language, model, method), so the new model needs its own profile.
