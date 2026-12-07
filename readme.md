# Next Arc — Dataset-based anime recommender

Live website: [anime-recommender-theta.vercel.app](https://anime-recommender-theta.vercel.app). Visitors enter a public MAL username; no dataset download is needed.

This project generates its own recommendations using **user-based collaborative filtering** over historical ratings. MyAnimeList supplies profile data and optional metadata; no MAL recommendation endpoint or community recommendation list is used.

## Recovered dataset

The original [Drive archive](https://drive.google.com/file/d/1taEeNcN78G4cSR0fgpBYouTL4Dc4qL-o/view) contains:

- `anime.db`: 19,172,125 historical rating rows, 106,401 distinct usernames, and 6,668 anime metadata rows.
- `anime_cleaned.csv`: richer metadata, including titles, poster URLs and genres.
- `animelists_cleaned.csv`: the source ratings CSV; it does not need to be extracted when using SQLite.
- `token.json`: an old MAL OAuth token. The archived token was rejected with HTTP 401 during local setup; it is not usable for live API access.

Put `anime.db` and `anime_cleaned.csv` beside `main.py`. All datasets, tokens, profile snapshots and downloaded archives are ignored by Git. The database is opened **read-only** and is never silently created when missing.

## Run locally without a MAL API credential

Requires Python 3.11+ and Node only for the optional JavaScript syntax check.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/import_public_profile.py SyntaxOverlord
LOCAL_PROFILE_DIR="$PWD/local_profiles" python main.py
```

Open [localhost:5022](http://127.0.0.1:5022) and enter `SyntaxOverlord`.

The import command downloads a snapshot of the **public** MAL list using the website's list-data interface. This is an undocumented public-web endpoint and may change. It only supplies user input; all recommendation ranking comes from the local historical dataset. The UI explicitly shows the snapshot timestamp. Run the same command again to refresh it. To use another public profile, import that username first.

Local mode uses `anime_cleaned.csv` for anime details, so it makes no MAL API calls during a recommendation request. Some historical metadata is old, some posters may be unavailable, and the CSV has no synopsis field. It cannot recommend newer titles absent from the dataset. The first request builds the sparse comparison matrix and can take a minute; subsequent requests reuse it.

The local server is bound to `127.0.0.1`. Debug mode is off unless `FLASK_DEBUG=1` is explicitly set.

## Live profile mode

To use the configured local settings in `.env.local`, run:

```sh
.venv/bin/python scripts/run_local.py
```

The launcher reads simple `KEY=value` settings from that ignored file; existing environment variables take precedence. An empty `LOCAL_PROFILE_DIR` selects live profiles. It runs Gunicorn on localhost with the dataset cached in one worker.

Alternatively, leave `LOCAL_PROFILE_DIR` unset and configure your own `MAL_CLIENT_ID` (preferred for public API reads) or a valid `MAL_TOKEN`:

```sh
export MAL_CLIENT_ID='your-registered-client-id'
python main.py
```

Register an application in [MAL API configuration](https://myanimelist.net/apiconfig); see the [official API reference](https://myanimelist.net/apiconfig/references/api/v2). A local `token.json` with an `access_token` property is also supported. `MAL_CLIENT_ID` takes precedence. An expired token must be replaced. Do not commit credentials.

Live mode fetches the current list and anime details from MAL, but ranking still requires `anime.db` and always runs locally. Missing data, unavailable credentials and insufficient matching evidence produce explicit errors or an empty result; there is no alternate recommendation engine.

`.env.example` documents configuration. Running `main.py` directly does **not** automatically load `.env` files; `scripts/run_local.py` loads `.env.local`. `DB_PATH`, `METADATA_CSV`, `TOKEN_FILE`, `HOST`, and `PORT` can override defaults.

## Recommendation method

1. Use actual 1–10 ratings from the profile. Unrated anime do not become invented scores, and plan-to-watch entries never act as taste evidence.
2. Stream historical ratings into compact numeric buffers, then construct a cached sparse user/item matrix. Duplicate user/anime rows are averaged. The complete dataset stays sparse instead of becoming a dense table.
3. Mean-center ratings, calculate cosine similarities, and reduce the weight of viewers with little overlap. Keep up to 100 positive neighbors, requiring at least three shared ratings. Exclude the current username's historical row case-insensitively.
4. Predict unseen anime from neighbors' rating deviations. Require at least three supporting neighbors and shrink predictions toward the current user's mean.
5. Exclude **every** title already on the profile, including watching, completed, dropped, on-hold and plan-to-watch. Where metadata provides it, filter an explicit unfinished prequel and `rx` adult titles. This is not a full franchise dependency resolver.
6. Show up to ten picks with an estimated personal score and supporting-viewer count. MAL's historical/public average is labelled separately.

The matrix cache refreshes when database modification time or size changes. Estimates are heuristics, not calibrated probabilities or guarantees of enjoyment. Test coverage verifies behavior; real ranking quality requires evaluation with held-out ratings or user feedback.

Required SQLite ratings table:

```sql
CREATE TABLE animelists (username TEXT, anime_id INTEGER, score INTEGER);
```

The original database also has `anime_meta(anime_id, title)`, used for title lookup if a candidate is absent from the metadata CSV.

## Docker / Gunicorn

```sh
docker build -t next-arc .
docker run --rm -p 5022:5022 \
  -e MAL_CLIENT_ID="$MAL_CLIENT_ID" \
  -v "$PWD/anime.db:/app/anime.db:ro" next-arc
```

For imported snapshots instead of live API access:

```sh
docker run --rm -p 5022:5022 \
  -e LOCAL_PROFILE_DIR=/app/local_profiles \
  -v "$PWD/local_profiles:/app/local_profiles:ro" \
  -v "$PWD/anime.db:/app/anime.db:ro" \
  -v "$PWD/anime_cleaned.csv:/app/anime_cleaned.csv:ro" next-arc
```

The container runs as an unprivileged user with Gunicorn and honors `PORT`. Use one worker to reuse the in-memory matrix; multiple workers duplicate model memory. For local serving with Gunicorn:

```sh
LOCAL_PROFILE_DIR="$PWD/local_profiles" gunicorn \
  --bind 127.0.0.1:5022 --workers 1 --threads 4 --timeout 180 main:app
```

Live API metadata is cached for one hour and outbound requests are limited to three per second per worker. Add a shared limiter before scaling live mode across workers or replicas.

## Verification

```sh
python -m unittest discover -s tests -v
node --check static/app.js
```

Unit tests use temporary databases and controlled upstream responses, not the full dataset. Local integration checks additionally exercise the recovered database with the imported public profile.

`GET /api/health` reports dataset and metadata presence, whether local snapshot mode is active, and whether an API credential is present. Credential presence does not mean it is valid.

## Vercel deployment

`scripts/build_model.py` prepares the full dataset as a compressed sparse matrix:

```sh
.venv/bin/python scripts/build_model.py
```

The resulting `packaged_model/` is about 42 MiB and contains the same mean-centered ratings, user/item mappings, counts and norms used by the SQLite implementation. Duplicate user/anime rows are averaged exactly as before. Set `MODEL_PATH=packaged_model` on the server to use it; `MAL_CLIENT_ID` supplies live profiles and anime metadata. The SQLite database is not required by the deployed function.

`vercel.json` targets the Flask framework with a 120-second limit. The build verifies the prepared model's checksum, or downloads the original archive and prepares the model if it was not uploaded. Public HTML/CSS/JS is copied to `public/` for CDN delivery. The model stays in the Python function bundle.

A prepared source snapshot is in the ignored `artifacts/vercel-source/` directory. It contains only application files, static assets and the model, with no local credentials or imported profiles. Deploy this directory through the Vercel CLI with an explicitly selected account/team, and configure `MODEL_PATH` and `MAL_CLIENT_ID` in that project. No Git push is required. The current login must have permission to create a project.
