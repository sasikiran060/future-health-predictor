# Future Health Predictor 2.0

Sasikiran Siddabathula's development dashboard combines county health estimates, a historical heart disease cohort evaluation, six educational simulations, and a fictional FHIR sandbox. The existing production site runs separately.

## Local development

Use Python 3.11 on Linux, WSL, or the dev container.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python health_data.py
python research.py
python -m unittest discover -v
streamlit run app.py --server.address 127.0.0.1
```

The data commands fetch public sources on demand. Use `python health_data.py --state CA` to add another state. Set `DATABASE_URL` to a PostgreSQL connection string for durable database storage. The default stores snapshots in SQLite. Set `TEST_DATABASE_URL` to a **disposable** PostgreSQL test database to exercise both backends in the suite.

The app reads local aggregate snapshots and metrics from `health_snapshots/` and `research_output/`. Override the directories with `HEALTH_SNAPSHOT_DIR` and `HEALTH_RESEARCH_DIR`. Build an isolated development image with `docker build -t future-health-dev .`; mount generated data read-only if needed.

```sh
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -p 127.0.0.1:8501:8501 \
  --mount "type=bind,src=$PWD/health_snapshots,dst=/app/health_snapshots,readonly" \
  --mount "type=bind,src=$PWD/research_output,dst=/app/research_output,readonly" future-health-dev
```

## Scheduled ingestion

From the development checkout, run `ops/ingest-daily.sh` with the virtual environment installed. For a daily job on a Linux development host, set a crontab entry such as the one below. Replace the path with the absolute path to this checkout. A cron host configured with mail delivery can send ingestion failures to its operator, and the app also displays the persisted failure marker. Point repeated runs at the same persistent directory and database.

```cron
23 8 * * * /path/to/future-health-predictor/ops/ingest-daily.sh
```

GitHub Actions runs development verification on pushes to `future-health-v2`. GitHub's scheduled workflow trigger requires the workflow on the default branch. Use the development host scheduler while `main` remains on the production revision.

## Local FHIR sandbox

Start the sandbox and app from the same environment so they share an ephemeral bearer token.

```sh
export FHIR_SANDBOX_TOKEN="$(python -c 'import secrets; print(secrets.token_hex(24))')"
python fhir_sandbox.py &
streamlit run app.py --server.address 127.0.0.1
```

Open the FHIR sandbox page, choose a resource, and grant consent for the selected fictional resource. The sandbox exposes fixed read-only resource instances on loopback. The wearable provider interface requires subject-matched consent before accessing observations. A live provider requires an approved OAuth client, user consent, and protected token storage. Production FHIR requires approved credentials, authorization scopes, consent enforcement and revocation, audit logging, and a privacy and security review.

See the [data documentation](docs/data-foundation.md) and [implementation tracker](IMPLEMENTATION_TRACKER.md) for provenance, measured results, and release gates.

## Isolated Streamlit preview

From the `future-health-v2` checkout, run:

```sh
docker compose -f compose.preview.yaml up --build --wait
```

Open `http://127.0.0.1:18501`. The preview binds to loopback and uses an isolated Compose project, a non-root process, a read-only container filesystem, and temporary scratch space. It starts with the bundled public aggregates and needs no credentials, database or FHIR service. To preview refreshed local aggregates, generate them with `python health_data.py` and `python research.py`, then use the read-only data mounts in the Docker command above with host port 18501. Start and stop the loopback preview independently using `docker compose -f compose.preview.yaml down`. CI exercises the preview locally on its runner.

## Streamlit Community Cloud

Use repository `sasikiran060/future-health-predictor`, branch `future-health-v2`, entry point `app.py`, and select **Python 3.11** under Advanced settings. A separate preview should use its own app URL. The existing production app uses branch `main` and requires a separate release decision.

No startup command, writable data directory, database or secrets are required. The app reads the reviewed public release assets checked into `public_data/`. It recovers the same data after hibernation, restart or storage loss. Source dates and bundle status are displayed in the app. The local FHIR sandbox stays disabled without local configuration.

See [Community Cloud deployment and data refresh](docs/community-cloud.md).

## Anatomy and cardiovascular studio

The home view includes a local WebGL human atlas with rotation, zoom and selectable organ isolation. Each educational module opens with its corresponding organ, and the heart module has an interactive fictional vital-sign panel. See [component build, browser verification and asset credits](docs/anatomy-studio.md). The served frontend is included in the repository, so hosted Streamlit needs Python only.

## CSC 533 academic study

The [academic guide](academic/README.md) links to executable notebooks, source references, experiment results, and the project report. The [coverage matrix](CSC533_SYLLABUS_COVERAGE.md) maps the work to course materials.
