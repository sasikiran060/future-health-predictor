# Streamlit Community Cloud deployment

Use the Community Cloud deploy form with `sasikiran060/future-health-predictor`, branch `future-health-v2`, entry point `app.py`, and Python **3.11** in advanced settings. Select a separate app URL for any approved preview. The existing production URL points to `main`. Deployment, URL assignment and production promotion are outside the branch CI.

## Startup and recovery

The repository includes a small, checksummed release bundle. On its first session, the app loads Illinois CDC PLACES county estimates (2024 release, 8,160 estimates across 102 counties), an unweighted NHANES 2017–2018 age-band summary, and the historical UCI Cleveland cohort evaluation and confidence intervals. The bundle contains public CDC county estimates and aggregate research statistics. It excludes participant rows, training archives, model binaries, credentials and FHIR data. Local pipeline output can override the corresponding bundle after validation. A missing or unreadable local artifact falls back to the matching bundled asset.

The app makes no upstream data requests and performs no training on the request path. A deployment can serve the packaged release during upstream outages or after ephemeral storage disappears. The browser displays the CDC release and retrieval time, NHANES cycle and retrieval time, and UCI evaluation version and date. The Pipeline Status page distinguishes a bundled release from a local ingestion and reports the upstream revision represented in the data. The bundled release changes when a reviewed refresh is published.

Streamlit caches parsed artifacts in memory, with an eight-entry cap, a one-hour TTL and invalidation by file metadata. The release bundle is below 150 KB, network ingestion and model training run outside the app, and chart data sent to the browser is limited to the selected geography and measure. CI builds an isolated Python 3.11 Docker preview with a 650 MiB memory limit and one CPU, exercises the populated pages without local data directories, and restarts it. Community Cloud quotas can vary. A hosted preview remains the final platform-specific check. [Community Cloud resource documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#app-resources-and-limits)

The FHIR page reports that the local sandbox is disabled when there is no configured token. The public app requires no FHIR credentials. All simulated form inputs are fictional and review outputs are educational.

## Refresh the packaged release

From a development checkout with the Python 3.11 requirements installed:

```sh
python health_data.py
python research.py
python public_data_bundle.py
python -m unittest -v test_cloud_deployment
```

Run the official ingestion and evaluation commands in a controlled environment before building the bundle. Review the artifact digest and provenance changes before publishing an update. The builder checks the source CDC snapshot checksum, exports only approved county fields, and includes an explicit allowlist of aggregate UCI and NHANES output fields. A failed download leaves the reviewed release available. The refresh remains an explicit release step, and a persistent scheduler is a separate operational decision. [Dataset provenance](data-foundation.md)
