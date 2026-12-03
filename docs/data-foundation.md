# Future Health 2.0 — data foundation

This development branch preserves the existing application. The first milestone is public aggregate healthcare ingestion, not patient monitoring or clinical prediction.

## Source contract

Start with CDC PLACES county-level public estimates via the Socrata API (dataset identifier to be verified against the current CDC catalog). Record source URL, dataset identifier, release year, retrieval UTC timestamp, schema and content checksum. Preserve published units and uncertainty intervals. Aggregate prevalence is not an individual disease probability.

## Implementation gates

1. Verify the dataset endpoint, license, schema and update cadence.
2. Implement bounded pagination, timeouts, retry/backoff and schema validation.
3. Store versioned snapshots outside the public repository; publish only permitted aggregate outputs.
4. Test duplicate detection, missing values, failed requests and repeat ingestion.
5. Schedule daily checks for new releases; report last successful retrieval and source release separately.
6. Add a read-only research dashboard after ingestion tests pass.

NHANES and UCI clinical datasets are separate historical training candidates; verify licenses, target definitions, cohort limitations and leakage before training. Evaluate with held-out data and document calibration and subgroup limitations. No automatic clinical deployment.

FHIR sandbox integration is a later milestone. Do not ingest identifiable records, credentials or restricted datasets into GitHub or the public Streamlit app. Production patient integrations require authorization, consent, appropriate hosting and security review.

## Existing application safety

Synthetic models and heuristic scores are educational demonstrations, not validated clinical assessments. Correct misleading output, unused inputs, hardcoded clinical values and shared report files before promoting the branch. Preserve the main branch until reviewed and tested.
