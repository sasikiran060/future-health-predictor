import hashlib
import json
import os
import re
from pathlib import Path
from urllib.error import URLError

import altair as alt
import pandas as pd
import streamlit as st

from fhir_sandbox import Consent, RESOURCES, read_resource

DATA_ROOT = Path(os.getenv("HEALTH_SNAPSHOT_DIR", "health_snapshots"))
RESEARCH_ROOT = Path(os.getenv("HEALTH_RESEARCH_DIR", "research_output"))


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None


def select_snapshot():
    states = sorted(path.stem[7:] for path in DATA_ROOT.glob("latest-??.json"))
    if not states:
        st.info("No CDC snapshot available. Run `python health_data.py` to collect one.")
        return None
    state = st.selectbox("State", states)
    return read_json(DATA_ROOT / f"latest-{state}.json")


def population_page():
    st.header("Population health")
    st.caption(
        "CDC PLACES models county-level prevalence. Error bars show CDC’s published 95% confidence "
        "intervals for county estimates."
    )
    metadata = select_snapshot()
    if metadata:
        digest = metadata["sha256"]
        try:
            if not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError("Bad snapshot checksum")
            payload = (DATA_ROOT / f"{digest}.json").read_bytes()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError("Snapshot checksum mismatch")
            frame = pd.DataFrame(json.loads(payload))
        except (OSError, ValueError):
            st.error("The CDC snapshot could not be verified.")
            return
        measure = st.selectbox("Measure", sorted(frame["measure"].unique()))
        subset = frame[frame["measure"].eq(measure)].copy()
        estimate_type = st.selectbox("Estimate type", sorted(subset["data_value_type"].unique()))
        subset = subset[subset["data_value_type"].eq(estimate_type)].copy()
        for field in ("data_value", "low_confidence_limit", "high_confidence_limit"):
            subset[field] = pd.to_numeric(subset[field], errors="coerce")
        subset = subset.rename(columns={
            "locationname": "County", "data_value": "Prevalence (%)",
            "low_confidence_limit": "Lower 95% CI", "high_confidence_limit": "Upper 95% CI",
            "year": "Survey year",
        })
        counties = sorted(subset["County"].unique())
        selected = st.multiselect("Counties", counties, default=counties[:12])
        subset = subset[subset["County"].isin(selected)]
        base = alt.Chart(subset).encode(y=alt.Y("County:N", sort="-x"))
        bars = base.mark_bar(color="#157e75").encode(
            x=alt.X("Prevalence (%):Q", scale=alt.Scale(domain=[0, 100])),
            tooltip=["County", "Prevalence (%)", "Lower 95% CI", "Upper 95% CI", "Survey year"],
        )
        intervals = base.mark_rule(color="#273a49", strokeWidth=2).encode(
            x="Lower 95% CI:Q", x2="Upper 95% CI:Q",
        )
        st.altair_chart(bars + intervals, width="stretch")
        st.dataframe(subset[["County", "Prevalence (%)", "Lower 95% CI", "Upper 95% CI", "Survey year"]],
                     hide_index=True)
        st.caption(f'CDC dataset {metadata["dataset"]} · {metadata["release"]} release')
    nhanes = read_json(RESEARCH_ROOT / "nhanes.json")
    if nhanes:
        st.subheader(f'NHANES {nhanes["cycle"]} survey sample')
        st.caption("Unweighted participant counts by age. These counts describe the sample.")
        counts = pd.Series(nhanes["unweighted_sample_age_counts"], name="Participants")
        st.bar_chart(counts)


def status_page():
    st.header("Pipeline status")
    for path in sorted(DATA_ROOT.glob("failure-??.json")):
        failure = read_json(path)
        st.error(f'{path.stem[-2:]} ingestion failed ({failure["error_type"]}) at {failure["checked_utc"]}.')
    metadata = select_snapshot()
    if metadata:
        a, b, c = st.columns(3)
        a.metric("CDC release", metadata["release"])
        b.metric("County estimates", metadata["rows"])
        c.metric("Missing prevalence", metadata["missing_values"])
        st.write("Last successful check", metadata["checked_utc"])
        st.write("Snapshot retrieved", metadata["retrieved_utc"])
        st.write("Source revision", pd.to_datetime(metadata["source_revision"], unit="s", utc=True))
        st.write("Status", metadata["status"])
        st.code(metadata["sha256"])


def research_page():
    st.header("Historical heart disease cohort evaluation")
    st.caption(
        "Historical Cleveland referral cohort. The outcome is recorded angiographic disease "
        "status at assessment. Results describe this cohort and have no external clinical validation."
    )
    evaluation = read_json(RESEARCH_ROOT / "evaluation.json")
    if not evaluation:
        st.info("Run `python research.py` to generate cohort evaluation artifacts.")
        return
    st.write(f'Selected by validation average precision · {evaluation["selected"]}')
    st.caption(evaluation["version"])
    validation, test, explain = st.tabs(["Validation", "Held-out test", "Explainability"])
    for tab, split in ((validation, "validation"), (test, "test")):
        with tab:
            st.dataframe(pd.DataFrame(evaluation[split]).T.round(3))
            st.caption("Precision, recall and F1 use a fixed 0.5 research threshold. Average precision summarizes the precision–recall curve.")
            if split == "test" and "test_discrimination_ci_95" in evaluation:
                st.subheader("Selected model’s 95% bootstrap intervals")
                st.dataframe(pd.DataFrame(evaluation["test_discrimination_ci_95"]).T.round(3))
                st.caption("Intervals describe sampling variability within this split, conditional on its class counts and the fitted model.")
    with explain:
        st.subheader("Calibration on the held-out test split")
        plot = pd.DataFrame(evaluation["calibration"])
        st.line_chart(plot, x="Mean predicted", y="Observed fraction")
        st.subheader("Permutation importance")
        st.caption("Change in average precision after shuffling a feature. Correlated features can share importance.")
        st.bar_chart(pd.Series(evaluation["importance"], name="Mean decrease in average precision"))
        st.subheader("Recorded-sex subgroups")
        st.dataframe(pd.DataFrame(evaluation["subgroups"]).T)
        st.caption("Metrics are suppressed for groups under 20 records or with a single outcome class.")
    with st.expander("Evaluation provenance"):
        fields = (
            "source", "input_mode", "sha256", "model_sha256", "seed", "source_rows",
            "unique_predictor_rows", "split_sizes", "evaluated_utc",
        )
        st.json({key: evaluation[key] for key in fields if key in evaluation})


def interoperability_page():
    st.header("FHIR R4 sandbox")
    kind = st.selectbox("FHIR resource type", list(RESOURCES))
    consent = st.checkbox("Allow this session to read the selected fictional resource", key=f"consent_{kind}")
    if st.button("Read fictional resource", disabled=not consent):
        try:
            payload = read_resource(
                kind, Consent("demo", frozenset({f"{kind}.read"})), os.getenv("FHIR_SANDBOX_TOKEN"),
            )
        except (URLError, OSError, ValueError):
            st.error("Sandbox unavailable or access denied. Check the local server and token.")
        else:
            st.json(payload)
