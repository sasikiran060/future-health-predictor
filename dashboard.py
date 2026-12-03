import os
from urllib.error import URLError

import altair as alt
import pandas as pd
import streamlit as st

from dashboard_data import data_root, load_cdc, load_research, read_json, snapshot_states
from fhir_sandbox import Consent, RESOURCES, read_resource


def select_snapshot():
    states = snapshot_states()
    if not states:
        st.info("CDC population statistics are temporarily unavailable.")
        return None, None, None
    state = st.selectbox("State", states)
    metadata, frame, origin, local_problem = load_cdc(state)
    if not metadata:
        st.warning("A verified CDC snapshot for this state is unavailable.")
    elif local_problem:
        st.warning("The local snapshot could not be verified. Showing the bundled release.")
    return metadata, frame, origin


def freshness(origin, timestamp):
    st.caption(f"{origin} · {timestamp}")


def population_page():
    st.header("Population health")
    st.caption(
        "CDC PLACES models county-level prevalence. Error bars show CDC’s published 95% confidence "
        "intervals for county estimates."
    )
    metadata, frame, origin = select_snapshot()
    if metadata:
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
        freshness(origin, f'CDC {metadata["release"]} release, retrieved {metadata["retrieved_utc"]}')
    nhanes, nhanes_origin = load_research(
        "nhanes.json", {"cycle", "unweighted_sample_age_counts", "retrieved_utc"},
    )
    if nhanes:
        freshness(nhanes_origin, f'NHANES file retrieved {nhanes["retrieved_utc"]}')
        st.subheader(f'NHANES {nhanes["cycle"]} survey sample')
        st.caption("Unweighted participant counts by age. These counts describe the sample.")
        counts = pd.Series(nhanes["unweighted_sample_age_counts"], name="Participants")
        st.bar_chart(counts)
    else:
        st.info("The NHANES summary is temporarily unavailable.")


def status_page():
    st.header("Pipeline status")
    for path in sorted(data_root().glob("failure-??.json")):
        failure = read_json(path)
        if failure:
            st.warning(f'{path.stem[-2:]} ingestion failed ({failure.get("error_type", "error")}) '
                       f'at {failure.get("checked_utc", "an unknown time")}.')
    metadata, _, origin = select_snapshot()
    if metadata:
        a, b, c = st.columns(3)
        a.metric("CDC release", metadata["release"])
        b.metric("County estimates", metadata["rows"])
        c.metric("Missing prevalence", metadata["missing_values"])
        st.write("Serving", origin)
        if "checked_utc" in metadata:
            st.write("Last successful pipeline check", metadata["checked_utc"])
        else:
            st.caption("The bundled release remains available offline. This app does not poll CDC.")
        st.write("Snapshot retrieved", metadata["retrieved_utc"])
        st.write("Source revision", pd.to_datetime(metadata["source_revision"], unit="s", utc=True))
        if "status" in metadata:
            st.write("Pipeline status", metadata["status"])
        st.code(metadata["sha256"])


def research_page():
    st.header("Historical heart disease cohort evaluation")
    st.caption(
        "Historical Cleveland referral cohort. The outcome is recorded angiographic disease "
        "status at assessment. Results describe this cohort and have no external clinical validation."
    )
    evaluation, origin = load_research("evaluation.json", {
        "version", "selected", "validation", "test", "calibration",
        "importance", "subgroups", "evaluated_utc",
    })
    if not evaluation:
        st.info("The historical cohort evaluation is temporarily unavailable.")
        return
    st.write(f'Selected by validation average precision · {evaluation["selected"]}')
    freshness(origin, f'{evaluation["version"]}, evaluated {evaluation["evaluated_utc"]}')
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
    token = os.getenv("FHIR_SANDBOX_TOKEN")
    if not token:
        st.info("The local FHIR sandbox is disabled in this deployment. Population and research pages are available.")
        return
    kind = st.selectbox("FHIR resource type", list(RESOURCES))
    consent = st.checkbox("Allow this session to read the selected fictional resource", key=f"consent_{kind}")
    if st.button("Read fictional resource", disabled=not consent):
        try:
            payload = read_resource(
                kind, Consent("demo", frozenset({f"{kind}.read"})), token,
            )
        except (URLError, OSError, ValueError):
            st.error("Sandbox unavailable or access denied. Check the local server and token.")
        else:
            st.json(payload)
