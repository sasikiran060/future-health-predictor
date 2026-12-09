"""Read the offline aggregate CSC 533 evidence in Streamlit."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parent / "academic" / "results"


def academic_page():
    st.header("CSC 533 data mining")
    st.caption("Cleveland Heart Disease research cohort. Results are retrospective and educational.")
    study_path = RESULTS / "study.json"
    if not study_path.is_file():
        st.info("Run the academic study to generate the aggregate results.")
        return
    study = json.loads(study_path.read_text())
    module = st.selectbox("Course module", [
        "0 · Knowledge discovery", "1 · Preprocessing", "2 · Warehousing and OLAP",
        "3 · Frequent patterns", "4 · Classification", "5 · Clustering", "6 · Applications",
    ])
    if module.startswith("0"):
        st.write("Clean and validate the source, integrate visits with dimensions, select features, "
                 "transform values, mine patterns and models, evaluate results, and present findings.")
        st.write("Describe the cohort, explore co-occurrence and cluster structure, and compare "
                 "classification of recorded angiographic status on held-out data.")
    elif module.startswith("1"):
        data = study["preprocessing"]
        st.dataframe(pd.DataFrame({"Type": data["attribute_types"], "Missing": data["missing"]}))
        st.dataframe(pd.DataFrame(data["descriptive_statistics"]))
        st.image(str(RESULTS / "preprocessing.png"))
        with st.expander("Training-only transformations"):
            st.json({key: value for key, value in data.items() if "training" in key})
    elif module.startswith("2"):
        path = RESULTS / "warehouse.json"
        if path.is_file():
            data = json.loads(path.read_text())
            query = st.selectbox("OLAP query", list(data["queries"]))
            st.code(data["queries"][query], language="sql")
            st.dataframe(data["aggregates"][query])
        else:
            st.info("Spark and Hive aggregate evidence is unavailable in this build.")
    elif module.startswith("3"):
        patterns = study["patterns"]
        support = st.slider("Minimum support", float(patterns["support"]), 1.0, .10, .01)
        confidence = st.slider("Minimum confidence", 0.0, 1.0, .60, .01)
        st.write("Each transaction represents one Cleveland record. Co-occurrence does not establish causation.")
        st.dataframe([row for row in patterns["itemsets"] if row["support"] >= support])
        # The hosted grid can lower confidence because persisted rules include every antecedent.
        st.dataframe([row for row in patterns["rules"]
                      if row["support"] >= support and row["confidence"] >= confidence])
        path = RESULTS / "warehouse.json"
        if path.is_file():
            comparison = json.loads(path.read_text())["fp_growth"]
            st.write(f"Apriori and Spark FP-Growth agreed on {comparison['matched_itemsets']} itemsets "
                     f"at support {comparison['support']:.0%}.")
    elif module.startswith("4"):
        data = study["classification"]
        st.write(f"Selected by five-fold training average precision: {data['selected']}.")
        st.dataframe(pd.read_csv(RESULTS / "classification.csv", index_col=0))
        st.image(str(RESULTS / "classification.png"))
        st.image(str(RESULTS / "tree.png"))
    elif module.startswith("5"):
        st.write("Clusters describe similarity on five scaled measurements. DBSCAN labels isolated "
                 "observations as noise. Cluster membership has no validated clinical meaning.")
        st.image(str(RESULTS / "clustering.png"))
        st.json(study["exploration"]["clusters"], expanded=False)
    else:
        from academic.study import recommend

        st.subheader("Outlier flags")
        st.dataframe(pd.Series(study["exploration"]["outlier_counts"], name="Flagged records"))
        st.write("A flag can reflect a valid unusual observation or a recording error. Review provenance "
                 "before removing observations.")
        query = st.text_input("Educational resource topic", "blood pressure measurement")
        for item in recommend(query):
            st.link_button(item["title"], item["url"])
        st.subheader("Data mining ethics")
        st.write("Use public data and aggregate displays. Assess sampling bias, fairness and model "
                 "explanations before attributing meaning to model outputs. This historical referral "
                 "cohort cannot establish future risk or broad clinical validity.")
