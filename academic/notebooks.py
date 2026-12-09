"""Build course notebooks from module descriptions, then optionally execute them."""
import argparse
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
SETUP = """import os
from pathlib import Path
from academic import study

raw, x, y, sha256 = study.load(os.environ.get("CSC533_UCI_FILE"))
print(f"Cleveland SHA-256 {sha256}, source {raw.shape}, predictor rows {len(x)}")"""

MODULES = [
    ("00-kdd", "Knowledge discovery",
     "Describe cohort measurements, explore recurring patterns, and predict recorded angiographic status in retrospective data. "
     "Measure predictive quality by average precision and compare to prevalence under common partitions.",
     """from research import NHANES_URL, nhanes_summary, source_bytes
print("Clean → integrate → select → transform → mine → evaluate → present")
print(y.value_counts().to_dict())
nhanes_summary(source_bytes(os.environ.get("CSC533_NHANES_FILE"), NHANES_URL))["unweighted_sample_age_counts"]"""),
    ("01-preprocessing", "Preprocessing and exploration",
     "Review missing values, duplicates and validation. Fit imputation, scaling, encoding, binning "
     "and supervised selection on development data. Descriptive summaries characterize this cohort.",
     """import pandas as pd
from IPython.display import Image, display
prepared = study.preprocessing(raw, x, y)
display(pd.DataFrame({"missing": prepared["missing"], "type": prepared["attribute_types"]}))
display(pd.DataFrame(prepared["descriptive_statistics"]))
display(Image(filename="academic/results/preprocessing.png"))
{key: value for key, value in prepared.items() if "training" in key}"""),
    ("02-olap", "Spark and Hive OLAP",
     "Integrate visits with age and chest pain dimensions. Grouping IDs distinguish subtotals. "
     "The local Spark embedded Hive catalog owns the managed tables.",
     """from tempfile import TemporaryDirectory
from academic.warehouse import run as warehouse_run
with TemporaryDirectory(prefix="csc533-notebook-") as directory:
    warehouse = warehouse_run(x, directory)
for name, sql in warehouse["queries"].items():
    print(name, sql, warehouse["aggregates"][name][:3])"""),
    ("03-patterns", "Frequent patterns",
     "Each transaction is one Cleveland record. Support is the fraction of records containing "
     "an itemset, confidence is conditional frequency and lift compares confidence to marginal frequency.",
     """from tempfile import TemporaryDirectory
from academic.warehouse import run as warehouse_run
records = study.transactions(x)
itemsets = study.apriori(records, .1)
display(study.rules(itemsets, len(records), .6)[:8])
if "warehouse" not in globals():
    with TemporaryDirectory(prefix="csc533-notebook-") as directory:
        warehouse = warehouse_run(x, directory)
assert len(itemsets) == warehouse["fp_growth"]["matched_itemsets"]
{key: value for key, value in warehouse["fp_growth"].items() if key != "rules"}"""),
    ("04-classification", "Classification",
     "Compare KNN distances, tree impurity/pruning, logistic regression, Gaussian naive Bayes, "
     "bagging via random forests, and gradient boosting against a prevalence baseline. "
     "Select with training cross-validation and evaluate at probability threshold .5 on a held-out split.",
     """import pandas as pd
from IPython.display import Image, display
evaluation, fitted_tree = study.classification(x, y)
print(evaluation["selected"], evaluation["training_example_distances"])
print(evaluation["tree"])
display(pd.DataFrame(evaluation["models"]).T)
display(Image(filename="academic/results/classification.png"))
display(Image(filename="academic/results/tree.png"))"""),
    ("05-clustering", "Clustering",
     "Compare K-Means, Ward clustering, and DBSCAN in standardized measurement space. "
     "PCA provides a two-dimensional view. Silhouette omits DBSCAN noise and uses its assigned subset.",
     """from IPython.display import Image, display
exploration, scaled, projection, assignments = study.exploratory(x)
display(Image(filename="academic/results/clustering.png"))
exploration["clusters"]"""),
    ("06-applications", "Applications and ethics",
     "An unusual observation can be valid. Review flags against source provenance. "
     "The resource catalog uses text similarity. Collaborative filtering requires consented interaction "
     "data. Review sampling bias, privacy and small subgroup sizes before making fairness claims.",
     """exploration, *_ = study.exploratory(x)
display(exploration["outlier_counts"])
display(exploration["outlier_overlap"])
study.recommend("survey weights and population sampling")"""),
]


def build(selected, destination, execute):
    cells = [nbf.v4.new_code_cell(SETUP)]
    for _, title, description, code in selected:
        cells.extend([nbf.v4.new_markdown_cell(f"## {title}\n\n{description}"), nbf.v4.new_code_cell(code)])
    notebook = nbf.v4.new_notebook(cells=cells)
    if execute:
        NotebookClient(notebook, timeout=300, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.write(notebook, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "academic" / "notebooks"
    folder.mkdir(exist_ok=True)
    for module in MODULES:
        build([module], folder / f"{module[0]}.ipynb", args.execute)
        print(module[0], flush=True)
    build(MODULES, folder / "end-to-end.ipynb", args.execute)
    print("end-to-end", flush=True)
