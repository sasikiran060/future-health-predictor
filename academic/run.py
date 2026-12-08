"""Write aggregate experiment evidence and figures."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.tree import plot_tree

from academic.study import (
    NUMERIC, apriori, classification, exploratory, load, preprocessing, recommend, rules, transactions,
)


def save(fig, directory, name):
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", dpi=130)
    plt.close(fig)


def run(path, directory):
    directory.mkdir(parents=True, exist_ok=True)
    raw, x, y, digest = load(path)
    prepared = preprocessing(raw, x, y)
    records = transactions(x)
    start = perf_counter()
    sets = apriori(records, .1)
    seconds = perf_counter() - start
    evaluation, tree = classification(x, y)
    unsupervised, scaled, projection, assignments = exploratory(x)
    results = dict(sha256=digest, preprocessing=prepared, classification=evaluation,
                   exploration=unsupervised, education=recommend("blood pressure measurement"),
                   patterns=dict(support=.1, confidence=.6, seconds=seconds, n=len(records),
                                 itemsets=[dict(items=items, count=count, support=count / len(records))
                                           for items, count in sorted(sets.items())],
                                 rules=rules(sets, len(records))))
    (directory / "study.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    pd.DataFrame(evaluation["models"]).T.to_csv(directory / "classification.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].hist(x.chol, bins=18)
    axes[0, 0].set(xlabel="Serum cholesterol (mg/dL)", ylabel="Records")
    axes[0, 1].boxplot(x.trestbps)
    axes[0, 1].set(ylabel="Resting blood pressure (mm Hg)", xticks=[])
    axes[1, 0].scatter(x.age, x.thalach, s=12, alpha=.6)
    axes[1, 0].set(xlabel="Age (years)", ylabel="Peak exercise heart rate")
    heat = axes[1, 1].imshow(x[NUMERIC].corr(), vmin=-1, vmax=1, cmap="coolwarm")
    axes[1, 1].set(xticks=range(len(NUMERIC)), xticklabels=NUMERIC,
                   yticks=range(len(NUMERIC)), yticklabels=NUMERIC)
    fig.colorbar(heat, ax=axes[1, 1])
    save(fig, directory, "preprocessing")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, curve in evaluation["curves"].items():
        axes[0].plot(curve["fpr"], curve["tpr"], label=name)
        axes[1].plot(curve["recall"], curve["precision"], label=name)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Held-out precision–recall")
    axes[1].legend(fontsize=7)
    save(fig, directory, "classification")

    fig, ax = plt.subplots(figsize=(17, 8))
    plot_tree(tree[-1], feature_names=tree[0].get_feature_names_out(), filled=True, max_depth=3, ax=ax)
    ax.set_title("Selected decision tree, first four levels")
    save(fig, directory, "tree")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (name, labels) in zip(axes[0], assignments.items()):
        ax.scatter(*projection.T, c=labels, cmap="tab10", s=12)
        ax.set(title=name, xlabel="PC1", ylabel="PC2")
    elbow = unsupervised["elbow"]
    axes[1, 0].plot(list(elbow), list(elbow.values()), marker="o")
    axes[1, 0].set(xlabel="K", ylabel="Within-cluster sum of squares")
    dendrogram(linkage(scaled, method="ward"), truncate_mode="lastp", p=20, ax=axes[1, 1])
    axes[1, 1].set(title="Ward dendrogram (truncated)", ylabel="Merge distance")
    axes[1, 2].axis("off")
    save(fig, directory, "clustering")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--uci-file")
    parser.add_argument("--output", type=Path, default=Path("academic/results"))
    args = parser.parse_args()
    run(args.uci_file, args.output)
