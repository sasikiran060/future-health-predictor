"""Reproducible CSC 533 experiments on the public Cleveland cohort."""
import hashlib
import io
import json
from itertools import combinations
from math import ceil
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_curve, roc_curve, silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances, manhattan_distances
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier

from research import CATEGORICAL, COLUMNS, NUMERIC, SEED, UCI_URL, cleveland, metrics, source_bytes


def load(path=None):
    payload = source_bytes(path, UCI_URL)
    x, y = cleveland(payload)
    with ZipFile(io.BytesIO(payload)) as archive:
        with archive.open("processed.cleveland.data") as data:
            raw = pd.read_csv(data, names=COLUMNS, na_values="?")
    return raw, x, y, hashlib.sha256(payload).hexdigest()


def split(x, y):
    return train_test_split(x, y, test_size=.2, stratify=y, random_state=SEED)


def preprocessing(raw, x, y):
    train, _, target, _ = split(x, y)
    if not train["age"].gt(0).all():
        raise ValueError("Expected positive ages")
    # The missing legacy fields are excluded from modeling. Demonstrate an
    # alternative median imputation on the training records for vessel count.
    vessels = raw.loc[train.index, ["ca"]]
    imputed = SimpleImputer(strategy="median").fit_transform(vessels)
    numeric = train[NUMERIC]
    standardized = StandardScaler().fit_transform(numeric)
    normalized = MinMaxScaler().fit_transform(numeric)
    discretizer = KBinsDiscretizer(3, encode="ordinal", strategy="uniform")
    discretizer.fit(numeric)
    with np.errstate(divide="ignore", invalid="ignore"):
        selector = SelectKBest(f_classif, k=3).fit(numeric, target)
    return {
        "source_shape": list(raw.shape), "selected_shape": list(x.shape),
        "attribute_types": {**dict.fromkeys(NUMERIC, "numeric"), **dict.fromkeys(CATEGORICAL, "categorical"),
                            "ca": "ordinal", "thal": "categorical", "num": "ordinal outcome"},
        "missing": raw.isna().sum().to_dict(), "exact_duplicates": int(raw.duplicated().sum()),
        "predictor_duplicates_removed": len(raw) - len(x),
        "ca_training_missing_before": int(vessels.isna().sum().iloc[0]),
        "ca_training_missing_after": int(np.isnan(imputed).sum()),
        "descriptive_statistics": x[NUMERIC].describe().to_dict(),
        "pearson_correlation": x[NUMERIC].corr().to_dict(),
        "training_minmax_range": [normalized.min(axis=0).tolist(), normalized.max(axis=0).tolist()],
        "training_z_mean": standardized.mean(axis=0).tolist(),
        "training_z_std": standardized.std(axis=0).tolist(),
        "training_bin_edges": dict(zip(NUMERIC, [edges.tolist() for edges in discretizer.bin_edges_])),
        "training_selected_features": numeric.columns[selector.get_support()].tolist(),
        "training_one_hot_features": OneHotEncoder().fit(train[CATEGORICAL]).get_feature_names_out().tolist(),
    }


def transactions(x):
    age = pd.cut(x["age"], [0, 44, 54, 64, np.inf], labels=["≤44", "45–54", "55–64", "65+"])
    return [frozenset([f"Age {band}", f"Chest pain code {int(cp)}", f"Exercise angina {int(exang)}",
                       f"Fasting glucose flag {int(fbs)}", f"Resting ECG code {int(ecg)}"])
            for band, cp, exang, fbs, ecg in zip(age, x.cp, x.exang, x.fbs, x.restecg)]


def apriori(records, min_support):
    if not records or not 0 < min_support <= 1:
        raise ValueError("Expected records and support in (0, 1]")
    minimum = ceil(min_support * len(records))
    candidates = {(item,) for row in records for item in row}
    found = {}
    while candidates:
        counts = {key: sum(set(key).issubset(row) for row in records) for key in candidates}
        level = {key: count for key, count in counts.items() if count >= minimum}
        found.update(level)
        candidates = set()
        for left, right in combinations(sorted(level), 2):
            if left[:-1] == right[:-1]:
                joined = left + (right[-1],)
                if all(subset in level for subset in combinations(joined, len(left))):
                    candidates.add(joined)
    return found


def rules(itemsets, n, min_confidence=0):
    result = []
    for items, count in sorted(itemsets.items()):
        for size in range(1, len(items)):
            for antecedent in combinations(items, size):
                consequent = tuple(item for item in items if item not in antecedent)
                confidence = count / itemsets[antecedent]
                if confidence >= min_confidence:
                    result.append(dict(antecedent=list(antecedent), consequent=list(consequent),
                                       count=count, support=count / n, confidence=confidence,
                                       lift=confidence * n / itemsets[consequent]))
    return sorted(result, key=lambda row: -row["lift"])


def classification(x, y):
    train, test, train_y, test_y = split(x, y)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = {
        "Prevalence baseline": (DummyClassifier(strategy="prior"), {}),
        "K-nearest neighbors": (KNeighborsClassifier(), {"n_neighbors": [3, 7, 15],
                                                           "metric": ["euclidean", "manhattan", "cosine"]}),
        "Decision tree": (DecisionTreeClassifier(random_state=SEED), {
            "criterion": ["gini", "entropy"], "max_depth": [2, 4, None], "ccp_alpha": [0, .02]}),
        "Logistic regression": (LogisticRegression(max_iter=1000), {"C": [.1, 1, 10]}),
        "Random forest": (RandomForestClassifier(random_state=SEED), {"min_samples_leaf": [1, 5]}),
        "Gradient boosting": (GradientBoostingClassifier(random_state=SEED), {"n_estimators": [50, 100]}),
        "Gaussian naive Bayes": (GaussianNB(), {"var_smoothing": [1e-9, 1e-6]}),
    }
    fits, cv_results = {}, {}
    for name, (estimator, grid) in models.items():
        transform = ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC),
            ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ])
        pipeline = make_pipeline(transform, estimator)
        prefix = pipeline.steps[-1][0]
        search = GridSearchCV(pipeline, {f"{prefix}__{k}": v for k, v in grid.items()},
                              cv=cv, scoring="average_precision", error_score="raise")
        start = perf_counter()
        search.fit(train, train_y)
        fits[name] = search.best_estimator_
        cv_results[name] = {
            "cv_ap_mean": search.best_score_,
            "cv_ap_std": search.cv_results_["std_test_score"][search.best_index_],
            "parameters": search.best_params_, "search_and_refit_seconds": perf_counter() - start,
            "mean_fold_fit_seconds": search.cv_results_["mean_fit_time"][search.best_index_],
        }
    selected = max(list(models)[1:], key=lambda name: cv_results[name]["cv_ap_mean"])
    curves = {}
    for name, model in fits.items():
        start = perf_counter()
        probabilities = model.predict_proba(test)[:, 1]
        seconds = perf_counter() - start
        predicted = probabilities >= .5
        matrix = confusion_matrix(test_y, predicted, labels=[0, 1])
        tn, fp, _, _ = matrix.ravel()
        cv_results[name].update(metrics(test_y, probabilities), accuracy=accuracy_score(test_y, predicted),
                                specificity=float(tn / (tn + fp)), confusion_matrix=matrix.tolist(),
                                inference_seconds=seconds)
        fpr, tpr, _ = roc_curve(test_y, probabilities)
        precision, recall, _ = precision_recall_curve(test_y, probabilities)
        curves[name] = dict(fpr=fpr.tolist(), tpr=tpr.tolist(), precision=precision.tolist(), recall=recall.tolist())
    scaled = StandardScaler().fit_transform(train[NUMERIC])[:2]
    distances = {"euclidean": float(euclidean_distances(scaled)[0, 1]),
                 "manhattan": float(manhattan_distances(scaled)[0, 1]),
                 "cosine_similarity": float(cosine_similarity(scaled)[0, 1])}
    tree = fits["Decision tree"]
    estimator = tree[-1]
    fitted_tree = estimator.tree_
    children = [fitted_tree.children_left[0], fitted_tree.children_right[0]]
    impurity = {"criterion": estimator.criterion, "depth": int(estimator.get_depth()),
                "leaves": int(estimator.get_n_leaves()), "root_impurity": float(fitted_tree.impurity[0])}
    if children[0] >= 0:
        weights = fitted_tree.weighted_n_node_samples[children] / fitted_tree.weighted_n_node_samples[0]
        impurity["root_split_reduction"] = float(fitted_tree.impurity[0] - weights @ fitted_tree.impurity[children])
    return dict(selected=selected, train_rows=len(train), test_rows=len(test), models=cv_results,
                curves=curves, training_example_distances=distances, tree=impurity), tree


def exploratory(x):
    features = x[NUMERIC]
    scaled = StandardScaler().fit_transform(features)
    projection = PCA(2).fit_transform(scaled)
    elbow = {k: KMeans(k, n_init=10, random_state=SEED).fit(scaled).inertia_ for k in range(2, 9)}
    algorithms = {
        "K-Means": KMeans(3, n_init=10, random_state=SEED),
        "Hierarchical (Ward)": AgglomerativeClustering(n_clusters=3),
        "DBSCAN": DBSCAN(eps=1.2, min_samples=8),
    }
    summaries, assignments = {}, {}
    for name, algorithm in algorithms.items():
        labels = algorithm.fit_predict(scaled)
        keep = labels != -1
        groups = features.groupby(labels)
        summaries[name] = dict(counts=groups.size().to_dict(), means=groups.mean().to_dict(),
                               noise=int((~keep).sum()), silhouette=(
                                   float(silhouette_score(scaled[keep], labels[keep]))
                                   if 1 < len(set(labels[keep])) < keep.sum() else None))
        assignments[name] = labels
    summaries["K-Means"]["centroids_scaled"] = algorithms["K-Means"].cluster_centers_.tolist()
    q1, q3 = features.quantile(.25), features.quantile(.75)
    iqr = q3 - q1
    flags = pd.DataFrame({
        "IQR": ((features < q1 - 1.5 * iqr) | (features > q3 + 1.5 * iqr)).any(axis=1),
        "Z-score": (abs(scaled) > 3).any(axis=1),
        "Isolation Forest": IsolationForest(random_state=SEED).fit_predict(scaled) == -1,
        "DBSCAN noise": assignments["DBSCAN"] == -1,
    })
    return dict(elbow=elbow, clusters=summaries, outlier_counts=flags.sum().to_dict(),
                outlier_overlap=(flags.astype(int).T @ flags.astype(int)).to_dict()), scaled, projection, assignments


RESOURCES = [
    ("Heart disease data dictionary", "cardiac features chest pain age exercise ECG", "https://doi.org/10.24432/C52P4X"),
    ("NHANES survey design and analysis", "sampling weights population survey strata", "https://wwwn.cdc.gov/nchs/nhanes/analyticguidelines.aspx"),
    ("MedlinePlus heart diseases", "heart cardiac educational overview disease", "https://medlineplus.gov/heartdiseases.html"),
    ("MedlinePlus blood pressure", "blood pressure hypertension measurement", "https://medlineplus.gov/highbloodpressure.html"),
]


def recommend(query):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(f"{title} {keywords}" for title, keywords, _ in RESOURCES)
    search = vectorizer.transform([query])
    if not search.nnz:
        return []
    scores, indices = NearestNeighbors(metric="cosine").fit(vectors).kneighbors(search, n_neighbors=len(RESOURCES))
    return [dict(title=RESOURCES[i][0], url=RESOURCES[i][2], cosine_similarity=float(1 - distance))
            for distance, i in zip(scores[0], indices[0]) if distance < 1 - 1e-12]
