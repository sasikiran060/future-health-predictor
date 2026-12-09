# Future Health Predictor · Draft project report

Sasikiran Siddabathula · CSC 533 Data Mining · University of Illinois Springfield · Dr. Peng Kang

## Questions and methods

1. What changed between source inspection and model-ready data? Audit source dimensions, missingness, duplicate predictors, and valid outcome codes. The 303 Cleveland source records yielded 303 distinct predictor records. Vessel counts were missing in four source records and thallium codes in two. Both fields were excluded from the classifier, and the preprocessing exercise separately demonstrates training-only median imputation for vessel counts.
2. What characteristics co-occur and how does cohort composition change when we slice an age-by-chest-pain cube? Build one transaction per Cleveland record and keep all counts at the cohort level. Integrate visit facts into Spark SQL with age and chest pain dimensions. The fact grain is one deduplicated cohort record. The dimension keys are integer age and chest pain code.
3. How well do model families classify recorded angiographic outcomes under a common evaluation? Use seed 42, an 80/20 stratified split, and five stratified development folds. Fit encoders and scalers inside each CV pipeline. Select hyperparameters and the model family by development average precision, refit on all 242 development records, then evaluate on 61 held-out records. Thresholded metrics use 0.5.
4. How stable is the apparent grouping under different clustering assumptions? Standardize five numeric features and compare centroid, Ward and density-based partitions. PCA displays the same measurements in two dimensions, and outlier methods operate on the full numeric representation. This is an exploratory comparison of three configurations, with no external clinical validation.

## Results

[Classification table](results/classification.csv) · [ROC and precision–recall](results/classification.png) · [Decision tree](results/tree.png) · [Exploration plots](results/preprocessing.png) · [Clustering plots](results/clustering.png)

Logistic regression had the highest mean development average precision, 0.8533 ± 0.0333. Its held-out average precision was 0.9462 and ROC-AUC was 0.9589, compared with 0.4590 and 0.5000 for the prevalence baseline. At threshold 0.5 the confusion matrix was 30 true negatives, 3 false positives, 4 false negatives and 24 true positives. Reported fold variation describes the chosen grid setting. It is not a confidence interval or a nested estimate of pipeline generalization.

[Study results and rules](results/study.json) · [Executed Hive SQL and aggregates](results/warehouse.json)

Apriori and FP-Growth agreed on all 87 itemsets at 10% minimum support. Apriori produced 84 rules at 60% minimum confidence with unrestricted consequent size. Spark rule generation uses singleton consequents. The itemset parity check compares the complete itemset-to-count mappings. The Apriori pass inside the Spark comparison took 0.014 seconds and Spark took 2.087 seconds for fitting and collecting itemsets on this small input. The Spark timing excludes session startup and Hive ETL.

Of 70 cohort records in the 55–64 age band with chest pain code 4, 44 had recorded exercise-induced angina. Confidence was 0.629, support was 0.145 and lift was 1.924. The categories refer to different observations and co-occurrence does not establish causation.

K-Means silhouette was 0.229 and Ward silhouette was 0.177. DBSCAN assigned 218 and 8 observations to two clusters and flagged 77 as noise. Its 0.236 silhouette uses only the 226 assigned observations, so compare scores alongside the retained sample. K-Means favors compact groups, Ward is sensitive to feature scale and merge history, and DBSCAN is sensitive to density settings. IQR, Z-score, Isolation Forest and DBSCAN flagged 19, 9, 39 and 77 records respectively. The overlap matrix shows where methods agreed. Isolation Forest used its default contamination rule.

## Ethics and limitations

The Cleveland cohort is small, historical and referral-based. The endpoint is retrospective angiographic status. It provides no prospective validation or proof of clinical utility. Feature values can reflect care pathways. A high held-out score on 61 records does not establish external validity, subgroup fairness or well-calibrated patient risk. Publish aggregates, retain data provenance, and distinguish coding errors from plausible extreme values before exclusions. Tree splits and feature associations describe how this dataset informs an algorithm and cannot establish physiological mechanisms.

The recommender uses TF-IDF and cosine nearest neighbors on a curated educational catalog. Collaborative filtering was omitted because the project has no legitimate user-item interaction data. The NHANES output describes sample composition and makes no survey-weighted national estimates.

## Presentation outline

1. Problem statement, Cleveland and NHANES, and the KDD lifecycle.
2. Preprocessing audit, training-only transformations and held-out split.
3. Spark ETL, star schema, CUBE and drill-down results.
4. Apriori and FP-Growth parity, timing and one rule interpretation.
5. Classifier selection, baseline, confusion matrix and evaluation curves.
6. Clustering and outlier overlap, with a PCA view and dendrogram.
7. Educational resource demo, ethics, clinical limits and reproduction.
