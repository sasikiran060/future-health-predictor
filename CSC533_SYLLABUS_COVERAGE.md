# CSC 533 syllabus coverage

Future Health Predictor · Sasikiran Siddabathula · University of Illinois Springfield · Dr. Peng Kang

The official source mapping follows the course export and its inventory. The local collection has no standalone syllabus or final-project brief. The healthcare implementations and evaluation criteria below are project choices. The applications lecture is a course reference and the documented assigned exercise sequence ends at Ex5-2.

| Module | Official source | Course concept | Baseline implementation | Gap at baseline | Implementation and evidence | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Lecture 1, Ch. 1, Ex0 | KDD and mining tasks | Research and population pages | Traceable lifecycle and questions | [Module 0](academic/notebooks/00-kdd.ipynb), [report](academic/REPORT.md) | Verified |
| 1 | Lectures 2–3, Ch. 2–3, Ex1-1/2 | Cleaning, transformation, exploration | Cleveland validation, scaling and encoding, NHANES sample counts | Missingness, comparisons, plots, selection | [Module 1](academic/notebooks/01-preprocessing.ipynb), [plots](academic/results/preprocessing.png) | Verified |
| 2 | Lectures 4–5, Ch. 4, Ex2-1/2 | Spark DataFrames, Hive ETL and OLAP | CDC aggregation | Executed star schema and SQL analyses | [Module 2](academic/notebooks/02-olap.ipynb), [SQL and results](academic/results/warehouse.json) | Verified with Spark’s embedded Hive catalog |
| 3 | Lectures 6–7, Ch. 6, Ex3-1/2 | Frequent itemsets, Apriori, FP-Growth | None found | Transactions, comparisons, rules | [Module 3](academic/notebooks/03-patterns.ipynb), [pattern output](academic/results/study.json) | Verified; parity on 87 itemsets |
| 4 | Lectures 9–10, Ch. 8 and KNN excerpt, Ex4-1/2 | Binary classification, tree ensembles, neighbors and evaluation | Baseline, logistic regression, random forest and gradient boosting | Five-fold tuning, more estimators, curves and tree/distance demonstrations | [Module 4](academic/notebooks/04-classification.ipynb), [metrics](academic/results/classification.csv) | Verified on 61 held-out records |
| 5 | Lectures 11–12, Ch. 10, Ex5-1/2 | Clustering, silhouette, K-means | None found | Cluster comparisons and visualizations | [Module 5](academic/notebooks/05-clustering.ipynb), [plots](academic/results/clustering.png) | Verified |
| 6 | Applications lecture | Outliers, recommenders and ethics | Research limitations and population caveats | Outlier and educational resource demonstrations | [Module 6](academic/notebooks/06-applications.ipynb), [report](academic/REPORT.md) | Verified; collaborative filtering omitted without interaction data |

The project mapping was checked against searchable text extracted from the eleven lecture decks, eleven exercise PDFs, the eight book readings and the archived applications lecture. The PowerPoint slides were reviewed as text. No slide animation or figure is used as verification evidence.

Project-specific work includes the Cleveland cohort and NHANES sample count, classifier grids and held-out protocol, the isolation forest comparison, the anatomy studio, and the hosted interface. See the [academic report](academic/REPORT.md) for interpretation and the [verification record](academic/VERIFICATION.md) for execution status.
