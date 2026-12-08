"""Local Spark ETL, Hive-backed tables, and FP-Growth."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from pyspark.ml.fpm import FPGrowth
from pyspark.sql import SparkSession, functions as F

from academic.study import apriori, load, transactions

QUERIES = {
    "group_by": "SELECT age_band, COUNT(*) n FROM cohort GROUP BY age_band ORDER BY age_band",
    "rollup": """SELECT age_band, pain_code, GROUPING_ID() subtotal, COUNT(*) n
        FROM cohort GROUP BY ROLLUP(age_band, pain_code) ORDER BY subtotal, age_band, pain_code""",
    "cube": """SELECT age_band, pain_code, GROUPING_ID() subtotal, COUNT(*) n
        FROM cohort GROUP BY CUBE(age_band, pain_code) ORDER BY subtotal, age_band, pain_code""",
    "grouping_sets": """SELECT age_band, pain_code, GROUPING_ID() subtotal, COUNT(*) n
        FROM cohort GROUP BY GROUPING SETS ((age_band), (pain_code), ())
        ORDER BY subtotal, age_band, pain_code""",
    "slice": "SELECT age_band, COUNT(*) n FROM cohort WHERE pain_code = 4 GROUP BY age_band ORDER BY age_band",
    "dice": """SELECT age_band, pain_code, COUNT(*) n FROM cohort
        WHERE pain_code IN (3, 4) AND age_band IN ('45–54', '55–64')
        GROUP BY age_band, pain_code ORDER BY age_band, pain_code""",
    "drill_down": """SELECT age_band, age, COUNT(*) n FROM cohort
        WHERE age_band = '55–64' GROUP BY age_band, age ORDER BY age""",
    "pivot": """SELECT * FROM (SELECT age_band, pain_code FROM cohort) PIVOT
        (COUNT(*) FOR pain_code IN (1, 2, 3, 4)) ORDER BY age_band""",
}


def run(x, workspace, support=.1, confidence=.6):
    workspace = Path(workspace).resolve()
    spark = (SparkSession.builder.master("local[2]").appName("CSC533 Cleveland")
             .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "2")
             .config("spark.sql.warehouse.dir", str(workspace / "warehouse"))
             .config("spark.hadoop.javax.jdo.option.ConnectionURL",
                     f"jdbc:derby:{workspace / 'metastore'};create=true")
             .config("spark.driver.extraJavaOptions", f"-Dderby.stream.error.file={workspace / 'derby.log'}")
             .enableHiveSupport().getOrCreate())
    try:
        rows = [(int(i), int(age), int(cp), float(bp)) for i, (age, cp, bp) in
                enumerate(zip(x.age, x.cp, x.trestbps))]
        source = spark.createDataFrame(rows, ["record_id", "age", "pain_code", "resting_bp"])
        age_dim = source.select("age").distinct().withColumn(
            "age_band", F.when(F.col("age") <= 44, "≤44").when(F.col("age") <= 54, "45–54")
            .when(F.col("age") <= 64, "55–64").otherwise("65+"))
        pain_dim = spark.createDataFrame([(1, "Typical angina"), (2, "Atypical angina"),
                                         (3, "Non-anginal pain"), (4, "Asymptomatic")],
                                        ["pain_code", "pain_label"])
        for name, table in {"fact_visit": source, "dim_age": age_dim, "dim_pain": pain_dim}.items():
            table.write.mode("overwrite").format("hive").saveAsTable(name)
        joined = spark.table("fact_visit").join(spark.table("dim_age"), "age").join(
            spark.table("dim_pain"), "pain_code")
        assert joined.count() == len(x)
        joined.createOrReplaceTempView("cohort")
        results = {name: [row.asDict() for row in spark.sql(sql).collect()] for name, sql in QUERIES.items()}
        records = transactions(x)
        start = perf_counter()
        expected = apriori(records, support)
        apriori_seconds = perf_counter() - start
        tx = spark.createDataFrame([(sorted(items),) for items in records], ["items"])
        start = perf_counter()
        fp = FPGrowth(minSupport=support, minConfidence=confidence, numPartitions=2).fit(tx)
        actual = {tuple(sorted(row.items)): row.freq for row in fp.freqItemsets.collect()}
        spark_seconds = perf_counter() - start
        assert actual == expected, "FP-Growth and Apriori itemsets differ"
        return dict(catalog=spark.conf.get("spark.sql.catalogImplementation"), spark_version=spark.version,
                    queries=QUERIES, aggregates=results, fp_growth={
                        "matched_itemsets": len(actual), "support": support, "confidence": confidence,
                        "apriori_seconds": apriori_seconds, "spark_seconds": spark_seconds,
                        "rules": sorted([row.asDict() for row in fp.associationRules.collect()],
                                        key=lambda row: (-row["lift"], row["antecedent"], row["consequent"])),
                    })
    finally:
        spark.stop()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--uci-file")
    parser.add_argument("--output", type=Path, default=Path("academic/results/warehouse.json"))
    args = parser.parse_args()
    _, x, _, digest = load(args.uci_file)
    with TemporaryDirectory(prefix="csc533-spark-") as directory:
        results = run(x, directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(results, sha256=digest), indent=2) + "\n")
