import unittest

from academic.study import apriori, recommend, rules


class AcademicTests(unittest.TestCase):
    def test_apriori_counts_and_rule_metrics(self):
        rows = [set("abc"), set("ab"), set("ac"), set("b")]
        counts = apriori(rows, .5)
        self.assertEqual(counts, {("a",): 3, ("b",): 3, ("c",): 2, ("a", "b"): 2, ("a", "c"): 2})
        by_pair = {(tuple(rule["antecedent"]), tuple(rule["consequent"])): rule
                   for rule in rules(counts, len(rows), .75)}
        self.assertEqual(set(by_pair), {(("c",), ("a",))})
        rule = by_pair[(("c",), ("a",))]
        self.assertEqual(rule["count"], 2)
        self.assertAlmostEqual(rule["support"], .5)
        self.assertAlmostEqual(rule["confidence"], 1)
        self.assertAlmostEqual(rule["lift"], 4 / 3)

    def test_content_neighbors_and_unknown_query(self):
        self.assertEqual(recommend("blood pressure")[0]["title"], "MedlinePlus blood pressure")
        self.assertEqual(recommend("xyzzynonword"), [])
