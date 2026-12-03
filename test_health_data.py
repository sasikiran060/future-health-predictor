import unittest
from health_data import collect

class IngestionTests(unittest.TestCase):
    def test_valid(self):
        row = dict(locationid="17167", measureid="DIABETES", year="2023", data_value_type="Crude prevalence", stateabbr="IL", data_value="10")
        self.assertEqual(collect(fetch=lambda params: [row]), [row])
        with self.assertRaises(ValueError):
            collect(fetch=lambda params: [row, row])

    def test_empty(self):
        with self.assertRaises(ValueError):
            collect(fetch=lambda params: [])

if __name__ == "__main__":
    unittest.main()
