import unittest

from anatomy_component import validated_vitals


class AnatomyComponentTests(unittest.TestCase):
    def test_cardio_event_uses_validated_integral_values_only(self):
        event = {"bp": 200, "hr": 40, "chol": 175.0, "cp": "Typical Angina", "nonce": 4}
        self.assertEqual(validated_vitals(event),
                         {"bp": 200, "hr": 40, "chol": 175, "cp": "Typical Angina"})
        for bad in ({**event, "bp": 201}, {**event, "hr": True},
                    {**event, "chol": 200.2}, {**event, "cp": "unknown"},
                    {**event, "bp": float("inf")}, None):
            self.assertIsNone(validated_vitals(bad))
