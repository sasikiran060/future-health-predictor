import secrets
import threading
import unittest
from urllib.error import HTTPError
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from fhir_sandbox import Consent, RESOURCES, WearableObservation, read_resource, read_wearable, sandbox_server
from reports import simulation_pdf
from simulations import MODULES


class DashboardTests(unittest.TestCase):
    @patch("PIL.Image.Image.save", side_effect=AssertionError("Unexpected image encoding"))
    @patch("PIL.Image.open", side_effect=AssertionError("Unexpected image decoding"))
    def test_all_pages_and_simulation_forms(self, image_open, image_save):
        app = AppTest.from_file("app.py").run()
        for page in app.sidebar.radio[0].options:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, page)
        app.sidebar.radio[0].set_value("Educational simulations").run()
        for module in MODULES:
            app.sidebar.selectbox[0].set_value(module).run()
            app.button[0].click().run()
            self.assertFalse(app.exception, module)
            self.assertEqual(app.metric[0].label, "Simulation points")
            self.assertEqual(len(app.get("download_button")), 1)

        image_open.assert_not_called()
        image_save.assert_not_called()

    def test_pdf_bytes(self):
        pdf = simulation_pdf("Kidney", {"GFR (mL/min/1.73m²)": 90}, 0)
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertTrue(pdf.rstrip().endswith(b"%%EOF"))

    def test_fhir_http_and_consent(self):
        token = secrets.token_hex(16)
        with sandbox_server(token, port=0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = server.server_port
            try:
                with self.assertRaises(PermissionError):
                    read_resource("Patient", None, token, port)
                for kind in RESOURCES:
                    consent = Consent("demo", frozenset({f"{kind}.read"}))
                    self.assertEqual(read_resource(kind, consent, token, port)["resourceType"], kind)
                with self.assertRaises(HTTPError) as error:
                    read_resource(kind, consent, secrets.token_hex(16), port)
                self.assertEqual(error.exception.code, 401)
            finally:
                server.shutdown()
                thread.join()

    def test_wearable_scope_and_subject(self):
        record = WearableObservation("steps", 2500, "steps", "2024-01-01T09:00:00Z")

        class Provider:
            def observations(self, subject):
                return (record,)

        consent = Consent("demo", frozenset({"wearable.read"}))
        with self.assertRaises(PermissionError):
            read_wearable(Provider(), "another", consent)
        self.assertEqual(read_wearable(Provider(), "demo", consent), (record,))
