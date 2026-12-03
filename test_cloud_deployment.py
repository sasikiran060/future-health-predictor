import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard_data import ROOT, load_cdc, load_research


class CloudDeploymentTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.cdc = Path(tmp) / "missing-cdc"
        self.research = Path(tmp) / "missing-research"
        self.enterContext(patch.dict(os.environ, {
            "HEALTH_SNAPSHOT_DIR": str(self.cdc),
            "HEALTH_RESEARCH_DIR": str(self.research),
            "FHIR_SANDBOX_TOKEN": "",
        }))
        self.network = self.enterContext(patch(
            "urllib.request.urlopen", side_effect=OSError("Upstream unavailable"),
        ))

    def test_empty_deploy_and_cold_restart_offline(self):
        for _ in range(2):
            st.cache_data.clear()
            app = AppTest.from_file("app.py").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe), 1)
            self.assertTrue(any("NHANES 2017" in s.value for s in app.subheader))
            self.assertTrue(any("CDC 2024 release" in s.value for s in app.caption))
            app.sidebar.radio[0].set_value("Pipeline status").run()
            self.assertFalse(app.exception)
            self.assertTrue(any(s.value == "8160" for s in app.metric))
            app.sidebar.radio[0].set_value("Model evaluation").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("95% bootstrap intervals" in s.value for s in app.subheader))
            app.sidebar.radio[0].set_value("FHIR sandbox").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("disabled in this deployment" in i.value for i in app.info))
            self.assertFalse(app.button)
        self.assertFalse(self.cdc.exists())
        self.assertFalse(self.research.exists())
        self.network.assert_not_called()

    def test_missing_or_corrupt_ephemeral_snapshot_falls_back(self):
        self.cdc.mkdir()
        meta = self.cdc / "latest-IL.json"
        meta.write_text('{"sha256":"invalid"}')
        self.research.mkdir()
        evaluation = self.research / "evaluation.json"
        evaluation.write_text("{broken")
        metadata, data, origin, local_problem = load_cdc("IL")
        self.assertTrue(local_problem)
        self.assertEqual((len(data), origin), (8160, "Bundled release snapshot"))
        self.assertEqual(metadata["state"], "IL")
        bundled, origin = load_research("evaluation.json", {"evaluated_utc"})
        self.assertEqual((bundled["selected"], origin), ("Random Forest", "Bundled release artifact"))
        meta.unlink()
        evaluation.unlink()
        self.cdc.rmdir()
        self.research.rmdir()
        self.assertEqual(len(load_cdc("IL")[1]), 8160)
        self.assertEqual(load_research("nhanes.json", {"rows"})[0]["rows"], 9254)

    def test_bundle_is_small_and_only_contains_public_artifacts(self):
        paths = list(ROOT.iterdir())
        self.assertEqual({p.name for p in paths}, {
            "manifest.json", "places-il.json.gz", "nhanes.json", "evaluation.json",
        })
        self.assertLess(sum(p.stat().st_size for p in paths), 150_000)
        manifest = json.loads((ROOT / "manifest.json").read_bytes())
        self.assertEqual(manifest["cdc"]["dataset"], "swc5-untb")
        _, frame, _, _ = load_cdc("IL")
        self.assertEqual(frame["locationid"].nunique(), 102)
        self.assertTrue(frame["locationid"].str.fullmatch("17[0-9]{3}").all())

    def test_configured_but_unreachable_sandbox(self):
        with patch.dict(os.environ, {"FHIR_SANDBOX_TOKEN": "loopback-test-placeholder"}):
            with patch("dashboard.read_resource", side_effect=ConnectionRefusedError):
                app = AppTest.from_file("app.py").run()
                app.sidebar.radio[0].set_value("FHIR sandbox").run()
                app.checkbox[0].check().run()
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any("Sandbox unavailable" in e.value for e in app.error))
