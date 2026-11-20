"""Synthetic checks only: never train a model or forecast the real dataset."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.module.common import wape
from src.reexperiment import METHODS, choose, evaluate
from src.notion_results import markdown_blocks, publish


class EvaluationTests(unittest.TestCase):
    def test_pooled_wape_and_ratio_tie_tolerance(self):
        # Mean pointwise percentage errors would give 50%, pooled WAPE is 1%.
        self.assertAlmostEqual(wape(np.array([1., 99.]), np.array([0., 99.])), 1.)
        values = dict.fromkeys(METHODS, 10.)
        values["OLS"] = 10. - 5e-9
        self.assertEqual(choose(values), "Bottom-Up")
        values["OLS"] = 9.
        self.assertEqual(choose(values), "OLS")

    def test_fit_and_apply_both_receive_all_test_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            dates = np.arange(np.datetime64("2023-01-01"), np.datetime64("2023-01-29")).reshape(1, 28)
            levels = {"europe": slice(0, 1), "region": slice(1, 2), "state": slice(2, 3), "airport": slice(3, 4)}
            for level in levels:
                folder = output / "forecasts/fake"
                folder.mkdir(parents=True, exist_ok=True)
                for split in ("test", "validation"):
                    np.savez(folder / f"{level}_{split}.npz", target_dates=dates, channels=np.array([level]),
                             actual=np.full((1, 28, 1), 10.), prediction=np.full((1, 28, 1), 11.))
            index = pd.DataFrame({"origin_date": np.repeat(dates[0, 0], 28), "target_date": dates.ravel(), "lead": np.arange(1, 29)})
            panel = SimpleNamespace(sample_index=index, actual=np.full((28, 4), 10.),
                                    base_forecast=np.full((28, 4), 11.), summing_matrix=np.ones((4, 1)),
                                    level_slices=levels, airport_slice=levels["airport"])
            calls = []

            def fit(params, p, mask):
                self.assertIs(p, panel)
                np.testing.assert_array_equal(mask, np.ones(28, dtype=bool))
                calls.append("fit")
                return {"all": {"OLS": np.eye(4)}}, pd.DataFrame({"n": [28]})

            def apply(params, p, mask, optimal, fixed):
                np.testing.assert_array_equal(mask, np.ones(28, dtype=bool))
                calls.append("apply")
                predictions = {"Base": p.base_forecast.copy()}
                for method in METHODS:
                    predictions[method] = np.full((28, 4), 11.)
                predictions["OLS"][:14] = 10.
                predictions["WLS"][14:] = 10.
                return index, p.actual, predictions, {}

            ctx = SimpleNamespace(output=output, sup=SimpleNamespace(grouped_optimal_projections=fit, method_forecasts=apply), seeds=[2021])
            args = SimpleNamespace(models=["fake"])
            with patch("src.reexperiment.fixed_projections", return_value=({}, {})), patch("src.reexperiment.assemble_panel", return_value=panel):
                result = evaluate(ctx, args)
            self.assertEqual(calls, ["fit", "apply"])
            self.assertEqual(result["status"], "complete")
            metrics = pd.read_csv(output / "overall_metrics.csv").set_index("method")
            self.assertEqual(metrics.loc["Test-best fixed", "best_fixed_method"], "OLS")
            self.assertEqual(metrics.loc["Test-best horizon", "test_wape_pct"], 0.)
            self.assertEqual(metrics.loc["Test-best horizon", "delta_wape_pp"], -10.)
            self.assertIn("Test", (output / "notion_report.md").read_text())


class PublishingTests(unittest.TestCase):
    def test_native_table_conversion(self):
        blocks = markdown_blocks("# Report\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n")
        self.assertEqual(blocks[0]["type"], "heading_1")
        table = blocks[1]["table"]
        self.assertEqual(table["table_width"], 2)
        self.assertEqual(len(table["children"]), 2)

    def test_retry_reuses_remote_markers_without_duplicate_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "notion_report.md").write_text("# Results\n\n" + "\n\n".join(f"line {i}" for i in range(14)))
            remote, sequence = {}, []
            fail_once = [True]

            def children(parent):
                return remote.get(parent, [])

            def request(method, path, body=None):
                parent = path.split("/")[1]
                new = body["children"][0].copy()
                new["id"] = f"block-{len(sequence)}"
                remote.setdefault(parent, []).append(new)
                sequence.append(new)
                if "結果" in str(new):
                    self.fail("Unexpected content")
                # Simulate lost acknowledgement after server accepted a chunk.
                if new["toggle"]["rich_text"][0]["text"]["content"].startswith("결과 1") and fail_once[0]:
                    fail_once[0] = False
                    raise ConnectionError("ack lost")
                return {"results": [new]}

            with patch("src.notion_results.children", side_effect=children), patch("src.notion_results.request", side_effect=request), patch("src.notion_results.time.sleep"):
                with self.assertRaises(ConnectionError):
                    publish(output)
                publish(output)
                count = len(sequence)
                publish(output)
                self.assertEqual(len(sequence), count)
            self.assertEqual(len(sequence), 3)  # one container, two unique chunks
            self.assertTrue(json.loads((output / "notion_publish_receipt.json").read_text())["complete"])


if __name__ == "__main__":
    unittest.main()
