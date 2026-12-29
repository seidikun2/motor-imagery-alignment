"""Exercise the private longitudinal extraction with synthetic workbooks."""

import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd
from observations import observations


class ObservationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.hands = pd.DataFrame(
            {
                "dataset": ["stieger", "stieger", "zhou"],
                "participant": "private-key",
                "session": [5, 1, 1],
                "split_bacc": [65, 55, 60],
                "bacc": 99,
                "cursor_pct": [75, 80, None],
                "mu_ipsi_db": 1,
                "mu_contra_db": -3,
                "beta_ipsi_db": -2,
                "beta_contra_db": 0,
            }
        )
        self.legs = pd.DataFrame(
            {
                "person": ["private-A"] * 4 + ["private-B"],
                "task": ["Trn1", "BarTrn1", "Trn1", "Trn1", "BarTrn1"],
                "day": [78, 17, 45, 23, 80],
                "status": ["OK", "OK", "Too few", "OK", "OK"],
                "task_pct": [40, 50, None, 60, 70],
                "late_left": 3,
                "late_right": 5,
                "late_mu_db": [None, 1, None, -2, -1],
                "late_beta_db": [None, 2, None, -3, 0],
                "early_mu_db": 3,
                "early_beta_db": 4,
                "record": "private-key",
            }
        )

    def extract(self):
        for archive, sheet, data in [
            ("extensive", "Visits", self.hands),
            ("mi12-within", "Blocks", self.legs),
        ]:
            book = BytesIO()
            data.to_excel(book, sheet_name=sheet, startrow=1, index=False)
            with ZipFile(self.root / f"{archive}.zip", "w") as z:
                z.writestr("Results.xlsx", book.getvalue())
        return observations(self.root)["visits"]

    def test_split_scores_and_power(self):
        d = self.extract()
        h = d[d.dataset == "Stieger"]
        self.assertEqual(h.visit.tolist(), [1, 5])
        self.assertEqual(h.bacc_pct.tolist(), [55, 65])
        self.assertEqual(h.cursor_pct.tolist(), [80, 75])
        self.assertTrue(h.n_test.isna().all())
        self.assertTrue(h.mu_db.eq(-1).all() and h.mu_lat_db.eq(4).all())
        self.assertTrue(h.beta_db.eq(-1).all() and h.beta_lat_db.eq(-2).all())

    def test_task_local_visit_order_missing_power_and_privacy(self):
        d = self.extract()
        self.assertEqual(len(d), 7)
        self.assertFalse({"participant", "person", "record", "day"} & set(d))
        self.assertNotIn("private", d.to_csv(index=False))
        train = d[d.dataset == "MI-12 training"]
        self.assertEqual(train.visit.tolist(), [1, 2])
        self.assertEqual(train.bacc_pct.tolist(), [60, 40])
        self.assertTrue(train.n_test.eq(8).all())
        self.assertTrue(train.mu_lat_db.isna().all())
        self.assertEqual(train.mu_db.dropna().tolist(), [-2])
        self.assertTrue(train.early_mu_db.eq(3).all())
        bar = d[d.dataset == "MI-12 bar"]
        self.assertTrue(bar.visit.eq(1).all())
        self.assertEqual(bar[bar.bacc_pct == 50].series.item(), train.series.iloc[0])
        self.legs = self.legs.iloc[::-1]
        pd.testing.assert_frame_equal(self.extract(), d)

    def test_reject_ambiguous_visits_and_invalid_scores(self):
        self.legs.loc[0, "day"] = 23
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.extract()
        self.legs.loc[0, "day"] = 78
        self.hands.loc[0, "split_bacc"] = 101
        with self.assertRaisesRegex(ValueError, "balanced accuracy"):
            self.extract()
