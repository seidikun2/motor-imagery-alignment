"""Synthetic WAP repeats, acquisition clocks and recorded score links."""

import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pairing
import pandas as pd


def run(task, start, end, complete=True, **extra):
    return dict(
        subject="synthetic",
        date="2000-01-03",
        task=task,
        start=start,
        end=end,
        complete=complete,
        **extra,
    )


class Pairing(unittest.TestCase):
    def test_inventory_keeps_repeats_and_uses_dates(self):
        catalog = pd.DataFrame(
            [
                {
                    "subject": "test",
                    "date": pd.Timestamp("2000-01-03"),
                    "cohort": cohort,
                    "task": task,
                    "type": task + "1",
                    "relpath": str(i),
                    "inventory_issue": problem,
                }
                for i, (task, cohort, problem) in enumerate(
                    [
                        ("Trn", "study", ""),
                        ("Trn", "study", "identity"),
                        ("BarTrn", "study", ""),
                        ("Trn", "healthy", ""),
                        ("Other", "study", ""),
                    ]
                )
            ]
        )
        rows = pairing.inventory(Path("."), catalog)
        self.assertEqual([r["task"] for r in rows], ["Trn1", "Trn1", "BarTrn1"])
        self.assertEqual([r["conflict"] for r in rows], [False, True, False])
        self.assertEqual({r["date"] for r in rows}, {"2000-01-03"})

    def test_last_complete_per_bar_before_qc(self):
        first = run("Trn7", 1, 3, x=[1], raw_cues=40)
        incomplete = run("Trn1", 4, 5, False, raw_cues=9)
        first_bar = run("BarTrn2", 6, 8)
        failed_qc = run("Trn1", 9, 10, raw_cues=40)
        second_bar = run("BarTrn1", 11, 12)
        future = run("Trn2", 13, 14)
        rows = [future, second_bar, incomplete, failed_qc, first, first_bar]
        expected = [(first_bar, first, "ok"), (second_bar, failed_qc, "ok")]
        self.assertEqual(pairing.select(rows), expected)
        self.assertEqual(pairing.select(reversed(rows)), expected)

    def test_ambiguity_prevents_fallback(self):
        first, bar = run("Trn1", 1, 3), run("BarTrn1", 8, 10)
        for later, reason in [
            (run("Trn1", 4, 6, None), "unknown_train_completeness"),
            (run("Trn2", None, None), "unknown_train_time"),
            (run("Trn2", 4, float("nan")), "unknown_train_time"),
            (run("Trn2", 4, 3), "unknown_train_time"),
            (run("Trn2", 4, 8), "train_bar_overlap"),
            (run("Trn2", 6, 9), "train_bar_overlap"),
            (run("Trn2", 1, 3), "ambiguous_train_order"),
            (run("Trn2", 2, 4), "ambiguous_train_order"),
        ]:
            with self.subTest(later=later):
                self.assertEqual(
                    pairing.select([bar, first, later]), [(bar, None, reason)]
                )
        earlier = run("Trn1", 0, 0.5, None)
        incomplete = run("Trn1", None, None, False)
        self.assertEqual(
            pairing.select([earlier, bar, first, incomplete]), [(bar, first, "ok")]
        )

    def test_missing_or_mixed_inputs(self):
        train = run("Trn2", 3, 5)
        bar = run("BarTrn2", 1, 2)
        self.assertEqual(pairing.select([train]), [])
        self.assertEqual(
            pairing.select([bar, train]), [(bar, None, "no_prior_complete_train")]
        )
        bar["start"] = None
        self.assertEqual(
            pairing.select([bar, train]), [(bar, None, "unknown_bar_time")]
        )
        for extra in ({"subject": "another"}, {"date": "2000-01-04"}):
            with self.assertRaisesRegex(ValueError, "participant"):
                pairing.select([bar, dict(train, **extra)])


def write_report(folder):
    parts = folder / "mi12-relative.parts"
    parts.mkdir()
    salt = bytes(32)
    (parts / "private.key").write_bytes(salt)
    person = "P" + sha256(salt + b"synthetic").hexdigest()[:10]
    audit = pd.DataFrame(
        {
            "record": range(1, 10),
            "person": person,
            "day": [0, 2, 2, 3, 4, 5, 6, 6, 6],
            "task": [
                "Other",
                "Trn1",
                "BarTrn1",
                "Trn1",
                "Trn1",
                "Trn1",
                "Trn1",
                "BarTrn1",
                "BarTrn1",
            ],
            "status": ["Excluded"] + ["OK"] * 6 + ["Repeated"] * 2,
        }
    )
    local = audit.assign(
        subject="synthetic",
        date=pd.Timestamp("2000-01-01") + pd.to_timedelta(audit.day, unit="D"),
    )
    local.to_csv(parts / "private-audit.csv", index=False)
    sheets = {
        "Audit": audit,
        "Run": pd.DataFrame(
            [{"analysis": "Relative QC sensitivity", "covariance": "OAS / trace"}]
        ),
        "Review": pd.DataFrame([{"person": person, "flagged": False}]),
        "Behavior": pd.DataFrame(
            {
                "person": person,
                "day": [2, 3, 3, 4, 5, 6],
                "trn_score_pct": 95,
                "bartrn_score_pct": [62.5, 40, 50, None, 101, 80],
            }
        ),
    }
    data = BytesIO()
    with pd.ExcelWriter(data, engine="xlsxwriter") as book:
        for name, sheet in sheets.items():
            sheet.to_excel(book, sheet_name=name, startrow=1, index=False)
    with ZipFile(folder / "mi12-relative.zip", "w") as archive:
        archive.writestr("Results.xlsx", data.getvalue())
    return parts


class Behavior(unittest.TestCase):
    def test_verified_unique_percentages_and_optional_input(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(pairing.behavior(folder), {})
            parts = write_report(folder)
            self.assertEqual(
                pairing.behavior(folder), {("synthetic", "2000-01-03"): 62.5}
            )
            (parts / "private.key").write_bytes(bytes(range(32)))
            self.assertEqual(pairing.behavior(folder), {})

    def test_date_offset_must_match_private_roster(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            private = write_report(folder) / "private-audit.csv"
            private.write_text(private.read_text().replace("2000-01-03", "2000-02-01"))
            self.assertEqual(pairing.behavior(folder), {})
