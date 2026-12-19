"""Command-line scheduling and safeguards."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import call, patch

from mi_alignment.__main__ import main


class CombinedRun(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "data"
        self.root.mkdir()
        self.output = self.root.parent / "study.zip"
        self.simulation = self.root.parent / "study-simulation.zip"
        self.args = [
            "--simulate",
            "--data",
            str(self.root),
            "--output",
            str(self.output),
        ]

    @patch("mi_alignment.__main__.run")
    def test_limit_applies_only_to_real_data(self, run):
        main(self.args + ["--limit", "3"])
        self.assertEqual(
            run.call_args_list,
            [
                call(self.simulation, None, 6, False),
                call(self.output, self.root, 3, False),
            ],
        )

    @patch("mi_alignment.__main__.run")
    def test_preflight(self, run):
        for path in (self.output, self.simulation):
            path.write_bytes(b"existing")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(self.args)
            run.assert_not_called()
            self.assertEqual(path.read_bytes(), b"existing")
            path.unlink()

    @patch("mi_alignment.__main__.run")
    def test_single_modes_and_invalid_limits(self, run):
        main(["--simulate", "--output", str(self.output)])
        run.assert_called_once_with(self.output, None, 6, False)
        run.reset_mock()
        main(self.args[1:])
        run.assert_called_once_with(self.output, self.root, 25, False)
        run.reset_mock()
        for args in (
            [],
            ["--simulate", "--limit", "2"],
            self.args + ["--limit", "26"],
            self.args + ["--limit", "0"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
        run.assert_not_called()

    @patch("mi_alignment.__main__.run")
    def test_encrypted_archive_stops_before_simulation(self, run):
        import zipfile

        (self.root / "edf_files.zip").touch()
        member = zipfile.ZipInfo("edf_files/sub-001_ses-01_task-motorimagery_eeg.edf")
        member.flag_bits = 1
        errors = io.StringIO()
        with patch("mi_alignment.data.zipfile.ZipFile") as archive:
            archive.return_value.__enter__.return_value.infolist.return_value = [member]
            with redirect_stderr(errors), self.assertRaises(SystemExit):
                main(self.args)
        self.assertIn("Encrypted edf_files.zip", errors.getvalue())
        run.assert_not_called()

    def test_no_primary_pairs_preserves_diagnostics(self):
        from mi_alignment.report import verify

        with self.assertRaisesRegex(SystemExit, "No primary pairs.*source_missing_edf"):
            main(self.args[1:] + ["--limit", "1"])
        result = verify(self.output)
        self.assertEqual(int(result["days"]), 0)
        self.assertFalse(result.get("estimate"))
