"""Task routing and reporting checks for the paper evaluation entry point."""

import contextlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


PROJECT = Path(__file__).resolve().parents[1]
EVAL_PATH = PROJECT / "smg_metric" / "eval.py"
if not EVAL_PATH.exists():
    EVAL_PATH = Path(__file__).with_name("eval.py")
spec = importlib.util.spec_from_file_location("task_eval_under_test", EVAL_PATH)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class TaskEvaluationTests(unittest.TestCase):
    def test_continuation_uses_only_selected_metrics_and_full_similarity_reference(self):
        api = {
            "similarity": Mock(return_value=SimpleNamespace(
                to_dict=lambda: {"sim_chr": 0.8, "sim_grv": 0.7})),
            "pce_sim": Mock(return_value=0.9),
            "sc_sim": Mock(return_value=1.0),
            "extract_notes": Mock(side_effect=["pred notes", "ref notes"]),
            "pitch_distribution": Mock(side_effect=["ref histogram", "pred histogram"]),
            "histogram_overlap": Mock(return_value=0.6),
        }
        result = evaluation._evaluate_task_pair(
            Path("pred.mid"), Path("trimmed_ref.mid"), "continuation", api,
            similarity_ref_path=Path("full_ref.mid"),
        )
        api["similarity"].assert_called_once_with(Path("pred.mid"), Path("full_ref.mid"))
        api["pce_sim"].assert_called_once_with(Path("pred.mid"), Path("trimmed_ref.mid"))
        api["histogram_overlap"].assert_called_once_with("ref histogram", "pred histogram")
        self.assertEqual(set(result), {"files", "C_bar_level_pairwise", "E_distribution_level"})
        self.assertEqual(set(result["E_distribution_level"]), {"pce_sim", "pd", "sc_sim"})
        summary = evaluation._build_task_summary({"song.mid": result}, "continuation")
        self.assertAlmostEqual(summary["avg"], 0.8)

    def test_chord_does_not_call_onset_or_continuation_metrics(self):
        # Supplying only CA/CS means any accidental extra metric call fails.
        api = {"ca": Mock(return_value=0.8), "cs": Mock(return_value=0.6)}
        result = evaluation._evaluate_task_pair(Path("p"), Path("r"), "chord", api)
        self.assertEqual(set(result), {"files", "D_chord_level_pairwise"})
        self.assertEqual(result["D_chord_level_pairwise"], {"ca": 0.8, "cs": 0.6})

    def test_accompaniment_reports_similarity_not_distance_and_prints_percentages(self):
        api = {"ca": Mock(return_value=0.8), "cs": Mock(return_value=0.7),
               "onset_xor": Mock(return_value=0.1)}
        result = evaluation._evaluate_task_pair(Path("p"), Path("r"), "accompaniment", api)
        self.assertEqual(result["B2_pairwise_rhythmic"], {"os": 0.9})
        summary = evaluation._build_task_summary({"song.mid": result}, "accompaniment")
        self.assertAlmostEqual(summary["avg"], 0.8)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            evaluation._print_task_summary(summary, "accompaniment")
        self.assertIn("CA", output.getvalue())
        self.assertIn("OS", output.getvalue())
        self.assertIn("90.00", output.getvalue())
        self.assertNotIn("onset_xor", output.getvalue())

    def test_table_aligns_long_headers_and_scores(self):
        metrics = (("A_very_long_metric_name", "D_chord_level_pairwise", "ca"),
                   ("CS", "D_chord_level_pairwise", "cs"))
        summary = {"pair_count": 1, "D_chord_level_pairwise": {"ca": 1.0, "cs": 0.1234}, "avg": 0.5617}
        output = io.StringIO()
        with patch.dict(evaluation.TASK_METRICS, {"chord": metrics}):
            with contextlib.redirect_stdout(output):
                evaluation._print_task_summary(summary, "chord")
        rows = [line for line in output.getvalue().splitlines() if line.startswith("|")]
        self.assertEqual(len(rows), 2)
        self.assertEqual([i for i, ch in enumerate(rows[0]) if ch == "|"],
                         [i for i, ch in enumerate(rows[1]) if ch == "|"])
        self.assertEqual(len(rows[0]), len(rows[1]))
        self.assertIn("A_very_long_metric_name", rows[0])
        self.assertIn("100.00", rows[1])
        self.assertIn("12.34", rows[1])

    def test_average_uses_all_songs_and_only_task_metrics(self):
        results = {
            "a": {"D_chord_level_pairwise": {"ca": 0.8, "cs": 0.6}},
            "b": {"D_chord_level_pairwise": {"ca": 0.4, "cs": 0.2}},
        }
        summary = evaluation._build_task_summary(results, "chord")
        self.assertEqual(summary["pair_count"], 2)
        self.assertAlmostEqual(summary["D_chord_level_pairwise"]["ca"], 0.6)
        self.assertAlmostEqual(summary["D_chord_level_pairwise"]["cs"], 0.4)
        self.assertAlmostEqual(summary["avg"], 0.5)
        self.assertEqual(set(summary), {"pair_count", "D_chord_level_pairwise", "avg"})

    def test_missing_cs_weights_are_not_reported_as_zero(self):
        api = {"ca": Mock(return_value=0.8),
               "cs": Mock(side_effect=FileNotFoundError("missing CS weights"))}
        with self.assertRaisesRegex(FileNotFoundError, "missing CS weights"):
            evaluation._evaluate_task_pair(Path("p"), Path("r"), "chord", api)

    def test_nonfinite_score_and_empty_results_fail(self):
        with self.assertRaisesRegex(ValueError, "not finite"):
            evaluation._evaluate_task_pair(Path("p"), Path("r"), "chord", {
                "ca": lambda *args: math.nan, "cs": lambda *args: 0.8,
            })
        with self.assertRaisesRegex(ValueError, "No MIDI pairs"):
            evaluation._build_task_summary({}, "chord")

    def test_auto_task_uses_checkpoint_metadata_instead_of_directory_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pred = root / "misleading_acc_name" / "song_predict"
            pred.mkdir(parents=True)
            checkpoint = root / "weights" / "model" / "checkpoint-1"
            checkpoint.mkdir(parents=True)
            (checkpoint / "music_config.json").write_text(json.dumps({"task_mode": "chord"}))
            (pred.parent / "eval_args.json").write_text(json.dumps({
                "model_name_or_path": "weights/model/checkpoint-1",
            }))
            with patch.object(evaluation, "ROOT", root / "smg_metric"):
                self.assertEqual(evaluation._resolve_task(pred, "auto"), "chord")
                self.assertEqual(evaluation._resolve_task(pred, "continuation"), "continuation")
                (checkpoint / "music_config.json").unlink()
                (checkpoint.parent / "music_config.json").write_text(
                    json.dumps({"task_mode": "accompaniment"}))
                self.assertEqual(evaluation._resolve_task(pred, "auto"), "accompaniment")

    def test_unknown_task_is_not_guessed_from_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Specify --task"):
                evaluation._resolve_task(Path(tmp) / "acc" / "predict", "auto")


if __name__ == "__main__":
    unittest.main()
