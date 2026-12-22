"""Evaluate the objective metrics used in the DID paper.

Run from the project root:
    python smg_metric/eval.py PRED REF result.json --task continuation --max-bars 32
    python smg_metric/eval.py PRED REF result.json --task chord --max-bars 32
    python smg_metric/eval.py PRED REF result.json --task accompaniment --max-bars 32

When --task is omitted, read the task from the inference run's eval_args.json
and saved model configuration. For external baseline outputs, specify --task.

Continuation: SimPCE, SimChr, SimGrv, PD, SimSC, Avg.
Chord-conditioned generation: CA, CS, Avg.
Accompaniment: CA, CS, OS (= 1 - onset XOR distance), Avg.

JSON retains the existing section names for selected metrics and stores 0-1
scores. The terminal prints percentages in paper-table order. Avg is the
arithmetic mean of the task's metric means. Existing full-metric helper
functions remain available to analysis scripts that import them directly.
"""

from __future__ import annotations


import argparse
import json
import math
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SINGLE_QUALITY_KEYS = [
    "pce",
    "ebr",
    "sc",
    "pisr",
    "polyphony",
    "polyphony_rate",
    "pitch_range",
    "n_pitches_used",
    "n_pitch_classes_used",
    "emr",
    "pe",
    "dpc",
    "ook",
]
NOTE_LEVEL_KEYS = ["note_f1", "notei_f1", "mel_f1", "i_iou", "ver"]
PAIR_RHYTHMIC_KEYS = ["onset_xor", "note_overlap"]
BAR_LEVEL_KEYS = ["sim_chr", "sim_grv"]
CHORD_LEVEL_KEYS = ["ca", "cs"]
DIST_KEYS = ["pd", "dd", "sc_sim", "pce_sim", "gsc"]
ADV_KEYS = [
    "kl_duration",
    "kl_ioi",
    "kl_pitch",
    "oa_duration",
    "oa_ioi",
    "oa_pitch_range",
    "oa_density",
    "ci_precision",
    "ci_recall",
    "ci_f1",
    "cts",
    "cr_pred",
    "cr_ref",
    "recon_acc",
]
STRUCT_SINGLE_KEYS = ["che", "ngram_div"]
STRUCT_PAIR_KEYS = ["melody_match", "tonal_dist"]
RHYTHMIC_SINGLE_KEYS = [
    "mean_ioi",
    "rhythmic_intensity",
    "rhythmic_density",
    "voice_number",
    "gs",
]
_WINDOWS_UNSAFE_CHARS = '<>:"/\\|?*'

# (terminal label, JSON section, JSON key), in the paper's table order.
TASK_METRICS = {
    "continuation": (
        ("SimPCE", "E_distribution_level", "pce_sim"),
        ("SimChr", "C_bar_level_pairwise", "sim_chr"),
        ("SimGrv", "C_bar_level_pairwise", "sim_grv"),
        ("PD", "E_distribution_level", "pd"),
        ("SimSC", "E_distribution_level", "sc_sim"),
    ),
    "chord": (
        ("CA", "D_chord_level_pairwise", "ca"),
        ("CS", "D_chord_level_pairwise", "cs"),
    ),
    "accompaniment": (
        ("CA", "D_chord_level_pairwise", "ca"),
        ("CS", "D_chord_level_pairwise", "cs"),
        ("OS", "B2_pairwise_rhythmic", "os"),
    ),
}


def _resolve_task(pred_dir: Path, requested_task: str) -> str:
    """Use an explicit task or the inference run's saved model configuration."""
    if requested_task != "auto":
        return requested_task

    args_path = pred_dir.parent / "eval_args.json"
    if args_path.is_file():
        run_args = json.loads(args_path.read_text(encoding="utf-8"))
        task = run_args.get("task_mode")
        if task in TASK_METRICS:
            return task
        checkpoint = run_args.get("model_name_or_path")
        if checkpoint:
            checkpoint = Path(checkpoint)
            if not checkpoint.is_absolute():
                checkpoint = ROOT.parent / checkpoint
            if checkpoint.suffix == ".bin":
                checkpoint = checkpoint.parent
            for config_path in (
                checkpoint / "music_config.json",
                checkpoint / "train_args_backup.json",
                checkpoint.parent / "music_config.json",
                checkpoint.parent / "train_args_backup.json",
            ):
                if config_path.is_file():
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                    task = config.get("task_mode")
                    if task in TASK_METRICS:
                        return task
    raise ValueError(
        "Cannot determine the task from the saved inference configuration. "
        "Specify --task continuation, --task chord, or --task accompaniment."
    )


def _import_task_metrics_api(task: str) -> dict[str, Any]:
    """Import only the metric implementations needed by this task."""
    try:
        if task == "continuation":
            from smg_metrics._io import extract_notes3
            from smg_metrics._stats import histogram_overlap
            from smg_metrics.distribution import _pce_sim, _pitch_distribution, _sc_sim
            from smg_metrics.similarity import compute_all as similarity_eval

            return {
                "similarity": similarity_eval,
                "pce_sim": _pce_sim,
                "sc_sim": _sc_sim,
                "extract_notes": extract_notes3,
                "pitch_distribution": _pitch_distribution,
                "histogram_overlap": histogram_overlap,
            }

        from smg_metrics.chord_accuracy import compute_ca
        from smg_metrics.chord_similarity import clear_cs_model_cache, compute_cs

        api = {"ca": compute_ca, "cs": compute_cs, "clear_cs_model_cache": clear_cs_model_cache}
        if task == "accompaniment":
            from smg_metrics.rhythmic import onset_xor_distance

            api["onset_xor"] = onset_xor_distance
        return api
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"Missing dependency: {exc.name}. Install the project dependencies before running eval.py."
        ) from exc


def _evaluate_task_pair(
    pred_path: Path,
    ref_path: Path,
    task: str,
    api: dict[str, Any],
    similarity_ref_path: Path | None = None,
) -> dict[str, Any]:
    """Compute only the paper metrics, using the existing metric formulas."""
    result: dict[str, Any] = {"files": {"pred": str(pred_path), "ref": str(ref_path)}}
    if task == "continuation":
        similarity = api["similarity"](
            pred_path, similarity_ref_path if similarity_ref_path is not None else ref_path
        ).to_dict()
        result["C_bar_level_pairwise"] = _pick(similarity, ["sim_chr", "sim_grv"])
        pred_notes = api["extract_notes"](pred_path)
        ref_notes = api["extract_notes"](ref_path)
        result["E_distribution_level"] = {
            "pce_sim": api["pce_sim"](pred_path, ref_path),
            "pd": api["histogram_overlap"](
                api["pitch_distribution"](ref_notes), api["pitch_distribution"](pred_notes)
            ),
            "sc_sim": api["sc_sim"](pred_path, ref_path),
        }
    else:
        # Missing CS weights/dependencies must report an error, not a fabricated zero.
        result["D_chord_level_pairwise"] = {
            "ca": api["ca"](pred_path, ref_path),
            "cs": api["cs"](pred_path, ref_path),
        }
        if task == "accompaniment":
            result["B2_pairwise_rhythmic"] = {"os": 1.0 - api["onset_xor"](pred_path, ref_path)}

    for label, section, key in TASK_METRICS[task]:
        value = float(result[section][key])
        if not math.isfinite(value):
            raise ValueError(f"{label} is not finite for {pred_path.name}.")
        result[section][key] = value
    return result


def _build_task_summary(results: dict[str, dict[str, Any]], task: str) -> dict[str, Any]:
    if not results:
        raise ValueError("No MIDI pairs were successfully evaluated; no score report was written.")
    summary: dict[str, Any] = {"pair_count": len(results)}
    scores = []
    for _, section, key in TASK_METRICS[task]:
        values = [item[section][key] for item in results.values()]
        mean = sum(values) / len(values)
        summary.setdefault(section, {})[key] = mean
        scores.append(mean)
    summary["avg"] = sum(scores) / len(scores)
    return summary


def _print_task_summary(summary: dict[str, Any], task: str) -> None:
    columns = [label for label, _, _ in TASK_METRICS[task]] + ["Avg"]
    values = [summary[section][key] for _, section, key in TASK_METRICS[task]] + [summary["avg"]]
    print(f"\nTask: {task} | evaluated pairs: {summary['pair_count']} | scores (%), higher is better")
    formatted = [f"{100.0 * value:.2f}" for value in values]
    widths = [max(len(label), len(value)) for label, value in zip(columns, formatted)]
    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    print(border)
    print("| " + " | ".join(label.rjust(width) for label, width in zip(columns, widths)) + " |")
    print(border)
    print("| " + " | ".join(value.rjust(width) for value, width in zip(formatted, widths)) + " |")
    print(border)


def _import_metrics_api() -> dict[str, Any]:
    try:
        from smg_metrics import (
            advanced_eval,
            clear_cs_model_cache,
            distribution_eval,
            pair_eval,
            pair_eval_structural,
            single_file,
            single_file_rhythmic,
            single_file_structural,
        )
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"Missing dependency: {exc.name}. Install the project dependencies before running eval.py."
        ) from exc

    return {
        "advanced_eval": advanced_eval,
        "clear_cs_model_cache": clear_cs_model_cache,
        "distribution_eval": distribution_eval,
        "pair_eval": pair_eval,
        "pair_eval_structural": pair_eval_structural,
        "single_file": single_file,
        "single_file_rhythmic": single_file_rhythmic,
        "single_file_structural": single_file_structural,
    }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _pick(metrics: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {key: metrics[key] for key in keys if key in metrics}


def _mean_metric_dict(metric_dicts: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    summary: dict[str, float] = {}
    for key in keys:
        values = []
        for item in metric_dicts:
            value = item.get(key)
            if isinstance(value, (int, float)):
                value = float(value)
                if math.isfinite(value):
                    values.append(value)
        summary[key] = sum(values) / len(values) if values else float("nan")
    return summary


def _default_output_path(pred_dir: Path) -> Path:
    return pred_dir.parent / f"{pred_dir.name}_results.json"


def _resolve_output_path(pred_dir: Path, output: str | None) -> Path:
    if output is None:
        return _default_output_path(pred_dir)

    output_path = Path(output)
    if output_path.suffix.lower() == ".json":
        return output_path

    output_path.mkdir(parents=True, exist_ok=True)
    return output_path / _default_output_path(pred_dir).name


def _match_key(filename: str) -> str:
    return "".join("_" if ch in _WINDOWS_UNSAFE_CHARS else ch for ch in filename).lower()


def _ticks_per_bar(midi: Any) -> int:
    """Reuse the project's first-time-signature bar-length convention."""
    ts = midi.time_signature_changes[0] if midi.time_signature_changes else None
    # numerator = int(ts.numerator) if ts else 4
    # denominator = int(ts.denominator) if ts else 4
    numerator = 4
    denominator = 4
    return max(1, int(round(numerator * midi.ticks_per_beat * 4 / denominator)))


def _trim_midi_to_bars(src_path: Path, dst_path: Path, max_bars: int) -> None:
    """Trim a MIDI file to the first ``max_bars`` bars and write it to ``dst_path``."""
    try:
        import miditoolkit
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"Missing dependency: {exc.name}. Install the project dependencies before running eval.py."
        ) from exc

    midi = miditoolkit.MidiFile(str(src_path))
    cutoff_tick = _ticks_per_bar(midi) * max_bars

    for inst in midi.instruments:
        kept_notes = []
        for note in inst.notes:
            if note.start >= cutoff_tick:
                continue
            note.end = min(note.end, cutoff_tick)
            if note.end > note.start:
                kept_notes.append(note)
        inst.notes = kept_notes
        inst.pitch_bends = [event for event in inst.pitch_bends if event.time < cutoff_tick]
        inst.control_changes = [event for event in inst.control_changes if event.time < cutoff_tick]

    midi.tempo_changes = [event for event in midi.tempo_changes if event.time < cutoff_tick]
    midi.time_signature_changes = [
        event for event in midi.time_signature_changes if event.time < cutoff_tick
    ]
    if hasattr(midi, "key_signature_changes"):
        midi.key_signature_changes = [
            event for event in midi.key_signature_changes if event.time < cutoff_tick
        ]
    if hasattr(midi, "markers"):
        midi.markers = [event for event in midi.markers if event.time < cutoff_tick]
    if hasattr(midi, "lyrics"):
        midi.lyrics = [event for event in midi.lyrics if event.time < cutoff_tick]

    midi.max_tick = min(getattr(midi, "max_tick", cutoff_tick), cutoff_tick)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    midi.dump(str(dst_path))


def _collect_pairs(pred_dir: Path, ref_dir: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    preds = sorted(pred_dir.glob("*.mid"))
    refs = sorted(ref_dir.glob("*.mid"))

    if preds is None or len(preds) == 0:
        preds = sorted(pred_dir.glob("*.midi"))
        refs = sorted(ref_dir.glob("*.midi"))


    if not preds:
        raise FileNotFoundError(f"No MIDI files found in prediction directory: {pred_dir}")
    if not refs:
        raise FileNotFoundError(f"No MIDI files found in reference directory: {ref_dir}")

    ref_map = {ref.name: ref for ref in refs}
    normalized_ref_map: dict[str, Path] = {}
    ambiguous_keys: set[str] = set()
    for ref in refs:
        key = _match_key(ref.name)
        if key in normalized_ref_map and normalized_ref_map[key].name != ref.name:
            ambiguous_keys.add(key)
        else:
            normalized_ref_map[key] = ref

    pairs: list[tuple[Path, Path]] = []
    missing: list[str] = []
    ambiguous_preds: list[str] = []
    used_ref_names: set[str] = set()
    for pred in preds:
        ref = ref_map.get(pred.name)
        if ref is None:
            key = _match_key(pred.name)
            if key in ambiguous_keys:
                ambiguous_preds.append(pred.name)
                continue
            ref = normalized_ref_map.get(key)
        if ref is None:
            missing.append(pred.name)
            continue
        pairs.append((pred, ref))
        used_ref_names.add(ref.name)

    if ambiguous_preds:
        raise FileNotFoundError(
            "Ambiguous reference MIDI files after normalized matching for predictions: "
            + ", ".join(ambiguous_preds)
        )
    if missing:
        raise FileNotFoundError(
            "Missing reference MIDI files for predictions: " + ", ".join(missing)
        )

    extra_refs = sorted(ref.name for ref in refs if ref.name not in used_ref_names)
    return pairs, extra_refs


def _evaluate_pair(
    pred_path: Path,
    ref_path: Path,
    root: int,
    mode: str,
    api: dict[str, Any],
    similarity_ref_path: Path | None = None,
) -> dict[str, Any]:
    single_quality = api["single_file"](pred_path, root=root, mode=mode).to_dict()
    structural_single = api["single_file_structural"](pred_path).to_dict()
    rhythmic_single = api["single_file_rhythmic"](pred_path).to_dict()
    pairwise = api["pair_eval"](
        pred_path,
        ref_path,
        similarity_ref_path=similarity_ref_path,
    ).to_dict()
    structural_pair = api["pair_eval_structural"](pred_path, ref_path).to_dict()
    distribution = api["distribution_eval"](pred_path, ref_path).to_dict()
    advanced = api["advanced_eval"](pred_path, ref_path).to_dict()

    return {
        "files": {
            "pred": str(pred_path),
            "ref": str(ref_path),
        },
        "A_single_file_quality": _pick(single_quality, SINGLE_QUALITY_KEYS),
        "B_note_level_pairwise": _pick(pairwise, NOTE_LEVEL_KEYS),
        "B2_pairwise_rhythmic": _pick(pairwise, PAIR_RHYTHMIC_KEYS),
        "C_bar_level_pairwise": _pick(pairwise, BAR_LEVEL_KEYS),
        "D_chord_level_pairwise": _pick(pairwise, CHORD_LEVEL_KEYS),
        "E_distribution_level": _pick(distribution, DIST_KEYS),
        "F_advanced": _pick(advanced, ADV_KEYS),
        "G_structural": {
            "single_file": _pick(structural_single, STRUCT_SINGLE_KEYS),
            "pairwise": _pick(structural_pair, STRUCT_PAIR_KEYS),
        },
        "H_rhythmic_temporal_single_file": _pick(rhythmic_single, RHYTHMIC_SINGLE_KEYS),
    }


def _build_summary(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    per_file = list(results.values())
    return {
        "pair_count": len(per_file),
        "A_single_file_quality": _mean_metric_dict(
            [item["A_single_file_quality"] for item in per_file],
            SINGLE_QUALITY_KEYS,
        ),
        "B_note_level_pairwise": _mean_metric_dict(
            [item["B_note_level_pairwise"] for item in per_file],
            NOTE_LEVEL_KEYS,
        ),
        "B2_pairwise_rhythmic": _mean_metric_dict(
            [item["B2_pairwise_rhythmic"] for item in per_file],
            PAIR_RHYTHMIC_KEYS,
        ),
        "C_bar_level_pairwise": _mean_metric_dict(
            [item["C_bar_level_pairwise"] for item in per_file],
            BAR_LEVEL_KEYS,
        ),
        "D_chord_level_pairwise": _mean_metric_dict(
            [item["D_chord_level_pairwise"] for item in per_file],
            CHORD_LEVEL_KEYS,
        ),
        "E_distribution_level": _mean_metric_dict(
            [item["E_distribution_level"] for item in per_file],
            DIST_KEYS,
        ),
        "F_advanced": _mean_metric_dict(
            [item["F_advanced"] for item in per_file],
            ADV_KEYS,
        ),
        "G_structural": {
            "single_file": _mean_metric_dict(
                [item["G_structural"]["single_file"] for item in per_file],
                STRUCT_SINGLE_KEYS,
            ),
            "pairwise": _mean_metric_dict(
                [item["G_structural"]["pairwise"] for item in per_file],
                STRUCT_PAIR_KEYS,
            ),
        },
        "H_rhythmic_temporal_single_file": _mean_metric_dict(
            [item["H_rhythmic_temporal_single_file"] for item in per_file],
            RHYTHMIC_SINGLE_KEYS,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate and print the DID paper's task-specific MIDI metrics.",
    )
    parser.add_argument("pred_dir", help="Directory containing predicted/generated .mid files")
    parser.add_argument("ref_dir", help="Directory containing reference/ground-truth .mid files")
    parser.add_argument(
        "output",
        nargs="?",
        help=(
            "Optional output directory or JSON file path. "
            "If omitted, saves to pred_dir's sibling path as <pred_dir_name>_results.json."
        ),
    )
    parser.add_argument(
        "--task",
        choices=["auto", *TASK_METRICS],
        default="auto",
        help="Task to evaluate. Default: infer it from the run's eval_args.json and checkpoint configuration.",
    )
    # Retain accepted arguments for existing callers; none of the paper metrics use PISR.
    parser.add_argument("--root", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=["major", "minor"], default="major", help=argparse.SUPPRESS)
    parser.add_argument(
        "--max-bars",
        type=int,
        default=None,
        help="Optionally trim both pred/ref MIDIs to the first N bars before evaluation.",
    )
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir).resolve()
    ref_dir = Path(args.ref_dir).resolve()
    output_path = _resolve_output_path(pred_dir, args.output).resolve()

    if not pred_dir.is_dir():
        raise NotADirectoryError(f"Prediction directory not found: {pred_dir}")
    if not ref_dir.is_dir():
        raise NotADirectoryError(f"Reference directory not found: {ref_dir}")
    if args.max_bars is not None and args.max_bars <= 0:
        raise ValueError(f"--max-bars must be a positive integer, got: {args.max_bars}")

    try:
        task = _resolve_task(pred_dir, args.task)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        api = _import_task_metrics_api(task)
    except ModuleNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    temp_dirs: list[Any] = []
    try:
        t0 = time.time()
        pairs, extra_refs = _collect_pairs(pred_dir, ref_dir)

        print(f"Matched {len(pairs)} MIDI pairs.")
        print(f"Task: {task}; metrics: {', '.join(label for label, _, _ in TASK_METRICS[task])}, Avg")
        if extra_refs:
            print(f"Ignoring {len(extra_refs)} unmatched reference files: {', '.join(extra_refs)}")

        skipped_pairs: list[dict[str, str]] = []
        eval_pairs: list[tuple[Path, Path, Path]] = [
            (pred_path, ref_path, ref_path) for pred_path, ref_path in pairs
        ]
        if args.max_bars is not None:
            print(f"Trimming matched MIDI pairs to the first {args.max_bars} bars...")
            pred_tmp = TemporaryDirectory(prefix="smg_eval_pred_")
            ref_tmp = TemporaryDirectory(prefix="smg_eval_ref_")
            temp_dirs.extend([pred_tmp, ref_tmp])
            pred_tmp_dir = Path(pred_tmp.name)
            ref_tmp_dir = Path(ref_tmp.name)
            eval_pairs = []
            for pred_path, ref_path in pairs:
                trimmed_pred = pred_tmp_dir / pred_path.name
                trimmed_ref = ref_tmp_dir / ref_path.name
                try:
                    _trim_midi_to_bars(pred_path, trimmed_pred, args.max_bars)
                    _trim_midi_to_bars(ref_path, trimmed_ref, args.max_bars)
                except Exception as exc:
                    print(f"Skipping pair during trimming due to error: {pred_path.name} | {ref_path.name} | {exc}")
                    skipped_pairs.append(
                        {
                            "pred": pred_path.name,
                            "ref": ref_path.name,
                            "error": str(exc),
                        }
                    )
                    continue
                # Keep the original full reference only for simChr / simgrv.
                eval_pairs.append((trimmed_pred, trimmed_ref, ref_path))

        results: dict[str, dict[str, Any]] = {}
        for idx, (pred_path, ref_path, similarity_ref_path) in enumerate(eval_pairs, start=1):
            print(f"[{idx}/{len(eval_pairs)}] pre: {pred_path.name} | ref: {ref_path.name}")
            try:
                results[pred_path.name] = _evaluate_task_pair(
                    pred_path,
                    ref_path,
                    task,
                    api,
                    similarity_ref_path=similarity_ref_path,
                )
            except Exception as exc:
                print(f"Skipping pair due to error: {pred_path.name} | {ref_path.name} | {exc}")
                skipped_pairs.append(
                    {
                        "pred": pred_path.name,
                        "ref": ref_path.name,
                        "error": str(exc),
                    }
                )
                continue

        summary = _build_task_summary(results, task)
        elapsed = time.time() - t0

        output = {
            "meta": {
                "pred_dir": str(pred_dir),
                "ref_dir": str(ref_dir),
                "output_path": str(output_path),
                "pair_count": len(results),
                "matched_pair_count": len(pairs),
                "skipped_pair_count": len(skipped_pairs),
                "skipped_pairs": skipped_pairs,
                "extra_reference_files_ignored": extra_refs,
                "task": task,
                "metrics": [label for label, _, _ in TASK_METRICS[task]],
                "score_scale": "0-1 (terminal displays percentages)",
                "max_bars": args.max_bars,
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_seconds": round(elapsed, 2),
                "total_metrics_per_pair": len(TASK_METRICS[task]),
            },
            "summary": summary,
        }

        output_path.write_text(
            json.dumps(_json_safe(output), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    finally:
        clear_cache = api.get("clear_cs_model_cache")
        cleared = clear_cache() if clear_cache is not None else 0
        for temp_dir in temp_dirs:
            temp_dir.cleanup()
    if cleared > 0:
        print(f"Cleared {cleared} cached CS model(s).")
    _print_task_summary(summary, task)
    if skipped_pairs:
        print(f"Skipped {len(skipped_pairs)} of {len(pairs)} matched pairs; see JSON meta.skipped_pairs.")
    print(f"Saved results to: {output_path}")


if __name__ == "__main__":
    main()
