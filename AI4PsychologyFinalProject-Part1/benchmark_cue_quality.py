"""Audit pause boundaries and paired intensity windows on real Mandarin recordings."""

import argparse
from collections import Counter
import csv
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from acoustics import SpeechRefiner
from align import ACOUSTIC_MODES, Aligner, ROOT, write_json
from benchmark_endpoints import matched_pause, trace
from completion import SmartTurn
from endpoint import AUTOMATIC_TRIGGERS, RATE, REPORTED_PAUSE_MS
from fetch_quality_assets import SILERO_FILE
from validate import load_records, match_clauses


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def eot_recordings(path):
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=16, columns=["id", "audio", "silence_spans"]):
        for row in batch.to_pylist():
            audio, rate = sf.read(BytesIO(row["audio"]["bytes"]), dtype="int16")
            holds = [(s["start"] * 1000, s["end"] * 1000) for s in row["silence_spans"] if s["label"] == "hold"]
            yield row["id"], audio, rate, holds


def ramc_recordings(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for sample in manifest["samples"]:
        audio, rate = sf.read(path.parent / sample["media"], dtype="int16")
        yield sample["id"], audio, rate, [tuple(sample["hold_ms"])]


def pause_row(identifier, label, gaps, cuts, mode):
    left, right = label
    cut = next((point for point in cuts if left <= point < right), None)
    eligible = [pair for pair in gaps if pair[1] - pair[0] >= REPORTED_PAUSE_MS]
    hits = [p for p in eligible if matched_pause(label, [p])]
    overlapped = [p for p in gaps if min(right, p[1]) > max(left, p[0])]
    if hits:
        outcome = "matched"
        best = min(hits, key=lambda p: abs(p[0] - left) + abs(p[1] - right))
    else:
        best = max(overlapped, key=lambda p: min(right, p[1]) - max(left, p[0]), default=(None, None))
        if cut is not None:
            outcome = "endpoint_split"
        elif not overlapped:
            outcome = "no_vad_gap_overlap"
        elif all(p[1] - p[0] < REPORTED_PAUSE_MS for p in overlapped):
            outcome = "only_subthreshold_vad_gaps"
        else:
            outcome = "boundary_or_overlap_error"
    return {
        "sample": identifier, "mode": mode, "reference_start_ms": round(left, 2),
        "reference_end_ms": round(right, 2), "detected_start_ms": best[0], "detected_end_ms": best[1],
        "auto_release_ms_inside_reference": cut, "outcome": outcome,
    }


def pause_benchmark(data: Path, output: Path) -> None:
    end_score = SmartTurn(ROOT / "models")
    refiner = SpeechRefiner(SILERO_FILE)
    records = eot_recordings(data) if data.suffix == ".parquet" else ramc_recordings(data)
    stats = {"legacy": Counter(), "refined": Counter()}
    details = []
    for identifier, audio, rate, holds in records:
        if rate != RATE or audio.ndim != 1:
            raise ValueError(f"Expected 16 kHz mono benchmark input: {identifier}")
        turns = trace(audio, end_score)
        cuts = [turn.decision_ms for turn in turns if turn.trigger in AUTOMATIC_TRIGGERS]
        refined = [refiner(turn) for turn in turns]
        stats["refined"]["webrtc_fallback_turns"] += refined.count(())
        for mode, voices in (
            ("legacy", [turn.voice for turn in turns]),
            ("refined", [ranges or turn.voice for ranges, turn in zip(refined, turns, strict=True)]),
        ):
            counter = stats[mode]
            gaps = [(a[1], b[0]) for ranges in voices for a, b in zip(ranges, ranges[1:])]
            eligible = [pair for pair in gaps if pair[1] - pair[0] >= REPORTED_PAUSE_MS]
            rows = [pause_row(identifier, h, gaps, cuts, mode) for h in holds if round(h[1] - h[0], 4) >= 320]
            details.extend(rows)
            counter.update(row["outcome"] for row in rows)
            counter["recordings"] += 1
            counter["turns"] += len(turns)
            counter["reference_holds"] += len(rows)
            counter["reported_gaps"] += len(eligible)
            counter["reported_gaps_matching_any_hold"] += sum(
                any(matched_pause(h, [p]) for h in holds) for p in eligible
            )
    output.mkdir(parents=True)
    result = {mode: dict(value) for mode, value in stats.items()}
    write_json(output / "metrics.json", {"reference": str(data), "policies": result})
    write_csv(output / "pause_cases.csv", details)
    print(json.dumps(result, indent=2), flush=True)


def loudness_rows(sample, directory, mode):
    _, turns = load_records(directory)
    candidates = []
    for turn in turns:
        if mode != "legacy":
            windows = (turn.get("acoustic") or {}).get("level_windows", [])
        else:
            windows = [
                {"start_ms": item["start_ms"], "end_ms": item["end_ms"],
                 "trend": item["loudness"]["trend"], "change_db": None,
                 "egemaps_change_pct": item["loudness"]["change_pct"]}
                for item in turn["clauses"]
            ]
        candidates.extend(windows)
    references = sample["clauses"]
    matched = dict(match_clauses(references, candidates, time_only=True))
    rows = []
    for j, reference in enumerate(references):
        label = reference.get("loudness")
        if label is None:
            continue
        previous_reference = references[j - 1] if j else {}
        index = matched.get(j)
        prediction = candidates[index] if index is not None else {}
        previous = (candidates[index - 1] if index is not None and index > 0
                    and prediction["trend"] != "unknown" else {})
        preceding_match_issue = None
        right_direction = prediction.get("trend") == label
        if not prediction:
            outcome = "current_window_unmatched"
        elif not previous:
            outcome = "previous_window_misaligned"
            preceding_match_issue = "comparison_unavailable"
        elif matched.get(j - 1) != index - 1:
            outcome = "previous_window_misaligned"
            preceding_match_issue = ("previous_reference_unmatched" if j - 1 not in matched
                                     else "extra_detected_window_between")
        else:
            outcome = "matched" if right_direction else "direction_mismatch"
        rows.append({
            "sample": sample["id"], "mode": mode, "reference_start_ms": reference["start_ms"],
            "reference_end_ms": reference["end_ms"], "reference_trend": label,
            "reference_change_db": reference.get("reference_change_db"),
            "previous_reference_start_ms": previous_reference.get("start_ms"),
            "previous_reference_end_ms": previous_reference.get("end_ms"),
            "detected_start_ms": prediction.get("start_ms"), "detected_end_ms": prediction.get("end_ms"),
            "detected_trend": prediction.get("trend"), "detected_change_db": prediction.get("change_db"),
            "detected_egemaps_change_pct": prediction.get("egemaps_change_pct"),
            "previous_detected_start_ms": previous.get("start_ms"),
            "previous_detected_end_ms": previous.get("end_ms"),
            "current_window_direction_correct": right_direction,
            "paired_outcome": outcome, "preceding_match_issue": preceding_match_issue,
        })
    return rows


def summarize_levels(rows):
    return {
        "comparisons": len(rows),
        "current_window_direction_correct": sum(r["current_window_direction_correct"] for r in rows),
        "paired_outcomes": dict(Counter(r["paired_outcome"] for r in rows)),
        "previous_window_issues": dict(Counter(
            r["preceding_match_issue"] for r in rows if r["preceding_match_issue"] is not None
        )),
        "by_reference_trend": {
            trend: dict(Counter(r["paired_outcome"] for r in rows if r["reference_trend"] == trend))
            for trend in sorted({row["reference_trend"] for row in rows})
        },
    }


def loudness_benchmark(data: Path, output: Path, modes=("legacy", "refined")) -> None:
    manifest = json.loads(data.read_text(encoding="utf-8"))
    models = {mode: Aligner(acoustics=mode) for mode in modes}
    output.mkdir(parents=True)
    rows = []
    for sample in manifest["samples"]:
        media = (data.parent / sample["media"]).resolve()
        for mode, model in models.items():
            target = output / mode / sample["id"]
            model.run(str(media), media, target, mode="offline")
            rows.extend(loudness_rows(sample, target, mode))
    result = {mode: summarize_levels([r for r in rows if r["mode"] == mode])
              for mode in modes}
    write_json(output / "metrics.json", {"reference": str(data), "policies": result})
    write_csv(output / "level_pairs.csv", rows)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("pauses", "loudness"))
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs=2, choices=ACOUSTIC_MODES,
                        default=("legacy", "refined"), help="Loudness policies to compare")
    args = parser.parse_args()
    if args.kind == "pauses":
        pause_benchmark(args.reference, args.output)
    else:
        if args.modes[0] == args.modes[1]:
            parser.error("Pass two different loudness policies")
        loudness_benchmark(args.reference, args.output, args.modes)
