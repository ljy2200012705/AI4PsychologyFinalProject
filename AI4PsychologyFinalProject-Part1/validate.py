"""Evaluate reference labels, compute dual-annotator IAA, verify handoffs, and build replay pages."""

import argparse
from collections import Counter
import csv
from difflib import SequenceMatcher
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import re
import subprocess
from urllib.parse import quote

import numpy as np

from align import ACOUSTIC_MODES, Aligner, ENDPOINT_MODES, ROOT, VISION_MODES, ffmpeg_binary, write_json
from endpoint import AUTOMATIC_TRIGGERS
from handoff import verify_turn_handoff


def text_key(text: str | None) -> str:
    return "".join(char.lower() for char in text or "" if char.isalnum())


def edit_distance(reference: str, hypothesis: str) -> int:
    row = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, start=1):
        next_row = [i]
        for j, right in enumerate(hypothesis, start=1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (left != right)))
        row = next_row
    return row[-1]


def match_clauses(gold: list[dict], predicted: list[dict], *, time_only: bool = False) -> tuple[tuple[int, int], ...]:
    @lru_cache(None)
    def best(i, j):
        if i == len(gold) or j == len(predicted):
            return 0, 0.0, ()
        left, right = gold[i], predicted[j]
        overlap = min(left["end_ms"], right["end_ms"]) - max(left["start_ms"], right["start_ms"])
        ref, hyp = text_key(left.get("text")), text_key(right.get("text"))
        similarity = (1.0 if time_only else
                      SequenceMatcher(None, ref, hyp, autojunk=False).ratio() if hyp else 0)
        choices = [best(i + 1, j), best(i, j + 1)]
        if overlap > 0 and similarity >= 0.5:
            union = max(left["end_ms"], right["end_ms"]) - min(left["start_ms"], right["start_ms"])
            iou = overlap / union
            if not time_only or iou >= 0.3:
                count, score, pairs = best(i + 1, j + 1)
                choices.append((count + 1, score + similarity + iou, ((i, j),) + pairs))
        return max(choices, key=lambda candidate: candidate[:2])

    return best(0, 0)[2]


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    labels = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    po = sum(a == b for a, b in pairs) / n
    pe = sum(
        (sum(a == lab for a, _ in pairs) / n) * (sum(b == lab for _, b in pairs) / n)
        for lab in labels
    )
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def load_records(output: Path) -> tuple[dict, list[dict]]:
    session = json.loads((output / "session.json").read_text(encoding="utf-8"))
    turns = [json.loads((output / (timing["turn_id"] + ".json")).read_text(encoding="utf-8"))
             for timing in session["turns"]]
    return session, turns


def score_sample(sample: dict, output: Path) -> tuple[dict, list[dict]]:
    session, turns = load_records(output)
    predicted = [dict(phrase, turn_id=turn["turn_id"])
                 for turn in turns for phrase in turn["clauses"]]
    gold = sample.get("clauses", [])
    pairs = match_clauses(gold, predicted, time_only=sample.get("time_only", False))
    ref_text = text_key(sample.get("reference_text") or "".join(ref.get("text") or "" for ref in gold))
    hyp_text = text_key("".join(phrase["text"] or "" for phrase in predicted))
    matched = dict(pairs)
    expected = sample.get("expected_turns")
    timing = {row["turn_id"]: row["ready_ms"] for row in session["turns"]}
    automatic = {turn["turn_id"] for turn in turns if turn["trigger"] in AUTOMATIC_TRIGGERS}
    ready_delays = []
    timed_reference_turns = (
        {ref.get("turn", 1) for ref in gold}
        if session["mode"] == "replay" and not sample.get("time_only") and sample.get("score_latency", True)
        else set()
    )
    for reference_turn in sorted(timed_reference_turns):
        indices = [i for i, ref in enumerate(gold) if ref.get("turn", 1) == reference_turn]
        last = indices[-1]
        corresponding = {predicted[matched[i]]["turn_id"] for i in indices if i in matched}
        if last not in matched or len(corresponding) != 1:
            continue
        turn_id = next(iter(corresponding))
        ready_ms = timing[turn_id]
        if turn_id in automatic and ready_ms is not None and ready_ms >= gold[last]["end_ms"]:
            ready_delays.append(round(ready_ms - gold[last]["end_ms"], 1))
    early = 0
    for start, end in sample.get("protected_pauses_ms", []):
        if any(turn["trigger"] in AUTOMATIC_TRIGGERS and start <= turn["decision_ms"] < end
               for turn in turns):
            early += 1

    handoff_checks = [verify_turn_handoff(turn, record_dir=output) for turn in turns]
    handoff_errors = [err for chk in handoff_checks for err in chk["errors"]]
    nonverbal_clauses = sum(
        1 for phrase in predicted
        if (phrase.get("nonverbal_summary") or {}).get("evidence")
    )
    verifiable_cues = sum(
        len((phrase.get("nonverbal_summary") or {}).get("evidence", []))
        for phrase in predicted
    )
    cues_by_dim = Counter()
    clusters = 0
    for phrase in predicted:
        nv = phrase.get("nonverbal_summary") or {}
        if nv.get("cooccurrence") in {"multimodal_withdrawal_cluster", "acoustic_emphasis_cluster"}:
            clusters += 1
        for ev in nv.get("evidence", []):
            cues_by_dim[ev.get("dimension", "other")] += 1

    rows = []
    for i, reference in enumerate(gold):
        found = predicted[matched[i]] if i in matched else {}
        ref_loud = (found.get("refined_loudness") or {}) if found else {}
        eff_loud = (
            ref_loud.get("trend")
            if ref_loud.get("source") == "acoustic_level_window" and ref_loud.get("trend") != "unknown"
            else found.get("loudness", {}).get("trend")
        )
        rows.append({
            "sample": sample["id"], "reference_text": reference.get("text"), "detected_text": found.get("text"),
            "reference_kind": "observation_window" if sample.get("time_only") else "clause",
            "reference_start_ms": reference["start_ms"], "reference_end_ms": reference["end_ms"],
            "detected_start_ms": found.get("start_ms"), "detected_end_ms": found.get("end_ms"),
            "turn": found.get("turn_id"), "segment": found.get("segment_id"),
            "boundary_source": found.get("boundary_source"),
            "start_error_ms": abs(found["start_ms"] - reference["start_ms"]) if found else None,
            "end_error_ms": abs(found["end_ms"] - reference["end_ms"]) if found else None,
            "reference_pause_ms": reference.get("pause_before_ms"),
            "detected_pause_ms": found.get("pause_before_ms"),
            "reference_loudness": reference.get("loudness"),
            "detected_loudness": eff_loud,
            "detected_egemaps_loudness": found.get("loudness", {}).get("trend"),
            "reference_head": reference.get("head"),
            "detected_head": found.get("head", {}).get("state"),
            "detected_head_cue_kind": found.get("head", {}).get("cue_kind"),
        })
    return {
        "sample": sample["id"], "mode": session["mode"],
        "reference_clauses": len(gold), "matched": len(pairs),
        "extra_clauses": len(predicted) - len(pairs) if gold else None,
        "missed_clauses": len(gold) - len(pairs), "expected_turns": expected,
        "observed_turns": len(turns), "early_endpoints_in_protected_pause": early,
        "protected_pauses": len(sample.get("protected_pauses_ms", [])),
        "ref_chars": len(ref_text), "edit_errors": edit_distance(ref_text, hyp_text) if ref_text else 0,
        "ready_after_end_ms": ready_delays,
        "ready_latency_reference_turns": len(timed_reference_turns),
        "eof_turns": sum(turn["trigger"] == "eof" for turn in turns),
        "handoff_valid": not handoff_errors,
        "handoff_errors": handoff_errors,
        "predicted_clauses": len(predicted),
        "clauses_with_nonverbal_cues": nonverbal_clauses,
        "verifiable_cue_count": verifiable_cues,
        "multimodal_clusters": clusters,
        "cues_by_dimension": dict(cues_by_dim),
    }, rows


def percentile90(values: list) -> float | None:
    return round(float(np.percentile(values, 90)), 1) if values else None


def summarize(manifest: dict, samples: list[dict], rows: list[dict]) -> dict:
    boundary = [row[key] for row in rows if row["reference_kind"] == "clause"
                for key in ("start_error_ms", "end_error_ms") if row[key] is not None]
    window_boundary = [row[key] for row in rows if row["reference_kind"] == "observation_window"
                       for key in ("start_error_ms", "end_error_ms") if row[key] is not None]
    latencies = [latency for sample in samples for latency in sample["ready_after_end_ms"]]
    pause_rows = [row for row in rows if row["reference_pause_ms"] is not None]
    pause_errors = [abs(row["reference_pause_ms"] - row["detected_pause_ms"]) for row in pause_rows
                    if row["detected_pause_ms"] is not None and row["detected_pause_ms"] > 0]
    reference_turns = sum(s["ready_latency_reference_turns"] for s in samples)
    total_pred = sum(s["predicted_clauses"] for s in samples)
    total_nv = sum(s["clauses_with_nonverbal_cues"] for s in samples)
    dim_totals = Counter()
    for s in samples:
        dim_totals.update(s.get("cues_by_dimension", {}))
    stats = {
        "provenance": manifest.get("provenance"),
        "machine": {"platform": platform.platform(), "cpu": platform.processor()},
        "samples": len(samples),
        "reference_clauses": sum(sample["reference_clauses"] for sample in samples),
        "matched_clauses": sum(sample["matched"] for sample in samples),
        "missed_clauses": sum(sample["missed_clauses"] for sample in samples),
        "extra_clauses_on_labeled_samples": sum(sample["extra_clauses"] or 0 for sample in samples),
        "boundary_count": len(boundary), "boundary_p90_ms": percentile90(boundary),
        "observation_window_boundary_count": len(window_boundary),
        "observation_window_boundary_p90_ms": percentile90(window_boundary),
        "matched_vad_fallback_clauses": sum(row["boundary_source"] == "vad" for row in rows),
        "ready_latency_reference_turns": reference_turns,
        "ready_latency_unmeasured_turns": reference_turns - len(latencies),
        "ready_latency_count": len(latencies), "ready_latency_p90_ms": percentile90(latencies),
        "slowest_ready_latency_ms": max(latencies, default=None),
        "samples_with_expected_turn_count": sum(s["expected_turns"] is not None for s in samples),
        "correct_turn_count": sum(s["observed_turns"] == s["expected_turns"] for s in samples),
        "protected_pause_count": sum(s["protected_pauses"] for s in samples),
        "early_endpoints_in_protected_pause": sum(s["early_endpoints_in_protected_pause"] for s in samples),
        "pause_reference_count": len(pause_rows),
        "pause_detected_count": len(pause_errors), "pause_error_p90_ms": percentile90(pause_errors),
        "handoff_contract_passed_samples": sum(s["handoff_valid"] for s in samples),
        "information_gain": {
            "total_predicted_clauses": total_pred,
            "clauses_with_nonverbal_cues": total_nv,
            "nonverbal_coverage_ratio": round(total_nv / total_pred, 3) if total_pred else 0.0,
            "verifiable_cue_count": sum(s["verifiable_cue_count"] for s in samples),
            "multimodal_clusters": sum(s["multimodal_clusters"] for s in samples),
            "cues_by_dimension": dict(dim_totals),
        },
    }
    for cue in ("loudness", "head"):
        labels = [row for row in rows if row[f"reference_{cue}"] is not None]
        stats[cue] = {
            "labeled": len(labels),
            "correct": sum(row[f"reference_{cue}"] == row[f"detected_{cue}"] for row in labels),
            "by_label": {
                label: {"labeled": sum(row[f"reference_{cue}"] == label for row in labels),
                        "correct": sum(row[f"reference_{cue}"] == row[f"detected_{cue}"] == label
                                       for row in labels)}
                for label in sorted({row[f"reference_{cue}"] for row in labels})
            },
        }
    chars = sum(sample["ref_chars"] for sample in samples)
    stats["character_error_rate"] = round(sum(s["edit_errors"] for s in samples) / chars, 4) if chars else None
    stats["reference_characters"] = chars
    stats["per_sample"] = samples
    return stats


def evaluate(path: Path, output: Path, threads: int, reuse_records: bool,
             *, endpoint_policy: str = "adaptive", acoustics: str = "refined",
             vision: str = "adaptive") -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    if not samples:
        raise ValueError("The manifest has no samples")
    identifiers = [sample["id"] for sample in samples]
    if len(set(identifiers)) != len(identifiers) or any(not re.fullmatch(r"[\w.-]+", name) or
                                                      name in {".", ".."} for name in identifiers):
        raise ValueError("Sample IDs must be unique path components")
    aligner = None if reuse_records else Aligner(
        threads=threads, endpoint_policy=endpoint_policy, acoustics=acoustics, vision=vision,
    )
    output.mkdir(parents=True, exist_ok=reuse_records)
    scores, audit = [], []
    for sample in samples:
        target = output / sample["id"]
        media = (path.parent / sample["media"]).resolve()
        for phrase in sample.get("clauses", []):
            if (not 0 <= phrase["start_ms"] < phrase["end_ms"] or
                    (not sample.get("time_only") and not text_key(phrase.get("text")))):
                raise ValueError(f"Invalid clause annotation in {sample['id']}")
        if aligner:
            print(f"\n[{sample['id']}]", flush=True)
            aligner.run(str(media), media, target, mode=sample.get("mode", "offline"),
                        video=sample.get("video", True))
        evidence, rows = score_sample(sample, target)
        scores.append(evidence)
        audit.extend(rows)
    stats = summarize(manifest, scores, audit)
    prior_metrics = output / "metrics.json"
    stats["asr_threads"] = threads if aligner else None
    stats["config"] = {"endpoint": endpoint_policy, "acoustics": acoustics, "vision": vision}
    if reuse_records and prior_metrics.is_file():
        stats["asr_threads"] = json.loads(prior_metrics.read_text(encoding="utf-8")).get("asr_threads")
    write_json(output / "metrics.json", stats)
    if audit:
        with (output / "clauses.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(audit[0]))
            writer.writeheader()
            writer.writerows(audit)
    print(json.dumps({key: value for key, value in stats.items() if key != "per_sample"},
                     ensure_ascii=False, indent=2))


def compute_iaa(path_a: Path, path_b: Path, output: Path) -> dict:
    """Compare two independent annotators' manifests and produce consensus + disagreement audit."""
    man_a = json.loads(path_a.read_text(encoding="utf-8"))
    man_b = json.loads(path_b.read_text(encoding="utf-8"))
    by_id_a = {s["id"]: s for s in man_a["samples"]}
    by_id_b = {s["id"]: s for s in man_b["samples"]}
    shared_ids = sorted(set(by_id_a) & set(by_id_b))
    if not shared_ids:
        raise ValueError("No shared sample IDs between the two manifests")

    boundary_diffs = []
    pause_diffs = []
    cue_pairs = {"head": [], "loudness": []}
    total_a = total_b = total_matched = 0
    consensus_samples = []
    disagreements = []

    for sid in shared_ids:
        sa, sb = by_id_a[sid], by_id_b[sid]
        ca, cb = sa.get("clauses", []), sb.get("clauses", [])
        total_a += len(ca)
        total_b += len(cb)
        pairs = match_clauses(ca, cb, time_only=sa.get("time_only", False) or sb.get("time_only", False))
        total_matched += len(pairs)
        matched_a = {i for i, _ in pairs}
        matched_b = {j for _, j in pairs}
        for i in range(len(ca)):
            if i not in matched_a:
                disagreements.append({
                    "sample": sid, "kind": "unmatched_in_b",
                    "annotator_a": f"{ca[i]['start_ms']}-{ca[i]['end_ms']} {ca[i].get('text', '')}",
                    "annotator_b": "",
                })
        for j in range(len(cb)):
            if j not in matched_b:
                disagreements.append({
                    "sample": sid, "kind": "unmatched_in_a",
                    "annotator_a": "",
                    "annotator_b": f"{cb[j]['start_ms']}-{cb[j]['end_ms']} {cb[j].get('text', '')}",
                })

        merged_clauses = []
        for i, j in pairs:
            la, lb = ca[i], cb[j]
            ds = abs(la["start_ms"] - lb["start_ms"])
            de = abs(la["end_ms"] - lb["end_ms"])
            boundary_diffs.extend([ds, de])
            if ds > 300 or de > 300:
                disagreements.append({
                    "sample": sid, "kind": "boundary_diff_gt_300ms",
                    "annotator_a": f"{la['start_ms']}-{la['end_ms']}",
                    "annotator_b": f"{lb['start_ms']}-{lb['end_ms']}",
                })
            entry = {
                "text": la.get("text") or lb.get("text"),
                "start_ms": round((la["start_ms"] + lb["start_ms"]) / 2),
                "end_ms": round((la["end_ms"] + lb["end_ms"]) / 2),
                "turn": la.get("turn", lb.get("turn", 1)),
            }
            if la.get("pause_before_ms") is not None and lb.get("pause_before_ms") is not None:
                pause_diffs.append(abs(la["pause_before_ms"] - lb["pause_before_ms"]))
                entry["pause_before_ms"] = round((la["pause_before_ms"] + lb["pause_before_ms"]) / 2)
            for cue in ("head", "loudness"):
                va, vb = la.get(cue), lb.get(cue)
                if va is not None and vb is not None:
                    cue_pairs[cue].append((va, vb))
                    if va == vb:
                        entry[cue] = va
                    else:
                        disagreements.append({
                            "sample": sid, "kind": f"{cue}_disagreement",
                            "annotator_a": va, "annotator_b": vb,
                        })
            merged_clauses.append(entry)
        consensus_samples.append({
            "id": sid,
            "media": sa["media"],
            "mode": sa.get("mode", "replay"),
            "expected_turns": sa.get("expected_turns") if sa.get("expected_turns") == sb.get("expected_turns") else None,
            "clauses": merged_clauses,
        })

    f1 = round(2 * total_matched / (total_a + total_b), 4) if (total_a + total_b) else 0.0
    report = {
        "manifest_a": str(path_a),
        "manifest_b": str(path_b),
        "shared_samples": len(shared_ids),
        "only_in_a": sorted(set(by_id_a) - set(by_id_b)),
        "only_in_b": sorted(set(by_id_b) - set(by_id_a)),
        "clauses_a": total_a,
        "clauses_b": total_b,
        "matched_clauses": total_matched,
        "clause_matching_f1": f1,
        "boundary_diff_count": len(boundary_diffs),
        "boundary_mae_ms": round(float(np.mean(boundary_diffs)), 1) if boundary_diffs else None,
        "boundary_p90_ms": percentile90(boundary_diffs),
        "pause_diff_count": len(pause_diffs),
        "pause_mae_ms": round(float(np.mean(pause_diffs)), 1) if pause_diffs else None,
        "pause_p90_ms": percentile90(pause_diffs),
        "cues": {
            cue: {
                "paired": len(items),
                "exact_agreement": round(sum(a == b for a, b in items) / len(items), 4) if items else None,
                "cohen_kappa": cohen_kappa(items),
            }
            for cue, items in cue_pairs.items()
        },
        "disagreement_count": len(disagreements),
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "iaa_metrics.json", report)
    write_json(output / "consensus.json", {
        "provenance": f"Dual-annotator consensus from {path_a.name} and {path_b.name}",
        "samples": consensus_samples,
    })
    if disagreements:
        with (output / "disagreements.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(disagreements[0]))
            writer.writeheader()
            writer.writerows(disagreements)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def verify_directory_handoffs(directory: Path) -> dict:
    turn_files = sorted(directory.rglob("turn-*.json"))
    if not turn_files:
        raise ValueError(f"No turn-*.json files found under {directory}")
    failed = []
    checked_segments = checked_evidence = clauses_with_nv = total_clauses = clusters = 0
    dims = Counter()
    for path in turn_files:
        record = json.loads(path.read_text(encoding="utf-8"))
        res = verify_turn_handoff(record, record_dir=path.parent)
        checked_segments += res["checked_segments"]
        checked_evidence += res["checked_evidence"]
        if not res["valid"]:
            failed.append({"file": str(path), "errors": res["errors"]})
        ig = (record.get("handoff") or {}).get("information_gain") or {}
        total_clauses += ig.get("total_clauses", len(record.get("clauses", [])))
        clauses_with_nv += ig.get("clauses_with_nonverbal_cues", 0)
        clusters += len((record.get("handoff") or {}).get("multimodal_clusters", []))
        dims.update(ig.get("cues_by_dimension", {}))
    summary = {
        "directory": str(directory),
        "turns_checked": len(turn_files),
        "turns_passed": len(turn_files) - len(failed),
        "turns_failed": len(failed),
        "checked_segments": checked_segments,
        "checked_evidence": checked_evidence,
        "information_gain": {
            "total_clauses": total_clauses,
            "clauses_with_nonverbal_cues": clauses_with_nv,
            "nonverbal_coverage_ratio": round(clauses_with_nv / total_clauses, 3) if total_clauses else 0.0,
            "multimodal_clusters": clusters,
            "cues_by_dimension": dict(dims),
        },
        "failures": failed,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def review(directory: Path, output: Path) -> None:
    session, turns = load_records(directory)
    media = (directory / session["media"]).resolve()
    relative = os.path.relpath(media, output.parent)
    output.parent.mkdir(parents=True, exist_ok=True)
    preview = output.with_name(output.stem + "-preview.webm")
    if preview.resolve() != media:
        subprocess.run([
            ffmpeg_binary(), "-nostdin", "-y", "-loglevel", "error", "-i", str(media),
            "-map", "0:a:0", "-map", "0:v:0?", "-c:a", "libopus", "-b:a", "48k",
            "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "6",
            "-pix_fmt", "yuv420p", "-vf", "scale='min(960,iw)':-2", str(preview),
        ], check=True)
    payload = json.dumps({
        "file": quote(preview.name), "filename": media.name, "manifest_path": relative,
        "id": media.stem, "turns": turns,
    }, ensure_ascii=False).replace("<", "\\u003c")
    template = (ROOT / "review.html").read_text(encoding="utf-8")
    output.write_text(template.replace("REFERENCE_PAYLOAD", payload), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    runner = actions.add_parser("evaluate")
    runner.add_argument("manifest", type=Path)
    runner.add_argument("--output", type=Path, required=True)
    runner.add_argument("--threads", type=int, default=4)
    runner.add_argument("--endpoint", choices=ENDPOINT_MODES, default="adaptive")
    runner.add_argument("--acoustics", choices=ACOUSTIC_MODES, default="refined")
    runner.add_argument("--vision", choices=VISION_MODES, default="adaptive")
    runner.add_argument("--reuse-records", action="store_true")
    viewer = actions.add_parser("review")
    viewer.add_argument("record_directory", type=Path)
    viewer.add_argument("--output", type=Path, required=True)
    iaa_cmd = actions.add_parser("iaa", help="Compute dual-annotator agreement and consensus manifest")
    iaa_cmd.add_argument("manifest_a", type=Path)
    iaa_cmd.add_argument("manifest_b", type=Path)
    iaa_cmd.add_argument("--output", type=Path, required=True)
    verify_cmd = actions.add_parser("verify-handoff", help="Verify Part 1 -> Part 2 grounding contract")
    verify_cmd.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "evaluate":
        if args.threads < 1:
            parser.error("--threads must be positive")
        evaluate(
            args.manifest, args.output, args.threads, args.reuse_records,
            endpoint_policy=args.endpoint, acoustics=args.acoustics, vision=args.vision,
        )
    elif args.action == "iaa":
        compute_iaa(args.manifest_a, args.manifest_b, args.output)
    elif args.action == "verify-handoff":
        res = verify_directory_handoffs(args.directory)
        if res["turns_failed"] > 0:
            raise SystemExit(1)
    else:
        review(args.record_directory, args.output)


if __name__ == "__main__":
    main()
