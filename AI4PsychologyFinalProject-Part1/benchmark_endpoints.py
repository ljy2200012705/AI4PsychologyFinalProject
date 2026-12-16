"""Compare causal endpoint policies on the publisher's Mandarin hold/eot labels."""

import argparse
from collections import Counter
import csv
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from align import ROOT, write_json
from completion import SmartTurn
from endpoint import (
    AUTOMATIC_TRIGGERS, AudioBlock, HOP, MIN_VOICE_DBFS, RATE,
    REPORTED_PAUSE_MS, SILENCE_MS, TIMEOUT_MS, VoiceTurns,
)
from media import InputClock


TAIL_MS = 2700
REFERENCE_PAUSE_MS = 320


def trace(pcm: np.ndarray, scorer, *, policy: str = "smart") -> list:
    tail_samples = TAIL_MS * RATE // 1000
    audio = np.pad(pcm, (0, tail_samples))
    clock = InputClock()
    adaptive = policy == "adaptive"
    voice = VoiceTurns(
        scorer,
        energy_gate_dbfs=MIN_VOICE_DBFS if adaptive else None,
        adaptive=adaptive,
    )
    turns = []
    for start in range(0, len(audio), HOP):
        block = AudioBlock(start, audio[start:start + HOP])
        clock.admit(block.available_us)
        turn = voice.step(block, clock.through_us)
        if turn:
            turns.append(turn)
    pending = voice.endpoint.flush(input_through_us=clock.through_us)
    if pending:
        turns.append(pending)
    return turns


def matched_pause(label: tuple[float, float], pauses: list[tuple[int, int]]) -> bool:
    start, end = label
    for left, right in pauses:
        overlap = min(end, right) - max(start, left)
        if (abs(left - start) <= 250 and abs(right - end) <= 250
                and overlap >= 0.5 * (end - start)):
            return True
    return False


def score_turn(row: dict, turns: list, policy: str) -> dict:
    holds = [(span["start"] * 1000, span["end"] * 1000) for span in row["silence_spans"]
             if span["label"] == "hold"]
    handovers = [span for span in row["silence_spans"] if span["label"] == "eot"]
    if len(handovers) != 1:
        raise ValueError(f"Expected exactly one eot in this Mandarin release: {row['id']}")
    end_ms = handovers[0]["start"] * 1000
    automatic = [turn for turn in turns if turn.trigger in AUTOMATIC_TRIGGERS]
    first = automatic[0] if automatic else None
    first_ms = first.input_through_us / 1000 if first else None
    early = first_ms is not None and first_ms < end_ms
    eot = first if first and not early else None
    pauses = [(a[1], b[0]) for turn in turns for a, b in zip(turn.voice, turn.voice[1:])
              if b[0] - a[1] >= REPORTED_PAUSE_MS]
    eligible_pauses = [span for span in holds if round(span[1] - span[0], 4) >= REFERENCE_PAUSE_MS]
    long_hold = any(round(stop - start, 4) >= SILENCE_MS for start, stop in holds)
    return {
        "id": row["id"],
        "policy": policy,
        "reference_end_ms": round(end_ms, 1),
        "original_tail_ms": round(row["duration"] * 1000 - end_ms, 1),
        "hold_count": len(holds),
        "long_hold": long_hold,
        "eligible_hold_count": len(eligible_pauses),
        "recognized_holds": sum(matched_pause(span, pauses) for span in eligible_pauses),
        "reported_pauses": len(pauses),
        "reported_pauses_overlapping_a_hold": sum(any(matched_pause(span, [pause]) for span in holds)
                                                  for pause in pauses),
        "first_release_ms": first_ms,
        "first_release_reason": first.trigger if first else None,
        "premature_release": early,
        "release_inside_hold": early and any(start <= first_ms < stop for start, stop in holds),
        "correct_eot_release": eot is not None,
        "correct_eot_model": policy in {"smart", "adaptive"} and eot is not None and eot.trigger == "silence",
        "correct_eot_timeout": eot is not None and eot.trigger == "timeout",
        "decision_delay_ms": round(first_ms - end_ms, 1) if eot else None,
        "completion_checks": sum(len(turn.checks) for turn in turns),
    }


def summarize(rows: list[dict]) -> dict:
    delay = [r["decision_delay_ms"] for r in rows if r["decision_delay_ms"] is not None]
    count = Counter()
    for row in rows:
        count.update({field: row[field] for field in (
            "hold_count", "long_hold", "eligible_hold_count", "recognized_holds", "premature_release",
            "reported_pauses", "reported_pauses_overlapping_a_hold",
            "release_inside_hold", "correct_eot_release", "correct_eot_model", "correct_eot_timeout",
            "completion_checks",
        )})
        count["no_automatic_release"] += row["first_release_ms"] is None
        count["premature_release_with_long_hold"] += row["long_hold"] and row["premature_release"]
    return {
        "samples": len(rows), **count,
        "decision_delay_p50_ms": round(float(np.percentile(delay, 50)), 1) if delay else None,
        "decision_delay_p90_ms": round(float(np.percentile(delay, 90)), 1) if delay else None,
        "decision_delay_count": len(delay),
    }


def run(parquet: Path, output: Path) -> None:
    model = SmartTurn(ROOT / "models")
    rows = []
    corpus = pq.ParquetFile(parquet)
    for batch in corpus.iter_batches(batch_size=16, columns=["id", "audio", "language", "duration", "silence_spans"]):
        for row in batch.to_pylist():
            pcm, sr = sf.read(BytesIO(row["audio"]["bytes"]), dtype="int16")
            if sr != RATE or pcm.ndim != 1 or row["language"] != "zh":
                raise ValueError(f"Expected Mandarin 16 kHz mono audio: {row['id']}")
            for policy, scorer in (("fixed", None), ("smart", model), ("adaptive", model)):
                rows.append(score_turn(row, trace(pcm, scorer, policy=policy), policy))
    output.mkdir(parents=True, exist_ok=False)
    with (output / "turns.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "metrics.json", {
        "dataset": "livekit/eot-bench-data / zh / validation",
        "clock": "causal 20 ms PCM, simulated without wall-clock waits",
        "appended_silence_ms": TAIL_MS,
        "fixed_silence_ms": SILENCE_MS,
        "smart_timeout_ms": TIMEOUT_MS,
        "adaptive_energy_gate_dbfs": MIN_VOICE_DBFS,
        "reported_pause_min_ms": REPORTED_PAUSE_MS,
        "reference_pause_min_ms": REFERENCE_PAUSE_MS,
        "policies": {policy: summarize([r for r in rows if r["policy"] == policy])
                     for policy in ("fixed", "smart", "adaptive")},
    })
    print(f"Scored {len(rows) // 3} recordings across fixed/smart/adaptive. {output / 'metrics.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=ROOT / "data/eot_bench/zh-validation.parquet")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.parquet, args.output)
