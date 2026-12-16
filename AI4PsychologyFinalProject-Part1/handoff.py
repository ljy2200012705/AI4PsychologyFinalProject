"""Structured Part 1 -> Part 2 multimodal handoff synthesis and evidence verification."""

from pathlib import Path


def align_refined_loudness(phrase: dict, level_windows: list[dict], level_basis: str) -> dict:
    """Attach the best-overlapping acoustic level window directly onto a clause."""
    start, end = phrase["start_ms"], phrase["end_ms"]
    duration = max(1, end - start)
    best = None
    best_overlap = 0
    for window in level_windows:
        overlap = min(end, window["end_ms"]) - max(start, window["start_ms"])
        if overlap >= 100 and overlap > best_overlap:
            best = window
            best_overlap = overlap
    if best is None:
        return {
            "basis": level_basis,
            "level_dbfs": None,
            "change_db": None,
            "trend": "unknown",
            "compared_to_ms": None,
            "window_ms": None,
            "overlap_ms": 0,
            "overlap_ratio": 0.0,
            "source": "unavailable",
        }
    return {
        "basis": level_basis,
        "level_dbfs": best.get(level_basis),
        "change_db": best.get("change_db"),
        "trend": best.get("trend", "unknown"),
        "compared_to_ms": best.get("compared_to_ms"),
        "window_ms": [best["start_ms"], best["end_ms"]],
        "overlap_ms": best_overlap,
        "overlap_ratio": round(min(1.0, best_overlap / duration), 2),
        "source": "acoustic_level_window",
    }


def summarize_clause_nonverbal(phrase: dict) -> dict:
    """Build strictly availability-gated, verifiable non-verbal cue evidence for one clause."""
    available = phrase["available"]
    seg_id = phrase["segment_id"]
    cues: list[str] = []
    evidence: list[dict] = []
    withdrawal_dims: list[str] = []

    # 1. Pause before clause (audio modality)
    grade = phrase.get("pause_grade")
    pause_before = phrase.get("pause_before")
    pause_ms = phrase.get("pause_before_ms")
    if available.get("audio") and pause_before is not None and grade in {"brief_breath", "hesitation", "long_hesitation"}:
        cue_name = {
            "brief_breath": "brief_pause",
            "hesitation": "hesitation_pause",
            "long_hesitation": "long_hesitation_pause",
        }[grade]
        cues.append(cue_name)
        evidence.append({
            "segment_id": seg_id,
            "modality": "audio",
            "dimension": "pause",
            "cue": cue_name,
            "time_range_ms": [pause_before["start_ms"], pause_before["end_ms"]],
            "detail": f"句前停顿 {pause_ms} ms",
            "available": True,
        })
        if grade in {"hesitation", "long_hesitation"}:
            withdrawal_dims.append("pause")

    # 2. Refined loudness trend (audio modality; falls back to legacy eGeMAPS only if refined unavailable)
    refined = phrase.get("refined_loudness") or {}
    loud_trend = refined.get("trend", "unknown")
    if available.get("audio") and loud_trend in {"quieter", "louder"} and refined.get("window_ms"):
        cue_name = f"voice_{loud_trend}"
        cues.append(cue_name)
        change_db = refined.get("change_db")
        sign = "+" if change_db is not None and change_db > 0 else ""
        detail = f"相对前窗音量{('变轻' if loud_trend == 'quieter' else '变响')}（{sign}{change_db} dB）"
        evidence.append({
            "segment_id": seg_id,
            "modality": "audio",
            "dimension": "loudness",
            "cue": cue_name,
            "time_range_ms": list(refined["window_ms"]),
            "detail": detail,
            "available": True,
        })
        if loud_trend == "quieter":
            withdrawal_dims.append("quieter")

    # 3. Relative speech rate prosody (audio + text modality)
    prosody = phrase.get("prosody") or {}
    rate_trend = prosody.get("rate_trend", "unknown")
    if available.get("audio") and available.get("text") and rate_trend in {"slower", "faster"}:
        cue_name = f"speech_{rate_trend}"
        cues.append(cue_name)
        pct = prosody.get("rate_change_pct")
        sign = "+" if pct is not None and pct > 0 else ""
        cps = prosody.get("chars_per_sec")
        detail = f"语速{('放缓' if rate_trend == 'slower' else '加快')}（{cps} 字/秒，{sign}{pct}%）"
        evidence.append({
            "segment_id": seg_id,
            "modality": "audio",
            "dimension": "prosody",
            "cue": cue_name,
            "time_range_ms": [phrase["start_ms"], phrase["end_ms"]],
            "detail": detail,
            "available": True,
        })
        if rate_trend == "slower":
            withdrawal_dims.append("slower")

    # 4. Visual head/gaze downward cue (strictly gated by available.video)
    head = phrase.get("head") or {}
    if available.get("video") and head.get("state") == "down" and head.get("events"):
        cue_kind = head.get("cue_kind") or "head_down"
        cues.append(cue_kind)
        first_ev = head["events"][0]
        last_ev = head["events"][-1]
        label_zh = {
            "head_down": "明显低头",
            "head_and_gaze_down": "轻度低头伴视线向下",
            "gaze_down": "持续视线向下",
        }.get(cue_kind, "低头")
        dp = head.get("peak_pitch_delta_deg")
        dg = head.get("peak_gaze_down_delta")
        parts = []
        if dp is not None:
            parts.append(f"俯仰 +{dp}°")
        if dg is not None:
            parts.append(f"视线 +{dg:.2f}")
        extra = f"（{'，'.join(parts)}，持续 {head.get('down_duration_ms', 0)} ms）" if parts else ""
        evidence.append({
            "segment_id": seg_id,
            "modality": "video",
            "dimension": "vision",
            "cue": cue_kind,
            "time_range_ms": [first_ev["start_ms"], last_ev["end_ms"]],
            "detail": f"{label_zh}{extra}",
            "available": True,
        })
        withdrawal_dims.append("vision_down")

    if len(withdrawal_dims) >= 2:
        cooccurrence = "multimodal_withdrawal_cluster"
    elif "voice_louder" in cues and "speech_faster" in cues:
        cooccurrence = "acoustic_emphasis_cluster"
    elif cues:
        cooccurrence = "single_modality_cue"
    else:
        cooccurrence = "neutral"

    return {
        "salient_cues": cues,
        "withdrawal_dimensions": withdrawal_dims,
        "cooccurrence": cooccurrence,
        "evidence": evidence,
    }


def build_turn_handoff(record: dict) -> dict:
    """Generate the Part 1 -> Part 2 turn-level verifiable handoff summary."""
    clauses = record.get("clauses", [])
    total = len(clauses)
    text_ok = sum(1 for c in clauses if c["available"]["text"])
    audio_ok = sum(1 for c in clauses if c["available"]["audio"])
    video_ok = sum(1 for c in clauses if c["available"]["video"])
    unavail_video = [
        {"segment_id": c["segment_id"], "reason": c["head"].get("reason")}
        for c in clauses if not c["available"]["video"]
    ]
    unavail_audio = [c["segment_id"] for c in clauses if not c["available"]["audio"]]

    salient_segments = []
    clusters = []
    observations = []
    cues_by_dim = {"pause": 0, "loudness": 0, "prosody": 0, "vision": 0}
    total_evidence = 0

    for clause in clauses:
        nv = clause.get("nonverbal_summary") or {}
        ev = nv.get("evidence", [])
        if ev:
            salient_segments.append(clause["segment_id"])
            total_evidence += len(ev)
            for item in ev:
                dim = item.get("dimension")
                if dim in cues_by_dim:
                    cues_by_dim[dim] += 1
            snippet = clause.get("text") or "〔无转写〕"
            details = "；".join(item["detail"] for item in ev)
            observations.append({
                "segment_id": clause["segment_id"],
                "time_range_ms": [clause["start_ms"], clause["end_ms"]],
                "text": snippet,
                "cooccurrence": nv.get("cooccurrence"),
                "summary": f"{clause['segment_id']}（“{snippet}”）：{details}",
            })
        if nv.get("cooccurrence") in {"multimodal_withdrawal_cluster", "acoustic_emphasis_cluster"}:
            clusters.append({
                "segment_id": clause["segment_id"],
                "text": clause.get("text"),
                "pattern": nv["cooccurrence"],
                "dimensions": nv.get("withdrawal_dimensions", []),
                "cues": nv.get("salient_cues", []),
            })

    return {
        "schema": "part1_to_part2_v1",
        "turn_id": record["turn_id"],
        "endpoint_state": record["endpoint"]["state"],
        "modality_availability": {
            "text_ratio": round(text_ok / total, 2) if total else 0.0,
            "audio_ratio": round(audio_ok / total, 2) if total else 0.0,
            "video_ratio": round(video_ok / total, 2) if total else 0.0,
            "unavailable_video_segments": unavail_video,
            "unavailable_audio_segments": unavail_audio,
        },
        "salient_segments": salient_segments,
        "multimodal_clusters": clusters,
        "observations": observations,
        "information_gain": {
            "total_clauses": total,
            "clauses_with_nonverbal_cues": len(salient_segments),
            "nonverbal_coverage_ratio": round(len(salient_segments) / total, 2) if total else 0.0,
            "verifiable_cue_count": total_evidence,
            "cues_by_dimension": cues_by_dim,
        },
    }


def verify_turn_handoff(record: dict, *, record_dir: Path | None = None) -> dict:
    """Verify Part 1 -> Part 2 grounding contract (PPT Slide 09 Footnote 1)."""
    errors: list[str] = []
    clauses = record.get("clauses", [])
    by_id = {c["segment_id"]: c for c in clauses}

    # 1. Clause interval integrity
    for c in clauses:
        if not (0 <= c["start_ms"] < c["end_ms"]):
            errors.append(f"Invalid interval on {c['segment_id']}: {c['start_ms']}..{c['end_ms']}")
        if c["head"]["state"] == "unknown" and c["available"]["video"]:
            errors.append(f"Video availability mismatch on {c['segment_id']}")
        if c["head"]["state"] != "unknown" and not c["available"]["video"]:
            errors.append(f"Video state non-unknown while unavailable on {c['segment_id']}")

    # 2. Causality bounds
    causal = record.get("causal") or {}
    through = causal.get("input_through_us", 0)
    if causal.get("alignment_audio_through_us", 0) > through:
        errors.append("alignment_audio_through_us exceeds input_through_us")
    v_through = causal.get("vision_through_us")
    if v_through is not None and v_through > through:
        errors.append("vision_through_us exceeds input_through_us")
    for idx, check in enumerate(record.get("endpoint", {}).get("checks", [])):
        if check["audio_through_us"] > check["input_through_us"] or check["input_through_us"] > through:
            errors.append(f"Endpoint check {idx} violates causality bounds")

    # 3. Acoustic level window segment references
    acoustic = record.get("acoustic")
    if acoustic:
        for idx, win in enumerate(acoustic.get("level_windows", [])):
            for seg_id in win.get("segment_ids", []):
                if seg_id not in by_id:
                    errors.append(f"Acoustic window {idx} cites missing segment {seg_id}")

    # 4. Non-verbal evidence pointers and availability gating
    checked_evidence = 0
    for c in clauses:
        nv = c.get("nonverbal_summary") or {}
        for ev in nv.get("evidence", []):
            checked_evidence += 1
            seg_id = ev.get("segment_id")
            if seg_id != c["segment_id"] or seg_id not in by_id:
                errors.append(f"Evidence cites mismatched segment {seg_id} in {c['segment_id']}")
            mod = ev.get("modality")
            if not ev.get("available") or not c["available"].get(mod):
                errors.append(f"Evidence cites unavailable modality {mod!r} on {c['segment_id']}")
            tr = ev.get("time_range_ms")
            if not (isinstance(tr, list) and len(tr) == 2 and 0 <= tr[0] < tr[1]):
                errors.append(f"Invalid evidence time_range_ms on {c['segment_id']}: {tr}")
        if not c["available"]["video"]:
            vis_ev = [e for e in nv.get("evidence", []) if e.get("modality") == "video"]
            if vis_ev:
                errors.append(f"Unavailable video cited on {c['segment_id']}")

    # 5. Top-level handoff references
    handoff = record.get("handoff") or {}
    for seg_id in handoff.get("salient_segments", []):
        if seg_id not in by_id:
            errors.append(f"Handoff salient_segments cites missing segment {seg_id}")
    for obs in handoff.get("observations", []):
        if obs.get("segment_id") not in by_id:
            errors.append(f"Handoff observation cites missing segment {obs.get('segment_id')}")
    for cl in handoff.get("multimodal_clusters", []):
        if cl.get("segment_id") not in by_id:
            errors.append(f"Handoff cluster cites missing segment {cl.get('segment_id')}")

    # 6. Media replay file existence
    if record_dir is not None:
        media_path = (record_dir / record["media"]).resolve()
        if not media_path.is_file():
            errors.append(f"Replay media missing: {media_path}")

    return {
        "valid": not errors,
        "errors": errors,
        "checked_segments": len(clauses),
        "checked_evidence": checked_evidence,
    }
