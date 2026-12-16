import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from acoustics import SpeechRefiner, intensity_windows, resumed_pauses, rms_intensity_windows, speech_intervals
from cues import (
    FaceCues, Pose, clause_prosody, head_motion, split_phrases, visual_hesitation_active,
)
from endpoint import (
    AudioBlock, Endpointer, HOP, MIN_VOICE_DBFS, RATE, Turn, VoiceTurns,
)
from handoff import align_refined_loudness, build_turn_handoff, summarize_clause_nonverbal, verify_turn_handoff
from media import InputClock, PCMBlocks
from validate import cohen_kappa, compute_iaa, edit_distance, match_clauses


class EndpointTests(unittest.TestCase):
    def test_1200_ms_pause_does_not_close_turn(self):
        endpoint = Endpointer()
        block = np.zeros(HOP, dtype="<i2")
        turns = [
            turn for i in range(160)
            if (turn := endpoint.step(AudioBlock(i * HOP, block), i < 10 or 70 <= i < 85))
        ]
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].voice, ((0, 200), (1400, 1700)))
        self.assertEqual((turns[0].decision_ms, turns[0].trigger), (3200, "silence"))
        self.assertIsNone(endpoint.flush())

    def test_manual_keeps_its_own_trigger(self):
        endpoint = Endpointer()
        block = np.zeros(HOP, dtype="<i2")
        for i in range(10):
            self.assertIsNone(endpoint.step(AudioBlock(i * HOP, block), True))
        self.assertEqual(endpoint.step(AudioBlock(10 * HOP, block), False, True).trigger, "manual")

    def test_discontinuous_pcm_preserves_absolute_offset(self):
        blocks = PCMBlocks()
        audio = np.full(HOP, 123, dtype="<i2")
        first = list(blocks.add(1600, audio))[0]
        second, third = list(blocks.add(1600 + 2 * HOP, audio))
        self.assertEqual([first.start_ms, second.start_ms, third.start_ms], [100, 120, 140])
        np.testing.assert_array_equal(second.pcm, np.zeros(HOP))

    def test_release_waits_for_source_dependency_and_stays_monotone(self):
        now = 0

        def sleep(value):
            nonlocal now
            now += round(value * 1e9)

        clock = InputClock(paced=True, until_ms=55, now_ns=lambda: now, sleep=sleep)
        audio = AudioBlock(0, np.ones(HOP, dtype="<i2"), source_through_us=50_000)
        self.assertEqual(audio.end_ms, 20)
        self.assertTrue(clock.admit(audio.available_us))
        self.assertEqual(now, 50_000_000)
        self.assertTrue(clock.admit(37_000))
        self.assertEqual(clock.through_us, 50_000)
        self.assertFalse(clock.admit(55_001))
        self.assertEqual(now, 50_000_000)
        self.assertTrue(clock.cutoff)
        with self.assertRaises(ValueError):
            VoiceTurns().step(audio, 49_999)

    def test_low_completion_score_waits_through_a_long_pause(self):
        candidate_audio = []

        def score(audio):
            candidate_audio.append(audio.copy())
            return 0.1 if len(candidate_audio) == 1 else 0.9

        endpoint = Endpointer(score)
        turns = []
        for i in range(210):
            # 200 ms of speech, 1800 ms pause, 200 ms continuation.
            voiced = i < 10 or 100 <= i < 110
            pcm = np.full(HOP, i, dtype="<i2")
            turn = endpoint.step(AudioBlock(i * HOP, pcm), voiced)
            if turn:
                turns.append(turn)
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].voice, ((0, 200), (2000, 2200)))
        self.assertEqual(turns[0].decision_ms, 3700)
        self.assertEqual([p.probability for p in turns[0].checks], [0.1, 0.9])
        self.assertEqual(int(candidate_audio[0].max()), 19)
        self.assertTrue(all(p.audio_through_us <= p.input_through_us for p in turns[0].checks))

    def test_timeout_and_media_end_remain_distinct(self):
        for trigger, blocks in (("eof", 101), ("timeout", 130)):
            pointer = Endpointer(lambda audio: 0.1)
            pcm = np.zeros(HOP, dtype="<i2")
            turn = None
            for i in range(blocks):
                turn = pointer.step(AudioBlock(i * HOP, pcm), i < 10)
            self.assertEqual((turn or pointer.flush()).trigger, trigger)

    def test_adaptive_endpoint_protects_pause_during_visual_hesitation_and_releases_when_cleared(self):
        # Moderate Smart Turn probability (0.68): audio-only smart would cut at 1500ms,
        # but adaptive waits while visual hesitation is active, then continues on resume.
        scores = [0.68, 0.92]
        endpoint = Endpointer(lambda _audio: scores.pop(0), adaptive=True)
        pcm = np.zeros(HOP, dtype="<i2")
        turns = []
        for i in range(210):
            # 200ms speech, 1700ms pause (visual hesitation active during pause), 200ms continuation
            voiced = i < 10 or 95 <= i < 105
            hesitating = 10 <= i < 95
            turn = endpoint.step(AudioBlock(i * HOP, pcm), voiced, visual_hesitation=hesitating)
            if turn:
                turns.append(turn)
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].voice, ((0, 200), (1900, 2100)))
        self.assertTrue(turns[0].checks[0].visual_hesitation)
        self.assertEqual(turns[0].checks[0].threshold, 0.85)
        self.assertEqual(turns[0].decision_ms, 3600)

        # If speaker looks back up after 1.5s without resuming speech, commit promptly instead of waiting 2.7s.
        endpoint2 = Endpointer(lambda _audio: 0.68, adaptive=True)
        released_at = None
        for i in range(130):
            voiced = i < 10
            hesitating = i < 95  # clears at 1900ms (1700ms silence)
            turn = endpoint2.step(AudioBlock(i * HOP, pcm), voiced, visual_hesitation=hesitating)
            if turn:
                released_at = turn.decision_ms
                break
        self.assertEqual(released_at, 1920)

    def test_energy_gate_suppresses_ultra_quiet_noise_ghost_turns(self):
        voice = VoiceTurns(lambda _audio: 0.98, energy_gate_dbfs=MIN_VOICE_DBFS, adaptive=True)
        # Tiny -68 dBFS hiss should never start a ghost turn.
        hiss = np.full(HOP, 12, dtype="<i2")
        turns = []
        for i in range(120):
            blk = AudioBlock(i * HOP, hiss if i < 6 else np.zeros(HOP, dtype="<i2"))
            turn = voice.step(blk, blk.available_us)
            if turn:
                turns.append(turn)
        self.assertEqual(turns, [])
        self.assertIsNone(voice.endpoint.flush())


class CueTests(unittest.TestCase):
    def test_acoustic_refinement_rejects_unadmitted_audio(self):
        refiner = object.__new__(SpeechRefiner)
        audio = np.zeros(HOP, dtype="<i2")
        record = Turn(0, audio, ((0, 20),), 18, "cutoff", 18_000, 20_000)
        with self.assertRaisesRegex(ValueError, "beyond"):
            refiner(record)

    def test_silero_intervals_skip_isolated_spikes_and_keep_resume(self):
        probabilities = np.array([.9, .6, .4, .36] + [.1] * 7 + [.8, .7, .8, .7] + [.1, .8, .1])
        voice = speech_intervals(probabilities, 0, len(probabilities) * 512)
        self.assertEqual(voice, ((0, 128), (352, 480)))
        self.assertEqual(resumed_pauses(voice), [{"start_ms": 128, "end_ms": 352, "duration_ms": 224}])

    def test_pcm_level_windows_report_gain_without_asr_segmentation(self):
        signal = np.sin(np.arange(12800) * (2 * np.pi * 400 / RATE))
        waveform = np.concatenate((.12 * signal, np.zeros(3200), .25 * signal, np.zeros(3200), .08 * signal))
        pcm = (waveform * 32768).astype("<i2")
        windows = intensity_windows(pcm, 0, ((0, 800), (1000, 1800), (2000, 2800)))
        self.assertEqual([item["trend"] for item in windows], ["unknown", "louder", "quieter"])
        self.assertAlmostEqual(windows[1]["change_db"], 6.38, places=1)
        self.assertIsNone(windows[0]["compared_to_ms"])
        self.assertEqual(windows[2]["compared_to_ms"], [1000, 1800])

    def test_short_gap_and_brief_sound_do_not_replace_loudness_baseline(self):
        def tone(ms, gain):
            return gain * np.sin(np.arange(ms * 16) * (2 * np.pi * 400 / RATE))

        signal = np.concatenate((tone(720, .12), np.zeros(120 * 16), tone(660, .12),
                                 np.zeros(240 * 16), tone(350, .20), np.zeros(240 * 16),
                                 tone(720, .25)))
        pcm = (signal * 32768).astype("<i2")
        voice = ((0, 720), (840, 1500), (1740, 2090), (2330, 3050))
        windows = intensity_windows(pcm, 0, voice)
        self.assertEqual([(w["start_ms"], w["end_ms"]) for w in windows],
                         [(0, 1500), (2320, 3040)])
        self.assertEqual(windows[1]["compared_to_ms"], [0, 1500])
        self.assertEqual(windows[1]["trend"], "louder")

    def test_mean_energy_keeps_the_quiet_part_of_a_window(self):
        wave = np.sin(np.arange(16000) * (2 * np.pi * 400 / RATE))
        prior = .25 * wave
        current = np.where(np.arange(len(wave)) < 6400, .25, .04) * wave * np.linspace(.97, 1.03, len(wave))
        pcm = (np.concatenate((prior, np.zeros(3840), current)) * 32768).astype("<i2")
        voice = ((0, 1000), (1240, 2240))
        self.assertEqual(rms_intensity_windows(pcm, 0, voice)[1]["trend"], "similar")
        windows = intensity_windows(pcm, 0, voice)
        expected = 10 * np.log10(np.mean(current ** 2) / np.mean(prior ** 2))
        self.assertAlmostEqual(windows[1]["change_db"], expected, delta=.10)
        self.assertEqual(windows[1]["trend"], "quieter")

    def test_pause_is_linked_to_following_phrase_and_graded(self):
        phrases = split_phrases(
            list("总觉得我该去"), ["_"] * 6,
            [(200, 300), (300, 420), (420, 920), (1750, 1850), (1850, 1950), (1950, 2100)],
            ((180, 580), (1770, 2110)),
        )
        self.assertEqual([phrase["text"] for phrase in phrases], ["总觉得", "我该去"])
        self.assertEqual((phrases[0]["end_ms"], phrases[1]["start_ms"]), (580, 1770))
        self.assertEqual(phrases[1]["pause_before_ms"], 1190)
        self.assertEqual(phrases[1]["pause_grade"], "long_hesitation")

    def test_brief_240ms_pause_attaches_at_existing_punctuation_boundary(self):
        phrases = split_phrases(
            list("好的我去"), ["_", "，", "_", "。"],
            [(100, 200), (200, 400), (640, 760), (760, 900)],
            ((100, 400), (640, 900)),
        )
        self.assertEqual(len(phrases), 2)
        self.assertEqual(phrases[1]["pause_before_ms"], 240)
        self.assertEqual(phrases[1]["pause_grade"], "brief_breath")

    def test_frame_at_end_is_excluded_and_missing_face_is_unknown(self):
        poses = (Pose(0, 3), Pose(100, 25), Pose(200, 26), Pose(300, None), Pose(400, None))
        self.assertEqual(head_motion(0, 200, poses, 3)["state"], "no_down_observed")
        self.assertEqual(head_motion(100, 300, poses, 3)["state"], "down")
        self.assertEqual(head_motion(300, 500, poses, 3)["state"], "unknown")

    def test_adaptive_baseline_tracks_upward_settling_and_rejects_head_down_poisoning(self):
        from collections import deque
        fc = object.__new__(FaceCues)
        fc.adaptive = True
        fc.calibration = deque(maxlen=6)
        fc.neutral_pitch = deque(maxlen=50)
        fc.neutral_gaze = deque(maxlen=50)
        fc.baseline = None
        fc.gaze_baseline = None

        # Initial 6 frames slightly tilted (6 deg), then neutral settles to 0 deg for 12 frames.
        poses = []
        t = 0
        for p in [6.5, 6.0, 5.5, 5.0, 4.5, 4.0]:
            bp, bg = fc._update_calibration(p, 0.08)
            poses.append(Pose(t, p, look_down=0.08, baseline_pitch_deg=bp, baseline_gaze_down=bg))
            t += 100
        for _ in range(12):
            bp, bg = fc._update_calibration(0.0, 0.07)
            poses.append(Pose(t, 0.0, look_down=0.07, baseline_pitch_deg=bp, baseline_gaze_down=bg))
            t += 100
        # Sustained subtle head+gaze down (+9.5 deg pitch, +0.60 gaze) for 600ms must NOT poison baseline!
        start_down = t
        for _ in range(6):
            bp, bg = fc._update_calibration(9.5, 0.67)
            poses.append(Pose(t, 9.5, look_down=0.67, baseline_pitch_deg=bp, baseline_gaze_down=bg))
            t += 100
        self.assertLess(fc.baseline, 1.5)
        motion = head_motion(start_down, t, tuple(poses), fc.baseline, adaptive=True)
        self.assertEqual(motion["state"], "down")
        self.assertEqual(motion["cue_kind"], "head_and_gaze_down")
        self.assertTrue(visual_hesitation_active(poses, t - 100, fc.baseline))
        # Legacy fixed 12 deg threshold against initial ~5.25 deg baseline would miss 9.5 deg!
        legacy = head_motion(start_down, t, tuple(poses), 5.25, adaptive=False)
        self.assertEqual(legacy["state"], "no_down_observed")

    def test_blink_is_ignored_while_sustained_gaze_down_is_detected(self):
        # 200ms blink spike must NOT trigger gaze_down
        blink_poses = tuple(
            Pose(i * 100, 2.0, look_down=0.70 if i in (2, 3) else 0.08,
                 blink=0.75 if i in (2, 3) else 0.05,
                 baseline_pitch_deg=2.0, baseline_gaze_down=0.08)
            for i in range(8)
        )
        self.assertEqual(head_motion(0, 800, blink_poses, 2.0, adaptive=True)["state"], "no_down_observed")

        # 600ms sustained downward gaze (with head level) MUST trigger gaze_down
        gaze_poses = tuple(
            Pose(i * 100, 2.5, look_down=0.68 if 1 <= i <= 6 else 0.08,
                 blink=0.65 if 1 <= i <= 6 else 0.05,
                 baseline_pitch_deg=2.0, baseline_gaze_down=0.08)
            for i in range(8)
        )
        res = head_motion(0, 800, gaze_poses, 2.0, adaptive=True)
        self.assertEqual(res["state"], "down")
        self.assertEqual(res["cue_kind"], "gaze_down")

    def test_clause_prosody_and_handoff_contract_verification(self):
        history = []
        p1 = clause_prosody("她叫我好好上课", 0, 1400, ((0, 1400),), history)  # 7 chars / 1.4s = 5.0 cps
        p2 = clause_prosody("我该在医院", 2600, 4600, ((2600, 4600),), history)  # 5 chars / 2.0s = 2.5 cps (-50%)
        self.assertEqual(p1["rate_trend"], "unknown")
        self.assertEqual(p2["rate_trend"], "slower")
        self.assertEqual(p2["rate_change_pct"], -50.0)

        levels = [
            {"start_ms": 0, "end_ms": 1400, "k_weighted_dbfs": -18.0, "compared_to_ms": None, "change_db": None, "trend": "unknown"},
            {"start_ms": 2600, "end_ms": 4600, "k_weighted_dbfs": -23.5, "compared_to_ms": [0, 1400], "change_db": -5.5, "trend": "quieter"},
        ]
        c2 = {
            "segment_id": "turn-0001-s02", "text": "我该在医院", "start_ms": 2600, "end_ms": 4600,
            "pause_before_ms": 1200, "pause_before": {"start_ms": 1400, "end_ms": 2600},
            "pause_grade": "long_hesitation",
            "loudness": {"trend": "quieter", "voiced_frames": 100},
            "refined_loudness": align_refined_loudness({"start_ms": 2600, "end_ms": 4600}, levels, "k_weighted_dbfs"),
            "prosody": p2,
            "head": {
                "state": "down", "cue_kind": "head_and_gaze_down", "peak_pitch_delta_deg": 9.5,
                "peak_gaze_down_delta": 0.62, "down_duration_ms": 600,
                "events": [{"label": "head_and_gaze_down", "start_ms": 2800, "end_ms": 3400}],
            },
            "available": {"text": True, "audio": True, "video": True},
        }
        c2["nonverbal_summary"] = summarize_clause_nonverbal(c2)
        self.assertEqual(c2["nonverbal_summary"]["cooccurrence"], "multimodal_withdrawal_cluster")
        self.assertEqual(len(c2["nonverbal_summary"]["withdrawal_dimensions"]), 4)

        record = {
            "schema_version": 2, "turn_id": "turn-0001", "media": "dummy.mp4",
            "endpoint": {"policy": "adaptive", "state": "predicted_end", "checks": [], "resumed_pauses": []},
            "acoustic": {"level_windows": [dict(levels[1], segment_ids=["turn-0001-s02"])]},
            "causal": {"input_through_us": 6_000_000, "alignment_audio_through_us": 4_800_000, "vision_through_us": 5_900_000},
            "clauses": [c2],
        }
        record["handoff"] = build_turn_handoff(record)
        check = verify_turn_handoff(record)
        self.assertTrue(check["valid"], check["errors"])
        self.assertEqual(record["handoff"]["information_gain"]["verifiable_cue_count"], 4)

        # Corrupt video availability: verifier must catch unavailable video citation!
        c2["available"]["video"] = False
        bad = verify_turn_handoff(record)
        self.assertFalse(bad["valid"])

    def test_dual_annotator_iaa_and_consensus(self):
        self.assertEqual(cohen_kappa([("down", "down"), ("no_down_observed", "no_down_observed")]), 1.0)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            man_a = {"samples": [{"id": "clip1", "media": "clip1.mp4", "expected_turns": 1, "clauses": [
                {"text": "我该在医院", "start_ms": 1000, "end_ms": 2000, "head": "down", "loudness": "quieter", "pause_before_ms": 1200}
            ]}]}
            man_b = {"samples": [{"id": "clip1", "media": "clip1.mp4", "expected_turns": 1, "clauses": [
                {"text": "我该在医院", "start_ms": 1080, "end_ms": 2040, "head": "down", "loudness": "quieter", "pause_before_ms": 1240}
            ]}]}
            pa, pb = root / "a.json", root / "b.json"
            pa.write_text(json.dumps(man_a, ensure_ascii=False), encoding="utf-8")
            pb.write_text(json.dumps(man_b, ensure_ascii=False), encoding="utf-8")
            report = compute_iaa(pa, pb, root / "out")
            self.assertEqual(report["clause_matching_f1"], 1.0)
            self.assertEqual(report["boundary_mae_ms"], 60.0)
            self.assertEqual(report["cues"]["head"]["cohen_kappa"], 1.0)
            self.assertTrue((root / "out" / "consensus.json").is_file())

    def test_word_inside_second_phrase_does_not_steal_the_pause(self):
        phrases = split_phrases(
            list("完了我去"), ["_", "。", "_", "。"],
            [(100, 200), (200, 700), (700, 860), (860, 1000)],
            ((100, 400), (880, 1000)),
        )
        self.assertEqual([phrase["text"] for phrase in phrases], ["完了。", "我去。"])
        self.assertEqual(phrases[1]["pause_before_ms"], 480)

    def test_reference_matching_does_not_pair_nonoverlapping_repeated_text(self):
        first = {"text": "我该去", "start_ms": 0, "end_ms": 200}
        last = {"text": "我该去", "start_ms": 700, "end_ms": 900}
        self.assertEqual(match_clauses([first, last], [last]), ((1, 0),))
        self.assertEqual(edit_distance("我该去", "我就去"), 1)


if __name__ == "__main__":
    unittest.main()
