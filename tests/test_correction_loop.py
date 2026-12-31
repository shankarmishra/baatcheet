from __future__ import annotations

import json
from pathlib import Path
import sys
import types
from typing import Any

import pytest

from baatcheet_stt.correction.loop import (
    LoopConfig,
    _apply_clip_outcome,
    read_jsonl,
    run_correction_loop,
)
from baatcheet_stt.correction.stt_adapters import (
    IndicConformerAdapter,
    Qwen3ASRAdapter,
    SttModelAdapter,
    StubSttAdapter,
)
from baatcheet_stt.correction.text_utils import check_entities_preserved
from baatcheet_stt.correction.verifier import VerificationResult, verify_clip
from baatcheet_stt.training.exporters import export_indicconformer_nemo
from conftest import make_manifest_record, run_cli, write_jsonl


class _SpyOneByOneAdapter(SttModelAdapter):
    """Test adapter that records manifest/log counts on disk BEFORE each clip finishes."""

    def __init__(
        self,
        model_name: str,
        responses: dict[str, str],
        output_manifest: Path,
        log_file: Path,
    ) -> None:
        self.model_name = model_name
        self.responses = responses
        self.output_manifest = output_manifest
        self.log_file = log_file
        self.observed_log_counts: list[int] = []
        self.observed_verified_or_corrected_counts: list[int] = []

    def transcribe(self, audio_filepath: str, language_hint: str = "hi") -> dict[str, Any]:
        log_rows = read_jsonl(self.log_file)
        manifest_rows = read_jsonl(self.output_manifest)
        self.observed_log_counts.append(len(log_rows))
        self.observed_verified_or_corrected_counts.append(
            sum(
                1
                for r in manifest_rows
                if r.get("verification_status") in {"verified", "corrected"}
            )
        )
        stem = Path(audio_filepath).stem
        return {
            "model": self.model_name,
            "transcript": self.responses.get(stem, ""),
            "measurement_status": "dry_run_stub",
            "detail": "spy stub",
            "confidence": 0.95,
        }


class TestCorrectionLoopOneByOneAndUpdates:
    def test_evaluates_both_models_and_persists_one_by_one(self, tmp_path: Path) -> None:
        # Clip 1: accurate via OI-WER script variant ("मीटिंग" / "कैंसल")
        rec1 = make_manifest_record(
            tmp_path,
            utt_id="clip_1",
            text="मुझे meeting cancel करनी है",
            variants=[["मुझे"], ["meeting", "मीटिंग"], ["cancel", "कैंसिल", "कैंसल"], ["करनी"], ["है"]],
            speaker="spk_1",
            session="ses_1",
            duration=3.0,
            verification_status="pending",
        )
        # Clip 2: inaccurate verbatim text (missing negation "नहीं" & wrong word) that both models agree on
        rec2 = make_manifest_record(
            tmp_path,
            utt_id="clip_2",
            text="मुझे घर जाना है",
            variants=[["मुझे"], ["घर"], ["जाना"], ["है"]],
            speaker="spk_2",
            session="ses_2",
            duration=2.5,
            verification_status="pending",
        )

        input_manifest = tmp_path / "curated_manifest.jsonl"
        output_manifest = tmp_path / "corrected_manifest.jsonl"
        log_file = tmp_path / "correction_log.jsonl"
        state_file = tmp_path / "loop_state.json"
        write_jsonl(input_manifest, [rec1, rec2])

        qwen_spy = _SpyOneByOneAdapter(
            "qwen3_asr",
            {
                "clip_1": "मुझे मीटिंग कैंसल करनी है",
                "clip_2": "मुझे घर नहीं जाना है",
            },
            output_manifest=output_manifest,
            log_file=log_file,
        )
        indic_stub = StubSttAdapter(
            "indicconformer",
            responses={
                "clip_1": "मुझे मीटिंग कैंसल करनी है",
                "clip_2": "मुझे घर नहीं जाना है",
            },
        )

        state = run_correction_loop(
            input_manifest=input_manifest,
            output_manifest=output_manifest,
            log_file=log_file,
            state_file=state_file,
            config=LoopConfig(batch_size=10, max_iterations=3, target_accuracy_pct=100.0),
            adapters={"qwen3_asr": qwen_spy, "indicconformer": indic_stub},
        )

        # One-by-one proof: before clip_2 was transcribed, clip_1 was ALREADY saved to disk!
        assert qwen_spy.observed_log_counts == [0, 1]
        assert qwen_spy.observed_verified_or_corrected_counts == [0, 1]

        assert state["status"] == "completed"
        assert state["clips_processed"] == 2
        assert state["clips_verified"] == 1
        assert state["clips_corrected"] == 1

        saved = {r["id"]: r for r in read_jsonl(output_manifest)}
        assert saved["clip_1"]["verification_status"] == "verified"
        assert saved["clip_1"]["corrected_transcript"] == "मुझे meeting cancel करनी है"

        c2 = saved["clip_2"]
        assert c2["verification_status"] == "corrected"
        assert c2["corrected_transcript"] == "मुझे घर नहीं जाना है"
        assert c2["text"] == "मुझे घर नहीं जाना है"
        assert c2["text_verbatim"] == "मुझे घर जाना है"
        assert c2["chars_per_sec"] == pytest.approx(round(len("मुझे घर नहीं जाना है") / 2.5, 2))
        # Stale 4-word variants must be rebuilt to match 5-word corrected text
        assert len(c2["variants"]) == 5
        assert [slot[0] for slot in c2["variants"]] == ["मुझे", "घर", "नहीं", "जाना", "है"]

        logs = read_jsonl(log_file)
        assert len(logs) == 2
        assert "indicconformer" in logs[0]["model_results"]
        assert "qwen3_asr" in logs[0]["model_results"]
        assert logs[1]["action"] == "corrected"
        assert logs[1]["previous_text"] == "मुझे घर जाना है"
        assert logs[1]["updated_text"] == "मुझे घर नहीं जाना है"


class TestCorrectionLoopStoppingAndResume:
    def _make_pending_clips(self, tmp_path: Path, count: int) -> tuple[Path, dict[str, str], dict[str, str]]:
        records = []
        qwen_map: dict[str, str] = {}
        indic_map: dict[str, str] = {}
        for i in range(count):
            cid = f"c_{i:02d}"
            txt = f"यह टेस्ट वाक्य संख्या {i} है"
            records.append(
                make_manifest_record(
                    tmp_path,
                    utt_id=cid,
                    text=txt,
                    speaker=f"spk_{i:02d}",
                    session=f"ses_{i:02d}",
                    verification_status="pending",
                )
            )
            qwen_map[cid] = txt
            indic_map[cid] = txt
        in_path = tmp_path / "curated.jsonl"
        write_jsonl(in_path, records)
        return in_path, qwen_map, indic_map

    def test_stop_target_accuracy_reached(self, tmp_path: Path) -> None:
        in_path, q_map, i_map = self._make_pending_clips(tmp_path, 4)
        state = run_correction_loop(
            input_manifest=in_path,
            output_manifest=tmp_path / "corrected.jsonl",
            log_file=tmp_path / "log.jsonl",
            state_file=tmp_path / "state.json",
            config=LoopConfig(batch_size=2, max_iterations=5, max_clips=10, target_accuracy_pct=50.0),
            adapters={
                "qwen3_asr": StubSttAdapter("qwen3_asr", responses=q_map),
                "indicconformer": StubSttAdapter("indicconformer", responses=i_map),
            },
        )
        assert state["stop_reason"] == "target_accuracy_reached"
        assert state["iterations_completed"] == 1
        assert state["clips_processed"] == 2

    def test_stop_max_iterations_reached(self, tmp_path: Path) -> None:
        in_path, q_map, i_map = self._make_pending_clips(tmp_path, 6)
        state = run_correction_loop(
            input_manifest=in_path,
            output_manifest=tmp_path / "corrected.jsonl",
            log_file=tmp_path / "log.jsonl",
            state_file=tmp_path / "state.json",
            config=LoopConfig(
                batch_size=1,
                max_iterations=2,
                max_clips=50,
                target_accuracy_pct=99.0,
                plateau_rounds=5,
            ),
            adapters={
                "qwen3_asr": StubSttAdapter("qwen3_asr", responses=q_map),
                "indicconformer": StubSttAdapter("indicconformer", responses=i_map),
            },
        )
        assert state["stop_reason"] == "max_iterations_reached"
        assert state["iterations_completed"] == 2
        assert state["clips_processed"] == 2

    def test_stop_max_clips_reached(self, tmp_path: Path) -> None:
        in_path, q_map, i_map = self._make_pending_clips(tmp_path, 6)
        state = run_correction_loop(
            input_manifest=in_path,
            output_manifest=tmp_path / "corrected.jsonl",
            log_file=tmp_path / "log.jsonl",
            state_file=tmp_path / "state.json",
            config=LoopConfig(
                batch_size=4,
                max_iterations=5,
                max_clips=3,
                target_accuracy_pct=99.0,
                plateau_rounds=5,
            ),
            adapters={
                "qwen3_asr": StubSttAdapter("qwen3_asr", responses=q_map),
                "indicconformer": StubSttAdapter("indicconformer", responses=i_map),
            },
        )
        assert state["stop_reason"] == "max_clips_reached"
        assert state["clips_processed"] == 3

    def test_stop_plateau_reached(self, tmp_path: Path) -> None:
        # Both models disagree strongly with reference AND with each other -> unrepaired_pending -> 0% accuracy plateau
        records = [
            make_manifest_record(
                tmp_path,
                utt_id=f"p_{i}",
                text="यह पहला अलग वाक्य है",
                speaker=f"spk_{i}",
                session=f"ses_{i}",
                verification_status="pending",
            )
            for i in range(6)
        ]
        in_path = tmp_path / "curated_plateau.jsonl"
        write_jsonl(in_path, records)

        state = run_correction_loop(
            input_manifest=in_path,
            output_manifest=tmp_path / "corrected.jsonl",
            log_file=tmp_path / "log.jsonl",
            state_file=tmp_path / "state.json",
            config=LoopConfig(
                batch_size=1,
                max_iterations=5,
                max_clips=20,
                target_accuracy_pct=95.0,
                plateau_rounds=2,
                min_improvement_pct=0.5,
            ),
            adapters={
                "qwen3_asr": StubSttAdapter("qwen3_asr", default_transcript="एकदम भिन्न उत्तर"),
                "indicconformer": StubSttAdapter("indicconformer", default_transcript="तीसरा अनोखा शब्द"),
            },
        )
        assert state["stop_reason"] == "plateau_reached"
        assert state["iterations_completed"] == 2

    def test_stop_all_clips_verified_and_zero_pending_safe_exit(self, tmp_path: Path) -> None:
        # 1) All clips already verified (0 pending)
        verified_rec = make_manifest_record(
            tmp_path,
            utt_id="v1",
            text="यह सत्यापित है",
            speaker="spk_v1",
            session="ses_v1",
            verification_status="verified",
        )
        in_verified = tmp_path / "already_verified.jsonl"
        write_jsonl(in_verified, [verified_rec])
        state_v = run_correction_loop(
            input_manifest=in_verified,
            output_manifest=tmp_path / "corr_v.jsonl",
            log_file=tmp_path / "log_v.jsonl",
            state_file=tmp_path / "state_v.json",
            config=LoopConfig(batch_size=5, max_iterations=2),
        )
        assert state_v["status"] == "completed"
        assert state_v["stop_reason"] == "all_clips_verified"
        assert state_v["clips_processed"] == 0
        assert state_v["accuracy_pct"] == pytest.approx(100.0)

        # 2) Empty manifest (0 clips total) -> must not ZeroDivisionError
        in_empty = tmp_path / "empty.jsonl"
        write_jsonl(in_empty, [])
        state_e = run_correction_loop(
            input_manifest=in_empty,
            output_manifest=tmp_path / "corr_e.jsonl",
            log_file=tmp_path / "log_e.jsonl",
            state_file=tmp_path / "state_e.json",
        )
        assert state_e["status"] == "completed"
        assert state_e["stop_reason"] == "all_clips_verified"
        assert state_e["accuracy_pct"] is None

    def test_resume_skips_completed_ids_without_duplicating_logs(self, tmp_path: Path) -> None:
        in_path, q_map, i_map = self._make_pending_clips(tmp_path, 4)
        out_path = tmp_path / "corrected.jsonl"
        log_path = tmp_path / "log.jsonl"
        state_path = tmp_path / "state.json"

        adapters = {
            "qwen3_asr": StubSttAdapter("qwen3_asr", responses=q_map),
            "indicconformer": StubSttAdapter("indicconformer", responses=i_map),
        }

        # Run 1: process 2 clips via max_clips=2
        s1 = run_correction_loop(
            input_manifest=in_path,
            output_manifest=out_path,
            log_file=log_path,
            state_file=state_path,
            config=LoopConfig(batch_size=2, max_clips=2, max_iterations=5, target_accuracy_pct=100.0),
            adapters=adapters,
            resume=False,
        )
        assert s1["clips_processed"] == 2
        assert len(read_jsonl(log_path)) == 2

        # Run 2 with resume=True and higher max_clips: processes remaining 2 clips, no duplicates
        s2 = run_correction_loop(
            input_manifest=in_path,
            output_manifest=out_path,
            log_file=log_path,
            state_file=state_path,
            config=LoopConfig(batch_size=2, max_clips=10, max_iterations=5, target_accuracy_pct=100.0),
            adapters=adapters,
            resume=True,
        )
        assert s2["clips_processed"] == 4
        logs = read_jsonl(log_path)
        assert len(logs) == 4
        assert [row["clip_id"] for row in logs] == ["c_00", "c_01", "c_02", "c_03"]

        # Run 3 with resume=True when all are already verified -> 0 new log lines
        s3 = run_correction_loop(
            input_manifest=in_path,
            output_manifest=out_path,
            log_file=log_path,
            state_file=state_path,
            config=LoopConfig(batch_size=2, max_clips=10, max_iterations=5, target_accuracy_pct=100.0),
            adapters=adapters,
            resume=True,
        )
        assert s3["stop_reason"] == "all_clips_verified"
        assert len(read_jsonl(log_path)) == 4


class TestAdapterGracefulDegradationAndCli:
    def test_adapters_degrade_cleanly_without_local_runtime_or_hf_token(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        wav_path = tmp_path / "dummy.wav"
        wav_path.write_bytes(b"RIFF")

        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        monkeypatch.setenv("HF_HOME", str(tmp_path / "no_hf_home"))

        indic = IndicConformerAdapter()
        res_indic = indic.transcribe(str(wav_path))
        assert res_indic["transcript"] is None
        assert res_indic["measurement_status"] == "auth_required_gated"
        assert "Shankar1162" in res_indic["detail"]

        # Even if HF_TOKEN is set, missing NeMo yields runtime_unavailable_local_cpu
        monkeypatch.setenv("HF_TOKEN", "hf_dummy_token_for_test")
        res_indic_no_nemo = indic.transcribe(str(wav_path))
        assert res_indic_no_nemo["transcript"] is None
        assert res_indic_no_nemo["measurement_status"] in {
            "runtime_unavailable_local_cpu",
            "auth_required_gated",
        }

        qwen = Qwen3ASRAdapter(local_files_only=True)
        res_qwen = qwen.transcribe(str(wav_path))
        assert res_qwen["transcript"] is None
        assert res_qwen["measurement_status"] == "runtime_unavailable_local_cpu"

    def test_correction_cli_resume_and_zero_pending(self, tmp_path: Path) -> None:
        rec = make_manifest_record(
            tmp_path,
            utt_id="cli_u1",
            text="नमस्ते आप कैसे हैं",
            speaker="spk_cli",
            session="ses_cli",
            verification_status="pending",
            extra={
                "model_transcripts": {
                    "indicconformer": "नमस्ते आप कैसे हैं",
                    "qwen3_asr": "नमस्ते आप कैसे हैं",
                }
            },
        )
        in_manifest = tmp_path / "curated.jsonl"
        out_manifest = tmp_path / "corrected.jsonl"
        log_file = tmp_path / "correction_log.jsonl"
        state_file = tmp_path / "loop_state.json"
        write_jsonl(in_manifest, [rec])

        proc1 = run_cli(
            "baatcheet_stt.correction.cli",
            [
                "--input-manifest",
                str(in_manifest),
                "--output-manifest",
                str(out_manifest),
                "--log-file",
                str(log_file),
                "--state-file",
                str(state_file),
                "--batch-size",
                "5",
                "--max-iterations",
                "2",
                "--target-accuracy",
                "95.0",
            ],
            cwd=tmp_path,
        )
        assert proc1.returncode == 0, f"correction.cli failed: {proc1.stderr}\n{proc1.stdout}"
        assert len(read_jsonl(log_file)) == 1
        assert read_jsonl(out_manifest)[0]["verification_status"] == "verified"

        # Resume via CLI must not duplicate log entry
        proc2 = run_cli(
            "baatcheet_stt.correction.cli",
            [
                "--input-manifest",
                str(in_manifest),
                "--output-manifest",
                str(out_manifest),
                "--log-file",
                str(log_file),
                "--state-file",
                str(state_file),
                "--resume",
            ],
            cwd=tmp_path,
        )
        assert proc2.returncode == 0, f"correction.cli --resume failed: {proc2.stderr}\n{proc2.stdout}"
        assert len(read_jsonl(log_file)) == 1


class TestCorrectionRegressionContracts:
    def test_noise_lang_mix_with_speech_not_wiped_to_empty(self, tmp_path: Path) -> None:
        noisy_rec = make_manifest_record(
            tmp_path,
            utt_id="noise_speech_1",
            text="हेलो आवाज आ रही है",
            speaker="spk_n1",
            session="ses_n1",
            lang_mix="noise",
            verification_status="pending",
        )
        adapters = {
            "qwen3_asr": StubSttAdapter("qwen3_asr", responses={"noise_speech_1": "हेलो आवाज आ रही है"}),
            "indicconformer": StubSttAdapter("indicconformer", responses={"noise_speech_1": "हेलो आवाज आ रही है"}),
        }
        v_res = verify_clip(noisy_rec, adapters=adapters)
        assert v_res.is_accurate is True
        assert v_res.reference_text == "हेलो आवाज आ रही है"
        assert v_res.suggested_transcript != ""

        # Also test full loop persistence preserves speech text
        in_path = tmp_path / "noise_in.jsonl"
        out_path = tmp_path / "noise_out.jsonl"
        write_jsonl(in_path, [noisy_rec])
        run_correction_loop(
            input_manifest=in_path,
            output_manifest=out_path,
            log_file=tmp_path / "noise_log.jsonl",
            state_file=tmp_path / "noise_state.json",
            adapters=adapters,
        )
        saved = read_jsonl(out_path)[0]
        assert saved["verification_status"] == "verified"
        assert saved["text"] == "हेलो आवाज आ रही है"
        assert saved["corrected_transcript"] == "हेलो आवाज आ रही है"

    def test_apply_clip_outcome_accurate_syncs_reference_and_preserves_text_verbatim(
        self,
        tmp_path: Path,
    ) -> None:
        rec = make_manifest_record(
            tmp_path,
            utt_id="sync_1",
            text="पुराना असिंक्ड टेक्स्ट",
            speaker="spk_s1",
            session="ses_s1",
            verification_status="pending",
        )
        rec["text_verbatim"] = ""
        res = VerificationResult(
            clip_id="sync_1",
            is_accurate=True,
            reference_text="नया सत्यापित टेक्स्ट",
            before_oi_wer=0.0,
            after_oi_wer=0.0,
            model_results={
                "qwen3_asr": {"transcript": "नया सत्यापित टेक्स्ट", "measurement_status": "dry_run_stub"},
                "indicconformer": {"transcript": "नया सत्यापित टेक्स्ट", "measurement_status": "dry_run_stub"},
            },
        )
        action, prev_text, updated_text = _apply_clip_outcome(rec, res)
        assert action == "verified"
        assert prev_text == "पुराना असिंक्ड टेक्स्ट"
        assert updated_text == "नया सत्यापित टेक्स्ट"
        assert rec["corrected_transcript"] == "नया सत्यापित टेक्स्ट"
        assert rec["text"] == "नया सत्यापित टेक्स्ट"
        assert rec["text_verbatim"] == "पुराना असिंक्ड टेक्स्ट"
        assert rec["verification_status"] == "verified"

    def test_mid_clip_crash_state_resume_does_not_duplicate_logs_or_drift_counters(
        self,
        tmp_path: Path,
    ) -> None:
        rec1 = make_manifest_record(
            tmp_path,
            utt_id="crash_1",
            text="पहला क्लिप तैयार है",
            speaker="spk_c1",
            session="ses_c1",
            verification_status="pending",
        )
        rec2 = make_manifest_record(
            tmp_path,
            utt_id="crash_2",
            text="दूसरा क्लिप बाकी है",
            speaker="spk_c2",
            session="ses_c2",
            verification_status="pending",
        )
        in_path = tmp_path / "curated.jsonl"
        out_path = tmp_path / "corrected.jsonl"
        log_path = tmp_path / "correction_log.jsonl"
        state_path = tmp_path / "loop_state.json"
        write_jsonl(in_path, [rec1, rec2])

        # Simulate crash mid-clip after crash_1 was persisted to corrected_manifest & log
        # while loop_state.json still had stale/missing crash_1 checkpoint.
        crashed_rec1 = dict(rec1)
        crashed_rec1["verification_status"] = "verified"
        crashed_rec1["corrected_transcript"] = rec1["text"]
        write_jsonl(out_path, [crashed_rec1, rec2])
        write_jsonl(
            log_path,
            [
                {
                    "clip_id": "crash_1",
                    "action": "verified",
                    "previous_text": rec1["text"],
                    "updated_text": rec1["text"],
                }
            ],
        )
        state_path.write_text(
            json.dumps(
                {
                    "status": "running",
                    "processed_ids": [],
                    "iterations_completed": 0,
                    "clips_processed": 0,
                    "clips_verified": 0,
                    "clips_corrected": 0,
                }
            ),
            encoding="utf-8",
        )

        adapters = {
            "qwen3_asr": StubSttAdapter(
                "qwen3_asr",
                responses={"crash_1": rec1["text"], "crash_2": rec2["text"]},
            ),
            "indicconformer": StubSttAdapter(
                "indicconformer",
                responses={"crash_1": rec1["text"], "crash_2": rec2["text"]},
            ),
        }
        resumed = run_correction_loop(
            input_manifest=in_path,
            output_manifest=out_path,
            log_file=log_path,
            state_file=state_path,
            config=LoopConfig(batch_size=5, max_iterations=3, target_accuracy_pct=100.0),
            adapters=adapters,
            resume=True,
        )

        logs = read_jsonl(log_path)
        assert [row["clip_id"] for row in logs] == ["crash_1", "crash_2"]
        assert resumed["clips_processed"] == 2
        assert resumed["clips_verified"] == 2
        assert resumed["clips_corrected"] == 0

    def test_dict_entities_supported_in_check_entities_preserved_and_verify_clip(
        self,
        tmp_path: Path,
    ) -> None:
        ok_match, missing_ok = check_entities_preserved(
            [{"text": "meeting"}],
            "मुझे meeting करनी है",
        )
        assert ok_match is True
        assert missing_ok == []

        ok_miss, missing_list = check_entities_preserved(
            [{"text": "meeting"}],
            "मुझे काम करना है",
        )
        assert ok_miss is False
        assert len(missing_list) == 1

        rec = make_manifest_record(
            tmp_path,
            utt_id="ent_dict_1",
            text="मुझे meeting करनी है",
            speaker="spk_ed",
            session="ses_ed",
            verification_status="pending",
            extra={"entities": [{"text": "meeting"}]},
        )
        adapters_missing = {
            "qwen3_asr": StubSttAdapter("qwen3_asr", responses={"ent_dict_1": "मुझे करनी है"}),
            "indicconformer": StubSttAdapter("indicconformer", responses={"ent_dict_1": "मुझे करनी है"}),
        }
        res_bad = verify_clip(rec, adapters=adapters_missing)
        assert res_bad.is_accurate is False
        assert any("entity" in iss for iss in res_bad.issues)

        adapters_present = {
            "qwen3_asr": StubSttAdapter("qwen3_asr", responses={"ent_dict_1": "मुझे meeting करनी है"}),
            "indicconformer": StubSttAdapter("indicconformer", responses={"ent_dict_1": "मुझे meeting करनी है"}),
        }
        res_good = verify_clip(rec, adapters=adapters_present)
        assert res_good.is_accurate is True

    def test_qwen3_adapter_local_files_only_short_circuits_without_from_pretrained(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        wav_path = tmp_path / "sample.wav"
        wav_path.write_bytes(b"RIFF")
        monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_hf_home"))

        calls: list[tuple] = []

        class _FakeQwen3Model:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                calls.append((args, kwargs))
                raise AssertionError("from_pretrained must not be called offline when uncached")

        fake_qwen_mod = types.ModuleType("qwen_asr")
        fake_qwen_mod.Qwen3ASRModel = _FakeQwen3Model  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "qwen_asr", fake_qwen_mod)

        adapter = Qwen3ASRAdapter(model_id="Qwen/Qwen3-ASR-0.6B", local_files_only=True)
        out = adapter.transcribe(str(wav_path))
        assert calls == []
        assert out["transcript"] is None
        assert out["measurement_status"] == "runtime_unavailable_local_cpu"

    def test_resume_initial_accuracy_pct_matches_uninterrupted_run(
        self,
        tmp_path: Path,
    ) -> None:
        # 3 clips: 1 pre-verified (initial 33.3333%), 2 pending
        r0 = make_manifest_record(
            tmp_path,
            utt_id="init_0",
            text="यह पहला वाक्य है",
            speaker="spk_i0",
            session="ses_i0",
            verification_status="verified",
        )
        r1 = make_manifest_record(
            tmp_path,
            utt_id="init_1",
            text="यह दूसरा वाक्य है",
            speaker="spk_i1",
            session="ses_i1",
            verification_status="pending",
        )
        r2 = make_manifest_record(
            tmp_path,
            utt_id="init_2",
            text="यह तीसरा वाक्य है",
            speaker="spk_i2",
            session="ses_i2",
            verification_status="pending",
        )
        adapters = {
            "qwen3_asr": StubSttAdapter(
                "qwen3_asr",
                responses={"init_0": r0["text"], "init_1": r1["text"], "init_2": r2["text"]},
            ),
            "indicconformer": StubSttAdapter(
                "indicconformer",
                responses={"init_0": r0["text"], "init_1": r1["text"], "init_2": r2["text"]},
            ),
        }

        fresh_in = tmp_path / "fresh_in.jsonl"
        write_jsonl(fresh_in, [r0, r1, r2])
        fresh_state = run_correction_loop(
            input_manifest=fresh_in,
            output_manifest=tmp_path / "fresh_out.jsonl",
            log_file=tmp_path / "fresh_log.jsonl",
            state_file=tmp_path / "fresh_state.json",
            config=LoopConfig(batch_size=5, max_iterations=5, target_accuracy_pct=100.0),
            adapters=adapters,
        )

        res_in = tmp_path / "res_in.jsonl"
        res_out = tmp_path / "res_out.jsonl"
        res_log = tmp_path / "res_log.jsonl"
        res_state_file = tmp_path / "res_state.json"
        write_jsonl(res_in, [r0, r1, r2])
        run_correction_loop(
            input_manifest=res_in,
            output_manifest=res_out,
            log_file=res_log,
            state_file=res_state_file,
            config=LoopConfig(batch_size=1, max_clips=1, max_iterations=5, target_accuracy_pct=100.0),
            adapters=adapters,
            resume=False,
        )
        resumed_state = run_correction_loop(
            input_manifest=res_in,
            output_manifest=res_out,
            log_file=res_log,
            state_file=res_state_file,
            config=LoopConfig(batch_size=5, max_clips=10, max_iterations=5, target_accuracy_pct=100.0),
            adapters=adapters,
            resume=True,
        )
        assert resumed_state["initial_accuracy_pct"] == pytest.approx(
            fresh_state["initial_accuracy_pct"]
        )
        assert resumed_state["final_accuracy_pct"] == pytest.approx(
            fresh_state["final_accuracy_pct"]
        )

    def test_m2_repair_updates_or_clears_stale_text_deva_for_nemo_export(
        self,
        tmp_path: Path,
    ) -> None:
        rec = make_manifest_record(
            tmp_path,
            utt_id="deva_fix_1",
            text="मुझे घर जाना है",
            speaker="spk_df",
            session="ses_df",
            verification_status="pending",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_df",
            extra={"text_deva": "मुझे घर जाना है"},
        )
        in_path = tmp_path / "in.jsonl"
        out_path = tmp_path / "out.jsonl"
        write_jsonl(in_path, [rec])

        adapters = {
            "qwen3_asr": StubSttAdapter("qwen3_asr", responses={"deva_fix_1": "मुझे घर नहीं जाना है"}),
            "indicconformer": StubSttAdapter("indicconformer", responses={"deva_fix_1": "मुझे घर नहीं जाना है"}),
        }
        run_correction_loop(
            input_manifest=in_path,
            output_manifest=out_path,
            log_file=tmp_path / "log.jsonl",
            state_file=tmp_path / "state.json",
            adapters=adapters,
        )
        repaired = read_jsonl(out_path)[0]
        assert repaired["verification_status"] == "corrected"
        assert repaired["text_deva"] != "मुझे घर जाना है"

        nemo_out = tmp_path / "indicconformer_train.json"
        export_indicconformer_nemo([repaired], nemo_out, use_text_deva=True)
        exported_rows = read_jsonl(nemo_out)
        assert len(exported_rows) == 1
        assert exported_rows[0]["text"] == "मुझे घर नहीं जाना है"
