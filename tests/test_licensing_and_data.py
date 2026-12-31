from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest

from baatcheet_stt.data.audio_prep import (
    chunk_wav_if_needed,
    evaluate_audio_qc,
    inspect_wav,
    transcode_to_canonical_wav,
)
from baatcheet_stt.data.collectors import is_youtube_cc_by_license
from baatcheet_stt.data.license_policy import (
    _detect_banned_source,
    canonicalize_license,
    evaluate_source_policy,
    validate_consent_sidecar,
    validate_manifest_record_license,
)
from baatcheet_stt.data.manifest import (
    atomic_write_jsonl,
    build_manifest_record,
    deduplicate_records,
    read_jsonl,
    write_curated_and_rejected_manifests,
)
from baatcheet_stt.data.source_registry import (
    default_preseeded_sources,
    validate_registry,
    validate_source_entry,
)
from conftest import make_consent_json, make_manifest_record, make_pcm_wav, run_cli


class TestLicensePolicyAndRegistry:
    @pytest.mark.parametrize(
        ("source_id", "repo", "raw_license", "expected_canonical"),
        [
            ("indicvoices", "ai4bharat/IndicVoices", "CC BY 4.0", "CC-BY-4.0"),
            ("shrutilipi", "ai4bharat/Shrutilipi", "cc-by-4.0", "CC-BY-4.0"),
            ("rasa", "ai4bharat/Rasa", "CC-BY-4.0", "CC-BY-4.0"),
            ("syspin", "iisc_syspin_s1_0_corpus", "CC BY 4.0", "CC-BY-4.0"),
            ("indicconformer", "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large", "MIT", "MIT"),
            ("qwen3_asr", "Qwen/Qwen3-ASR-1.7B", "Apache-2.0", "Apache-2.0"),
            (
                "youtube_cc_by",
                "https://youtube.com/watch?v=test",
                "Creative Commons Attribution license (reuse allowed)",
                "CC-BY-YOUTUBE",
            ),
        ],
    )
    def test_allowed_permissive_sources_and_licenses(
        self,
        source_id: str,
        repo: str,
        raw_license: str,
        expected_canonical: str,
    ) -> None:
        decision = evaluate_source_policy(
            source_id=source_id,
            repo_or_url=repo,
            raw_license=raw_license,
        )
        assert decision.allowed is True
        assert decision.canonical_license == expected_canonical

    def test_own_consent_v3_requires_valid_consent_json(self, tmp_path: Path) -> None:
        consent_path = make_consent_json(tmp_path, consent_id="c_real_001")
        decision = evaluate_source_policy(
            source_id="user_consented_hinglish",
            repo_or_url="consented/clip.wav",
            raw_license="OWN-CONSENT-V3",
            consent_id="c_real_001",
            consent_sidecar=consent_path,
        )
        assert decision.allowed is True
        assert decision.canonical_license == "OWN-CONSENT-V3"

        # Missing consent_id or missing sidecar or commercial_ai_training=False must fail
        no_id = evaluate_source_policy(
            source_id="user_consented_hinglish",
            raw_license="OWN-CONSENT-V3",
            consent_id="",
            consent_sidecar=consent_path,
        )
        assert no_id.allowed is False

        no_sidecar = evaluate_source_policy(
            source_id="user_consented_hinglish",
            raw_license="OWN-CONSENT-V3",
            consent_id="c_real_001",
            consent_sidecar=None,
        )
        assert no_sidecar.allowed is False

        bad_consent = make_consent_json(
            tmp_path,
            consent_id="c_real_002",
            commercial_ai_training=False,
            filename="bad_consent.json",
        )
        denied = evaluate_source_policy(
            source_id="user_consented_hinglish",
            raw_license="OWN-CONSENT-V3",
            consent_id="c_real_002",
            consent_sidecar=bad_consent,
        )
        assert denied.allowed is False

        withdrawn_consent = make_consent_json(
            tmp_path,
            consent_id="c_real_003",
            filename="withdrawn.json",
            extra={"withdrawn": True},
        )
        ok, reason, _ = validate_consent_sidecar(withdrawn_consent, expected_consent_id="c_real_003")
        assert ok is False
        assert "withdrawn" in reason

    @pytest.mark.parametrize(
        ("source_id", "repo", "raw_license"),
        [
            ("mucs_hinglish", "OpenSLR/SLR104", "CC-BY-SA-4.0"),
            ("custom_sa", "some/repo", "CC BY-SA"),
            ("espeak_ng", "rhasspy/espeak-ng", "GPL-3.0"),
            ("gpl_tool", "org/gpl", "GPL"),
            ("hiacc", "zenodo/hiacc", "CC-BY-4.0"),  # banned by source blocklist even if Zenodo says CC-BY
            ("nc_corpus", "org/nc", "CC-BY-NC-4.0"),
            ("gram_vaani", "OpenSLR/SLR118", "Academic-only"),
            ("slr118", "slr118_hindi", "CC-BY-4.0"),
            ("gemini_api_output", "google/gemini", "PROPRIETARY-COMPETITOR-OUTPUT"),
            ("sarvam_api_output", "sarvam/saarika", "CC-BY-4.0"),
            ("indic_transcribe_core", "bodhan-ai/indic-transcribe-core", "CC-BY-4.0"),
            ("test_fixture", "tests/wav", "TEST-FIXTURE-ONLY"),
        ],
    )
    def test_hard_banned_licenses_and_sources_rejected(
        self,
        source_id: str,
        repo: str,
        raw_license: str,
    ) -> None:
        decision = evaluate_source_policy(
            source_id=source_id,
            repo_or_url=repo,
            raw_license=raw_license,
            allow_test_fixture=False,
        )
        assert decision.allowed is False

    def test_youtube_sharealike_or_noncommercial_rejected(self) -> None:
        assert canonicalize_license("Creative Commons Attribution-ShareAlike license") in {"CC-BY-SA", "CC-BY-SA-4.0"}
        assert canonicalize_license("Creative Commons Attribution-NonCommercial") in {"CC-BY-NC", "NON-COMMERCIAL"}
        sa = evaluate_source_policy(
            source_id="youtube_cc_by",
            repo_or_url="https://youtube.com/watch?v=sa",
            raw_license="Creative Commons Attribution-ShareAlike license (reuse allowed)",
        )
        nc = evaluate_source_policy(
            source_id="youtube_cc_by",
            repo_or_url="https://youtube.com/watch?v=nc",
            raw_license="Creative Commons Attribution-NonCommercial",
        )
        assert sa.allowed is False
        assert nc.allowed is False

    def test_preseeded_registry_passes_validation(self, tmp_path: Path) -> None:
        reg_path = tmp_path / "sources.json"
        approved, rejected = validate_registry(reg_path)
        assert rejected == []
        ids = {entry.source_id for entry in approved}
        assert {"indicvoices", "shrutilipi", "rasa", "syspin", "youtube_cc_by", "user_consented_hinglish"} <= ids

        # Adding a banned entry must surface in rejected
        bad_entry = {
            "source_id": "mucs_hinglish",
            "repo_id": "OpenSLR/SLR104",
            "license": "CC-BY-SA-4.0",
            "type": "external_dataset",
        }
        assert validate_source_entry(bad_entry).allowed is False

        # Preseeded list helper sanity
        assert len(default_preseeded_sources()) >= 6

    def test_test_fixture_only_rejected_from_production_manifests(self, tmp_path: Path) -> None:
        rec = make_manifest_record(tmp_path, utt_id="utt_fixture", license_name="TEST-FIXTURE-ONLY")
        decision = validate_manifest_record_license(rec, allow_test_fixture=False)
        assert decision.allowed is False
        assert "test_fixture" in decision.reason

        curated_path = tmp_path / "curated_manifest.jsonl"
        rejected_path = tmp_path / "rejected_manifest.jsonl"
        curated, rejected = write_curated_and_rejected_manifests(
            [rec],
            [],
            curated_path=curated_path,
            rejected_path=rejected_path,
        )
        assert curated == []
        assert len(rejected) == 1
        assert rejected[0]["verification_status"] == "rejected"

    @pytest.mark.parametrize(
        "restrictive_license",
        [
            "CC-BY-4.0-NC",
            "CC-BY-4.0-SA",
            "CC-BY-4.0 (Share Alike)",
            "CC-BY-4.0-ND",
            "CC-BY-4.0 (NC)",
        ],
    )
    def test_canonicalize_license_rejects_restrictive_suffix_and_space_modifiers(
        self,
        restrictive_license: str,
    ) -> None:
        canonical = canonicalize_license(restrictive_license)
        assert canonical != "CC-BY-4.0"
        decision = evaluate_source_policy(
            source_id="external_source",
            repo_or_url="org/dataset",
            raw_license=restrictive_license,
        )
        assert decision.allowed is False

    @pytest.mark.parametrize(
        "yt_restrictive_license",
        [
            "Creative Commons Attribution (share alike)",
            "Creative Commons Attribution (non commercial)",
            "Creative Commons Attribution-ND",
            "CC-BY-4.0 (Share Alike)",
        ],
    )
    def test_is_youtube_cc_by_license_rejects_restrictive_modifiers(
        self,
        yt_restrictive_license: str,
    ) -> None:
        ok, _ = is_youtube_cc_by_license(yt_restrictive_license)
        assert ok is False

    @pytest.mark.parametrize(
        "banned_ref",
        [
            "https://zenodo.org/records/15551669",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC12329218/",
            "bodhan-ai/indic-transcribe-core",
            "https://ai.google.dev/gemini-api/docs",
            "https://www.sarvam.ai/",
        ],
    )
    def test_detect_banned_source_rejects_blueprint_banned_urls_and_repos(
        self,
        banned_ref: str,
    ) -> None:
        assert _detect_banned_source("external_hindi", banned_ref) is not None
        decision = evaluate_source_policy(
            source_id="external_hindi",
            repo_or_url=banned_ref,
            raw_license="CC-BY-4.0",
        )
        assert decision.allowed is False

    def test_consent_withdrawal_and_rejected_status_routing_in_manifest_merge(
        self,
        tmp_path: Path,
    ) -> None:
        consent_dir = tmp_path / "consent_holder"
        consent_path = make_consent_json(consent_dir, consent_id="c_withdraw_01")
        raw_rec = make_manifest_record(
            tmp_path,
            utt_id="utt_withdraw_01",
            text="मेरी सहमति वापस ली जा सकती है",
            speaker="spk_w1",
            session="ses_w1",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_withdraw_01",
            extra={"consent_sidecar_path": str(consent_path)},
        )
        built = build_manifest_record(raw_rec)
        assert built.get("consent_sidecar_path") == str(consent_path)

        # Valid record with verification_status == "rejected" must also route out of curated
        status_rejected_rec = make_manifest_record(
            tmp_path,
            utt_id="utt_status_rej",
            text="यह क्लिप अस्वीकृत है",
            speaker="spk_w2",
            session="ses_w2",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_withdraw_01",
            verification_status="rejected",
            extra={"consent_sidecar_path": str(consent_path)},
        )

        curated_path = tmp_path / "curated_manifest.jsonl"
        rejected_path = tmp_path / "rejected_manifest.jsonl"
        curated, rejected = write_curated_and_rejected_manifests(
            [built, status_rejected_rec],
            [],
            curated_path=curated_path,
            rejected_path=rejected_path,
            require_consent_sidecar=True,
        )
        assert [r["id"] for r in curated] == ["utt_withdraw_01"]
        assert [r["id"] for r in rejected] == ["utt_status_rej"]

        # Flip consent.json to withdrawn=True and re-run CLI merge on existing manifest
        make_consent_json(
            consent_dir,
            consent_id="c_withdraw_01",
            extra={"withdrawn": True},
        )
        proc = run_cli(
            "baatcheet_stt.data.cli",
            [
                "--output-manifest",
                str(curated_path),
                "--rejected-manifest",
                str(rejected_path),
            ],
            cwd=tmp_path,
        )
        assert proc.returncode == 0, f"CLI merge failed: {proc.stderr}\n{proc.stdout}"
        curated_after = read_jsonl(curated_path)
        rejected_after = read_jsonl(rejected_path)
        assert curated_after == []
        withdrawn_rows = [r for r in rejected_after if r.get("id") == "utt_withdraw_01"]
        assert len(withdrawn_rows) == 1
        assert withdrawn_rows[0]["verification_status"] == "rejected"
        assert "withdrawn" in str(withdrawn_rows[0].get("rejection_reason", ""))

    @pytest.mark.parametrize(
        "restrictive_license",
        [
            "CC-BY-4.0-NoDerivatives",
            "CC BY 4.0 (NoDerivatives)",
            "CC-BY-4.0 (NoDeriv)",
            "CC-BY-4.0 (Academic-Use-Only)",
            "CC-BY-4.0 (Research Use Only)",
            "CC-BY-4.0%20NC",
            "CC-BY-4.0%20SA",
            "CC-BY-4.0%2DSA",
        ],
    )
    def test_evaluate_source_policy_rejects_encoded_and_verbose_restrictive_modifiers(
        self,
        restrictive_license: str,
    ) -> None:
        decision = evaluate_source_policy(
            source_id="external_source",
            repo_or_url="org/dataset",
            raw_license=restrictive_license,
        )
        assert decision.allowed is False

    def test_is_youtube_cc_by_license_rejects_noderivatives(self) -> None:
        ok, _ = is_youtube_cc_by_license(
            "Creative Commons Attribution-NoDerivatives license (reuse allowed)"
        )
        assert ok is False

    @pytest.mark.parametrize(
        "banned_variant",
        [
            "slr-104",
            "OpenSLR 118",
            "https://www.openslr.org/resources/%31%30%34/",
            "https://www.openslr.org/resources/104_hinglish.tgz",
            "https://zenodo.org/record/15551669",
            "https://doi.org/10.5281/zenodo.15551669",
            "bodhan-ai/IndicTranscribeCore",
            "MucSHinglish",
            "GramVaani",
            "eSpeakNG",
        ],
    )
    def test_banned_source_obfuscated_variants_rejected_with_cc_by_label(
        self,
        banned_variant: str,
    ) -> None:
        decision = evaluate_source_policy(
            source_id="external_hindi",
            repo_or_url=banned_variant,
            raw_license="CC-BY-4.0",
        )
        assert decision.allowed is False

    @pytest.mark.parametrize(
        "extra_fields",
        [
            {"repo_id": "bodhan-ai/IndicTranscribeCore"},
            {"url": "https://zenodo.org/record/15551669"},
        ],
    )
    def test_validate_manifest_record_license_checks_repo_id_and_url_fields(
        self,
        tmp_path: Path,
        extra_fields: dict[str, str],
    ) -> None:
        rec = make_manifest_record(
            tmp_path,
            utt_id="utt_banned_meta",
            text="यह प्रतिबंधित स्रोत है",
            license_name="CC-BY-4.0",
            source_id="external_hindi",
            extra=extra_fields,
        )
        decision = validate_manifest_record_license(rec, allow_test_fixture=False)
        assert decision.allowed is False

    def test_validate_consent_sidecar_rejects_string_true_withdrawn(
        self,
        tmp_path: Path,
    ) -> None:
        consent_path = make_consent_json(
            tmp_path,
            consent_id="c_str_withdraw",
            filename="consent_str_withdrawn.json",
            extra={"withdrawn": "true"},
        )
        ok, reason, _ = validate_consent_sidecar(
            consent_path, expected_consent_id="c_str_withdraw"
        )
        assert ok is False
        assert "withdrawn" in reason


class TestAudioPrepChunkingQcAndDedup:
    def test_ffmpeg_transcodes_stereo_48k_to_canonical_16k_mono_s16(self, tmp_path: Path) -> None:
        src_wav = make_pcm_wav(tmp_path / "raw_48k_stereo.wav", duration_sec=2.0, sample_rate=48000, channels=2)
        out_wav = tmp_path / "processed_16k_mono.wav"
        result_path = transcode_to_canonical_wav(src_wav, out_wav)
        assert result_path.exists()

        with wave.open(str(result_path), "rb") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2

        metrics = inspect_wav(result_path)
        assert metrics.sample_rate == 16000
        assert metrics.channels == 1
        assert metrics.bit_depth == 16
        assert 1.9 <= metrics.duration <= 2.1
        assert metrics.clipping_ratio == 0.0
        assert metrics.speech_ratio >= 0.5

    def test_wav_qc_thresholds_and_tts_readiness(self, tmp_path: Path) -> None:
        good_wav = make_pcm_wav(tmp_path / "good.wav", duration_sec=2.5, amplitude=0.3)
        good_metrics = inspect_wav(good_wav)
        qc_pending = evaluate_audio_qc(
            good_metrics,
            text="यह एक अच्छा नमूना है",
            verification_status="pending",
            snr_db_override=20.0,
        )
        assert qc_pending.passed is True
        assert qc_pending.tts_ready is False  # not yet verified

        qc_verified = evaluate_audio_qc(
            good_metrics,
            text="यह एक अच्छा नमूना है",
            verification_status="verified",
            snr_db_override=20.0,
        )
        assert qc_verified.passed is True
        assert qc_verified.tts_ready is True

        # Low SNR -> passes STT QC, fails TTS readiness
        qc_noisy = evaluate_audio_qc(
            good_metrics,
            text="यह एक अच्छा नमूना है",
            verification_status="verified",
            snr_db_override=10.0,
        )
        assert qc_noisy.passed is True
        assert qc_noisy.tts_ready is False

        # Clipped audio fails QC
        clipped_wav = make_pcm_wav(tmp_path / "clipped.wav", duration_sec=2.0, clip_fraction=0.05)
        qc_clipped = evaluate_audio_qc(
            inspect_wav(clipped_wav),
            text="यह क्लिप हो गया है",
            verification_status="verified",
        )
        assert qc_clipped.passed is False
        assert any("clipping" in r for r in qc_clipped.reasons)

        # Too short audio (<0.3s) fails QC
        short_wav = make_pcm_wav(tmp_path / "short.wav", duration_sec=0.15)
        qc_short = evaluate_audio_qc(inspect_wav(short_wav), text="हाँ", verification_status="verified")
        assert qc_short.passed is False
        assert any("duration_too_short" in r for r in qc_short.reasons)

        # Silence clip with empty text is valid when lang_mix == "silence"
        silent_wav = make_pcm_wav(tmp_path / "silence.wav", duration_sec=1.5, silence=True)
        qc_silence = evaluate_audio_qc(
            inspect_wav(silent_wav),
            text="",
            lang_mix="silence",
            verification_status="verified",
        )
        assert qc_silence.passed is True
        assert qc_silence.tts_ready is False

    def test_long_audio_over_30s_chunked_with_lineage(self, tmp_path: Path) -> None:
        long_wav = make_pcm_wav(tmp_path / "long_62s.wav", duration_sec=62.0, amplitude=0.25)
        chunks_dir = tmp_path / "chunks"
        chunks = chunk_wav_if_needed(long_wav, chunks_dir, stem_prefix="long_utt")
        assert len(chunks) >= 3
        total_dur = 0.0
        for idx, chunk in enumerate(chunks):
            c_path = Path(chunk["audio_filepath"])
            assert c_path.exists()
            assert 0.3 <= chunk["duration"] <= 25.0
            assert chunk["lineage"]["chunk_index"] == idx
            assert chunk["lineage"]["parent_audio"].endswith("long_62s.wav")
            total_dur += chunk["duration"]
        assert abs(total_dur - 62.0) <= 0.25

    def test_dedup_by_audio_sha256_and_speaker_normalized_text(self, tmp_path: Path) -> None:
        rec1 = make_manifest_record(
            tmp_path,
            utt_id="u1",
            text="क़रीब 1,50,000 लोग आए",
            speaker="spk_a",
            freq_hz=440.0,
        )
        # Same audio bytes (exact sha256 duplicate) even with different text/speaker
        rec_dup_sha = dict(rec1)
        rec_dup_sha["id"] = "u2"
        rec_dup_sha["speaker"] = "spk_b"
        rec_dup_sha["text"] = "बिलकुल अलग वाक्य है"

        # Different audio bytes, same speaker + NFD nukta + formatting variation -> normalized text match
        rec_dup_text = make_manifest_record(
            tmp_path,
            utt_id="u3",
            text="क\u093cरीब 150000 लोग आए!",
            speaker="spk_a",
            freq_hz=660.0,
        )

        # Different speaker with same text is kept
        rec_diff_spk = make_manifest_record(
            tmp_path,
            utt_id="u4",
            text="क़रीब 1,50,000 लोग आए",
            speaker="spk_c",
            freq_hz=550.0,
        )

        kept, rejected = deduplicate_records([rec1, rec_dup_sha, rec_dup_text, rec_diff_spk])
        assert [r["id"] for r in kept] == ["u1", "u4"]
        assert len(rejected) == 2
        reasons = {r["id"]: r["rejection_reason"] for r in rejected}
        assert reasons["u2"] == "duplicate_audio_sha256"
        assert reasons["u3"] == "duplicate_speaker_normalized_text"

    def test_atomic_manifest_persistence_leaves_no_tmp_files(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "manifests" / "test.jsonl"
        rows = [{"id": "a", "text": "hello"}, {"id": "b", "text": "नमस्ते"}]
        atomic_write_jsonl(manifest_path, rows)
        assert read_jsonl(manifest_path) == rows
        leftover_tmp = list(manifest_path.parent.glob("*.tmp"))
        assert leftover_tmp == []


class TestDataCollectorsAndCli:
    def test_gated_hf_degrades_gracefully_without_token(self, tmp_path: Path) -> None:
        out_manifest = tmp_path / "curated.jsonl"
        rej_manifest = tmp_path / "rejected.jsonl"
        proc = run_cli(
            "baatcheet_stt.data.cli",
            [
                "--source-hf",
                "indicvoices",
                "--output-manifest",
                str(out_manifest),
                "--rejected-manifest",
                str(rej_manifest),
                "--max-clips",
                "2",
            ],
            cwd=tmp_path,
            env_overrides={
                "HF_TOKEN": None,
                "HUGGING_FACE_HUB_TOKEN": None,
                "HF_HOME": str(tmp_path / "empty_hf_home"),
            },
        )
        assert proc.returncode == 0, f"Unexpected crash: {proc.stderr}\n{proc.stdout}"
        combined = f"{proc.stdout}\n{proc.stderr}"
        assert "auth_required_gated" in combined
        assert "Shankar1162" in combined

    def test_consented_dir_validates_consent_json_and_transcodes(self, tmp_path: Path) -> None:
        consented_root = tmp_path / "consented_input"
        valid_dir = consented_root / "clip_valid"
        invalid_dir = consented_root / "clip_invalid"

        make_pcm_wav(valid_dir / "sample_ok.wav", duration_sec=2.0, sample_rate=48000, channels=2, amplitude=0.3)
        make_consent_json(valid_dir, consent_id="c_valid_01", commercial_ai_training=True, withdrawal_supported=True)
        (valid_dir / "sample_ok.json").write_text(
            json.dumps(
                {
                    "id": "consented_ok_1",
                    "text": "मैं अभी आ रहा हूँ",
                    "speaker": "spk_consent_1",
                    "session": "ses_consent_1",
                    "consent_id": "c_valid_01",
                    "license": "OWN-CONSENT-V3",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        make_pcm_wav(invalid_dir / "sample_bad.wav", duration_sec=2.0, sample_rate=16000, channels=1, amplitude=0.3)
        make_consent_json(
            invalid_dir,
            consent_id="c_bad_01",
            commercial_ai_training=False,
            withdrawal_supported=True,
        )
        (invalid_dir / "sample_bad.json").write_text(
            json.dumps(
                {
                    "id": "consented_bad_1",
                    "text": "यह नहीं आना चाहिए",
                    "speaker": "spk_consent_2",
                    "session": "ses_consent_2",
                    "consent_id": "c_bad_01",
                    "license": "OWN-CONSENT-V3",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        out_manifest = tmp_path / "out" / "curated.jsonl"
        rej_manifest = tmp_path / "out" / "rejected.jsonl"
        proc = run_cli(
            "baatcheet_stt.data.cli",
            [
                "--verify-registry",
                "--consented-dir",
                str(consented_root),
                "--output-manifest",
                str(out_manifest),
                "--rejected-manifest",
                str(rej_manifest),
            ],
            cwd=tmp_path,
        )
        assert proc.returncode == 0, f"CLI failed: {proc.stderr}\n{proc.stdout}"
        curated = read_jsonl(out_manifest)
        rejected = read_jsonl(rej_manifest)
        assert len(curated) == 1
        assert curated[0]["id"] == "consented_ok_1"
        assert curated[0]["license"] == "OWN-CONSENT-V3"
        assert curated[0]["consent_id"] == "c_valid_01"
        assert curated[0]["sample_rate"] == 16000
        assert curated[0]["channels"] == 1
        assert curated[0]["bit_depth"] == 16
        assert (tmp_path / curated[0]["audio_filepath"]).exists()
        assert len(rejected) >= 1
        assert any(r.get("id") == "sample_bad" or r.get("id") == "consented_bad_1" for r in rejected)
