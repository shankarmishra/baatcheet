from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import pytest

from baatcheet_stt.correction.loop import LoopConfig, read_jsonl, run_correction_loop
from baatcheet_stt.correction.stt_adapters import StubSttAdapter
from baatcheet_stt.correction.text_utils import (
    normalize_text as corr_normalize_text,
    oi_wer as corr_oi_wer,
    rebuild_variants,
)
from baatcheet_stt.data.collectors import is_youtube_cc_by_license
from baatcheet_stt.data.license_policy import (
    PrivateOwnershipError,
    assert_private_only as lp_assert_private_only,
    evaluate_source_policy,
)
from baatcheet_stt.data.manifest import deduplicate_records, normalize_for_dedup
from baatcheet_stt.data.source_registry import validate_source_entry
from baatcheet_stt.scoring.metrics import _resolve_slots, oi_wer as score_oi_wer
from baatcheet_stt.scoring.normalizer import normalize_text as score_normalize_text
from baatcheet_stt.training.dry_run import run_dry_run
from baatcheet_stt.training.exporters import export_all_splits, export_indicconformer_nemo
from baatcheet_stt.training.reporting import assert_private_only as rep_assert_private_only
from baatcheet_stt.training.splitter import load_jsonl, split_manifest
from conftest import make_manifest_record, write_jsonl

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_evaluate_cloud_stt():
    script_path = PROJECT_ROOT / "scripts" / "cloud" / "evaluate_cloud_stt.py"
    spec = importlib.util.spec_from_file_location("evaluate_cloud_stt_reg", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestNormalizationParityRegressions:
    def test_normalize_for_dedup_preserves_decimals_without_lowercasing_sentinel(self) -> None:
        # Reproducible bug: _DECIMAL_PROTECT_TOKEN="DECIMALDOTTOKEN" gets lowercased
        # before .replace(), turning "3.14" into "3decimaldottoken14".
        raw = "₹1,50,000 EMI नहीं भरनी 3.14%"
        assert normalize_for_dedup(raw) == "150000 emi नहीं भरनी 3.14"
        assert normalize_for_dedup("3.14") == score_normalize_text("3.14")

    def test_correction_and_scoring_normalizers_agree_on_unicode_hyphen_and_control_chars(self) -> None:
        # Reproducible bug 1: scoring.normalizer omits U+2010 HYPHEN from _SPLIT_SEPARATORS_RE.
        # Reproducible bug 2: correction.text_utils keeps C* control/bidi chars (\u200e, \x07).
        for sample in (
            "meeting\u2010वीटिंग",
            "hello\u200e world\u200f test\x07 ok",
        ):
            assert corr_normalize_text(sample) == score_normalize_text(sample)


class TestPrivateOwnershipEvasionRegressions:
    @pytest.mark.parametrize(
        "payload",
        [
            "model.push_to_hub(repo_id='org/repo', create_pr=False)",
            "run_step('M9', dry_run=False)",
            "python run_m9_upload.py",
        ],
    )
    def test_license_policy_assert_private_only_not_bypassed_by_false_kwarg_or_lowercase_m9(
        self, payload: str
    ) -> None:
        with pytest.raises(PrivateOwnershipError):
            lp_assert_private_only(text=payload)

    @pytest.mark.parametrize(
        "payload",
        [
            "from huggingface_hub import upload_file\nupload_file(path_or_fileobj='a', path_in_repo='a', repo_id='org/r')",
            "python run_m9_upload.py",
        ],
    )
    def test_reporting_assert_private_only_catches_upload_file_and_lowercase_m9(
        self, tmp_path: Path, payload: str
    ) -> None:
        script = tmp_path / "evasion.sh"
        script.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError):
            rep_assert_private_only([script])


class TestBannedOpenSlrUrlRegressions:
    @pytest.mark.parametrize(
        "url",
        [
            "https://www.openslr.org/resources/104/data.tgz",
            "https://www.openslr.org/118/",
        ],
    )
    def test_openslr_slr104_and_slr118_urls_rejected_even_with_cc_by_label(self, url: str) -> None:
        decision = evaluate_source_policy(
            source_id="external_hindi",
            repo_or_url=url,
            raw_license="CC-BY-4.0",
        )
        assert decision.allowed is False


class TestM1Gate2LicensingAndDedupRegressions:
    @pytest.mark.parametrize(
        "raw_license",
        [
            "CC-BY-4.0SA",
            "CC-BY-4.0NC",
            "CC-BY-4.0ND",
            "CC-BY-4.0-ResearchOnly",
            "CC-BY-4.0 (AcademicUseOnly)",
            "CC-BY-4.0-No-Commercial",
            "CC-BY-4.0%252520NC",
        ],
    )
    def test_evaluate_source_policy_rejects_concatenated_camelcase_and_encoded_modifiers(
        self, raw_license: str
    ) -> None:
        decision = evaluate_source_policy(
            source_id="external_src",
            repo_or_url="https://example.org/dataset",
            raw_license=raw_license,
        )
        assert decision.allowed is False

    def test_evaluate_source_policy_rejects_triple_url_encoded_banned_openslr_url(self) -> None:
        decision = evaluate_source_policy(
            source_id="external_src",
            repo_or_url="https://www.openslr.org/resources/%252531%252530%252534/",
            raw_license="CC-BY-4.0",
        )
        assert decision.allowed is False

    @pytest.mark.parametrize(
        "yt_license",
        [
            "Creative Commons Attribution (reuse allowed) - Academic Only",
            "Research Only",
            "No-Commercial",
            "CC-BY-4.0SA",
            "%252520NC",
        ],
    )
    def test_is_youtube_cc_by_license_rejects_restricted_variants(self, yt_license: str) -> None:
        allowed, _reason = is_youtube_cc_by_license(yt_license)
        assert allowed is False

    def test_validate_source_entry_rejects_benign_repo_id_with_banned_url(self) -> None:
        decision = validate_source_entry(
            {
                "source_id": "custom_mirror",
                "type": "external_dataset",
                "repo_id": "benign_org/hindi_audio",
                "url": "https://www.openslr.org/resources/104/data.tgz",
                "license": "CC-BY-4.0",
            }
        )
        assert decision.allowed is False

    def test_deduplicate_records_preserves_distinct_silence_corrected_clips_with_stale_text(
        self, tmp_path: Path
    ) -> None:
        rec_a = make_manifest_record(
            tmp_path,
            utt_id="sil_a",
            text="stale text",
            speaker="same_spk",
            session="ses_a",
            duration=1.0,
            verification_status="corrected",
        )
        rec_b = make_manifest_record(
            tmp_path,
            utt_id="sil_b",
            text="stale text",
            speaker="same_spk",
            session="ses_b",
            duration=1.1,
            verification_status="corrected",
        )
        rec_a["corrected_transcript"] = ""
        rec_b["corrected_transcript"] = ""
        rec_a["audio_sha256"] = "a" * 64
        rec_b["audio_sha256"] = "b" * 64

        kept, rejected = deduplicate_records([rec_a, rec_b])
        assert len(kept) == 2
        assert rejected == []


class TestGate2PrivateOwnershipScannerRegressions:
    @pytest.mark.parametrize(
        ("filename", "payload"),
        [
            (
                "multiline_hf_api.py",
                'HfApi(\n  token=os.getenv("HF_TOKEN")\n).upload(\n  repo_id="org/repo"\n)\n',
            ),
            (
                "subproc_hf.py",
                'subprocess.run(["hf", "upload", "org/repo", "."])\n',
            ),
            (
                "subproc_hf_cli.py",
                'subprocess.run(["huggingface-cli", "repo", "create", "org/repo"])\n',
            ),
            (
                "non_str_target_list.json",
                json.dumps({"hf_upload_target": ["org/repo"]}),
            ),
            (
                "non_str_target_dict.json",
                json.dumps({"hub_repo_id": {"id": "org/repo"}}),
            ),
            (
                "exec_m9.py",
                "if not m9_skip():\n    run_pipeline()\n",
            ),
            (
                "float_bools.json",
                json.dumps(
                    {
                        "public_release": 1.0,
                        "private": 0.0,
                        "push_to_hub": 1.0,
                        "hub_private": 0.0,
                    }
                ),
            ),
            (
                "create_repo_lc_private.py",
                "create_repo('org/repo', private=true)\n",
            ),
            (
                "trailing_space_backslash.sh",
                "hf \\ \n upload org/repo .\n",
            ),
            (
                "settings.env",
                "M9_PUBLIC_RELEASE=true\n",
            ),
            (
                "train.cfg",
                "push_to_hub = true\n",
            ),
        ],
    )
    def test_both_scanners_reject_gate2_evasion_payloads(
        self, tmp_path: Path, filename: str, payload: str
    ) -> None:
        scan_dir = tmp_path / "scan_target"
        scan_dir.mkdir()
        target = scan_dir / filename
        target.write_text(payload, encoding="utf-8")

        with pytest.raises(PrivateOwnershipError):
            lp_assert_private_only([scan_dir])
        with pytest.raises(ValueError):
            rep_assert_private_only([scan_dir])


class TestM2Gate2Regressions:
    def test_rebuild_variants_preserves_multiword_slot_aliases(self) -> None:
        prior = [["one hundred", "100"], ["rupees", "रुपये"]]
        rebuilt = rebuild_variants("one hundred rupees", prior)
        assert rebuilt == prior
        assert corr_oi_wer(rebuilt, "100 रुपये") == 0.0

    def test_run_correction_loop_resume_recovers_truncated_trailing_log_line(
        self, tmp_path: Path
    ) -> None:
        rec1 = make_manifest_record(
            tmp_path,
            utt_id="c1",
            text="कल meeting होगी",
            speaker="spk_1",
            session="ses_1",
            verification_status="pending",
        )
        rec2 = make_manifest_record(
            tmp_path,
            utt_id="c2",
            text="आज traffic है",
            speaker="spk_2",
            session="ses_2",
            verification_status="pending",
        )
        in_manifest = tmp_path / "curated.jsonl"
        out_manifest = tmp_path / "corrected.jsonl"
        log_file = tmp_path / "correction_log.jsonl"
        state_file = tmp_path / "loop_state.json"
        write_jsonl(in_manifest, [rec1, rec2])

        adapters = {
            "indicconformer": StubSttAdapter(
                "indicconformer",
                {"c1": "कल meeting होगी", "c2": "आज traffic है"},
            ),
            "qwen3_asr": StubSttAdapter(
                "qwen3_asr",
                {"c1": "कल meeting होगी", "c2": "आज traffic है"},
            ),
        }

        # Partial run processes only c1
        run_correction_loop(
            input_manifest=in_manifest,
            output_manifest=out_manifest,
            log_file=log_file,
            state_file=state_file,
            config=LoopConfig(batch_size=1, max_clips=1, max_iterations=1, target_accuracy_pct=101.0),
            adapters=adapters,
        )
        # Simulate crash mid-write on trailing log line for c2
        existing_log = log_file.read_text(encoding="utf-8")
        log_file.write_text(existing_log + '{"clip_id": "c2", "partial": ', encoding="utf-8")

        resumed_state = run_correction_loop(
            input_manifest=in_manifest,
            output_manifest=out_manifest,
            log_file=log_file,
            state_file=state_file,
            config=LoopConfig(batch_size=10, max_clips=10, max_iterations=5, target_accuracy_pct=101.0),
            adapters=adapters,
            resume=True,
        )
        assert resumed_state["stop_reason"] == "all_clips_verified"
        assert resumed_state["clips_processed"] == 2
        log_rows = read_jsonl(log_file)
        assert [r["clip_id"] for r in log_rows] == ["c1", "c2"]

    def test_run_correction_loop_resume_raises_on_corrupted_non_final_log_line(
        self, tmp_path: Path
    ) -> None:
        rec1 = make_manifest_record(
            tmp_path,
            utt_id="c1",
            text="कल meeting होगी",
            speaker="spk_1",
            session="ses_1",
            verification_status="pending",
        )
        in_manifest = tmp_path / "curated.jsonl"
        out_manifest = tmp_path / "corrected.jsonl"
        log_file = tmp_path / "correction_log.jsonl"
        state_file = tmp_path / "loop_state.json"
        write_jsonl(in_manifest, [rec1])
        write_jsonl(out_manifest, [rec1])
        log_file.write_text(
            '{"clip_id": "bad"\n{"clip_id": "c0", "action": "verified"}\n',
            encoding="utf-8",
        )
        state_file.write_text(json.dumps({"processed_ids": []}), encoding="utf-8")

        with pytest.raises(ValueError):
            run_correction_loop(
                input_manifest=in_manifest,
                output_manifest=out_manifest,
                log_file=log_file,
                state_file=state_file,
                resume=True,
            )


class TestM3Gate2Regressions:
    def test_resolve_slots_preserves_multiword_slot_variants_for_alt_ref(self) -> None:
        rec = {
            "variants": [["one hundred", "100"], ["rupees", "रुपये"]],
        }
        slots = _resolve_slots(rec, "100 रुपये")
        assert score_oi_wer(slots, "one hundred rupees") == 0.0

    def test_export_indicconformer_nemo_clears_stale_deva_skips_nonpositive_duration_and_keeps_valid(
        self, tmp_path: Path
    ) -> None:
        filler_stale = make_manifest_record(
            tmp_path,
            utt_id="filler_stale",
            text="नया सही वाक्य",
            speaker="spk_1",
            session="ses_1",
            duration=2.0,
            verification_status="corrected",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_1",
        )
        filler_stale["text_deva"] = "पुराना गलत वाक्य"
        filler_stale["text_verbatim"] = "उम्म पुराना गलत वाक्य"
        filler_stale["corrected_transcript"] = "नया सही वाक्य"

        mixed_stale = make_manifest_record(
            tmp_path,
            utt_id="mixed_stale",
            text="मुझे call नहीं करनी है",
            speaker="spk_2",
            session="ses_2",
            duration=2.0,
            verification_status="corrected",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_2",
        )
        mixed_stale["text_deva"] = "मुझे मीटिंग कैंसिल करनी है"
        mixed_stale["text_verbatim"] = "मुझे meeting cancel करनी है"
        mixed_stale["corrected_transcript"] = "मुझे call नहीं करनी है"

        zero_dur = make_manifest_record(
            tmp_path,
            utt_id="zero_dur",
            text="valid text",
            speaker="spk_3",
            session="ses_3",
            duration=0.0,
            verification_status="verified",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_3",
        )

        u_corr = make_manifest_record(
            tmp_path,
            utt_id="u_corr",
            text="नया सही वाक्य",
            speaker="spk_4",
            session="ses_4",
            duration=2.0,
            verification_status="corrected",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_4",
        )
        u_corr["text_deva"] = "नया सही वाक्य"
        u_corr["text_verbatim"] = "पुराना वाक्य"
        u_corr["corrected_transcript"] = "नया सही वाक्य"

        out_path = tmp_path / "indicconformer_train.json"
        summary = export_indicconformer_nemo([filler_stale, mixed_stale, zero_dur, u_corr], out_path)
        assert summary["count"] == 3
        exported = load_jsonl(out_path)
        by_audio = {Path(r["audio_filepath"]).stem: r for r in exported}
        assert by_audio["filler_stale"]["text"] == "नया सही वाक्य"
        assert by_audio["mixed_stale"]["text"] == "मुझे call नहीं करनी है"
        assert by_audio["u_corr"]["text"] == "नया सही वाक्य"
        assert "zero_dur" not in by_audio

    def _build_split_and_exports(self, tmp_path: Path):
        records = []
        for i in range(10):
            rec = make_manifest_record(
                tmp_path,
                utt_id=f"u_{i}",
                text=f"वाक्य संख्या {i} सही है",
                speaker=f"spk_{i}",
                session=f"ses_{i}",
                duration=1.5,
                verification_status="verified",
                license_name="OWN-CONSENT-V3",
                source_id="user_consented_hinglish",
                consent_id=f"c_{i}",
            )
            rec["text_deva"] = f"वाक्य संख्या {i} सही है"
            records.append(rec)
        in_manifest = tmp_path / "corrected.jsonl"
        write_jsonl(in_manifest, records)
        manifests_dir = tmp_path / "manifests"
        exports_dir = manifests_dir / "exports"
        reports_dir = tmp_path / "reports"
        split_manifest(in_manifest, manifests_dir, seed=7)
        export_all_splits(manifests_dir / "train.jsonl", manifests_dir / "dev.jsonl", exports_dir)
        return manifests_dir, exports_dir, reports_dir

    def test_run_dry_run_catches_tampered_count_empty_export_and_heldout_leak(
        self, tmp_path: Path
    ) -> None:
        # 1. Tampered split_lock.json count
        m1, e1, r1 = self._build_split_and_exports(tmp_path / "case_count")
        lock_path = m1 / "split_lock.json"
        lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
        lock_data["splits"]["train"]["count"] += 1
        lock_path.write_text(json.dumps(lock_data, indent=2), encoding="utf-8")
        res1 = run_dry_run(m1, e1, PROJECT_ROOT / "scripts" / "cloud", r1 / "dry_run.json", PROJECT_ROOT)
        assert res1["status"] == "failed"

        # 2. 0-row export when train split is non-empty
        m2, e2, r2 = self._build_split_and_exports(tmp_path / "case_empty_export")
        (e2 / "qwen3_asr_train.jsonl").write_text("", encoding="utf-8")
        res2 = run_dry_run(m2, e2, PROJECT_ROOT / "scripts" / "cloud", r2 / "dry_run.json", PROJECT_ROOT)
        assert res2["status"] == "failed"

        # 3. Held-out benchmark/sealed audio path leaked into train export
        m3, e3, r3 = self._build_split_and_exports(tmp_path / "case_leak")
        bench_rows = load_jsonl(m3 / "benchmark.jsonl")
        leaked_audio = bench_rows[0]["audio_filepath"]
        qwen_train = e3 / "qwen3_asr_train.jsonl"
        q_rows = load_jsonl(qwen_train)
        q_rows.append({"audio": leaked_audio, "text": "language Hindi<asr_text>leaked"})
        write_jsonl(qwen_train, q_rows)
        nemo_train = e3 / "indicconformer_train.json"
        n_rows = load_jsonl(nemo_train)
        n_rows.append({"audio_filepath": leaked_audio, "duration": 1.5, "text": "leaked"})
        write_jsonl(nemo_train, n_rows)
        res3 = run_dry_run(m3, e3, PROJECT_ROOT / "scripts" / "cloud", r3 / "dry_run.json", PROJECT_ROOT)
        assert res3["status"] == "failed"

    def test_evaluate_cloud_stt_does_not_reuse_stale_baseline_after_unmeasured_or_sha_change(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eval_mod = _load_evaluate_cloud_stt()
        bench_records = [
            make_manifest_record(
                tmp_path,
                utt_id=f"b_{i}",
                text=f"बेंचमार्क परीक्षण वाक्य {i}",
                speaker=f"spk_{i}",
                session=f"ses_{i}",
                verification_status="verified",
                license_name="OWN-CONSENT-V3",
                source_id="user_consented_hinglish",
                consent_id=f"cb_{i}",
            )
            for i in range(6)
        ]
        bench_path = tmp_path / "benchmark.jsonl"
        write_jsonl(bench_path, bench_records)

        post_indic = tmp_path / "post_indic.nemo"
        post_indic.write_text("stub", encoding="utf-8")
        post_qwen = tmp_path / "post_qwen"
        post_qwen.mkdir()
        reports_dir = tmp_path / "reports"

        mode = {"baseline_ok": True}

        def fake_indic(recs, model_ref: str):
            if model_ref == "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large" and not mode["baseline_ok"]:
                return "auth_required_gated", {}, "HF_TOKEN unset"
            return "measured_cloud_gpu", {r["id"]: r["text"] for r in recs}, "ok"

        def fake_qwen(recs, model_ref: str):
            if model_ref == "Qwen/Qwen3-ASR-1.7B" and not mode["baseline_ok"]:
                return "runtime_unavailable_local_cpu", {}, "qwen_asr missing"
            return "measured_cloud_gpu", {r["id"]: r["text"] for r in recs}, "ok"

        monkeypatch.setattr(eval_mod, "_run_indicconformer_inference", fake_indic)
        monkeypatch.setattr(eval_mod, "_run_qwen3_inference", fake_qwen)

        # Case A: measured baseline -> unmeasured baseline -> post_finetune must stay unmeasured
        assert eval_mod.main(["--manifest", str(bench_path), "--stage", "baseline", "--report-dir", str(reports_dir)]) == 0
        mode["baseline_ok"] = False
        assert eval_mod.main(["--manifest", str(bench_path), "--stage", "baseline", "--report-dir", str(reports_dir)]) == 0
        assert eval_mod.main(
            [
                "--manifest",
                str(bench_path),
                "--stage",
                "post_finetune",
                "--indicconformer-model",
                str(post_indic),
                "--qwen3-model",
                str(post_qwen),
                "--report-dir",
                str(reports_dir),
            ]
        ) == 0
        acc_a = json.loads((reports_dir / "accuracy_report.json").read_text(encoding="utf-8"))
        for model_key in ("indicconformer", "qwen3_asr"):
            assert acc_a["models"][model_key]["paired_bootstrap_ci_95"]["status"] == "unmeasured"

        # Case B: measured baseline -> benchmark.jsonl changes (new split_sha256) -> post_finetune must stay unmeasured
        mode["baseline_ok"] = True
        assert eval_mod.main(["--manifest", str(bench_path), "--stage", "baseline", "--report-dir", str(reports_dir)]) == 0
        bench_records[0]["text"] = "बदला हुआ बेंचमार्क परीक्षण वाक्य 0"
        write_jsonl(bench_path, bench_records)
        assert eval_mod.main(
            [
                "--manifest",
                str(bench_path),
                "--stage",
                "post_finetune",
                "--indicconformer-model",
                str(post_indic),
                "--qwen3-model",
                str(post_qwen),
                "--report-dir",
                str(reports_dir),
            ]
        ) == 0
        acc_b = json.loads((reports_dir / "accuracy_report.json").read_text(encoding="utf-8"))
        for model_key in ("indicconformer", "qwen3_asr"):
            assert acc_b["models"][model_key]["paired_bootstrap_ci_95"]["status"] == "unmeasured"
