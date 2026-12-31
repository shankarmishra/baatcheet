from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest

from baatcheet_stt.scoring.metrics import evaluate_corpus
from baatcheet_stt.training.dry_run import run_dry_run
from baatcheet_stt.training.exporters import (
    export_all_splits,
    export_indicconformer_nemo,
    export_qwen3_asr,
)
from baatcheet_stt.training.reporting import (
    build_accuracy_report,
    build_stage_metrics_block,
    write_accuracy_reports,
)
from baatcheet_stt.training.splitter import load_jsonl, split_manifest
from conftest import make_manifest_record, run_cli, write_jsonl

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestExporters:
    def test_qwen3_and_nemo_exports_resolve_corrected_transcript_and_exclude_invalid(
        self,
        tmp_path: Path,
    ) -> None:
        rec_corrected = make_manifest_record(
            tmp_path,
            utt_id="u_corr",
            text="पुराना गलत टेक्स्ट",
            speaker="spk_1",
            session="ses_1",
            verification_status="corrected",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_1",
            extra={
                "corrected_transcript": "नया सही टेक्स्ट",
                "text_deva": "नया सही देवनागरी टेक्स्ट",
            },
        )
        rec_silence = make_manifest_record(
            tmp_path,
            utt_id="u_sil",
            text="",
            speaker="spk_2",
            session="ses_2",
            silence=True,
            verification_status="verified",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_2",
        )
        rec_rejected = make_manifest_record(
            tmp_path,
            utt_id="u_rej",
            text="रद्द क्लिप",
            speaker="spk_3",
            session="ses_3",
            verification_status="rejected",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_3",
        )
        rec_fixture = make_manifest_record(
            tmp_path,
            utt_id="u_fix",
            text="फिक्सचर क्लिप",
            speaker="spk_4",
            session="ses_4",
            verification_status="verified",
            license_name="TEST-FIXTURE-ONLY",
        )

        records = [rec_corrected, rec_silence, rec_rejected, rec_fixture]

        qwen_out = tmp_path / "exports" / "qwen3_asr_train.jsonl"
        qwen_meta = export_qwen3_asr(records, qwen_out, language_prefix="Hindi")
        qwen_rows = load_jsonl(qwen_out)
        assert qwen_meta["count"] == 2  # u_corr + u_sil (rejected & fixture excluded)
        assert qwen_rows[0]["audio"] == rec_corrected["audio_filepath"]
        assert qwen_rows[0]["text"] == "language Hindi<asr_text>नया सही टेक्स्ट"

        qwen_none_out = tmp_path / "exports" / "qwen3_asr_none.jsonl"
        export_qwen3_asr([rec_corrected], qwen_none_out, language_prefix="None")
        assert load_jsonl(qwen_none_out)[0]["text"] == "language None<asr_text>नया सही टेक्स्ट"

        nemo_out = tmp_path / "exports" / "indicconformer_train.json"
        nemo_meta = export_indicconformer_nemo(records, nemo_out, use_text_deva=True)
        nemo_rows = load_jsonl(nemo_out)
        assert nemo_meta["count"] == 1  # silence, rejected, and fixture all excluded
        assert nemo_meta["skipped_silence_or_empty"] == 1
        assert nemo_rows[0]["audio_filepath"] == rec_corrected["audio_filepath"]
        assert nemo_rows[0]["text"] == "नया सही देवनागरी टेक्स्ट"

    def test_nemo_export_ignores_stale_text_deva_matching_text_verbatim_on_corrected(
        self,
        tmp_path: Path,
    ) -> None:
        rec = make_manifest_record(
            tmp_path,
            utt_id="u_stale_deva",
            text="नया सही वाक्य",
            speaker="spk_sd",
            session="ses_sd",
            verification_status="corrected",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_sd",
            extra={
                "text_verbatim": "पुराना गलत वाक्य",
                "text_deva": "पुराना गलत वाक्य",
                "corrected_transcript": "नया सही वाक्य",
            },
        )
        nemo_out = tmp_path / "exports" / "indicconformer_stale_deva.json"
        export_indicconformer_nemo([rec], nemo_out, use_text_deva=True)
        rows = load_jsonl(nemo_out)
        assert len(rows) == 1
        assert rows[0]["text"] == "नया सही वाक्य"


class TestDryRunAndEvaluateCloudStt:
    def _prepare_tmp_pipeline(self, tmp_path: Path) -> tuple[Path, Path, Path, Path]:
        texts = [
            "मुझे आज मीटिंग में जाना है",
            "कृपया फाइल को सेव कीजिए",
            "नेटवर्क बहुत धीमा चल रहा है",
            "मैं पाँच मिनट में कॉल करूँगा",
            "ऑर्डर कैंसल नहीं करना है",
            "पेमेंट सफल हो गया है",
            "ट्रेन समय पर पहुंच गई है",
            "मौसम आज काफी अच्छा है",
        ]
        records = [
            make_manifest_record(
                tmp_path,
                utt_id=f"utt_{i:03d}",
                text=texts[i],
                speaker=f"spk_{i:02d}",
                session=f"ses_{i:02d}",
                verification_status="verified",
                license_name="OWN-CONSENT-V3",
                source_id="user_consented_hinglish",
                consent_id=f"c_{i:03d}",
            )
            for i in range(len(texts))
        ]
        # Add one silence clip so benchmark can contain silence while NeMo export excludes it
        records.append(
            make_manifest_record(
                tmp_path,
                utt_id="utt_sil",
                text="",
                speaker="spk_sil",
                session="ses_sil",
                silence=True,
                verification_status="verified",
                license_name="OWN-CONSENT-V3",
                source_id="user_consented_hinglish",
                consent_id="c_sil",
            )
        )

        input_manifest = tmp_path / "corrected_manifest.jsonl"
        write_jsonl(input_manifest, records)

        manifests_dir = tmp_path / "manifests"
        exports_dir = manifests_dir / "exports"
        reports_dir = tmp_path / "reports"

        split_manifest(input_manifest, manifests_dir, seed=7)
        export_all_splits(
            manifests_dir / "train.jsonl",
            manifests_dir / "dev.jsonl",
            exports_dir,
        )
        return input_manifest, manifests_dir, exports_dir, reports_dir

    def test_run_dry_run_and_evaluate_cloud_stt_dry_run(self, tmp_path: Path) -> None:
        _, manifests_dir, exports_dir, reports_dir = self._prepare_tmp_pipeline(tmp_path)
        dry_report_path = reports_dir / "dry_run_report.json"

        report = run_dry_run(
            manifests_dir=manifests_dir,
            exports_dir=exports_dir,
            cloud_dir=PROJECT_ROOT / "scripts" / "cloud",
            report_path=dry_report_path,
            repo_root=PROJECT_ROOT,
        )
        assert dry_report_path.exists()
        assert report["status"] == "passed", f"Dry run failed: {report}"
        assert report["private_ownership_verified"] is True
        assert report["m9_excluded"] is True
        assert all(c["passed"] for c in report["checks"])

        # Direct subprocess check of scripts/cloud/evaluate_cloud_stt.py --dry-run --write-report
        eval_script = PROJECT_ROOT / "scripts" / "cloud" / "evaluate_cloud_stt.py"
        proc = run_cli(
            str(eval_script),
            [
                "--dry-run",
                "--manifest",
                str(manifests_dir / "benchmark.jsonl"),
                "--write-report",
                "--report-dir",
                str(reports_dir),
            ],
            cwd=PROJECT_ROOT,
            is_script=True,
        )
        assert proc.returncode == 0, f"evaluate_cloud_stt --dry-run failed: {proc.stderr}\n{proc.stdout}"
        out = json.loads(proc.stdout)
        assert out["status"] == "passed"
        assert out["measurement_status"] == "dry_run_stub"
        assert out["private_ownership_verified"] is True
        assert out["models"]["indicconformer"]["oi_word_accuracy_pct"] is None
        assert out["models"]["qwen3_asr"]["oi_word_accuracy_pct"] is None

        # Verify written dry-run report preserves null accuracy when unmeasured
        acc = json.loads((reports_dir / "accuracy_report.json").read_text(encoding="utf-8"))
        assert acc["models"]["indicconformer"]["baseline"]["measurement_status"] == "dry_run_stub"
        assert acc["models"]["indicconformer"]["baseline"]["oi_word_accuracy_pct"] is None

    def test_dry_run_detects_tampered_split_sha256(self, tmp_path: Path) -> None:
        _, manifests_dir, exports_dir, reports_dir = self._prepare_tmp_pipeline(tmp_path)
        bench_path = manifests_dir / "benchmark.jsonl"
        bench_path.write_text(bench_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        # Append an altered copy of first line so bytes change and sha256 mismatches
        rows = load_jsonl(bench_path)
        if rows:
            rows[0]["text"] = "tampered text"
            write_jsonl(bench_path, rows)

        report = run_dry_run(
            manifests_dir=manifests_dir,
            exports_dir=exports_dir,
            cloud_dir=PROJECT_ROOT / "scripts" / "cloud",
            report_path=reports_dir / "dry_run_report.json",
            repo_root=PROJECT_ROOT,
        )
        assert report["status"] == "failed"

    def test_dry_run_fails_when_split_lock_missing_sha256_or_benchmark_entry(
        self,
        tmp_path: Path,
    ) -> None:
        _, manifests_dir, exports_dir, reports_dir = self._prepare_tmp_pipeline(tmp_path)
        lock_path = manifests_dir / "split_lock.json"
        orig_lock = json.loads(lock_path.read_text(encoding="utf-8"))

        # Case 1: Delete "sha256" from a split in split_lock.json
        no_sha_lock = json.loads(json.dumps(orig_lock))
        no_sha_lock["splits"]["benchmark"].pop("sha256", None)
        lock_path.write_text(json.dumps(no_sha_lock, indent=2), encoding="utf-8")
        rep_no_sha = run_dry_run(
            manifests_dir=manifests_dir,
            exports_dir=exports_dir,
            cloud_dir=PROJECT_ROOT / "scripts" / "cloud",
            report_path=reports_dir / "dry_no_sha.json",
            repo_root=PROJECT_ROOT,
        )
        assert rep_no_sha["status"] == "failed"

        # Case 2: Remove "benchmark" split entry entirely from split_lock.json
        no_bench_lock = json.loads(json.dumps(orig_lock))
        no_bench_lock["splits"].pop("benchmark", None)
        lock_path.write_text(json.dumps(no_bench_lock, indent=2), encoding="utf-8")
        rep_no_bench = run_dry_run(
            manifests_dir=manifests_dir,
            exports_dir=exports_dir,
            cloud_dir=PROJECT_ROOT / "scripts" / "cloud",
            report_path=reports_dir / "dry_no_bench.json",
            repo_root=PROJECT_ROOT,
        )
        assert rep_no_bench["status"] == "failed"

    def test_training_cli_run_all_with_tmp_paths(self, tmp_path: Path) -> None:
        input_manifest, _, _, _ = self._prepare_tmp_pipeline(tmp_path)
        cli_manifests = tmp_path / "cli_manifests"
        cli_exports = cli_manifests / "exports"
        cli_reports = tmp_path / "cli_reports"

        proc = run_cli(
            "baatcheet_stt.training.cli",
            [
                "--input-manifest",
                str(input_manifest),
                "--manifests-dir",
                str(cli_manifests),
                "--exports-dir",
                str(cli_exports),
                "--cloud-dir",
                str(PROJECT_ROOT / "scripts" / "cloud"),
                "--report-dir",
                str(cli_reports),
                "--run-all",
            ],
            cwd=PROJECT_ROOT,
            env_overrides={"HF_TOKEN": None, "HUGGING_FACE_HUB_TOKEN": None},
        )
        assert proc.returncode == 0, f"training.cli failed: {proc.stderr}\n{proc.stdout}"
        assert (cli_reports / "dry_run_report.json").exists()
        assert (cli_reports / "accuracy_report.json").exists()
        assert (cli_reports / "accuracy_report.md").exists()


class TestAccuracyReportingRules:
    @pytest.mark.parametrize(
        "unmeasured_status",
        ["auth_required_gated", "runtime_unavailable_local_cpu", "dry_run_stub"],
    )
    def test_unmeasured_statuses_force_null_numeric_accuracy_fields(
        self,
        unmeasured_status: str,
    ) -> None:
        fake_metrics = {
            "count": 5,
            "wer": 0.1,
            "oi_wer": 0.05,
            "cer": 0.03,
            "word_accuracy_pct": 90.0,
            "oi_word_accuracy_pct": 95.0,
            "char_accuracy_pct": 97.0,
        }
        block = build_stage_metrics_block(
            measurement_status=unmeasured_status,
            metrics=fake_metrics,
            detail="Unmeasured run must never emit fabricated numbers",
        )
        assert block["measurement_status"] == unmeasured_status
        for field in (
            "wer",
            "oi_wer",
            "cer",
            "word_accuracy_pct",
            "oi_word_accuracy_pct",
            "char_accuracy_pct",
            "negation_recall_pct",
            "silence_hallucination_rate_pct",
        ):
            assert block[field] is None

    def test_measured_statuses_emit_percentages_and_markdown_report(self, tmp_path: Path) -> None:
        r1 = make_manifest_record(
            tmp_path,
            utt_id="m1",
            text="मुझे meeting cancel करनी है",
            variants=[["मुझे"], ["meeting", "मीटिंग"], ["cancel", "कैंसिल"], ["करनी"], ["है"]],
            speaker="spk_1",
            session="ses_1",
            verification_status="verified",
            slices=["hinglish"],
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_m1",
        )
        eval_base = evaluate_corpus([r1], {"m1": "मुझे मीटिंग कैंसिल करनी"})  # 4/5 = 80% OI acc
        eval_post = evaluate_corpus([r1], {"m1": "मुझे मीटिंग कैंसिल करनी है"})  # 5/5 = 100% OI acc

        indic_base = build_stage_metrics_block("measured_local_cpu", eval_base, detail="local test")
        indic_post = build_stage_metrics_block("measured_cloud_gpu", eval_post, detail="gpu ft test")
        qwen_base = build_stage_metrics_block("measured_local_cpu", eval_post, detail="local test")
        qwen_post = build_stage_metrics_block("runtime_unavailable_local_cpu", detail="gpu pending")

        report = build_accuracy_report(
            split_name="benchmark",
            split_sha256=hashlib.sha256(b"test").hexdigest(),
            indicconformer_baseline=indic_base,
            qwen3_baseline=qwen_base,
            indicconformer_post_ft=indic_post,
            qwen3_post_ft=qwen_post,
        )
        json_path, md_path = write_accuracy_reports(report, tmp_path / "reports")
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded["private_ownership"]["baatcheet_stt_private"] is True
        assert loaded["private_ownership"]["m9_public_release"] is False
        assert loaded["models"]["indicconformer"]["baseline"]["oi_word_accuracy_pct"] == pytest.approx(80.0)
        assert loaded["models"]["indicconformer"]["post_finetune"]["oi_word_accuracy_pct"] == pytest.approx(100.0)
        assert loaded["models"]["qwen3_asr"]["post_finetune"]["oi_word_accuracy_pct"] is None

        md_text = md_path.read_text(encoding="utf-8")
        assert "IndicConformer 120M" in md_text
        assert "Qwen3-ASR" in md_text
        assert "80.00%" in md_text
        assert "100.00%" in md_text
        assert "null (unmeasured)" in md_text


def _load_evaluate_cloud_stt_module():
    script_path = PROJECT_ROOT / "scripts" / "cloud" / "evaluate_cloud_stt.py"
    spec = importlib.util.spec_from_file_location("evaluate_cloud_stt_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestEvaluateCloudSttCrossStageAndGated:
    def test_cross_stage_baseline_then_post_finetune_populates_paired_bootstrap(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        eval_mod = _load_evaluate_cloud_stt_module()
        records = [
            make_manifest_record(
                tmp_path,
                utt_id=f"u_{i}",
                text=f"यह वाक्य संख्या {i} ठीक है",
                speaker=f"spk_{i}",
                session=f"ses_{i}",
                verification_status="verified",
                license_name="OWN-CONSENT-V3",
                source_id="user_consented_hinglish",
                consent_id=f"c_{i}",
            )
            for i in range(6)
        ]
        bench_path = tmp_path / "benchmark.jsonl"
        write_jsonl(bench_path, records)

        post_indic_ckpt = tmp_path / "post_indic.nemo"
        post_indic_ckpt.write_text("stub", encoding="utf-8")
        post_qwen_dir = tmp_path / "post_qwen"
        post_qwen_dir.mkdir(parents=True)

        base_hyps = {r["id"]: "गलत शब्द बिल्कुल अलग उत्तर" for r in records}
        post_hyps = {r["id"]: r["text"] for r in records}

        def fake_indic(recs, model_ref: str):
            hyps = post_hyps if model_ref == str(post_indic_ckpt) else base_hyps
            return "measured_cloud_gpu", hyps, f"mock indic ({model_ref})"

        def fake_qwen(recs, model_ref: str):
            hyps = post_hyps if model_ref == str(post_qwen_dir) else base_hyps
            return "measured_cloud_gpu", hyps, f"mock qwen ({model_ref})"

        monkeypatch.setattr(eval_mod, "_run_indicconformer_inference", fake_indic)
        monkeypatch.setattr(eval_mod, "_run_qwen3_inference", fake_qwen)

        reports_dir = tmp_path / "reports"
        rc1 = eval_mod.main(
            [
                "--manifest",
                str(bench_path),
                "--stage",
                "baseline",
                "--report-dir",
                str(reports_dir),
            ]
        )
        assert rc1 == 0

        rc2 = eval_mod.main(
            [
                "--manifest",
                str(bench_path),
                "--stage",
                "post_finetune",
                "--indicconformer-model",
                str(post_indic_ckpt),
                "--qwen3-model",
                str(post_qwen_dir),
                "--report-dir",
                str(reports_dir),
            ]
        )
        assert rc2 == 0

        acc = json.loads((reports_dir / "accuracy_report.json").read_text(encoding="utf-8"))
        for model_key in ("indicconformer", "qwen3_asr"):
            model_blk = acc["models"][model_key]
            assert model_blk["baseline"]["measurement_status"] == "measured_cloud_gpu"
            assert model_blk["post_finetune"]["measurement_status"] == "measured_cloud_gpu"
            ci = model_blk["paired_bootstrap_ci_95"]
            assert ci["status"] == "measured"
            assert ci["ci_low"] > 0.0
            assert ci["b_significantly_better_than_a"] is True

    @pytest.mark.parametrize(
        "err_message",
        [
            "401 Client Error: Unauthorized for gated repo",
            "403 Forbidden: Access to gated model is restricted",
        ],
    )
    def test_gated_401_403_errors_map_to_auth_required_gated(
        self,
        monkeypatch: pytest.MonkeyPatch,
        err_message: str,
    ) -> None:
        eval_mod = _load_evaluate_cloud_stt_module()
        monkeypatch.setenv("HF_TOKEN", "hf_dummy_token")

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]

        class _FakeASRModel:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                raise RuntimeError(err_message)

        fake_nemo = types.ModuleType("nemo")
        fake_nemo_coll = types.ModuleType("nemo.collections")
        fake_nemo_asr = types.ModuleType("nemo.collections.asr")
        fake_nemo_asr.models = types.SimpleNamespace(ASRModel=_FakeASRModel)  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "nemo", fake_nemo)
        monkeypatch.setitem(sys.modules, "nemo.collections", fake_nemo_coll)
        monkeypatch.setitem(sys.modules, "nemo.collections.asr", fake_nemo_asr)

        status, hyps, _ = eval_mod._run_indicconformer_inference(
            [],
            "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
        )
        assert status == "auth_required_gated"
        assert hyps == {}

    def test_cross_split_baseline_dev_does_not_leak_into_benchmark_post_finetune(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        eval_mod = _load_evaluate_cloud_stt_module()
        dev_records = [
            make_manifest_record(
                tmp_path,
                utt_id=f"dev_{i}",
                text=f"देव वाक्य संख्या {i} है",
                speaker=f"spk_d_{i}",
                session=f"ses_d_{i}",
                verification_status="verified",
                license_name="OWN-CONSENT-V3",
                source_id="user_consented_hinglish",
                consent_id=f"cd_{i}",
            )
            for i in range(6)
        ]
        bench_records = [
            make_manifest_record(
                tmp_path,
                utt_id=f"bench_{i}",
                text=f"बेंचमार्क वाक्य संख्या {i} है",
                speaker=f"spk_b_{i}",
                session=f"ses_b_{i}",
                verification_status="verified",
                license_name="OWN-CONSENT-V3",
                source_id="user_consented_hinglish",
                consent_id=f"cb_{i}",
            )
            for i in range(6)
        ]
        dev_path = tmp_path / "dev.jsonl"
        bench_path = tmp_path / "benchmark.jsonl"
        write_jsonl(dev_path, dev_records)
        write_jsonl(bench_path, bench_records)

        post_indic = tmp_path / "post_indic.nemo"
        post_indic.write_text("stub", encoding="utf-8")
        post_qwen = tmp_path / "post_qwen"
        post_qwen.mkdir(parents=True)

        def fake_indic(recs, model_ref: str):
            hyps = {r["id"]: r["text"] for r in recs}
            return "measured_cloud_gpu", hyps, f"mock ({model_ref})"

        def fake_qwen(recs, model_ref: str):
            hyps = {r["id"]: r["text"] for r in recs}
            return "measured_cloud_gpu", hyps, f"mock ({model_ref})"

        monkeypatch.setattr(eval_mod, "_run_indicconformer_inference", fake_indic)
        monkeypatch.setattr(eval_mod, "_run_qwen3_inference", fake_qwen)

        reports_dir = tmp_path / "reports"
        assert (
            eval_mod.main(
                [
                    "--manifest",
                    str(dev_path),
                    "--split-name",
                    "dev",
                    "--stage",
                    "baseline",
                    "--report-dir",
                    str(reports_dir),
                ]
            )
            == 0
        )
        assert (
            eval_mod.main(
                [
                    "--manifest",
                    str(bench_path),
                    "--split-name",
                    "benchmark",
                    "--stage",
                    "post_finetune",
                    "--indicconformer-model",
                    str(post_indic),
                    "--qwen3-model",
                    str(post_qwen),
                    "--report-dir",
                    str(reports_dir),
                ]
            )
            == 0
        )

        acc = json.loads((reports_dir / "accuracy_report.json").read_text(encoding="utf-8"))
        assert acc["split_name"] == "benchmark"
        for model_key in ("indicconformer", "qwen3_asr"):
            model_blk = acc["models"][model_key]
            assert model_blk["baseline"]["measurement_status"] != "measured_cloud_gpu"
            assert model_blk["baseline"]["oi_word_accuracy_pct"] is None
            assert model_blk["paired_bootstrap_ci_95"]["status"] == "unmeasured"
