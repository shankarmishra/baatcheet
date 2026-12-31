from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from baatcheet_stt.correction.verifier import _resolve_reference_text as corr_resolve_ref_text
from baatcheet_stt.scoring.bootstrap import paired_bootstrap, paired_bootstrap_summary
from baatcheet_stt.scoring.metrics import (
    _extract_entity_text,
    _resolve_ref_text,
    _resolve_slots,
    cer,
    char_accuracy_pct,
    entity_accuracy_pct,
    evaluate_corpus,
    negation_recall_pct,
    oi_wer,
    oi_word_accuracy_pct,
    silence_hallucination_rate_pct,
    slice_metrics,
    wer,
    word_accuracy_pct,
)
from baatcheet_stt.scoring.normalizer import normalize_text, tokenize
from baatcheet_stt.training.splitter import (
    load_jsonl,
    resolve_ground_truth,
    split_manifest,
    split_records,
    verify_split_leakage,
)
from conftest import make_manifest_record, write_jsonl


class TestCanonicalNormalizer:
    def test_nfc_and_nukta_folding(self) -> None:
        precomposed = "\u0958रीब ज़मीन फ़ोन"  # क़, ज़, फ़ (precomposed)
        decomposed = "क\u093cरीब ज\u093cमीन फ\u093cोन"  # NFD nukta
        folded = "करीब जमीन फोन"
        assert normalize_text(precomposed) == normalize_text(decomposed) == normalize_text(folded)

    def test_indian_number_commas_and_decimals(self) -> None:
        assert normalize_text("कुल 1,50,000 रुपये हैं") == "कुल 150000 रुपये हैं"
        assert normalize_text("PI is 3.14 today.") == "pi is 3.14 today"

    def test_hyphen_split_and_ascii_only_lowercase(self) -> None:
        assert tokenize("Meeting-वीटिंग CANCEL-हो गई!") == [
            "meeting",
            "वीटिंग",
            "cancel",
            "हो",
            "गई",
        ]

    def test_negations_never_stripped(self) -> None:
        assert tokenize("मैं नहीं आऊँगा मत बोलो not now no way") == [
            "मैं",
            "नहीं",
            "आऊँगा",
            "मत",
            "बोलो",
            "not",
            "now",
            "no",
            "way",
        ]

    def test_silence_zero_ref_edge_cases(self) -> None:
        assert wer("", "") == 0.0
        assert wer("", "hello") == 1.0
        assert cer("", "") == 0.0
        assert cer("", "a") == 1.0
        assert oi_wer([], "") == 0.0
        assert oi_wer([], "हाँ") == 1.0


class TestScoringMetricsAndBootstrap:
    def test_worked_oi_wer_example(self) -> None:
        ref = "मुझे meeting cancel करनी है"
        slots = [
            ["मुझे"],
            ["meeting", "मीटिंग"],
            ["cancel", "कैंसिल", "कैंसल"],
            ["करनी"],
            ["है"],
        ]
        hyp_variant = "मुझे मीटिंग कैंसल करनी है"
        assert oi_wer(slots, hyp_variant) == 0.0
        assert oi_word_accuracy_pct(oi_wer(slots, hyp_variant)) == 100.0
        # Strict WER penalizes script difference (2/5 = 0.4)
        assert wer(ref, hyp_variant) == pytest.approx(0.4)
        assert word_accuracy_pct(wer(ref, hyp_variant)) == pytest.approx(60.0)

        hyp_one_del = "मुझे मीटिंग कैंसल करनी"
        assert oi_wer(slots, hyp_one_del) == pytest.approx(0.2)
        assert oi_word_accuracy_pct(oi_wer(slots, hyp_one_del)) == pytest.approx(80.0)

    def test_multiword_slot_variant_and_cer(self) -> None:
        slots = [["one hundred", "100"], ["rupees", "रुपये"]]
        assert oi_wer(slots, "100 रुपये") == 0.0
        assert oi_wer(slots, "one hundred rupees") == 0.0
        assert cer("abc", "abc") == 0.0
        assert char_accuracy_pct(0.25) == 75.0

    def test_negation_entity_silence_and_slice_metrics(self, tmp_path: Path) -> None:
        r1 = make_manifest_record(
            tmp_path,
            utt_id="u1",
            text="मुझे meeting नहीं करनी है",
            speaker="spk_1",
            session="ses_1",
            verification_status="verified",
            slices=["hinglish", "negation"],
            extra={"entities": [{"text": "meeting"}]},
        )
        r2 = make_manifest_record(
            tmp_path,
            utt_id="u2",
            text="",
            speaker="spk_2",
            session="ses_2",
            silence=True,
            verification_status="verified",
            slices=["silence"],
        )
        r3 = make_manifest_record(
            tmp_path,
            utt_id="u3",
            text="मत जाओ not now",
            speaker="spk_3",
            session="ses_3",
            verification_status="verified",
            slices=["hinglish", "negation"],
        )

        hyps = {
            "u1": "मुझे meeting करनी है",  # dropped "नहीं", kept "meeting"
            "u2": "नमस्ते",  # hallucinated on silence
            "u3": "मत जाओ not now",  # kept "मत" and "not"
        }
        # Negations: ref has {नहीं, मत, not} = 3; matched {मत, not} = 2 -> 66.6667%
        assert negation_recall_pct([r1, r2, r3], hyps) == pytest.approx(66.6667, abs=1e-3)
        assert entity_accuracy_pct([r1, r2, r3], hyps) == pytest.approx(100.0)
        assert silence_hallucination_rate_pct([r1, r2, r3], hyps) == pytest.approx(100.0)

        corpus = evaluate_corpus([r1, r2, r3], hyps)
        assert corpus["count"] == 3
        assert "hinglish" in corpus["slices"]
        assert "negation" in corpus["slices"]
        assert "silence" in corpus["slices"]
        slices = slice_metrics([r1, r2, r3], hyps)
        assert slices["silence"]["silence_hallucination_rate_pct"] == pytest.approx(100.0)

    def test_speaker_clustered_paired_bootstrap_ci(self) -> None:
        # 6 speakers, model B consistently has fewer errors than model A
        rows = [
            ("spk_1", 3, 0, 5),
            ("spk_1", 2, 0, 5),
            ("spk_2", 2, 1, 5),
            ("spk_3", 4, 1, 6),
            ("spk_4", 3, 0, 5),
            ("spk_5", 2, 0, 4),
            ("spk_6", 3, 1, 5),
        ]
        ci_low_1, ci_high_1 = paired_bootstrap(rows, reps=2000, seed=7)
        ci_low_2, ci_high_2 = paired_bootstrap(rows, reps=2000, seed=7)
        assert (ci_low_1, ci_high_1) == (ci_low_2, ci_high_2)
        assert ci_low_1 > 0.0
        assert ci_high_1 >= ci_low_1

        per_a = [
            {"id": f"u{i}", "speaker": spk, "oi_errors": ea, "oi_words": w}
            for i, (spk, ea, _, w) in enumerate(rows)
        ]
        per_b = [
            {"id": f"u{i}", "speaker": spk, "oi_errors": eb, "oi_words": w}
            for i, (spk, _, eb, w) in enumerate(rows)
        ]
        summary = paired_bootstrap_summary(per_a, per_b, reps=2000, seed=7)
        assert summary["status"] == "measured"
        assert summary["num_speakers"] == 6
        assert summary["b_significantly_better_than_a"] is True


class TestDisjointFourWaySplitter:
    def _build_split_records(self, tmp_path: Path, count: int = 12) -> list[dict]:
        texts = [
            "मुझे आज ऑफिस जाना है",
            "क्या आप कल मीटिंग में आएंगे",
            "फाइल को सेव कर दीजिए",
            "नेटवर्क थोड़ा स्लो चल रहा है",
            "कृपया अपना नंबर दोहराएं",
            "मैं पाँच मिनट में कॉल करता हूँ",
            "ऑर्डर कैंसल नहीं करना है",
            "पेमेंट सफल हो गया है",
            "अगला स्टेशन राजीव चौक है",
            "मौसम बहुत सुहावना है",
            "ट्रेन समय पर पहुंच गई",
            "सभी रिपोर्ट्स तैयार हैं",
        ]
        records = []
        for i in range(count):
            rec = make_manifest_record(
                tmp_path,
                utt_id=f"utt_{i:03d}",
                text=texts[i % len(texts)] + ("" if i < len(texts) else f" {i}"),
                speaker=f"spk_{i:02d}",
                session=f"ses_{i:02d}",
                verification_status="verified",
                license_name="OWN-CONSENT-V3",
                source_id="user_consented_hinglish",
                consent_id=f"c_{i:03d}",
            )
            records.append(rec)
        return records

    def test_four_way_split_zero_leakage_and_sha256_lock(self, tmp_path: Path) -> None:
        records = self._build_split_records(tmp_path, count=12)
        # Add a duplicate normalized text across two DIFFERENT speakers to verify cross-split dedup
        dup_rec = make_manifest_record(
            tmp_path,
            utt_id="utt_dup_text",
            text=records[0]["text"],
            speaker="spk_99",
            session="ses_99",
            verification_status="verified",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_099",
        )
        # Add a rejected record and a TEST-FIXTURE-ONLY record to ensure both are excluded
        rejected_rec = make_manifest_record(
            tmp_path,
            utt_id="utt_rejected",
            text="रद्द किया गया क्लिप",
            speaker="spk_rej",
            session="ses_rej",
            verification_status="rejected",
            license_name="OWN-CONSENT-V3",
            source_id="user_consented_hinglish",
            consent_id="c_rej",
        )
        fixture_rec = make_manifest_record(
            tmp_path,
            utt_id="utt_fixture_only",
            text="टेस्ट फिक्सचर क्लिप",
            speaker="spk_fix",
            session="ses_fix",
            verification_status="verified",
            license_name="TEST-FIXTURE-ONLY",
        )

        input_manifest = tmp_path / "corrected_manifest.jsonl"
        write_jsonl(input_manifest, [*records, dup_rec, rejected_rec, fixture_rec])

        out_dir = tmp_path / "splits"
        lock = split_manifest(input_manifest, out_dir, seed=7)

        assert set(lock["splits"].keys()) == {"train", "dev", "benchmark", "sealed"}
        assert lock["leakage_checks"]["all_pairs_verified"] is True
        assert lock["leakage_checks"]["speaker_overlap"] == 0
        assert lock["leakage_checks"]["session_overlap"] == 0
        assert lock["leakage_checks"]["normalized_text_overlap"] == 0
        assert len(lock["leakage_checks"]["pairs"]) == 6  # C(4, 2) = 6 pairs including {dev, benchmark, sealed}
        assert lock["excluded_counts"]["rejected"] == 1
        assert lock["excluded_counts"]["test_fixture_only"] == 1

        # Verify split_lock.json SHA-256 matches files on disk
        lock_file = out_dir / "split_lock.json"
        assert lock_file.exists()
        loaded_lock = json.loads(lock_file.read_text(encoding="utf-8"))
        loaded_splits = {}
        for split_name in ("train", "dev", "benchmark", "sealed"):
            split_path = out_dir / f"{split_name}.jsonl"
            assert split_path.exists()
            actual_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
            assert loaded_lock["splits"][split_name]["sha256"] == actual_sha
            loaded_splits[split_name] = load_jsonl(split_path)
            assert len(loaded_splits[split_name]) >= 1

        reverified = verify_split_leakage(loaded_splits)
        assert reverified["all_pairs_verified"] is True

    def test_raises_value_error_when_fewer_than_four_connected_components(self, tmp_path: Path) -> None:
        # 6 clips, but sessions bridge speakers into only 3 connected components
        records = [
            make_manifest_record(tmp_path, utt_id="c1", text="वाक्य एक", speaker="s1", session="sesA", verification_status="verified", license_name="OWN-CONSENT-V3", source_id="user_consented_hinglish", consent_id="c1"),
            make_manifest_record(tmp_path, utt_id="c2", text="वाक्य दो", speaker="s2", session="sesA", verification_status="verified", license_name="OWN-CONSENT-V3", source_id="user_consented_hinglish", consent_id="c2"),
            make_manifest_record(tmp_path, utt_id="c3", text="वाक्य तीन", speaker="s3", session="sesB", verification_status="verified", license_name="OWN-CONSENT-V3", source_id="user_consented_hinglish", consent_id="c3"),
            make_manifest_record(tmp_path, utt_id="c4", text="वाक्य चार", speaker="s3", session="sesC", verification_status="verified", license_name="OWN-CONSENT-V3", source_id="user_consented_hinglish", consent_id="c4"),
            make_manifest_record(tmp_path, utt_id="c5", text="वाक्य पांच", speaker="s4", session="sesD", verification_status="verified", license_name="OWN-CONSENT-V3", source_id="user_consented_hinglish", consent_id="c5"),
            make_manifest_record(tmp_path, utt_id="c6", text="वाक्य छह", speaker="s4", session="sesD", verification_status="verified", license_name="OWN-CONSENT-V3", source_id="user_consented_hinglish", consent_id="c6"),
        ]
        with pytest.raises(ValueError, match="connected components"):
            split_records(records)


class TestReferenceAndSlotParityRegressions:
    def test_empty_corrected_transcript_preserved_without_fallback_to_stale_text(
        self,
        tmp_path: Path,
    ) -> None:
        corrected_silence = make_manifest_record(
            tmp_path,
            utt_id="sil_corr",
            text="पुराना गलत टेक्स्ट",
            speaker="spk_sc",
            session="ses_sc",
            verification_status="corrected",
            extra={"corrected_transcript": "", "lang_mix": "silence", "slices": ["silence"]},
        )
        assert _resolve_ref_text(corrected_silence) == ""
        assert resolve_ground_truth(corrected_silence) == ""

        # None still falls back to text
        uncorrected = {"text": "मूल वाक्य", "corrected_transcript": None}
        assert _resolve_ref_text(uncorrected) == "मूल वाक्य"
        assert resolve_ground_truth(uncorrected) == "मूल वाक्य"

        # Corpus evaluation treats corrected_transcript=="" as silence reference
        res = evaluate_corpus([corrected_silence], {"sil_corr": ""})
        assert res["oi_wer"] == 0.0
        assert res["wer"] == 0.0

    def test_resolve_slots_rejects_stale_misaligned_variants(self) -> None:
        stale_rec = {
            "id": "stale_v1",
            "text": "नया सही वाक्य",
            "corrected_transcript": "नया सही वाक्य",
            "variants": [["पुराना"], ["गलत"], ["वाक्य"]],
        }
        slots = _resolve_slots(stale_rec, "नया सही वाक्य")
        assert slots == [[["नया"]], [["सही"]], [["वाक्य"]]]
        res = evaluate_corpus([stale_rec], {"stale_v1": "नया सही वाक्य"})
        assert res["oi_wer"] == 0.0
        assert res["oi_word_accuracy_pct"] == 100.0

    def test_split_records_raises_when_cross_split_dedup_leaves_active_split_empty(
        self,
        tmp_path: Path,
    ) -> None:
        # 4 distinct speakers/sessions, but identical normalized text across all 4 ->
        # cross-split text deduplication drops 3 clips, leaving active splits empty.
        records = [
            make_manifest_record(
                tmp_path,
                utt_id=f"dup_{i}",
                text="यह एक ही वाक्य है",
                speaker=f"spk_{i}",
                session=f"ses_{i}",
                verification_status="verified",
                license_name="OWN-CONSENT-V3",
                source_id="user_consented_hinglish",
                consent_id=f"c_{i}",
            )
            for i in range(4)
        ]
        with pytest.raises(ValueError):
            split_records(records)

    def test_evaluate_corpus_handles_none_hypothesis_and_entity_none_and_empty_variant(
        self,
        tmp_path: Path,
    ) -> None:
        rec = make_manifest_record(
            tmp_path,
            utt_id="e1",
            text="hello world",
            speaker="spk_e1",
            session="ses_e1",
            verification_status="verified",
            variants=[["hello"], ["world", ""]],
        )
        # Empty variant ["world", ""] must cause _resolve_slots to reject raw_variants
        slots = _resolve_slots(rec, "hello world")
        assert slots == [[["hello"]], [["world"]]]

        assert _extract_entity_text(None) == ""

        # None hypothesis in hyp_by_id must not crash evaluate_corpus
        corpus = evaluate_corpus([rec], {"e1": None})  # type: ignore[dict-item]
        assert corpus["count"] == 1
        assert corpus["wer"] == 1.0
        assert corpus["oi_wer"] == 1.0

    def test_silence_lang_mix_with_stale_text_resolves_to_empty_consistently(
        self,
        tmp_path: Path,
    ) -> None:
        sil_stale = make_manifest_record(
            tmp_path,
            utt_id="sil_stale",
            text="oops",
            speaker="spk_ss",
            session="ses_ss",
            silence=True,
            verification_status="pending",
            extra={"lang_mix": "silence", "corrected_transcript": None, "text": "oops"},
        )
        assert _resolve_ref_text(sil_stale) == ""
        assert resolve_ground_truth(sil_stale) == ""
        assert corr_resolve_ref_text(sil_stale) == ""
