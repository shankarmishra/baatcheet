"""STT Noise & Reverb Robustness Matrix — Baatcheet Marathon Benchmark.

Evaluates:
  - IndicConformer-HI 120M int8 ONNX (MIT) on 30 stratified FLEURS hi_in clips
    from `data/manifests/benchmark.jsonl`.
  - IndicConformer-Mai 120M int8 ONNX (MIT) on 30 stratified native Maithili clips
    from `data/manifests/maithili_benchmark.jsonl`.

Conditions (OpenSLR 28 real noises & real RIRs, zero synthetic white noise):
  - clean
  - 20 dB, 15 dB, 10 dB, 5 dB (OpenSLR 28 pointsource_noises)
  - reverb (OpenSLR 28 real_rirs_isotropic_noises *rir*.wav)

On Maithili, compares 3 post-processing configs on the EXACT SAME raw CTC output:
  (a) raw_exact — raw CTC output before clean_indic_ctc_text (scored via repo metrics)
  (b) clean_indic_ctc_text — NFC + doubled/bad matra collapse (production wrapper)
  (c) mai_diagnostic_norm — dmatra + panchama-varna->anusvara + Maithili clitic attachment

Writes `reports/stt_robustness_matrix.json`. Zero fabricated scores.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_stt.indic_onnx import TARGET_SR, clean_indic_ctc_text, get_indic_stt, resample_linear
from baatcheet_stt.long_audio import split_on_silence_windows
from baatcheet_stt.scoring.metrics import levenshtein_distance
from baatcheet_stt.scoring.normalizer import normalize_text

HI_MANIFEST = REPO_ROOT / "data" / "manifests" / "benchmark.jsonl"
MAI_MANIFEST = REPO_ROOT / "data" / "manifests" / "maithili_benchmark.jsonl"
NOISE_DIR = REPO_ROOT / "data" / "audio" / "augmentation" / "rirs_noises" / "RIRS_NOISES" / "pointsource_noises"
REAL_RIR_DIR = REPO_ROOT / "data" / "audio" / "augmentation" / "rirs_noises" / "RIRS_NOISES" / "real_rirs_isotropic_noises"
OUT_REPORT = REPO_ROOT / "reports" / "stt_robustness_matrix.json"

SEED = 20261231
N_CLIPS_PER_LANG = 30
CONDITIONS = ("clean", "20dB", "15dB", "10dB", "5dB", "reverb")

_DOUBLED_SAME_MATRA_RE = re.compile(r"([\u093e-\u094c\u0901\u0902\u0903\u094d])\1+")
_PANCHAMA_TO_ANUSVARA_RE = re.compile(r"[ङञणनम]\u094d(?=[क-ह])")
MAITHILI_CLITICS = frozenset({
    "मे", "के", "केँ", "सँ", "सभ", "सभक", "कऽ", "सनक", "वला", "पर", "लेल", "सहि", "धरि",
})


def _raw_unicode_clean(text: str) -> str:
    if not text:
        return ""
    kept: list[str] = []
    for ch in text:
        if ch.isspace():
            kept.append(" ")
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N"):
            kept.append(ch.lower() if "A" <= ch <= "Z" else ch)
    return " ".join("".join(kept).split())


def _mai_diag_norm(text: str) -> str:
    s = normalize_text(text)
    s = _DOUBLED_SAME_MATRA_RE.sub(r"\1", s)
    s = _PANCHAMA_TO_ANUSVARA_RE.sub("ं", s)
    toks = s.split()
    if not toks:
        return ""
    merged = [toks[0]]
    for t in toks[1:]:
        if t in MAITHILI_CLITICS:
            merged[-1] = merged[-1] + t
        else:
            merged.append(t)
    return " ".join(merged)


def _pair_rates(ref_norm: str, hyp_norm: str) -> tuple[int, int, int, int]:
    """Return (word_edits, ref_words, char_edits, ref_chars)."""
    rw = ref_norm.split()
    hw = hyp_norm.split()
    we = levenshtein_distance(rw, hw)
    ce = levenshtein_distance(list(ref_norm), list(hyp_norm))
    return we, len(rw), ce, len(ref_norm)


def _summarize_pairs(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    tot_we = tot_rw = tot_ce = tot_rc = 0
    macro_wers: list[float] = []
    macro_cers: list[float] = []
    for r, h in pairs:
        we, rw, ce, rc = _pair_rates(r, h)
        tot_we += we
        tot_rw += rw
        tot_ce += ce
        tot_rc += rc
        macro_wers.append((we / rw) if rw else (0.0 if not h.split() else 1.0))
        macro_cers.append((ce / rc) if rc else (0.0 if not h else 1.0))
    wer_macro = sum(macro_wers) / max(len(macro_wers), 1)
    cer_macro = sum(macro_cers) / max(len(macro_cers), 1)
    wer_micro = tot_we / max(tot_rw, 1)
    cer_micro = tot_ce / max(tot_rc, 1)
    return {
        "wer_macro": round(wer_macro, 4),
        "wer_micro": round(wer_micro, 4),
        "word_acc_macro_pct": round(max(0.0, (1.0 - wer_macro) * 100.0), 2),
        "word_acc_micro_pct": round(max(0.0, (1.0 - wer_micro) * 100.0), 2),
        "cer_macro": round(cer_macro, 4),
        "cer_micro": round(cer_micro, 4),
        "char_acc_macro_pct": round(max(0.0, (1.0 - cer_macro) * 100.0), 2),
        "char_acc_micro_pct": round(max(0.0, (1.0 - cer_micro) * 100.0), 2),
        "total_ref_words": tot_rw,
        "total_word_edits": tot_we,
        "total_ref_chars": tot_rc,
        "total_char_edits": tot_ce,
    }


def _load_stratified_hi(n: int) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in HI_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    hi = [r for r in rows if r.get("lang_mix") == "hi" and (REPO_ROOT / r["audio_filepath"]).is_file()]
    # Prefer realistic command/sentence lengths (<= 11.5s) sorted by duration for even stratification
    short_med = sorted([r for r in hi if float(r.get("duration") or 0) <= 11.5], key=lambda x: float(x["duration"]))
    pool = short_med if len(short_med) >= n else sorted(hi, key=lambda x: float(x.get("duration") or 0))
    idxs = np.linspace(0, len(pool) - 1, n, dtype=int)
    seen_speakers: set[str] = set()
    picked: list[dict[str, Any]] = []
    for i in idxs:
        r = pool[int(i)]
        spk = str(r.get("speaker") or r["id"])
        if spk not in seen_speakers:
            seen_speakers.add(spk)
            picked.append(r)
    # Top up if duplicate speaker skipped
    if len(picked) < n:
        used_ids = {r["id"] for r in picked}
        for r in pool:
            if len(picked) >= n:
                break
            if r["id"] not in used_ids:
                picked.append(r)
                used_ids.add(r["id"])
    return [
        {
            "id": r["id"],
            "path": REPO_ROOT / r["audio_filepath"],
            "ref": str(r["text"]).strip(),
            "duration_s": float(r["duration"]),
            "speaker": str(r.get("speaker") or "unknown"),
        }
        for r in picked[:n]
    ]


def _load_stratified_mai(n: int) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in MAI_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    valid = [r for r in rows if (REPO_ROOT / r["audio_filepath"]).is_file()]
    valid = sorted(valid, key=lambda x: float(x.get("duration_s") or 0))
    idxs = np.linspace(0, len(valid) - 1, min(n, len(valid)), dtype=int)
    return [
        {
            "id": valid[int(i)]["id"],
            "path": REPO_ROOT / valid[int(i)]["audio_filepath"],
            "ref": str(valid[int(i)]["ref"]).strip(),
            "duration_s": float(valid[int(i)]["duration_s"]),
            "speaker": "syspin_mai_female",
        }
        for i in idxs
    ]


def _load_noise_pool() -> list[Path]:
    wavs = sorted(NOISE_DIR.glob("*.wav")) if NOISE_DIR.is_dir() else []
    if not wavs:
        raise FileNotFoundError(f"No OpenSLR 28 noise wavs in {NOISE_DIR}")
    return wavs


def _load_rir_pool() -> list[Path]:
    if not REAL_RIR_DIR.is_dir():
        return []
    rirs = sorted(p for p in REAL_RIR_DIR.glob("*.wav") if "rir" in p.name.lower())
    return rirs


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)) + 1e-12)


def _mix_noise_snr(
    speech: np.ndarray,
    noise_wav: np.ndarray,
    snr_db: float,
    rng: random.Random,
) -> np.ndarray:
    n = speech.size
    if noise_wav.size == 0:
        return speech.copy()
    if noise_wav.size < n:
        reps = int(math.ceil(n / noise_wav.size))
        noise_wav = np.tile(noise_wav, reps)
    max_start = noise_wav.size - n
    st = rng.randint(0, max_start) if max_start > 0 else 0
    seg = noise_wav[st : st + n].astype(np.float32)
    s_rms = _rms(speech)
    n_rms = _rms(seg)
    target_n_rms = s_rms / (10.0 ** (snr_db / 20.0))
    mixed = speech + seg * (target_n_rms / n_rms)
    pk = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if pk > 0.99:
        mixed = mixed * (0.99 / pk)
    return mixed.astype(np.float32)


def _apply_rir(speech: np.ndarray, rir_wav: np.ndarray) -> np.ndarray:
    r = rir_wav.astype(np.float32)
    if r.size == 0:
        return speech.copy()
    # Peak-normalize RIR and trim from direct-path peak so latency doesn't shift drastically
    pk_idx = int(np.argmax(np.abs(r)))
    r = r[pk_idx:]
    r = r[: min(r.size, int(0.8 * TARGET_SR))]
    norm = float(np.sqrt(np.sum(np.square(r), dtype=np.float64)) + 1e-12)
    r = r / norm
    rev = fftconvolve(speech, r, mode="full")[: speech.size].astype(np.float32)
    # Match RMS to original clean speech
    rev = rev * (_rms(speech) / _rms(rev))
    pk = float(np.max(np.abs(rev))) if rev.size else 0.0
    if pk > 0.99:
        rev = rev * (0.99 / pk)
    return rev.astype(np.float32)


def _recognize_raw(stt_wrapper, audio_16k: np.ndarray) -> tuple[str, float]:
    """Run IndicConformer ONNX directly and return (RAW CTC text, infer_seconds)."""
    stt_wrapper._ensure_loaded()
    chunks = split_on_silence_windows(audio_16k, sample_rate=TARGET_SR, max_chunk_s=22.0)
    t0 = time.perf_counter()
    parts: list[str] = []
    for ch in chunks:
        raw_txt = str(stt_wrapper._model.recognize(ch.audio, sample_rate=TARGET_SR) or "").strip()
        if raw_txt:
            parts.append(raw_txt)
    dt = time.perf_counter() - t0
    return " ".join(parts), dt


def _eval_lang(
    lang_key: str,
    clips: list[dict[str, Any]],
    noise_paths: list[Path],
    rir_paths: list[Path],
    rng: random.Random,
) -> dict[str, Any]:
    stt = get_indic_stt(lang_key)
    if not stt.is_available():
        raise FileNotFoundError(f"STT model for {lang_key} not available at {stt.model_dir}")
    stt._ensure_loaded()

    active_conds = list(CONDITIONS)
    if not rir_paths and "reverb" in active_conds:
        active_conds.remove("reverb")

    # Preload clean waveforms & assign deterministic noise/RIR files per clip
    cached_wavs: dict[str, np.ndarray] = {}
    clip_noise_map: dict[str, tuple[str, np.ndarray]] = {}
    clip_rir_map: dict[str, tuple[str, np.ndarray]] = {}
    audio_cache: dict[Path, np.ndarray] = {}

    def _read_16k(p: Path) -> np.ndarray:
        if p not in audio_cache:
            y, sr = sf.read(str(p), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            audio_cache[p] = resample_linear(y, int(sr), TARGET_SR)
        return audio_cache[p]

    for c in clips:
        cached_wavs[c["id"]] = _read_16k(c["path"])
        np_choice = rng.choice(noise_paths)
        clip_noise_map[c["id"]] = (np_choice.name, _read_16k(np_choice))
        if rir_paths:
            rp_choice = rng.choice(rir_paths)
            clip_rir_map[c["id"]] = (rp_choice.name, _read_16k(rp_choice))

    results_by_cond: dict[str, Any] = {}
    for cond in active_conds:
        t_cond = time.perf_counter()
        tot_audio_s = 0.0
        tot_infer_s = 0.0
        pairs_raw_uni: list[tuple[str, str]] = []
        pairs_clean_ctc: list[tuple[str, str]] = []
        pairs_mai_diag: list[tuple[str, str]] = []
        per_clip: list[dict[str, Any]] = []

        for c in clips:
            clean_y = cached_wavs[c["id"]]
            aug_src = "none"
            if cond == "clean":
                y_in = clean_y
            elif cond == "reverb":
                aug_src, rir_y = clip_rir_map[c["id"]]
                y_in = _apply_rir(clean_y, rir_y)
            else:
                snr_val = float(cond.replace("dB", ""))
                aug_src, noise_y = clip_noise_map[c["id"]]
                # Different deterministic slice offset per SNR
                sub_rng = random.Random(hash((SEED, lang_key, c["id"], cond)) & 0xFFFFFFFF)
                y_in = _mix_noise_snr(clean_y, noise_y, snr_val, sub_rng)

            dur_s = y_in.size / float(TARGET_SR)
            raw_hyp, infer_s = _recognize_raw(stt, y_in)
            cleaned_hyp = clean_indic_ctc_text(raw_hyp)

            tot_audio_s += dur_s
            tot_infer_s += infer_s

            # (a) raw exact (no clean_indic_ctc_text, Unicode-only strip for apples-to-apples)
            ref_raw = _raw_unicode_clean(c["ref"])
            hyp_raw = _raw_unicode_clean(raw_hyp)
            pairs_raw_uni.append((ref_raw, hyp_raw))

            # (b) production clean_indic_ctc_text + repo normalizer (NFC + nukta fold)
            ref_nfc = normalize_text(c["ref"])
            hyp_nfc = normalize_text(cleaned_hyp)
            pairs_clean_ctc.append((ref_nfc, hyp_nfc))

            # (c) Maithili diagnostic normalizer (dmatra + panchama-varna + clitic spacing)
            we_b, rw_b, ce_b, rc_b = _pair_rates(ref_nfc, hyp_nfc)
            clip_wer_b = (we_b / rw_b) if rw_b else 0.0
            clip_cer_b = (ce_b / rc_b) if rc_b else 0.0

            rec_out: dict[str, Any] = {
                "id": c["id"],
                "aug_source": aug_src,
                "duration_s": round(dur_s, 2),
                "ref": c["ref"],
                "hyp_raw": raw_hyp,
                "hyp_clean_ctc": cleaned_hyp,
                "wer_clean_ctc": round(clip_wer_b, 4),
                "cer_clean_ctc": round(clip_cer_b, 4),
            }
            if lang_key == "mai":
                ref_diag = _mai_diag_norm(c["ref"])
                hyp_diag = _mai_diag_norm(cleaned_hyp)
                pairs_mai_diag.append((ref_diag, hyp_diag))
                we_c, rw_c, ce_c, rc_c = _pair_rates(ref_diag, hyp_diag)
                rec_out["wer_mai_diag"] = round((we_c / rw_c) if rw_c else 0.0, 4)
                rec_out["cer_mai_diag"] = round((ce_c / rc_c) if rc_c else 0.0, 4)

            per_clip.append(rec_out)

        rtf = round(tot_infer_s / max(tot_audio_s, 1e-6), 4)
        sample_failures = sorted(per_clip, key=lambda x: x["wer_clean_ctc"], reverse=True)[:3]

        cond_entry: dict[str, Any] = {
            "clips": len(clips),
            "total_audio_s": round(tot_audio_s, 2),
            "total_infer_s": round(tot_infer_s, 2),
            "wall_s": round(time.perf_counter() - t_cond, 2),
            "rtf": rtf,
            "clean_indic_ctc_text": _summarize_pairs(pairs_clean_ctc),
            "raw_exact_unicode": _summarize_pairs(pairs_raw_uni),
            "sample_failures": sample_failures,
        }
        if lang_key == "mai":
            cond_entry["mai_diagnostic_norm"] = _summarize_pairs(pairs_mai_diag)

        results_by_cond[cond] = cond_entry
        sm = cond_entry["clean_indic_ctc_text"]
        msg = (
            f"  [{lang_key.upper():3s}] {cond:6s} | "
            f"clean_ctc WER={sm['wer_macro']:.4f} ({sm['word_acc_macro_pct']:.2f}%) "
            f"CER={sm['cer_macro']:.4f} ({sm['char_acc_macro_pct']:.2f}%) | RTF={rtf:.4f}"
        )
        if lang_key == "mai":
            md = cond_entry["mai_diagnostic_norm"]
            rw = cond_entry["raw_exact_unicode"]
            msg += (
                f" || raw={rw['word_acc_macro_pct']:.2f}%/{rw['char_acc_macro_pct']:.2f}%"
                f" | diag={md['word_acc_macro_pct']:.2f}%/{md['char_acc_macro_pct']:.2f}%"
            )
        print(msg, flush=True)

    return {
        "model": stt._model_tag,
        "model_dir": str(stt.model_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        "license": "MIT",
        "clips_count": len(clips),
        "total_clean_audio_s": round(sum(c["duration_s"] for c in clips), 2),
        "unique_speakers": len({c["speaker"] for c in clips}),
        "clip_ids": [c["id"] for c in clips],
        "conditions": results_by_cond,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t0 = time.perf_counter()
    rng = random.Random(SEED)
    noise_paths = _load_noise_pool()
    rir_paths = _load_rir_pool()
    print(f"OpenSLR 28 pool: noises={len(noise_paths)} real_rirs={len(rir_paths)}", flush=True)

    hi_clips = _load_stratified_hi(N_CLIPS_PER_LANG)
    mai_clips = _load_stratified_mai(N_CLIPS_PER_LANG)
    print(
        f"Loaded clips: HI={len(hi_clips)} ({sum(c['duration_s'] for c in hi_clips):.1f}s) | "
        f"MAI={len(mai_clips)} ({sum(c['duration_s'] for c in mai_clips):.1f}s)",
        flush=True,
    )

    hi_res = _eval_lang("hi", hi_clips, noise_paths, rir_paths, rng)
    mai_res = _eval_lang("mai", mai_clips, noise_paths, rir_paths, rng)

    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "noise_source": "OpenSLR 28 pointsource_noises (Apache-2.0)",
        "reverb_source": "OpenSLR 28 real_rirs_isotropic_noises *rir*.wav (Apache-2.0)",
        "noise_pool_size": len(noise_paths),
        "rir_pool_size": len(rir_paths),
        "conditions": list(CONDITIONS) if rir_paths else [c for c in CONDITIONS if c != "reverb"],
        "maithili_postproc_configs": {
            "raw_exact_unicode": "Raw ONNX CTC output before clean_indic_ctc_text, punctuation stripped only (no NFC/nukta fold).",
            "clean_indic_ctc_text": "Production clean_indic_ctc_text (NFC + doubled/bad Devanagari matra collapse) + repo normalize_text (NFC + nukta fold).",
            "mai_diagnostic_norm": "Diagnostic only (never hides raw error): normalize_text + collapsed doubled matras + panchama-varna halant->anusvara + Maithili clitic attachment.",
        },
        "languages": {
            "hi": hi_res,
            "mai": mai_res,
        },
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE STT ROBUSTNESS MATRIX -> {OUT_REPORT} (wall={report['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
