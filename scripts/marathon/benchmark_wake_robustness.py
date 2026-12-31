"""Wake Word ('Hey Mitter') Noise Robustness & Full ROC Curve Stress Benchmark.

Evaluates private `models/wake/hey_mitter_v2.onnx` (0.21 MB) using the exact
production runtime wrapper `baatcheet_wake.onnx_detector.HeyMitterWakeDetector`
on a held-out sample from the EXACT 20% validation split (`seed=2026123109`,
zero overlap with training!).

Sample: 120 held-out positives + 120 held-out hard negatives (prioritizing
`hard_negative_synth` + `real_speech_neg`).
Conditions: clean (as_stored), 15 dB, 10 dB, 5 dB, 0 dB (OpenSLR 28 real noise).
Outputs full ROC threshold table (0.30..0.95 step 0.05) + AUC-ROC + separate
pure-unaugmented clean subset metrics into `reports/wake_roc_stress.json`.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_stt.indic_onnx import resample_linear
from baatcheet_wake.onnx_detector import DEFAULT_WAKE_ONNX, HeyMitterWakeDetector, SR

POS_MANIFEST = REPO_ROOT / "data" / "manifests" / "wake_hey_mitter_positives.jsonl"
NEG_MANIFEST = REPO_ROOT / "data" / "manifests" / "wake_hey_mitter_negatives.jsonl"
NOISE_DIR = REPO_ROOT / "data" / "audio" / "augmentation" / "rirs_noises" / "RIRS_NOISES" / "pointsource_noises"
OUT_REPORT = REPO_ROOT / "reports" / "wake_roc_stress.json"

SPLIT_SEED = 2026123109  # Exact seed from train_wake_v2_temporal.py for leak-free held-out val split
STRESS_SEED = 20261231
N_POS = 120
N_NEG = 120
CONDITIONS = ("clean", "15dB", "10dB", "5dB", "0dB")
THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30..0.95


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)) + 1e-12)


def _mix_noise_snr(speech: np.ndarray, noise_wav: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    n = speech.size
    if noise_wav.size == 0 or n == 0:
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


def _compute_metrics(y_true: np.ndarray, scores: np.ndarray, thr: float) -> dict[str, Any]:
    pred = scores >= thr
    tp = int(np.sum(pred & (y_true == 1)))
    fp = int(np.sum(pred & (y_true == 0)))
    fn = int(np.sum((~pred) & (y_true == 1)))
    tn = int(np.sum((~pred) & (y_true == 0)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(len(y_true), 1)
    return {
        "threshold": thr,
        "precision_pct": round(prec * 100.0, 2),
        "recall_pct": round(rec * 100.0, 2),
        "fpr_pct": round(fpr * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
        "accuracy_pct": round(acc * 100.0, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _auc_roc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based trapezoidal ROC-AUC without external sklearn dependency."""
    pos_scores = scores[y_true == 1]
    neg_scores = scores[y_true == 0]
    if pos_scores.size == 0 or neg_scores.size == 0:
        return 0.0
    # Vectorized Mann-Whitney U statistic
    diff = pos_scores[:, None] - neg_scores[None, :]
    wins = float(np.sum(diff > 0))
    ties = float(np.sum(diff == 0))
    return round((wins + 0.5 * ties) / float(pos_scores.size * neg_scores.size), 5)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t0 = time.perf_counter()
    det = HeyMitterWakeDetector(DEFAULT_WAKE_ONNX)
    if not det.is_available():
        print(f"ERROR: Wake ONNX missing at {DEFAULT_WAKE_ONNX}", flush=True)
        return 1

    pos_rows = [json.loads(l) for l in POS_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    neg_rows = [json.loads(l) for l in NEG_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    pos_exist = [r for r in pos_rows if (REPO_ROOT / str(r["path"]).replace("\\", "/")).is_file()]
    neg_exist = [r for r in neg_rows if (REPO_ROOT / str(r["path"]).replace("\\", "/")).is_file()]

    # Exact held-out 20% val split from train_wake_v2_temporal.py
    split_rng = random.Random(SPLIT_SEED)
    p_idx = list(range(len(pos_exist))); split_rng.shuffle(p_idx)
    n_idx = list(range(len(neg_exist))); split_rng.shuffle(n_idx)
    ps = int(0.8 * len(p_idx))
    ns = int(0.8 * len(n_idx))
    val_pos = [pos_exist[i] for i in p_idx[ps:]]
    val_neg = [neg_exist[i] for i in n_idx[ns:]]

    stress_rng = random.Random(STRESS_SEED)
    # Sample 120 held-out positives uniformly
    pos_sample = list(val_pos)
    stress_rng.shuffle(pos_sample)
    pos_sample = pos_sample[: min(N_POS, len(pos_sample))]

    # Sample 120 held-out HARD negatives (prioritize hard_negative_synth + real_speech_neg)
    hard_neg = [r for r in val_neg if r.get("source") in ("hard_negative_synth", "real_speech_neg")]
    other_neg = [r for r in val_neg if r.get("source") not in ("hard_negative_synth", "real_speech_neg")]
    stress_rng.shuffle(hard_neg)
    stress_rng.shuffle(other_neg)
    neg_sample = (hard_neg + other_neg)[: min(N_NEG, len(val_neg))]

    print(
        f"Held-out val pool: pos={len(val_pos)} neg={len(val_neg)} | "
        f"Sampled: pos={len(pos_sample)} neg={len(neg_sample)} "
        f"(neg sources={dict(Counter(r.get('source') for r in neg_sample))})",
        flush=True,
    )

    noise_paths = sorted(NOISE_DIR.glob("*.wav")) if NOISE_DIR.is_dir() else []
    if not noise_paths:
        raise FileNotFoundError(f"No OpenSLR 28 noises in {NOISE_DIR}")

    # Preload sample wavs and one deterministic noise file per clip
    wav_cache: dict[str, np.ndarray] = {}
    noise_cache: dict[Path, np.ndarray] = {}
    all_items = [(1, r) for r in pos_sample] + [(0, r) for r in neg_sample]

    def _read_16k(p: Path) -> np.ndarray:
        y, sr = sf.read(str(p), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        return resample_linear(y, int(sr), SR)

    clip_noise: dict[str, np.ndarray] = {}
    for _, r in all_items:
        rel = str(r["path"]).replace("\\", "/")
        wav_cache[rel] = _read_16k(REPO_ROOT / rel)
        np_p = stress_rng.choice(noise_paths)
        if np_p not in noise_cache:
            noise_cache[np_p] = _read_16k(np_p)
        clip_noise[rel] = noise_cache[np_p]

    y_true = np.array([lbl for lbl, _ in all_items], dtype=np.int32)
    is_pure_clean = np.array([str(r.get("aug") or "") == "clean" for _, r in all_items], dtype=bool)
    cond_results: dict[str, Any] = {}

    for cond in CONDITIONS:
        t_c = time.perf_counter()
        scores = np.zeros(len(all_items), dtype=np.float32)
        infer_ms_list: list[float] = []

        for idx, (lbl, r) in enumerate(all_items):
            rel = str(r["path"]).replace("\\", "/")
            w = wav_cache[rel]
            if cond == "clean":
                w_in = w
            else:
                snr_val = float(cond.replace("dB", ""))
                sub_rng = random.Random(hash((STRESS_SEED, rel, cond)) & 0xFFFFFFFF)
                w_in = _mix_noise_snr(w, clip_noise[rel], snr_val, sub_rng)
            res = det.score_waveform(w_in, sample_rate=SR, tts_speaking=False)
            scores[idx] = float(res["probability"])
            infer_ms_list.append(float(res["infer_ms"]))

        roc_table = [_compute_metrics(y_true, scores, thr) for thr in THRESHOLDS]
        auc = _auc_roc(y_true, scores)
        best_f1 = max(roc_table, key=lambda x: (x["f1_pct"], -x["fpr_pct"]))
        m050 = next(x for x in roc_table if x["threshold"] == 0.50)
        m075 = next(x for x in roc_table if x["threshold"] == 0.75)
        m080 = next(x for x in roc_table if x["threshold"] == 0.80)
        m090 = next(x for x in roc_table if x["threshold"] == 0.90)

        entry: dict[str, Any] = {
            "clips": len(all_items),
            "positives": int(np.sum(y_true == 1)),
            "negatives": int(np.sum(y_true == 0)),
            "auc_roc": auc,
            "avg_infer_ms_per_clip": round(sum(infer_ms_list) / max(len(infer_ms_list), 1), 3),
            "wall_s": round(time.perf_counter() - t_c, 2),
            "at_0_50": m050,
            "at_0_75": m075,
            "at_0_80": m080,
            "at_0_90": m090,
            "best_f1": best_f1,
            "roc_table": roc_table,
        }
        cond_results[cond] = entry
        print(
            f"  [WAKE] {cond:6s} | AUC={auc:.4f} | "
            f"@0.50: P={m050['precision_pct']:.1f}% R={m050['recall_pct']:.1f}% FPR={m050['fpr_pct']:.1f}% F1={m050['f1_pct']:.1f}% | "
            f"BestF1@{best_f1['threshold']:.2f}={best_f1['f1_pct']:.1f}% (FPR={best_f1['fpr_pct']:.1f}%)",
            flush=True,
        )

    # Also score the strictly un-augmented (`aug == 'clean'`) subset of the entire held-out val split
    pure_clean_items = [(1, r) for r in val_pos if str(r.get("aug") or "") == "clean"] + [
        (0, r) for r in val_neg if str(r.get("aug") or "") == "clean"
    ]
    pure_clean_summary: dict[str, Any] = {}
    if pure_clean_items:
        pc_y = np.array([lbl for lbl, _ in pure_clean_items], dtype=np.int32)
        pc_scores = np.array([
            float(det.score_waveform(_read_16k(REPO_ROOT / str(r["path"]).replace("\\", "/")), sample_rate=SR)["probability"])
            for _, r in pure_clean_items
        ], dtype=np.float32)
        pure_clean_summary = {
            "positives": int(np.sum(pc_y == 1)),
            "negatives": int(np.sum(pc_y == 0)),
            "auc_roc": _auc_roc(pc_y, pc_scores),
            "at_0_50": _compute_metrics(pc_y, pc_scores, 0.50),
            "at_0_80": _compute_metrics(pc_y, pc_scores, 0.80),
            "at_0_90": _compute_metrics(pc_y, pc_scores, 0.90),
        }

    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "baatcheet_wake_hey_mitter_v2",
        "onnx_path": "models/wake/hey_mitter_v2.onnx",
        "onnx_size_mb": round(DEFAULT_WAKE_ONNX.stat().st_size / (1024 * 1024), 4),
        "detector_wrapper": "baatcheet_wake.onnx_detector.HeyMitterWakeDetector",
        "split_seed_matched": SPLIT_SEED,
        "stress_seed": STRESS_SEED,
        "noise_source": "OpenSLR 28 pointsource_noises (Apache-2.0)",
        "sample_composition": {
            "positives": len(pos_sample),
            "negatives": len(neg_sample),
            "positive_sources": dict(Counter(r.get("source") for r in pos_sample)),
            "negative_sources": dict(Counter(r.get("source") for r in neg_sample)),
            "positive_stored_augs": dict(Counter(r.get("aug") for r in pos_sample)),
            "negative_stored_augs": dict(Counter(r.get("aug") for r in neg_sample)),
        },
        "caveat": (
            "Held-out val split (`seed=2026123109`, zero overlap with training) includes pre-augmented "
            "OpenSLR 28 clips (6-22 dB). Therefore `clean` represents the held-out val set as stored, and "
            "15/10/5/0 dB conditions inject fresh OpenSLR 28 noise relative to stored waveform RMS "
            "(conservative double-noise worst-case stress test). Synthetic TTS positives; real human-mic "
            "24h field FAR remains NOT_YET_MEASURED on device."
        ),
        "pure_unaugmented_val_clean_subset": pure_clean_summary,
        "conditions": cond_results,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE WAKE ROC STRESS -> {OUT_REPORT} (wall={report['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
