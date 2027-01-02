"""Multi-Language STT -> TTS & Long-Call Ranking Arena API (100% honest, local CPU).

Supports:
  1. Upload ANY audio (WAV/MP3/M4A/WEBM/OGG) OR select any of the 10 real CC-BY-4.0
     long phone calls (`3 Hindi + 3 English + 2 Hinglish + 2 Other`).
  2. Automatic dual-channel stereo detection (`|corr| < 0.25`) -> Speaker A (L) & Speaker B (R)
     split with anti-aliased `fltp` 16 kHz resampling & peak-safe 0.90 normalization (prevents
     the 3× word-drop bug we proved on real phone calls!).
  3. Proper 28s chunking for OpenAI Whisper-Small so long calls never truncate at 30s,
     plus loop/repetition guard (`max_new_tokens=128, no_repeat_ngram_size=3` + post-loop detector).
  4. Persistent ranking ledger (`data/long_arena_runs.json`) computing per-call `#1..#4` ranks
     AND overall per-language rankings (speed per minute, RT×, words, exact ref % or agreement %).
"""

from __future__ import annotations

import base64
import io
import json
import re
import tempfile
import threading
import time
import unicodedata
import wave
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from baatcheet_stt.indic_onnx import get_indic_stt
from baatcheet_stt.tinyasr_engine import get_tinyasr_stt

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "reports" / "arena_10_manifest.json"
LONG_MANIFEST_PATH = REPO_ROOT / "reports" / "long_10_multilang_manifest.json"
LONG_RUNS_FILE = REPO_ROOT / "data" / "long_arena_runs.json"
VOTES_FILE = REPO_ROOT / "data" / "arena_votes.jsonl"
ALLOWED_ARENA_AUDIO_ROOTS = (
    (REPO_ROOT / "data" / "audio" / "processed").resolve(),
    (REPO_ROOT / "data" / "audio" / "arena_10").resolve(),
    (REPO_ROOT / "data" / "audio" / "ccby_conversations_10").resolve(),
    (REPO_ROOT / "data" / "audio" / "long_10_multilang").resolve(),
)

_WHISPER_LOCK = threading.Lock()
_WHISPER_BUNDLE: tuple[Any, Any] | None = None
_WHISPER_LOAD_ERR: str | None = None
_LONG_RUNS_LOCK = threading.Lock()
_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097f]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")


def normalize_for_eval(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or "")).lower()
    s = s.replace("।", " ").replace("॥", " ")
    s = _PUNCT_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def compute_accuracy(ref: str, hyp: str) -> dict[str, float | None]:
    r_norm = normalize_for_eval(ref)
    if not r_norm:
        return {"word_acc_pct": None, "char_acc_pct": None, "wer_pct": None, "cer_pct": None}
    h_norm = normalize_for_eval(hyp)
    r_words = r_norm.split()
    h_words = h_norm.split()
    wer = _levenshtein(r_words, h_words) / max(1, len(r_words))
    cer = _levenshtein(r_norm, h_norm) / max(1, len(r_norm))
    return {
        "word_acc_pct": round(max(0.0, (1.0 - wer) * 100.0), 2),
        "char_acc_pct": round(max(0.0, (1.0 - cer) * 100.0), 2),
        "wer_pct": round(wer * 100.0, 2),
        "cer_pct": round(cer * 100.0, 2),
    }


def detect_loop(text: str) -> bool:
    """Detect degenerate Whisper/CTC repetition loops like 'अपने अपने अपने...'."""
    words = normalize_for_eval(text).split()
    if len(words) >= 10:
        top_w, top_c = Counter(words).most_common(1)[0]
        if top_c / len(words) >= 0.45:
            return True
    # Character repeat (e.g. 'ँँँँँँँ')
    if re.search(r"(.)\1{9,}", str(text or "")):
        return True
    return False


def _float_to_pcm16_wav_bytes(x: np.ndarray, sr: int = 16000) -> bytes:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    pk = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if pk > 0.0:
        # Peak-safe normalization so quiet phone channels aren't silenced by VAD/decoder
        target_pk = 0.90 if pk > 0.99 or pk < 0.35 else pk
        arr = arr * (target_pk / pk)
    pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def decode_audio_channels_16k(
    raw_bytes: bytes,
    suffix: str = ".wav",
    *,
    max_seconds: float | None = None,
) -> dict[str, Any]:
    """Decode any audio (WAV/MP3/M4A/WEBM/OGG) to 16 kHz float32, preserving stereo if dual-speaker."""
    import av

    with tempfile.NamedTemporaryFile(suffix=suffix or ".audio", delete=False) as tf:
        tf.write(raw_bytes)
        tmp_in = Path(tf.name)
    try:
        with av.open(str(tmp_in)) as container:
            if not container.streams.audio:
                raise ValueError("No audio stream found in file")
            stream = container.streams.audio[0]
            orig_ch = int(stream.cctx.channels or 1)
            full_dur_s = float(container.duration / av.time_base) if container.duration else 0.0
            layout = "stereo" if orig_ch >= 2 else "mono"
            resampler = av.AudioResampler(format="fltp", layout=layout, rate=16000)
            max_samples = int(16000 * max_seconds) if (max_seconds and max_seconds > 0) else None
            ls: list[np.ndarray] = []
            rs: list[np.ndarray] = []
            got = 0
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray()  # (ch, N)
                    ls.append(arr[0])
                    if arr.shape[0] > 1:
                        rs.append(arr[1])
                    got += arr.shape[1]
                    if max_samples and got >= max_samples:
                        break
                if max_samples and got >= max_samples:
                    break
        if not ls:
            raise ValueError("Decoded 0 audio samples")
        l = np.concatenate(ls).astype(np.float32)
        if max_samples:
            l = l[:max_samples]
        is_dual_stereo = False
        corr = 1.0
        r = None
        if rs:
            r = np.concatenate(rs).astype(np.float32)
            if max_samples:
                r = r[:max_samples]
            l_rms = float(np.sqrt(np.mean(l ** 2)))
            r_rms = float(np.sqrt(np.mean(r ** 2)))
            if l_rms > 1e-4 and r_rms > 1e-4:
                corr = float(np.corrcoef(l[: min(len(l), 16000 * 60)], r[: min(len(r), 16000 * 60)])[0, 1])
                if not np.isfinite(corr):
                    corr = 0.0
                # Uncorrelated L & R -> real 2-speaker stereo phone call!
                is_dual_stereo = abs(corr) < 0.25
        dur_used_s = round(len(l) / 16000.0, 2)
        if not full_dur_s:
            full_dur_s = dur_used_s
        channels = [("Spk A (L)", l), ("Spk B (R)", r)] if (is_dual_stereo and r is not None) else [("Mono", (l + r) * 0.5 if r is not None else l)]
        return {
            "orig_channels": orig_ch,
            "is_dual_stereo": is_dual_stereo,
            "lr_corr": round(corr, 3),
            "full_duration_s": round(full_dur_s, 2),
            "used_duration_s": dur_used_s,
            "channels": channels,
        }
    finally:
        tmp_in.unlink(missing_ok=True)


def to_mono_16k_wav_bytes(raw_bytes: bytes, suffix: str = ".wav") -> tuple[bytes, float]:
    dec = decode_audio_channels_16k(raw_bytes, suffix=suffix)
    if dec["is_dual_stereo"]:
        # Still keep mono helper simple for single-channel callers
        _, a = dec["channels"][0]
        _, b = dec["channels"][1]
        x = 0.5 * (a + b)
    else:
        _, x = dec["channels"][0]
    return _float_to_pcm16_wav_bytes(x, 16000), dec["used_duration_s"]


def wav_bytes_to_float32(wav_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        sw = wf.getsampwidth()
        nch = wf.getnchannels()
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr


def _load_whisper_small() -> tuple[Any, Any] | None:
    global _WHISPER_BUNDLE, _WHISPER_LOAD_ERR
    if _WHISPER_BUNDLE is not None:
        return _WHISPER_BUNDLE
    if _WHISPER_LOAD_ERR is not None:
        return None
    with _WHISPER_LOCK:
        if _WHISPER_BUNDLE is not None:
            return _WHISPER_BUNDLE
        if _WHISPER_LOAD_ERR is not None:
            return None
        try:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            proc = AutoProcessor.from_pretrained("openai/whisper-small", local_files_only=True)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                "openai/whisper-small",
                local_files_only=True,
                torch_dtype=torch.float32,
            )
            model.eval()
            _WHISPER_BUNDLE = (proc, model)
            return _WHISPER_BUNDLE
        except Exception as exc:
            _WHISPER_LOAD_ERR = str(exc)
            return None


def _run_whisper_chunked(audio_f32: np.ndarray, lang_hint: str, *, chunk_s: float = 28.0) -> tuple[str, str]:
    bundle = _load_whisper_small()
    if bundle is None:
        raise RuntimeError(_WHISPER_LOAD_ERR or "Whisper-Small not cached locally")
    import torch

    proc, model = bundle
    lh = (lang_hint or "auto").strip().lower()
    lang_map = {"hi": "hi", "hindi": "hi", "hinglish": "hi", "hi-en": "hi", "en": "en", "english": "en", "en-in": "en", "it": "it", "ru": "ru"}
    gen_kwargs: dict[str, Any] = {
        "task": "transcribe",
        "max_new_tokens": 128,
        "no_repeat_ngram_size": 3,
    }
    if lh in lang_map:
        gen_kwargs["language"] = lang_map[lh]

    sr = 16000
    step = int(sr * chunk_s)
    texts: list[str] = []
    # Skip nearly-silent chunks (RMS < 0.004) to avoid Whisper hallucination loops & save time!
    for start in range(0, len(audio_f32), step):
        seg = audio_f32[start : start + step]
        if len(seg) < sr // 2:
            continue
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms < 0.004:
            continue
        inputs = proc(seg, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            pred_ids = model.generate(inputs.input_features, **gen_kwargs)
        t = (proc.batch_decode(pred_ids, skip_special_tokens=True)[0] or "").strip()
        if t and not detect_loop(t):
            texts.append(t)
        elif t:
            texts.append(f"[loop-skipped: {t[:32]}…]")
    return " ".join(texts).strip(), gen_kwargs.get("language", "auto")


def _compute_consensus_agreement(results: list[dict[str, Any]]) -> None:
    """When no ground-truth reference exists, compute honest pairwise token overlap % across non-empty, non-loop outputs."""
    valid = [r for r in results if r.get("available") and (r.get("text") or "").strip() and not r.get("is_loop")]
    token_sets = {r["id"]: set(normalize_for_eval(r["text"]).split()) for r in valid}
    for r in results:
        if r["id"] not in token_sets or len(valid) < 2:
            r["agreement_pct"] = None
            continue
        mine = token_sets[r["id"]]
        if not mine:
            r["agreement_pct"] = 0.0
            continue
        others = [token_sets[o["id"]] for o in valid if o["id"] != r["id"] and token_sets[o["id"]]]
        if not others:
            r["agreement_pct"] = None
            continue
        scores = []
        for ot in others:
            inter = len(mine & ot)
            union = len(mine | ot)
            scores.append((inter / union) * 100.0 if union else 0.0)
        r["agreement_pct"] = round(sum(scores) / len(scores), 1)


def _rank_models(results: list[dict[str, Any]], *, has_ref: bool) -> tuple[str | None, str]:
    """Assign 1..N rank to every model cleanly & deterministically."""
    if has_ref:
        key_fn = lambda r: (
            1 if (r.get("available") and (r.get("text") or "").strip() and not r.get("is_loop")) else 0,
            r["word_acc_pct"] if r.get("word_acc_pct") is not None else -1.0,
            r["char_acc_pct"] if r.get("char_acc_pct") is not None else -1.0,
            -float(r.get("latency_ms") or 1e9),
        )
        basis = "exact_word_acc"
    else:
        key_fn = lambda r: (
            1 if (r.get("available") and (r.get("text") or "").strip() and not r.get("is_loop")) else 0,
            1 if (r.get("words") or 0) >= 5 else 0,
            r["agreement_pct"] if r.get("agreement_pct") is not None else -1.0,
            float(r.get("words") or 0),
            -float(r.get("latency_ms") or 1e9),
        )
        basis = "no_ref_agreement_and_coverage"
    ranked = sorted(results, key=key_fn, reverse=True)
    for idx, r in enumerate(ranked, start=1):
        r["rank"] = idx
        r["is_winner"] = idx == 1 and bool(r.get("available") and (r.get("text") or "").strip())
    winner_id = ranked[0]["id"] if ranked and ranked[0].get("is_winner") else None
    return winner_id, basis


def _run_model_on_channels(
    model_id: str,
    channels: list[tuple[str, np.ndarray]],
    lang_hint: str,
    *,
    is_dual_stereo: bool,
) -> dict[str, Any]:
    tiny = get_tinyasr_stt()
    meta_map = {
        "tinyasr_hi": ("Telegram TinyASR INT4 (HI/Hinglish)", "Apache-2.0", 30.4),
        "tinyasr_en": ("Telegram TinyASR INT4 (EN/ES/IT/PT)", "Apache-2.0", 30.7),
        "indicconformer_hi": ("AI4Bharat IndicConformer-HI (120M int8)", "MIT", 131.3),
        "whisper_small": ("OpenAI Whisper-Small (244M, chunked)", "MIT", 922.2),
    }
    name, lic, size_mb = meta_map[model_id]
    t0 = time.perf_counter()
    parts: list[str] = []
    lang_used = lang_hint
    try:
        for ch_label, arr in channels:
            if model_id in ("tinyasr_hi", "tinyasr_en"):
                lang_c = "hi" if model_id == "tinyasr_hi" else "en"
                if not tiny.is_available(lang_c):
                    raise RuntimeError(f"TinyASR ({lang_c}) pack missing")
                wav_b = _float_to_pcm16_wav_bytes(arr, 16000)
                r = tiny.transcribe_bytes(wav_b, lang=lang_c)
                txt = (r.get("text") or "").strip()
                lang_used = lang_c
            elif model_id == "indicconformer_hi":
                ic = get_indic_stt("hi")
                wav_b = _float_to_pcm16_wav_bytes(arr, 16000)
                r = ic.transcribe_bytes(wav_b, max_chunk_s=20.0)
                txt = str(r.get("text") or "").strip()
                lang_used = "hi"
            else:
                txt, lang_used = _run_whisper_chunked(arr, lang_hint=lang_hint, chunk_s=28.0)
            if txt:
                parts.append(f"[{ch_label}] {txt}" if is_dual_stereo else txt)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        full_text = "\n".join(parts).strip() if is_dual_stereo else " ".join(parts).strip()
        return {
            "id": model_id,
            "name": name,
            "license": lic,
            "size_mb": size_mb,
            "available": True,
            "text": full_text,
            "latency_ms": dt_ms,
            "latency_s": round(dt_ms / 1000.0, 2),
            "lang_used": lang_used,
            "is_loop": detect_loop(full_text),
        }
    except Exception as exc:
        return {
            "id": model_id,
            "name": name,
            "license": lic,
            "size_mb": size_mb,
            "available": False,
            "error": str(exc),
            "text": "",
            "latency_ms": 0,
            "latency_s": 0,
            "is_loop": False,
        }


def run_all_stt(
    audio_bytes: bytes,
    *,
    filename: str = "clip.wav",
    lang_hint: str = "auto",
    ref_text: str = "",
    max_seconds: float | None = None,
    include_whisper: bool = True,
    models: list[str] | None = None,
    clip_id: str | None = None,
    clip_label: str | None = None,
    category: str | None = None,
    save_run: bool = False,
) -> dict[str, Any]:
    """Run all selected local STT models on the exact same audio (auto-splitting dual-channel stereo)."""
    ext = Path(filename).suffix.lower() or ".wav"
    dec = decode_audio_channels_16k(audio_bytes, suffix=ext, max_seconds=max_seconds)
    channels = dec["channels"]
    dur_s = dec["used_duration_s"]
    is_dual = dec["is_dual_stereo"]

    model_ids = models or (
        ["tinyasr_hi", "tinyasr_en", "indicconformer_hi", "whisper_small"]
        if include_whisper
        else ["tinyasr_hi", "tinyasr_en", "indicconformer_hi"]
    )
    results = [_run_model_on_channels(mid, channels, lang_hint, is_dual_stereo=is_dual) for mid in model_ids]

    has_ref = bool(normalize_for_eval(ref_text))
    for item in results:
        acc = compute_accuracy(ref_text, item.get("text") or "")
        item.update(acc)
        lat_s = float(item.get("latency_s") or (item.get("latency_ms", 0.0) / 1000.0))
        item["rtf"] = round(lat_s / max(dur_s, 0.1), 4)
        item["realtime_x"] = round(dur_s / max(lat_s, 0.01), 1) if lat_s > 0 else None
        item["sec_per_min_audio"] = round((lat_s / max(dur_s, 0.1)) * 60.0, 2)
        item["en_tokens"] = len(_LATIN_WORD_RE.findall(item.get("text") or ""))
        item["words"] = len((item.get("text") or "").split())

    _compute_consensus_agreement(results)
    winner_id, winner_basis = _rank_models(results, has_ref=has_ref)

    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "clip_id": clip_id or filename,
        "clip_label": clip_label or filename,
        "category": category or (lang_hint if lang_hint != "auto" else "custom"),
        "full_duration_s": dec["full_duration_s"],
        "duration_s": dur_s,
        "duration_min": round(dur_s / 60.0, 2),
        "orig_channels": dec["orig_channels"],
        "is_dual_stereo": is_dual,
        "lr_corr": dec["lr_corr"],
        "lang_hint": lang_hint,
        "has_ref": has_ref,
        "ref_text": ref_text,
        "winner_id": winner_id,
        "winner_basis": winner_basis,
        "results": sorted(results, key=lambda r: r["rank"]),
    }
    if save_run:
        record_long_run(payload)
    return payload


def _load_long_runs() -> list[dict[str, Any]]:
    if not LONG_RUNS_FILE.is_file():
        return []
    try:
        return json.loads(LONG_RUNS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def record_long_run(run_payload: dict[str, Any]) -> None:
    """Persist each tested long audio (replacing prior entry for same clip_id + duration window)."""
    with _LONG_RUNS_LOCK:
        LONG_RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
        runs = _load_long_runs()
        slim = {
            **run_payload,
            "results": [
                {
                    **{k: v for k, v in r.items() if k != "text"},
                    "text_preview": str(r.get("text") or "")[:360],
                    "text_full_len": len(str(r.get("text") or "")),
                }
                for r in run_payload.get("results", [])
            ],
        }
        key = (slim.get("clip_id"), round(float(slim.get("duration_s") or 0), 0))
        runs = [x for x in runs if (x.get("clip_id"), round(float(x.get("duration_s") or 0), 0)) != key]
        runs.append(slim)
        LONG_RUNS_FILE.write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")


def clear_long_runs() -> None:
    with _LONG_RUNS_LOCK:
        if LONG_RUNS_FILE.exists():
            LONG_RUNS_FILE.unlink()


def get_long_rankings() -> dict[str, Any]:
    """Compute overall per-language #1..#4 leaderboard across all saved long-audio runs."""
    runs = _load_long_runs()
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_cat.setdefault(run.get("category") or "custom", []).append(run)

    leaderboard: dict[str, Any] = {}
    for cat, cat_runs in by_cat.items():
        stats: dict[str, dict[str, Any]] = {}
        total_min = sum(float(r.get("duration_s") or 0) for r in cat_runs) / 60.0
        for run in cat_runs:
            for m in run.get("results") or []:
                mid = m["id"]
                st = stats.setdefault(
                    mid,
                    {
                        "id": mid,
                        "name": m.get("name", mid),
                        "runs": 0,
                        "wins": 0,
                        "ranks": [],
                        "sec_per_min": [],
                        "rt_x": [],
                        "words": [],
                        "acc": [],
                        "agree": [],
                        "loops": 0,
                        "total_latency_s": 0.0,
                    },
                )
                if not m.get("available"):
                    continue
                st["runs"] += 1
                if m.get("is_winner"):
                    st["wins"] += 1
                st["ranks"].append(int(m.get("rank") or 4))
                st["sec_per_min"].append(float(m.get("sec_per_min_audio") or 0))
                if m.get("realtime_x") is not None:
                    st["rt_x"].append(float(m["realtime_x"]))
                st["words"].append(int(m.get("words") or 0))
                if m.get("word_acc_pct") is not None:
                    st["acc"].append(float(m["word_acc_pct"]))
                if m.get("agreement_pct") is not None:
                    st["agree"].append(float(m["agreement_pct"]))
                if m.get("is_loop"):
                    st["loops"] += 1
                st["total_latency_s"] += float(m.get("latency_s") or 0)

        rows = []
        for st in stats.values():
            if st["runs"] == 0:
                continue
            rows.append(
                {
                    "id": st["id"],
                    "name": st["name"],
                    "runs": st["runs"],
                    "wins": st["wins"],
                    "avg_rank": round(sum(st["ranks"]) / len(st["ranks"]), 2),
                    "avg_sec_per_min": round(sum(st["sec_per_min"]) / len(st["sec_per_min"]), 2),
                    "avg_rt_x": round(sum(st["rt_x"]) / len(st["rt_x"]), 1) if st["rt_x"] else None,
                    "avg_words": round(sum(st["words"]) / len(st["words"]), 1),
                    "avg_word_acc_pct": round(sum(st["acc"]) / len(st["acc"]), 1) if st["acc"] else None,
                    "avg_agreement_pct": round(sum(st["agree"]) / len(st["agree"]), 1) if st["agree"] else None,
                    "loops": st["loops"],
                    "total_latency_s": round(st["total_latency_s"], 1),
                }
            )
        rows.sort(key=lambda x: (x["avg_rank"], -x["wins"], x["avg_sec_per_min"]))
        for i, row in enumerate(rows, start=1):
            row["overall_rank"] = i
        leaderboard[cat] = {
            "calls_tested": len(cat_runs),
            "total_audio_min": round(total_min, 2),
            "models": rows,
        }
    return {"total_runs": len(runs), "leaderboard": leaderboard, "runs": list(reversed(runs))}


def list_arena_clips() -> dict[str, Any]:
    if LONG_MANIFEST_PATH.is_file():
        return json.loads(LONG_MANIFEST_PATH.read_text(encoding="utf-8"))
    if MANIFEST_PATH.is_file():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"schema": "baatcheet.long_10_multilang.v1", "counts": {"total": 0}, "clips": []}


def resolve_arena_clip(clip_id: str) -> dict[str, Any] | None:
    for p in (LONG_MANIFEST_PATH, MANIFEST_PATH):
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for c in data.get("clips") or []:
            if c.get("id") == clip_id:
                return c
    return None


def detect_text_lang(text: str) -> str:
    deva = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")
    lat = sum(1 for ch in text if "a" <= ch.lower() <= "z")
    if deva > 0 and lat >= 3:
        return "hi-en"
    if deva > 0:
        return "hi"
    return "en"


def list_arena_tts_voices(lang_hint: str = "auto") -> list[dict[str, str]]:
    all_v = [
        {"id": "indic_hi_male", "label": "Indic-Tiny HI Male", "engine": "indic_tiny", "lang": "hi", "license": "CC-BY-4.0"},
        {"id": "indic_hi_female", "label": "Indic-Tiny HI Female", "engine": "indic_tiny", "lang": "hi", "license": "CC-BY-4.0"},
        {"id": "indic_en_male", "label": "Indic-Tiny EN Male", "engine": "indic_tiny", "lang": "en", "license": "CC-BY-4.0"},
        {"id": "indic_en_female", "label": "Indic-Tiny EN Female", "engine": "indic_tiny", "lang": "en", "license": "CC-BY-4.0"},
        {"id": "hf_alpha", "label": "Kokoro hf_alpha (F)", "engine": "kokoro_onnx", "lang": "hi/en", "license": "Apache-2.0"},
        {"id": "hf_beta", "label": "Kokoro hf_beta (F)", "engine": "kokoro_onnx", "lang": "hi/en", "license": "Apache-2.0"},
        {"id": "hm_omega", "label": "Kokoro hm_omega (M)", "engine": "kokoro_onnx", "lang": "hi/en", "license": "Apache-2.0"},
        {"id": "hm_psi", "label": "Kokoro hm_psi (M)", "engine": "kokoro_onnx", "lang": "hi/en", "license": "Apache-2.0"},
    ]
    lh = (lang_hint or "auto").lower()
    if lh == "en":
        order = ["indic_en_male", "indic_en_female", "hf_alpha", "hf_beta", "hm_omega", "hm_psi", "indic_hi_male", "indic_hi_female"]
    else:
        order = ["indic_hi_male", "indic_hi_female", "indic_en_male", "indic_en_female", "hm_omega", "hm_psi", "hf_alpha", "hf_beta"]
    rank = {vid: i for i, vid in enumerate(order)}
    return sorted(all_v, key=lambda v: rank.get(v["id"], 99))


def record_vote(payload: dict[str, Any]) -> dict[str, Any]:
    VOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "clip_id": str(payload.get("clip_id") or "custom"),
        "category": str(payload.get("category") or "custom"),
        "kind": str(payload.get("kind") or "tts"),
        "model_id": str(payload.get("model_id") or ""),
        "text_preview": str(payload.get("text_preview") or "")[:120],
    }
    with VOTES_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return get_votes_summary()


def get_votes_summary() -> dict[str, Any]:
    if not VOTES_FILE.is_file():
        return {"total_votes": 0, "stt_winners": {}, "tts_winners": {}}
    stt_c: dict[str, dict[str, int]] = {}
    tts_c: dict[str, dict[str, int]] = {}
    total = 0
    for ln in VOTES_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        total += 1
        cat = r.get("category") or "custom"
        mid = r.get("model_id") or "?"
        bucket = stt_c if r.get("kind") == "stt" else tts_c
        bucket.setdefault(cat, {})
        bucket[cat][mid] = bucket[cat].get(mid, 0) + 1
    return {"total_votes": total, "stt_winners": stt_c, "tts_winners": tts_c}
