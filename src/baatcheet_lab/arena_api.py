"""Multi-Language STT -> TTS Arena API backend (100% honest, local CPU, zero mock metrics).

Feeds the EXACT same audio clip to every locally available STT model:
  1. Telegram TinyASR v0.3.0 INT4 — HI/Hinglish (`hi-mr-ur.tzf.gz`, 30.4 MB, Apache-2.0)
  2. Telegram TinyASR v0.3.0 INT4 — EN (`en-es-it-pt.tzf.gz`, 30.7 MB, Apache-2.0)
  3. AI4Bharat IndicConformer-HI 120M int8 (`model.int8.onnx`, 131.3 MB, MIT)
  4. OpenAI Whisper-Small (`openai/whisper-small`, 244M, MIT, local HF cache)

Then sends ANY chosen STT output (or edited text) straight through ALL available
local TTS voices (Indic-Tiny ONNX + Kokoro-82M ONNX) so the user can listen
one-by-one and pick the best model per language.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from baatcheet_stt.indic_onnx import get_indic_stt
from baatcheet_stt.tinyasr_engine import get_tinyasr_stt

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "reports" / "arena_10_manifest.json"
VOTES_FILE = REPO_ROOT / "data" / "arena_votes.jsonl"
ALLOWED_ARENA_AUDIO_ROOTS = (
    (REPO_ROOT / "data" / "audio" / "processed").resolve(),
    (REPO_ROOT / "data" / "audio" / "arena_10").resolve(),
    (REPO_ROOT / "data" / "audio" / "ccby_conversations_10").resolve(),
)

_WHISPER_LOCK = threading.Lock()
_WHISPER_BUNDLE: tuple[Any, Any] | None = None
_WHISPER_LOAD_ERR: str | None = None
_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097f]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")


def normalize_for_eval(text: str) -> str:
    """Fair NFC + lowercase + punctuation-stripped normalization for WER/CER."""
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


def to_mono_16k_wav_bytes(raw_bytes: bytes, suffix: str = ".wav") -> tuple[bytes, float]:
    """Decode any audio container (WAV/MP3/M4A/WEBM/OGG) via PyAV to 16 kHz mono PCM16 WAV."""
    import av

    with tempfile.NamedTemporaryFile(suffix=suffix or ".audio", delete=False) as tf:
        tf.write(raw_bytes)
        tmp_in = Path(tf.name)
    try:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        with av.open(str(tmp_in)) as container:
            if not container.streams.audio:
                raise ValueError("No audio stream found in file")
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    chunks.append(rf.to_ndarray().reshape(-1))
        if not chunks:
            raise ValueError("Decoded 0 audio samples")
        x = np.concatenate(chunks).astype(np.float32)
        pk = float(np.max(np.abs(x))) if len(x) else 0.0
        if pk > 0.99:
            x = x * (0.90 / pk)
        pcm = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue(), round(len(pcm) / 16000.0, 2)
    finally:
        tmp_in.unlink(missing_ok=True)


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


def _run_whisper_small(wav_bytes: bytes, lang_hint: str) -> dict[str, Any]:
    bundle = _load_whisper_small()
    if bundle is None:
        return {
            "id": "whisper_small",
            "name": "OpenAI Whisper-Small (244M)",
            "license": "MIT",
            "size_mb": 922.2,
            "available": False,
            "error": _WHISPER_LOAD_ERR or "Not cached locally",
            "text": "",
            "latency_ms": 0,
        }
    import torch

    proc, model = bundle
    audio = wav_bytes_to_float32(wav_bytes)
    t0 = time.perf_counter()
    inputs = proc(audio, sampling_rate=16000, return_tensors="pt")
    gen_kwargs: dict[str, Any] = {
        "task": "transcribe",
        "max_new_tokens": 128,
        "no_repeat_ngram_size": 3,
    }
    lh = (lang_hint or "auto").strip().lower()
    if lh in ("hi", "hindi", "hinglish", "hi-en"):
        gen_kwargs["language"] = "hi"
    elif lh in ("en", "english", "en-in"):
        gen_kwargs["language"] = "en"
    with torch.no_grad():
        pred_ids = model.generate(inputs.input_features, **gen_kwargs)
    text = (proc.batch_decode(pred_ids, skip_special_tokens=True)[0] or "").strip()
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "id": "whisper_small",
        "name": "OpenAI Whisper-Small (244M)",
        "license": "MIT",
        "size_mb": 922.2,
        "available": True,
        "text": text,
        "latency_ms": dt_ms,
        "lang_used": gen_kwargs.get("language", "auto"),
    }


def list_arena_clips() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        return {"schema": "baatcheet.arena_10_manifest.v1", "counts": {"total": 0}, "clips": []}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def resolve_arena_clip(clip_id: str) -> dict[str, Any] | None:
    data = list_arena_clips()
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


def run_all_stt(
    audio_bytes: bytes,
    *,
    filename: str = "clip.wav",
    lang_hint: str = "auto",
    ref_text: str = "",
) -> dict[str, Any]:
    """Run ALL 4 available local STT models sequentially on the exact same audio."""
    ext = Path(filename).suffix.lower() or ".wav"
    wav_bytes, duration_s = to_mono_16k_wav_bytes(audio_bytes, suffix=ext)

    results: list[dict[str, Any]] = []
    tiny = get_tinyasr_stt()

    # 1. TinyASR HI/Hinglish
    if tiny.is_available("hi"):
        try:
            r = tiny.transcribe_bytes(wav_bytes, lang="hi")
            results.append(
                {
                    "id": "tinyasr_hi",
                    "name": "Telegram TinyASR INT4 (HI/Hinglish)",
                    "license": "Apache-2.0",
                    "size_mb": 30.4,
                    "available": True,
                    "text": r["text"],
                    "latency_ms": round(r["infer_seconds"] * 1000.0, 1),
                    "lang_used": "hi",
                }
            )
        except Exception as exc:
            results.append(
                {
                    "id": "tinyasr_hi",
                    "name": "Telegram TinyASR INT4 (HI/Hinglish)",
                    "license": "Apache-2.0",
                    "size_mb": 30.4,
                    "available": False,
                    "error": str(exc),
                    "text": "",
                    "latency_ms": 0,
                }
            )

    # 2. TinyASR EN
    if tiny.is_available("en"):
        try:
            r = tiny.transcribe_bytes(wav_bytes, lang="en")
            results.append(
                {
                    "id": "tinyasr_en",
                    "name": "Telegram TinyASR INT4 (EN)",
                    "license": "Apache-2.0",
                    "size_mb": 30.7,
                    "available": True,
                    "text": r["text"],
                    "latency_ms": round(r["infer_seconds"] * 1000.0, 1),
                    "lang_used": "en",
                }
            )
        except Exception as exc:
            results.append(
                {
                    "id": "tinyasr_en",
                    "name": "Telegram TinyASR INT4 (EN)",
                    "license": "Apache-2.0",
                    "size_mb": 30.7,
                    "available": False,
                    "error": str(exc),
                    "text": "",
                    "latency_ms": 0,
                }
            )

    # 3. IndicConformer-HI 120M int8 ONNX
    try:
        ic = get_indic_stt("hi")
        t0 = time.perf_counter()
        ir = ic.transcribe_bytes(wav_bytes, max_chunk_s=20.0)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        results.append(
            {
                "id": "indicconformer_hi",
                "name": "AI4Bharat IndicConformer-HI (120M int8)",
                "license": "MIT",
                "size_mb": 131.3,
                "available": True,
                "text": str(ir.get("text") or "").strip(),
                "latency_ms": dt_ms,
                "lang_used": "hi",
            }
        )
    except Exception as exc:
        results.append(
            {
                "id": "indicconformer_hi",
                "name": "AI4Bharat IndicConformer-HI (120M int8)",
                "license": "MIT",
                "size_mb": 131.3,
                "available": False,
                "error": str(exc),
                "text": "",
                "latency_ms": 0,
            }
        )

    # 4. OpenAI Whisper-Small (244M, cached locally)
    try:
        results.append(_run_whisper_small(wav_bytes, lang_hint=lang_hint))
    except Exception as exc:
        results.append(
            {
                "id": "whisper_small",
                "name": "OpenAI Whisper-Small (244M)",
                "license": "MIT",
                "size_mb": 922.2,
                "available": False,
                "error": str(exc),
                "text": "",
                "latency_ms": 0,
            }
        )

    # Compute honest accuracy + RTF + EN token count
    has_ref = bool(normalize_for_eval(ref_text))
    for item in results:
        acc = compute_accuracy(ref_text, item.get("text") or "")
        item.update(acc)
        item["rtf"] = round((item.get("latency_ms", 0.0) / 1000.0) / max(duration_s, 0.1), 4)
        item["en_tokens"] = len(_LATIN_WORD_RE.findall(item.get("text") or ""))
        item["words"] = len((item.get("text") or "").split())

    # Pick factual winner
    winner_id = None
    winner_basis = "none"
    avail_nonempty = [r for r in results if r.get("available") and (r.get("text") or "").strip()]
    if has_ref and avail_nonempty:
        best = max(
            avail_nonempty,
            key=lambda r: (
                r["word_acc_pct"] if r["word_acc_pct"] is not None else -1.0,
                r["char_acc_pct"] if r["char_acc_pct"] is not None else -1.0,
                -r.get("latency_ms", 1e9),
            ),
        )
        winner_id = best["id"]
        winner_basis = "highest_word_acc"
    elif avail_nonempty:
        # No ground-truth ref: prefer matching-lang fast non-empty result
        lh = (lang_hint or "auto").lower()
        preferred = [r for r in avail_nonempty if (lh == "en" and r["id"] in ("tinyasr_en", "whisper_small")) or (lh != "en" and r["id"] in ("tinyasr_hi", "whisper_small", "indicconformer_hi"))]
        pool = preferred or avail_nonempty
        best = min(pool, key=lambda r: r.get("latency_ms", 1e9))
        winner_id = best["id"]
        winner_basis = "no_ref_fastest_nonempty"

    for item in results:
        item["is_winner"] = item["id"] == winner_id

    return {
        "duration_s": duration_s,
        "lang_hint": lang_hint,
        "has_ref": has_ref,
        "ref_text": ref_text,
        "winner_id": winner_id,
        "winner_basis": winner_basis,
        "results": results,
        "audio_b64_wav": base64.b64encode(wav_bytes).decode("ascii") if len(wav_bytes) < 6_000_000 else None,
    }


def list_arena_tts_voices(lang_hint: str = "auto") -> list[dict[str, str]]:
    """All local live TTS voices ordered smartly so matching-language voices appear first."""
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
        "kind": str(payload.get("kind") or "tts"),  # "stt" or "tts"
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
