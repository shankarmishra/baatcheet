"""Download 100+ Hindi/Hinglish duplex phone conversations (CC-BY-4.0) from
`latentvoice/hindi-duplex-conversations-3k-hours` (`pilot-00012.tar` + `pilot-00000.tar`
~178 stereo conversations!), extract clean speaker-separated 16 kHz mono WAV turns
with exact ground-truth transcripts, and benchmark `tinyasr_hi` directly on them!

IMPORTANT HONESTY NOTE:
  - Per dataset README, `latentvoice` conversations are SYNTHETIC (LLM script + TTS voices
    + phone band-limiting/reverb/noise). Great for large-scale code-mixed phone-call
    training & stress testing; real human `locked_eval` (`benchmark.jsonl` + `sealed.jsonl`
    + `noisy-hinglish-asr` Arena) remains strictly separate and untouched!

Outputs:
  - `data/audio/latentvoice_turns/` (gitignored WAVs)
  - `data/manifests/latentvoice_turns_pool.jsonl`
  - `reports/latentvoice_100plus_calls_eval.json`
"""

from __future__ import annotations

import hashlib
import io
import json
import pathlib
import re
import sys
import tarfile
import time
import unicodedata
import wave
from datetime import datetime, timezone

import av
import numpy as np
from huggingface_hub import hf_hub_download

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

OUT_WAV_DIR = REPO / "data" / "audio" / "latentvoice_turns"
OUT_MANIFEST = REPO / "data" / "manifests" / "latentvoice_turns_pool.jsonl"
OUT_REPORT = REPO / "reports" / "latentvoice_100plus_calls_eval.json"
TINY_HI = REPO / "models" / "stt" / "tinyasr" / "hi-mr-ur.tzf.gz"

TARS = [
    "data/pilot/pilot-00012.tar",  # 209 MB (~23 calls)
    "data/pilot/pilot-00000.tar",  # 1,434 MB (~155 calls)
]
MAX_CONVS = 130  # >100 full phone calls!
MAX_TURNS_EVAL = 1200  # Exact eval on 1,200 crisp turns (fast ~4 min @ 50x RT)
_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097f]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
_LAT_RE = re.compile(r"\b[A-Za-z]{2,}\b")


def _norm(s: str) -> str:
    t = unicodedata.normalize("NFC", str(s or "")).lower()
    t = t.replace("।", " ").replace("॥", " ").replace("फ़", "फ").replace("ज़", "ज").replace("क़", "क")
    t = _PUNCT_RE.sub(" ", t)
    return _SPACE_RE.sub(" ", t).strip()


def _lev(a, b) -> int:
    n, m = len(a), len(b)
    if not n:
        return m
    if not m:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev, curr = curr, prev
    return prev[m]


def _acc(ref: str, hyp: str) -> tuple[float, float]:
    rn, hn = _norm(ref), _norm(hyp)
    if not rn:
        return 0.0, 0.0
    rw, hw = rn.split(), hn.split()
    wer = _lev(rw, hw) / max(1, len(rw))
    cer = _lev(rn, hn) / max(1, len(rn))
    return max(0.0, (1.0 - wer) * 100.0), max(0.0, (1.0 - cer) * 100.0)


def _decode_stereo_16k(flac_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=16000)
    ls, rs = [], []
    with av.open(io.BytesIO(flac_bytes)) as c:
        for f in c.decode(audio=0):
            for rf in resampler.resample(f):
                arr = rf.to_ndarray()
                ls.append(arr[0])
                rs.append(arr[1] if arr.shape[0] > 1 else arr[0])
    return np.concatenate(ls).astype(np.float32), np.concatenate(rs).astype(np.float32)


def _save_wav(path: pathlib.Path, x: np.ndarray) -> str:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    pk = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if pk > 1e-4:
        target = 0.90 if pk > 0.99 or pk < 0.35 else pk
        arr = arr * (target / pk)
    pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())
    b = buf.getvalue()
    path.write_bytes(b)
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import tinyasr

    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    convs_seen = 0
    turns_out: list[dict] = []
    conditions: dict[str, int] = {}
    total_conv_min = 0.0

    for rel_tar in TARS:
        print(f"Downloading/loading {rel_tar}...", flush=True)
        tp = hf_hub_download("latentvoice/hindi-duplex-conversations-3k-hours", rel_tar, repo_type="dataset")
        with tarfile.open(tp, "r") as tf:
            members = {m.name: m for m in tf.getmembers() if m.isfile()}
            jnames = sorted(n for n in members if n.endswith(".json"))
            print(f"  {rel_tar}: {len(jnames)} conversations inside", flush=True)
            for jn in jnames:
                if convs_seen >= MAX_CONVS:
                    break
                fn = jn[:-5] + ".flac"
                if fn not in members:
                    continue
                meta = json.loads(tf.extractfile(members[jn]).read().decode("utf-8"))
                # Filter for clean synthetic TTS alignment quality (lower CER = cleaner ground truth!)
                cer_meta = float(meta.get("tts_asr_cer") if meta.get("tts_asr_cer") is not None else 1.0)
                if cer_meta > 0.22:
                    continue
                flac_b = tf.extractfile(members[fn]).read()
                try:
                    l_ch, r_ch = _decode_stereo_16k(flac_b)
                except Exception:
                    continue
                convs_seen += 1
                total_conv_min += float(meta.get("duration_s") or 0) / 60.0
                cond = str(meta.get("recording_condition") or "unknown")
                conditions[cond] = conditions.get(cond, 0) + 1
                cid = str(meta.get("id") or pathlib.Path(jn).stem)

                # Extract up to 16 crisp non-backchannel turns per conversation (1.2s..18.0s)
                kept_here = 0
                for ti, turn in enumerate(meta.get("timeline") or []):
                    if kept_here >= 16:
                        break
                    txt = str(turn.get("text") or "").strip()
                    st = float(turn.get("start") or 0)
                    en = float(turn.get("end") or 0)
                    dur = en - st
                    if not txt or dur < 1.2 or dur > 18.0 or len(txt.split()) < 3:
                        continue
                    spk = str(turn.get("spk") or "A").upper()
                    sig = l_ch if spk == "A" else r_ch
                    s_idx, e_idx = int(st * 16000), min(len(sig), int(en * 16000))
                    seg = sig[s_idx:e_idx]
                    if len(seg) < 16000:
                        continue
                    out_wav = OUT_WAV_DIR / f"{cid}_t{ti:02d}_{spk}.wav"
                    sha = _save_wav(out_wav, seg)
                    has_en = bool(_LAT_RE.search(txt))
                    turns_out.append(
                        {
                            "id": f"lv_{cid}_t{ti:02d}_{spk}",
                            "conv_id": cid,
                            "audio_rel": f"data/audio/latentvoice_turns/{out_wav.name}",
                            "duration_s": round(len(seg) / 16000.0, 2),
                            "text": txt,
                            "lang": "hi-en" if has_en else "hi",
                            "source": "latentvoice_hi_duplex_v4_synth",
                            "license": "CC-BY-4.0",
                            "condition": cond,
                            "tts_asr_cer": cer_meta,
                            "audio_sha256": sha,
                        }
                    )
                    kept_here += 1
                if convs_seen % 25 == 0:
                    print(f"  extracted {convs_seen} convs ({total_conv_min:.1f} min) -> {len(turns_out)} turns", flush=True)

    with OUT_MANIFEST.open("w", encoding="utf-8") as fh:
        for t in turns_out:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"\nEXTRACTED: {convs_seen} full calls ({total_conv_min:.1f} min) -> {len(turns_out)} crisp turns!", flush=True)

    # Evaluate tinyasr_hi on up to MAX_TURNS_EVAL turns!
    eval_slice = turns_out[:MAX_TURNS_EVAL]
    m_hi = tinyasr.Model(TINY_HI, vad=None, threads=4)
    t0 = time.perf_counter()
    w_all, c_all, w_hi, w_hien = [], [], [], []
    by_cond: dict[str, dict] = {}
    empty_n = 0
    total_eval_s = 0.0
    for idx, r in enumerate(eval_slice, start=1):
        wp = REPO / r["audio_rel"]
        total_eval_s += r["duration_s"]
        hyp = (m_hi.transcribe(wp, language="hi").text or "").strip()
        if not hyp:
            empty_n += 1
        wa, ca = _acc(r["text"], hyp)
        w_all.append(wa); c_all.append(ca)
        if r["lang"] == "hi-en":
            w_hien.append(wa)
        else:
            w_hi.append(wa)
        cs = by_cond.setdefault(r["condition"], {"count": 0, "w": [], "c": [], "empty": 0})
        cs["count"] += 1; cs["w"].append(wa); cs["c"].append(ca)
        if not hyp:
            cs["empty"] += 1
        if idx % 300 == 0:
            print(f"  eval {idx}/{len(eval_slice)} ({time.perf_counter()-t0:.1f}s)...", flush=True)

    wall = round(time.perf_counter() - t0, 2)
    report = {
        "schema": "baatcheet.latentvoice_100plus_eval.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "license": "CC-BY-4.0",
        "synthetic_disclosure": "Synthetic duplex Hindi conversations (LLM script + TTS + matched phone degradation)",
        "conversations_extracted": convs_seen,
        "total_conversation_min": round(total_conv_min, 1),
        "total_turns_extracted": len(turns_out),
        "turns_evaluated": len(eval_slice),
        "eval_audio_hours": round(total_eval_s / 3600.0, 2),
        "wall_time_s": wall,
        "realtime_x": round(total_eval_s / max(wall, 0.1), 1),
        "overall_word_acc_pct": round(sum(w_all) / max(1, len(w_all)), 2),
        "overall_char_acc_pct": round(sum(c_all) / max(1, len(c_all)), 2),
        "pure_hi_word_acc_pct": round(sum(w_hi) / max(1, len(w_hi)), 2) if w_hi else None,
        "code_mixed_hien_word_acc_pct": round(sum(w_hien) / max(1, len(w_hien)), 2) if w_hien else None,
        "empty_drops": empty_n,
        "by_condition": {
            k: {
                "count": v["count"],
                "word_acc_pct": round(sum(v["w"]) / v["count"], 2),
                "char_acc_pct": round(sum(v["c"]) / v["count"], 2),
                "empty_drops": v["empty"],
            }
            for k, v in sorted(by_cond.items())
        },
        "conversations_by_condition": conditions,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== LATENTVOICE 100+ CALLS EVAL COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
