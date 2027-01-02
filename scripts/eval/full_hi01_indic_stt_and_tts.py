"""Run FULL 10.39-min `hi_01_call.mp3` stereo L/R STT using AI4Bharat IndicConformer-HI
(model #2), save full transcript to `reports/full_transcripts/hi_01_call_FULL_indicconformer_hi.txt`,
synthesize its 100% FULL TTS WAV (`data/audio/tts_compare/hi_01_call_FULL_indicconformer_hi_tts.wav`),
and save an exact 10.39-min apples-to-apples comparison vs TinyASR HI!
"""

from __future__ import annotations

import io
import json
import pathlib
import re
import sys
import time
import urllib.request
import wave
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from baatcheet_lab.arena_api import _float_to_pcm16_wav_bytes, decode_audio_channels_16k
from baatcheet_stt.indic_onnx import get_indic_stt

MP3_PATH = REPO / "data" / "audio" / "long_10_multilang" / "hi_01_call.mp3"
TXT_OUT = REPO / "reports" / "full_transcripts" / "hi_01_call_FULL_indicconformer_hi.txt"
WAV_OUT = REPO / "data" / "audio" / "tts_compare" / "hi_01_call_FULL_indicconformer_hi_tts.wav"
COMPARE_OUT = REPO / "reports" / "hi_01_call_FULL_top2_compare.json"


def _synth_full_wav(body_text: str, out_wav: pathlib.Path, voice: str = "indic_hi_male") -> tuple[float, float, int]:
    """Chunk by ~250 chars (word-safe when no punctuation — IndicConformer has 0 punctuation!)."""
    words = body_text.split()
    chunks, buf = [], ""
    for w in words:
        if len(buf) + len(w) + 1 <= 240:
            buf = (buf + " " + w).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = w
    if buf:
        chunks.append(buf)

    t0 = time.perf_counter()
    params = None
    pcm_all = []
    for ch in chunks:
        req = urllib.request.Request(
            "http://127.0.0.1:8787/api/tts/speak",
            data=json.dumps({"text": ch, "voice": voice, "lang": "hi", "speed": 0.96}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        wav_b = urllib.request.urlopen(req, timeout=60).read()
        with wave.open(io.BytesIO(wav_b), "rb") as wf:
            if params is None:
                params = wf.getparams()
            pcm_all.append(wf.readframes(wf.getnframes()))
            pcm_all.append(b"\x00" * int(wf.getframerate() * wf.getsampwidth() * wf.getnchannels() * 0.25))

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setparams(params)
        wf.writeframes(b"".join(pcm_all))
    dur_s = sum(len(x) for x in pcm_all) / (params.framerate * params.sampwidth * params.nchannels)
    return round(dur_s, 1), round(time.perf_counter() - t0, 1), len(chunks)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=== Decoding FULL hi_01_call.mp3 (stereo L/R) ===", flush=True)
    dec = decode_audio_channels_16k(MP3_PATH.read_bytes(), suffix=".mp3", max_seconds=None)
    dur_s = dec["used_duration_s"]
    print(f"Duration: {dur_s/60:.2f} min ({dur_s:.1f}s) | dual_stereo={dec['is_dual_stereo']} corr={dec['lr_corr']}", flush=True)

    ic = get_indic_stt("hi")
    t0 = time.perf_counter()
    parts = []
    ch_words = {}
    body_parts = []
    for ch_name, arr in dec["channels"]:
        ct0 = time.perf_counter()
        wav_b = _float_to_pcm16_wav_bytes(arr, 16000)
        res = ic.transcribe_bytes(wav_b, max_chunk_s=20.0)
        txt = str(res.get("text") or "").strip()
        ch_words[ch_name] = len(txt.split())
        parts.append(f"=== {ch_name} ({ch_words[ch_name]} words) ===\n{txt}\n")
        body_parts.append(txt)
        print(f"  {ch_name}: {ch_words[ch_name]} words in {time.perf_counter()-ct0:.1f}s", flush=True)
    stt_s = round(time.perf_counter() - t0, 2)

    header = (
        f"# Hindi Call #1 (2-person stereo) (hi_01_call)\n"
        f"# Category: hi | Duration: {dur_s/60:.2f} min ({dur_s:.1f}s) | Stereo L/R: {dec['is_dual_stereo']} (corr={dec['lr_corr']}) | "
        f"Model: indicconformer_hi | Time: {stt_s:.2f}s ({dur_s/max(stt_s,0.01):.2f}x RT)\n"
        f"# License: CC-BY-4.0 | Source: datahiveai/hindi-conversations-sample\n\n"
    )
    TXT_OUT.write_text(header + "\n\n".join(parts), encoding="utf-8")
    full_body = " ".join(body_parts)
    total_words = sum(ch_words.values())
    punct = sum(1 for ch in full_body if ch in ".,?!।;:")
    digits = sum(1 for ch in full_body if ch.isdigit())
    print(f"STT DONE: {total_words} words in {stt_s:.1f}s ({dur_s/max(stt_s,0.01):.2f}x RT) | punct={punct} digits={digits}", flush=True)

    print("=== Synthesizing FULL IndicConformer-HI TTS WAV ===", flush=True)
    tts_dur_s, tts_build_s, n_chunks = _synth_full_wav(full_body, WAV_OUT, voice="indic_hi_male")
    print(f"TTS DONE: {n_chunks} chunks | {tts_dur_s/60:.2f} min ({tts_dur_s}s) | built in {tts_build_s}s | {WAV_OUT.stat().st_size/1048576:.2f} MB", flush=True)

    # Compare apples-to-apples vs TinyASR HI full call
    tiny_txt = (REPO / "reports" / "full_transcripts" / "hi_01_call_FULL_tinyasr_hi.txt").read_text(encoding="utf-8")
    tiny_body = "\n".join(l for l in tiny_txt.splitlines() if not l.startswith("#") and not l.startswith("==="))
    tiny_wav = REPO / "data" / "audio" / "tts_compare" / "hi_01_call_FULL_1123w_tinyasr_hi_tts.wav"
    with wave.open(str(tiny_wav), "rb") as wf:
        tiny_tts_dur = round(wf.getnframes() / float(wf.getframerate()), 1)

    report = {
        "schema": "baatcheet.hi_01_full_top2_compare.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "clip_id": "hi_01_call",
        "duration_min": round(dur_s / 60.0, 2),
        "tinyasr_hi": {
            "stt_time_s": 14.1,
            "realtime_x": 44.2,
            "words": len(tiny_body.split()),
            "punct": sum(1 for ch in tiny_body if ch in ".,?!।;:"),
            "digits": sum(1 for ch in tiny_body if ch.isdigit()),
            "tts_wav_rel": "data/audio/tts_compare/hi_01_call_FULL_1123w_tinyasr_hi_tts.wav",
            "tts_duration_s": tiny_tts_dur,
            "tts_duration_min": round(tiny_tts_dur / 60.0, 2),
        },
        "indicconformer_hi": {
            "stt_time_s": stt_s,
            "realtime_x": round(dur_s / max(stt_s, 0.01), 2),
            "words": total_words,
            "channel_words": ch_words,
            "punct": punct,
            "digits": digits,
            "transcript_rel": "reports/full_transcripts/hi_01_call_FULL_indicconformer_hi.txt",
            "tts_wav_rel": "data/audio/tts_compare/hi_01_call_FULL_indicconformer_hi_tts.wav",
            "tts_duration_s": tts_dur_s,
            "tts_duration_min": round(tts_dur_s / 60.0, 2),
            "tts_size_mb": round(WAV_OUT.stat().st_size / 1048576.0, 2),
        },
    }
    COMPARE_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
