"""Baatcheet local RTX GPU studio TTS microservice (RXD03/indic-parler-tts, 44.1 kHz).

Serves Apache-2.0 Indic-Parler-TTS voices (Divya, Rohit, Aman, Ananya) on
127.0.0.1:8790 using an isolated CUDA venv (`venv_tts_gpu`).

Endpoints:
  GET  /health      -> GPU / model / VRAM status JSON
  POST /synthesize  -> {"text": "...", "voice": "parler_divya|parler_rohit|parler_aman|parler_ananya"}
                       returns raw 44.1 kHz PCM16 mono WAV bytes with headers:
                       X-Baatcheet-Voice, X-Baatcheet-Infer-Ms
"""

from __future__ import annotations

import os

# Must be set before importing transformers / parler_tts to prevent TF imports.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import gc
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import re
import signal
import sys
import threading
import time
from typing import Any
import wave

import numpy as np
import torch
from transformers import AutoTokenizer

try:
    from parler_tts import ParlerTTSForConditionalGeneration
except Exception as exc:  # pragma: no cover - surfaced clearly at startup
    raise RuntimeError(
        "Failed to import parler_tts. Run this script with venv_tts_gpu\\Scripts\\python.exe"
    ) from exc

MODEL_ID = "RXD03/indic-parler-tts"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8790
TARGET_SR = 44100
DEFAULT_VOICE = "parler_divya"
MAX_REQUEST_BYTES = 64 * 1024
MAX_TEXT_CHARS = 1200

# Locked Baatcheet Indic-Parler-TTS speaker descriptions (from notebooks/tts/baatcheet_tts_kaggle_indic_parler.ipynb).
VOICE_DESCRIPTIONS: dict[str, str] = {
    "parler_divya": (
        "Divya speaks in a warm, friendly, smiling conversational tone with natural "
        "gentle pauses, clear pronunciation, and studio-clean close-mic audio with no "
        "background noise."
    ),
    "parler_rohit": (
        "Rohit speaks in a warm, calm, natural conversational Hindi voice like a close "
        "friend, with expressive intonation, soft breathing pauses, and crisp "
        "studio-quality audio."
    ),
    "parler_aman": (
        "Aman speaks softly and empathetically at a relaxed pace, comforting like a "
        "caring friend, with clear pronunciation and clean studio audio."
    ),
    "parler_ananya": (
        "Ananya speaks with genuine excitement, cheerful energy, bright expressive "
        "pitch variation, and natural rhythm in crystal-clear studio audio."
    ),
}

VOICE_ALIASES: dict[str, str] = {
    "divya": "parler_divya",
    "rohit": "parler_rohit",
    "aman": "parler_aman",
    "ananya": "parler_ananya",
    "warm_friend_female": "parler_divya",
    "warm_friend_male": "parler_rohit",
    "calm_empathy_male": "parler_aman",
    "excited_female": "parler_ananya",
}

_SENT_SPLIT_RE = re.compile(r"(?<=[।!?\.])\s+")


def _resolve_voice(raw_voice: str | None) -> str:
    key = (raw_voice or DEFAULT_VOICE).strip().lower()
    if key in VOICE_DESCRIPTIONS:
        return key
    if key in VOICE_ALIASES:
        return VOICE_ALIASES[key]
    raise ValueError(
        f"Unsupported voice '{raw_voice}'. Allowed: {', '.join(VOICE_DESCRIPTIONS)}"
    )


def _split_long_text(text: str, max_chars: int = 200) -> list[str]:
    clean = " ".join(text.strip().split())
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(clean) if p.strip()]
    if len(parts) <= 1:
        return [clean]
    chunks: list[str] = []
    cur = ""
    for part in parts:
        if not cur:
            cur = part
        elif len(cur) + 1 + len(part) <= max_chars:
            cur = f"{cur} {part}"
        else:
            chunks.append(cur)
            cur = part
    if cur:
        chunks.append(cur)
    return chunks


def _float32_to_pcm16_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    wav = np.asarray(samples, dtype=np.float32).squeeze()
    if wav.ndim > 1:
        wav = wav.mean(axis=0)
    if wav.size == 0:
        raise RuntimeError("Model returned empty audio buffer")
    peak = float(np.max(np.abs(wav)))
    if not np.isfinite(peak):
        raise RuntimeError("Model returned non-finite audio samples")
    # Gently bring quiet studio outputs (e.g. Divya ~0.09 peak) up to clear phone-speaker level
    # while capping boost so near-silent outputs are never amplified into hiss.
    if peak > 0.95:
        wav = wav * (0.90 / peak)
    elif 0.01 < peak < 0.70:
        gain = min(0.85 / peak, 10.0)
        wav = wav * gain
    wav = np.clip(wav, -1.0, 1.0)
    pcm16 = (wav * 32767.0).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _pick_dtype(requested: str | None) -> torch.dtype:
    req = (requested or "auto").strip().lower()
    if req in ("bf16", "bfloat16"):
        return torch.bfloat16
    if req in ("fp16", "float16"):
        return torch.float16
    if req in ("fp32", "float32"):
        return torch.float32
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


class IndicParlerEngine:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        dtype_name: str = "auto",
        cpu_text_encoder: bool = False,
    ) -> None:
        self.model_id = model_id
        self.requested_dtype = dtype_name
        self.force_cpu_text_encoder = cpu_text_encoder

        self._lock = threading.Lock()
        self.loaded = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu_name = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        )
        self.vram_total_mb = (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        self.dtype: torch.dtype = _pick_dtype(dtype_name)
        self.text_encoder_device = self.device
        self.sampling_rate = TARGET_SR
        self.load_time_s: float | None = None
        self.load_error: str | None = None

        self.model: ParlerTTSForConditionalGeneration | None = None
        self.prompt_tok = None
        self.desc_tok = None
        self._desc_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _move_text_encoder_to_cpu(self) -> None:
        if self.model is None or not hasattr(self.model, "text_encoder"):
            return
        self.model.text_encoder = self.model.text_encoder.to("cpu", dtype=torch.float32)
        self.text_encoder_device = "cpu"
        self._desc_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            "[tts_gpu] Moved text_encoder to CPU (fp32) to keep CUDA VRAM comfortably under 4 GB.",
            flush=True,
        )

    def _get_vram_stats(self) -> dict[str, float]:
        if not torch.cuda.is_available():
            return {"vram_mb": 0.0, "vram_reserved_mb": 0.0, "vram_peak_mb": 0.0}
        return {
            "vram_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1),
            "vram_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1),
            "vram_peak_mb": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        }

    def load(self) -> None:
        with self._lock:
            if self.loaded:
                return
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available! Check PyTorch CUDA build and NVIDIA drivers.")

            t0 = time.perf_counter()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)

            print(
                f"[tts_gpu] Loading {self.model_id} on {self.gpu_name} "
                f"({self.vram_total_mb:.0f} MB VRAM) dtype={self.dtype} "
                f"cpu_text_encoder={self.force_cpu_text_encoder} ...",
                flush=True,
            )

            # Load tokenizers first
            self.prompt_tok = AutoTokenizer.from_pretrained(self.model_id)

            # Try full GPU first unless cpu_text_encoder was forced.
            use_cpu_te = self.force_cpu_text_encoder
            try:
                model = ParlerTTSForConditionalGeneration.from_pretrained(
                    self.model_id,
                    torch_dtype=self.dtype,
                    low_cpu_mem_usage=True,
                    device_map=None,
                )
                self.desc_tok = AutoTokenizer.from_pretrained(
                    model.config.text_encoder._name_or_path
                )
                if use_cpu_te:
                    # Move submodules selectively so text_encoder never hits CUDA VRAM.
                    model.decoder = model.decoder.to("cuda", dtype=self.dtype)
                    model.audio_encoder = model.audio_encoder.to("cuda", dtype=torch.float32)
                    model.enc_to_dec_proj = model.enc_to_dec_proj.to("cuda", dtype=self.dtype)
                    if hasattr(model, "embed_prompts"):
                        model.embed_prompts = model.embed_prompts.to("cuda", dtype=self.dtype)
                    model.text_encoder = model.text_encoder.to("cpu", dtype=torch.float32)
                    self.text_encoder_device = "cpu"
                else:
                    model = model.to("cuda", dtype=self.dtype)
                    # DAC audio decoder can lose precision in fp16 on some configs; keep fp32 only if needed.
                    self.text_encoder_device = "cuda"
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if use_cpu_te or "out of memory" not in str(exc).lower():
                    self.load_error = str(exc)
                    raise
                print(
                    f"[tts_gpu] OOM placing full model on CUDA ({exc}). Retrying with text_encoder on CPU...",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()
                model = ParlerTTSForConditionalGeneration.from_pretrained(
                    self.model_id,
                    torch_dtype=self.dtype,
                    low_cpu_mem_usage=True,
                    device_map=None,
                )
                self.desc_tok = AutoTokenizer.from_pretrained(
                    model.config.text_encoder._name_or_path
                )
                model.decoder = model.decoder.to("cuda", dtype=self.dtype)
                model.audio_encoder = model.audio_encoder.to("cuda", dtype=torch.float32)
                model.enc_to_dec_proj = model.enc_to_dec_proj.to("cuda", dtype=self.dtype)
                if hasattr(model, "embed_prompts"):
                    model.embed_prompts = model.embed_prompts.to("cuda", dtype=self.dtype)
                model.text_encoder = model.text_encoder.to("cpu", dtype=torch.float32)
                self.text_encoder_device = "cpu"

            model.eval()
            self.model = model
            self.sampling_rate = int(getattr(model.config, "sampling_rate", TARGET_SR))
            self.load_time_s = round(time.perf_counter() - t0, 3)
            self.loaded = True
            self.load_error = None
            stats = self._get_vram_stats()
            print(
                f"[tts_gpu] READY in {self.load_time_s:.2f}s | sr={self.sampling_rate} | "
                f"dtype={self.dtype} | text_encoder={self.text_encoder_device} | "
                f"VRAM alloc={stats['vram_mb']:.1f} MB / reserved={stats['vram_reserved_mb']:.1f} MB / "
                f"peak={stats['vram_peak_mb']:.1f} MB",
                flush=True,
            )

    def _encode_description_hidden_states(
        self, description: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._desc_cache.get(description)
        if cached is not None:
            return cached
        assert self.model is not None and self.desc_tok is not None
        di = self.desc_tok(description, return_tensors="pt")
        di = {k: v.to(self.text_encoder_device) for k, v in di.items()}
        with torch.inference_mode():
            enc_out = self.model.text_encoder(
                input_ids=di["input_ids"],
                attention_mask=di["attention_mask"],
            )
            hidden = enc_out.last_hidden_state.to("cuda", dtype=self.dtype)
            attn = di["attention_mask"].to("cuda")
        # Cache small description tensor (typically ~30 x 1024 bf16 = ~60 KB) on CUDA.
        self._desc_cache[description] = (hidden, attn)
        return hidden, attn

    def _generate_chunk(
        self, text: str, description: str
    ) -> np.ndarray:
        from transformers.modeling_outputs import BaseModelOutput

        assert self.model is not None and self.prompt_tok is not None
        pi = self.prompt_tok(text, return_tensors="pt").to("cuda")
        if self.text_encoder_device == "cpu":
            # Run text encoder on CPU once per unique voice description & pass encoder_outputs to decoder.
            hidden, attn = self._encode_description_hidden_states(description)
            encoder_outputs = BaseModelOutput(last_hidden_state=hidden)
            with torch.inference_mode():
                gen = self.model.generate(
                    encoder_outputs=encoder_outputs,
                    attention_mask=attn,
                    prompt_input_ids=pi.input_ids,
                    prompt_attention_mask=pi.attention_mask,
                )
        else:
            assert self.desc_tok is not None
            di = self.desc_tok(description, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                gen = self.model.generate(
                    input_ids=di.input_ids,
                    attention_mask=di.attention_mask,
                    prompt_input_ids=pi.input_ids,
                    prompt_attention_mask=pi.attention_mask,
                )
        return gen.detach().float().cpu().numpy().squeeze()

    def _ensure_audio_encoder_fp32_if_needed(self) -> None:
        assert self.model is not None
        if hasattr(self.model, "audio_encoder"):
            param = next(self.model.audio_encoder.parameters(), None)
            if param is not None and param.dtype != torch.float32:
                self.model.audio_encoder = self.model.audio_encoder.to("cuda", dtype=torch.float32)
                print(
                    "[tts_gpu] Switched audio_encoder (DAC) to float32 for clean waveform decoding.",
                    flush=True,
                )

    def synthesize(
        self, text: str, voice: str | None = None, description_override: str | None = None
    ) -> dict[str, Any]:
        if not self.loaded:
            self.load()
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Field 'text' must be a non-empty string.")
        if len(clean_text) > MAX_TEXT_CHARS:
            raise ValueError(f"Field 'text' exceeds {MAX_TEXT_CHARS} characters.")

        voice_id = _resolve_voice(voice)
        description = (description_override or "").strip() or VOICE_DESCRIPTIONS[voice_id]
        chunks = _split_long_text(clean_text, max_chars=200)

        with self._lock:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            audio_parts: list[np.ndarray] = []
            pause = np.zeros(int(0.25 * self.sampling_rate), dtype=np.float32)

            for attempt in range(2):
                audio_parts.clear()
                try:
                    for idx, chunk in enumerate(chunks):
                        if idx > 0:
                            audio_parts.append(pause)
                        part = self._generate_chunk(chunk, description)
                        audio_parts.append(part.astype(np.float32))
                    break
                except torch.cuda.OutOfMemoryError as exc:
                    if attempt == 0 and self.text_encoder_device == "cuda":
                        print(
                            f"[tts_gpu] CUDA OOM during synthesis ({exc}); offloading text_encoder to CPU and retrying...",
                            flush=True,
                        )
                        torch.cuda.empty_cache()
                        self._move_text_encoder_to_cpu()
                        continue
                    raise
                except RuntimeError as exc:
                    msg = str(exc).lower()
                    if attempt == 0 and (
                        "out of memory" in msg and self.text_encoder_device == "cuda"
                    ):
                        torch.cuda.empty_cache()
                        self._move_text_encoder_to_cpu()
                        continue
                    if attempt == 0 and (
                        "input type" in msg or "expected scalar type" in msg
                    ):
                        # Common DAC fp16/bf16 mismatch fallback.
                        self._ensure_audio_encoder_fp32_if_needed()
                        continue
                    raise

            torch.cuda.synchronize()
            infer_s = time.perf_counter() - t0
            full_wav = (
                np.concatenate(audio_parts, axis=0)
                if len(audio_parts) > 1
                else audio_parts[0]
            )
            wav_bytes = _float32_to_pcm16_wav(full_wav, self.sampling_rate)
            audio_dur_s = len(full_wav) / float(self.sampling_rate)
            rtf = infer_s / audio_dur_s if audio_dur_s > 0 else 0.0
            stats = self._get_vram_stats()

        return {
            "wav_bytes": wav_bytes,
            "voice": voice_id,
            "sample_rate": self.sampling_rate,
            "infer_ms": int(round(infer_s * 1000.0)),
            "infer_s": round(infer_s, 3),
            "audio_duration_s": round(audio_dur_s, 3),
            "rtf": round(rtf, 3),
            "chunks": len(chunks),
            "text_encoder_device": self.text_encoder_device,
            **stats,
        }

    def health(self) -> dict[str, Any]:
        stats = self._get_vram_stats()
        return {
            "status": "ok" if self.loaded else ("error" if self.load_error else "loading"),
            "device": self.device,
            "gpu": self.gpu_name,
            "model": self.model_id,
            "loaded": self.loaded,
            "vram_mb": stats["vram_mb"],
            "vram_reserved_mb": stats["vram_reserved_mb"],
            "vram_peak_mb": stats["vram_peak_mb"],
            "vram_total_mb": self.vram_total_mb,
            "dtype": str(self.dtype).replace("torch.", ""),
            "text_encoder_device": self.text_encoder_device,
            "sampling_rate": self.sampling_rate,
            "voices": list(VOICE_DESCRIPTIONS.keys()),
            "load_time_s": self.load_time_s,
            "error": self.load_error,
        }


def make_handler(engine: IndicParlerEngine):
    class TTSGPUHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, engine.health())
                return
            if path == "/voices":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "model": engine.model_id,
                        "sampling_rate": engine.sampling_rate,
                        "voices": VOICE_DESCRIPTIONS,
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/synthesize":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
                return
            if content_len <= 0 or content_len > MAX_REQUEST_BYTES:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"Request body size must be between 1 and {MAX_REQUEST_BYTES} bytes"},
                )
                return

            raw = self.rfile.read(content_len)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid UTF-8 JSON body"})
                return
            if not isinstance(payload, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
                return

            text = payload.get("text")
            voice = payload.get("voice")
            desc = payload.get("description")
            try:
                result = engine.synthesize(text=text, voice=voice, description_override=desc)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception as exc:
                print(f"[tts_gpu] ERROR /synthesize: {exc}", file=sys.stderr, flush=True)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            wav_bytes = result["wav_bytes"]
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Baatcheet-Voice", str(result["voice"]))
            self.send_header("X-Baatcheet-Infer-Ms", str(result["infer_ms"]))
            self.send_header("X-Baatcheet-Audio-Duration-S", str(result["audio_duration_s"]))
            self.send_header("X-Baatcheet-Sample-Rate", str(result["sample_rate"]))
            self.send_header("X-Baatcheet-Model", engine.model_id)
            self.send_header("X-Baatcheet-RTF", str(result["rtf"]))
            self.end_headers()
            try:
                self.wfile.write(wav_bytes)
            except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
                print(
                    f"[tts_gpu] CLIENT_ABORTED voice={result['voice']} infer={result['infer_s']:.2f}s",
                    flush=True,
                )
                return
            print(
                f"[tts_gpu] SYNTH voice={result['voice']} infer={result['infer_s']:.2f}s "
                f"dur={result['audio_duration_s']:.2f}s rtf={result['rtf']:.2f} "
                f"vram={result['vram_mb']:.0f}MB peak={result['vram_peak_mb']:.0f}MB "
                f"te={result['text_encoder_device']}",
                flush=True,
            )

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[tts_gpu] {self.address_string()} - {fmt % args}", flush=True)

    return TTSGPUHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baatcheet RTX GPU Indic-Parler-TTS server")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"),
    )
    parser.add_argument(
        "--cpu-text-encoder",
        action="store_true",
        help="Pin T5 text_encoder on CPU (fp32) to save ~1.5 GB VRAM.",
    )
    parser.add_argument(
        "--lazy-load",
        action="store_true",
        help="Start HTTP server immediately and load model on first /synthesize call.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    engine = IndicParlerEngine(
        model_id=MODEL_ID,
        dtype_name=args.dtype,
        cpu_text_encoder=args.cpu_text_encoder,
    )
    if not args.lazy_load:
        engine.load()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    server.daemon_threads = True

    def _shutdown(signum, frame):
        print(f"[tts_gpu] Received signal {signum}, shutting down...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _shutdown)

    print(
        f"[tts_gpu] Listening on http://{args.host}:{args.port} "
        f"(GET /health, GET /voices, POST /synthesize)",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
