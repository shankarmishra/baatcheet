"""Clean-room pure-Python neural TTS runner using Kokoro-82M ONNX (Apache-2.0).

Strictly zero external copyleft or C speech library dependencies: converts Hindi/Hinglish/English text
through Baatcheet's own T1 normalizer + Ohala schwa-deleting Devanagari G2P
directly into Kokoro-82M's 114-token IPA vocabulary.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
import threading
import wave

import numpy as np

from baatcheet_tts.g2p_hi import devanagari_word_to_phonemes, has_devanagari, text_to_phonemes
from baatcheet_tts.t1_normalizer import normalize_for_tts

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KOKORO_DIR = REPO_ROOT / "models" / "tts" / "kokoro_onnx"
SAMPLE_RATE = 24000
MAX_TOKEN_LEN = 510

AVAILABLE_VOICES = ("hf_alpha", "hf_beta", "hm_omega", "hm_psi")
DEFAULT_VOICE = "hf_alpha"

# Clean-room mapping from Baatcheet g2p_hi.py phoneme tokens -> Kokoro-82M IPA symbols
_HI_TO_IPA: dict[str, str] = {
    # Vowels
    "a": "ə",
    "aa": "ɑː",
    "i": "ɪ",
    "ii": "iː",
    "u": "ʊ",
    "uu": "uː",
    "e": "e",
    "ai": "ɛː",
    "o": "o",
    "au": "ɔː",
    "ao": "ɔː",
    "ae": "æ",
    "ri": "ɾɪ",
    "rii": "ɾiː",
    "li": "lɪ",
    # Consonants (dental / retroflex / aspirated / nukta)
    "k": "k",
    "kh": "kʰ",
    "g": "ɡ",
    "gh": "ɡʰ",
    "ng": "ŋ",
    "ch": "ʧ",
    "chh": "ʧʰ",
    "j": "ʤ",
    "jh": "ʤʰ",
    "ny": "ɲ",
    "T": "ʈ",
    "Th": "ʈʰ",
    "D": "ɖ",
    "Dh": "ɖʰ",
    "N": "ɳ",
    "R": "ɽ",
    "Rh": "ɽʰ",
    "t": "t",
    "th": "tʰ",
    "d": "d",
    "dh": "dʰ",
    "n": "n",
    "p": "p",
    "ph": "pʰ",
    "b": "b",
    "bh": "bʰ",
    "m": "m",
    "y": "j",
    "r": "ɾ",
    "l": "l",
    "L": "l",
    "v": "ʋ",
    "sh": "ʃ",
    "s": "s",
    "h": "h",
    "q": "q",
    "x": "x",
    "G": "ɣ",
    "z": "z",
    "f": "f",
    "zh": "ʒ",
}

_PUNCT_KEEP = frozenset({",", ".", "!", "?", ";", ":", "—", "…", "।"})
_PUNCT_MAP = {"।": "."}
_SPLIT_RE = re.compile(r"([^\s,.;:!?—…।\-]+|[,.;:!?—…।])")


def _baatcheet_tokens_to_ipa(ph_str: str) -> str:
    """Convert space-separated Baatcheet phonemes into a Kokoro-compatible IPA word."""
    out: list[str] = []
    for tok in ph_str.split():
        nasal = tok.endswith("~")
        base = tok[:-1] if nasal else tok
        ipa = _HI_TO_IPA.get(base)
        if ipa is None:
            # Best-effort char fallback for rare tokens
            ipa = "".join(_HI_TO_IPA.get(ch, ch) for ch in base)
        if nasal:
            ipa = f"{ipa}\u0303"
        out.append(ipa)
    return "".join(out)


def text_to_kokoro_ipa(text: str, normalize: bool = True) -> tuple[str, str]:
    """Return (normalized_display_text, kokoro_ipa_string) with zero copyleft dependencies."""
    clean = (text or "").strip()
    if not clean:
        return "", ""
    norm_text = normalize_for_tts(clean).normalized_text if normalize else clean
    pieces: list[str] = []
    for m in _SPLIT_RE.finditer(norm_text):
        tok = m.group(0)
        if tok in _PUNCT_KEEP:
            mapped = _PUNCT_MAP.get(tok, tok)
            if pieces:
                pieces[-1] = pieces[-1] + mapped
            else:
                pieces.append(mapped)
            continue
        if has_devanagari(tok):
            ph = devanagari_word_to_phonemes(tok)
        else:
            ph = text_to_phonemes(tok, lang_hint="hi_roman")
        if ph:
            ipa_word = _baatcheet_tokens_to_ipa(ph)
            if ipa_word:
                pieces.append(ipa_word)
    ipa = " ".join(pieces)
    return norm_text, ipa


def _pcm_to_wav_bytes(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode float32 mono audio to 16-bit PCM WAV bytes with safe peak headroom."""
    y = np.asarray(samples, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak > 0.90:
        y = y * (0.90 / peak)
    clipped = np.clip(y, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _trim_and_fade(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Add gentle 10ms fade-in/out to prevent clicks on playback."""
    y = np.asarray(samples, dtype=np.float32).reshape(-1)
    if y.size == 0:
        return y
    fade = min(int(0.01 * sample_rate), y.size // 4)
    if fade > 0:
        y = y.copy()
        y[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return y


class KokoroCleanRoomTTS:
    """Lazy thread-safe singleton wrapping Kokoro-82M ONNX with pure-Python Hindi G2P."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = Path(model_dir or DEFAULT_KOKORO_DIR)
        self._lock = threading.Lock()
        self._session = None
        self._vocab: dict[str, int] = {}
        self._voices: dict[str, np.ndarray] = {}
        self._input_names: set[str] = set()
        self._model_file: Path | None = None

    def is_available(self) -> bool:
        return self._find_model_file() is not None and (self.model_dir / "tokenizer.json").is_file()

    def available_voices(self) -> list[str]:
        voices_dir = self.model_dir / "voices"
        if not voices_dir.is_dir():
            return []
        return sorted(p.stem for p in voices_dir.glob("*.bin"))

    def _find_model_file(self) -> Path | None:
        for rel in ("onnx/model_q8f16.onnx", "onnx/model_quantized.onnx", "onnx/model.onnx"):
            cand = self.model_dir / rel
            if cand.is_file():
                return cand
        return None

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            import onnxruntime as ort

            model_path = self._find_model_file()
            if model_path is None:
                raise FileNotFoundError(f"Kokoro ONNX model not found in {self.model_dir}")
            tok_data = json.loads((self.model_dir / "tokenizer.json").read_text(encoding="utf-8"))
            self._vocab = {k: int(v) for k, v in tok_data["model"]["vocab"].items()}
            opts = ort.SessionOptions()
            # Avoid ORT_ENABLE_ALL crash on quantized fp16 graph transforms in ORT 1.32 CPU EP.
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            self._session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._input_names = {inp.name for inp in self._session.get_inputs()}
            self._model_file = model_path

    def _load_voice(self, voice: str) -> np.ndarray:
        name = voice if voice in self.available_voices() else DEFAULT_VOICE
        if name not in self._voices:
            path = self.model_dir / "voices" / f"{name}.bin"
            raw = np.fromfile(str(path), dtype=np.float32)
            # Each Kokoro v1.0 voice bin stores [N, 1, 256] float32 style vectors (usually N=510)
            self._voices[name] = raw.reshape(-1, 1, 256)
        return self._voices[name]

    def _encode_ipa(self, ipa: str) -> list[int]:
        ids: list[int] = []
        for ch in ipa:
            tid = self._vocab.get(ch)
            if tid is not None:
                ids.append(tid)
        return ids[:MAX_TOKEN_LEN]

    def _split_chunks(self, ipa: str, max_chars: int = 260) -> list[str]:
        if len(ipa) <= max_chars:
            return [ipa]
        parts = re.split(r"(?<=[.!?;,])\s+", ipa)
        chunks: list[str] = []
        cur = ""
        for p in parts:
            if not cur:
                cur = p
            elif len(cur) + 1 + len(p) <= max_chars:
                cur = f"{cur} {p}"
            else:
                chunks.append(cur)
                cur = p
        if cur:
            chunks.append(cur)
        return chunks

    def synthesize_wav(
        self,
        text: str,
        voice: str = DEFAULT_VOICE,
        speed: float = 0.92,
        normalize: bool = True,
    ) -> dict:
        """Synthesize natural 24 kHz WAV bytes; returns metadata + 'wav_bytes'."""
        self._ensure_loaded()
        norm_text, ipa = text_to_kokoro_ipa(text, normalize=normalize)
        if not ipa:
            raise ValueError("Empty text after normalization")
        voice_bank = self._load_voice(voice)
        speed_val = float(np.clip(speed, 0.7, 1.35))
        chunks = self._split_chunks(ipa)
        waves: list[np.ndarray] = []
        pause = np.zeros(int(0.14 * SAMPLE_RATE), dtype=np.float32)

        for idx, chunk in enumerate(chunks):
            ids = self._encode_ipa(chunk)
            if not ids:
                continue
            style_idx = min(len(ids), voice_bank.shape[0] - 1)
            style = voice_bank[style_idx].astype(np.float32)  # [1, 256]
            input_ids = np.array([[0, *ids, 0]], dtype=np.int64)
            feed: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "style": style,
                "speed": np.array([speed_val], dtype=np.float32),
            }
            feed = {k: v for k, v in feed.items() if k in self._input_names}
            out = self._session.run(None, feed)
            wav = _trim_and_fade(out[0])
            if wav.size > 0:
                if idx > 0 and waves:
                    waves.append(pause)
                waves.append(wav)

        if not waves:
            raise ValueError("No audio samples synthesized")
        full = np.concatenate(waves, axis=0)
        wav_bytes = _pcm_to_wav_bytes(full, SAMPLE_RATE)
        return {
            "wav_bytes": wav_bytes,
            "normalized_text": norm_text,
            "ipa": ipa,
            "voice": voice if voice in self.available_voices() else DEFAULT_VOICE,
            "sample_rate": SAMPLE_RATE,
            "duration_sec": round(full.size / SAMPLE_RATE, 3),
            "engine": "kokoro-82m-onnx-cleanroom",
            "license": "Apache-2.0 (clean-room pure-Python G2P)",
            "model_file": self._model_file.name if self._model_file else None,
        }


_DEFAULT_ENGINE: KokoroCleanRoomTTS | None = None


def get_kokoro_tts() -> KokoroCleanRoomTTS:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = KokoroCleanRoomTTS()
    return _DEFAULT_ENGINE
