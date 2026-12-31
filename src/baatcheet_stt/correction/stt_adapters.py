"""Decoupled STT model adapter interfaces with explicit measurement provenance.

Supports Qwen3-ASR and IndicConformer local CPU probing/inference with graceful
degradation, plus deterministic dry-run stub adapters for offline verification.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import importlib
import importlib.util
import os
from pathlib import Path
import struct
import sys
from typing import Any, Callable
import wave

MEASUREMENT_STATUSES: frozenset[str] = frozenset(
    {
        "measured_local_cpu",
        "measured_cloud_gpu",
        "auth_required_gated",
        "runtime_unavailable_local_cpu",
        "dry_run_stub",
    }
)


def make_adapter_result(
    *,
    model: str,
    transcript: str | None,
    measurement_status: str,
    detail: str,
    confidence: float | None = None,
) -> dict[str, Any]:
    """Build and validate a canonical adapter result dictionary."""
    if measurement_status not in MEASUREMENT_STATUSES:
        raise ValueError(
            f"Invalid measurement_status {measurement_status!r}; "
            f"expected one of {sorted(MEASUREMENT_STATUSES)}"
        )
    return {
        "model": model,
        "transcript": transcript,
        "measurement_status": measurement_status,
        "detail": detail,
        "confidence": confidence,
    }


def _module_available(module_name: str) -> bool:
    """Return True if module is already loaded/injected or discoverable."""
    if module_name in sys.modules:
        return sys.modules[module_name] is not None
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def get_hf_token() -> str | None:
    """Resolve Hugging Face token from environment or local HF token cache."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val

    hf_home = os.environ.get("HF_HOME", "").strip()
    token_candidates = []
    if hf_home:
        token_candidates.append(Path(hf_home) / "token")
    token_candidates.append(Path.home() / ".cache" / "huggingface" / "token")

    for token_path in token_candidates:
        try:
            if token_path.is_file():
                val = token_path.read_text(encoding="utf-8", errors="replace").strip()
                if val:
                    return val
        except OSError:
            continue
    return None


def _is_hf_model_cached(model_id: str) -> bool:
    """Check if a Hugging Face repo snapshot exists in local hub cache."""
    local_dir = Path(model_id)
    if local_dir.is_dir():
        return True
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if not hf_hub_cache:
        hf_home = os.environ.get("HF_HOME", "").strip()
        if hf_home:
            hf_hub_cache = str(Path(hf_home) / "hub")
        else:
            hf_hub_cache = str(Path.home() / ".cache" / "huggingface" / "hub")
    repo_dir = Path(hf_hub_cache) / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if not repo_dir.is_dir():
        return False
    try:
        return any(repo_dir.iterdir())
    except OSError:
        return False


def _read_wav_mono_float32(audio_filepath: str) -> tuple[list[float], int]:
    """Read a 16-bit PCM WAV file into normalized [-1.0, 1.0] mono samples via stdlib."""
    with wave.open(audio_filepath, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}")
    total_samples = len(raw) // 2
    ints = struct.unpack(f"<{total_samples}h", raw)
    if channels == 1:
        samples = [s / 32768.0 for s in ints]
    else:
        samples = [
            sum(ints[i + ch] for ch in range(channels)) / (channels * 32768.0)
            for i in range(0, len(ints), channels)
        ]
    return samples, sample_rate


class SttModelAdapter(ABC):
    """Abstract interface for STT transcription adapters."""

    model_name: str = "base"

    @abstractmethod
    def transcribe(self, audio_filepath: str, language_hint: str = "hi") -> dict[str, Any]:
        """Transcribe audio_filepath and return canonical adapter result dict."""


class Qwen3ASRAdapter(SttModelAdapter):
    """Adapter for Qwen3-ASR (local CPU probe via qwen_asr or transformers)."""

    model_name: str = "qwen3_asr"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-ASR-0.6B",
        local_files_only: bool = True,
        allow_download: bool = False,
    ) -> None:
        self.model_id = model_id
        self.local_files_only = local_files_only and not allow_download
        self._cached_backend: Any = None
        self._backend_kind: str | None = None

    def transcribe(self, audio_filepath: str, language_hint: str = "hi") -> dict[str, Any]:
        has_qwen_asr = _module_available("qwen_asr")
        has_transformers = _module_available("transformers")

        if not has_qwen_asr and not has_transformers:
            return make_adapter_result(
                model=self.model_name,
                transcript=None,
                measurement_status="runtime_unavailable_local_cpu",
                detail="Neither 'qwen_asr' nor 'transformers' is installed on local CPU.",
                confidence=None,
            )

        if has_qwen_asr:
            if self._cached_backend is None and self.local_files_only and not _is_hf_model_cached(self.model_id):
                return make_adapter_result(
                    model=self.model_name,
                    transcript=None,
                    measurement_status="runtime_unavailable_local_cpu",
                    detail=(
                        f"'{self.model_id}' is not cached locally for local CPU "
                        f"qwen_asr inference (local_files_only=True)."
                    ),
                    confidence=None,
                )
            try:
                qwen_mod = sys.modules.get("qwen_asr") or importlib.import_module("qwen_asr")
                if not Path(audio_filepath).is_file():
                    return make_adapter_result(
                        model=self.model_name,
                        transcript=None,
                        measurement_status="runtime_unavailable_local_cpu",
                        detail=f"Audio file not found: {audio_filepath}",
                        confidence=None,
                    )
                if self._cached_backend is None:
                    model_cls = getattr(qwen_mod, "Qwen3ASRModel")
                    self._cached_backend = model_cls.from_pretrained(
                        self.model_id,
                        device_map="cpu",
                    )
                    self._backend_kind = "qwen_asr"
                lang = "Hindi" if language_hint.startswith("hi") else None
                outputs = self._cached_backend.transcribe(audio=audio_filepath, language=lang)
                text = ""
                if outputs:
                    first = outputs[0]
                    text = str(getattr(first, "text", first) or "").strip()
                return make_adapter_result(
                    model=self.model_name,
                    transcript=text,
                    measurement_status="measured_local_cpu",
                    detail=f"Measured on local CPU via qwen_asr ({self.model_id}).",
                    confidence=None,
                )
            except Exception as exc:  # pragma: no cover - defensive runtime fallback
                return make_adapter_result(
                    model=self.model_name,
                    transcript=None,
                    measurement_status="runtime_unavailable_local_cpu",
                    detail=f"qwen_asr CPU inference failed for {self.model_id}: {type(exc).__name__}: {exc}",
                    confidence=None,
                )

        # Fallback probe via transformers
        if self.local_files_only and not _is_hf_model_cached(self.model_id):
            return make_adapter_result(
                model=self.model_name,
                transcript=None,
                measurement_status="runtime_unavailable_local_cpu",
                detail=(
                    f"'qwen_asr' is not installed and '{self.model_id}' is not cached locally "
                    f"for local CPU transformers inference (local_files_only=True)."
                ),
                confidence=None,
            )

        try:
            transformers_mod = sys.modules.get("transformers") or importlib.import_module(
                "transformers"
            )
            if not Path(audio_filepath).is_file():
                return make_adapter_result(
                    model=self.model_name,
                    transcript=None,
                    measurement_status="runtime_unavailable_local_cpu",
                    detail=f"Audio file not found: {audio_filepath}",
                    confidence=None,
                )

            if self._cached_backend is None:
                auto_config = getattr(transformers_mod, "AutoConfig", None)
                auto_proc = getattr(transformers_mod, "AutoProcessor", None)
                auto_model = getattr(transformers_mod, "AutoModelForSpeechSeq2Seq", None)
                if auto_config is None or auto_proc is None or auto_model is None:
                    raise RuntimeError("transformers missing AutoConfig/AutoProcessor/AutoModelForSpeechSeq2Seq")
                cfg = auto_config.from_pretrained(
                    self.model_id, local_files_only=self.local_files_only
                )
                processor = auto_proc.from_pretrained(
                    self.model_id, local_files_only=self.local_files_only
                )
                model_obj = auto_model.from_pretrained(
                    self.model_id, local_files_only=self.local_files_only
                )
                self._cached_backend = (cfg, processor, model_obj)
                self._backend_kind = "transformers"

            _, processor, model_obj = self._cached_backend
            samples, sr = _read_wav_mono_float32(audio_filepath)
            inputs = processor(samples, sampling_rate=sr, return_tensors="pt")
            generated_ids = model_obj.generate(**inputs)
            decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)
            text = str(decoded[0]).strip() if decoded else ""
            return make_adapter_result(
                model=self.model_name,
                transcript=text,
                measurement_status="measured_local_cpu",
                detail=f"Measured on local CPU via transformers ({self.model_id}).",
                confidence=None,
            )
        except Exception as exc:
            return make_adapter_result(
                model=self.model_name,
                transcript=None,
                measurement_status="runtime_unavailable_local_cpu",
                detail=(
                    f"Qwen3-ASR local CPU runtime unavailable via transformers "
                    f"({self.model_id}): {type(exc).__name__}: {exc}"
                ),
                confidence=None,
            )


class IndicConformerAdapter(SttModelAdapter):
    """Adapter for AI4Bharat IndicConformer (checks HF_TOKEN + NeMo runtime)."""

    model_name: str = "indicconformer"

    def __init__(
        self,
        model_id: str = "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
        local_model_path: str | None = None,
        decoder: str = "ctc",
    ) -> None:
        self.model_id = model_id
        self.local_model_path = local_model_path
        self.decoder = decoder
        self._cached_model: Any = None

    def transcribe(self, audio_filepath: str, language_hint: str = "hi") -> dict[str, Any]:
        has_local_ckpt = bool(self.local_model_path and Path(self.local_model_path).is_file())
        token = get_hf_token()
        if not has_local_ckpt and not token:
            return make_adapter_result(
                model=self.model_name,
                transcript=None,
                measurement_status="auth_required_gated",
                detail=(
                    f"HF_TOKEN is not configured for gated model '{self.model_id}' "
                    f"(HF account Shankar1162)."
                ),
                confidence=None,
            )

        has_nemo = _module_available("nemo")
        if not has_nemo:
            return make_adapter_result(
                model=self.model_name,
                transcript=None,
                measurement_status="runtime_unavailable_local_cpu",
                detail="NeMo runtime ('nemo') is not installed on local CPU.",
                confidence=None,
            )

        if not Path(audio_filepath).is_file():
            return make_adapter_result(
                model=self.model_name,
                transcript=None,
                measurement_status="runtime_unavailable_local_cpu",
                detail=f"Audio file not found: {audio_filepath}",
                confidence=None,
            )

        try:
            nemo_asr = sys.modules.get("nemo.collections.asr") or importlib.import_module(
                "nemo.collections.asr"
            )
            if self._cached_model is None:
                asr_model_cls = nemo_asr.models.ASRModel
                if has_local_ckpt:
                    self._cached_model = asr_model_cls.restore_from(
                        restore_path=self.local_model_path
                    )
                else:
                    self._cached_model = asr_model_cls.from_pretrained(self.model_id)
                if hasattr(self._cached_model, "cur_decoder"):
                    self._cached_model.cur_decoder = self.decoder

            lang_id = "hi" if language_hint.startswith("hi") else language_hint
            preds = self._cached_model.transcribe(
                [audio_filepath], batch_size=1, language_id=lang_id
            )
            text = ""
            if preds:
                first = preds[0]
                if isinstance(first, (list, tuple)):
                    first = first[0] if first else ""
                text = str(getattr(first, "text", first) or "").strip()
            return make_adapter_result(
                model=self.model_name,
                transcript=text,
                measurement_status="measured_local_cpu",
                detail=f"Measured on local CPU via NeMo ({self.model_id}).",
                confidence=None,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            low = err_msg.lower()
            if "401" in low or "403" in low or "gated" in low or "unauthorized" in low:
                return make_adapter_result(
                    model=self.model_name,
                    transcript=None,
                    measurement_status="auth_required_gated",
                    detail=f"Gated HF auth failure for '{self.model_id}': {err_msg}",
                    confidence=None,
                )
            return make_adapter_result(
                model=self.model_name,
                transcript=None,
                measurement_status="runtime_unavailable_local_cpu",
                detail=f"IndicConformer NeMo CPU inference failed: {err_msg}",
                confidence=None,
            )


class StubSttAdapter(SttModelAdapter):
    """Injectable deterministic dry-run stub adapter for offline verification."""

    def __init__(
        self,
        model_name: str,
        responses: dict[str, str | None] | Callable[[str, str], str | None] | None = None,
        default_transcript: str | None = None,
        confidence: float | None = 0.9,
        measurement_status: str = "dry_run_stub",
        detail: str = "Deterministic dry_run_stub adapter output.",
    ) -> None:
        if measurement_status not in MEASUREMENT_STATUSES:
            raise ValueError(f"Invalid measurement_status: {measurement_status}")
        self.model_name = model_name
        self.responses = responses
        self.default_transcript = default_transcript
        self.confidence = confidence
        self.measurement_status = measurement_status
        self.detail = detail

    def transcribe(self, audio_filepath: str, language_hint: str = "hi") -> dict[str, Any]:
        transcript = self.default_transcript
        if callable(self.responses):
            transcript = self.responses(audio_filepath, language_hint)
        elif isinstance(self.responses, dict):
            path_obj = Path(audio_filepath)
            for key in (audio_filepath, path_obj.name, path_obj.stem):
                if key in self.responses:
                    transcript = self.responses[key]
                    break
        return make_adapter_result(
            model=self.model_name,
            transcript=transcript,
            measurement_status=self.measurement_status,
            detail=self.detail,
            confidence=self.confidence,
        )
