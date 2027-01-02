"""PaddleOCR-VL-1.8-GGUF (0.9B, Apache-2.0, OmniDocBench v1.6 = 97.44) client.

Connects to a local offline `llama-server` serving `PaddleOCR-VL-1.8-GGUF.gguf`
+ `PaddleOCR-VL-1.8-GGUF-mmproj.gguf` on `http://127.0.0.1:8118`.

Zero cloud calls, zero API cost, 100% private localhost.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_VL_URL = "http://127.0.0.1:8118"
DEFAULT_VL_MODEL = "PaddleOCR-VL-1.8-0.9B"


class PaddleOcrVl18Client:
    """Thin HTTP client for local `llama-server` running PaddleOCR-VL-1.8-0.9B."""

    def __init__(self, base_url: str = DEFAULT_VL_URL, model_alias: str = DEFAULT_VL_MODEL) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_alias = model_alias

    def is_available(self, timeout_s: float = 1.5) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=timeout_s) as r:
                return r.status == 200
        except Exception:
            return False

    def recognize_image_bytes(
        self,
        image_bytes: bytes,
        *,
        mime: str = "image/jpeg",
        prompt: str = "OCR:",
        max_tokens: int = 512,
        timeout_s: float = 180.0,
    ) -> dict[str, Any]:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        payload = {
            "model": self.model_alias,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        t0 = time.perf_counter()
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            resp = json.loads(r.read().decode("utf-8"))
        latency_s = round(time.perf_counter() - t0, 2)
        text = str(resp["choices"][0]["message"]["content"] or "").strip()
        return {
            "engine": "paddleocr_vl_18_gguf",
            "model": self.model_alias,
            "license": "Apache-2.0",
            "offline": True,
            "prompt": prompt,
            "text": text,
            "latency_s": latency_s,
            "rupee_count": text.count("₹"),
        }

    def recognize_file(self, image_path: Path, *, prompt: str = "OCR:", max_tokens: int = 512) -> dict[str, Any]:
        ext = image_path.suffix.lower().lstrip(".")
        mime = "image/png" if ext == "png" else "image/jpeg"
        return self.recognize_image_bytes(image_path.read_bytes(), mime=mime, prompt=prompt, max_tokens=max_tokens)


def should_escalate_to_vl(doc_result: dict[str, Any]) -> tuple[bool, list[str]]:
    """Deterministic Stage-4 escalation gate (FAST mode -> Precision Vision-OCR)."""
    reasons: list[str] = []
    ver = doc_result.get("verifiers") or {}
    if ver.get("gstin_status") == "review":
        reasons.append("gstin_review")
    if ver.get("math_status") == "review":
        reasons.append("math_review")
    if int(ver.get("rupee_confusion_suspects") or 0) > 0:
        reasons.append("rupee_confusion_suspect")
    avg_conf = doc_result.get("avg_confidence")
    if avg_conf is not None and float(avg_conf) < 0.85:
        reasons.append("low_ocr_confidence")
    if int(doc_result.get("tables_count") or 0) > 0:
        reasons.append("table_structure_present")
    return bool(reasons), reasons
