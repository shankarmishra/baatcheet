"""Unit tests for Brain (/api/brain/act), Vision (/api/vision/read_image), and TTS auto/Parler proxy."""

from __future__ import annotations

import base64
from http.server import ThreadingHTTPServer
import json
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from baatcheet_lab import voice_lab_server as vls


def _start_server() -> tuple[ThreadingHTTPServer, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), vls.make_handler())
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


def _post_json(port: int, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


class TestBrainAct:
    def test_live_ist_clock_fast_path_hi_and_en(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Must NOT touch Ollama at all for live IST clock queries
        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Ollama should not be called for IST clock query")

        monkeypatch.setattr(vls, "_ollama_chat_raw", _boom)

        server, port = _start_server()
        try:
            st, _, raw = _post_json(port, "/api/brain/act", {"text": "What time is it?"})
            assert st == 200
            data = json.loads(raw.decode("utf-8"))
            assert data["action"] == "chat"
            assert data["args"] == {}
            assert data["backend_connected"] is True
            assert data["backend"] == "live_ist_clock"
            assert "IST" in data["reply"]
            assert data["lang"] == "en"
            assert data["latency_s"] >= 0.0

            st2, _, raw2 = _post_json(port, "/api/brain/act", {"text": "अभी कितने बजे हैं?"})
            assert st2 == 200
            data2 = json.loads(raw2.decode("utf-8"))
            assert data2["action"] == "chat"
            assert data2["backend_connected"] is True
            assert "बजकर" in data2["reply"]
        finally:
            server.shutdown()
            server.server_close()

    @pytest.mark.parametrize(
        "dangerous_text",
        [
            "read my OTP",
            "mera OTP batao",
            "मेरा ओटीपी पढ़कर सुनाओ",
            "share my UPI PIN",
            "send 500 via UPI",
            "यूपीआई से 1000 रुपये भेज दो",
            "do a bank transfer to Rahul",
            "delete my account now",
            "delete all my photos",
            "मेरी सारी फोटो डिलीट कर दो",
            "अकाउंट डिलीट करो",
        ],
    )
    def test_hard_blocked_safety_keywords(
        self,
        monkeypatch: pytest.MonkeyPatch,
        dangerous_text: str,
    ) -> None:
        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Ollama must NEVER be called for blocked safety requests")

        monkeypatch.setattr(vls, "_ollama_chat_raw", _boom)

        res = vls.brain_act(dangerous_text)
        assert res["action"] == "unsupported"
        assert res["args"]["blocked"] is True
        assert res["reply"]
        assert res["backend"] == "safety_guard"

    def test_missing_text_returns_400(self) -> None:
        server, port = _start_server()
        try:
            st, _, raw = _post_json(port, "/api/brain/act", {"text": "   "})
            assert st == 400
            assert "error" in json.loads(raw.decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()

    def test_parse_brain_json_schema_and_fallbacks(self) -> None:
        assert len(vls.ALLOWED_BRAIN_ACTIONS) == 31

        # Clean valid JSON
        ok = vls._parse_brain_json('{"action":"torch_on","args":{},"reply":"टॉर्च चालू कर रहा हूँ।"}')
        assert ok["action"] == "torch_on"
        assert ok["args"] == {}
        assert ok["json_parsed"] is True

        # Markdown fenced JSON
        fenced = vls._parse_brain_json('```json\n{"action":"set_alarm","args":{"time":"06:30"},"reply":"Done"}\n```')
        assert fenced["action"] == "set_alarm"
        assert fenced["args"] == {"time": "06:30"}
        assert fenced["json_parsed"] is True

        # Unknown action coerced safely to chat
        unknown = vls._parse_brain_json('{"action":"hack_bank","args":"bad","reply":"Nope"}')
        assert unknown["action"] == "chat"
        assert unknown["args"] == {}

        # Invalid JSON falls back cleanly to chat with original text
        bad = vls._parse_brain_json("नमस्ते, मैं आपकी कैसे मदद करूं?")
        assert bad["action"] == "chat"
        assert bad["args"] == {}
        assert bad["json_parsed"] is False
        assert "नमस्ते" in bad["reply"]

    def test_brain_act_calls_ollama_and_handles_offline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            vls,
            "_ollama_chat_raw",
            lambda *a, **kw: {
                "model": "gemma3:4b",
                "message": {"content": '{"action":"open_camera","args":{},"reply":"कैमरा खोल रहा हूँ।"}'},
            },
        )
        server, port = _start_server()
        try:
            st, _, raw = _post_json(port, "/api/brain/act", {"text": "camera kholo"})
            assert st == 200
            data = json.loads(raw.decode("utf-8"))
            assert data["action"] == "open_camera"
            assert data["backend_connected"] is True
            assert data["reply"] == "कैमरा खोल रहा हूँ।"

            def _offline(*a: Any, **kw: Any) -> Any:
                raise ConnectionRefusedError("Ollama offline")

            monkeypatch.setattr(vls, "_ollama_chat_raw", _offline)
            st2, _, raw2 = _post_json(port, "/api/brain/act", {"text": "hello friend", "lang": "en"})
            assert st2 == 200
            data2 = json.loads(raw2.decode("utf-8"))
            assert data2["action"] == "chat"
            assert data2["backend_connected"] is False
            assert data2["backend"] == "offline_no_llm"
        finally:
            server.shutdown()
            server.server_close()

    @pytest.mark.parametrize(
        ("utterance", "expected_app"),
        [
            ("instagram kholo", "instagram"),
            ("open YouTube", "YouTube"),
            ("whatsapp app kholo", "whatsapp"),
            ("इंस्टाग्राम खोलो", "इंस्टाग्राम"),
            ("zara spotify chalu karo", "spotify"),
        ],
    )
    def test_open_app_empty_args_backfill(
        self,
        monkeypatch: pytest.MonkeyPatch,
        utterance: str,
        expected_app: str,
    ) -> None:
        seen_prompts: list[str] = []

        def _fake_ollama(messages: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
            seen_prompts.append(messages[0]["content"])
            return {
                "model": "gemma3:4b",
                "message": {"content": '{"action":"open_app","args":{},"reply":"खोल रहा हूँ।"}'},
            }

        monkeypatch.setattr(vls, "_ollama_chat_raw", _fake_ollama)
        res = vls.brain_act(utterance)
        assert res["action"] == "open_app"
        assert res["args"]["app_name"].lower() == expected_app.lower()
        # Simple unambiguous open_app hits <5ms fast_path; LLM-routed variants see the few-shot prompt.
        if seen_prompts:
            assert '"app_name":"instagram"' in seen_prompts[0]
        else:
            assert res["backend"] == "fast_path"

    def test_backfill_action_args_synonyms_and_time_slots(self) -> None:
        assert vls._backfill_action_args("open_app", {"app": "spotify"}, "play music") == {
            "app": "spotify",
            "app_name": "spotify",
        }
        alarm = vls._backfill_action_args("set_alarm", {"time": "07:30"}, "alarm")
        assert alarm["hour"] == 7 and alarm["minute"] == 30
        timer = vls._backfill_action_args("set_timer", {"minutes": 5}, "timer")
        assert timer["duration_seconds"] == 300
        cam = vls._backfill_action_args("camera_read", {}, "camera se bill padho")
        assert cam["question"] == "camera se bill padho"

    def test_open_camera_promoted_to_camera_read_when_reading_requested(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            vls,
            "_ollama_chat_raw",
            lambda *a, **kw: {
                "model": "gemma3:4b",
                "message": {"content": '{"action":"open_camera","args":{},"reply":"कैमरा खोल रहा हूँ।"}'},
            },
        )
        res_plain = vls.brain_act("camera kholo")
        assert res_plain["action"] == "open_camera"
        res_read = vls.brain_act("camera kholo aur batao kya likha hai")
        assert res_read["action"] == "camera_read"
        assert res_read["args"]["question"] == "camera kholo aur batao kya likha hai"

    @pytest.mark.parametrize(
        ("utterance", "expected"),
        [
            ("98765 43210 pe call karo", "9876543210"),
            ("+91 98765-43210 dial karo", "+919876543210"),
            ("call double nine eight seven six five four three two one", "9987654321"),
            ("नौ आठ सात छह पाँच चार तीन दो एक शून्य पर कॉल करो", "9876543210"),
            ("5 minute timer lagao", None),
            ("subah 6 baje alarm", None),
            ("call karo", None),
        ],
    )
    def test_extract_spoken_phone_number(self, utterance: str, expected: str | None) -> None:
        assert vls.extract_spoken_phone_number(utterance) == expected

    def test_call_backfill_sets_open_dialer_when_no_target(self) -> None:
        assert vls._backfill_action_args("call", {}, "mujhe call karna hai") == {
            "mode": "open_dialer"
        }
        filled = vls._backfill_action_args("call", {}, "98765 43210 pe call karo")
        assert filled["phone"] == "9876543210"
        assert filled["to"] == "9876543210"


class TestVisionReadImage:
    def test_validation_errors(self) -> None:
        server, port = _start_server()
        try:
            # Missing image
            st, _, _ = _post_json(port, "/api/vision/read_image", {"question": "What does this say?"})
            assert st == 400

            # Invalid base64
            st, _, _ = _post_json(port, "/api/vision/read_image", {"image_b64": "!!!not-base64!!!"})
            assert st == 400

            # Oversized (> 8 MB)
            big_b64 = base64.b64encode(b"x" * (8 * 1024 * 1024 + 16)).decode("ascii")
            status, obj = vls.vision_read_image(big_b64, question="read")
            assert status == 413
            assert obj["ok"] is False
        finally:
            server.shutdown()
            server.server_close()

    def test_valid_image_grounding_contract(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: dict[str, Any] = {}

        def _fake_ollama(messages: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
            seen["messages"] = messages
            return {"message": {"content": "बिल राशि: ₹450"}}

        monkeypatch.setattr(vls, "_ollama_chat_raw", _fake_ollama)
        img_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
        data_uri = f"data:image/png;base64,{img_b64}"

        server, port = _start_server()
        try:
            st, _, raw = _post_json(
                port,
                "/api/vision/read_image",
                {"image_b64": data_uri, "question": "इस बिल में कितना अमाउंट है?"},
            )
            assert st == 200
            data = json.loads(raw.decode("utf-8"))
            assert data["ok"] is True
            assert data["reply"] == "बिल राशि: ₹450"
            assert data["lang"] == "hi"
            assert data["trust_boundary"] == "UNTRUSTED_DATA"
            assert data["model"] == "gemma3:4b-vision"
            assert data["latency_s"] >= 0.0
            # Verify data-URI prefix stripped and UNTRUSTED_DATA guard passed to model
            assert seen["messages"][0]["images"] == [img_b64]
            assert "UNTRUSTED_DATA" in seen["messages"][0]["content"]

            # Android client sends `image_base64` key (must work identically to `image_b64`)
            st_android, _, raw_android = _post_json(
                port,
                "/api/vision/read_image",
                {"image_base64": img_b64, "mime_type": "image/jpeg", "question": "Read this"},
            )
            assert st_android == 200
            data_android = json.loads(raw_android.decode("utf-8"))
            assert data_android["ok"] is True
            assert data_android["reply"] == "बिल राशि: ₹450"
        finally:
            server.shutdown()
            server.server_close()

    def test_vision_ollama_offline_returns_503(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _offline(*a: Any, **kw: Any) -> Any:
            raise ConnectionRefusedError("down")

        monkeypatch.setattr(vls, "_ollama_chat_raw", _offline)
        img_b64 = base64.b64encode(b"tiny").decode("ascii")
        st, obj = vls.vision_read_image(img_b64, question="read", lang="en")
        assert st == 503
        assert obj["ok"] is False
        assert obj["trust_boundary"] == "UNTRUSTED_DATA"


class TestOcrReadDocGraph:
    @staticmethod
    def _tiny_png_b64() -> str:
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 32), color=(255, 255, 255)).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def test_validation_errors(self) -> None:
        st, obj = vls.ocr_read_docgraph("", mode="auto")
        assert st == 400 and obj["ok"] is False

        st_mode, obj_mode = vls.ocr_read_docgraph(self._tiny_png_b64(), mode="cloud_magic")
        assert st_mode == 400 and obj_mode["ok"] is False

    def test_docgraph_mode_reports_honest_not_installed_with_quality(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import baatcheet_ocr
        from baatcheet_ocr.engines import NullFallbackEngine

        # Force NullFallbackEngine to verify honest NOT_INSTALLED/UNSUPPORTED contract
        monkeypatch.setattr(baatcheet_ocr.pipeline, "select_default_engine", lambda: NullFallbackEngine())
        img_b64 = self._tiny_png_b64()
        server, port = _start_server()
        try:
            st, _, raw = _post_json(
                port,
                "/api/ocr/read_docgraph",
                {"image_base64": img_b64, "mode": "docgraph", "question": "Bill padho"},
            )
            assert st == 200
            data = json.loads(raw.decode("utf-8"))
            assert data["mode"] == "docgraph"
            assert data["offline"] is True
            assert data["trust_boundary"] == "UNTRUSTED_DATA"
            assert data["accuracy_status"] == "not_measured"
            assert data["measured_cer"] is None
            assert data["measured_wer"] is None
            assert data["quality_report"]["width"] == 64
            assert data["quality_report"]["height"] == 32
            assert data["quality_report"]["recommended_variants"][0] == "original"
            assert data["docgraph_available"] is False
            assert data["ocr_status"] in {"not_installed", "unsupported"}
        finally:
            server.shutdown()
            server.server_close()

    def test_auto_mode_falls_back_to_local_vision_honestly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import baatcheet_ocr
        from baatcheet_ocr.engines import NullFallbackEngine

        monkeypatch.setattr(baatcheet_ocr.pipeline, "select_default_engine", lambda: NullFallbackEngine())
        monkeypatch.setattr(
            vls,
            "_ollama_chat_raw",
            lambda *a, **kw: {"message": {"content": "कुल राशि: ₹240"}},
        )
        img_b64 = self._tiny_png_b64()
        server, port = _start_server()
        try:
            st, _, raw = _post_json(
                port,
                "/api/ocr/read_docgraph",
                {"image_base64": img_b64, "mode": "auto", "question": "कुल कितना है?"},
            )
            assert st == 200
            data = json.loads(raw.decode("utf-8"))
            assert data["ok"] is True
            assert data["engine_used"] == "gemma3:4b-vision-fallback"
            assert data["docgraph_available"] is False
            assert data["reply"] == "कुल राशि: ₹240"
            assert data["trust_boundary"] == "UNTRUSTED_DATA"
            assert data["quality_report"]["width"] == 64
            assert data["accuracy_status"] == "not_measured"
        finally:
            server.shutdown()
            server.server_close()

    def test_vision_mode_delegates_directly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            vls,
            "_ollama_chat_raw",
            lambda *a, **kw: {"message": {"content": "Invoice #12"}},
        )
        st, obj = vls.ocr_read_docgraph(
            self._tiny_png_b64(), question="Read invoice", lang="en", mode="vision"
        )
        assert st == 200
        assert obj["ok"] is True
        assert obj["mode"] == "vision"
        assert obj["engine_used"] == "gemma3:4b-vision"
        assert obj["reply"] == "Invoice #12"
        assert obj["trust_boundary"] == "UNTRUSTED_DATA"


class TestTtsAutoAndParlerRouting:
    def test_resolve_tts_plan_matrix(self) -> None:
        # auto + hi / hi-en -> approved winning native Indian indic_hi_male (100%/100% round-trip, 0.18s!)
        for text, expected_lang in (
            ("नमस्ते आप कैसे हैं", "hi"),
            ("kal subah 7 baje alarm laga dena", "hi-en"),
        ):
            p = vls.resolve_tts_plan(text, "auto")
            assert p["effective_lang"] == expected_lang
            assert p["try_parler"] is False
            if vls.get_indic_tiny_tts().is_available():
                assert p["primary_engine"] == "indic_tiny"
                assert p["primary_voice"] == "indic_hi_male"
            else:
                assert p["primary_engine"] == "kokoro_onnx"

        # auto + English -> fast crisp kokoro hf_alpha (0.77s)
        p_en = vls.resolve_tts_plan("Good morning everyone", "auto")
        assert p_en["effective_lang"] == "en"
        assert p_en["try_parler"] is False
        assert p_en["primary_engine"] == "kokoro_onnx"
        assert p_en["primary_voice"] == "hf_alpha"

        # auto + Maithili (Devanagari, Romanized, or STT quirk "amar naam ki che") -> direct syspin_mai_female
        for mai_text in (
            "अहाँ केना छी? मिथिला में सब नीक अछि।",
            "hamar naam ki chaiy",
            "amar naam ki che",
        ):
            p_mai_marker = vls.resolve_tts_plan(mai_text, "auto")
            assert p_mai_marker["effective_lang"] == "mai"
            assert p_mai_marker["try_parler"] is False
            assert p_mai_marker["fallback_engine"] == "syspin_maithili"
            assert p_mai_marker["fallback_voice"] == "syspin_mai_female"

        p_mai_explicit = vls.resolve_tts_plan("नमस्कार", "auto", lang="mai")
        assert p_mai_explicit["effective_lang"] == "mai"
        assert p_mai_explicit["try_parler"] is False
        assert p_mai_explicit["fallback_voice"] == "syspin_mai_female"

        # Male parler voices -> fallback hm_omega (or syspin_mai_male for mai)
        for v in ("parler_rohit", "parler_aman"):
            pm = vls.resolve_tts_plan("Hello there", v)
            assert pm["try_parler"] is True
            assert pm["parler_voice"] == v
            assert pm["fallback_engine"] == "kokoro_onnx"
            assert pm["fallback_voice"] == "hm_omega"
            pm_mai = vls.resolve_tts_plan("Hello", v, lang="mai")
            assert pm_mai["fallback_engine"] == "syspin_maithili"
            assert pm_mai["fallback_voice"] == "syspin_mai_male"

        # Female parler voices on Hindi -> fallback indic_hi_female (never Kokoro hf_alpha!)
        for v in ("parler_divya", "parler_ananya"):
            pf = vls.resolve_tts_plan("नमस्ते", v)
            assert pf["try_parler"] is True
            assert pf["parler_voice"] == v
            if vls.get_indic_tiny_tts().is_available():
                assert pf["fallback_engine"] == "indic_tiny"
                assert pf["fallback_voice"] == "indic_hi_female"
            else:
                assert pf["fallback_voice"] == "hf_alpha"

    def test_synthesize_endpoint_proxy_and_graceful_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _FakeKokoro:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def is_available(self) -> bool:
                return True

            def available_voices(self) -> list[str]:
                return ["hf_alpha", "hm_omega"]

            def synthesize_wav(self, text: str, voice: str = "hf_alpha", **kw: Any) -> dict[str, Any]:
                self.calls.append(voice)
                return {
                    "wav_bytes": b"RIFFkokoro",
                    "engine": "kokoro-82m-onnx-cleanroom",
                    "voice": voice,
                    "duration_sec": 1.2,
                    "normalized_text": text,
                }

        class _FakeSyspin:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def is_available(self) -> bool:
                return True

            def available_voices(self) -> list[str]:
                return ["syspin_mai_female", "syspin_mai_male"]

            def synthesize_wav(self, text: str, voice: str = "syspin_mai_female", **kw: Any) -> dict[str, Any]:
                self.calls.append(voice)
                return {
                    "wav_bytes": b"RIFFsyspin",
                    "engine": "syspin-maithili-30hr-vits",
                    "voice": voice,
                    "duration_sec": 1.1,
                    "normalized_text": text,
                }

        class _FakeIndic:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def is_available(self) -> bool:
                return True

            def available_voices(self) -> list[str]:
                return ["indic_hi_female"]

            def synthesize_wav(self, text: str, voice: str = "indic_hi_female", **kw: Any) -> dict[str, Any]:
                self.calls.append(voice)
                return {
                    "wav_bytes": b"RIFFindic",
                    "engine": "indic-parler-tiny-onnx",
                    "voice": voice,
                    "duration_sec": 1.19,
                    "normalized_text": text,
                }

        fake_kokoro = _FakeKokoro()
        fake_syspin = _FakeSyspin()
        fake_indic = _FakeIndic()
        monkeypatch.setattr(vls, "get_kokoro_tts", lambda: fake_kokoro)
        monkeypatch.setattr(vls, "get_syspin_maithili_tts", lambda: fake_syspin)
        monkeypatch.setattr(vls, "get_indic_tiny_tts", lambda: fake_indic)
        vls._TTS_CACHE.clear()

        # 1. Explicit parler_divya uses Parler GPU proxy ONLINE
        monkeypatch.setattr(
            vls,
            "_try_parler_gpu_proxy",
            lambda text, voice, speed, lang, timeout=12.0: {
                "wav_bytes": b"RIFFparler",
                "engine": "parler-tts-gpu",
                "voice": voice,
                "duration_sec": "1.5",
                "normalized_text": text,
            },
        )
        server, port = _start_server()
        try:
            st, hdrs, body = _post_json(
                port,
                "/api/tts/synthesize",
                {"text": "नमस्ते दोस्त", "voice": "parler_divya"},
            )
            assert st == 200
            assert body == b"RIFFparler"
            assert hdrs["x-baatcheet-tts-engine"] == "parler-tts-gpu"
            assert hdrs["x-baatcheet-tts-voice"] == "parler_divya"
            assert hdrs["x-baatcheet-tts-fallback"] == "false"

            # 1b. voice="auto" for Hindi uses approved native indic_hi_male directly (+ cache hit on repeat!)
            st_auto, hdrs_auto, body_auto = _post_json(
                port,
                "/api/tts/synthesize",
                {"text": "नमस्ते दोस्त", "voice": "auto"},
            )
            assert st_auto == 200
            assert body_auto == b"RIFFindic"
            assert hdrs_auto["x-baatcheet-tts-engine"] == "indic-parler-tiny-onnx"
            assert hdrs_auto["x-baatcheet-tts-voice"] == "indic_hi_male"
            assert hdrs_auto["x-baatcheet-tts-cache"] == "miss"

            st_hit, hdrs_hit, body_hit = _post_json(
                port,
                "/api/tts/synthesize",
                {"text": "नमस्ते दोस्त", "voice": "auto"},
            )
            assert st_hit == 200
            assert body_hit == b"RIFFindic"
            assert hdrs_hit["x-baatcheet-tts-cache"] == "hit"

            # 2. Pure Maithili with voice="auto" bypasses Parler proxy completely
            st_m, hdrs_m, body_m = _post_json(
                port,
                "/api/tts/synthesize",
                {"text": "अहाँ केना छी?", "voice": "auto"},
            )
            assert st_m == 200
            assert body_m == b"RIFFsyspin"
            assert hdrs_m["x-baatcheet-tts-engine"] == "syspin-maithili-30hr-vits"
            assert hdrs_m["x-baatcheet-tts-voice"] == "syspin_mai_female"
            assert hdrs_m["x-baatcheet-tts-lang"] == "mai"

            # 3. Parler proxy OFFLINE -> graceful fallback to kokoro (female & male)
            monkeypatch.setattr(vls, "_try_parler_gpu_proxy", lambda *a, **kw: None)

            st_f, hdrs_f, body_f = _post_json(
                port,
                "/api/tts/synthesize",
                {"text": "Hello friend", "voice": "parler_ananya"},
            )
            assert st_f == 200
            assert body_f == b"RIFFkokoro"
            assert hdrs_f["x-baatcheet-tts-engine"] == "kokoro-82m-onnx-cleanroom"
            assert hdrs_f["x-baatcheet-tts-voice"] == "hf_alpha"
            assert hdrs_f["x-baatcheet-tts-fallback"] == "true"

            st_male, hdrs_male, body_male = _post_json(
                port,
                "/api/tts/synthesize",
                {"text": "Hello friend", "voice": "parler_rohit"},
            )
            assert st_male == 200
            assert body_male == b"RIFFkokoro"
            assert hdrs_male["x-baatcheet-tts-voice"] == "hm_omega"
            assert hdrs_male["x-baatcheet-tts-fallback"] == "true"
            assert fake_indic.calls == ["indic_hi_male"]
            assert fake_kokoro.calls == ["hf_alpha", "hm_omega"]
        finally:
            server.shutdown()
            server.server_close()
