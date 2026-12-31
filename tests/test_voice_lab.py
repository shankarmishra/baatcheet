from __future__ import annotations

import json
import threading
import urllib.request

from baatcheet_lab.voice_lab_server import (
    detect_language,
    make_handler,
    score_transcript_pair,
)
from http.server import ThreadingHTTPServer


def test_detect_language_auto_switches() -> None:
    assert detect_language("कल सुबह छह बजे का alarm")["code"] == "hi-en"
    assert detect_language("मुझे मदद चाहिए")["code"] == "hi"
    assert detect_language("yaar torch on karo")["code"] == "hi-en"
    assert detect_language("Please lower the volume")["code"] == "en"


def test_score_transcript_pair() -> None:
    res = score_transcript_pair("मुझे meeting cancel करनी है", "मुझे meeting cancel करनी है")
    assert res["word_accuracy_pct"] == 100.0
    assert res["wer"] == 0.0


def test_voice_lab_http_endpoints() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
        assert st["private_ownership"] is True
        assert st["m9_public_release"] is False

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/tts/normalize",
            data=json.dumps({"text": "₹1,25,000 ka UPI payment kal 10:30 baje Dr. Sharma ko bheja"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            norm = json.loads(r.read().decode("utf-8"))
        assert "एक लाख पच्चीस हज़ार रुपये का" in norm["normalized_text"]
        assert "साढ़े दस बजे" in norm["normalized_text"]
        assert "भेजा" in norm["normalized_text"]
        assert norm["detected_language"]["code"] == "hi-en"
    finally:
        server.shutdown()
        server.server_close()
