"""One-command live verifier for Baatcheet V3 Android phone + LAN Voice Lab + TTS DPO progress."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

DEFAULT_DEVICE = "adb-067953119F124857-rl4fxt._adb-tls-connect._tcp"
DEFAULT_LAB_URL = "http://192.168.1.22:8787"
PKG = "com.baatcheet.assistant"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str], timeout: int = 12) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
        return proc.returncode, (proc.stdout + proc.stderr).strip()
    except Exception as exc:
        return 1, str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify live Baatcheet V3 phone & Voice Lab health.")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--lab-url", default=DEFAULT_LAB_URL)
    args = parser.parse_args()

    results: dict[str, object] = {}
    ok = True

    # 1) ADB device connected
    rc, devs = _run(["adb", "devices"])
    connected = rc == 0 and args.device in devs and "device" in devs
    results["adb_connected"] = connected
    ok = ok and connected

    # 2) App process alive + crash scan
    if connected:
        _, pid_out = _run(["adb", "-s", args.device, "shell", "pidof", PKG])
        results["app_pid"] = pid_out.strip() or None
        ok = ok and bool(pid_out.strip())
        _, log_out = _run(["adb", "-s", args.device, "logcat", "-d", "-t", "200"])
        crash_lines = [
            ln for ln in log_out.splitlines()
            if ("FATAL EXCEPTION" in ln or "AndroidRuntime" in ln) and PKG in log_out
        ]
        results["recent_crash_count"] = len(crash_lines)
        ok = ok and (len(crash_lines) == 0)
    else:
        results["app_pid"] = None
        results["recent_crash_count"] = None

    # 3) LAN Voice Lab /api/models
    base = args.lab_url.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/models", timeout=5) as r:
            models = json.loads(r.read().decode("utf-8"))
        results["lan_voice_lab_ok"] = r.status == 200
        results["benchmark_clips"] = models.get("benchmark_clips")
        results["tts_ratings_count"] = models.get("tts_ratings_count")
        results["tts_dpo_round_target"] = models.get("tts_dpo_round_target")
        results["wake_word"] = models.get("wake_word")
        ok = ok and r.status == 200
    except Exception as exc:
        results["lan_voice_lab_ok"] = False
        results["lan_voice_lab_error"] = str(exc)
        ok = False

    # 4) Live TTS T1 normalization smoke test
    try:
        payload = json.dumps({"text": "₹1,25,000 ka payment kal 10:30 baje Dr. Sharma ko bheja"}).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/tts/normalize",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            norm = json.loads(r.read().decode("utf-8"))
        norm_text = str(norm.get("normalized_text") or "")
        tts_pass = (
            "एक लाख पच्चीस हज़ार रुपये" in norm_text
            and "साढ़े दस बजे" in norm_text
            and "भेजा" in norm_text
        )
        results["tts_normalize_ok"] = tts_pass
        results["tts_sample_output"] = norm_text
        ok = ok and tts_pass
    except Exception as exc:
        results["tts_normalize_ok"] = False
        results["tts_normalize_error"] = str(exc)
        ok = False

    # 5) Local ratings file count
    ratings_path = REPO_ROOT / "data" / "tts_ratings.jsonl"
    results["local_ratings_rows"] = (
        sum(1 for l in ratings_path.read_text(encoding="utf-8").splitlines() if l.strip())
        if ratings_path.is_file()
        else 0
    )

    results["overall_pass"] = ok
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
