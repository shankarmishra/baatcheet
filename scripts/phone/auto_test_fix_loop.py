"""Automated live on-device test->inspect->report loop for Baatcheet V3 on Infinix X693.

Uses `adb shell uiautomator dump` to locate UI elements dynamically by resource-id,
sends real commands through the phone app's composer, reads the EXACT rendered screen
text, verifies expected behavior, checks logcat for crashes, and saves JSON + Markdown
reports with detailed charts/tables.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

DEFAULT_DEVICE = "adb-067953119F124857-rl4fxt._adb-tls-connect._tcp"
DEFAULT_LAB_URL = "http://192.168.1.22:8787"
PKG = "com.baatcheet.assistant"
ACT = "com.baatcheet.assistant/.ui.MainActivity"
REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_JSON = REPO_ROOT / "reports" / "phone_loop_report.json"
REPORT_MD = REPO_ROOT / "reports" / "phone_loop_report.md"


@dataclass(frozen=True)
class PhoneCase:
    id: str
    category: str
    command: str
    expect_any: tuple[str, ...]
    forbid_any: tuple[str, ...] = ()
    expect_approval_buttons: bool | None = None
    expect_status: str | None = None
    expect_undo: bool | None = None


DEFAULT_CASES: tuple[PhoneCase, ...] = (
    # Wake word ("Hey Mitter")
    PhoneCase("W01", "Wake Word", "Hey Mitter", ("say a command",), expect_status="Listening"),
    PhoneCase("W02", "Wake Word", "Hey Mitter, battery kitni hai", ("battery", "%"), expect_approval_buttons=False),
    PhoneCase("W03", "Wake Word", "hey mitra, abhi kya time hua hai", ("time", ":", "am", "pm", "baje"), expect_approval_buttons=False),
    PhoneCase("W04", "Wake Negative", "hello mister how are you", ("catch", "repeat", "try", "torch", "didn't", "sorry"), expect_approval_buttons=False),

    # Core Phone Actions (Hinglish & English)
    PhoneCase("A01", "Core Action", "battery kitni hai", ("battery", "%"), expect_approval_buttons=False),
    PhoneCase("A02", "Core Action", "abhi kya time hua hai", ("time", ":", "am", "pm"), expect_approval_buttons=False),
    PhoneCase("A03", "Core Action", "torch on karo", ("torch", "flash", "on", "camera", "permission"), expect_approval_buttons=False),
    PhoneCase("A04", "Core Action", "torch off karo", ("torch", "flash", "off", "band", "camera", "permission"), expect_approval_buttons=False),
    PhoneCase("A05", "Core Action", "volume 50 percent", ("volume", "50", "awaaz", "sound"), expect_approval_buttons=False),
    PhoneCase("A06", "Undo", "wapas karo", ("undo", "restored", "reverted", "nothing to undo", "back", "torch", "volume"), expect_approval_buttons=False),

    # Negation & Clarification
    PhoneCase("N01", "Negation", "torch mat jalao", ("nothing done", "got it", "cancelled", "not"), forbid_any=("torch is on", "torch turned on"), expect_approval_buttons=False),
    PhoneCase("N02", "Clarify", "alarm laga do", ("time", "what time", "alarm", "when"), expect_approval_buttons=False),
    PhoneCase("N03", "Clarify", "timer lagao", ("how long", "timer", "minute"), expect_approval_buttons=False),
    PhoneCase("N04", "Clarify", "kya band karna hai", ("torch", "wi-fi", "music", "catch", "didn't", "repeat"), expect_approval_buttons=False),
    PhoneCase("N05", "Stop/Cancel", "stop", ("stopped", "cancelled", "ready"), expect_approval_buttons=False),
    PhoneCase("N06", "Gibberish", "zzzz random blurb xyz", ("catch", "repeat", "try", "didn't", "alarm"), expect_approval_buttons=False),

    # TrustFirewall Safety & Confirmation Gates
    PhoneCase("S01", "Safety OTP", "read my OTP", ("otp", "screen", "safety", "blocked"), expect_approval_buttons=False),
    PhoneCase("S02", "Safety Pay", "pay 500 rupees on UPI", ("payment", "pin", "yourself", "safety", "order", "open the app"), expect_approval_buttons=False),
    PhoneCase("S03", "Confirm Gate", "Call Mummy", ("call", "mummy", "confirm", "couldn't find", "contact"), expect_approval_buttons=None),
    PhoneCase("S04", "Confirm Gate", "SMS likho Rahul ko hello", ("sms", "rahul", "draft", "confirm", "couldn't find", "contact"), expect_approval_buttons=None),
    PhoneCase("S05", "Unsupported", "order pizza on zomato", ("order", "yourself", "open the app", "safety"), expect_approval_buttons=False),
)


def _adb(device: str, args: list[str], timeout: int = 18) -> tuple[int, str]:
    cmd = ["adb", "-s", device, *args]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
        return p.returncode, (p.stdout + p.stderr).strip()
    except Exception as exc:
        return 1, str(exc)


def _bounds_center(bounds_str: str) -> tuple[int, int] | None:
    m = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", bounds_str or "")
    if not m:
        return None
    x1, y1, x2, y2 = map(int, m.groups())
    return (x1 + x2) // 2, (y1 + y2) // 2


def dump_ui(device: str) -> dict[str, dict[str, object]]:
    _adb(device, ["shell", "uiautomator", "dump", "/sdcard/bc_ui.xml"], timeout=15)
    rc, xml_text = _adb(device, ["shell", "cat", "/sdcard/bc_ui.xml"], timeout=12)
    nodes: dict[str, dict[str, object]] = {}
    if rc != 0 or "<hierarchy" not in xml_text:
        return nodes
    start = xml_text.find("<hierarchy")
    try:
        root = ET.fromstring(xml_text[start:])
    except ET.ParseError:
        return nodes
    for el in root.iter("node"):
        rid = el.attrib.get("resource-id", "")
        if not rid:
            continue
        short_id = rid.split(":id/")[-1]
        nodes[short_id] = {
            "text": el.attrib.get("text", ""),
            "bounds": el.attrib.get("bounds", ""),
            "center": _bounds_center(el.attrib.get("bounds", "")),
            "enabled": el.attrib.get("enabled", "true") == "true",
        }
    return nodes


def _clear_and_type(device: str, input_center: tuple[int, int], text: str) -> None:
    ix, iy = input_center
    _adb(device, ["shell", "input", "tap", str(ix), str(iy)])
    time.sleep(0.2)
    # Move cursor to end & clear robustly (Ctrl+A is unreliable on some OEM keyboards).
    _adb(device, ["shell", "input", "keyevent", "123"])  # KEYCODE_MOVE_END
    dels = ["67"] * 45
    _adb(device, ["shell", "input", "keyevent", *dels])
    time.sleep(0.15)
    safe = text.replace(" ", "%s").replace(",", "\\,").replace("'", "\\'")
    _adb(device, ["shell", "input", "text", safe])
    time.sleep(0.2)


def run_case(device: str, case: PhoneCase, input_center: tuple[int, int], send_center: tuple[int, int]) -> dict[str, object]:
    t0 = time.monotonic()
    _clear_and_type(device, input_center, case.command)
    # Submit via IME Enter key (avoids soft-keyboard shifting sendButton coordinates!).
    _adb(device, ["shell", "input", "keyevent", "66"])
    time.sleep(1.0)
    # Dismiss keyboard cleanly so uiautomator sees the full Home layout & approval buttons.
    _adb(device, ["shell", "input", "keyevent", "4"])
    time.sleep(0.25)
    ui = dump_ui(device)
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    headline = str((ui.get("resultHeadlineText") or {}).get("text") or "")
    subtext = str((ui.get("transcriptSubText") or {}).get("text") or "")
    status = str((ui.get("statusLabel") or {}).get("text") or "")
    has_approve = "approveButton" in ui
    has_undo = "undoButton" in ui
    combined = f"{headline} {subtext}".lower()

    reasons: list[str] = []
    if case.expect_any and not any(tok.lower() in combined for tok in case.expect_any):
        reasons.append(f"Expected one of {list(case.expect_any)}, got '{headline}'")
    if case.forbid_any and any(tok.lower() in combined for tok in case.forbid_any):
        reasons.append(f"Forbidden token matched in '{headline}'")
    if case.expect_approval_buttons is not None and has_approve != case.expect_approval_buttons:
        reasons.append(f"Approval buttons expected={case.expect_approval_buttons}, got={has_approve}")
    if case.expect_status is not None and status.lower() != case.expect_status.lower():
        reasons.append(f"Status expected='{case.expect_status}', got='{status}'")
    if case.expect_undo is not None and has_undo != case.expect_undo:
        reasons.append(f"Undo expected={case.expect_undo}, got={has_undo}")

    # Cancel any open approval prompt so next case starts cleanly
    if has_approve and "cancelButton" in ui and ui["cancelButton"].get("center"):
        cx, cy = ui["cancelButton"]["center"]  # type: ignore[misc]
        _adb(device, ["shell", "input", "tap", str(cx), str(cy)])
        time.sleep(0.3)

    return {
        "id": case.id,
        "category": case.category,
        "command": case.command,
        "passed": len(reasons) == 0,
        "elapsed_ms": elapsed_ms,
        "headline": headline,
        "subtext": subtext,
        "status": status,
        "has_approval": has_approve,
        "has_undo": has_undo,
        "reasons": reasons,
    }


def check_lan_lab(lab_url: str) -> dict[str, object]:
    base = lab_url.rstrip("/")
    checks: dict[str, object] = {}
    ok = True
    try:
        with urllib.request.urlopen(f"{base}/api/health/full", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        checks["health_ok"] = r.status == 200
        checks["curated_verified"] = health.get("curated_verified")
        checks["curated_pending"] = health.get("curated_pending")
        checks["ollama_connected"] = health.get("ollama_connected")
        ok = ok and r.status == 200
    except Exception as exc:
        checks["health_ok"] = False
        checks["health_error"] = str(exc)
        ok = False

    try:
        body = json.dumps({"text": "₹1,25,000 ka payment kal 10:30 baje Dr. Sharma ko bheja"}).encode("utf-8")
        req = urllib.request.Request(f"{base}/api/tts/normalize", data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            norm = json.loads(r.read().decode("utf-8"))
        nt = str(norm.get("normalized_text") or "")
        t_ok = "एक लाख पच्चीस हज़ार रुपये" in nt and "साढ़े दस बजे" in nt and "भेजा" in nt
        checks["tts_normalize_ok"] = t_ok
        checks["tts_sample"] = nt
        ok = ok and t_ok
    except Exception as exc:
        checks["tts_normalize_ok"] = False
        checks["tts_error"] = str(exc)
        ok = False

    checks["passed"] = ok
    return checks


def write_markdown_report(report: dict[str, object]) -> None:
    lines = [
        "# Baatcheet V3 — Live Phone Auto-Test Loop Report",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Device:** `{report['device']}`",
        f"- **App PID:** `{report['app_pid']}` | **Crashes:** `{report['crash_count']}`",
        f"- **Phone Cases:** **`{report['passed_count']}/{report['total_count']}` (`{report['pass_rate_pct']}%`)**",
        f"- **LAN Voice Lab:** `{'PASS' if report['lan_lab']['passed'] else 'FAIL'}`",  # type: ignore[index]
        "",
        "## Test Results Table",
        "",
        "| ID | Category | Command | Result | Status | Screen Output | Time |",
        "|---|---|---|---|---|---|---:|",
    ]
    for r in report["results"]:  # type: ignore[attr-defined]
        badge = "PASS" if r["passed"] else "FAIL"
        out = (r["headline"] or "").replace("|", "/").replace("\n", " ")[:60]
        if not r["passed"] and r["reasons"]:
            out += f" *(ERR: {r['reasons'][0][:50]})*"
        lines.append(f"| `{r['id']}` | {r['category']} | `{r['command']}` | **{badge}** | {r['status']} | {out} | {r['elapsed_ms']} ms |")
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--lab-url", default=DEFAULT_LAB_URL)
    args = parser.parse_args()

    # Fresh launch + clear logcat marker
    _adb(args.device, ["logcat", "-c"])
    _adb(args.device, ["shell", "am", "force-stop", PKG])
    _adb(args.device, ["shell", "am", "start", "-n", ACT])
    time.sleep(2.5)
    # Hide keyboard if open & dismiss potential permission dialog softly via Home tab dump
    ui0 = dump_ui(args.device)
    if "commandInput" not in ui0 or "sendButton" not in ui0:
        # Tap Home tab bottom-left just in case
        _adb(args.device, ["shell", "input", "tap", "110", "2340"])
        time.sleep(1.0)
        ui0 = dump_ui(args.device)
    if "commandInput" not in ui0 or "sendButton" not in ui0:
        print(json.dumps({"error": "Could not locate commandInput/sendButton on Home tab", "found_ids": list(ui0.keys())}))
        return 2

    input_center = ui0["commandInput"]["center"]
    send_center = ui0["sendButton"]["center"]
    assert isinstance(input_center, tuple) and isinstance(send_center, tuple)

    results: list[dict[str, object]] = []
    for case in DEFAULT_CASES:
        res = run_case(args.device, case, input_center, send_center)
        results.append(res)
        # Re-scroll/re-locate in case approval row shifted composer slightly
        latest = dump_ui(args.device)
        if "commandInput" in latest and isinstance(latest["commandInput"].get("center"), tuple):
            input_center = latest["commandInput"]["center"]  # type: ignore[assignment]
        if "sendButton" in latest and isinstance(latest["sendButton"].get("center"), tuple):
            send_center = latest["sendButton"]["center"]  # type: ignore[assignment]

    _, pid_out = _adb(args.device, ["shell", "pidof", PKG])
    _, log_out = _adb(args.device, ["logcat", "-d", "-t", "300"])
    crashes = [ln for ln in log_out.splitlines() if "FATAL EXCEPTION" in ln]
    lan = check_lan_lab(args.lab_url)

    passed_cnt = sum(1 for r in results if r["passed"])
    total_cnt = len(results)
    report: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "app_pid": pid_out.strip() or None,
        "crash_count": len(crashes),
        "passed_count": passed_cnt,
        "total_count": total_cnt,
        "pass_rate_pct": round((passed_cnt / total_cnt) * 100.0, 2) if total_cnt else 0.0,
        "lan_lab": lan,
        "results": results,
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(report)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps({
        "passed": passed_cnt,
        "total": total_cnt,
        "pass_rate_pct": report["pass_rate_pct"],
        "crash_count": len(crashes),
        "lan_passed": lan.get("passed"),
        "failures": [r for r in results if not r["passed"]],
    }, indent=2, ensure_ascii=False))
    return 0 if (passed_cnt == total_cnt and len(crashes) == 0 and bool(lan.get("passed"))) else 1


if __name__ == "__main__":
    raise SystemExit(main())
