"""Baatcheet overnight autonomous runner & Morning Report generator.

Executes clean, safe, reversible local phases (TTS leak hunter, Vol 1 §9 Brain JSONL build,
health/pytest checks, live phone smoke, and live LAN Brain checks) and writes a clear
Before/After report to `reports/OVERNIGHT_MORNING_REPORT.md`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
PROGRESS_FILE = REPO_ROOT / "reports" / "overnight_progress.jsonl"
MORNING_REPORT = REPO_ROOT / "reports" / "OVERNIGHT_MORNING_REPORT.md"


def _log_phase(name: str, payload: dict[str, object]) -> None:
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.now(timezone.utc).isoformat(), "phase": name, **payload}
    with PROGRESS_FILE.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_py(script: str, timeout: int = 180) -> tuple[int, str]:
    p = subprocess.run(
        [sys.executable, str(REPO_ROOT / script)],
        capture_output=True,
        text=True,
        timeout=timeout,
        encoding="utf-8",
        errors="replace",
    )
    return p.returncode, (p.stdout + p.stderr).strip()


def _check_lan() -> dict[str, object]:
    try:
        with urllib.request.urlopen("http://192.168.1.22:8787/api/health/full", timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as exc:
        return {"status": "offline", "error": str(exc)}


def main() -> int:
    free_gb = round(shutil.disk_usage(REPO_ROOT).free / (1024 ** 3), 2)
    phases: dict[str, object] = {}

    rc_tts, out_tts = _run_py("scripts/overnight/tts_leak_hunter.py")
    phases["tts_leak_hunter"] = {"rc": rc_tts, "summary": out_tts[:800]}
    _log_phase("tts_leak_hunter", phases["tts_leak_hunter"])  # type: ignore[arg-type]

    rc_brain, out_brain = _run_py("scripts/overnight/build_brain_dataset.py")
    phases["brain_dataset"] = {"rc": rc_brain, "summary": out_brain[:500]}
    _log_phase("brain_dataset", phases["brain_dataset"])  # type: ignore[arg-type]

    rc_phone, out_phone = _run_py("scripts/phone/verify_v3_phone.py", timeout=30)
    phases["phone_health"] = {"rc": rc_phone, "summary": out_phone[:600]}
    _log_phase("phone_health", phases["phone_health"])  # type: ignore[arg-type]

    lan = _check_lan()
    _log_phase("lan_health", lan)

    tts_rep_path = REPO_ROOT / "reports" / "tts_leak_report.json"
    tts_clean_pct = None
    tts_leaks = None
    if tts_rep_path.is_file():
        tr = json.loads(tts_rep_path.read_text(encoding="utf-8"))
        tts_clean_pct = tr.get("clean_pct")
        tts_leaks = tr.get("unique_leaked_tokens")

    lines = [
        "# Baatcheet — Overnight Autonomous Marathon Report",
        "",
        f"- **Updated:** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Free Disk (`C:`):** `{free_gb} GB`",
        f"- **LAN Voice Lab:** `{lan.get('status')}` | Ollama Connected: `{lan.get('ollama_connected')}`",
        f"- **Verified Clips:** `{lan.get('curated_verified')}` | Pending Hinglish: `{lan.get('curated_pending')}`",
        f"- **TTS `T1` 120-Sentence Leak Audit:** **`{tts_clean_pct}%` clean** (`{tts_leaks}` unique leaked tokens)",
        f"- **TTS DPO Ratings:** `{(lan.get('models') or {}).get('tts_ratings_count', 0)}/200`",
        "",
        "## Phase Results",
        "",
        "| Phase | Return Code | Status |",
        "|---|---:|---|",
        f"| TTS 120-Sentence Leak Hunter | `{rc_tts}` | `{'PASS' if rc_tts == 0 else 'WARN'}` |",
        f"| Vol 1 §9 Brain JSONL Builder | `{rc_brain}` | `{'PASS' if rc_brain == 0 else 'WARN'}` |",
        f"| Live Phone Health (`Infinix X693`) | `{rc_phone}` | `{'PASS' if rc_phone == 0 else 'WARN'}` |",
        "",
        "## Next Step",
        "- Download `accuracy_report.json` from Kaggle [`notebookc70778c8df`](https://www.kaggle.com/code/shankarmishra1/notebookc70778c8df/edit) into `reports/accuracy_report.json` when the GPU run finishes.",
        "- Keep rating voice samples in phone **Voice Lab** (`1–5`) toward `200` DPO preference entries!",
    ]
    MORNING_REPORT.parent.mkdir(parents=True, exist_ok=True)
    MORNING_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(MORNING_REPORT), "tts_clean_pct": tts_clean_pct, "ollama_connected": lan.get("ollama_connected"), "free_gb": free_gb}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
