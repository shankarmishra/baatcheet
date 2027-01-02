"""Live E2E smoke test of the unified Baatcheet Vision Engine v2 (`mode="deep"`)
on real locked_eval GST receipt + Devanagari stress document.
"""

from __future__ import annotations

import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from baatcheet_ocr.vision_engine import run_vision_pipeline


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    for fn, q in [
        ("bc_lo_kir_0000.jpg", "What is the GSTIN?"),
        ("bc_lo_dev_0000.jpg", ""),
    ]:
        matches = list((REPO / "data" / "ocr_private_v1").rglob(fn))
        if not matches:
            print("MISSING:", fn)
            continue
        res = run_vision_pipeline(matches[0], mode="deep", question=q)
        print(f"\n=== {fn} (mode=deep, total={res['total_latency_s']}s) ===")
        print("  deep_escalation:", res["deep_escalation"])
        f = res["fused_output"]
        print(
            "  fusion:",
            {
                k: f[k]
                for k in (
                    "total_lines",
                    "agreed_lines",
                    "upgraded_from_deep",
                    "needs_review_lines",
                    "transliteration_blocked",
                    "consensus_pct",
                )
            },
        )
        print("  verifiers:", res["verifiers"])
        if "assistant_answer" in res:
            print("  assistant_answer:", res["assistant_answer"])
        out_p = REPO / "reports" / f"vision_v2_e2e_{fn.replace('.jpg', '')}.json"
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("  SAVED:", out_p.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
