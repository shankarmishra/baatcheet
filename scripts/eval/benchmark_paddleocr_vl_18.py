"""Benchmark official `PaddleOCR-VL-1.8-GGUF` (0.9B, Apache-2.0, OmniDocBench 97.44)
served via `llama-server` on `http://127.0.0.1:8118/v1/chat/completions`
against `PP-OCRv5 Hybrid ONNX` (19.63 MB) on stratified `locked_eval` docs!

Usage:
  python scripts/eval/benchmark_paddleocr_vl_18.py --limit 3    # quick smoke A/B
  python scripts/eval/benchmark_paddleocr_vl_18.py --limit 24   # full locked_eval
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import re
import time
import unicodedata
import urllib.request
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = REPO / "data" / "ocr_private_v1" / "manifests" / "locked_eval.jsonl"
PP_BENCH = REPO / "reports" / "ocr_layout_graph_benchmark.json"
OUT_JSON = REPO / "reports" / "ocr_paddleocr_vl_18_vs_ppocrv5.json"
URL = "http://127.0.0.1:8118/v1/chat/completions"


def _norm(s: str) -> str:
    t = unicodedata.normalize("NFC", str(s or "")).lower()
    return re.sub(r"\s+", " ", t).strip()


def _lev(a, b) -> int:
    n, m = len(a), len(b)
    if not n:
        return m
    if not m:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev, curr = curr, prev
    return prev[m]


def _scores(ref: str, hyp: str) -> tuple[float, float]:
    rn, hn = _norm(ref), _norm(hyp)
    if not rn:
        return 0.0, 0.0
    ca = max(0.0, (1.0 - _lev(rn, hn) / max(1, len(rn))) * 100.0)
    wa = max(0.0, (1.0 - _lev(rn.split(), hn.split()) / max(1, len(rn.split()))) * 100.0)
    return round(ca, 2), round(wa, 2)


def _wait_ready(timeout_s: int = 90) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8118/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.5)
    return False


def _call_vl(img_path: pathlib.Path, prompt: str = "OCR:") -> tuple[str, float]:
    ext = img_path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    payload = {
        "model": "PaddleOCR-VL-1.8-0.9B",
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
        "max_tokens": 512,
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        resp = json.loads(r.read().decode("utf-8"))
    dt = round(time.perf_counter() - t0, 2)
    text = str(resp["choices"][0]["message"]["content"] or "").strip()
    return text, dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--prompt", default="OCR:")
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args()

    print("Waiting for llama-server :8118...", flush=True)
    if not _wait_ready(90):
        print("ERROR: llama-server :8118 did not become ready", flush=True)
        return 1
    print("llama-server :8118 READY!", flush=True)

    rows = [json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    pp_map = {d["doc_id"]: d for d in json.loads(PP_BENCH.read_text(encoding="utf-8")).get("per_doc", [])}

    # Stratified selection matching exact PP-OCRv5 benchmark docs!
    if args.limit == 3:
        wanted = {"bc_lo_kir_0000", "bc_lo_for_0000", "bc_lo_dev_0000"}
        picked = [r for r in rows if r["doc_id"] in wanted]
    else:
        picked = [r for r in rows if r["doc_id"] in pp_map][: args.limit]

    results = []
    for i, r in enumerate(picked, 1):
        did = r["doc_id"]
        cat = r["category"]
        img_p = REPO / r["image_path"]
        ref = str(r.get("raw_text") or "").strip()
        pp = pp_map.get(did, {})
        hyp, dt = _call_vl(img_p, prompt=args.prompt)
        ca, wa = _scores(ref, hyp)
        r_ref, r_hyp = ref.count("₹"), hyp.count("₹")
        results.append(
            {
                "doc_id": did,
                "category": cat,
                "ppocrv5_char_pct": pp.get("raw_char_acc"),
                "ppocrv5_word_pct": pp.get("raw_word_acc"),
                "vl18_char_pct": ca,
                "vl18_word_pct": wa,
                "vl18_time_s": dt,
                "rupee_ref": r_ref,
                "rupee_vl18": r_hyp,
                "hyp_preview": hyp[:320],
            }
        )
        print(
            f"[{i:02d}/{len(picked)}] {did} ({cat}) | PP-OCRv5: {pp.get('raw_char_acc')}% / {pp.get('raw_word_acc')}% (~0.57s) "
            f"VS VL-1.8: {ca}% / {wa}% ({dt}s) | ₹: {r_hyp}/{r_ref}",
            flush=True,
        )

    avg_pp_c = round(sum(x["ppocrv5_char_pct"] for x in results) / len(results), 2)
    avg_pp_w = round(sum(x["ppocrv5_word_pct"] for x in results) / len(results), 2)
    avg_vl_c = round(sum(x["vl18_char_pct"] for x in results) / len(results), 2)
    avg_vl_w = round(sum(x["vl18_word_pct"] for x in results) / len(results), 2)
    avg_vl_s = round(sum(x["vl18_time_s"] for x in results) / len(results), 2)

    out = {
        "schema": "baatcheet.ocr_paddleocr_vl_18_vs_ppocrv5.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "PaddlePaddle/PaddleOCR-VL-1.8-GGUF (0.9B, BF16, Apache-2.0)",
        "prompt": args.prompt,
        "docs_tested": len(results),
        "summary": {
            "ppocrv5_avg_char_pct": avg_pp_c,
            "ppocrv5_avg_word_pct": avg_pp_w,
            "vl18_avg_char_pct": avg_vl_c,
            "vl18_avg_word_pct": avg_vl_w,
            "vl18_avg_time_s": avg_vl_s,
            "char_delta_vl18_minus_pp": round(avg_vl_c - avg_pp_c, 2),
            "word_delta_vl18_minus_pp": round(avg_vl_w - avg_pp_w, 2),
            "rupee_total_vl18": sum(x["rupee_vl18"] for x in results),
            "rupee_total_ref": sum(x["rupee_ref"] for x in results),
        },
        "per_doc": results,
    }
    pathlib.Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(out["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
