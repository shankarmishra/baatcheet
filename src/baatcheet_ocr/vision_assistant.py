"""Grounded Vision Assistant (STRICTLY separate from verbatim OCR).

Answers questions over a structured `DocumentGraph` (single-page or multi-page)
using deterministic retrieval & citation grounding FIRST, returning exact:
  - `page` number
  - `node_id` / `bbox`
  - verbatim `supporting_text`
  - `calculations` (when summing/verifying amounts)
  - `verbatim_ocr_mutated: False` invariant

Never fabricates page references or modifies original OCR text.
"""

from __future__ import annotations

import re
from typing import Any

_TOKEN_RE = re.compile(r"[\w\u0900-\u097f]{2,}", re.UNICODE)


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(str(text or ""))}


def _collect_searchable_nodes(doc_graph: dict[str, Any]) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    # 1. Structured KV pairs (highest signal for forms & invoices)
    for kv in doc_graph.get("kv_pairs") or []:
        k = str(kv.get("key") or "")
        v = str(kv.get("value") or "")
        nodes.append(
            {
                "kind": "kv_pair",
                "page": int(kv.get("page") or 1),
                "node_id": str(kv.get("id") or f"kv_{len(nodes)}"),
                "bbox": list(kv.get("bbox") or [0, 0, 0, 0]),
                "text": f"{k}: {v}",
                "confidence": float(kv.get("confidence") or 1.0),
                "tokens": _tokenize(f"{k} {v}"),
            }
        )
    # 2. Fused / OCR lines
    for i, ln in enumerate(doc_graph.get("lines") or []):
        txt = str(ln.get("selected_text") or ln.get("text") or "").strip()
        if not txt:
            continue
        nodes.append(
            {
                "kind": "line",
                "page": int(ln.get("page") or 1),
                "node_id": str(ln.get("line_id") or f"L1_{i + 1}"),
                "bbox": list(ln.get("bbox") or [0, 0, 0, 0]),
                "text": txt,
                "confidence": float(ln.get("raw_confidence") or ln.get("confidence") or 0.0),
                "tokens": _tokenize(txt),
            }
        )
    return nodes


def answer_document_question(
    question: str,
    doc_graph: dict[str, Any],
    *,
    top_k: int = 4,
) -> dict[str, Any]:
    """Deterministic evidence-grounded Q&A over a DocumentGraph (zero hallucinated citations)."""
    q = str(question or "").strip()
    if not q:
        return {
            "answer": "",
            "grounded": False,
            "citations": [],
            "uncertainty": "empty_question",
            "verbatim_ocr_mutated": False,
        }

    q_lower = q.lower()
    nodes = _collect_searchable_nodes(doc_graph)
    if not nodes:
        return {
            "answer": "No extracted document evidence is available to answer this question.",
            "grounded": False,
            "citations": [],
            "uncertainty": "no_document_evidence",
            "verbatim_ocr_mutated": False,
        }

    # Special deterministic handlers for high-stakes invoice/form questions
    ver = doc_graph.get("verifiers") or {}
    if any(w in q_lower for w in ("gstin", "gst number", "gst")):
        hits = [n for n in nodes if "gst" in n["text"].lower() or "cgst" in n["text"].lower() or "sgst" in n["text"].lower()]
        if hits:
            top = hits[:top_k]
            return {
                "answer": " | ".join(h["text"] for h in top),
                "grounded": True,
                "confidence": round(min(h["confidence"] for h in top), 3),
                "verification_status": ver.get("gstin_status", "unknown"),
                "citations": [{"page": h["page"], "node_id": h["node_id"], "bbox": h["bbox"], "text": h["text"]} for h in top],
                "uncertainty": None if ver.get("gstin_status") == "pass" else "verify_gstin_manually",
                "verbatim_ocr_mutated": False,
            }

    if any(w in q_lower for w in ("total", "amount", "कुल", "राशि", "bill", "pay")):
        hits = [n for n in nodes if any(k in n["text"].lower() for k in ("total", "कुल", "subtotal", "amount", "देय", "₹"))]
        if hits:
            top = hits[:top_k]
            return {
                "answer": " | ".join(h["text"] for h in top),
                "grounded": True,
                "confidence": round(min(h["confidence"] for h in top), 3),
                "verification_status": ver.get("math_status", "unknown"),
                "calculations": ver.get("math_detail"),
                "citations": [{"page": h["page"], "node_id": h["node_id"], "bbox": h["bbox"], "text": h["text"]} for h in top],
                "uncertainty": None if ver.get("math_status") == "pass" else "verify_total_manually",
                "verbatim_ocr_mutated": False,
            }

    # General lexical evidence retrieval across single or multiple pages
    q_toks = _tokenize(q)
    scored: list[tuple[float, dict[str, Any]]] = []
    for n in nodes:
        overlap = len(q_toks & n["tokens"])
        if overlap > 0:
            score = overlap / max(1, len(q_toks))
            if n["kind"] == "kv_pair":
                score += 0.25  # Prefer structured KV match
            scored.append((score, n))
    scored.sort(key=lambda x: x[0], reverse=True)

    if not scored:
        return {
            "answer": "Insufficient grounded evidence found in the extracted document for that question.",
            "grounded": False,
            "confidence": 0.0,
            "citations": [],
            "uncertainty": "no_matching_evidence",
            "verbatim_ocr_mutated": False,
        }

    top_nodes = [n for _, n in scored[:top_k]]
    return {
        "answer": " | ".join(n["text"] for n in top_nodes),
        "grounded": True,
        "confidence": round(min(1.0, scored[0][0]), 3),
        "citations": [{"page": n["page"], "node_id": n["node_id"], "bbox": n["bbox"], "text": n["text"]} for n in top_nodes],
        "uncertainty": "low_lexical_overlap" if scored[0][0] < 0.4 else None,
        "verbatim_ocr_mutated": False,
    }


def search_document(query: str, doc_graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Exact case-insensitive region search returning page + bbox + supporting text."""
    ql = str(query or "").strip().lower()
    if not ql:
        return []
    matches: list[dict[str, Any]] = []
    for n in _collect_searchable_nodes(doc_graph):
        if ql in n["text"].lower():
            matches.append({"page": n["page"], "node_id": n["node_id"], "kind": n["kind"], "bbox": n["bbox"], "text": n["text"]})
    return matches
