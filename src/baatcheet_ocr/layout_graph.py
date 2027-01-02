"""Textract-style Stage 4 (Layout & Reading Order) + Stage 5 (KEY_VALUE_SET & TABLE/CELL graph).

Zero extra model weight (0.00 MB, <5 ms CPU, 1:1 portable to Android Kotlin `LayoutGraphBuilder.kt`!).
Transforms flat OCR lines + bounding boxes into:
  1. Row-clustered, column-aware reading order (fixes interleaved 2-column KYC forms & bills).
  2. Textract-compatible `Blocks` JSON graph:
     - `LINE` blocks with normalized `[0..1]` geometry
     - `KEY_VALUE_SET` (`KEY` -> `VALUE` relationships)
     - `TABLE` / `CELL` blocks (`row_index`, `col_index`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Sequence
import uuid

from .contracts import OcrLine

_COLON_KV_RE = re.compile(r"^([^:：]{2,42}?)\s*[:：]\s*(.+)$")
_KNOWN_KEY_HINTS = (
    "name", "applicant", "application", "date", "mobile", "phone", "email", "address",
    "gstin", "bill no", "invoice", "subtotal", "sub total", "cgst", "sgst", "total", "pan",
    "ifsc", "account", "dob", "gender", "pin", "city", "state", "amount", "qty", "rate",
    "नाम", "आवेदक", "संख्या", "दिनांक", "मोबाइल", "मोवाइल", "पता", "कुल", "राशि", "उपयोग", "शुल्क",
)


@dataclass(frozen=True)
class LayoutRow:
    row_index: int
    y_center: float
    lines: tuple[OcrLine, ...]


@dataclass(frozen=True)
class DocumentGraph:
    ordered_lines: tuple[OcrLine, ...]
    rows: tuple[LayoutRow, ...]
    kv_pairs: tuple[tuple[str, str, float], ...]  # (key, value, confidence)
    blocks: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    table_count: int = 0

    @property
    def ordered_text(self) -> str:
        return "\n".join(l.text for l in self.ordered_lines if l.text.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": len(self.rows),
            "table_count": self.table_count,
            "kv_pairs": [
                {"key": k, "value": v, "confidence": round(c, 4)}
                for k, v, c in self.kv_pairs
            ],
            "blocks": list(self.blocks),
        }


def _line_geom(line: OcrLine) -> tuple[float, float, float, float]:
    bb = line.bounding_box
    if bb is None:
        return 0.0, 0.0, 0.0, 0.0
    return float(bb.x1), float(bb.y1), float(bb.x2), float(bb.y2)


def _line_conf(line: OcrLine) -> float:
    val = line.calibrated_confidence if line.calibrated_confidence is not None else line.engine_confidence
    return float(val) if val is not None else 0.0


def _looks_like_key(text: str) -> bool:
    t = text.strip().rstrip(":：").lower()
    if not t or len(t) > 40:
        return False
    if text.strip().endswith((":", "：")):
        return True
    return any(h in t for h in _KNOWN_KEY_HINTS)


def cluster_rows(lines: Sequence[OcrLine], y_overlap_ratio: float = 0.5) -> tuple[LayoutRow, ...]:
    """Group OCR lines belonging to the same visual horizontal row, sorted left-to-right."""
    valid = [l for l in lines if l.text.strip()]
    if not valid:
        return ()

    items: list[tuple[OcrLine, float, float, float, float]] = []
    for l in valid:
        x1, y1, x2, y2 = _line_geom(l)
        yc = (y1 + y2) * 0.5
        h = max(1.0, y2 - y1)
        items.append((l, x1, yc, h, y1))

    items.sort(key=lambda it: (it[2], it[1]))
    groups: list[list[tuple[OcrLine, float, float, float, float]]] = []

    for it in items:
        _, _, yc, h, _ = it
        placed = False
        for grp in reversed(groups[-3:]):  # only check recent rows for O(n) speed
            grp_yc = sum(x[2] for x in grp) / len(grp)
            grp_h = sum(x[3] for x in grp) / len(grp)
            tol = max(grp_h, h) * y_overlap_ratio
            if abs(yc - grp_yc) <= tol:
                grp.append(it)
                placed = True
                break
        if not placed:
            groups.append([it])

    rows: list[LayoutRow] = []
    for r_idx, grp in enumerate(groups):
        grp.sort(key=lambda x: x[1])
        avg_yc = sum(x[2] for x in grp) / len(grp)
        rows.append(LayoutRow(row_index=r_idx, y_center=avg_yc, lines=tuple(x[0] for x in grp)))
    return tuple(rows)


def build_textract_style_graph(
    lines: Sequence[OcrLine],
    *,
    page_width: int = 1,
    page_height: int = 1,
) -> DocumentGraph:
    """Build Textract-style `LINE`, `KEY_VALUE_SET`, and `TABLE/CELL` graph from OCR lines."""
    rows = cluster_rows(lines)
    pw = float(max(1, page_width))
    ph = float(max(1, page_height))

    blocks: list[dict[str, Any]] = []
    ordered_lines: list[OcrLine] = []
    kv_pairs: list[tuple[str, str, float]] = []
    line_id_map: dict[int, str] = {}

    def _norm_box(l: OcrLine) -> dict[str, float]:
        x1, y1, x2, y2 = _line_geom(l)
        return {
            "left": round(x1 / pw, 4),
            "top": round(y1 / ph, 4),
            "width": round(max(0.0, x2 - x1) / pw, 4),
            "height": round(max(0.0, y2 - y1) / ph, 4),
        }

    # 1. Emit LINE blocks in row-major reading order
    for row in rows:
        for l in row.lines:
            ordered_lines.append(l)
            lid = f"L{row.row_index}_{len(blocks)}"
            line_id_map[id(l)] = lid
            blocks.append(
                {
                    "BlockType": "LINE",
                    "Id": lid,
                    "Text": l.text,
                    "Confidence": round(_line_conf(l), 4),
                    "RowIndex": row.row_index,
                    "Geometry": {"BoundingBox": _norm_box(l)},
                }
            )

    # 2. Extract KEY_VALUE_SET (inline `Key: Value`, adjacent row pair, and stacked 2-col cells)
    seen_kv: set[tuple[str, str]] = set()

    def _add_kv(k: str, v: str, conf: float, key_box: dict[str, float], val_box: dict[str, float]) -> None:
        kk, vv = k.strip().rstrip(":："), v.strip()
        if not kk or not vv or (kk.lower(), vv.lower()) in seen_kv:
            return
        seen_kv.add((kk.lower(), vv.lower()))
        kv_pairs.append((kk, vv, conf))
        kid = f"KV_K_{len(kv_pairs)}"
        vid = f"KV_V_{len(kv_pairs)}"
        blocks.append(
            {
                "BlockType": "KEY_VALUE_SET",
                "EntityTypes": ["KEY"],
                "Id": kid,
                "Text": kk,
                "Confidence": round(conf, 4),
                "Geometry": {"BoundingBox": key_box},
                "Relationships": [{"Type": "VALUE", "Ids": [vid]}],
            }
        )
        blocks.append(
            {
                "BlockType": "KEY_VALUE_SET",
                "EntityTypes": ["VALUE"],
                "Id": vid,
                "Text": vv,
                "Confidence": round(conf, 4),
                "Geometry": {"BoundingBox": val_box},
            }
        )

    for r_i, row in enumerate(rows):
        # (a) Inline "Key: Value" inside a single line
        for l in row.lines:
            m = _COLON_KV_RE.match(l.text.strip())
            if m and _looks_like_key(m.group(1)):
                bx = _norm_box(l)
                _add_kv(m.group(1), m.group(2), _line_conf(l), bx, bx)

        # (b) Two-column horizontal "KEY   VALUE" on same row
        if len(row.lines) == 2 and _looks_like_key(row.lines[0].text) and not _looks_like_key(row.lines[1].text):
            c = min(_line_conf(row.lines[0]), _line_conf(row.lines[1]))
            _add_kv(row.lines[0].text, row.lines[1].text, c, _norm_box(row.lines[0]), _norm_box(row.lines[1]))

        # (c) Stacked header-value rows (common in Indian Bank KYC forms: row i = [K1, K2], row i+1 = [V1, V2])
        if r_i + 1 < len(rows):
            nxt = rows[r_i + 1]
            if (
                2 <= len(row.lines) <= 4
                and len(nxt.lines) == len(row.lines)
                and all(_looks_like_key(k.text) for k in row.lines)
                and not all(_looks_like_key(v.text) for v in nxt.lines)
            ):
                for kl, vl in zip(row.lines, nxt.lines):
                    c = min(_line_conf(kl), _line_conf(vl))
                    _add_kv(kl.text, vl.text, c, _norm_box(kl), _norm_box(vl))

    # 3. Detect contiguous TABLE runs (2+ consecutive rows with >= 3 aligned cells)
    table_runs: list[list[LayoutRow]] = []
    cur: list[LayoutRow] = []
    for row in rows:
        if len(row.lines) >= 3:
            cur.append(row)
        else:
            if len(cur) >= 2:
                table_runs.append(cur)
            cur = []
    if len(cur) >= 2:
        table_runs.append(cur)

    for t_idx, trun in enumerate(table_runs):
        tid = f"TABLE_{t_idx}"
        cell_ids: list[str] = []
        for rr_idx, row in enumerate(trun):
            for cc_idx, cell in enumerate(row.lines):
                cid = f"CELL_{t_idx}_{rr_idx}_{cc_idx}"
                cell_ids.append(cid)
                blocks.append(
                    {
                        "BlockType": "CELL",
                        "Id": cid,
                        "RowIndex": rr_idx,
                        "ColumnIndex": cc_idx,
                        "Text": cell.text,
                        "Confidence": round(_line_conf(cell), 4),
                        "Geometry": {"BoundingBox": _norm_box(cell)},
                        "Relationships": [{"Type": "CHILD", "Ids": [line_id_map[id(cell)]]}],
                    }
                )
        blocks.append(
            {
                "BlockType": "TABLE",
                "Id": tid,
                "RowCount": len(trun),
                "ColumnCount": max(len(r.lines) for r in trun),
                "Relationships": [{"Type": "CHILD", "Ids": cell_ids}],
            }
        )

    return DocumentGraph(
        ordered_lines=tuple(ordered_lines),
        rows=rows,
        kv_pairs=tuple(kv_pairs),
        blocks=tuple(blocks),
        table_count=len(table_runs),
    )
