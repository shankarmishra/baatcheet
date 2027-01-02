"""Unit tests for Textract-style Stage 4+5 geometric layout graph builder."""

from __future__ import annotations

from baatcheet_ocr.contracts import BoundingBox, OcrLine
from baatcheet_ocr.layout_graph import build_textract_style_graph, cluster_rows


def _line(text: str, x1: float, y1: float, x2: float, y2: float, conf: float = 0.95) -> OcrLine:
    return OcrLine(text=text, bounding_box=BoundingBox(x1, y1, x2, y2), engine_confidence=conf)


def test_cluster_rows_fixes_two_column_order() -> None:
    lines = [
        _line("आवेदन संख्या", 420, 102, 620, 128),
        _line("आवेदक नाम", 40, 100, 220, 126),
        _line("APP-2026-488875", 420, 142, 650, 168),
        _line("क्षमा त्रिपाठी", 40, 140, 230, 166),
    ]
    rows = cluster_rows(lines)
    assert len(rows) == 2
    assert [l.text for l in rows[0].lines] == ["आवेदक नाम", "आवेदन संख्या"]
    assert [l.text for l in rows[1].lines] == ["क्षमा त्रिपाठी", "APP-2026-488875"]


def test_build_textract_style_graph_extracts_kv_and_table() -> None:
    lines = [
        _line("GSTIN: 09ABCDE6352F1Z6", 40, 40, 350, 68),
        _line("आवेदक नाम", 40, 100, 220, 126),
        _line("आवेदन संख्या", 420, 102, 620, 128),
        _line("क्षमा त्रिपाठी", 40, 140, 230, 166),
        _line("APP-2026-488875", 420, 142, 650, 168),
        # 2x3 Table
        _line("Item", 40, 220, 140, 245),
        _line("Qty", 250, 220, 320, 245),
        _line("Amount", 420, 220, 520, 245),
        _line("Milk", 40, 260, 140, 285),
        _line("2", 250, 260, 320, 285),
        _line("120.00", 420, 260, 520, 285),
    ]
    graph = build_textract_style_graph(lines, page_width=800, page_height=1000)
    kv_dict = {k: v for k, v, _ in graph.kv_pairs}
    assert kv_dict["GSTIN"] == "09ABCDE6352F1Z6"
    assert kv_dict["आवेदक नाम"] == "क्षमा त्रिपाठी"
    assert kv_dict["आवेदन संख्या"] == "APP-2026-488875"
    assert graph.table_count == 1
    block_types = {b["BlockType"] for b in graph.blocks}
    assert {"LINE", "KEY_VALUE_SET", "TABLE", "CELL"}.issubset(block_types)
