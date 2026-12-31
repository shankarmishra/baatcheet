"""Clean-room DocGraph document hierarchy for Baatcheet-DocGraph v1.

Implements a strictly typed, immutable document graph inspired by 7-stage
document-intelligence pipelines (PAGE -> LAYOUT -> TABLE/CELL / KEY_VALUE_SET /
SEAL -> LINE -> WORD -> QUERY_ANSWER) with:
- Normalized [0.0, 1.0] axis-aligned bounding boxes and polygon coordinates.
- Explicit directed relationships (CHILD, VALUE, ANSWER).
- Separate calibrated confidence (0-100 or None) vs raw engine_confidence (0-100).
- Immutable raw_text and enforced trust_boundary='UNTRUSTED_DATA'.
- Lossless JSON serialization and clean OcrResult -> DocGraphDocument conversion.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from .contracts import BoundingBox, OcrLine, OcrRegion, OcrResult, ScriptType

SCHEMA_VERSION = "baatcheet.docgraph.v1"
_COORD_EPS = 1e-6


class BlockType(str, Enum):
    """Canonical block types in Baatcheet-DocGraph v1."""

    PAGE = "PAGE"
    LAYOUT = "LAYOUT"
    TABLE = "TABLE"
    CELL = "CELL"
    KEY_VALUE_SET = "KEY_VALUE_SET"
    SEAL = "SEAL"
    LINE = "LINE"
    WORD = "WORD"
    QUERY_ANSWER = "QUERY_ANSWER"


class RelationshipType(str, Enum):
    """Directed graph relationship edges between DocGraphBlock nodes."""

    CHILD = "CHILD"
    VALUE = "VALUE"
    ANSWER = "ANSWER"


class EntityType(str, Enum):
    """Semantic role tags for KEY_VALUE_SET blocks."""

    KEY = "KEY"
    VALUE = "VALUE"


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _check_unit(value: float, label: str) -> None:
    if not (-_COORD_EPS <= value <= 1.0 + _COORD_EPS):
        raise ValueError(f"{label} must be normalized within [0.0, 1.0], got {value!r}.")


@dataclass(frozen=True)
class NormalizedPoint:
    """2D point normalized to page dimensions in [0.0, 1.0]."""

    x: float
    y: float

    def __post_init__(self) -> None:
        _check_unit(self.x, "x")
        _check_unit(self.y, "y")

    def to_dict(self) -> dict[str, float]:
        return {"x": round(self.x, 6), "y": round(self.y, 6)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NormalizedPoint:
        return cls(x=float(data["x"]), y=float(data["y"]))


@dataclass(frozen=True)
class NormalizedBoundingBox:
    """Normalized [0.0, 1.0] axis-aligned box (left, top, width, height)."""

    left: float
    top: float
    width: float
    height: float

    def __post_init__(self) -> None:
        _check_unit(self.left, "left")
        _check_unit(self.top, "top")
        if self.width < -_COORD_EPS or self.height < -_COORD_EPS:
            raise ValueError(
                f"NormalizedBoundingBox size must be non-negative: w={self.width}, h={self.height}"
            )
        if self.left + self.width > 1.0 + _COORD_EPS:
            raise ValueError(
                f"NormalizedBoundingBox exceeds right boundary: left={self.left}, width={self.width}"
            )
        if self.top + self.height > 1.0 + _COORD_EPS:
            raise ValueError(
                f"NormalizedBoundingBox exceeds bottom boundary: top={self.top}, height={self.height}"
            )

    @property
    def right(self) -> float:
        return min(1.0, self.left + self.width)

    @property
    def bottom(self) -> float:
        return min(1.0, self.top + self.height)

    def to_polygon(self) -> tuple[NormalizedPoint, ...]:
        x1 = _clamp01(self.left)
        y1 = _clamp01(self.top)
        x2 = _clamp01(self.left + self.width)
        y2 = _clamp01(self.top + self.height)
        return (
            NormalizedPoint(x1, y1),
            NormalizedPoint(x2, y1),
            NormalizedPoint(x2, y2),
            NormalizedPoint(x1, y2),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "left": round(self.left, 6),
            "top": round(self.top, 6),
            "width": round(self.width, 6),
            "height": round(self.height, 6),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NormalizedBoundingBox:
        return cls(
            left=float(data["left"]),
            top=float(data["top"]),
            width=float(data["width"]),
            height=float(data["height"]),
        )


@dataclass(frozen=True)
class NormalizedGeometry:
    """Normalized bounding box + polygon contour in [0.0, 1.0] page coordinates."""

    bounding_box: NormalizedBoundingBox
    polygon: tuple[NormalizedPoint, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.polygon, tuple):
            object.__setattr__(self, "polygon", tuple(self.polygon))
        if len(self.polygon) < 3:
            raise ValueError(f"Polygon requires at least 3 points, got {len(self.polygon)}.")

    @classmethod
    def from_pixel_bbox(
        cls,
        bbox: BoundingBox,
        image_width: int,
        image_height: int,
    ) -> NormalizedGeometry:
        """Convert a pixel BoundingBox into normalized [0.0, 1.0] geometry."""
        if image_width <= 0 or image_height <= 0:
            raise ValueError("image_width and image_height must be positive.")
        x1 = _clamp01(bbox.x1 / image_width)
        y1 = _clamp01(bbox.y1 / image_height)
        x2 = _clamp01(bbox.x2 / image_width)
        y2 = _clamp01(bbox.y2 / image_height)
        nbox = NormalizedBoundingBox(left=x1, top=y1, width=max(0.0, x2 - x1), height=max(0.0, y2 - y1))
        return cls(bounding_box=nbox, polygon=nbox.to_polygon())

    @classmethod
    def from_pixel_polygon(
        cls,
        points: Sequence[tuple[float, float]],
        image_width: int,
        image_height: int,
    ) -> NormalizedGeometry:
        """Convert pixel polygon vertices into normalized [0.0, 1.0] geometry."""
        if image_width <= 0 or image_height <= 0:
            raise ValueError("image_width and image_height must be positive.")
        norm_pts = tuple(
            NormalizedPoint(_clamp01(px / image_width), _clamp01(py / image_height))
            for px, py in points
        )
        xs = [p.x for p in norm_pts]
        ys = [p.y for p in norm_pts]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        nbox = NormalizedBoundingBox(left=x1, top=y1, width=max(0.0, x2 - x1), height=max(0.0, y2 - y1))
        return cls(bounding_box=nbox, polygon=norm_pts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bounding_box": self.bounding_box.to_dict(),
            "polygon": [pt.to_dict() for pt in self.polygon],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NormalizedGeometry:
        return cls(
            bounding_box=NormalizedBoundingBox.from_dict(data["bounding_box"]),
            polygon=tuple(NormalizedPoint.from_dict(pt) for pt in data["polygon"]),
        )


@dataclass(frozen=True)
class Relationship:
    """Directed edge group from a DocGraphBlock to related block IDs."""

    rel_type: RelationshipType
    ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.ids, tuple):
            object.__setattr__(self, "ids", tuple(self.ids))
        if any(not bid for bid in self.ids):
            raise ValueError("Relationship target IDs must be non-empty strings.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.rel_type.value,
            "ids": list(self.ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Relationship:
        return cls(
            rel_type=RelationshipType(data["type"]),
            ids=tuple(str(x) for x in data.get("ids", ())),
        )


@dataclass(frozen=True)
class DocGraphBlock:
    """Immutable node in a Baatcheet-DocGraph v1 document graph."""

    id: str
    block_type: BlockType
    page: int = 1
    geometry: NormalizedGeometry | None = None
    raw_text: str | None = None
    confidence: float | None = None
    engine_confidence: float | None = None
    relationships: tuple[Relationship, ...] = ()
    entity_types: tuple[EntityType, ...] = ()
    row_index: int | None = None
    column_index: int | None = None
    row_span: int | None = None
    column_span: int | None = None
    layout_label: str | None = None
    query: str | None = None
    script: ScriptType | None = None
    reading_order: int | None = None
    trust_boundary: str = "UNTRUSTED_DATA"
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("DocGraphBlock.id must be non-empty.")
        if self.page < 1:
            raise ValueError(f"DocGraphBlock.page must be >= 1, got {self.page}.")
        if self.trust_boundary != "UNTRUSTED_DATA":
            raise ValueError("DocGraphBlock.trust_boundary must remain 'UNTRUSTED_DATA'.")
        for name, val in (
            ("confidence", self.confidence),
            ("engine_confidence", self.engine_confidence),
        ):
            if val is not None and not (0.0 <= val <= 100.0):
                raise ValueError(f"{name} must be within [0.0, 100.0] or None, got {val!r}.")
        for name, val in (
            ("row_index", self.row_index),
            ("column_index", self.column_index),
            ("row_span", self.row_span),
            ("column_span", self.column_span),
        ):
            if val is not None and val < 1:
                raise ValueError(f"{name} must be >= 1 when provided, got {val!r}.")
        if not isinstance(self.relationships, tuple):
            object.__setattr__(self, "relationships", tuple(self.relationships))
        if not isinstance(self.entity_types, tuple):
            object.__setattr__(self, "entity_types", tuple(self.entity_types))
        if not isinstance(self.metadata, tuple):
            object.__setattr__(self, "metadata", tuple(self.metadata))

    def related_ids(self, rel_type: RelationshipType) -> tuple[str, ...]:
        """Return all linked block IDs for a given relationship type in order."""
        out: list[str] = []
        for rel in self.relationships:
            if rel.rel_type is rel_type:
                out.extend(rel.ids)
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "block_type": self.block_type.value,
            "page": self.page,
            "geometry": self.geometry.to_dict() if self.geometry else None,
            "raw_text": self.raw_text,
            "confidence": round(self.confidence, 4) if self.confidence is not None else None,
            "engine_confidence": (
                round(self.engine_confidence, 4) if self.engine_confidence is not None else None
            ),
            "relationships": [r.to_dict() for r in self.relationships],
            "trust_boundary": self.trust_boundary,
        }
        if self.entity_types:
            payload["entity_types"] = [e.value for e in self.entity_types]
        if self.row_index is not None:
            payload["row_index"] = self.row_index
        if self.column_index is not None:
            payload["column_index"] = self.column_index
        if self.row_span is not None:
            payload["row_span"] = self.row_span
        if self.column_span is not None:
            payload["column_span"] = self.column_span
        if self.layout_label is not None:
            payload["layout_label"] = self.layout_label
        if self.query is not None:
            payload["query"] = self.query
        if self.script is not None:
            payload["script"] = self.script.value
        if self.reading_order is not None:
            payload["reading_order"] = self.reading_order
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DocGraphBlock:
        meta_raw = data.get("metadata") or {}
        if isinstance(meta_raw, Mapping):
            meta_tuple = tuple(sorted((str(k), str(v)) for k, v in meta_raw.items()))
        else:
            meta_tuple = tuple((str(k), str(v)) for k, v in meta_raw)
        script_val = data.get("script")
        return cls(
            id=str(data["id"]),
            block_type=BlockType(data["block_type"]),
            page=int(data.get("page", 1)),
            geometry=(
                NormalizedGeometry.from_dict(data["geometry"])
                if data.get("geometry") is not None
                else None
            ),
            raw_text=data.get("raw_text"),
            confidence=(
                float(data["confidence"]) if data.get("confidence") is not None else None
            ),
            engine_confidence=(
                float(data["engine_confidence"])
                if data.get("engine_confidence") is not None
                else None
            ),
            relationships=tuple(
                Relationship.from_dict(r) for r in data.get("relationships", ())
            ),
            entity_types=tuple(EntityType(e) for e in data.get("entity_types", ())),
            row_index=int(data["row_index"]) if data.get("row_index") is not None else None,
            column_index=(
                int(data["column_index"]) if data.get("column_index") is not None else None
            ),
            row_span=int(data["row_span"]) if data.get("row_span") is not None else None,
            column_span=(
                int(data["column_span"]) if data.get("column_span") is not None else None
            ),
            layout_label=data.get("layout_label"),
            query=data.get("query"),
            script=ScriptType(script_val) if script_val is not None else None,
            reading_order=(
                int(data["reading_order"]) if data.get("reading_order") is not None else None
            ),
            trust_boundary=str(data.get("trust_boundary", "UNTRUSTED_DATA")),
            metadata=meta_tuple,
        )


@dataclass(frozen=True)
class DocGraphDocument:
    """Complete immutable Baatcheet-DocGraph v1 document container."""

    doc_id: str
    blocks: tuple[DocGraphBlock, ...]
    page_count: int = 1
    schema_version: str = SCHEMA_VERSION
    trust_boundary: str = "UNTRUSTED_DATA"
    source_sha256: str | None = None
    image_width: int | None = None
    image_height: int | None = None
    engine_id: str = "unknown"
    model_version: str = "unknown"
    offline: bool = True
    accuracy_status: str = "not_measured"
    metadata: tuple[tuple[str, str], ...] = ()
    _index: dict[str, DocGraphBlock] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.doc_id:
            raise ValueError("DocGraphDocument.doc_id must be non-empty.")
        if not self.offline:
            raise ValueError("Cloud/online DocGraph is forbidden: offline must be True.")
        if self.trust_boundary != "UNTRUSTED_DATA":
            raise ValueError("DocGraphDocument.trust_boundary must remain 'UNTRUSTED_DATA'.")
        if self.page_count < 1:
            raise ValueError(f"page_count must be >= 1, got {self.page_count}.")
        if not isinstance(self.blocks, tuple):
            object.__setattr__(self, "blocks", tuple(self.blocks))
        if not isinstance(self.metadata, tuple):
            object.__setattr__(self, "metadata", tuple(self.metadata))
        index: dict[str, DocGraphBlock] = {}
        for blk in self.blocks:
            index.setdefault(blk.id, blk)
        object.__setattr__(self, "_index", index)

    def block_by_id(self, block_id: str) -> DocGraphBlock | None:
        return self._index.get(block_id)

    def blocks_of_type(self, block_type: BlockType) -> tuple[DocGraphBlock, ...]:
        return tuple(b for b in self.blocks if b.block_type is block_type)

    def children_of(self, block_id: str) -> tuple[DocGraphBlock, ...]:
        parent = self._index.get(block_id)
        if parent is None:
            return ()
        return tuple(
            self._index[cid]
            for cid in parent.related_ids(RelationshipType.CHILD)
            if cid in self._index
        )

    def value_blocks_of(self, key_block_id: str) -> tuple[DocGraphBlock, ...]:
        key_blk = self._index.get(key_block_id)
        if key_blk is None:
            return ()
        return tuple(
            self._index[vid]
            for vid in key_blk.related_ids(RelationshipType.VALUE)
            if vid in self._index
        )

    def answers_of(self, block_id: str) -> tuple[DocGraphBlock, ...]:
        blk = self._index.get(block_id)
        if blk is None:
            return ()
        return tuple(
            self._index[aid]
            for aid in blk.related_ids(RelationshipType.ANSWER)
            if aid in self._index
        )

    def resolve_block_text(self, block: DocGraphBlock) -> str:
        """Resolve text from raw_text or descendant WORD/LINE CHILD blocks."""
        if block.raw_text is not None:
            return block.raw_text
        parts: list[str] = []
        for child in self.children_of(block.id):
            txt = self.resolve_block_text(child)
            if txt:
                parts.append(txt)
        sep = "\n" if block.block_type in (BlockType.PAGE, BlockType.LAYOUT, BlockType.TABLE) else " "
        return sep.join(parts)

    def validate_integrity(self) -> list[str]:
        """Validate structural, ID, relationship, and CELL coordinate integrity."""
        errors: list[str] = []
        seen_ids: set[str] = set()
        for blk in self.blocks:
            if blk.id in seen_ids:
                errors.append(f"Duplicate block ID: {blk.id}")
            seen_ids.add(blk.id)
            if blk.trust_boundary != "UNTRUSTED_DATA":
                errors.append(f"Block {blk.id} violated trust_boundary={blk.trust_boundary!r}")
            if blk.page > self.page_count:
                errors.append(f"Block {blk.id} page={blk.page} exceeds page_count={self.page_count}")
            if blk.block_type is BlockType.CELL:
                if blk.row_index is None or blk.column_index is None:
                    errors.append(f"CELL block {blk.id} missing row_index or column_index")
            if blk.block_type is BlockType.KEY_VALUE_SET and not blk.entity_types:
                errors.append(f"KEY_VALUE_SET block {blk.id} missing entity_types")

        for blk in self.blocks:
            for rel in blk.relationships:
                for target_id in rel.ids:
                    if target_id not in seen_ids:
                        errors.append(
                            f"Dangling {rel.rel_type.value} edge: {blk.id} -> {target_id}"
                        )
        return errors

    def extract_key_values(self) -> list[dict[str, Any]]:
        """Extract resolved KEY -> VALUE pairs via KEY_VALUE_SET VALUE links."""
        pairs: list[dict[str, Any]] = []
        for blk in self.blocks:
            if blk.block_type is BlockType.KEY_VALUE_SET and EntityType.KEY in blk.entity_types:
                key_text = self.resolve_block_text(blk).strip()
                vals = self.value_blocks_of(blk.id)
                val_text = " ".join(self.resolve_block_text(v).strip() for v in vals).strip()
                pairs.append(
                    {
                        "key_id": blk.id,
                        "value_ids": [v.id for v in vals],
                        "key": key_text,
                        "value": val_text,
                        "confidence": blk.confidence,
                        "trust_boundary": blk.trust_boundary,
                    }
                )
        return pairs

    def extract_tables(self) -> list[dict[str, Any]]:
        """Reconstruct structured table grids honoring row_span / column_span."""
        tables: list[dict[str, Any]] = []
        for tbl in self.blocks_of_type(BlockType.TABLE):
            cells = [c for c in self.children_of(tbl.id) if c.block_type is BlockType.CELL]
            if not cells:
                tables.append({"table_id": tbl.id, "rows": 0, "cols": 0, "grid": [], "cells": []})
                continue
            max_r = max((c.row_index or 1) + (c.row_span or 1) - 1 for c in cells)
            max_c = max((c.column_index or 1) + (c.column_span or 1) - 1 for c in cells)
            grid: list[list[str]] = [["" for _ in range(max_c)] for _ in range(max_r)]
            cell_records: list[dict[str, Any]] = []
            for cell in cells:
                r0 = (cell.row_index or 1) - 1
                c0 = (cell.column_index or 1) - 1
                rs = cell.row_span or 1
                cs = cell.column_span or 1
                text = self.resolve_block_text(cell).strip()
                for dr in range(rs):
                    for dc in range(cs):
                        if 0 <= r0 + dr < max_r and 0 <= c0 + dc < max_c:
                            grid[r0 + dr][c0 + dc] = text
                cell_records.append(
                    {
                        "cell_id": cell.id,
                        "row_index": r0 + 1,
                        "column_index": c0 + 1,
                        "row_span": rs,
                        "column_span": cs,
                        "text": text,
                    }
                )
            tables.append(
                {
                    "table_id": tbl.id,
                    "rows": max_r,
                    "cols": max_c,
                    "grid": grid,
                    "cells": cell_records,
                }
            )
        return tables

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "doc_id": self.doc_id,
            "page_count": self.page_count,
            "trust_boundary": self.trust_boundary,
            "offline": self.offline,
            "accuracy_status": self.accuracy_status,
            "source_sha256": self.source_sha256,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "engine_id": self.engine_id,
            "model_version": self.model_version,
            "metadata": dict(self.metadata),
            "blocks": [b.to_dict() for b in self.blocks],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DocGraphDocument:
        meta_raw = data.get("metadata") or {}
        meta_tuple = tuple(sorted((str(k), str(v)) for k, v in meta_raw.items()))
        return cls(
            doc_id=str(data["doc_id"]),
            blocks=tuple(DocGraphBlock.from_dict(b) for b in data.get("blocks", ())),
            page_count=int(data.get("page_count", 1)),
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            trust_boundary=str(data.get("trust_boundary", "UNTRUSTED_DATA")),
            source_sha256=data.get("source_sha256"),
            image_width=int(data["image_width"]) if data.get("image_width") is not None else None,
            image_height=(
                int(data["image_height"]) if data.get("image_height") is not None else None
            ),
            engine_id=str(data.get("engine_id", "unknown")),
            model_version=str(data.get("model_version", "unknown")),
            offline=bool(data.get("offline", True)),
            accuracy_status=str(data.get("accuracy_status", "not_measured")),
            metadata=meta_tuple,
        )

    @classmethod
    def from_json(cls, raw_json: str) -> DocGraphDocument:
        return cls.from_dict(json.loads(raw_json))


def _estimate_word_boxes(
    line_bbox: BoundingBox | None,
    words: Sequence[str],
    image_width: int | None,
    image_height: int | None,
) -> list[NormalizedGeometry | None]:
    if not words:
        return []
    if line_bbox is None or not image_width or not image_height:
        return [None] * len(words)
    total_chars = sum(max(1, len(w)) for w in words) + max(0, len(words) - 1)
    cursor = line_bbox.x1
    width = line_bbox.width
    geometries: list[NormalizedGeometry | None] = []
    for i, word in enumerate(words):
        frac = max(1, len(word)) / max(1, total_chars)
        w_px = width * frac
        wx1 = cursor
        wx2 = min(line_bbox.x2, cursor + w_px)
        geometries.append(
            NormalizedGeometry.from_pixel_bbox(
                BoundingBox(wx1, line_bbox.y1, max(wx1, wx2), line_bbox.y2),
                image_width=image_width,
                image_height=image_height,
            )
        )
        cursor = wx2 + (width / max(1, total_chars) if i < len(words) - 1 else 0.0)
    return geometries


def _convert_line(
    line: OcrLine,
    *,
    line_id: str,
    page: int,
    image_width: int | None,
    image_height: int | None,
    block_out: list[DocGraphBlock],
) -> tuple[str, list[str]]:
    line_geom = (
        NormalizedGeometry.from_pixel_bbox(line.bounding_box, image_width, image_height)
        if line.bounding_box is not None and image_width and image_height
        else None
    )
    words = [w for w in line.text.split() if w]
    word_geoms = _estimate_word_boxes(line.bounding_box, words, image_width, image_height)
    word_ids: list[str] = []
    cal_conf = round(line.calibrated_confidence * 100.0, 4) if line.calibrated_confidence is not None else None
    eng_conf = round(line.engine_confidence * 100.0, 4) if line.engine_confidence is not None else None

    for idx, (word, w_geom) in enumerate(zip(words, word_geoms)):
        wid = f"{line_id}_w{idx}"
        word_ids.append(wid)
        block_out.append(
            DocGraphBlock(
                id=wid,
                block_type=BlockType.WORD,
                page=page,
                geometry=w_geom,
                raw_text=word,
                confidence=cal_conf,
                engine_confidence=eng_conf,
                script=line.script,
                reading_order=idx,
                trust_boundary="UNTRUSTED_DATA",
                metadata=(("bbox_source", "estimated_from_line"),) if w_geom is not None else (),
            )
        )

    rels = (Relationship(RelationshipType.CHILD, tuple(word_ids)),) if word_ids else ()
    block_out.append(
        DocGraphBlock(
            id=line_id,
            block_type=BlockType.LINE,
            page=page,
            geometry=line_geom,
            raw_text=line.text,
            confidence=cal_conf,
            engine_confidence=eng_conf,
            relationships=rels,
            script=line.script,
            reading_order=line.reading_order,
            trust_boundary="UNTRUSTED_DATA",
        )
    )
    return line_id, word_ids


def ocr_result_to_docgraph(
    result: OcrResult,
    *,
    doc_id: str | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
) -> DocGraphDocument:
    """Convert a flat immutable OcrResult into a Baatcheet-DocGraph v1 document.

    Guarantees:
    - Never copies raw engine_confidence into calibrated confidence (stays None unless calibrated).
    - Keeps raw_text strictly immutable and trust_boundary='UNTRUSTED_DATA'.
    - Normalizes pixel bounding boxes into [0.0, 1.0] when image dimensions are supplied.
    """
    prov = result.provenance_dict
    resolved_sha = prov.get("source_sha256")
    resolved_doc_id = doc_id or (
        f"doc_{resolved_sha[:12]}"
        if resolved_sha
        else f"doc_{hashlib.sha256(result.raw_text.encode('utf-8')).hexdigest()[:12]}"
    )

    blocks: list[DocGraphBlock] = []
    page_children: list[str] = []

    if result.regions:
        regions: Sequence[OcrRegion] = result.regions
        for r_idx, region in enumerate(regions):
            layout_id = f"{resolved_doc_id}_p1_layout{r_idx}"
            line_ids: list[str] = []
            for l_idx, line in enumerate(region.lines):
                lid = f"{layout_id}_l{l_idx}"
                _convert_line(
                    line,
                    line_id=lid,
                    page=1,
                    image_width=image_width,
                    image_height=image_height,
                    block_out=blocks,
                )
                line_ids.append(lid)
            reg_geom = (
                NormalizedGeometry.from_pixel_bbox(region.bounding_box, image_width, image_height)
                if region.bounding_box is not None and image_width and image_height
                else None
            )
            blocks.append(
                DocGraphBlock(
                    id=layout_id,
                    block_type=BlockType.LAYOUT,
                    page=1,
                    geometry=reg_geom,
                    raw_text=None,
                    confidence=None,
                    relationships=(
                        (Relationship(RelationshipType.CHILD, tuple(line_ids)),)
                        if line_ids
                        else ()
                    ),
                    layout_label=region.region_type,
                    script=region.script,
                    reading_order=region.reading_order,
                    trust_boundary="UNTRUSTED_DATA",
                )
            )
            page_children.append(layout_id)
    elif result.lines:
        layout_id = f"{resolved_doc_id}_p1_layout0"
        line_ids = []
        for l_idx, line in enumerate(result.lines):
            lid = f"{layout_id}_l{l_idx}"
            _convert_line(
                line,
                line_id=lid,
                page=1,
                image_width=image_width,
                image_height=image_height,
                block_out=blocks,
            )
            line_ids.append(lid)
        blocks.append(
            DocGraphBlock(
                id=layout_id,
                block_type=BlockType.LAYOUT,
                page=1,
                geometry=None,
                raw_text=None,
                confidence=None,
                relationships=(
                    (Relationship(RelationshipType.CHILD, tuple(line_ids)),)
                    if line_ids
                    else ()
                ),
                layout_label="body",
                reading_order=0,
                trust_boundary="UNTRUSTED_DATA",
            )
        )
        page_children.append(layout_id)
    elif result.raw_text:
        layout_id = f"{resolved_doc_id}_p1_layout0"
        line_ids = []
        for l_idx, text_line in enumerate(result.raw_text.splitlines()):
            if not text_line:
                continue
            lid = f"{layout_id}_l{l_idx}"
            _convert_line(
                OcrLine(text=text_line, reading_order=l_idx),
                line_id=lid,
                page=1,
                image_width=image_width,
                image_height=image_height,
                block_out=blocks,
            )
            line_ids.append(lid)
        if line_ids:
            blocks.append(
                DocGraphBlock(
                    id=layout_id,
                    block_type=BlockType.LAYOUT,
                    page=1,
                    relationships=(Relationship(RelationshipType.CHILD, tuple(line_ids)),),
                    layout_label="body",
                    reading_order=0,
                    trust_boundary="UNTRUSTED_DATA",
                )
            )
            page_children.append(layout_id)

    page_id = f"{resolved_doc_id}_p1"
    page_geom = NormalizedGeometry(
        bounding_box=NormalizedBoundingBox(0.0, 0.0, 1.0, 1.0),
        polygon=NormalizedBoundingBox(0.0, 0.0, 1.0, 1.0).to_polygon(),
    )
    page_block = DocGraphBlock(
        id=page_id,
        block_type=BlockType.PAGE,
        page=1,
        geometry=page_geom,
        raw_text=result.raw_text,
        confidence=None,
        relationships=(
            (Relationship(RelationshipType.CHILD, tuple(page_children)),)
            if page_children
            else ()
        ),
        trust_boundary="UNTRUSTED_DATA",
    )

    # Order PAGE first, then LAYOUT/LINE/WORD stably.
    ordered_blocks = tuple([page_block] + list(reversed(blocks)))
    return DocGraphDocument(
        doc_id=resolved_doc_id,
        blocks=ordered_blocks,
        page_count=1,
        source_sha256=resolved_sha,
        image_width=image_width,
        image_height=image_height,
        engine_id=result.engine_id,
        model_version=result.model_version,
        offline=result.offline,
        accuracy_status=result.accuracy_status,
        metadata=(
            ("preprocessing_id", result.preprocessing_id),
            ("ocr_status", result.status.value),
        ),
    )
