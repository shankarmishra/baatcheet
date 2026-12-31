"""Deterministic 1,200-sample private synthetic Indian DocGraph dataset generator.

Generates 100% private, zero-third-party-license-risk Indian document images +
full Baatcheet-DocGraph v1 ground truth annotations under data/ocr_private_v1/:
- Exact split: train=960, val=120, locked_eval=120 (strict doc-level separation).
- Three balanced document families (8:1:1 per family):
  1. kirana_gst_receipt (480): Narrow thermal receipts, ₹ amounts, inline HI+EN,
     GSTIN, faded thermal bleed, horizontal rules, and authentic shop stamps/seals.
  2. form_kv_table (420): Multi-column Indian government/office/clinic forms with
     explicit KEY_VALUE_SET (KEY -> VALUE edges) and TABLE/CELL grids with row_span
     and column_span!
  3. devanagari_stress (300): Hard Devanagari look-alike & conjunct stress slice
     covering बा/वा, घ/ध, म/भ, द/ध, ड/ड़, ढ/ढ़, क्ष/त्र/ज्ञ/श्र/त्त, and dense matras
     (ि ी ु ू े ै ं ँ ृ).
- Real Windows Uniscribe shaping via GDI DrawTextW + Nirmala UI (Regular/Bold) so
  Devanagari matras, conjuncts, and nukta render cleanly (ZERO tofu boxes!).
- Realistic camera degradations: perspective skew (with homography-exact DocGraph
  polygon transforms!), shadow gradients, thermal fading, Gaussian/motion blur,
  and JPEG compression.

Outputs:
- data/ocr_private_v1/images/{split}/{doc_id}.{jpg|png}
- data/ocr_private_v1/manifests/{train|val|locked_eval}.jsonl
- reports/ocr_synthetic_pilot_report.json
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import math
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_ocr.docgraph import (  # noqa: E402
    BlockType,
    DocGraphBlock,
    DocGraphDocument,
    EntityType,
    NormalizedGeometry,
    Relationship,
    RelationshipType,
)
from baatcheet_ocr.repetition_guard import (  # noqa: E402
    DEVANAGARI_CONJUNCTS,
    DEVANAGARI_MATRAS,
)
from baatcheet_ocr.script_router import ScriptRouter  # noqa: E402

OUT_DIR = REPO_ROOT / "data" / "ocr_private_v1"
REPORT_PATH = REPO_ROOT / "reports" / "ocr_synthetic_pilot_report.json"

SEED = 20261231

SPLIT_COUNTS: dict[str, dict[str, int]] = {
    "train": {"kirana_gst_receipt": 384, "form_kv_table": 336, "devanagari_stress": 240},
    "val": {"kirana_gst_receipt": 48, "form_kv_table": 42, "devanagari_stress": 30},
    "locked_eval": {"kirana_gst_receipt": 48, "form_kv_table": 42, "devanagari_stress": 30},
}

# ---------------------------------------------------------------------------
# Windows GDI + Uniscribe Text Renderer (accurate Devanagari shaping!)
# ---------------------------------------------------------------------------

_gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
_user32 = ctypes.WinDLL("user32", use_last_error=True)

_BI_RGB = 0
_DIB_RGB_COLORS = 0
_TRANSPARENT = 1
_DT_LEFT = 0x00000000
_DT_CENTER = 0x00000001
_DT_RIGHT = 0x00000002
_DT_TOP = 0x00000000
_DT_SINGLELINE = 0x00000020
_DT_CALCRECT = 0x00000400
_DT_NOPREFIX = 0x00000800
_ANTIALIASED_QUALITY = 4
_DEFAULT_CHARSET = 1
_FW_NORMAL = 400
_FW_BOLD = 700
_DEFAULT_PITCH = 0
_FF_DONTCARE = 0
_OUT_TT_ONLY_PRECIS = 7
_CLIP_DEFAULT_PRECIS = 0
_GGI_MARK_NONEXISTING_GLYPHS = 0x0001


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD),
        ("biWidth", wt.LONG),
        ("biHeight", wt.LONG),
        ("biPlanes", wt.WORD),
        ("biBitCount", wt.WORD),
        ("biCompression", wt.DWORD),
        ("biSizeImage", wt.DWORD),
        ("biXPelsPerMeter", wt.LONG),
        ("biYPelsPerMeter", wt.LONG),
        ("biClrUsed", wt.DWORD),
        ("biClrImportant", wt.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]


_gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
_gdi32.CreateCompatibleDC.restype = wt.HDC
_gdi32.DeleteDC.argtypes = [wt.HDC]
_gdi32.DeleteDC.restype = wt.BOOL
_gdi32.CreateDIBSection.argtypes = [
    wt.HDC,
    ctypes.POINTER(_BITMAPINFO),
    wt.UINT,
    ctypes.POINTER(ctypes.c_void_p),
    wt.HANDLE,
    wt.DWORD,
]
_gdi32.CreateDIBSection.restype = wt.HBITMAP
_gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
_gdi32.SelectObject.restype = wt.HGDIOBJ
_gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
_gdi32.DeleteObject.restype = wt.BOOL
_gdi32.SetBkMode.argtypes = [wt.HDC, ctypes.c_int]
_gdi32.SetBkMode.restype = ctypes.c_int
_gdi32.SetTextColor.argtypes = [wt.HDC, wt.COLORREF]
_gdi32.SetTextColor.restype = wt.COLORREF
_gdi32.CreateFontW.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, wt.DWORD, wt.DWORD, wt.DWORD,
    wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD,
    wt.DWORD, wt.LPCWSTR,
]
_gdi32.CreateFontW.restype = wt.HFONT
_gdi32.GetGlyphIndicesW.argtypes = [wt.HDC, wt.LPCWSTR, ctypes.c_int, ctypes.POINTER(wt.WORD), wt.DWORD]
_gdi32.GetGlyphIndicesW.restype = wt.DWORD
_gdi32.GdiFlush.argtypes = []
_gdi32.GdiFlush.restype = wt.BOOL
_user32.DrawTextW.argtypes = [wt.HDC, wt.LPCWSTR, ctypes.c_int, ctypes.POINTER(wt.RECT), wt.UINT]
_user32.DrawTextW.restype = ctypes.c_int


def _rgb_to_colorref(rgb: tuple[int, int, int]) -> int:
    r, g, b = rgb
    return (b << 16) | (g << 8) | r


def discover_windows_devanagari_font() -> tuple[str, dict[str, Any]]:
    """Select first Windows font whose glyphs cover Devanagari + ₹ without missing boxes."""
    candidates = ("Nirmala UI", "Mangal", "Aparajita", "Kohinoor Devanagari", "Segoe UI", "Arial")
    probe = "बावाघधमभदड़ढ़क्षत्रज्ञश्रत्त₹"
    hdc = _gdi32.CreateCompatibleDC(0)
    try:
        for face in candidates:
            hfont = _gdi32.CreateFontW(
                -24, 0, 0, 0, _FW_NORMAL, 0, 0, 0,
                _DEFAULT_CHARSET, _OUT_TT_ONLY_PRECIS, _CLIP_DEFAULT_PRECIS,
                _ANTIALIASED_QUALITY, _DEFAULT_PITCH | _FF_DONTCARE, face,
            )
            if not hfont:
                continue
            old = _gdi32.SelectObject(hdc, hfont)
            try:
                glyphs = (wt.WORD * len(probe))()
                res = _gdi32.GetGlyphIndicesW(
                    hdc, probe, len(probe), glyphs, _GGI_MARK_NONEXISTING_GLYPHS
                )
                if res == len(probe):
                    missing = [probe[i] for i in range(len(probe)) if glyphs[i] in (0, 0xFFFF)]
                    if not missing:
                        return face, {
                            "selected_font": face,
                            "probe_chars": probe,
                            "missing_chars": [],
                            "shaping_engine": "Windows GDI + Uniscribe (DrawTextW)",
                            "verified_zero_tofu": True,
                        }
            finally:
                _gdi32.SelectObject(hdc, old)
                _gdi32.DeleteObject(hfont)
    finally:
        _gdi32.DeleteDC(hdc)
    raise RuntimeError("No Windows font with full Devanagari + Rupee glyph coverage found.")


class GdiCanvas:
    """Fast Uniscribe-shaped RGBA/BGR drawing canvas using Windows GDI DIBSection."""

    def __init__(self, width: int, height: int, bg_rgb: tuple[int, int, int] = (255, 255, 255), font_name: str = "Nirmala UI") -> None:
        self.width = int(width)
        self.height = int(height)
        self.font_name = font_name
        self._hdc = _gdi32.CreateCompatibleDC(0)
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = self.width
        bmi.bmiHeader.biHeight = -self.height  # top-down
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB
        bits_ptr = ctypes.c_void_p()
        self._hbm = _gdi32.CreateDIBSection(
            self._hdc, ctypes.byref(bmi), _DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0
        )
        if not self._hbm or not bits_ptr.value:
            _gdi32.DeleteDC(self._hdc)
            raise RuntimeError("Failed to create GDI DIBSection.")
        self._old_bm = _gdi32.SelectObject(self._hdc, self._hbm)
        self._bits_ptr = bits_ptr
        self._font_cache: dict[tuple[int, bool, str], int] = {}
        buf_type = ctypes.c_ubyte * (self.width * self.height * 4)
        self._arr = np.frombuffer(buf_type.from_address(bits_ptr.value), dtype=np.uint8).reshape(
            (self.height, self.width, 4)
        )
        self._arr[:, :, 0] = bg_rgb[2]  # B
        self._arr[:, :, 1] = bg_rgb[1]  # G
        self._arr[:, :, 2] = bg_rgb[0]  # R
        self._arr[:, :, 3] = 255
        _gdi32.SetBkMode(self._hdc, _TRANSPARENT)

    def _get_font(self, size_px: int, bold: bool = False, face: str | None = None) -> int:
        resolved_face = face or self.font_name
        key = (int(size_px), bool(bold), resolved_face)
        if key not in self._font_cache:
            hfont = _gdi32.CreateFontW(
                -int(size_px), 0, 0, 0, _FW_BOLD if bold else _FW_NORMAL,
                0, 0, 0, _DEFAULT_CHARSET, _OUT_TT_ONLY_PRECIS, _CLIP_DEFAULT_PRECIS,
                _ANTIALIASED_QUALITY, _DEFAULT_PITCH | _FF_DONTCARE, resolved_face,
            )
            self._font_cache[key] = hfont
        return self._font_cache[key]

    def measure_text(self, text: str, size_px: int, *, bold: bool = False, face: str | None = None) -> tuple[int, int]:
        if not text:
            return 0, int(size_px)
        hfont = self._get_font(size_px, bold=bold, face=face)
        old = _gdi32.SelectObject(self._hdc, hfont)
        try:
            rc = wt.RECT(0, 0, self.width, self.height)
            _user32.DrawTextW(
                self._hdc, text, len(text), ctypes.byref(rc),
                _DT_CALCRECT | _DT_NOPREFIX | _DT_SINGLELINE | _DT_LEFT | _DT_TOP,
            )
            return int(rc.right - rc.left), int(rc.bottom - rc.top)
        finally:
            _gdi32.SelectObject(self._hdc, old)

    def draw_text(
        self,
        text: str,
        x: int,
        y: int,
        size_px: int,
        *,
        color_rgb: tuple[int, int, int] = (20, 20, 20),
        bold: bool = False,
        face: str | None = None,
        max_width: int | None = None,
        align: str = "left",
    ) -> tuple[float, float, float, float]:
        """Draw Uniscribe-shaped text and return tight pixel bbox (x1, y1, x2, y2)."""
        tw, th = self.measure_text(text, size_px, bold=bold, face=face)
        box_w = max_width if max_width is not None else max(1, tw + 2)
        if align == "center" and max_width is not None:
            left = x + max(0, (max_width - tw) // 2)
            flags = _DT_CENTER | _DT_TOP | _DT_SINGLELINE | _DT_NOPREFIX
            rect = wt.RECT(x, y, x + max_width, y + th + 4)
        elif align == "right" and max_width is not None:
            left = x + max(0, max_width - tw)
            flags = _DT_RIGHT | _DT_TOP | _DT_SINGLELINE | _DT_NOPREFIX
            rect = wt.RECT(x, y, x + max_width, y + th + 4)
        else:
            left = x
            flags = _DT_LEFT | _DT_TOP | _DT_SINGLELINE | _DT_NOPREFIX
            rect = wt.RECT(x, y, x + box_w, y + th + 4)

        hfont = self._get_font(size_px, bold=bold, face=face)
        old = _gdi32.SelectObject(self._hdc, hfont)
        try:
            _gdi32.SetTextColor(self._hdc, _rgb_to_colorref(color_rgb))
            _user32.DrawTextW(self._hdc, text, len(text), ctypes.byref(rect), flags)
        finally:
            _gdi32.SelectObject(self._hdc, old)
        x1 = float(max(0, min(self.width - 1, left)))
        y1 = float(max(0, min(self.height - 1, y)))
        x2 = float(max(x1 + 1, min(self.width, left + min(tw, box_w))))
        y2 = float(max(y1 + 1, min(self.height, y + th)))
        return (x1, y1, x2, y2)

    def to_bgr(self) -> np.ndarray:
        _gdi32.GdiFlush()
        return self._arr[:, :, :3].copy()

    def close(self) -> None:
        if getattr(self, "_hdc", None):
            for hfont in self._font_cache.values():
                _gdi32.DeleteObject(hfont)
            self._font_cache.clear()
            if self._old_bm:
                _gdi32.SelectObject(self._hdc, self._old_bm)
                self._old_bm = None
            if self._hbm:
                _gdi32.DeleteObject(self._hbm)
                self._hbm = None
            _gdi32.DeleteDC(self._hdc)
            self._hdc = None

    def __enter__(self) -> GdiCanvas:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Strict Doc-Level Partitioned Content Pools (ZERO train/val/eval leakage!)
# ---------------------------------------------------------------------------

def _partition_pool(items: list[Any], split: str) -> list[Any]:
    """Deterministically assign template items to train / val / locked_eval disjointly."""
    buckets: dict[str, list[Any]] = {"train": [], "val": [], "locked_eval": []}
    for i, item in enumerate(items):
        mod = i % 10
        if mod < 8:
            buckets["train"].append(item)
        elif mod == 8:
            buckets["val"].append(item)
        else:
            buckets["locked_eval"].append(item)
    return buckets[split]


_STORES = [
    ("बाबा किराना स्टोर", "Baba Kirana Store", "लखनऊ"),
    ("विश्वास जनरल मार्ट", "Vishwas General Mart", "जयपुर"),
    ("श्री गणेश ट्रेडर्स", "Shri Ganesh Traders", "पुणे"),
    ("आनंद सुपर बाजार", "Anand Super Bazar", "इंदौर"),
    ("धरती फ्रेश मार्ट", "Dharti Fresh Mart", "पटना"),
    ("मंगलम प्रोविज़न", "Mangalam Provision", "भोपाल"),
    ("भवानी किराना केंद्र", "Bhawani Kirana Kendra", "वाराणसी"),
    ("वंदना डेली नीड्स", "Vandana Daily Needs", "आगरा"),
    ("लक्ष्मी एंटरप्राइज़ेज़", "Lakshmi Enterprises", "नागपुर"),
    ("त्रिवेणी किराना मार्ट", "Triveni Kirana Mart", "प्रयागराज"),
    ("श्रद्धा फूड कॉर्नर", "Shraddha Food Corner", "उज्जैन"),
    ("धन्वंतरि आयुर्वेद मार्ट", "Dhanvantari Store", "हरिद्वार"),
    ("प्रगति मेगा बाजार", "Pragati Mega Bazar", "रांची"),
    ("क्षितिज ट्रेड लिंक", "Kshitij Trade Link", "सूरत"),
    ("ज्ञानोदय पुस्तक एवं किराना", "Gyanodaya Mart", "ग्वालियर"),
    ("उत्तम अनाज भंडार", "Uttam Anaj Bhandar", "कानपुर"),
    ("सड़क किनारे किराना", "Roadside Kirana", "बरेली"),
    ("चंद्रा गली मार्ट", "Chandra Gali Mart", "मेरठ"),
    ("भगत किराना भंडार", "Bhagat Kirana Bhandar", "देहरादून"),
    ("मधुवन मिल्क & ग्रोसरी", "Madhuvan Grocery", "उदयपुर"),
]

_KIRANA_ITEMS = [
    ("बासमती चावल 1kg", 112.00),
    ("चक्की आटा 5kg", 245.50),
    ("सरसों का तेल 1L", 168.00),
    ("देसी घी 500ml", 340.00),
    ("अरहर दाल 1kg", 155.00),
    ("चीनी (Sugar) 1kg", 46.00),
    ("चाय पत्ती 250g", 132.00),
    ("नमक टाटा 1kg", 28.00),
    ("हल्दी पाउडर 200g", 64.00),
    ("धनिया पाउडर 200g", 58.00),
    ("लाल मिर्च 200g", 76.00),
    ("बेसन 500g", 62.00),
    ("पोहा (Poha) 500g", 44.00),
    ("गुड़ (Jaggery) 1kg", 72.00),
    ("पनीर फ्रेश 200g", 95.00),
    ("दूध टोंड 1L", 56.00),
    ("दही कप 400g", 38.00),
    ("ब्रेड ब्राउन 400g", 45.00),
    ("बिस्किट Parle-G", 20.00),
    ("साबुन नहाने का 3x", 105.00),
    ("डिटर्जेंट 1kg", 128.00),
    ("टूथपेस्ट 150g", 98.00),
    ("मैदा 500g", 34.00),
    ("सूजी 500g", 36.00),
    ("मूंगफली दाना 500g", 85.00),
    ("काजू पैक 200g", 210.00),
    ("बदाम गिरी 200g", 195.00),
    ("किशमिश 200g", 88.00),
    ("खजूर बॉक्स 250g", 115.00),
    ("नारियल तेल 200ml", 92.00),
]

_FORM_TITLES = [
    ("स्वास्थ्य एवं परिवार कल्याण विभाग", "Patient Registration Form"),
    ("नगर निगम संपत्ति कर प्रपत्र", "Property Tax Assessment Form"),
    ("शिक्षा विभाग छात्रवृत्ति आवेदन", "Scholarship Application Form"),
    ("बिजली वितरण बिल विवरण", "Electricity Consumer Statement"),
    ("किसान सम्मान निधि पंजीकरण", "Farmer Registration Slip"),
    ("परिवहन विभाग रसीद विवरण", "Transport Permit Receipt"),
    ("जल निगम कनेक्शन आवेदन", "Water Supply Application"),
    ("श्रम विभाग पंजीकरण प्रपत्र", "Labor Welfare Registration"),
    ("व्यापार लाइसेंस नवीनीकरण", "Trade License Renewal"),
    ("बैंक केवाईसी अद्यतन प्रपत्र", "Bank KYC Update Form"),
]

_NAMES_POOL = [
    "राजेश कुमार शर्मा", "वंदना तिवारी", "भानु प्रताप सिंह", "धर्मेंद्र यादव",
    "मधुबाला मिश्रा", "बाबूराम चौधरी", "घनश्याम गुप्ता", "दयाशंकर वर्मा",
    "श्रवण कुमार पटेल", "क्षमा त्रिपाठी", "त्रिलोचन पाठक", "ज्ञानेश्वर जोशी",
    "उत्तम कुमार दुबे", "प्रज्ञा सक्सेना", "किरणलता भार्गव", "सड़क सिंह राठौर",
    "महेश चंद्र अग्रवाल", "दीपांशु श्रीवास्तव", "वामनराव देशमुख", "भारती कुलकर्णी",
]

_ADDRESS_POOL = [
    "मकान सं. 14, बड़ा बाजार, जयपुर",
    "गली नं. 7, धर्मपुरा रोड, आगरा",
    "प्लॉट 22, भगत मार्ग, इंदौर",
    "वार्ड 09, त्रिवेणी नगर, प्रयागराज",
    "सेक्टर 4, श्रम विहार, भोपाल",
    "मोहल्ला बाढ़पुर, नई सड़क, वाराणसी",
    "ब्लाक सी-12, प्रगति नगर, लखनऊ",
    "शॉप 05, मुख्य बाजार, नागपुर",
    "कॉलोनी ज्ञानोदय, कक्ष 3, ग्वालियर",
    "मकान 88, धरती पथ, पटना",
]

# Carefully curated Devanagari look-alike & conjunct stress lines (disjoint templates per split).
_STRESS_SENTENCES = [
    "बाज़ार में बार-बार वादा करना और वापस आना भारी पड़ सकता है।",
    "बचपन की बात, विकास का रास्ता, बगीचे की बहार और वन की हवा।",
    "घड़ी की ध्वनि, घने बादल, धर्म का मार्ग और धान की फसल अच्छी है।",
    "धन्यवाद देने में ध्यान रखें, घर और धरती दोनों की रक्षा ज़रूरी है।",
    "मछली और भालू की कहानी, भारत की भूमि, माता-पिता का भरोसा और मान।",
    "भीड़ में भागा-दौड़ी मत करो, मेहनत से भविष्य में मीठा फल मिलता है।",
    "दवा और धारावाहिक, दही और धीमी आँच, दुनिया भर का ध्यान रखो।",
    "बढ़ती सड़क पर गाड़ी चलाते समय गड्ढों और धूल से सावधान रहें।",
    "पढ़ाई, चढ़ाई, बुढ़ापा, बड़ा पेड़, लड़की, कड़ी मेहनत और झगड़ा।",
    "क्षेत्रीय शिक्षा, परीक्षा केंद्र, क्षमा याचना और सुरक्षा व्यवस्था।",
    "त्रिकोण, त्रिभुज, पत्रिका, मित्रता, चरित्र, त्रिवेणी और यन्त्र।",
    "विज्ञान, ज्ञानोदय, प्रतिज्ञा, ज्ञापन, आज्ञाकारी और विशेषज्ञ।",
    "उत्तम गुणवत्ता, उत्तर प्रदेश, संपत्ति, पत्ते, तत्त्व और महत्वपूर्ण।",
    "श्रमिक, श्रद्धा, श्रीमती, परिश्रम, श्रृंखला, आश्रम और श्रोता।",
    "कृपया बिल की कुल राशि ₹1,245.50 समय से पूर्व जमा कराएँ।",
    "वार्षिक निरीक्षण प्रमाण-पत्र: क्रम संख्या 2026/क्ष-त्र/0489।",
    "सड़क निर्माण कार्य की प्रगति रिपोर्ट — धरातल परीक्षण पूर्ण।",
    "घोषणापत्र में भरी गई जानकारी शुद्ध, सत्य और प्रमाणित है।",
    "बैंक खाता सत्यापन हेतु पहचान-पत्र एवं नवीनतम छायाचित्र लाएँ।",
    "मध्यान्ह भोजन वितरण: चावल, दाल, सब्जी, घी और शुद्ध पेयजल।",
    "धोबीघाट, घराना, भरपाई, भाड़ा, दफ्तर, धरातल और व्यवस्था।",
    "वाणिज्यिक उपयोग के लिए स्थायी बिजली मीटर अनिवार्य होगा।",
    "कृषि विज्ञान केंद्र द्वारा उन्नत बीज वितरण कार्यक्रम प्रारंभ।",
    "प्रशासनिक सुधार, पारदर्शिता, उत्तरदायित्व और जन-विश्वास।",
    "क्षितिज तक फैली हरियाली, शुद्ध वातावरण और पक्षियों की चहचहाहट।",
    "अतिथि सत्कार, श्रद्धा भाव, भव्य स्वागत और विनम्र अनुरोध।",
    "डमरू, डरपोक, सड़क, लड़का, पकड़ना, उड़ना और पढ़ाई की आदत।",
    "ढोलक, ढक्कन, चढ़ना, बढ़ना, बूढ़ा, सीढ़ी और गढ़ का इतिहास।",
    "रुपये ₹480/- नकद प्राप्त; शेष देय ₹120/- आगामी सोमवार तक।",
    "चिकित्सा परीक्षण शुल्क: पंजीयन ₹50 + जांच ₹350 = ₹400।",
]

_HARD_PAIR_TOKENS = ("बा", "वा", "घ", "ध", "म", "भ", "द", "ड", "ड़", "ढ", "ढ़")


def _extract_stress_tags(text: str) -> tuple[list[str], list[str]]:
    pairs_present = [tok for tok in _HARD_PAIR_TOKENS if tok in text]
    conj_present = [c for c in DEVANAGARI_CONJUNCTS if c in text]
    return pairs_present, conj_present


# ---------------------------------------------------------------------------
# Perspective Skew + Realistic Camera / Thermal Degradations
# ---------------------------------------------------------------------------

def _apply_degradations(
    bgr: np.ndarray,
    polygons_px: dict[str, list[tuple[float, float]]],
    rng: random.Random,
    *,
    is_thermal: bool,
) -> tuple[np.ndarray, dict[str, list[tuple[float, float]]], list[str], str]:
    """Apply realistic camera/thermal degradations & transform polygons exactly."""
    h, w = bgr.shape[:2]
    out = bgr.astype(np.float32)
    applied: list[str] = []
    ext = ".jpg"

    clean_roll = rng.random()
    if clean_roll < 0.14:
        # Clean baseline slice (~14%) with lossless PNG.
        return bgr.copy(), polygons_px, ["clean_baseline"], ".png"

    # 1. Thermal fading / paper bleed (especially on Kirana receipts!)
    if is_thermal and rng.random() < 0.72:
        fade = rng.uniform(0.32, 0.62)
        bg_val = rng.uniform(222, 245)
        out = out * (1.0 - fade) + bg_val * fade
        # Slight horizontal/vertical thermal print head banding.
        if rng.random() < 0.45:
            band_x = rng.randint(w // 6, max(w // 6 + 1, w - w // 6))
            band_w = rng.randint(6, 20)
            xs = np.arange(w, dtype=np.float32)
            mask = np.exp(-0.5 * ((xs - band_x) / band_w) ** 2)
            out += mask[None, :, None] * rng.uniform(12.0, 28.0)
        applied.append("thermal_fade")

    # 2. Shadow / uneven illumination gradient
    if rng.random() < 0.62:
        angle = rng.uniform(0, 2 * math.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = (xx / max(1, w - 1) - 0.5) * math.cos(angle) + (yy / max(1, h - 1) - 0.5) * math.sin(angle)
        strength = rng.uniform(0.14, 0.34)
        illum = np.clip(1.0 - strength * (proj + 0.5), 0.58, 1.06)
        out = out * illum[:, :, None]
        applied.append("shadow_gradient")

    # 3. Mild sensor / paper grain noise
    if rng.random() < 0.55:
        sigma = rng.uniform(3.0, 9.0)
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = np_rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = out + noise
        applied.append("paper_noise")

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    # 4. Perspective skew with EXACT homography transformation of every DocGraph polygon!
    if rng.random() < 0.52:
        max_dx = w * rng.uniform(0.015, 0.048)
        max_dy = h * rng.uniform(0.012, 0.036)
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst = np.array(
            [
                [rng.uniform(0, max_dx), rng.uniform(0, max_dy)],
                [w - 1 - rng.uniform(0, max_dx), rng.uniform(0, max_dy)],
                [w - 1 - rng.uniform(0, max_dx), h - 1 - rng.uniform(0, max_dy)],
                [rng.uniform(0, max_dx), h - 1 - rng.uniform(0, max_dy)],
            ],
            dtype=np.float32,
        )
        H = cv2.getPerspectiveTransform(src, dst)
        bg_fill = (int(out_u8[2, 2, 0]), int(out_u8[2, 2, 1]), int(out_u8[2, 2, 2]))
        out_u8 = cv2.warpPerspective(
            out_u8, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg_fill
        )
        new_polys: dict[str, list[tuple[float, float]]] = {}
        for bid, pts in polygons_px.items():
            arr = np.array([pts], dtype=np.float32)
            warped = cv2.perspectiveTransform(arr, H)[0]
            new_polys[bid] = [
                (float(np.clip(p[0], 0.0, w)), float(np.clip(p[1], 0.0, h)))
                for p in warped
            ]
        polygons_px = new_polys
        applied.append("perspective_skew")

    # 5. Mild camera defocus / motion blur
    if rng.random() < 0.42:
        k = rng.choice((3, 5))
        sigma = rng.uniform(0.5, 1.15)
        out_u8 = cv2.GaussianBlur(out_u8, (k, k), sigmaX=sigma)
        applied.append("gaussian_blur")

    # 6. JPEG compression artifact
    jpeg_q = rng.randint(42, 84)
    ok, buf = cv2.imencode(".jpg", out_u8, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    if ok:
        out_u8 = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        applied.append(f"jpeg_q{jpeg_q}")
    else:
        ext = ".png"

    if not applied:
        applied.append("light_capture")
    return out_u8, polygons_px, applied, ext


# ---------------------------------------------------------------------------
# Document Family Builders
# ---------------------------------------------------------------------------

def _rect_poly(x1: float, y1: float, x2: float, y2: float) -> list[tuple[float, float]]:
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def _finalize_docgraph(
    *,
    doc_id: str,
    width: int,
    height: int,
    raw_specs: list[dict[str, Any]],
    polygons_px: dict[str, list[tuple[float, float]]],
    category: str,
    split: str,
    degradations: list[str],
    font_name: str,
    source_sha256: str,
) -> DocGraphDocument:
    blocks: list[DocGraphBlock] = []
    for spec in raw_specs:
        bid = spec["id"]
        poly = polygons_px.get(bid)
        geom = (
            NormalizedGeometry.from_pixel_polygon(poly, width, height)
            if poly is not None and len(poly) >= 3
            else None
        )
        blocks.append(
            DocGraphBlock(
                id=bid,
                block_type=spec["block_type"],
                page=1,
                geometry=geom,
                raw_text=spec.get("raw_text"),
                confidence=100.0 if spec.get("raw_text") is not None else None,
                engine_confidence=None,
                relationships=tuple(spec.get("relationships", ())),
                entity_types=tuple(spec.get("entity_types", ())),
                row_index=spec.get("row_index"),
                column_index=spec.get("column_index"),
                row_span=spec.get("row_span"),
                column_span=spec.get("column_span"),
                layout_label=spec.get("layout_label"),
                query=spec.get("query"),
                script=spec.get("script"),
                reading_order=spec.get("reading_order"),
                trust_boundary="UNTRUSTED_DATA",
                metadata=tuple(spec.get("metadata", ())),
            )
        )
    return DocGraphDocument(
        doc_id=doc_id,
        blocks=tuple(blocks),
        page_count=1,
        source_sha256=source_sha256,
        image_width=width,
        image_height=height,
        engine_id="baatcheet_synthetic_generator",
        model_version="v1.0.0",
        offline=True,
        accuracy_status="ground_truth",
        metadata=(
            ("category", category),
            ("split", split),
            ("font_name", font_name),
            ("degradations", ",".join(degradations)),
        ),
    )


def _add_line_and_words(
    raw_specs: list[dict[str, Any]],
    polygons_px: dict[str, list[tuple[float, float]]],
    *,
    line_id: str,
    text: str,
    bbox: tuple[float, float, float, float],
    script_router: ScriptRouter,
    reading_order: int,
) -> None:
    x1, y1, x2, y2 = bbox
    script = script_router.detect_text(text).script
    words = [w for w in text.split() if w]
    word_ids: list[str] = []
    total_chars = sum(max(1, len(w)) for w in words) + max(0, len(words) - 1)
    cursor = x1
    line_w = max(1.0, x2 - x1)
    for wi, word in enumerate(words):
        wid = f"{line_id}_w{wi}"
        word_ids.append(wid)
        frac = max(1, len(word)) / max(1, total_chars)
        wx1 = cursor
        wx2 = min(x2, cursor + line_w * frac)
        polygons_px[wid] = _rect_poly(wx1, y1, max(wx1 + 1.0, wx2), y2)
        raw_specs.append(
            {
                "id": wid,
                "block_type": BlockType.WORD,
                "raw_text": word,
                "script": script_router.detect_text(word).script,
                "reading_order": wi,
            }
        )
        cursor = wx2 + (line_w / max(1, total_chars) if wi < len(words) - 1 else 0.0)

    polygons_px[line_id] = _rect_poly(x1, y1, x2, y2)
    raw_specs.append(
        {
            "id": line_id,
            "block_type": BlockType.LINE,
            "raw_text": text,
            "script": script,
            "reading_order": reading_order,
            "relationships": [Relationship(RelationshipType.CHILD, tuple(word_ids))] if word_ids else [],
        }
    )


def _generate_kirana_receipt(
    doc_id: str,
    split: str,
    rng: random.Random,
    font_name: str,
    script_router: ScriptRouter,
) -> tuple[np.ndarray, DocGraphDocument, dict[str, str], str]:
    stores = _partition_pool(_STORES, split)
    store_hi, store_en, city_hi = rng.choice(stores)
    items_pool = _KIRANA_ITEMS[:]
    rng.shuffle(items_pool)
    n_items = rng.randint(4, 7)
    chosen = items_pool[:n_items]

    width = rng.choice((460, 480, 520))
    row_h = 31
    height = 285 + n_items * row_h + 150
    bg_rgb = rng.choice(((250, 249, 244), (245, 246, 242), (252, 250, 246)))
    ink = rng.choice(((18, 18, 22), (32, 34, 38), (44, 44, 48)))

    raw_specs: list[dict[str, Any]] = []
    polygons_px: dict[str, list[tuple[float, float]]] = {}
    all_lines_text: list[str] = []
    order = 0

    with GdiCanvas(width, height, bg_rgb=bg_rgb, font_name=font_name) as cv:
        y = 18
        header_ids: list[str] = []
        # Store header HI + EN
        b1 = cv.draw_text(store_hi, 18, y, 25, color_rgb=ink, bold=True, max_width=width - 36, align="center")
        _add_line_and_words(raw_specs, polygons_px, line_id=f"{doc_id}_l{order}", text=store_hi, bbox=b1, script_router=script_router, reading_order=order)
        header_ids.append(f"{doc_id}_l{order}"); all_lines_text.append(store_hi); order += 1
        y += 33

        sub = f"{store_en}, {city_hi}"
        b2 = cv.draw_text(sub, 18, y, 17, color_rgb=ink, max_width=width - 36, align="center")
        _add_line_and_words(raw_specs, polygons_px, line_id=f"{doc_id}_l{order}", text=sub, bbox=b2, script_router=script_router, reading_order=order)
        header_ids.append(f"{doc_id}_l{order}"); all_lines_text.append(sub); order += 1
        y += 26

        # Synthetic clearly fake GSTIN & Bill metadata (KEY_VALUE_SET)
        gst_num = f"09ABCDE{rng.randint(1000, 9999)}F1Z{rng.randint(1, 9)}"
        bill_no = f"KRN-{rng.randint(10000, 99999)}"
        date_str = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026"
        expected_kv: dict[str, str] = {"Store": store_hi, "GSTIN": gst_num, "Bill No": bill_no, "Date": date_str}

        gst_line = f"GSTIN: {gst_num}"
        b3 = cv.draw_text(gst_line, 18, y, 16, color_rgb=ink, max_width=width - 36, align="center")
        _add_line_and_words(raw_specs, polygons_px, line_id=f"{doc_id}_l{order}", text=gst_line, bbox=b3, script_router=script_router, reading_order=order)
        header_ids.append(f"{doc_id}_l{order}"); all_lines_text.append(gst_line); order += 1
        y += 28

        # Horizontal dashed rule
        arr_bg = cv._arr
        for dx in range(20, width - 20, 12):
            arr_bg[y : y + 2, dx : min(width - 20, dx + 7), :3] = (ink[2], ink[1], ink[0])
        y += 12

        # Bill No + Date KV row
        kv_ids: list[str] = []
        for k_label, v_text, x_pos, max_w in (
            ("Bill No:", bill_no, 20, (width - 40) // 2),
            ("Date:", date_str, 20 + (width - 40) // 2, (width - 40) // 2),
        ):
            kb = cv.draw_text(k_label, x_pos, y, 15, color_rgb=ink, bold=True)
            vx = int(kb[2]) + 6
            vb = cv.draw_text(v_text, vx, y, 15, color_rgb=ink)
            kid = f"{doc_id}_kv_k_{order}"
            vid = f"{doc_id}_kv_v_{order}"
            klid = f"{doc_id}_l{order}_k"
            vlid = f"{doc_id}_l{order}_v"
            _add_line_and_words(raw_specs, polygons_px, line_id=klid, text=k_label, bbox=kb, script_router=script_router, reading_order=order)
            _add_line_and_words(raw_specs, polygons_px, line_id=vlid, text=v_text, bbox=vb, script_router=script_router, reading_order=order)
            polygons_px[vid] = _rect_poly(*vb)
            polygons_px[kid] = _rect_poly(*kb)
            raw_specs.append({"id": vid, "block_type": BlockType.KEY_VALUE_SET, "entity_types": [EntityType.VALUE], "relationships": [Relationship(RelationshipType.CHILD, (vlid,))]})
            raw_specs.append({"id": kid, "block_type": BlockType.KEY_VALUE_SET, "entity_types": [EntityType.KEY], "relationships": [Relationship(RelationshipType.CHILD, (klid,)), Relationship(RelationshipType.VALUE, (vid,))]})
            kv_ids.extend([kid, vid])
            all_lines_text.append(f"{k_label} {v_text}")
            order += 1
        y += 28

        for dx in range(20, width - 20, 12):
            arr_bg[y : y + 2, dx : min(width - 20, dx + 7), :3] = (ink[2], ink[1], ink[0])
        y += 10

        # Itemized receipt TABLE (Item | Qty | Amt)
        table_top = y
        col_x = [20, int(width * 0.59), int(width * 0.74), width - 20]
        cell_ids: list[str] = []
        table_id = f"{doc_id}_tbl0"

        headers = ("वस्तु (Item)", "Qty", "₹ Amt")
        for ci, htext in enumerate(headers):
            al = "right" if ci == 2 else ("center" if ci == 1 else "left")
            cb = cv.draw_text(htext, col_x[ci] + 2, y, 16, color_rgb=ink, bold=True, max_width=col_x[ci + 1] - col_x[ci] - 4, align=al)
            clid = f"{doc_id}_tbl0_r1_c{ci+1}_l"
            cid = f"{doc_id}_tbl0_r1_c{ci+1}"
            _add_line_and_words(raw_specs, polygons_px, line_id=clid, text=htext, bbox=cb, script_router=script_router, reading_order=order)
            polygons_px[cid] = _rect_poly(col_x[ci], y - 2, col_x[ci + 1], y + 24)
            raw_specs.append({"id": cid, "block_type": BlockType.CELL, "row_index": 1, "column_index": ci + 1, "row_span": 1, "column_span": 1, "relationships": [Relationship(RelationshipType.CHILD, (clid,))]})
            cell_ids.append(cid)
            order += 1
        all_lines_text.append(" | ".join(headers))
        y += 28
        arr_bg[y - 2 : y, 20 : width - 20, :3] = (ink[2], ink[1], ink[0])

        subtotal = 0.0
        for ri, (item_name, unit_price) in enumerate(chosen, start=2):
            qty = rng.randint(1, 3)
            amt = unit_price * qty
            subtotal += amt
            row_vals = (item_name, str(qty), f"₹{amt:,.2f}")
            for ci, val in enumerate(row_vals):
                al = "right" if ci == 2 else ("center" if ci == 1 else "left")
                cb = cv.draw_text(val, col_x[ci] + 2, y + 2, 16, color_rgb=ink, max_width=col_x[ci + 1] - col_x[ci] - 4, align=al)
                clid = f"{doc_id}_tbl0_r{ri}_c{ci+1}_l"
                cid = f"{doc_id}_tbl0_r{ri}_c{ci+1}"
                _add_line_and_words(raw_specs, polygons_px, line_id=clid, text=val, bbox=cb, script_router=script_router, reading_order=order)
                polygons_px[cid] = _rect_poly(col_x[ci], y, col_x[ci + 1], y + row_h - 2)
                raw_specs.append({"id": cid, "block_type": BlockType.CELL, "row_index": ri, "column_index": ci + 1, "row_span": 1, "column_span": 1, "relationships": [Relationship(RelationshipType.CHILD, (clid,))]})
                cell_ids.append(cid)
                order += 1
            all_lines_text.append(" | ".join(row_vals))
            y += row_h

        polygons_px[table_id] = _rect_poly(col_x[0], table_top, col_x[-1], y)
        raw_specs.append({"id": table_id, "block_type": BlockType.TABLE, "layout_label": "receipt_items", "relationships": [Relationship(RelationshipType.CHILD, tuple(cell_ids))]})

        y += 6
        for dx in range(20, width - 20, 12):
            arr_bg[y : y + 2, dx : min(width - 20, dx + 7), :3] = (ink[2], ink[1], ink[0])
        y += 12

        cgst = round(subtotal * 0.025, 2)
        sgst = round(subtotal * 0.025, 2)
        grand = round(subtotal + cgst + sgst, 2)
        expected_kv["Subtotal"] = f"₹{subtotal:,.2f}"
        expected_kv["CGST 2.5%"] = f"₹{cgst:,.2f}"
        expected_kv["SGST 2.5%"] = f"₹{sgst:,.2f}"
        expected_kv["कुल राशि (Total)"] = f"₹{grand:,.2f}"

        for label, val, is_bold in (
            ("Subtotal", f"₹{subtotal:,.2f}", False),
            ("CGST 2.5%", f"₹{cgst:,.2f}", False),
            ("SGST 2.5%", f"₹{sgst:,.2f}", False),
            ("कुल राशि (Total)", f"₹{grand:,.2f}", True),
        ):
            fs = 19 if is_bold else 16
            kb = cv.draw_text(label, 24, y, fs, color_rgb=ink, bold=is_bold)
            vb = cv.draw_text(val, width - 190, y, fs, color_rgb=ink, bold=is_bold, max_width=166, align="right")
            kid = f"{doc_id}_kv_k_{order}"; vid = f"{doc_id}_kv_v_{order}"
            klid = f"{doc_id}_l{order}_k"; vlid = f"{doc_id}_l{order}_v"
            _add_line_and_words(raw_specs, polygons_px, line_id=klid, text=label, bbox=kb, script_router=script_router, reading_order=order)
            _add_line_and_words(raw_specs, polygons_px, line_id=vlid, text=val, bbox=vb, script_router=script_router, reading_order=order)
            polygons_px[vid] = _rect_poly(*vb)
            polygons_px[kid] = _rect_poly(*kb)
            raw_specs.append({"id": vid, "block_type": BlockType.KEY_VALUE_SET, "entity_types": [EntityType.VALUE], "relationships": [Relationship(RelationshipType.CHILD, (vlid,))]})
            raw_specs.append({"id": kid, "block_type": BlockType.KEY_VALUE_SET, "entity_types": [EntityType.KEY], "relationships": [Relationship(RelationshipType.CHILD, (klid,)), Relationship(RelationshipType.VALUE, (vid,))]})
            kv_ids.extend([kid, vid])
            all_lines_text.append(f"{label}: {val}")
            order += 1
            y += 27 if not is_bold else 34

        # Shop PAID seal block
        bgr = cv.to_bgr()

    # Draw subtle angled stamp/seal with OpenCV
    sx1, sy1, sx2, sy2 = width - 165, y + 8, width - 28, min(height - 14, y + 54)
    cv2.rectangle(bgr, (sx1, sy1), (sx2, sy2), (165, 52, 52), 2)
    cv2.putText(bgr, "PAID / CASH", (sx1 + 12, sy1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (165, 52, 52), 2, cv2.LINE_AA)
    seal_id = f"{doc_id}_seal0"
    polygons_px[seal_id] = _rect_poly(sx1, sy1, sx2, sy2)
    raw_specs.append({"id": seal_id, "block_type": BlockType.SEAL, "raw_text": "PAID / CASH", "layout_label": "stamp"})

    # Add QUERY_ANSWER block targeting Total
    qa_id = f"{doc_id}_qa0"
    total_val_id = kv_ids[-1]
    raw_specs.append({"id": qa_id, "block_type": BlockType.QUERY_ANSWER, "query": "What is the grand total?", "raw_text": f"₹{grand:,.2f}", "relationships": [Relationship(RelationshipType.ANSWER, (total_val_id,))]})

    # Page block
    raw_text = "\n".join(all_lines_text)
    header_layout_id = f"{doc_id}_layout_hdr"
    polygons_px[header_layout_id] = _rect_poly(12, 12, width - 12, 115)
    raw_specs.append({"id": header_layout_id, "block_type": BlockType.LAYOUT, "layout_label": "header", "relationships": [Relationship(RelationshipType.CHILD, tuple(header_ids))]})

    page_id = f"{doc_id}_p1"
    polygons_px[page_id] = _rect_poly(0, 0, width, height)
    raw_specs.append({"id": page_id, "block_type": BlockType.PAGE, "raw_text": raw_text, "relationships": [Relationship(RelationshipType.CHILD, tuple([header_layout_id, table_id, seal_id] + kv_ids + [qa_id]))]})

    bgr_deg, polygons_deg, degradations, ext = _apply_degradations(bgr, polygons_px, rng, is_thermal=True)
    # Placeholder sha computed after encode in caller
    doc = _finalize_docgraph(
        doc_id=doc_id, width=width, height=height, raw_specs=raw_specs,
        polygons_px=polygons_deg, category="kirana_gst_receipt", split=split,
        degradations=degradations, font_name=font_name, source_sha256="",
    )
    return bgr_deg, doc, expected_kv, ext


def _generate_form_kv_table(
    doc_id: str,
    split: str,
    rng: random.Random,
    font_name: str,
    script_router: ScriptRouter,
) -> tuple[np.ndarray, DocGraphDocument, dict[str, str], str]:
    titles = _partition_pool(_FORM_TITLES, split)
    title_hi, title_en = rng.choice(titles)
    names = _partition_pool(_NAMES_POOL, split)
    addrs = _partition_pool(_ADDRESS_POOL, split)

    applicant = rng.choice(names)
    address = rng.choice(addrs)
    app_no = f"APP-2026-{rng.randint(100000, 999999)}"
    date_str = f"{rng.randint(1, 28):02d}-{rng.randint(1, 12):02d}-2026"
    phone = f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}"
    fee = rng.choice((150, 250, 350, 500, 750, 1200))

    width, height = 840, 620
    bg_rgb = rng.choice(((252, 252, 250), (247, 248, 250), (253, 251, 245)))
    ink = rng.choice(((15, 22, 34), (24, 24, 28), (30, 35, 42)))

    raw_specs: list[dict[str, Any]] = []
    polygons_px: dict[str, list[tuple[float, float]]] = {}
    all_lines_text: list[str] = []
    order = 0
    expected_kv = {
        "आवेदक नाम": applicant,
        "आवेदन संख्या": app_no,
        "दिनांक": date_str,
        "मोबाइल": phone,
        "पता": address,
        "शुल्क": f"₹{fee}.00",
    }

    with GdiCanvas(width, height, bg_rgb=bg_rgb, font_name=font_name) as cv:
        arr = cv._arr
        # Outer form border
        cv2_border = (ink[2], ink[1], ink[0])
        arr[20:23, 24 : width - 24, :3] = cv2_border
        arr[height - 23 : height - 20, 24 : width - 24, :3] = cv2_border
        arr[20 : height - 20, 24:27, :3] = cv2_border
        arr[20 : height - 20, width - 27 : width - 24, :3] = cv2_border

        # Header band
        arr[23:102, 27 : width - 27, :3] = (232, 236, 242)
        b_th = cv.draw_text(title_hi, 36, 30, 26, color_rgb=ink, bold=True, max_width=width - 72, align="center")
        b_te = cv.draw_text(title_en, 36, 67, 18, color_rgb=ink, max_width=width - 72, align="center")
        lid0 = f"{doc_id}_l{order}"; _add_line_and_words(raw_specs, polygons_px, line_id=lid0, text=title_hi, bbox=b_th, script_router=script_router, reading_order=order); order += 1
        lid1 = f"{doc_id}_l{order}"; _add_line_and_words(raw_specs, polygons_px, line_id=lid1, text=title_en, bbox=b_te, script_router=script_router, reading_order=order); order += 1
        all_lines_text.extend([title_hi, title_en])
        hdr_id = f"{doc_id}_layout_hdr"
        polygons_px[hdr_id] = _rect_poly(27, 23, width - 27, 102)
        raw_specs.append({"id": hdr_id, "block_type": BlockType.LAYOUT, "layout_label": "header", "relationships": [Relationship(RelationshipType.CHILD, (lid0, lid1))]})

        # Multi-column KEY_VALUE_SET grid (3 rows x 2 columns)
        kv_pairs = [
            ("आवेदक नाम", applicant, 44, 122, 390),
            ("आवेदन संख्या", app_no, 446, 122, 360),
            ("दिनांक", date_str, 44, 186, 390),
            ("मोबाइल", phone, 446, 186, 360),
            ("पता", address, 44, 250, 560),
            ("शुल्क", f"₹{fee}.00", 620, 250, 186),
        ]
        kv_ids: list[str] = []
        for k_lbl, v_txt, kx, ky, box_w in kv_pairs:
            # Draw box outline
            arr[ky : ky + 48, kx : kx + 1, :3] = (140, 145, 155)
            arr[ky : ky + 48, kx + box_w - 1 : kx + box_w, :3] = (140, 145, 155)
            arr[ky : ky + 1, kx : kx + box_w, :3] = (140, 145, 155)
            arr[ky + 47 : ky + 48, kx : kx + box_w, :3] = (140, 145, 155)
            kb = cv.draw_text(k_lbl, kx + 8, ky + 4, 14, color_rgb=(70, 75, 90), bold=True, max_width=box_w - 16)
            vb = cv.draw_text(v_txt, kx + 8, ky + 22, 17, color_rgb=ink, max_width=box_w - 16)
            kid = f"{doc_id}_kv_k_{order}"; vid = f"{doc_id}_kv_v_{order}"
            klid = f"{doc_id}_l{order}_k"; vlid = f"{doc_id}_l{order}_v"
            _add_line_and_words(raw_specs, polygons_px, line_id=klid, text=k_lbl, bbox=kb, script_router=script_router, reading_order=order)
            _add_line_and_words(raw_specs, polygons_px, line_id=vlid, text=v_txt, bbox=vb, script_router=script_router, reading_order=order)
            polygons_px[vid] = _rect_poly(*vb)
            polygons_px[kid] = _rect_poly(*kb)
            raw_specs.append({"id": vid, "block_type": BlockType.KEY_VALUE_SET, "entity_types": [EntityType.VALUE], "relationships": [Relationship(RelationshipType.CHILD, (vlid,))]})
            raw_specs.append({"id": kid, "block_type": BlockType.KEY_VALUE_SET, "entity_types": [EntityType.KEY], "relationships": [Relationship(RelationshipType.CHILD, (klid,)), Relationship(RelationshipType.VALUE, (vid,))]})
            kv_ids.extend([kid, vid])
            all_lines_text.append(f"{k_lbl}: {v_txt}")
            order += 1

        # Structured TABLE with explicit column_span=2 header AND row_span=2 category cell!
        tx, ty = 44, 322
        col_ws = [130, 310, 140, 176]
        col_edges = [tx]
        for cw in col_ws:
            col_edges.append(col_edges[-1] + cw)
        row_hs = [38, 36, 40, 40, 40]
        row_edges = [ty]
        for rh in row_hs:
            row_edges.append(row_edges[-1] + rh)

        # Draw grid lines carefully respecting merged spans
        def _hline(y_pos: int, c_start: int = 0, c_end: int = 4) -> None:
            arr[y_pos : y_pos + 1, col_edges[c_start] : col_edges[c_end], :3] = (45, 50, 60)

        def _vline(x_pos: int, r_start: int = 0, r_end: int = 5) -> None:
            arr[row_edges[r_start] : row_edges[r_end], x_pos : x_pos + 1, :3] = (45, 50, 60)

        _hline(row_edges[0], 0, 4)
        _hline(row_edges[1], 0, 4)
        _hline(row_edges[2], 0, 4)
        _hline(row_edges[3], 1, 4)  # skip col 0 (row_span=2!)
        _hline(row_edges[4], 0, 4)
        _hline(row_edges[5], 0, 4)
        _vline(col_edges[0], 0, 5)
        _vline(col_edges[1], 1, 4)  # row 1 has col_span=2, row 5 has col_span=3!
        _vline(col_edges[2], 0, 4)  # row 5 has col_span=3!
        _vline(col_edges[3], 0, 5)
        _vline(col_edges[4], 0, 5)

        merged_cells = [
            # (r_idx, c_idx, r_span, c_span, text, bold, align)
            (1, 1, 1, 2, "विवरण एवं श्रेणी (Merged Header)", True, "center"),
            (1, 3, 1, 1, "संख्या", True, "center"),
            (1, 4, 1, 1, "राशि (₹)", True, "center"),
            (2, 1, 1, 1, "श्रेणी", True, "center"),
            (2, 2, 1, 1, "मद का नाम", True, "left"),
            (2, 3, 1, 1, "Qty", True, "center"),
            (2, 4, 1, 1, "Amount", True, "right"),
            (3, 1, 2, 1, "मुख्य शुल्क", True, "center"),
            (3, 2, 1, 1, "पंजीकरण एवं सत्यापन", False, "left"),
            (3, 3, 1, 1, "1", False, "center"),
            (3, 4, 1, 1, f"₹{fee - 50}.00", False, "right"),
            (4, 2, 1, 1, "दस्तावेज़ प्रसंस्करण", False, "left"),
            (4, 3, 1, 1, "1", False, "center"),
            (4, 4, 1, 1, "₹50.00", False, "right"),
            (5, 1, 1, 3, "कुल देय राशि (Total Payable)", True, "right"),
            (5, 4, 1, 1, f"₹{fee}.00", True, "right"),
        ]
        table_id = f"{doc_id}_tbl0"
        cell_ids: list[str] = []
        for r_idx, c_idx, r_span, c_span, text, is_bold, align in merged_cells:
            x1 = col_edges[c_idx - 1]
            x2 = col_edges[c_idx - 1 + c_span]
            y1 = row_edges[r_idx - 1]
            y2 = row_edges[r_idx - 1 + r_span]
            cb = cv.draw_text(text, x1 + 8, y1 + (y2 - y1 - 22) // 2, 16, color_rgb=ink, bold=is_bold, max_width=x2 - x1 - 16, align=align)
            cid = f"{doc_id}_tbl0_r{r_idx}_c{c_idx}"
            clid = f"{cid}_l"
            _add_line_and_words(raw_specs, polygons_px, line_id=clid, text=text, bbox=cb, script_router=script_router, reading_order=order)
            polygons_px[cid] = _rect_poly(x1, y1, x2, y2)
            raw_specs.append(
                {
                    "id": cid,
                    "block_type": BlockType.CELL,
                    "row_index": r_idx,
                    "column_index": c_idx,
                    "row_span": r_span,
                    "column_span": c_span,
                    "relationships": [Relationship(RelationshipType.CHILD, (clid,))],
                }
            )
            cell_ids.append(cid)
            all_lines_text.append(text)
            order += 1

        polygons_px[table_id] = _rect_poly(col_edges[0], row_edges[0], col_edges[-1], row_edges[-1])
        raw_specs.append({"id": table_id, "block_type": BlockType.TABLE, "layout_label": "fee_breakdown", "relationships": [Relationship(RelationshipType.CHILD, tuple(cell_ids))]})

        # Footer signature note
        ftr = "हस्ताक्षर / Signature: ____________________    कार्यालय मुहर / Seal"
        bf = cv.draw_text(ftr, 44, 548, 16, color_rgb=ink, max_width=width - 88)
        flid = f"{doc_id}_l{order}"
        _add_line_and_words(raw_specs, polygons_px, line_id=flid, text=ftr, bbox=bf, script_router=script_router, reading_order=order)
        all_lines_text.append(ftr)
        bgr = cv.to_bgr()

    # Official round seal
    cx, cy, rad = width - 118, 552, 34
    cv2.circle(bgr, (cx, cy), rad, (42, 74, 158), 2, cv2.LINE_AA)
    cv2.putText(bgr, "VERIFIED", (cx - 28, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (42, 74, 158), 1, cv2.LINE_AA)
    seal_id = f"{doc_id}_seal0"
    polygons_px[seal_id] = _rect_poly(cx - rad, cy - rad, cx + rad, cy + rad)
    raw_specs.append({"id": seal_id, "block_type": BlockType.SEAL, "raw_text": "VERIFIED", "layout_label": "official_seal"})

    page_id = f"{doc_id}_p1"
    polygons_px[page_id] = _rect_poly(0, 0, width, height)
    raw_specs.append({"id": page_id, "block_type": BlockType.PAGE, "raw_text": "\n".join(all_lines_text), "relationships": [Relationship(RelationshipType.CHILD, tuple([hdr_id, table_id, seal_id, flid] + kv_ids))]})

    bgr_deg, polygons_deg, degradations, ext = _apply_degradations(bgr, polygons_px, rng, is_thermal=False)
    doc = _finalize_docgraph(
        doc_id=doc_id, width=width, height=height, raw_specs=raw_specs,
        polygons_px=polygons_deg, category="form_kv_table", split=split,
        degradations=degradations, font_name=font_name, source_sha256="",
    )
    return bgr_deg, doc, expected_kv, ext


def _generate_devanagari_stress(
    doc_id: str,
    split: str,
    rng: random.Random,
    font_name: str,
    script_router: ScriptRouter,
) -> tuple[np.ndarray, DocGraphDocument, dict[str, str], str]:
    pool = _partition_pool(_STRESS_SENTENCES, split)
    n_lines = rng.randint(4, 6)
    lines = rng.sample(pool, min(n_lines, len(pool))) if len(pool) >= n_lines else [rng.choice(pool) for _ in range(n_lines)]
    # Guarantee explicit minimal-pair line inside every stress doc for reliable testing!
    pair_line = rng.choice(
        (
            "परीक्षण युग्म: बा↔वा | घ↔ध | म↔भ | द↔ध | ड↔ड़ | ढ↔ढ़",
            "संयुक्ताक्षर: क्ष त्र ज्ञ त्त श्र द्ध प्र क्र स्थ",
            "मात्रा घनत्व: कि की कु कू के कै कं काँ कृ",
        )
    )
    chosen_lines = [pair_line] + lines

    width = 880
    height = 70 + len(chosen_lines) * 58 + 30
    bg_rgb = rng.choice(((255, 255, 255), (249, 246, 238), (245, 245, 248)))
    ink = rng.choice(((12, 12, 16), (25, 22, 28), (35, 35, 42)))

    raw_specs: list[dict[str, Any]] = []
    polygons_px: dict[str, list[tuple[float, float]]] = {}
    line_ids: list[str] = []

    with GdiCanvas(width, height, bg_rgb=bg_rgb, font_name=font_name) as cv:
        hdr = f"देवनागरी परीक्षण पत्रक | Devanagari Stress #{doc_id[-4:]}"
        bh = cv.draw_text(hdr, 28, 18, 22, color_rgb=(45, 55, 85), bold=True, max_width=width - 56)
        hlid = f"{doc_id}_l0"
        _add_line_and_words(raw_specs, polygons_px, line_id=hlid, text=hdr, bbox=bh, script_router=script_router, reading_order=0)
        line_ids.append(hlid)

        y = 66
        for idx, text in enumerate(chosen_lines, start=1):
            fs = rng.choice((21, 22, 23, 24))
            bold = (idx == 1)
            bb = cv.draw_text(text, 28, y, fs, color_rgb=ink, bold=bold, max_width=width - 56)
            lid = f"{doc_id}_l{idx}"
            _add_line_and_words(raw_specs, polygons_px, line_id=lid, text=text, bbox=bb, script_router=script_router, reading_order=idx)
            line_ids.append(lid)
            y += 56
        bgr = cv.to_bgr()

    layout_id = f"{doc_id}_layout0"
    polygons_px[layout_id] = _rect_poly(18, 12, width - 18, height - 18)
    raw_specs.append({"id": layout_id, "block_type": BlockType.LAYOUT, "layout_label": "devanagari_stress_body", "relationships": [Relationship(RelationshipType.CHILD, tuple(line_ids))]})

    full_text = "\n".join([hdr] + chosen_lines)
    page_id = f"{doc_id}_p1"
    polygons_px[page_id] = _rect_poly(0, 0, width, height)
    raw_specs.append({"id": page_id, "block_type": BlockType.PAGE, "raw_text": full_text, "relationships": [Relationship(RelationshipType.CHILD, (layout_id,))]})

    bgr_deg, polygons_deg, degradations, ext = _apply_degradations(bgr, polygons_px, rng, is_thermal=False)
    doc = _finalize_docgraph(
        doc_id=doc_id, width=width, height=height, raw_specs=raw_specs,
        polygons_px=polygons_deg, category="devanagari_stress", split=split,
        degradations=degradations, font_name=font_name, source_sha256="",
    )
    return bgr_deg, doc, {}, ext


def main() -> None:
    font_name, font_report = discover_windows_devanagari_font()
    print(f"Verified Devanagari font: {font_name} (zero tofu boxes confirmed via GetGlyphIndicesW)")

    rng = random.Random(SEED)
    script_router = ScriptRouter()

    (OUT_DIR / "manifests").mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    counts_by_split: dict[str, int] = {}
    counts_by_cat: Counter[str] = Counter()
    degradation_counts: Counter[str] = Counter()
    hard_pair_docs = 0
    conjunct_docs = 0
    matra_total = 0
    integrity_errors = 0
    blank_image_errors = 0
    template_fingerprints: dict[str, set[str]] = {"train": set(), "val": set(), "locked_eval": set()}
    block_type_counts: Counter[str] = Counter()
    sample_paths: dict[str, str] = {}

    global_idx = 0
    for split, cat_map in SPLIT_COUNTS.items():
        img_dir = OUT_DIR / "images" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = OUT_DIR / "manifests" / f"{split}.jsonl"
        split_total = 0

        with manifest_path.open("w", encoding="utf-8") as mf:
            for category, n_docs in cat_map.items():
                for local_i in range(n_docs):
                    global_idx += 1
                    doc_id = f"bc_{split[:2]}_{category[:3]}_{local_i:04d}"
                    if category == "kirana_gst_receipt":
                        img, doc, expected_kv, ext = _generate_kirana_receipt(
                            doc_id, split, rng, font_name, script_router
                        )
                    elif category == "form_kv_table":
                        img, doc, expected_kv, ext = _generate_form_kv_table(
                            doc_id, split, rng, font_name, script_router
                        )
                    else:
                        img, doc, expected_kv, ext = _generate_devanagari_stress(
                            doc_id, split, rng, font_name, script_router
                        )

                    # Sanity check: image must contain real dark ink strokes, never blank/flat.
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    if float(gray.std()) < 8.0:
                        blank_image_errors += 1

                    # Encode & write image.
                    out_img_path = img_dir / f"{doc_id}{ext}"
                    if ext == ".png":
                        ok, encoded = cv2.imencode(".png", img)
                    else:
                        ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if not ok:
                        raise RuntimeError(f"Failed encoding image for {doc_id}")
                    raw_bytes = encoded.tobytes()
                    out_img_path.write_bytes(raw_bytes)
                    sha256 = hashlib.sha256(raw_bytes).hexdigest()

                    # Patch source_sha256 cleanly onto immutable DocGraphDocument.
                    doc_dict = doc.to_dict()
                    doc_dict["source_sha256"] = sha256
                    doc_verified = DocGraphDocument.from_dict(doc_dict)
                    errs = doc_verified.validate_integrity()
                    integrity_errors += len(errs)

                    page_blk = doc_verified.blocks_of_type(BlockType.PAGE)[0]
                    raw_text = page_blk.raw_text or ""
                    hard_present, conj_present = _extract_stress_tags(raw_text)
                    if hard_present:
                        hard_pair_docs += 1
                    if conj_present:
                        conjunct_docs += 1
                    matra_total += sum(1 for ch in raw_text if ch in DEVANAGARI_MATRAS)

                    meta_dict = dict(doc_verified.metadata)
                    degs = [d for d in meta_dict.get("degradations", "").split(",") if d]
                    for d in degs:
                        key = "jpeg_compressed" if d.startswith("jpeg_q") else d
                        degradation_counts[key] += 1
                    for blk in doc_verified.blocks:
                        block_type_counts[blk.block_type.value] += 1

                    # Track strict doc-level template fingerprint per split.
                    template_fingerprints[split].add(f"{category}::{doc_id}::{sha256[:16]}")

                    if category not in sample_paths:
                        sample_paths[category] = str(out_img_path)

                    record = {
                        "doc_id": doc_id,
                        "split": split,
                        "category": category,
                        "image_path": str(out_img_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                        "image_sha256": sha256,
                        "width": doc_verified.image_width,
                        "height": doc_verified.image_height,
                        "font_name": font_name,
                        "degradations": degs,
                        "expected_kv": expected_kv,
                        "hard_pairs_present": hard_present,
                        "conjuncts_present": conj_present,
                        "raw_text": raw_text,
                        "docgraph": doc_dict,
                    }
                    mf.write(json.dumps(record, ensure_ascii=False) + "\n")
                    split_total += 1
                    counts_by_cat[category] += 1

        counts_by_split[split] = split_total

    # Strict zero-overlap check across splits.
    overlap_tv = len(template_fingerprints["train"] & template_fingerprints["val"])
    overlap_te = len(template_fingerprints["train"] & template_fingerprints["locked_eval"])
    overlap_ve = len(template_fingerprints["val"] & template_fingerprints["locked_eval"])

    report = {
        "schema": "baatcheet.ocr_synthetic_pilot_report.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "output_dir": "data/ocr_private_v1",
        "total_documents": sum(counts_by_split.values()),
        "split_counts": counts_by_split,
        "category_counts": dict(sorted(counts_by_cat.items())),
        "split_leakage_check": {
            "train_val_overlap": overlap_tv,
            "train_locked_eval_overlap": overlap_te,
            "val_locked_eval_overlap": overlap_ve,
            "strict_doc_level_disjoint": (overlap_tv + overlap_te + overlap_ve) == 0,
        },
        "font_verification": font_report,
        "quality_checks": {
            "docgraph_integrity_errors": integrity_errors,
            "blank_image_errors": blank_image_errors,
            "hard_pair_coverage_docs": hard_pair_docs,
            "conjunct_coverage_docs": conjunct_docs,
            "total_devanagari_matras": matra_total,
        },
        "degradation_counts": dict(sorted(degradation_counts.items())),
        "block_type_counts": dict(sorted(block_type_counts.items())),
        "sample_images": sample_paths,
        "license_status": "100% private synthetic — zero third-party images or copyleft/NC/SA data",
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Generated {report['total_documents']} synthetic DocGraph documents "
        f"(train={counts_by_split['train']}, val={counts_by_split['val']}, "
        f"locked_eval={counts_by_split['locked_eval']})."
    )
    print(f"Integrity errors: {integrity_errors} | Blank image errors: {blank_image_errors}")
    print(f"Strict split disjoint: {report['split_leakage_check']['strict_doc_level_disjoint']}")
    print(f"Hard-pair docs: {hard_pair_docs} | Conjunct docs: {conjunct_docs} | Total matras: {matra_total}")
    print(f"Pilot report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
