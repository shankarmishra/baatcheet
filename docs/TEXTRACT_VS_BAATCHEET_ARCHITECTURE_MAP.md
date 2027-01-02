# AWS Textract Real Published Pipeline vs Baatcheet Open-Source Architecture

> Public architecture research based on AWS Textract official docs/blogs, **PP-StructureV3 (PaddleOCR 3.0, Apache-2.0)**, **Docling (IBM Research / LF AI, MIT)**, and **docTR (Apache-2.0)**. Zero proprietary binaries, zero paid cloud APIs (`₹0`), 100% private.

## Side-by-Side Stage Map (Why Textract Works — And What We're Adding Next!)

| Stage | AWS Textract (Paid Cloud, Multi-Model) | Best Permissive Open-Source Equivalent | Baatcheet Status Today | Exact Accuracy Impact |
|---|---|---|---|---|
| **1. Preprocess / Flatten** | Orientation + skew + unwarp | `DocQuadNet-256` (`12.78 MB`) + `PP-LCNet_x1_0_doc_ori` (`6.5 MB`, `Apache-2.0`) | **DONE (flatten)** — `0/24` flat false warps, **`+9.65/+11.33 pts`** tilted! *(90°/180°/270° ori classifier pending)* | Prevents 10–25% tilt crash |
| **2. Text Detection** | Deep detector → `WORD` / `LINE` `0–1` polygons | `PP-OCRv5` `det` (`4.60 MB`, `Apache-2.0`) | **DONE** — normalized boxes, `0.57s` CPU | Clean line isolation |
| **3. Recognition (Multi-Script + HW)** | Separate printed + handwriting + script models | `PP-OCRv5` `deva_rec` (`7.55 MB`) + `en_rec` (`7.48 MB`) + **custom FT** + lazy `PaddleOCR-VL-1.6` (`1.69 GB` PC/server) | **DONE (base)** — `87.31%` Char / `67.29%` Word; **Kaggle `25,355`-crop FT ready** (`baatcheet-ppocrv5-deva-ft-v1`) | Targets `₹→7`, `युग्म`, `अद्यतन`, `मोबाइल` |
| **4. Layout & Reading Order** | `LAYOUT_TITLE/HEADER/TABLE/KEY_VALUE/FOOTER` + column order | `PP-StructureV3` (`PP-DocLayout_plus-L`, `Apache-2.0`) or **X-Y Cut++** geometric reading-order | **MISSING (P0 Next!)** — naive top-to-bottom sort scrambles 2-col KYC forms & receipts! | Big jump in `WordAcc` & `KV` on tables/forms |
| **5. `FORMS` (KV Graph) & `TABLES` Matrix** | `KEY_VALUE_SET` (`CHILD`/`VALUE` relationships) + `TABLE`/`CELL` (`RowIndex`/`ColIndex`) | `Docling` (`MIT`) / `PP-StructureV3` cell-to-grid + geometric row-column graph builder | **PARTIAL** — `verifiers.py` handles GSTIN/Bill/Date/Totals; **no general `TABLE`/`CELL`/`KV` block graph yet!** | Turns flat lines into true structured JSON |
| **6. Confidence Gate & HITL (`A2I`)** | Block `Confidence` → `<80%` routes to **Amazon A2I** human review | `verifiers.py` + `ReceiptVerifier.kt` + yellow highlight 1-tap confirm | **DONE** — non-destructive (`raw_text` immutable), canceling `₹→7` GST-slab detector live! | Near-zero silent money/ID errors |

## Exact Build Order to Match Textract's Architecture (`₹0`, Offline!)
1. **Build `src/baatcheet_ocr/layout_graph.py`** (zero extra heavy model needed first!):
   - Geometric **row clustering + column-aware reading order** (replaces naive line order → fixes `आवेदक नाम | आवेदन संख्या | क्षमा त्रिपाठी | APP-...` row interleaving!).
   - Textract-compatible **`Blocks` JSON graph**: `LINE`, `TABLE` / `CELL` (`row_index`, `col_index`), and `KEY_VALUE_SET` (`KEY → VALUE` spatial links!).
2. **Benchmark `BEFORE → AFTER`** on all `24` `locked_eval` docs (especially `form_kv_table` & `kirana_gst_receipt`!).
3. **Run `baatcheet-ppocrv5-deva-ft-v1` (`25,355` crops) on Kaggle `GPU T4 x2`** → replace `devanagari_ppocrv5_mobile_rec.onnx` ONLY if `locked_eval` beats `87.31% / 67.29%` & `₹→7` drops!
4. **Optional Benchmark against `Docling` (`MIT`, CPU) & `PaddleOCR-VL-1.6` (`Apache-2.0`, PC)** on the exact same `24` unseen docs — keep whichever wins!
5. **Add `90°/180°/270°` doc orientation check** (handles upside-down/sideways phone photos!).
