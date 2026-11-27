# Critique — Table Transformer Structure v1.1-all (`table-transformer-structure`)

- **Model:** `Xenova/table-transformer-structure-recognition-v1.1-all` (ONNX of `microsoft/table-transformer-structure-recognition-v1.1-all`, MIT)
- **Task / Runtime / Backend:** `object-detection` · `transformers.js` (shared pin via `lib/webai.js`) · `q8` · `wasm` · **30.3 MB** (28.8 MiB)
- **Reviewed:** 2026-11-27 (live headless Chrome verification, 42/42 checks passed)

## Differentiation from `models/table-transformer/`

Sibling `models/table-transformer/` is anchored on **Stage 1 table detection** (`Xenova/table-transformer-detection`) plus the earlier v1.0 structure model. This family centers on Microsoft's upgraded **v1.1-all structure recognition** checkpoint trained jointly on **PubTables-1M** and **FinTabNet.c** (Smock et al., 2023), adding dedicated depth across all 6 structural classes, geometric cell-crop extraction (JSON / HTML `<table>` / CSV coordinates), a freehand whiteboard-to-HTML-table blueprint maker, and a two-stage full-page document pipeline.

## Strengths Verified Live in Headless Chrome

- **Real inference on every rung (WASM, off-thread Web Workers):**
  - `index.html`: Quarterly Financials parsed into **8 rows × 5 cols (36 cells, 2 header rows)** in **670 ms**; returning-visit reload auto-initialised with no Download click (**739 ms**).
  - `basics/`: Lab Schedule parsed into **8 × 4 (16 boxes)** in **645 ms**; solo layer filters (`Rows only` → `All layers`) update overlays instantaneously from cached detections.
  - `practical/`: Invoice Line-Items parsed into **7 × 5 (35 cells)** in **600 ms**; cell click renders zoomed pixel crop + exports validated JSON, semantic HTML `<table>` with `data-bbox`, and CSV coordinates.
  - `wild/`: Interactive Pointer Events whiteboard parsed Sprint Board (**5 × 4, 20 editable cells**, **642 ms**) and Budget Sheet (**5 × 3, 15 editable cells**, **578 ms**) into live editable HTML tables with Markdown & HTML copy.
  - `multi-model/`: **Both stages ran for real** in parallel Workers — Stage 1 (`Xenova/table-transformer-detection`, **754 ms**) detected table regions on full-page documents, cropped with 6% margin, and Stage 2 (`v1.1-all`, **346 ms**) parsed the crop into **6 × 5 (30 cells)** on the Quarterly Earnings Memo and **2 distinct tables** (**4 × 4** and **5 × 3**) on the Dual-Table Research Brief.
- **Zero bundled raster assets:** All sample tables, full-page documents, and whiteboard presets are drawn procedurally on `<canvas>`, guaranteeing zero unledgered images and instant loading.
- **Responsive & accessible:** Zero horizontal overflow (`scrollWidth === innerWidth`) across all 5 routes at `1280×800`, `390×844`, and `360×740`; zero console errors; zero failed network requests; all controls ≥44 px touch targets; design-system CSS variables only; `content-visibility: auto` containment per `modern-web-guidance` (`interactions-in-complex-layouts`).

## Honest Trade-Offs & Future Opportunities

- **Geometric cell reconstruction:** Like all Table Transformer pipelines, cells are reconstructed by intersecting 1D row and column bands (with 0.65 overlap NMS deduplication) rather than emitted directly by the neural network. Heavily skewed or rotated scans still benefit from deskewing before Stage 2.
- **No OCR text reading on `practical/`:** `practical/` deliberately stays single-model (30.3 MB) and outputs exact pixel crops + coordinates ready for an OCR/VLM downstream stage. A future 3-stage pipeline can wire `PP-OCRv5` directly onto each extracted cell crop.
