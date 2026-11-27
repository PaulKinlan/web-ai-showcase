# Critique — `pp-ocrv5-mobile` (PaddleOCR v5 Mobile)

- **Date:** 2026-11-27
- **Models:** `PaddlePaddle/PP-OCRv5_mobile_det_onnx` (`inference.onnx`, 4.83 MB) + `PaddlePaddle/PP-OCRv5_mobile_rec_onnx` (`inference.onnx`, 16.53 MB + `inference.yml`, 0.15 MB, 18,383-char dictionary) — **21.5 MB total**, Apache-2.0.
- **Runtime:** `onnxruntime-web` 1.21 (WASM EP, off-thread Web Worker, `dispose` supported).

## Route-by-Route Live Chrome Verification (2026-11-27)

All 5 routes were driven live in headless Google Chrome at **desktop (`1280×800`)**, **mobile (`390×844` DPR3)**, and **narrow mobile (`360×740` DPR3)** with real downloads and real in-browser inference:

| Route | Loader State | Live Inference Result | Overflow (1280 / 390 / 360) | Console / Net Errors |
|---|---|---|---|---|
| `models/pp-ocrv5-mobile/` (Overview + See inside) | Fresh `download-required` → `ready` → `Release from memory` → `released` | 20 receipt lines in **758 ms** (`det 121 ms` + `rec 622 ms`), DBNet heatmap + 25 CTC char chips for Line 1 | `0 / 0 / 0 px` | `0 / 0` |
| `models/pp-ocrv5-mobile/basics/` | Cached auto-init (`ready`) | Multilingual sign (EN/JA/ZH/FR/ES): **9 lines in 436 ms** (`TOKYO CENTRAL STATION`, `東京駅 中央出口`, `欢迎光临 Welcome`, `Sortie Est - Salida Este`); Tilted note: **4 lines in 313 ms** | `0 / 0 / 0 px` | `0 / 0` |
| `models/pp-ocrv5-mobile/practical/` | Cached auto-init (`ready`) | Invoice sample: **6 lines + 5 structured fields** (`2026-11-15`, `2026-12-15`, `$1,280.00`, `billing@acme-labs.example`, `https://acme-labs.example/pay`) + valid bounding-box JSON in **590 ms** | `0 / 0 / 0 px` | `0 / 0` |
| `models/pp-ocrv5-mobile/wild/` | Cached auto-init (`ready`) | Tilted English (`-12°`, blur `0.5 px`, noise `12`): read 3/3 lines at **`-11.8°` / 97.9% conf** in **280 ms**; CJK+English (`+8°`): read 3/3 lines at **`8.1°`** in **223 ms** | `0 / 0 / 0 px` | `0 / 0` |
| `models/pp-ocrv5-mobile/multi-model/` | Stage 1 auto-init (`ready`), Stage 2 `download-required` → `ready` | **Both stages live**: French café sign → 4 OCR lines (459 ms) → **French (`fra_Latn`, 99.6%, 33 ms)**; Japanese museum sign → 4 OCR lines (331 ms) → **Japanese (`jpn_Jpan`, 100.0%, 12 ms)** | `0 / 0 / 0 px` | `0 / 0` |

## Modern Web Guidance Applied

- **`expose-canvas-content-to-browser-features`**: Every OCR and heatmap `<canvas>` carries `role="img"` + dynamic `aria-label`, mirrored into semantic `<ol>`, `<table>`, and `<textarea>` DOM elements.
- **`css-layout`**: Logical properties (`inline-size`, `block-size`, `min-inline-size: 0`), responsive flex/grid tracks, design-system tokens only (`public/styles.css`, zero raw hex in CSS).
- **`break-up-long-tasks`**: DBNet inference, 8-connected components, rotating-calipers + Vatti-offset unclip, OffscreenCanvas affine deskewing, and CTC argmax decoding over 18,385 classes run off the main thread in `worker.js` with zero-copy buffer transfers.
- **`forms`**: Explicit `<label>` bindings, keyboard-operable interactive items, `>=44px` touch targets, and `role="status" aria-live="polite"` regions.

## Open Follow-ups

1. Optional vertical East-Asian text orientation classifier (`PP-LCNet`) for 90° vertical signage.
2. Batched recognizer inference (`[B, 3, 48, maxW]`) for dense multi-paragraph pages.
