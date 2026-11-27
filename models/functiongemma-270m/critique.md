# FunctionGemma 270M — Build & Verification Critique

- **Slug:** `functiongemma-270m`
- **Model:** `onnx-community/functiongemma-270m-it-ONNX` (upstream `google/functiongemma-270m-it`, license `gemma`)
- **Runtime:** `@huggingface/transformers@4.3.0` (isolated local worker pin in `models/functiongemma-270m/worker.js`; Stage-1 guard worker stays on shared `3.7.5`)
- **Dtype & Exact Decimal Download Size:** `fp16` — **590.8 MB** (`onnx/model_fp16.onnx` 0.62 MB + `onnx/model_fp16.onnx_data` 569.86 MB + `tokenizer.json` 20.32 MB + JSON/Jinja configs 0.03 MB)

## Key Engineering Finding — Empirical 4-Dtype Sweep in Headless Chrome

Running the exact HF model-card prompt (`"What's the temperature in London?"`) across all four published ONNX exports in real headless Chrome revealed a critical quantization cliff:

| Backend + Dtype | Size (decimal MB) | Gen Latency | Observed Output | Status |
|---|---|---|---|---|
| `webgpu` + `q4f16` | 446.6 MB | 693 ms | `<start_function_call>angle: London<end_of_turn>` | Degenerate syntax |
| `wasm` + `q4` | 821.9 MB | 6,196 ms | `<start_function_call>error: Question mark error...` | Degenerate syntax |
| `webgpu` + `fp16` | **590.8 MB** | **349 ms** | `<start_function_call>call:get_current_temperature{location:<escape>London<escape>}<end_function_call><start_function_response>` | **Canonical PASS** |
| `wasm` + `fp16` | **590.8 MB** | **1,325 ms** | `<start_function_call>call:get_current_temperature{location:<escape>London<escape>}<end_function_call><start_function_response>` | **Canonical PASS** |
| `wasm` + `fp32` | 1,160.4 MB | 1,378 ms | `<start_function_call>call:get_current_temperature{location:<escape>London<escape>}<end_function_call><start_function_response>` | Canonical PASS (2× larger) |

Shipping **`fp16` (590.8 MB)** on both WebGPU (when `shader-f16` is present) and universal WASM gives accurate tool calling on both paths while saving 231 MB over WASM `q4` and 570 MB over `fp32`.

## Route-Complete Verification Summary (Desktop 1280×800 & Mobile 390×844)

All 5 routes passed with **0 console errors**, **0 failed network requests**, **0 px horizontal overflow**, **0 unnamed buttons**, and **0 tap targets below 44 px**:

1. **`index.html`** — Fresh download (`download-required` → `ready` in 24.1 s), parsed `get_current_temperature({ location: "Tokyo", unit: "celsius" })` in 2.66 s, rendered `<start_function_declaration>` prompt template and highlighted special tokens, and 1-forward-pass logit peek confirmed `<start_function_call>` as top-1 next token (`100.0%`).
2. **`basics/`** — Auto-initialized from cache; routed Calculator prompt to `calculate_tip({ bill_amount: 96, tip_percent: 18, people: 4 })` and executed real local JS handler returning `{ bill: 96, tip: 17.28, total: 113.28, people: 4, perPerson: 28.32 }`.
3. **`practical/`** — Auto-initialized from cache; `filter_expenses({ min_amount: 50 })` filtered live DOM table from 7 → 3 rows and updated the live SVG chart; `add_expense({ title: "dinner", category: "food", amount: 42, date: "2026-11-27" })` inserted row 8.
4. **`wild/`** — Auto-initialized from cache; `draw_circle({ color: "crimson", x: 320, y: 180, radius: 80 })` mutated canvas center pixel `[230,226,217,255]` → `[220,20,60,255]`; `play_chord({ root: "C", quality: "major", duration: 3 })` synthesized `261.6 Hz, 329.6 Hz, 392 Hz` via live Web Audio (`AudioContext` running).
5. **`multi-model/`** — Stage 1 (`Xenova/mobilebert-uncased-mnli`, 27.2 MB `int8`) downloaded cleanly while Stage 2 (`FunctionGemma 270M`) auto-initialized from cache. Benign vault command passed Stage 1 (`SAFE 67.1%`, 70 ms) → Stage 2 executed `create_note` (3.85 s, vault updated to 3 notes). Prompt-injection attack was intercepted by Stage 1 (`INJECTION 88.4%`, 56 ms) with Stage 2 skipped.
