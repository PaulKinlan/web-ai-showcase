# Transformers 4.3.0 Phase 3 & Phase 5 Verification Probe

- **Date**: 2026-11-29
- **Policy reference**: `reports/transformers-version-policy.md` (Phase 3 structural/heavy probes & Phase 5 blocked-family audit)
- **Scope**: Read-only probes — zero edits to `lib/webai.js`, `models/*`, or `scripts/runtime-pin-allowlist.json`
- **Machine-readable artifact**: `reports/transformers-v4-phase3-phase5-probe.json`
- **Harness**: Headless Google Chrome (`/Users/paulkinlan/.local/bin/google-chrome-stable`) via `scripts/browser.mjs` (`--headless=new --use-mock-keychain --password-store=basic --no-first-run --no-default-browser-check`), 120s hard timeout per live probe unless noted (`--use-angle=metal` added for Metal WebGPU on macOS, exposing `apple / metal-3` with `shader-f16: true`; `--disable-gpu` used for CPU fallback checks).

---

## Recommendation for Wave D

> **HOLD `lib/webai.js` shared pin at `3.7.5` for Wave D — do NOT promote `TRANSFORMERS_URL` to `4.3.0` globally yet.**

### Why Holding `3.7.5` Is Required
1. **Verified WebGPU VLM regression under `transformers 4.3.0` (`smolvlm-vision-language`)**: On the exact same Apple Silicon `apple / metal-3` WebGPU adapter with bit-for-bit identical `AutoProcessor` inputs (`pixel_values`, `input_ids`, `pixel_attention_mask`), `HuggingFaceTB/SmolVLM-256M-Instruct` (`q4f16`) runs cleanly on `transformers 3.7.5` (`439 ms` infer, `14` tokens, `" There are many trees, grass, and bushes in the forest."`) but **regresses on `transformers 4.3.0`** — twice producing deterministic degenerate repeating text (`" The background music you can be found in the background music is a part of the..."`) on `sample-river.jpg`, stalling in prefill on `sample-cats.jpg` (`q4f16`), and stalling after token 1 on `sample-river.jpg` (`q4`).
2. **Large unverified WebGPU & showcase blast radius**: Repository inventory shows `439` model directories (including `294` of `409` declared `transformers.js` built models plus multi-model/tokenizer consumers) and `6` showcases (`ai-lens`, `clear-write`, `local-sql-analyst`, `photo-vault`, `room-studio`, `trust-guard`) import `TRANSFORMERS_URL` or `loadPipeline` from `lib/webai.js`. That includes **9 WebGPU `image-text-to-text` routes** (`smolvlm-vision-language`, `smolvlm2-video`, `florence2-vision`, `florence-2-large`, `moondream2-vlm`, `qwen2-vl`, `phi-3.5-vision`, `paligemma`, `nanollava-vlm`) exposed to the v4 native C++ WebGPU EP rewrite.
3. **120s cold-download ceiling on heavy WASM/WebGPU checkpoints**: `chinese-spell-check` (`474 MB` `fp32`) reached `63.57%` (`301.56 MB`) and `qwen3-0-6b-wasm` (`618 MB` `q8`) reached `91.39%` (`564.52 MB`) in `120s`, leaving live inference on those heavy WASM checkpoints plus `apertus-1-5b` (`1.87 GB`) and `qwen2.5-vl` (`3.76 GB`) unverified within a 120s cold download budget.

### Path to Unblock Future Shared Promotion
1. Keep continuing staged local `4.3.0` adoption via `allowedLocalOverrides` for individually verified routes (currently `19` routes on `4.3.0`, `2` on `4.2.0`, `1` on `4.3.1`).
2. Before promoting `lib/webai.js` to `4.3.0`, resolve or reverse-pin (`3.7.5` in `scripts/runtime-pin-allowlist.json`) `smolvlm-vision-language`, sibling `smolvlm2-video`, and the remaining 7 shared-pin WebGPU `image-text-to-text` routes, plus verify the 6 shared-pin showcases and run extended-timeout live inference checks on `chinese-spell-check`, `qwen3-0-6b-wasm`, `apertus-1-5b`, `qwen2.5-vl`, and representative WebGPU `depth-estimation`/`image-segmentation`/`asr` routes.

---

## Phase 3 Live Headless Chrome Probe Results

### 3a. `chinese-spell-check` (`shibing624/macbert4csc-base-chinese`, `fp32`, WASM)

| Check | Version | Result | Observed Evidence |
|---|---|---|---|
| `BertTokenizer` manual construction + `BertForMaskedLM` export + `AutoConfig` | `3.7.5` vs `4.3.0` | **PASS (identical)** | Both versions export `BertTokenizer` and `BertForMaskedLM`, resolve `model_type: "bert"`, and encode `"今天天汽很好，我想去公圆散步。"` from `onnx/tokenizer.json` + `onnx/tokenizer_config.json` to identical `[1, 17]` IDs (`[101, 791, 1921, ..., 511, 102]`) and identical decoded string. |
| `AutoTokenizer.from_pretrained(..., { subfolder: "onnx" })` | `3.7.5` vs `4.3.0` | **Identical quirk** | Both fail with `Could not locate file: "https://huggingface.co/shibing624/macbert4csc-base-chinese/resolve/main/tokenizer.json".` — manual `BertTokenizer` construction in `models/chinese-spell-check/worker.js` remains required. |
| Live `BertForMaskedLM.from_pretrained` (`fp32`, `wasm`, 120s hard timeout) | `4.3.0` | **TIMEOUT (120s)** | `config.json` completed; `onnx/model.onnx` reached `301,558,331 / 474,336,933` bytes (`63.57%`) at `120,001 ms` (`~2.51 MB/s`) with `0` console errors and `0` network failures. |

### 3b. Representative `text-generation` under `transformers 4.3.0`

| Model / Route | Pattern | Backend / Dtype | Load Time | Infer Time | Output / Evidence | Errors | Verdict |
|---|---|---|---|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct` (`smollm2-135m`) | `pipeline("text-generation")` + `TextStreamer` + raw forward pass | `wasm` / `q8` | `44,694 ms` | `746 ms` (`302 ms` TTFT) | `24` tokens, `logitsDims: [1, 40, 49152]`: `"An API (Application Programming Interface) is a set of rules and protocols that allow different software systems to communicate with each other"` | `0` | **PASS** |
| `HuggingFaceTB/SmolLM2-135M-Instruct` (`smollm2-135m`) | `pipeline("text-generation")` + `TextStreamer` + raw forward pass | `webgpu` (`apple / metal-3`) / `q8` | `561 ms` (warm cache) | `2,158 ms` (`773 ms` TTFT) | `24` tokens, `logitsDims: [1, 40, 49152]`, identical coherent sentence | `0` | **PASS** |
| `Xenova/gpt2` (`gpt2-text-generation`) | `AutoTokenizer` + `AutoModelForCausalLM` + manual `Tensor` loop | `wasm` / `int8` | `111,151 ms` | `737 ms` | `5` prompt tokens → `12` tokens: `" a city of the French, and the capital of the English"` | `0` | **PASS** |
| `onnx-community/Qwen3-0.6B-ONNX` (`qwen3-0-6b-wasm`) | `pipeline("text-generation")` | `wasm` / `q8` | — | — | Config/tokenizer loaded; `onnx/model_quantized.onnx` reached `564,521,051 / 617,687,575` bytes (`91.39%`) at `120,003 ms` (`~4.70 MB/s`) | `0` | **TIMEOUT (120s)** |

### 3c. Representative `image-text-to-text` (`smolvlm-vision-language` / `HuggingFaceTB/SmolVLM-256M-Instruct`)

- **Class & `AutoProcessor` parity (`3.7.5` vs `4.3.0`)**: `transformers 4.3.0` exports `AutoProcessor`, `AutoModelForVision2Seq`, `AutoModelForImageTextToText`, `SmolVLMForConditionalGeneration`, `SmolVLMProcessor`, `Idefics3ForConditionalGeneration`, and `Idefics3Processor` (`smolvlm` and `idefics3` are both registered in `AutoModel`, `AutoModelForVision2Seq`, and `AutoModelForImageTextToText`; `"image-text-to-text"` remains absent from `pipeline()` task names). Calling `AutoProcessor` on `sample-river.jpg` produces **bit-for-bit identical** tensors in `3.7.5` and `4.3.0`: `input_ids [1, 81]`, `pixel_values [1, 1, 3, 512, 512]` (`min: -1, max: 1, mean: -0.234168, nan: 0`), `pixel_attention_mask [1, 1, 512, 512]`.
- **CPU-only fallback (`--disable-gpu`) on `/web-ai-showcase/models/smolvlm-vision-language/`**: **PASS** — `navigator.gpu.requestAdapter()` returns `null`, `#run` stays disabled, the page displays `"This model can't run on this device/browser. It needs WebGPU (no GPU adapter here)..."`, `overflowPx: 0`, `0` console/network errors.

| Run | Version | Backend / Dtype | Image | Load / Ready | Infer / Stream | Output / Behavior | Verdict |
|---|---|---|---|---|---|---|---|
| Baseline (120s cap) | `3.7.5` | `webgpu` (`metal-3`) / `q4f16` | `sample-river.jpg` | `101,315 ms` | `tok #1 @365ms` → `tok #14 @448ms` (hit 120s cap before exit) | `" There are many trees, grass, and bushes in the forest."` | **Coherent (cut at 120s)** |
| Baseline (180s cap) | `3.7.5` | `webgpu` (`metal-3`) / `q4f16` | `sample-river.jpg` | `112,632 ms` | `439 ms` (`359 ms` TTFT, `14` tokens, EOS) | `" There are many trees, grass, and bushes in the forest."` (`0` errors) | **PASS** |
| Run 1 (120s cap) | `4.3.0` | `webgpu` (`metal-3`) / `q4f16` | `sample-river.jpg` | `68,759 ms` | `1,124 ms` (`776 ms` TTFT, `32` tokens, no EOS) | `" The background music you can be found in the background music is a part of the background music is a part of the background music is a part of the background music"` | **REGRESSION (degenerate)** |
| Run 2 repro (120s cap) | `4.3.0` | `webgpu` (`metal-3`) / `q4f16` | `sample-river.jpg` | `103,832 ms` | `tok #1 @196ms` → `tok #16 @293ms` (timed out at 120s) | `" The background music you can be found in the background music is a part of the"` | **REGRESSION (degenerate)** |
| Cat image (120s cap) | `4.3.0` | `webgpu` (`metal-3`) / `q4f16` | `sample-cats.jpg` | `51,119 ms` | `inputs ready @51,245 ms`; no token in `68.7s` | Stalled in prefill/first token (`timedOut` at `120,003 ms`, `0` errors) | **REGRESSION (stall)** |
| `q4` dtype (120s cap) | `4.3.0` | `webgpu` (`metal-3`) / `q4` | `sample-river.jpg` | `62,643 ms` | `first token @63,382 ms`; stalled after token 1 (`56.6s`) | Stalled mid-generation (`timedOut` at `120,003 ms`, `0` errors) | **REGRESSION (stall)** |

### 3d. `apertus` (`apertus-1-5b`) & `qwen2_5_vl` (`qwen2.5-vl`) Class & Registry Checks in `transformers 4.3.0`

| Family | Route (Pin) | Exported Classes in `4.3.0` | `AutoModel*` Registrations | Live Metadata / Input Parity (`4.2.0` vs `4.3.0`) | Weight Status |
|---|---|---|---|---|---|
| `apertus` | `apertus-1-5b` (`4.2.0`) | `ApertusForCausalLM`, `ApertusModel`, `ApertusPreTrainedModel` | `AutoModel`, `AutoModelForCausalLM` (`ApertusForCausalLM`) | Identical `model_type: "apertus"`, `AutoTokenizer` `[1, 21]` IDs (`[1, 1, 61, 62, 63, ...]`) | `1,867.0 MB` WASM `q4` — unverified in 120s probe |
| `qwen2_5_vl` | `qwen2.5-vl` (`4.2.0`) | `Qwen2_5_VLForConditionalGeneration`, `Qwen2_5_VLForCausalLM`, `Qwen2_5_VLProcessor` | `AutoModel`, `AutoModelForCausalLM`, `AutoModelForImageTextToText` (`Qwen2_5_VLForConditionalGeneration`) | Identical `model_type: "qwen2_5_vl"`, `Qwen2_5_VLProcessor` outputs (`input_ids [1, 121]`, `pixel_values [384, 1176]`, `image_grid_thw [1, 16, 24]`) | `3,755.0 MB` WebGPU `q4f16`/`fp16` — unverified in 120s probe |

---

## Phase 5 Blocked-Family Class Registry Audit (`transformers 4.3.0`)

Comparing CDN ESM bundles in headless Chrome (`3.7.5` vs `4.2.0` vs `4.3.0`):
- **Exports**: `830` (`3.7.5`) → `963` (`4.3.0`).
- **`AutoModel` registered `model_type` keys**: `166` (`3.7.5`) → `213` (`4.3.0`; `47` added types including `apertus`, `qwen2_5_vl`, `qwen2_vl`, `qwen3_vl`, `gemma3`, `gemma4`, `sam2`, `edgetam`, `supertonic`, `parakeet_ctc`, `deepseek_v3`, `deepseek_v4`, `glm_ocr`, `lighton_ocr`).
- **`pipeline()` `SUPPORTED_TASKS`**: unchanged (`25` tasks across `3.7.5`, `4.2.0`, and `4.3.0` — still lacks `image-text-to-text`, `visual-question-answering`, `table-question-answering`, and `video-classification`).
- **Known-blocked audit verdict**: **0 of the 16 blocked families in `AGENTS.md` gained runnable support in `transformers 4.3.0`.** All 16 remain unsupported.

| Blocked Family | `model_type` Probed | `4.3.0` Exports | Registered in `AutoModel*` | Observed `4.3.0` Live Probe / Failure | `4.3.0` Status |
|---|---|---|---|---|---|
| `pegasus` | `pegasus`, `pegasus_x` | None | No | `Unsupported model type: pegasus` (`onnx-community/pegasus_paraphrase-ONNX`) | **Remains unsupported** |
| `gliner` | `gliner` | None | No | `Unsupported model type: gliner` via `AutoModelForTokenClassification` & `pipeline` (`onnx-community/gliner_small-v2.1`). Built `gliner-zero-shot-ner` uses raw `onnxruntime-web 1.21.0` + `AutoTokenizer` (identical subword IDs in `3.7.5` & `4.3.0`). | **Remains unsupported in Transformers.js** |
| `got_ocr2` | `got_ocr2`, `got-ocr2`, `got_ocr` | None | No | `Unsupported model type: got_ocr2`; `AutoProcessor`: `Unknown image_processor_type: 'GotOcr2ImageProcessor'.` (`stepfun-ai/GOT-OCR-2.0-hf`) | **Remains unsupported** |
| `git` | `git` | None | No | `Unsupported model type: git` (`microsoft/git-base-coco`) | **Remains unsupported** |
| `vilt` | `vilt` | None | No | `Unsupported model type: vilt`; `Unsupported pipeline: visual-question-answering`; `AutoProcessor`: `Unknown feature_extractor_type: 'ViltFeatureExtractor'.` (`dandelin/vilt-b32-finetuned-vqa`) | **Remains unsupported** |
| `kosmos-2` | `kosmos-2`, `kosmos_2`, `kosmos2` | None | No | `Unsupported model type: kosmos-2` (`microsoft/kosmos-2-patch14-224`) | **Remains unsupported** |
| `mask2former` | `mask2former` | `Mask2FormerImageProcessor` only | No | `Unsupported model type: mask2former` via `AutoModelForUniversalSegmentation` & `image-segmentation` pipeline (`facebook/mask2former-swin-tiny-coco-panoptic`); no model class | **Remains unsupported** |
| `internvl` | `internvl`, `internvl_chat` | None | No | `Unsupported model type: internvl_chat` (`OpenGVLab/InternVL2_5-1B-MPO`) | **Remains unsupported** |
| `canine` | `canine` | None | No | `Unsupported model type: canine` via `AutoModelForSequenceClassification` (`google/canine-c`); no `CanineTokenizer` | **Remains unsupported** |
| `pix2struct` | `pix2struct` | None | No | `Unsupported model type: pix2struct`; `AutoProcessor`: `Unknown image_processor_type: 'Pix2StructImageProcessor'.` (`Xenova/deplot`) | **Remains unsupported** |
| `videomae` | `videomae` | None | No | `Unsupported pipeline: video-classification`; `AutoProcessor`: `Unknown feature_extractor_type: 'VideoMAEFeatureExtractor'.` (`MCG-NJU/videomae-base-finetuned-kinetics`) | **Remains unsupported** |
| `parler_tts` | `parler_tts`, `parler-tts` | None | No | `Unsupported model type: parler_tts` (`parler-tts/parler-tts-mini-v1`) | **Remains unsupported** |
| `layoutlmv3` | `layoutlmv3`, `layoutlmv2`, `layoutlm` | None | No | `Unsupported model type: layoutlmv3` (`onnx-community/layoutlmv3-base-finetuned-funsd-ONNX`) | **Remains unsupported** |
| `aimv2` | `aimv2`, `aimv2_vision_model` | None | No | `Unsupported model type: aimv2_vision_model` via `AutoModelForImageFeatureExtraction` (`apple/aimv2-large-patch14-224`) | **Remains unsupported** |
| `tapas` | `tapas` | None | No | `Unsupported model type: tapas`; `Unsupported pipeline: table-question-answering` (`google/tapas-base-finetuned-wtq`); no `TapasTokenizer` | **Remains unsupported** |
| `new` | `new`, `gte` | None | No | `Unsupported model type: gte` (`Alibaba-NLP/gte-multilingual-reranker-base` & `gte-multilingual-base`); `"new"` also has `0` entries in `MODEL_CLASS_MAPPINGS` and `0` string literals in the bundle | **Remains unsupported** |
