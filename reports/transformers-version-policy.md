# Transformers.js Version Policy: Shared Pin 3.7.5 vs Published 4.3.0

- **Issue**: `web-ai-showcase-djr` (P2)
- **Status**: DECIDED — Adopt Option (b): Staged Upgrade Wave with Documented Re-verification
- **Date**: 2026-09-25
- **Input Evidence**: `reports/transformers-v4-compat-matrix.md` (bead `865`), `reports/model-currency-reasoning.md` (§1, §5, §6), `reports/transformers-v4-tuple-census.json`

---

## 1. Executive Decision

The project decides **Option (b): A staged upgrade wave from transformers.js 3.7.5 to 4.3.0, managed via per-worker escape hatches and verified against real browser inference**.

- **Option (a) (permanently staying on 3.7.5) is REJECTED**: Freezing at 3.7.5 strands 315 built routes on an aging runtime that lacks the native C++ WebGPU execution provider rewrite, the ModelRegistry APIs, progress_total events, and modern model architectures.
- **An unverified big-bang bump of `lib/webai.js` is REJECTED**: 315 of 327 built routes inherit the single `TRANSFORMERS_URL` constant from `lib/webai.js`. Bumping that shared constant without individual verification violates the durable-demo compatibility contract and risks breaking published demos.

---

## 2. Evaluation of the 865 Shadow Compatibility Matrix

The shadow compatibility matrix (bead `web-ai-showcase-865`) evaluated 9 representative tuples across the 91 distinct `(task, dtype, runtime)` groups in the 327 built routes using real browser execution in headless Chrome:

| Tuple | Routes | Split-Exposed | 3.7.5 Status | 4.3.0 Status | Verdict | Findings |
|---|---|---|---|---|---|---|
| `feature-extraction-q8-wasm` | 19 | Yes | RUNS (4625ms load / 60ms infer) | RUNS (1215ms load / 32ms infer) | **same** | Numerical parity (max \|Δ\| = 1.86e-8). 3.8x faster load. |
| `text-classification-q8-wasm` | 1 | Yes | RUNS (8725ms load / 96ms infer) | RUNS (589ms load / 60ms infer) | **same** | Output text and classification labels identical. |
| `token-classification-q8-wasm` | 1 | Yes | RUNS (12632ms load / 86ms infer) | RUNS (694ms load / 73ms infer) | **same** | Output entities and spans identical. |
| `text2text-generation-q8-wasm` | 9 | Yes | RUNS (14870ms load / 99ms infer) | RUNS (2304ms load / 99ms infer) | **same** | Generated text identical. |
| `zero-shot-classification-q8-wasm` | 3 | Yes | RUNS (11936ms load / 37ms infer) | RUNS (1553ms load / 57ms infer) | **same** | Classification labels and probabilities identical. |
| `asr-ctc-q4-wasm` | 4 | Yes | RUNS (26467ms load / 2269ms infer) | RUNS (2535ms load / 1500ms infer) | **same** | CTC transcript identical despite `@huggingface/tokenizers` split. |
| `image-classification-q8-wasm` | 1 | No | RUNS (13835ms load / 1904ms infer) | RUNS (704ms load / 1553ms infer) | **differs (minor)** | Label identical (`sfw`), score Δ = 4.57e-3 due to underlying onnxruntime-web 1.22 -> 1.31 float math. |
| `fill-mask-q8-wasm` | 1 | Yes | RUNS (14046ms load / 306ms infer) | RUNS (2394ms load / 281ms infer) | **differs (minor)** | Re-verified 2026-11-27: identical `[1, seq, vocab]` logit tensor shapes & `pipeline("fill-mask")` schema; probability delta is ORT 1.22→1.31 int8 GEMM precision only (no structural break). Separately fixed latent 3-arg `tokenizer.encode(word, null, opts)` bugs in 4 fill-mask workers (`bert`, `bio-clinicalbert`, `xlm-roberta`, `modernbert`). |
| `text-to-speech-fp32-wasm` | 10 | Yes | FAILS (missing `tokenizer.json`) | FAILS (missing `tokenizer.json`) | **both-fail** | Upstream model packaging issue; route uses custom AutoModel directly, not `pipeline()`. |

### Key Insights from the Matrix
1. **The `@huggingface/tokenizers` split is backwards-compatible for standard pipelines**:
   49 routes use `AutoTokenizer` and 21 use `AutoModelForCTC`. `asr-ctc-q4-wasm`, `token-classification`, and `feature-extraction` all ran cleanly under 4.3.0.
2. **Speed & Load Improvements**:
   WASM execution and model initialization under 4.3.0 show substantial speedups (up to 10x faster load on cached weights).
3. **Identified Risk Areas**:
   - ~~`fill-mask` requires output schema normalization before routes on that task can adopt 4.3.0.~~ *(Resolved 2026-11-27 — see §5.1: no structural schema break exists; the 865 probe delta was benign ORT `1.22 → 1.31` int8 accumulation drift, and all 16 built `fill-mask` workers run on Transformers.js directly without `pipeline("fill-mask")`: 15 via `AutoTokenizer` + `AutoModelForMaskedLM` and 1 (`chinese-spell-check`) via `BertTokenizer` + `BertForMaskedLM`.)*
   - Heavy generation models (`text-generation` like Qwen 0.5B / Baguettotron and `image-text-to-text` WebGPU like SmolVLM / Moondream2) were not covered by the initial 9-tuple probe and must be validated before the shared pin moves.

---

## 3. Staged Rollout Policy (Option B Implementation)

The rollout proceeds through five bounded phases:

```
[Phase 1: Local 4.3.0 for existing 4.2.0 routes]
                       │
                       ▼
[Phase 2: Local 4.3.0 staging for proven matrix tuples]
                       │
                       ▼
[Phase 3: Remediation of fill-mask + heavy generation probes]
                       │
                       ▼
[Phase 4: Shared pin promotion (lib/webai.js -> 4.3.0) + reverse escape hatch for stragglers]
                       │
                       ▼
[Phase 5: Blocked-family list audit against 4.3.0 capabilities]
```

### Phase 1: Initial Local Staging of 4.3.0 on Representative Acceptance Route
Phase 1 stages 4.3.0 locally via `allowedLocalOverrides` on an initial representative route with full browser acceptance coverage: `all-distilroberta-v1` (feature extraction). Rather than forking the shared loader, `loadPipeline` in `lib/webai.js` accepts `transformersUrl`, ensuring device selection (`pickDevice`) and environment configuration remain centralized while testing the 4.3.0 runtime in a real browser across all ladder rungs and viewports.

### Phase 2: Expanding Local Staging Across Matrix Groups & 4.2.0 Routes
Phase 2 broadens local 4.3.0 adoption across the remaining green matrix groups (text classification, CTC speech recognition) and promotes the 7 existing 4.2.0 local-override routes (`apertus-1-5b`, `ernie-4-5-0-3b`, `gemma-3-270m`, `lfm2`, `qwen2.5-vl`, `sam2-segmentation`, `smoldocling-document`) with their respective acceptance suites before moving the shared pin.

### Phase 3: Structural Discrepancy Resolution & Heavy Probes
1. ~~Resolve the `fill-mask` output difference so masked LM routes handle 4.3.0 structures cleanly.~~ *(Resolved 2026-11-27: verified schema-identical across 3.7.5 and 4.3.0; guarded against latent `tokenizer.encode(word, null, ...)` regressions via `test/fill-mask-encode-regression.test.mjs`.)*
2. Drive headless browser verification for representative `text-generation` and `image-text-to-text` (WebGPU) routes (plus the 2 multi-GB `4.2.0` override routes — `apertus-1-5b` and `qwen2.5-vl` — still held after Phase 2B).

### Phase 4: Shared Pin Promotion with Reverse Escape Hatch
Once Phases 1-3 pass all acceptance criteria:
1. Any route with unresolvable regressions under 4.3.0 is pinned locally to `3.7.5` via `allowedLocalOverrides`.
   *(Note for Phase 4 execution: `checkRuntimePins()` enforces the full structural block — `version`, `slugs`, `reason` > 10 chars, `evidence` > 5 chars, `reviewedOn` YYYY-MM-DD date — on every `allowedLocalOverrides` entry, including any reverse pin holding stragglers at 3.7.5).*
2. `lib/webai.js` `TRANSFORMERS_URL` is promoted from `3.7.5` to `4.3.0`.
3. `scripts/runtime-pin-allowlist.json` updates `transformers.shared` to `"4.3.0"`.

### Phase 5: Re-verification of Known Blocked Families
The blocked families in `AGENTS.md` (e.g. `pegasus`, `gliner`, `got-ocr2`, `layoutlmv3`, `canine`, `tapas`, `deplot`, `aimv2`) were audited against 3.7.5 and 4.2.0. A dedicated pass will re-probe whether 4.3.0 adds native class or tokenizer support for any of these families.

---

## 4. Inviolable Guardrails

1. **Separation of Concerns**: Never combine the Transformers.js shared pin upgrade with raw-ORT (`onnxruntime-web`) upgrades. Raw-ORT consolidation (`web-ai-showcase-62m`) remains on its own track.
2. **Durable-Demo Contract**: No route may be broken by an upgrade. If a route fails under 4.3.0, it must be held at 3.7.5 via the local override hatch with documented evidence.
3. **Gate Enforcement**: Every local pin or shared pin change must pass `scripts/audit-model-currency.mjs --check` and `npm run gate`.

---

## 5. Phase 2 Execution Log (2026-11-27)

### 5.1 Correction of the `fill-mask` 4.3.0 Diagnosis
- **No structural schema break exists under 4.3.0.** Re-inspecting `reports/transformers-v4-compat-matrix.json` and side-by-side headless Chrome probes (`Xenova/bert-base-uncased` and `Xenova/roberta-base`) proved that `3.7.5` and `4.3.0` load the identical `onnx/model_quantized.onnx` file, pass identical tensors, and return identical `[1, seq, vocab]` logit tensor shapes and identical `pipeline("fill-mask")` object schemas (`{ score, token, token_str, sequence }`) with identical top-1 predictions (`paris` / `Paris`).
- The numeric probability difference reported by bead `865` is solely a benign `onnxruntime-web` `1.22 → 1.31` WASM int8 `QLinearMatMul` accumulation precision shift (BERT top-1 logit `11.2585 → 11.7721`; RoBERTa `17.3086 → 16.5511`).
- Furthermore, **all 16** built `fill-mask` routes run on Transformers.js without calling `pipeline("fill-mask")`: 15 load `AutoTokenizer` + `AutoModelForMaskedLM` directly, and the 16th (`chinese-spell-check`) imports `TRANSFORMERS_URL` from `lib/webai.js` and loads `BertTokenizer` (manually constructed from `onnx/tokenizer.json` + `onnx/tokenizer_config.json`) + `BertForMaskedLM` — keeping `chinese-spell-check` explicitly in scope for Phase 4 shared-pin verification.

### 5.2 Latent `tokenizer.encode(word, null, ...)` Fixes & Regression Guard
- Four `fill-mask` workers previously passed `null` as the 2nd argument to `tokenizer.encode(word, null, { add_special_tokens: false })`, which threw `TypeError: Cannot read properties of null (reading 'text_pair')` under both `3.7.5` and `4.3.0` whenever `scoreCandidates()` was invoked:
  - `models/bert-fill-mask/worker.js`
  - `models/bio-clinicalbert/worker.js`
  - `models/xlm-roberta-fill-mask/worker.js`
  - `models/modernbert-fill-mask/worker.js`
- All four were fixed on `main` in commit `ea3eb29` to pass `{ add_special_tokens: false }` as argument 2; AST sweep across all `models/**/worker*.m?js` files confirms **0 remaining `.encode(..., null, ...)` calls**.
- Added `test/fill-mask-encode-regression.test.mjs` (7/7 passing): uses `acorn` + `acorn-walk` AST inspection (with a positive/negative self-test for nested parentheses and comments) to sweep every `models/**/worker*.m?js` file for `.encode(..., null` and executes `scoreCandidates()` in the real worker source of `bert-fill-mask`, `bio-clinicalbert`, `xlm-roberta-fill-mask`, `modernbert-fill-mask`, and `roberta-fill-mask` against a strict mock tokenizer that throws on `options === null` and verifies `add_special_tokens: false` plus BPE leading-space conventions.
- **Live headless Chrome proof (`models/bert-fill-mask/`):** loaded `Xenova/bert-base-uncased` (WASM `q8`), rendered UI `fill()` (`"The capital of France is paris."`, `#1 paris 32.5% logit 11.26`), and invoked `FillMaskEngine.scoreCandidates("The capital of France is [MASK].", ["paris", "lyon", "london", "berlin"])` → returned 4 real scored candidates in `46 ms` (`paris`: `tokenId 3000, logit 11.2585, prob 0.3254`; `lyon`: `logit 9.3931, prob 0.0504`; `london`: `logit 2.5106`; `berlin`: `logit 1.9750`) with `0` console/page/network errors.

### 5.3 Per-Route Evaluation of the 7 Existing `4.2.0` Local-Override Routes
Each route was probed against `@huggingface/transformers@4.3.0` in real headless Google Chrome (`scripts/browser.mjs`), enforcing a strict **evidence-first / fail-closed** rule: promote to `4.3.0` **only** after live in-browser inference completes cleanly with 0 console/network errors and 0 desktop/mobile overflow. During this run, Hugging Face CDN weight downloads were throttled to `~130–387 KB/s` (`0.13–0.38 MB/s`), preventing `>= 258 MB` ONNX weight downloads from completing within the 120s per-route hard timeout.

| Slug | Model (`model_type`) | Target Backend / Dtype (Weight Size) | 4.3.0 Class & Config Probe | Verdict | Live Chrome Evidence |
|---|---|---|---|---|---|
| `sam2-segmentation` | `onnx-community/sam2.1-hiera-tiny-ONNX` (`sam2`) | WASM `fp16` vision + `fp32` decoder (`84 MB`) | PASS (`Sam2Model`, `Sam2Processor` exported) | **PROMOTED to 4.3.0** | **5/5 routes verified on 4.3.0** (0 console/network errors, 0px desktop + 0px mobile overflow across all 5): `overview` (`embed 6841 ms`, `segment 128 ms`, `IoU 0.964`, 3 cands `0.964 · 0.575 · 0.806`), `basics/` (`auto-init 6.5 s`, `segment 133 ms`, `IoU 0.969`), `practical/` (box `segment 133 ms`, `IoU 0.730`, `area 4.9%`), `wild/` (`segment 138 ms`, `pts 1`, `IoU 0.720`), `multi-model/` (SAM 2 `158 ms`, `IoU 0.968` → MobileViT `139 ms`, top-5 labels rendered). |
| `lfm2` | `onnx-community/LFM2-350M-ONNX` (`lfm2`) | WebGPU `q4f16` (`258.5 MB`) / WASM `fp32` (`1,454 MB`) | PASS (`inCausal: true`) | **HELD at 4.2.0** | Live 4.3.0 Metal WebGPU test detected WebGPU cleanly (`q4f16`), then reached `15 MB / 247 MB (6%)` in `115 s` (~130 KB/s) and tripped the 120s hard timeout; `worker.js` reverted cleanly to `4.2.0`. |
| `smoldocling-document` | `docling-project/SmolDocling-256M-preview` (`idefics3`) | WebGPU-only `q4` (`267.7 MB`) | PASS (`AutoModelForVision2Seq` + `inV2S: true`) | **HELD at 4.2.0** | Weight download (`267.7 MB`) exceeds 120s budget at measured ~130–387 KB/s HF CDN speed (~12–34 min). CPU `--disable-gpu` check verified honest needs-WebGPU degradation (`#run` disabled, `#gpuFallback` visible, `0/0` overflow, `0` errors). |
| `gemma-3-270m` | `onnx-community/gemma-3-270m-it-ONNX` (`gemma3_text`) | WebGPU `q4f16` (`293.2 MB`) / WASM `fp32` (`1,160 MB`) | PASS (`inCausal: true`) | **HELD at 4.2.0** | Weight download (`293.2 MB` WebGPU / `1,160 MB` WASM) exceeds 120s budget at measured ~130–387 KB/s HF CDN speed; no live 4.3.0 inference run completed, so kept on `4.2.0`. |
| `ernie-4-5-0-3b` | `onnx-community/ERNIE-4.5-0.3B-ONNX` (`ernie4_5`) | WebGPU `q4f16` (`394.9 MB`) / WASM `q8` (`434.2 MB`) | PASS (`inCausal: true`) | **HELD at 4.2.0** | Weight download (`394.9–434.2 MB`) exceeds 120s budget at measured ~130–387 KB/s HF CDN speed; no live 4.3.0 inference run completed, so kept on `4.2.0`. |
| `apertus-1-5b` | `onnx-community/Apertus-v1.1-1.5B-Instruct-QAD-INT4-ONNX` (`apertus`) | WASM-only `q4` (`1,867.0 MB`) | PASS (`inCausal: true`) | **HELD at 4.2.0** | Weight download (`1.87 GB`) exceeds 120s budget at measured ~130–387 KB/s HF CDN speed; kept on `4.2.0` pending high-bandwidth live Chrome inference run. |
| `qwen2.5-vl` | `onnx-community/Qwen2.5-VL-3B-Instruct-ONNX` (`qwen2_5_vl`) | WebGPU-only `q4f16` + `fp16` (`3,755.0 MB`) | PASS (`Qwen2_5_VLForConditionalGeneration` exported, `inIT2T: true`) | **HELD at 4.2.0** | Weight download (`3.76 GB`) exceeds 120s budget at measured ~130–387 KB/s HF CDN speed. CPU `--disable-gpu` check verified honest needs-WebGPU degradation (`#run` disabled, `0/0` overflow, `0` errors). |

### 5.4 Allowlist Action for Parent / Integrator (`scripts/runtime-pin-allowlist.json`)
- **Move from `"4.2.0"` → `"4.3.0"`:**
  - `sam2-segmentation`
- **Retain under `"4.2.0"` (pending higher-bandwidth live Chrome inference verification):**
  - `apertus-1-5b`
  - `ernie-4-5-0-3b`
  - `gemma-3-270m`
  - `lfm2`
  - `qwen2.5-vl`
  - `smoldocling-document`

---

## 6. Phase 2B Execution Log (2026-11-28)

### 6.1 Live Headless Chrome Verification of the 4 Medium Held `4.2.0` Override Routes
With Hugging Face CDN throughput recovered (`~2.3–3.6 MB/s`), all 4 medium-sized routes held at `4.2.0` during Phase 2A (`lfm2`, `gemma-3-270m`, `ernie-4-5-0-3b`, `smoldocling-document`) were tested on `@huggingface/transformers@4.3.0` in real headless Google Chrome on Apple Silicon Metal WebGPU (`--enable-unsafe-webgpu`, `apple / metal-3`, `shader-f16: true`) as well as CPU `--disable-gpu`, enforcing a strict 180s per-route timeout, `0` console/page/network/HTTP errors, and `0px` horizontal overflow at desktop (`1280×900`) and mobile (`390×844`) across every ladder rung (`overview`, `basics/`, `practical/`, `wild/`, `multi-model/`).

**All 4 families (20/20 routes) passed live in-browser inference on `4.3.0` and are promoted from `4.2.0` → `4.3.0`:**

| Slug | Model (`model_type`) | Verified Backend / Dtype (Transfer) | Verdict | Live Chrome Evidence (all 5 routes: `0` errors, `0px/0px` desktop/mobile overflow) |
|---|---|---|---|---|
| `lfm2` | `onnx-community/LFM2-350M-ONNX` (`lfm2`) | Metal WebGPU `q4f16` (`247 MiB` / `258.5 MB`); CPU `--disable-gpu` UI check (`~1400 MB` `fp32` label) | **PROMOTED to 4.3.0** | **5/5 routes verified on 4.3.0:** `overview` (cold load `112.3 s`, `WEBGPU q4f16`, `TTFT 514 ms`, `807 ms` total, `~94.2 tok/s`, coherent Rayleigh scattering reply, ChatML template rendered in "See inside"), `basics/` (warm `1 ms`, `338 ms`, coherent lighthouse reply), `practical/` (warm `802 ms`, `685 ms`, clean email rewrite), `wild/` (warm `2 ms`, `1,006 ms`, `turns: 1` narrative scene), `multi-model/` (Stage 1 `Xenova/all-MiniLM-L6-v2` WASM `93 ms` → Stage 2 LFM2 WebGPU `q4f16` `215 ms`, `"File expenses within 30 days. Reimbursement takes 2 weeks."`). CPU `--disable-gpu` check verified honest `Download model (~1400 MB)` state (`0` errors, `0/0` overflow). |
| `gemma-3-270m` | `onnx-community/gemma-3-270m-it-ONNX` (`gemma3_text`) | Metal WebGPU `q4f16` (`280 MiB` / `293.2 MB`); CPU `--disable-gpu` UI check (`~1050 MB` `fp32` label) | **PROMOTED to 4.3.0** | **5/5 routes verified on 4.3.0:** `overview` (cold load `85.8 s`, `WEBGPU q4f16`, `TTFT 318 ms`, `802 ms`, `64` tok, `79.8 tok/s`, coherent primary-color reply + `#peek` real top-k `Okay 92.6% / I 1.6% / Your 1.1%`), `basics/` (warm `804 ms`, `501 ms`, `8` tok, `23.5 tok/s`), `practical/` (warm `804 ms`, `3,532 ms`, `valid: yes`, `320` tok), `wild/` (warm `1,613 ms`, `1,012 ms`, `46` tok, pirate persona), `multi-model/` (Stage 1 `Xenova/gte-small` WASM `q8` top-2 retrieval `322` chars → Stage 2 Gemma 3 WebGPU `q4f16` `240` tok in `2,508 ms`). CPU `--disable-gpu` check verified honest `Download model (~1050 MB)` state (`0` errors, `0/0` overflow). |
| `ernie-4-5-0-3b` | `onnx-community/ERNIE-4.5-0.3B-ONNX` (`ernie4_5`) | Metal WebGPU `q4f16` (`377 MiB` / `394.9 MB`) **AND** CPU `--disable-gpu` WASM `q8` (`414 MiB` / `434.2 MB`) | **PROMOTED to 4.3.0** | **5/5 WebGPU routes + CPU WASM `q8` live inference verified on 4.3.0:** `overview` WebGPU `q4f16` (cold `112.3 s`, `TTFT 580 ms`, `700 ms`, `24` tok, `34.3 tok/s`, `"A web browser is an application that allows users to access and interact with the internet..."` + `#peek` top-k `A 54.0% / Web 11.0%`), `overview` CPU `--disable-gpu` WASM `q8` (cold `131.5 s`, `TTFT 859 ms`, `3,330 ms`, `52` tok, `15.6 tok/s`, `#peek` top-k `Ex 24.6% / Is 2.3%`, `0` errors, `0/0` overflow), `basics/` (warm `1,612 ms`, `505 ms`, `11` tok, `30.6 tok/s`, Chinese reply), `practical/` (warm `802 ms`, `1,011 ms`, `valid: yes`, `68` tok, valid Chinese JSON), `wild/` (warm `1,607 ms`, `1,009 ms`, `64` tok), `multi-model/` (Stage 1 `onnx-community/granite-embedding-97m-multilingual-r2-ONNX` WASM `q8` `117 MB` cross-lingual top-2 retrieval → Stage 2 ERNIE WebGPU `q4f16` `129` tok in `1,004 ms`). |
| `smoldocling-document` | `docling-project/SmolDocling-256M-preview` (`idefics3`) | Metal WebGPU-only `q4` (`255 MiB` / `267.7 MB`); CPU `--disable-gpu` needs-WebGPU degradation verified | **PROMOTED to 4.3.0** | **5/5 WebGPU routes + CPU degradation verified on 4.3.0:** `overview` (cold `60.2 s`, `WEBGPU q4`, `17` tiles `[1 × 17 × 3 × 512 × 512]`, `1,142` prompt tok, `256` output tok in `11,124 ms`, `23.0 tok/s`, coherent DocTags `Northwind Trading -Q2 Report`), `basics/` (warm `808 ms`, `15,284 ms`, `17` tiles, `459` output tok), `practical/` (warm `803 ms`, `15,599 ms`, `10` elements, `459` output tok → Markdown export), `wild/` (warm `803 ms`, `9,289 ms`, `tables: 1`, real OTSL table extraction `Region / Units / Revenue (USD) / Growth`), `multi-model/` (Stage 1 SmolDocling WebGPU `q4` `20,198 ms` → Stage 2 `onnx-community/Qwen2.5-0.5B-Instruct` WebGPU `q4` `10,777 ms`, coherent Q2 revenue growth brief). CPU `--disable-gpu` check confirmed honest `unsupported` state (`#gpuFallback` visible, `#run` disabled, `0` errors, `0/0` overflow). |

### 6.2 Allowlist Action for Parent / Integrator (`scripts/runtime-pin-allowlist.json`)
- **Move from `"4.2.0"` → `"4.3.0"`:**
  - `ernie-4-5-0-3b`
  - `gemma-3-270m`
  - `lfm2`
  - `smoldocling-document`
- **Retain under `"4.2.0"` (only the 2 multi-GB routes remain pending high-bandwidth live verification):**
  - `apertus-1-5b` (`1,867.0 MB` WASM `q4`)
  - `qwen2.5-vl` (`3,755.0 MB` WebGPU `q4f16` + `fp16`)

---

## 7. Phase 3 & Phase 5 Execution Log (2026-11-30)

Full evidence recorded in `reports/transformers-v4-phase3-phase5-probe.md` and `reports/transformers-v4-phase3-phase5-probe.json` (read-only live headless Google Chrome probes using Keychain-safe flags and Apple Silicon `apple / metal-3` WebGPU with `shader-f16: true`, 120s hard timeout per live probe).

### 7.1 Shared Pin Decision — `HOLD_3_7_5`

- **Shared `lib/webai.js` (`TRANSFORMERS_URL`) remains pinned at `3.7.5` (`HOLD_3_7_5`).**
- **Blocking regression (`smolvlm-vision-language` / `HuggingFaceTB/SmolVLM-256M-Instruct`):** On identical `AutoProcessor` inputs (`input_ids [1, 81]`, `pixel_values [1, 1, 3, 512, 512]`, `pixel_attention_mask [1, 1, 512, 512]`) and the identical `apple / metal-3` WebGPU adapter:
  - `3.7.5` (`q4f16`, 180s cap): **PASS** (`439 ms` infer, `359 ms` TTFT, `14` tokens, `" There are many trees, grass, and bushes in the forest."`).
  - `4.3.0`: **REGRESSION** across multiple runs — `q4f16` on `sample-river.jpg` produced deterministic repeating output (`" The background music you can be found in the background music..."`, twice), stalled in prefill on `sample-cats.jpg`, and stalled after token 1 on `q4`.
- **Blast radius:** `439` model directories (including `294 / 409` built declared `transformers.js` routes) and `6` showcases import from `lib/webai.js`, including **9 shared-pin WebGPU `image-text-to-text` routes** exposed to the v4 native C++ WebGPU EP rewrite.

### 7.2 Passing & Timed-Out Phase 3 Probes on `4.3.0`

| Route / Model | Backend / Dtype | Result | Observed Evidence |
|---|---|---|---|
| `smollm2-135m` (`HuggingFaceTB/SmolLM2-135M-Instruct`) | WASM `q8` & WebGPU `q8` | **PASS** | WASM: `746 ms` infer (`302 ms` TTFT), `24` tok, `logitsDims [1, 40, 49152]`; WebGPU warm: `2,158 ms` infer (`773 ms` TTFT), coherent API explanation, `0` errors. |
| `gpt2-text-generation` (`Xenova/gpt2`) | WASM `int8` | **PASS** | `737 ms` infer (`5 -> 12` tokens, coherent completion), `0` errors. |
| `chinese-spell-check` (`shibing624/macbert4csc-base-chinese`) | WASM `fp32` | **PARITY + 120s TIMEOUT** | Manual `BertTokenizer` + `BertForMaskedLM` parity identical (`[1, 17]` IDs); `474 MB` download reached `63.57%` (`301.56 MB`) at `120,001 ms`. |
| `qwen3-0-6b-wasm` (`onnx-community/Qwen3-0.6B-ONNX`) | WASM `q8` | **120s TIMEOUT** | Config/tokenizer loaded; `onnx/model_quantized.onnx` reached `91.39%` (`564.52 MB / 617.69 MB`) at `120,003 ms`. |
| `apertus-1-5b` & `qwen2.5-vl` (`4.2.0` holds) | WASM `q4` / WebGPU `q4f16` | **CLASS/INPUT PARITY** | Both register cleanly and match `AutoTokenizer` / `Qwen2_5_VLProcessor` outputs identically between `4.2.0` and `4.3.0`; multi-GB weights unverified inside 120s cap. |

### 7.3 Phase 5 Blocked-Family Re-Verification (`4.3.0`)

- Comparing CDN bundles (`3.7.5` -> `4.3.0`): `830 -> 963` exports; `166 -> 213` `AutoModel` `model_type` keys; `pipeline()` `SUPPORTED_TASKS` unchanged at `25`.
- **0 / 16 legacy blocked families in `AGENTS.md` gained runnable support in `4.3.0`**: `pegasus`, `gliner`, `got-ocr2`, `git`, `vilt`, `kosmos-2`, `mask2former`, `internvl`, `canine`, `pix2struct`, `videomae`, `parler-tts`, `layoutlmv3`, `aimv2`, `tapas`, and `new`/`gte` all remain unsupported in Transformers.js.

### 7.4 Authorized `@huggingface/transformers@4.3.2` Local-Override Track

- While the shared `lib/webai.js` pin stays at `3.7.5` (`HOLD_3_7_5`), **`@huggingface/transformers@4.3.2`** (latest npm release) is authorized via isolated per-worker local pins / `allowedLocalOverrides` in `scripts/runtime-pin-allowlist.json` for new v4 architectures absent from `3.7.5` (including `qwen3_5`, `sam3_tracker`, `chatterbox`, `glm_ocr`, `openai_privacy_filter`, `gemma4`, `lfm3`, `lfm3_vl`, `cohere_asr`, `voxtral_realtime`, `lighton_ocr`, `mistral3`, and `nanochat`), subject to live Chrome verification per route.
