import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { resolve, dirname } from "node:path";

const ROUTES = [
  { path: "models/surface-normals/basics/index.html", models: ["onnx-community/sapiens-normal-0.3b"] },
  { path: "models/surface-normals/practical/index.html", models: ["onnx-community/sapiens-normal-0.3b"] },
  { path: "models/surface-normals/wild/index.html", models: ["onnx-community/sapiens-normal-0.3b"] },
  { path: "models/surface-normals/multi-model/index.html", models: ["onnx-community/sapiens-normal-0.3b"] },
  { path: "models/scunet-image-denoising/basics/index.html", models: ["Heliosoph/scunet-onnx"] },
  { path: "models/scunet-image-denoising/wild/index.html", models: ["Heliosoph/scunet-onnx"] },
  { path: "models/scunet-image-denoising/multi-model/index.html", models: ["Heliosoph/scunet-onnx", "SceneWorks/real-esrgan-onnx"], multiEnable: true },
  { path: "models/informative-drawings-lineart/basics/index.html", models: ["rocca/informative-drawings-line-art-onnx"] },
  { path: "models/informative-drawings-lineart/wild/index.html", models: ["rocca/informative-drawings-line-art-onnx"], noInnerHtmlRender: true },
  { path: "models/informative-drawings-lineart/multi-model/index.html", models: ["rocca/informative-drawings-line-art-onnx", "onnx-community/depth-anything-v2-small"], multiEnable: true },
  { path: "models/animegan-cartoonization/basics/index.html", models: ["vumichien/AnimeGANv2_Hayao"] },
  { path: "models/animegan-cartoonization/wild/index.html", models: ["vumichien/AnimeGANv2_Hayao"] },
  { path: "models/animegan-cartoonization/multi-model/index.html", models: ["vumichien/AnimeGANv2_Hayao", "Xenova/modnet"], multiEnable: true },
  { path: "models/fast-neural-style-transfer/basics/index.html", models: ["onnxmodelzoo/candy-9"] },
  { path: "models/fast-neural-style-transfer/wild/index.html", models: ["onnxmodelzoo/candy-9"] },
  { path: "models/fast-neural-style-transfer/multi-model/index.html", models: ["onnxmodelzoo/candy-9", "vumichien/AnimeGANv2_Hayao"], multiEnable: true },
  { path: "models/raft-optical-flow/index.html", models: ["opencv/optical_flow_estimation_raft"], pair: true },
  { path: "models/raft-optical-flow/basics/index.html", models: ["opencv/optical_flow_estimation_raft"], pair: true },
  { path: "models/raft-optical-flow/practical/index.html", models: ["opencv/optical_flow_estimation_raft"], pair: true },
  { path: "models/raft-optical-flow/wild/index.html", models: ["opencv/optical_flow_estimation_raft"], pair: true },
  { path: "models/fashion-clip-search/index.html", models: ["patrickjohncyh/fashion-clip"], multiFile: true, noInnerHtmlRender: true },
  { path: "models/fashion-clip-search/basics/index.html", models: ["patrickjohncyh/fashion-clip"], multiFile: true, noInnerHtmlRender: true },
  { path: "models/fashion-clip-search/practical/index.html", models: ["patrickjohncyh/fashion-clip"], multiFile: true, noInnerHtmlRender: true },
  { path: "models/fashion-clip-search/wild/index.html", models: ["patrickjohncyh/fashion-clip"], multiFile: true, noInnerHtmlRender: true },
  { path: "models/aliked-lightglue-matching/basics/index.html", models: ["bukuroo/ALIKED-LightGlue-ONNX"], pair: true },
  { path: "models/aliked-lightglue-matching/wild/index.html", models: ["bukuroo/ALIKED-LightGlue-ONNX"], pair: true },
  { path: "models/dpt-depth/wild/index.html", models: ["Xenova/dpt-hybrid-midas"] },
  { path: "models/dpt-depth/multi-model/index.html", models: ["Xenova/dpt-hybrid-midas", "Xenova/segformer-b0-finetuned-ade-512-512"], multiEnable: true },
  { path: "models/metric3d-depth/wild/index.html", models: ["onnx-community/metric3d-vit-small"] },
  { path: "models/depth-anything-v2-large/wild/index.html", models: ["onnx-community/depth-anything-v2-large"] },
  { path: "models/manga-ocr/basics/index.html", models: ["onnx-community/manga-ocr-base-ONNX"] },
  { path: "models/manga-ocr/wild/index.html", models: ["onnx-community/manga-ocr-base-ONNX"] },
  { path: "models/nougat-ocr/basics/index.html", models: ["Xenova/nougat-small"] },
  { path: "models/nougat-ocr/multi-model/index.html", models: ["Xenova/nougat-small", "Xenova/distilbart-cnn-6-6"], multiEnable: true },
  { path: "models/trocr-handwriting/basics/index.html", models: ["Xenova/trocr-small-handwritten"] },
  { path: "models/trocr-handwriting/wild/index.html", models: ["Xenova/trocr-small-handwritten"] },
  { path: "models/trocr-ocr/wild/index.html", models: ["Xenova/trocr-small-printed"] },
  { path: "models/trocr-base-printed/wild/index.html", models: ["Xenova/trocr-base-printed"] },
  { path: "models/math-formula-ocr/wild/index.html", models: ["Xenova/texify"] },
  { path: "models/vit-gpt2-captioning/wild/index.html", models: ["Xenova/vit-gpt2-image-captioning"] },
];

function extractInlineModuleScripts(html) {
  const scripts = [];
  const re = /<script\s+type="module"\s*>([\s\S]*?)<\/script>/g;
  let m;
  while ((m = re.exec(html)) !== null) scripts.push(m[1]);
  return scripts;
}

describe("Wave 11 Media Input UX Shard (vision-inputs-batch3)", () => {
  it("covers all 40 vision ladder routes across 18 families", () => {
    assert.equal(ROUTES.length, 40);
    const families = new Set(ROUTES.map((r) => r.path.split("/")[1]));
    assert.equal(families.size, 18);
    for (const r of ROUTES) {
      assert.ok(existsSync(r.path), `Missing route: ${r.path}`);
    }
  });

  for (const route of ROUTES) {
    describe(route.path, () => {
      const html = readFileSync(route.path, "utf8");

      it("has an accessible, full-hitbox <input type='file' accept='image/*'> inside a >=44px label", () => {
        assert.match(
          html,
          /<label\s+class="upload-btn"\s+id="uploadDrop"\s+for="uploadFile">/,
          "Missing accessible label.upload-btn associated with uploadFile",
        );
        const inputMatch = html.match(/<input\s+[^>]*id="uploadFile"[^>]*>/);
        assert.ok(inputMatch, "Missing #uploadFile input");
        const tag = inputMatch[0];
        assert.match(tag, /type="file"/, "Input must be type='file'");
        assert.match(tag, /accept="image\/\*"/, "Input must have accept='image/*'");
        assert.doesNotMatch(tag, /\bhidden\b/, "File input must not use hidden attribute");
        assert.doesNotMatch(tag, /\bsr-only\b/, "File input must not use 1px sr-only");

        if (route.pair) {
          assert.match(
            html,
            /<label\s+class="upload-btn"\s+id="uploadDropB"\s+for="uploadFileB">/,
            "Pair route must expose a second accessible label.upload-btn for uploadFileB",
          );
          const inputBMatch = html.match(/<input\s+[^>]*id="uploadFileB"[^>]*>/);
          assert.ok(inputBMatch, "Pair route missing #uploadFileB input");
          assert.match(inputBMatch[0], /type="file"/);
          assert.match(inputBMatch[0], /accept="image\/\*"/);
          assert.doesNotMatch(inputBMatch[0], /\bhidden\b|\bsr-only\b/);
        }

        assert.match(html, /\.upload-btn\s*\{[\s\S]*?min-block-size:\s*48px;/, "Missing 48px min-block-size (>=44px inner hitbox)");
        assert.match(html, /\.upload-btn\s*\{[\s\S]*?min-inline-size:\s*48px;/, "Missing 48px min-inline-size (>=44px inner hitbox)");
        assert.match(html, /\.upload-btn input\[type="file"\]\s*\{[\s\S]*?inset:\s*0;/, "File input must cover full hitbox with inset: 0");
        assert.doesNotMatch(html, /\.upload-btn input\[type="file"\][^}]*display:\s*none/, "File input must never use display: none");
        assert.match(html, /\.upload-btn:focus-within/, "Missing :focus-within ring");
        assert.match(html, /\.upload-btn:has\(input:focus-visible\)/, "Missing :has(input:focus-visible) ring");
        assert.match(html, /\.upload-btn:has\(input:disabled\)/, "Missing :has(input:disabled) style");
      });

      it("uses design tokens only (zero raw hex and zero --ok/--err tokens) in upload styles", () => {
        const uploadCss = html.match(/\.upload-row\s*\{[\s\S]*?\.upload-btn input\[type="file"\]:disabled\s*\{[^}]*\}/);
        assert.ok(uploadCss, "Missing upload CSS block");
        assert.doesNotMatch(uploadCss[0], /#[0-9a-fA-F]{3,8}\b/, "Upload CSS must use design tokens only, zero raw hex");
        assert.doesNotMatch(uploadCss[0], /var\(--(?:ok|err)\b/, "Upload CSS must never use --ok or --err custom properties");
        for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
          assert.doesNotMatch(m[1], /var\(--(?:ok|err)\b/, "Page styles must use --good/--bad, never --ok/--err");
        }
      });

      it("wires change, drop, paste, imgSeq guard, URL.revokeObjectURL, busy disabled sync, and .err surfacing", () => {
        assert.match(html, /imgSeq/, "Missing imgSeq stale-load guard");
        assert.match(html, /URL\.createObjectURL\(/, "Missing URL.createObjectURL");
        assert.match(html, /URL\.revokeObjectURL\(/, "Missing URL.revokeObjectURL cleanup");
        assert.match(html, /addEventListener\("change"/, "Missing change listener on file input");
        assert.match(html, /addEventListener\("drop"/, "Missing drop listener");
        assert.match(html, /document\.addEventListener\("paste"/, "Missing paste listener");
        assert.match(html, /uploadFile\.disabled\s*=/, "Missing busy disabled sync on uploadFile");
        assert.match(html, /Could not read image:/, "Missing readable error message on decode failure");
        assert.match(
          html,
          /classList\.add\("err"\)|classList\.toggle\("err"|setStatus\([^)]*"err"\)|setStatus\([^)]*,\s*true\)|"status err"/,
          "Missing visible .status.err error styling",
        );
      });

      it("re-checks staleness AND busy/reading after every await, and invalidates in-flight loads on run start", () => {
        if (route.multiFile) {
          // fashion-clip handleFiles holds its own busy refcount; staleness is imgSeq-only by design.
          assert.match(html, /if \(seq !== imgSeq\) return;/);
          return;
        }
        assert.doesNotMatch(
          html,
          /if \(seq !== imgSeq\) return;/,
          "Bare post-await staleness check must also reject results that land while busy",
        );
        assert.match(
          html,
          /seq !== imgSeq \|\| (?:busy|reading)|seq !== \(isB \? imgSeqB : imgSeq\) \|\| busy|seq!==imgSeq\|\|busy/,
          "Missing post-await `|| busy` (or `|| reading`) guard",
        );
        const bumps = html.split("++imgSeq").length - 1;
        assert.ok(bumps >= 2, `Expected ++imgSeq on load AND on run/source switch, found ${bumps}`);
      });

      it("introduces zero .innerHTML inside newly added upload handlers", () => {
        const handlerMatch = html.match(/async function handleFile[s]?\([\s\S]*?document\.addEventListener\("paste"[\s\S]*?\}\);/);
        assert.ok(handlerMatch, "Missing handleFile/handleFiles + paste block");
        assert.doesNotMatch(handlerMatch[0], /\.innerHTML\b/, "Upload handler must not use .innerHTML");
      });

      if (route.noInnerHtmlRender) {
        it("renders uploaded labels/cards with zero .innerHTML injection", () => {
          const scripts = extractInlineModuleScripts(html).join("\n");
          assert.doesNotMatch(scripts, /\.innerHTML\s*=/, "Route rendering user filenames must not use .innerHTML");
        });
      }

      if (route.multiEnable) {
        it("guards maybeEnable() against busy state and restores via maybeEnable() in finally", () => {
          assert.match(html, /function maybeEnable\(\)\s*\{[^}]*busy/, "maybeEnable() must check busy");
          assert.match(html, /finally\s*\{[^}]*busy\s*=\s*false;[^}]*maybeEnable\(\);/, "finally must reset busy and call maybeEnable()");
        });
      }

      if (route.multiFile) {
        it("stages multi-file uploads, preserves skipped errors, and refcounts busy state", () => {
          assert.match(html, /function beginBusy\(\)/);
          assert.match(html, /function endBusy\(\)/);
          assert.match(html, /const staged = \[\]/);
          assert.match(html, /skipped/);
          assert.match(html, /finally\s*\{\s*endBusy\(\);\s*\}/);
        });
      }

      it("preserves literal modelId declarations and createModelLoader adoption", () => {
        assert.match(html, /createModelLoader\(/, "Must preserve createModelLoader");
        for (const id of route.models) {
          const escaped = id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
          assert.match(html, new RegExp(`modelId:\\s*["']${escaped}["']`), `Missing literal modelId: ${id}`);
        }
      });

      it("keeps any Show the code data-lines references within target file bounds", () => {
        const re = /data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"|data-lines="(\d+)-(\d+)"[^>]*data-src="([^"]+)"/g;
        let m;
        while ((m = re.exec(html)) !== null) {
          const src = m[1] || m[6];
          const start = Number(m[2] || m[4]);
          const end = Number(m[3] || m[5]);
          const target = src.startsWith("/web-ai-showcase/")
            ? resolve(src.slice("/web-ai-showcase/".length))
            : resolve(dirname(route.path), src);
          assert.ok(existsSync(target), `Show-code target missing: ${src}`);
          const lineCount = readFileSync(target, "utf8").split("\n").length;
          assert.ok(
            start >= 1 && end >= start && end <= lineCount,
            `Show-code bounds ${start}-${end} out of range (1..${lineCount}) for ${src}`,
          );
        }
      });

      it("has syntactically valid inline ES module script(s)", () => {
        const scripts = extractInlineModuleScripts(html);
        assert.ok(scripts.length >= 1, "Expected at least one inline module script");
        for (const code of scripts) {
          execFileSync(process.execPath, ["--input-type=module", "--check"], {
            input: code,
            stdio: ["pipe", "pipe", "pipe"],
          });
        }
      });
    });
  }

  describe("async concurrency regressions (review 331ec674)", () => {
    const read = (p) => readFileSync(p, "utf8");

    for (const p of [
      "models/fashion-clip-search/index.html",
      "models/fashion-clip-search/basics/index.html",
      "models/fashion-clip-search/practical/index.html",
      "models/fashion-clip-search/wild/index.html",
    ]) {
      it(`${p} serializes catalog embedding so embedCatalog() never overlaps`, () => {
        const html = read(p);
        assert.match(html, /if \(embedding\) \{ reembedRequested = true; return; \}/);
        assert.match(html, /\} while \(reembedRequested\);/);
        assert.match(html, /finally \{ pendingNote = ""; embedding = false; endBusy\(\); \}/);
        assert.equal(html.split("engine.embedCatalog(").length - 1, 1, "exactly one embedCatalog call site (inside the serialized loop)");
        assert.match(html, /if \(skipped\.length\) pendingNote = /, "skip notes are carried into the serialized embed, not appended racily");
      });
    }

    for (const p of [
      "models/raft-optical-flow/index.html",
      "models/raft-optical-flow/basics/index.html",
      "models/raft-optical-flow/practical/index.html",
      "models/raft-optical-flow/wild/index.html",
    ]) {
      it(`${p} preserves uploaded Frame 2 on boot, mutates only after await, and invalidates imgSeqB on clear`, () => {
        const html = read(p);
        assert.match(html, /\{ keepFrame2: true \}\);/, "boot sample must keep an uploaded Frame 2");
        assert.match(html, /const (?:b|bmp) = await urlToBitmap\(src\);\n\s+if \(seq !== imgSeq \|\| busy\) return;\n\s+for \(const c of samplesEl\.children\)/, "sample state/DOM mutations must follow the awaited decode + guard");
        assert.match(html, /if \(!keepFrame2\) \{\n\s+\+\+imgSeqB;/);
        assert.match(html, /if \(busy\) return;\n\s+\+\+imgSeqB;\n\s+customFrame2Bmp = null;/, "clearing Frame 2 must bump imgSeqB");
        assert.equal(html.split("if (seq !== (isB ? imgSeqB : imgSeq) || busy) return;").length - 1, 2);
      });
    }

    for (const p of ["models/aliked-lightglue-matching/basics/index.html", "models/aliked-lightglue-matching/wild/index.html"]) {
      it(`${p} guards makeB() with imgSeqB and keeps uploaded B through boot`, () => {
        const html = read(p);
        assert.match(html, /const seqB=\+\+imgSeqB;/);
        assert.match(html, /if\(seqB!==imgSeqB\|\|busy\|\|src!==baseImg\)return false;/);
        assert.match(html, /\{boot:true\}\);/);
        assert.match(html, /const im=await decodeImage\(s\.src\);\n\s+if\(seq!==imgSeq\|\|busy\)return;\n\s+for\(const t of/, "pick() mutations must follow the awaited decode + guard");
        assert.equal(html.split("if (seq !== (isB ? imgSeqB : imgSeq) || busy) return;").length - 1, 2);
        assert.match(html, /busy=true;\+\+imgSeq;\+\+imgSeqB;/);
      });
    }

    it("models/vit-gpt2-captioning/wild keeps Auto-narrate stoppable mid-caption and locks Start while busy", () => {
      const html = read("models/vit-gpt2-captioning/wild/index.html");
      assert.match(html, /\$\("loop"\)\.disabled = !stream \|\| \(busy && !looping\);/);
      assert.match(html, /\$\("start"\)\.disabled = busy;/);
      assert.match(html, /if \(!stream \|\| busy\) return;\n\s+\+\+imgSeq;\n\s+inputMode = "camera";/);
      assert.match(html, /\$\("start"\)\.addEventListener\("click", async \(\) => \{\n\s+if \(busy\) return;\n\s+\+\+imgSeq;/);
    });

    for (const p of [
      "models/scunet-image-denoising/basics/index.html",
      "models/scunet-image-denoising/wild/index.html",
      "models/scunet-image-denoising/multi-model/index.html",
    ]) {
      it(`${p} commits bmp + noisy preview atomically and invalidates previews on run start`, () => {
        const html = read(p);
        assert.match(html, /if \(pseq !== previewSeq \|\| busy\) return false;\n\s+state\.bmp = b; state\.noisy = noisy;/);
        assert.match(html, /busy = true; \+\+imgSeq; \+\+previewSeq;/);
      });
    }

    it("models/math-formula-ocr/wild invalidates uploads on draw/clear/preset and rejects zero-size images", () => {
      const html = read("models/math-formula-ocr/wild/index.html");
      assert.match(html, /addEventListener\("pointerdown", \(e\) => \{\n\s+\+\+imgSeq;/);
      assert.match(html, /\$\("clearBtn"\)\.addEventListener\("click", \(\) => \{\n\s+\+\+imgSeq;/);
      assert.match(html, /btn\.addEventListener\("click", \(\) => \{\n\s+\+\+imgSeq;/);
      assert.match(html, /if \(!img\.naturalWidth \|\| !img\.naturalHeight\) throw/);
    });

    it("models/manga-ocr/wild invalidates pending uploads when a camera frame is read", () => {
      const html = read("models/manga-ocr/wild/index.html");
      assert.match(html, /if \(reading\) \{ r\.cleanup\(\); return; \}\n\s+\+\+imgSeq;/);
      assert.match(html, /if \(seq !== imgSeq \|\| reading\) \{ bmp\.close\?\.\(\); return; \}/);
    });

    for (const p of ["models/trocr-handwriting/wild/index.html", "models/trocr-ocr/wild/index.html"]) {
      it(`${p} blocks camera switches while busy and never flips source mid-run`, () => {
        const html = read(p);
        assert.match(html, /\$\("camBtn"\)\.addEventListener\("click", async \(\) => \{\n\s+if \(busy\) return;\n\s+\+\+imgSeq;/);
        assert.match(html, /if \(busy\) \{ syncControls\(\); return; \}\n\s+inputMode = "camera";/);
      });
    }
  });
});
