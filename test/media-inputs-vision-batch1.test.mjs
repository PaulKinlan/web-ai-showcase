import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { resolve, dirname } from "node:path";

const ROUTES = [
  { path: "models/sam2-segmentation/basics/index.html", models: ["onnx-community/sam2.1-hiera-tiny-ONNX"] },
  { path: "models/sam2-segmentation/practical/index.html", models: ["onnx-community/sam2.1-hiera-tiny-ONNX"] },
  { path: "models/sam2-segmentation/wild/index.html", models: ["onnx-community/sam2.1-hiera-tiny-ONNX"] },
  { path: "models/sam2-segmentation/multi-model/index.html", models: ["onnx-community/sam2.1-hiera-tiny-ONNX", "Xenova/mobilevit-small"] },
  { path: "models/owlv2-zero-shot-detection/basics/index.html", models: ["Xenova/owlv2-base-patch16-ensemble"] },
  { path: "models/owlv2-zero-shot-detection/wild/index.html", models: ["Xenova/owlv2-base-patch16-ensemble"] },
  { path: "models/owlv2-zero-shot-detection/multi-model/index.html", models: ["Xenova/owlv2-base-patch16-ensemble", "Xenova/slimsam-77-uniform"] },
  { path: "models/owlvit-detection/basics/index.html", models: ["Xenova/owlvit-base-patch32"] },
  { path: "models/owlvit-detection/practical/index.html", models: ["Xenova/owlvit-base-patch32"] },
  { path: "models/owlvit-detection/wild/index.html", models: ["Xenova/owlvit-base-patch32"] },
  { path: "models/owlvit-detection/multi-model/index.html", models: ["Xenova/owlvit-base-patch32", "Xenova/slimsam-77-uniform"] },
  { path: "models/grounding-dino/basics/index.html", models: ["onnx-community/grounding-dino-tiny-ONNX"] },
  { path: "models/grounding-dino/wild/index.html", models: ["onnx-community/grounding-dino-tiny-ONNX"] },
  { path: "models/grounding-dino/multi-model/index.html", models: ["onnx-community/grounding-dino-tiny-ONNX", "Xenova/slimsam-77-uniform"] },
  { path: "models/modnet-portrait-matting/basics/index.html", models: ["Xenova/modnet"] },
  { path: "models/modnet-portrait-matting/multi-model/index.html", models: ["Xenova/modnet", "Xenova/vit-base-patch16-224"] },
  { path: "models/swin2sr-super-resolution/basics/index.html", models: ["Xenova/swin2SR-classical-sr-x2-64"] },
  { path: "models/swin2sr-super-resolution/wild/index.html", models: ["Xenova/swin2SR-classical-sr-x2-64"] },
  { path: "models/swin2sr-super-resolution/multi-model/index.html", models: ["briaai/RMBG-1.4", "Xenova/swin2SR-classical-sr-x2-64"] },
  { path: "models/rtdetr-detection/practical/index.html", models: ["onnx-community/rtdetr_r18vd"] },
  { path: "models/rtdetr-detection/wild/index.html", models: ["onnx-community/rtdetr_r18vd"] },
  { path: "models/detr-object-detection/wild/index.html", models: ["Xenova/detr-resnet-50"] },
  { path: "models/dfine-detection/wild/index.html", models: ["onnx-community/dfine_s_coco-ONNX"] },
  { path: "models/clip-zero-shot-image/wild/index.html", models: ["Xenova/clip-vit-base-patch16"] },
  { path: "models/depth-anything/wild/index.html", models: ["onnx-community/depth-anything-v2-small"] },
  { path: "models/depth-pro-metric/wild/index.html", models: ["onnx-community/DepthPro-ONNX"] },
  { path: "models/nomic-embed-vision-v1-5/basics/index.html", models: ["nomic-ai/nomic-embed-vision-v1.5"] },
  { path: "models/nomic-embed-vision-v1-5/wild/index.html", models: ["nomic-ai/nomic-embed-vision-v1.5"] },
  { path: "models/nomic-embed-vision-v1-5/multi-model/index.html", models: ["nomic-ai/nomic-embed-vision-v1.5", "Xenova/vit-gpt2-image-captioning"] },
  { path: "models/table-transformer/multi-model/index.html", models: ["Xenova/table-transformer-detection", "Xenova/table-transformer-structure-recognition", "Xenova/trocr-small-printed"] },
];

function extractInlineModuleScripts(html) {
  const scripts = [];
  const re = /<script\s+type="module"\s*>([\s\S]*?)<\/script>/g;
  let m;
  while ((m = re.exec(html)) !== null) scripts.push(m[1]);
  return scripts;
}

describe("Media Input UX Shard M3 (vision-inputs-batch1)", () => {
  it("covers all 30 flagship vision ladder routes across 14 families", () => {
    assert.equal(ROUTES.length, 30);
    for (const r of ROUTES) {
      assert.ok(existsSync(r.path), `Missing route: ${r.path}`);
    }
  });

  for (const route of ROUTES) {
    describe(route.path, () => {
      const html = readFileSync(route.path, "utf8");

      it("has an accessible, non-hidden <input type='file' accept='image/*'> inside a >=44px label", () => {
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

        assert.match(html, /\.upload-btn\s*\{[\s\S]*?min-block-size:\s*48px;/, "Missing 48px min-block-size (ensures >=44px inner input height inside 2px border)");
        assert.match(html, /\.upload-btn\s*\{[\s\S]*?min-inline-size:\s*48px;/, "Missing 48px min-inline-size (ensures >=44px inner input width inside 2px border)");
        assert.match(html, /\.upload-btn:has\(input:focus-visible\)/, "Missing :has(input:focus-visible) outline");
        assert.match(html, /\.upload-btn:has\(input:disabled\)/, "Missing :has(input:disabled) style");
      });

      it("introduces zero raw hex colors in upload styles", () => {
        const uploadCss = html.match(/\.upload-row\s*\{[\s\S]*?\.upload-btn input\[type="file"\]:disabled\s*\{[^}]*\}/);
        assert.ok(uploadCss, "Missing upload CSS block");
        assert.doesNotMatch(uploadCss[0], /#[0-9a-fA-F]{3,8}\b/, "Upload CSS must use design tokens only, zero raw hex");
      });

      it("wires change, drag-and-drop, clipboard paste, imgSeq guard, URL.revokeObjectURL, disabled sync, and .err handling", () => {
        assert.match(html, /imgSeq/, "Missing imgSeq stale-load guard");
        assert.match(html, /URL\.createObjectURL\(/, "Missing URL.createObjectURL validation");
        assert.match(html, /URL\.revokeObjectURL\(/, "Missing URL.revokeObjectURL cleanup");
        assert.match(html, /uploadFile\.addEventListener\("change"/, "Missing change listener on uploadFile");
        assert.match(html, /uploadDrop\.addEventListener\("drop"/, "Missing drop listener on uploadDrop");
        assert.match(html, /document\.addEventListener\("paste"/, "Missing paste listener");
        assert.match(html, /uploadFile"\)\.disabled\s*=\s*true|uploadFile\.disabled\s*=\s*true/, "Missing busy disabled sync");
        assert.match(html, /Could not read image:/, "Missing readable error message on decode failure");
        assert.match(html, /\.classList\.add\("err"\)/, "Missing .status.err error styling");
      });

      it("introduces zero .innerHTML inside newly added upload handlers", () => {
        const handlerMatch = html.match(/async function handleFile[s]?\([\s\S]*?document\.addEventListener\("paste"[\s\S]*?\}\);/);
        assert.ok(handlerMatch, "Missing handleFile/handleFiles + paste block");
        assert.doesNotMatch(handlerMatch[0], /\.innerHTML\b/, "Upload handler must not use .innerHTML");
      });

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
          assert.ok(start >= 1 && end >= start && end <= lineCount, `Show-code bounds ${start}-${end} out of range (1..${lineCount}) for ${src}`);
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

  describe("async busy refcount, mixed-batch staging, and webcam overwrite regressions", () => {
    for (const p of [
      "models/nomic-embed-vision-v1-5/basics/index.html",
      "models/nomic-embed-vision-v1-5/wild/index.html",
      "models/nomic-embed-vision-v1-5/multi-model/index.html",
    ]) {
      it(`${p} stages multi-file uploads, preserves skipped errors, and refcounts busy state`, () => {
        const html = readFileSync(p, "utf8");
        assert.match(html, /function beginBusy\(\)/);
        assert.match(html, /function endBusy\(\)/);
        assert.match(html, /const staged = \[\];/);
        assert.match(html, /const skipped = \[\];/);
        assert.match(html, /classList\.toggle\("err",\s*skipped\.length > 0\)/);
        if (p.endsWith("basics/index.html")) assert.match(html, /await search\(\);[\s\S]*catch[\s\S]*finally \{ endBusy\(\); \}/);
        if (p.endsWith("wild/index.html")) assert.match(html, /await place\(\);[\s\S]*catch[\s\S]*finally \{ endBusy\(\); \}/);
      });
    }

    it("models/grounding-dino/multi-model/index.html refcounts busy state and defers ?auto segment click past finally", () => {
      const html = readFileSync("models/grounding-dino/multi-model/index.html", "utf8");
      assert.match(html, /function beginBusy\(\)/);
      assert.match(html, /function endBusy\(\)/);
      assert.match(html, /finally \{ \$\("run"\)\.disabled = false; endBusy\(\); \}\s*if \(shouldAutoSegment\) \$\("boxList"\)\.firstElementChild\.click\(\);/);
    });

    for (const p of [
      "models/sam2-segmentation/basics/index.html",
      "models/sam2-segmentation/practical/index.html",
      "models/sam2-segmentation/wild/index.html",
      "models/sam2-segmentation/multi-model/index.html",
    ]) {
      it(`${p} refcounts busy state across embedCurrent and segmentation`, () => {
        const html = readFileSync(p, "utf8");
        assert.match(html, /function beginBusy\(\)/);
        assert.match(html, /function endBusy\(\)/);
        assert.match(html, /finally \{ endBusy\(\); \}/);
      });
    }

    for (const p of [
      "models/rtdetr-detection/practical/index.html",
      "models/rtdetr-detection/wild/index.html",
      "models/detr-object-detection/wild/index.html",
      "models/dfine-detection/wild/index.html",
      "models/clip-zero-shot-image/wild/index.html",
    ]) {
      it(`${p} guards post-await webcam frame draws when stopped by upload`, () => {
        const html = readFileSync(p, "utf8");
        assert.match(html, /if \(fromWebcam && !running\) return/);
      });
    }
  });
});
