import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { resolve, dirname } from "node:path";

const ROUTES = [
  { path: "models/interactive-segmenter/index.html", sharedMount: true },
  { path: "models/interactive-segmenter/basics/index.html", sharedMount: true },
  { path: "models/interactive-segmenter/practical/index.html", sharedMount: true },
  { path: "models/interactive-segmenter/wild/index.html", sharedMount: true },
  { path: "models/interactive-segmenter/multi-model/index.html", sharedMount: true },
  { path: "models/pp-ocrv5-mobile/wild/index.html" },
  { path: "models/granite-docling-258m/basics/index.html" },
  { path: "models/granite-docling-258m/wild/index.html" },
  { path: "models/granite-docling-258m/multi-model/index.html" },
  { path: "models/lfm2-5-vl-450m/basics/index.html", models: ["onnx-community/LFM2.5-VL-450M-ONNX"] },
  { path: "models/lfm2-5-vl-450m/wild/index.html", models: ["onnx-community/LFM2.5-VL-450M-ONNX"] },
  { path: "models/rtdetr-v2-r18vd/practical/index.html", models: ["onnx-community/rtdetr_v2_r18vd-ONNX"] },
  { path: "models/rtdetr-v2-r18vd/wild/index.html", models: ["onnx-community/rtdetr_v2_r18vd-ONNX"] },
  { path: "models/yolo11-detection/wild/index.html", models: ["webnn/yolo11n"] },
  { path: "models/yolov10-detection/wild/index.html", models: ["onnx-community/yolov10n"] },
  { path: "models/real-esrgan-super-resolution/basics/index.html", models: ["SceneWorks/real-esrgan-onnx"] },
  { path: "models/real-esrgan-super-resolution/wild/index.html", models: ["SceneWorks/real-esrgan-onnx"] },
  { path: "models/real-esrgan-super-resolution/multi-model/index.html", models: ["SceneWorks/real-esrgan-onnx", "edgetools/ddcolor"], multiBusy: true },
  { path: "models/gfpgan-face-restoration/basics/index.html", models: ["Neus/GFPGANv1.4"] },
  { path: "models/gfpgan-face-restoration/wild/index.html", models: ["Neus/GFPGANv1.4"] },
  { path: "models/gfpgan-face-restoration/multi-model/index.html", models: ["Neus/GFPGANv1.4", "SceneWorks/real-esrgan-onnx"], multiBusy: true },
  { path: "models/lama-image-inpainting/basics/index.html", models: ["Carve/LaMa-ONNX"] },
  { path: "models/lama-image-inpainting/wild/index.html", models: ["Carve/LaMa-ONNX"] },
  { path: "models/lama-image-inpainting/multi-model/index.html", models: ["Carve/LaMa-ONNX", "SceneWorks/real-esrgan-onnx"], multiBusy: true },
  { path: "models/ddcolor-image-colorization/wild/index.html", models: ["edgetools/ddcolor"] },
  { path: "models/ddcolor-image-colorization/multi-model/index.html", models: ["opencv/deblurring_nafnet", "edgetools/ddcolor"], multiBusy: true },
  { path: "models/nafnet-image-deblurring/basics/index.html", models: ["opencv/deblurring_nafnet"] },
  { path: "models/nafnet-image-deblurring/wild/index.html", models: ["opencv/deblurring_nafnet"] },
  { path: "models/nafnet-image-deblurring/multi-model/index.html", models: ["opencv/deblurring_nafnet", "breezedeus/cnstd-ppocr-en_PP-OCRv3_det"], multiBusy: true },
  { path: "models/iat-low-light-enhancement/basics/index.html", models: ["Pezhgorski/IAT-ONNX"] },
  { path: "models/iat-low-light-enhancement/wild/index.html", models: ["Pezhgorski/IAT-ONNX"] },
  { path: "models/iat-low-light-enhancement/multi-model/index.html", models: ["Pezhgorski/IAT-ONNX", "breezedeus/cnstd-ppocr-en_PP-OCRv3_det"], multiBusy: true },
  { path: "models/microdehaze-image-dehazing/basics/index.html", models: ["Vive-k-kumar/micro-dehaze-net"] },
  { path: "models/microdehaze-image-dehazing/wild/index.html", models: ["Vive-k-kumar/micro-dehaze-net"] },
  { path: "models/microdehaze-image-dehazing/multi-model/index.html", models: ["Vive-k-kumar/micro-dehaze-net", "onnx-community/yolov10n"], multiBusy: true },
  { path: "models/uvdoc-document-dewarping/basics/index.html", models: ["PaddlePaddle/UVDoc_onnx"] },
  { path: "models/uvdoc-document-dewarping/wild/index.html", models: ["PaddlePaddle/UVDoc_onnx"] },
  { path: "models/uvdoc-document-dewarping/multi-model/index.html", models: ["PaddlePaddle/UVDoc_onnx", "breezedeus/cnstd-ppocr-en_PP-OCRv3_det"], multiBusy: true },
];

function extractInlineModuleScripts(html) {
  const scripts = [];
  const re = /<script\s+type="module"\s*>([\s\S]*?)<\/script>/g;
  let m;
  while ((m = re.exec(html)) !== null) scripts.push(m[1]);
  return scripts;
}

describe("Media Input UX Shard (vision-inputs-batch2)", () => {
  it("covers all 38 vision ladder routes across 15 families", () => {
    assert.equal(ROUTES.length, 38);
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

        const uploadCss = html.match(/\.upload-row\s*\{[\s\S]*?\.upload-btn input\[type="file"\]:disabled\s*\{[^}]*\}/);
        assert.ok(uploadCss, "Missing upload CSS block");
        assert.match(uploadCss[0], /\.upload-btn\s*\{[\s\S]*?min-block-size:\s*48px;/, "Missing >=44px min-block-size (48px including border)");
        assert.match(uploadCss[0], /\.upload-btn\s*\{[\s\S]*?min-inline-size:\s*48px;/, "Missing >=44px min-inline-size (48px including border)");
        assert.match(uploadCss[0], /\.upload-btn input\[type="file"\]\s*\{[\s\S]*?inset:\s*0;/, "File input must cover full hit-box with inset: 0");
        assert.doesNotMatch(uploadCss[0], /display:\s*none/, "Upload CSS must never use display: none");
        assert.match(uploadCss[0], /\.upload-btn:focus-within/, "Missing :focus-within visible ring");
        assert.match(uploadCss[0], /\.upload-btn:has\(input:disabled\)/, "Missing :has(input:disabled) style");
      });

      it("uses design tokens only (zero raw hex, zero --ok/--err) in upload CSS", () => {
        const uploadCss = html.match(/\.upload-row\s*\{[\s\S]*?\.upload-btn input\[type="file"\]:disabled\s*\{[^}]*\}/);
        assert.ok(uploadCss, "Missing upload CSS block");
        assert.doesNotMatch(uploadCss[0], /#[0-9a-fA-F]{3,8}\b/, "Upload CSS must use design tokens only, zero raw hex");
        assert.doesNotMatch(uploadCss[0], /var\(--(?:ok|err)\b/, "Upload CSS must not reference invalid --ok/--err tokens");
      });

      it("wires change, drag-and-drop, clipboard paste, imgSeq guard, URL.revokeObjectURL, input reset, disabled sync, and .err handling", () => {
        assert.match(html, /imgSeq/, "Missing imgSeq stale-load guard");
        assert.match(html, /URL\.createObjectURL\(/, "Missing URL.createObjectURL");
        assert.match(html, /URL\.revokeObjectURL\(/, "Missing URL.revokeObjectURL cleanup");
        assert.match(html, /uploadFile\.addEventListener\("change"/, "Missing change listener on uploadFile");
        assert.match(html, /uploadFile\.value\s*=\s*""/, "Missing input.value reset after selection");
        assert.match(html, /uploadDrop\.addEventListener\("drop"/, "Missing drop listener on uploadDrop");
        assert.match(html, /document\.addEventListener\("paste"/, "Missing paste listener");
        assert.match(html, /uploadFile\.disabled\s*=\s*(?:true|busy)/, "Missing busy disabled sync on uploadFile");
        assert.match(html, /Could not read image:/, "Missing readable error message on decode failure");
        assert.match(html, /classList\.add\("err"\)|className\s*=\s*"status err"/, "Missing .status.err error styling");
      });

      it("introduces zero .innerHTML inside newly added upload handlers", () => {
        const handlerMatch = html.match(/async function handleFile\([\s\S]*?document\.addEventListener\("paste"[\s\S]*?\}\);/);
        assert.ok(handlerMatch, "Missing handleFile + paste block");
        assert.doesNotMatch(handlerMatch[0], /\.innerHTML\b/, "Upload handler must not use .innerHTML");
      });

      it("preserves createModelLoader / shared mount and literal modelId declarations", () => {
        if (route.sharedMount) {
          assert.match(html, /mountInteractiveDemo\(/, "Must preserve mountInteractiveDemo");
          assert.match(html, /data-no-media-enhance/, "Must suppress duplicate enhancement on hidden #upload");
        } else {
          assert.match(html, /createModelLoader\(/, "Must preserve createModelLoader");
        }
        for (const id of route.models || []) {
          const escaped = id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
          assert.match(html, new RegExp(`modelId:\\s*["']${escaped}["']`), `Missing literal modelId: ${id}`);
        }
      });

      if (route.multiBusy) {
        it("guards maybeEnable() against busy state so mid-run events cannot unlock controls", () => {
          assert.match(html, /function maybeEnable\(\)\s*\{\s*\$\("run"\)\.disabled\s*=\s*busy\s*\|\|/, "maybeEnable() must guard against busy");
          assert.match(html, /finally\s*\{\s*busy\s*=\s*false;\s*maybeEnable\(\);\s*\}/, "finally must clear busy and call maybeEnable()");
        });
      }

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

  describe("concurrency and webcam overwrite regressions", () => {
    it("models/rtdetr-v2-r18vd/practical/index.html declares running before pickSample, serializes scanStill vs webcam via camInFlight/busy, and checks imgSeq", () => {
      const html = readFileSync("models/rtdetr-v2-r18vd/practical/index.html", "utf8");
      const declIdx = html.indexOf("let stream = null, running = false");
      const callIdx = html.indexOf('pickSample($("samples").firstElementChild)');
      assert.ok(declIdx > 0 && declIdx < callIdx, "running must be declared before initial pickSample()");
      assert.match(html, /if \(!engine\.ready \|\| !currentURL \|\| busy\) return;/);
      assert.match(html, /if \(camInFlight\) await camInFlight\.catch\(\(\) => \{\}\);/);
      assert.match(html, /const r = await engine\.detect\(snapUrl\);\s*if \(seq !== imgSeq\) return;/);
      assert.match(html, /\$\("startCam"\)\.disabled = true;/);
      assert.match(html, /\$\("startCam"\)\.disabled = !engine\.ready \|\| !navigator\.mediaDevices\?\.getUserMedia;/);
      assert.match(html, /p = engine\.detect\(url\);\s*camInFlight = p;\s*const r = await p;\s*if \(running\)/);
    });

    it("models/rtdetr-v2-r18vd/wild/index.html serializes scanStill vs webcam via camInFlight/busy and checks imgSeq", () => {
      const html = readFileSync("models/rtdetr-v2-r18vd/wild/index.html", "utf8");
      assert.match(html, /if \(fromWebcam && !running\) return r;/);
      assert.match(html, /if \(!fromWebcam && seq !== imgSeq\) return r;/);
      assert.match(html, /if \(!engine\.ready \|\| !currentURL \|\| busy\) return;/);
      assert.match(html, /if \(camInFlight\) await camInFlight\.catch\(\(\) => \{\}\);/);
      assert.match(html, /\$\("startCam"\)\.disabled = true;/);
      assert.match(html, /\$\("startCam"\)\.disabled = !engine\.ready \|\| !navigator\.mediaDevices\?\.getUserMedia;/);
    });

    for (const p of [
      "models/yolo11-detection/wild/index.html",
      "models/yolov10-detection/wild/index.html",
    ]) {
      it(`${p} tracks camInFlight around webcam detect, awaits it in detectStill, and guards start() against busy`, () => {
        const html = readFileSync(p, "utf8");
        assert.match(html, /if \(!ready \|\| busy\) return;/);
        assert.match(html, /p = engine\.detect\(bmp\);\s*camInFlight = p;\s*const r = await p;\s*if \(!running\) return;/);
        assert.match(html, /if \(camInFlight\) await camInFlight\.catch\(\(\) => \{\}\);\s*if \(seq !== imgSeq\) return;/);
        assert.match(html, /\$\("start"\)\.disabled = true;/);
        assert.match(html, /\$\("start"\)\.disabled = !ready;/);
      });
    }

    it("models/interactive-segmenter/multi-model/index.html keeps uploadFile locked across Stage 2 MobileViT classification", () => {
      const html = readFileSync("models/interactive-segmenter/multi-model/index.html", "utf8");
      assert.match(html, /const classifyEl = mount\.querySelector\("#classification"\);/);
      assert.match(html, /\/is classifying\/i\.test\(classifyEl\?\.textContent \|\| ""\)/);
      assert.match(html, /if \(classifyEl\) busyObserver\.observe\(classifyEl/);
    });

    it("models/lfm2-5-vl-450m/basics/index.html decodes into a detached Image and checks imgSeq/busy BEFORE mutating #labCanvas", () => {
      const html = readFileSync("models/lfm2-5-vl-450m/basics/index.html", "utf8");
      assert.doesNotMatch(html, /drawImageSourceToCanvas\(canvas,\s*objUrl\)/);
      assert.match(
        html,
        /const img = await decodeImageUrl\(objUrl\);\s*if \(seq !== imgSeq \|\| busy \|\| uploadFile\.disabled\) return;\s*paintDecodedToCanvas\(img\);/,
      );
      assert.match(html, /im\.onerror = \(\) => rej\(new Error\("decode failed"\)\);/);
    });

    for (const p of [
      "models/gfpgan-face-restoration/basics/index.html",
      "models/gfpgan-face-restoration/wild/index.html",
    ]) {
      it(`${p} checks imgSeq/busy right after await cropFace(...) before mutating state.face`, () => {
        const html = readFileSync(p, "utf8");
        assert.match(html, /const cropped = await cropFace\(bmp\);\s*if \(seq !== imgSeq \|\| busy \|\| uploadFile\.disabled\) return;/);
        assert.match(html, /const cropped = await cropFace\(bmp, FACE_BOX\[a\.id\]\);\s*if \(seq !== imgSeq \|\| busy \|\| uploadFile\.disabled\) return;/);
      });
    }
  });
});
