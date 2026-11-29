// Media Input UX Shard (vision-inputs-batch4) — the FINAL 40 vision ladder routes.
// Static (browser-free) contract: every route ships an accessible full-hit-box
// <input type="file" accept="image/*"> (which also auto-boots lib/media-input-enhance.js
// Drop / Paste / Take Photo), decode-error surfacing, busy/imgSeq stale guards, webcam
// serialization, URL.revokeObjectURL cleanup and valid Show-the-code bounds.
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { resolve, dirname } from "node:path";

const ROUTES = [
  "models/mobilenetv3-small-100-lamb-in1k/practical/index.html",
  "models/dinov2-image-features/multi-model/index.html",
  "models/siglip-zero-shot/wild/index.html",
  "models/siglip2-zero-shot/wild/index.html",
  "models/yolos-detection/wild/index.html",
  "models/face-landmarker/practical/index.html",
  "models/face-landmarker/wild/index.html",
  "models/face-landmarker/multi-model/index.html",
  "models/hand-landmarker/practical/index.html",
  "models/hand-landmarker/wild/index.html",
  "models/hand-landmarker/multi-model/index.html",
  "models/pose-landmarker/practical/index.html",
  "models/pose-landmarker/wild/index.html",
  "models/pose-landmarker/multi-model/index.html",
  "models/gesture-recognizer/practical/index.html",
  "models/gesture-recognizer/wild/index.html",
  "models/gesture-recognizer/multi-model/index.html",
  "models/image-segmenter/basics/index.html",
  "models/image-segmenter/wild/index.html",
  "models/face-detector/wild/index.html",
  "models/face-detector/multi-model/index.html",
  "models/mobilenet-classification/practical/index.html",
  "models/document-type-classification/wild/index.html",
  "models/mobilevit-small/practical/index.html",
  "models/mobilenetv4-conv-small-e2400-r224-in1k/practical/index.html",
  "models/mobileclip-zero-shot/wild/index.html",
  "models/facial-expression/practical/index.html",
  "models/facial-expression/wild/index.html",
  "models/age-estimation/practical/index.html",
  "models/age-estimation/wild/index.html",
  "models/face-embedding/basics/index.html",
  "models/person-reid/index.html",
  "models/face-image-quality/index.html",
  "models/dwpose-wholebody/index.html",
  "models/quickdraw-sketch-recognition/index.html",
  "models/quickdraw-sketch-recognition/basics/index.html",
  "models/quickdraw-sketch-recognition/practical/index.html",
  "models/quickdraw-sketch-recognition/wild/index.html",
  "models/quickdraw-sketch-recognition/multi-model/index.html",
  "models/dinov3-vits16/multi-model/index.html",
];

const UPLOAD_CSS_RE = /\.upload-row\s*\{[\s\S]*?\.upload-btn input\[type="file"\]:disabled\s*\{[^}]*\}/;
const HANDLER_RE = /async function handleFile\([\s\S]*?document\.addEventListener\("paste"[\s\S]*?\}\);/;

function extractInlineModuleScripts(html) {
  const scripts = [];
  const re = /<script\s+type="module"\s*>([\s\S]*?)<\/script>/g;
  let m;
  while ((m = re.exec(html)) !== null) scripts.push(m[1]);
  return scripts;
}

describe("Media Input UX Shard (vision-inputs-batch4)", () => {
  it("covers exactly the final 40 vision ladder routes", () => {
    assert.equal(ROUTES.length, 40);
    assert.equal(new Set(ROUTES).size, 40, "routes must be unique");
    for (const p of ROUTES) assert.ok(existsSync(p), `Missing route: ${p}`);
  });

  for (const path of ROUTES) {
    describe(path, () => {
      const html = readFileSync(path, "utf8");
      const usesWebcam = /getUserMedia|new Webcam\(/.test(html);
      const isQuickdraw = path.startsWith("models/quickdraw-sketch-recognition/");

      it("has an accessible, full-hitbox <input type='file' accept='image/*'> inside a >=44px label", () => {
        assert.match(html, /<label\s+class="upload-btn"\s+id="uploadDrop"\s+for="uploadFile">/, "Missing label.upload-btn#uploadDrop for=uploadFile");
        const inputMatch = html.match(/<input\s+[^>]*id="uploadFile"[^>]*>/);
        assert.ok(inputMatch, "Missing #uploadFile input");
        const tag = inputMatch[0];
        assert.match(tag, /type="file"/);
        assert.match(tag, /accept="image\/\*"/);
        assert.doesNotMatch(tag, /\bhidden\b/, "File input must not use hidden attribute");
        assert.doesNotMatch(tag, /\bsr-only\b/, "File input must not use 1px sr-only");
        assert.doesNotMatch(tag, /data-no-media-enhance/, "Upload must stay enhanceable (Drop/Paste/Take Photo)");

        const css = html.match(UPLOAD_CSS_RE);
        assert.ok(css, "Missing upload CSS block");
        assert.match(css[0], /\.upload-btn\s*\{[\s\S]*?min-block-size:\s*48px;/);
        assert.match(css[0], /\.upload-btn\s*\{[\s\S]*?min-inline-size:\s*48px;/);
        assert.match(css[0], /\.upload-btn\s*\{[\s\S]*?position:\s*relative;/);
        assert.match(css[0], /\.upload-btn input\[type="file"\]\s*\{[\s\S]*?inset:\s*0;/);
        assert.match(css[0], /\.upload-btn input\[type="file"\]\s*\{[\s\S]*?opacity:\s*0;/);
        assert.doesNotMatch(css[0], /display:\s*none/);
        assert.match(css[0], /\.upload-btn:focus-within/);
        assert.match(css[0], /\.upload-btn:has\(input:focus-visible\)/);
        assert.match(css[0], /\.upload-btn:has\(input:disabled\)/);
      });

      it("uses design tokens only (zero raw hex, zero --ok/--err) in upload CSS", () => {
        const css = html.match(UPLOAD_CSS_RE);
        assert.ok(css, "Missing upload CSS block");
        assert.doesNotMatch(css[0], /#[0-9a-fA-F]{3,8}\b/);
        assert.doesNotMatch(css[0], /var\(--(?:ok|err)\b/);
        assert.doesNotMatch(html, /var\(--(?:ok|err)\)/, "Page must not reference undefined --ok/--err tokens");
      });

      it("wires change, drop, paste, imgSeq/busy guards, revokeObjectURL, input reset, disabled sync and .err surfacing", () => {
        assert.match(html, /URL\.createObjectURL\(/);
        assert.match(html, /URL\.revokeObjectURL\(/);
        assert.match(html, /finally\s*\{[^}]*URL\.revokeObjectURL\(/, "revokeObjectURL must run in a finally block");
        assert.match(html, /uploadFile\.addEventListener\("change"/);
        assert.match(html, /uploadFile\.value\s*=\s*""/);
        assert.match(html, /uploadDrop\.addEventListener\("drop"/);
        assert.match(html, /document\.addEventListener\("paste"/);
        assert.match(html, /uploadFile\.disabled\s*=\s*(?:true|busy\b)/, "Missing busy → uploadFile.disabled sync");
        assert.match(html, /if \(seq !== imgSeq \|\| busy \|\| uploadFile\.disabled\) return;/, "Missing post-decode stale/busy guard");
        assert.match(html, /Could not read image:/);
        assert.match(html, /classList\.add\("err"\)|className\s*=\s*"status err"|,\s*"err"\)/, "Missing .status.err error styling");
        const handler = html.match(HANDLER_RE);
        assert.ok(handler, "Missing handleFile … paste block");
        assert.match(handler[0], /file\.type\s*&&\s*!file\.type\.startsWith\("image\/"\)/, "Non-image files must be rejected visibly");
      });

      it("introduces zero .innerHTML inside upload handlers (no filename sinks)", () => {
        const handler = html.match(HANDLER_RE);
        assert.ok(handler, "Missing handleFile … paste block");
        assert.doesNotMatch(handler[0], /\.innerHTML\b/);
        assert.doesNotMatch(handler[0], /insertAdjacentHTML/);
      });

      it("preserves createModelLoader", () => {
        assert.match(html, /createModelLoader\(/);
      });

      if (usesWebcam) {
        it("serializes upload vs webcam: stops the camera on upload and awaits any in-flight frame", () => {
          assert.match(html, /camInFlight/, "Missing camInFlight tracking");
          assert.doesNotMatch(html, /finally\s*\{\s*camInFlight\s*=\s*null;?\s*\}/, "camInFlight must only be cleared if it is still this frame's promise");
          assert.match(html, /if \(camInFlight\) await camInFlight\.catch\(\(\) => \{\}\);/, "Upload must await the in-flight webcam frame");
          const handler = html.match(HANDLER_RE);
          assert.match(handler[0], /\bstop\w*\(\)/, "handleFile must stop an active webcam");
        });
      }

      if (isQuickdraw) {
        it("paints an uploaded sketch/photo onto the drawing canvas", () => {
          assert.match(html, /function paintUploadToSketch\(/);
          assert.match(html, /paintUploadToSketch\([^)]*\)[\s\S]*?drawImage\(|function paintUploadToSketch\([\s\S]*?drawImage\(/);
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
            : resolve(dirname(path), src);
          assert.ok(existsSync(target), `Show-code target missing: ${src}`);
          const lineCount = readFileSync(target, "utf8").split("\n").length;
          assert.ok(start >= 1 && end >= start && end <= lineCount, `Show-code bounds ${start}-${end} out of range (1..${lineCount}) for ${src}`);
        }
      });

      it("has syntactically valid inline ES module script(s)", () => {
        const scripts = extractInlineModuleScripts(html);
        assert.ok(scripts.length >= 1, "Expected at least one inline module script");
        for (const code of scripts) {
          execFileSync(process.execPath, ["--input-type=module", "--check"], { input: code, stdio: ["pipe", "pipe", "pipe"] });
        }
      });
    });
  }

  // Regressions from independent review 1521937d (concurrency / stale-state findings).
  describe("review 1521937d regressions", () => {
    const read = (p) => readFileSync(p, "utf8");

    for (const p of [
      "models/mobilenetv3-small-100-lamb-in1k/practical/index.html",
      "models/mobilenetv4-conv-small-e2400-r224-in1k/practical/index.html",
      "models/mobilevit-small/practical/index.html",
      "models/mobilenet-classification/practical/index.html",
    ]) {
      it(`${p}: start() is single-flight, sequence-guarded after every await, and #start stays locked while the last frame drains`, () => {
        const html = read(p);
        assert.match(html, /if \(busy \|\| starting \|\| running\) return;\s*starting = true;\s*const seq = \+\+imgSeq;/);
        assert.match(html, /getUserMedia\([^)]*\);\s*if \(superseded\(\)\) \{ for \(const t of s\.getTracks\(\)\) t\.stop\(\); return; \}/);
        assert.match(html, /await video\.play\(\);\s*if \(superseded\(\)\) \{ stop\(\); return; \}/);
        assert.match(html, /await sampleImg\.decode\(\)\.catch\(\(\) => \{\}\);\s*if \(superseded\(\)\) return;/);
        assert.match(html, /\$\("start"\)\.disabled = true;[^\n]*\n\s*try \{ if \(camInFlight\) await camInFlight\.catch\(\(\) => \{\}\); \}/);
      });
    }

    it("mobileclip-zero-shot/wild guards startCamera across awaits and drains the in-flight frame in startSamples()", () => {
      const html = read("models/mobileclip-zero-shot/wild/index.html");
      assert.match(html, /if \(!ready \|\| busy \|\| starting \|\| running\) return;\s*starting = true;\s*const seq = \+\+imgSeq;/);
      assert.match(html, /if \(superseded\(\)\) \{ for \(const t of s\.getTracks\(\)\) t\.stop\(\); return; \}/);
      assert.match(html, /async function startSamples\(\)[\s\S]*?const seq = \+\+imgSeq;\s*stop\(false\);\s*if \(camInFlight\) await camInFlight\.catch\(\(\) => \{\}\);\s*if \(seq !== imgSeq \|\| busy \|\| running\) return;/);
      assert.match(html, /if \(camInFlight === job\) camInFlight = null;/);
    });

    it("siglip-zero-shot/wild guards camStart across awaits and runVibe() drains the in-flight webcam frame", () => {
      const html = read("models/siglip-zero-shot/wild/index.html");
      assert.match(html, /if \(busy \|\| starting \|\| stream\) return;\s*starting = true;\s*const seq = \+\+imgSeq;/);
      assert.match(html, /await video\.play\(\);\s*if \(superseded\(\)\) \{ stopCam\(\); return; \}/);
      assert.match(html, /\+\+imgSeq;[\s\S]{0,200}?try \{\s*if \(camInFlight\) await camInFlight\.catch\(\(\) => \{\}\);/);
      assert.match(html, /if \(camInFlight === job\) camInFlight = null;/);
    });

    it("siglip2-zero-shot/wild pickSample drops a stale/busy decode", () => {
      assert.match(read("models/siglip2-zero-shot/wild/index.html"), /fileToDataURL\(new File\(\[blob\], "s", \{ type: blob\.type \}\)\);\s*if \(seq !== imgSeq \|\| busy\) return;/);
    });

    it("yolos-detection/wild sets busy BEFORE draining the webcam frame and guards startCam across awaits", () => {
      const html = read("models/yolos-detection/wild/index.html");
      assert.match(html, /async function scanStillNow[\s\S]*?busy = true;[\s\S]*?const seq = \+\+imgSeq;\s*try \{\s*if \(running\) stopCam\(\);\s*if \(camInFlight\) await camInFlight\.catch\(\(\) => \{\}\);\s*if \(seq !== imgSeq\) return;/);
      assert.match(html, /if \(!\(await ensureModel\(\)\) \|\| busy \|\| starting \|\| running\) return;/);
      assert.match(html, /await cam\.play\(\);\s*if \(superseded\(\)\) \{ stopCam\(\); return; \}/);
      assert.match(html, /stillImg = document\.createElement\("canvas"\)/, "uploaded still must not reference a revoked blob: image");
    });

    it("document-type-classification/wild keeps the upload in a canvas (no revoked blob: image)", () => {
      const html = read("models/document-type-classification/wild/index.html");
      assert.match(html, /imgs\.upload = copy;/);
      assert.match(html, /const drawable = \(im\) => im instanceof HTMLCanvasElement \|\|/);
    });

    it("dinov3-vits16/multi-model previews uploads as data: URLs and guards applyPair with anyBusy()", () => {
      const html = read("models/dinov3-vits16/multi-model/index.html");
      assert.match(html, /if \(mySeq !== imgSeq \|\| anyBusy\(\)\) return;/);
      assert.match(html, /\.src = snap\.toDataURL\("image\/png"\);/);
      assert.doesNotMatch(html, /(?<!\bim)\.src\s*=\s*objUrl\b/, "only the detached decode Image may see the soon-revoked blob: URL");
    });

    it("quickdraw basics classifies a pre-ready upload on onReady instead of replaying the ladder over it", () => {
      const html = read("models/quickdraw-sketch-recognition/basics/index.html");
      assert.match(html, /if \(uploadedImg\) \{[\s\S]{0,400}?\} else[\s\S]{0,200}?runPresetReplay\("ladder"\)/);
    });

    it("quickdraw wild/multi-model hold the upload locked across auto-draw and batch runs", () => {
      assert.match(read("models/quickdraw-sketch-recognition/wild/index.html"), /uploadFile\.disabled = busy \|\| autoDrawing;/);
      assert.match(read("models/quickdraw-sketch-recognition/multi-model/index.html"), /uploadFile\.disabled = batchRunning;/);
    });

    const MEDIAPIPE = [
      ...["face-landmarker", "hand-landmarker", "pose-landmarker", "gesture-recognizer"].flatMap((f) =>
        ["practical", "wild", "multi-model"].map((l) => `models/${f}/${l}/index.html`)),
      "models/face-detector/wild/index.html",
      "models/face-detector/multi-model/index.html",
    ];
    for (const p of MEDIAPIPE) {
      it(`${p}: startCam() is single-flight + sequence-guarded, and the webcam frame is identity-cleared`, () => {
        const html = read(p);
        assert.match(html, /async function startCam\(\) \{\s*if \(busy \|\| starting\) return; starting = true; const seq = \+\+imgSeq;/);
        assert.match(html, /if \(camInFlight === (\w+)\) camInFlight = null;/);
      });
    }
    for (const p of ["models/gesture-recognizer/wild/index.html", "models/gesture-recognizer/multi-model/index.html"]) {
      it(`${p}: the webcam loop drops a frame that resolves after the camera stopped`, () => {
        assert.match(read(p), /= await p; if \(!camOn\) return;/);
      });
    }
    it("face-landmarker/multi-model ignores superseded/aborted webcam frames instead of surfacing them as errors", () => {
      assert.match(read("models/face-landmarker/multi-model/index.html"), /if \(e\.name !== "AbortError" && e\.name !== "SupersededError"\) setStatus\("Webcam error: "/);
    });

    for (const p of [
      "models/facial-expression/practical/index.html",
      "models/facial-expression/wild/index.html",
      "models/age-estimation/practical/index.html",
      "models/age-estimation/wild/index.html",
    ]) {
      it(`${p}: camBtn start is single-flight and sequence-guarded (Webcam helper)`, () => {
        const html = read(p);
        assert.match(html, /new Webcam\(/);
        assert.match(html, /if \(busy \|\| starting\) return;[\s\S]{0,120}?starting = true; const seq = \+\+imgSeq;/);
      });
    }
    for (const p of ["models/facial-expression/wild/index.html", "models/age-estimation/wild/index.html"]) {
      it(`${p}: a pre-ready upload is read on onReady unless a newer action superseded it`, () => {
        assert.match(read(p), /onReady: \(\) => \{ ready = true; const p = pendingStill; pendingStill = null; if \(p && p\.seq === imgSeq && !busy && !running && !starting\) readStill\(p\.seq, p\.dataUrl\); \}/);
      });
    }
    it("age-estimation/practical runs suggest() on onReady for a still-current pre-ready upload", () => {
      assert.match(read("models/age-estimation/practical/index.html"), /const p = pendingSuggest; pendingSuggest = 0; if \(p && p === imgSeq && currentImageURL && !busy\) suggest\(\);/);
    });
    it("face-embedding/basics keeps the slot select >=44px and drops stale/busy sample + preset loads", () => {
      const html = read("models/face-embedding/basics/index.html");
      assert.match(html, /\.upload-row select \{ min-block-size: 44px; \}/);
      assert.match(html, /async function pickSample\(side, el\) \{ if \(busy\) return; \+\+imgSeq;/);
    });
    it("person-reid ignores selection while busy and never lets a stale comparison overwrite a newer one", () => {
      const html = read("models/person-reid/index.html");
      assert.match(html, /if \(!ready \|\| busy\) return;/);
      assert.match(html, /const rs = \+\+refreshSeq;/);
      assert.match(html, /if \(rs !== refreshSeq\) return;/);
    });
  });
});
