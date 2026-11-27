import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  BODY_NAMES,
  buildPuppetSvg,
  computeAspectCropRect,
  computeBiomechanicsReport,
  expandPersonBox,
  FEET_NAMES,
  filterPersonDetections,
  formatReportCsv,
  HAND_LOCAL_NAMES,
  IN_H,
  IN_W,
  jointAngleDeg,
  KEYPOINT_GROUPS,
  keypointGroup,
  keypointName,
  projectKeypointsToScene,
  TOTAL_KEYPOINTS,
} from "../models/dwpose-wholebody/pose-core.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

function makeSyntheticPose() {
  const kpts = Array.from({ length: TOTAL_KEYPOINTS }, (_, i) => ({
    x: 144 + (i % 7) * 2,
    y: 40 + Math.floor(i / 7) * 10,
    c: 0.9,
  }));
  // Upright anatomical body joints in 288×384 space:
  kpts[0] = { x: 144, y: 40, c: 0.95 }; // nose
  kpts[1] = { x: 150, y: 36, c: 0.95 }; // left_eye
  kpts[2] = { x: 138, y: 36, c: 0.95 }; // right_eye
  kpts[3] = { x: 156, y: 38, c: 0.95 }; // left_ear
  kpts[4] = { x: 132, y: 38, c: 0.95 }; // right_ear
  // Level shoulders at y=90:
  kpts[5] = { x: 184, y: 90, c: 0.95 }; // left_shoulder
  kpts[6] = { x: 104, y: 90, c: 0.95 }; // right_shoulder
  // Left elbow bent exactly 90 deg (shoulder above, wrist to right):
  kpts[7] = { x: 184, y: 150, c: 0.95 }; // left_elbow
  kpts[9] = { x: 244, y: 150, c: 0.95 }; // left_wrist
  // Right elbow straight 180 deg:
  kpts[8] = { x: 104, y: 150, c: 0.95 }; // right_elbow
  kpts[10] = { x: 104, y: 210, c: 0.95 }; // right_wrist
  // Level hips at y=200:
  kpts[11] = { x: 174, y: 200, c: 0.95 }; // left_hip
  kpts[12] = { x: 114, y: 200, c: 0.95 }; // right_hip
  // Left knee straight 180 deg:
  kpts[13] = { x: 174, y: 280, c: 0.95 }; // left_knee
  kpts[15] = { x: 174, y: 355, c: 0.95 }; // left_ankle
  // Right knee bent 90 deg:
  kpts[14] = { x: 114, y: 280, c: 0.95 }; // right_knee
  kpts[16] = { x: 64, y: 280, c: 0.95 }; // right_ankle
  return kpts;
}

test("KEYPOINT_GROUPS and anatomy names partition all 133 keypoints cleanly", () => {
  const ordered = [
    KEYPOINT_GROUPS.body,
    KEYPOINT_GROUPS.feet,
    KEYPOINT_GROUPS.face,
    KEYPOINT_GROUPS.leftHand,
    KEYPOINT_GROUPS.rightHand,
  ];
  let cursor = 0;
  for (const g of ordered) {
    assert.equal(g.start, cursor, `${g.id} starts at ${cursor}`);
    assert.equal(g.end - g.start + 1, g.count, `${g.id} count matches span`);
    cursor = g.end + 1;
  }
  assert.equal(cursor, TOTAL_KEYPOINTS);
  assert.equal(TOTAL_KEYPOINTS, 133);

  assert.equal(BODY_NAMES.length, 17);
  assert.equal(BODY_NAMES[0], "nose");
  assert.equal(BODY_NAMES[5], "left_shoulder");
  assert.equal(BODY_NAMES[16], "right_ankle");
  assert.equal(FEET_NAMES.length, 6);
  assert.equal(HAND_LOCAL_NAMES.length, 21);

  assert.equal(keypointGroup(0), "body");
  assert.equal(keypointGroup(16), "body");
  assert.equal(keypointGroup(17), "feet");
  assert.equal(keypointGroup(22), "feet");
  assert.equal(keypointGroup(23), "face");
  assert.equal(keypointGroup(90), "face");
  assert.equal(keypointGroup(91), "leftHand");
  assert.equal(keypointGroup(111), "leftHand");
  assert.equal(keypointGroup(112), "rightHand");
  assert.equal(keypointGroup(132), "rightHand");
  assert.equal(keypointGroup(133), null);
  assert.equal(keypointGroup(-1), null);

  assert.equal(keypointName(0), "nose");
  assert.equal(keypointName(17), "left_big_toe");
  assert.equal(keypointName(23), "face_1");
  assert.equal(keypointName(90), "face_68");
  assert.equal(keypointName(91), "left_wrist");
  assert.equal(keypointName(132), "right_pinky_tip");
});

test("jointAngleDeg computes exact 0..180 angles and enforces confidence & non-degeneracy", () => {
  const rightAngle = jointAngleDeg(
    { x: 0, y: 10, c: 0.9 },
    { x: 0, y: 0, c: 0.9 },
    { x: 10, y: 0, c: 0.9 },
    0.35,
  );
  assert.ok(Math.abs(rightAngle - 90) < 1e-6);

  const straight = jointAngleDeg(
    { x: -5, y: 0, c: 0.8 },
    { x: 0, y: 0, c: 0.8 },
    { x: 5, y: 0, c: 0.8 },
    0.35,
  );
  assert.ok(Math.abs(straight - 180) < 1e-6);

  const folded = jointAngleDeg(
    { x: 4, y: 0, c: 0.8 },
    { x: 0, y: 0, c: 0.8 },
    { x: 9, y: 0, c: 0.8 },
    0.35,
  );
  assert.ok(Math.abs(folded - 0) < 1e-6);

  const deg45 = jointAngleDeg(
    { x: 1, y: 0, c: 0.8 },
    { x: 0, y: 0, c: 0.8 },
    { x: 1, y: 1, c: 0.8 },
    0.35,
  );
  assert.ok(Math.abs(deg45 - 45) < 1e-6);

  // Below threshold -> null
  assert.equal(
    jointAngleDeg(
      { x: 0, y: 10, c: 0.2 },
      { x: 0, y: 0, c: 0.9 },
      { x: 10, y: 0, c: 0.9 },
      0.35,
    ),
    null,
  );

  // Zero-length vector -> null
  assert.equal(
    jointAngleDeg({ x: 5, y: 5, c: 0.9 }, { x: 5, y: 5, c: 0.9 }, { x: 10, y: 5, c: 0.9 }, 0.35),
    null,
  );
  assert.equal(jointAngleDeg(null, { x: 0, y: 0, c: 1 }, { x: 1, y: 1, c: 1 }, 0.35), null);
});

test("computeBiomechanicsReport and formatReportCsv produce accurate angles and group counts", () => {
  const kpts = makeSyntheticPose();
  // Drop 5 face points below threshold to verify group filtering:
  for (let i = 23; i < 28; i++) kpts[i].c = 0.1;

  const report = computeBiomechanicsReport(kpts, 0.35);
  assert.ok(Math.abs(report.leftElbowDeg - 90) < 1e-6);
  assert.ok(Math.abs(report.rightElbowDeg - 180) < 1e-6);
  assert.ok(Math.abs(report.leftKneeDeg - 180) < 1e-6);
  assert.ok(Math.abs(report.rightKneeDeg - 90) < 1e-6);
  assert.ok(Math.abs(report.elbowSymmetryDiffDeg - 90) < 1e-6);
  assert.ok(Math.abs(report.kneeSymmetryDiffDeg - 90) < 1e-6);
  assert.ok(Math.abs(report.shoulderTiltDeg - 0) < 1e-6);
  assert.ok(Math.abs(report.hipTiltDeg - 0) < 1e-6);
  assert.ok(Math.abs(report.torsoLeanDeg - 0) < 1e-6);

  assert.equal(report.groups.body.visible, 17);
  assert.equal(report.groups.feet.visible, 6);
  assert.equal(report.groups.face.visible, 63);
  assert.equal(report.groups.leftHand.visible, 21);
  assert.equal(report.groups.rightHand.visible, 21);
  assert.equal(report.totalVisible, 128);

  // Tilt shoulders by 45 degrees and lean torso right:
  kpts[5] = { x: 200, y: 150, c: 0.95 };
  kpts[6] = { x: 140, y: 90, c: 0.95 };
  const tilted = computeBiomechanicsReport(kpts, 0.35);
  assert.ok(Math.abs(tilted.shoulderTiltDeg - 45) < 1e-6);
  assert.ok(tilted.torsoLeanDeg > 10, "expected positive rightward torso lean");

  const csv = formatReportCsv(report);
  const lines = csv.trim().split("\n");
  assert.equal(lines[0], "metric,value,unit,notes");
  assert.match(csv, /left_elbow_flexion,90\.0,deg/);
  assert.match(csv, /right_knee_flexion,90\.0,deg/);
  assert.match(csv, /visible_face,63,keypoints/);
});

test("buildPuppetSvg renders clean, XSS-safe vector puppets across all 3 styles", () => {
  const kpts = makeSyntheticPose();
  for (const style of ["editorial", "neon", "marionette"]) {
    const svg = buildPuppetSvg(kpts, {
      width: 360,
      height: 480,
      threshold: 0.35,
      style,
      title: `Test <script>alert(1)</script> ${style}`,
    });
    assert.match(svg, /^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg" viewBox="0 0 360 480"/);
    assert.match(svg, /<\/svg>$/);
    assert.match(svg, new RegExp(`data-style="${style}"`));
    assert.match(svg, /data-visible-kpts="133"/);
    assert.match(svg, /data-layer="body"/);
    assert.match(svg, /data-layer="feet"/);
    assert.match(svg, /data-layer="face"/);
    assert.match(svg, /data-layer="left-hand"/);
    assert.match(svg, /data-layer="right-hand"/);
    assert.doesNotMatch(svg, /<script>/, "must escape title text");
    if (style === "neon") assert.match(svg, /id="neon-glow"/);
    if (style === "marionette") assert.match(svg, /data-layer="marionette-rig"/);
  }

  // Normalize mode handles tiny off-center pose cleanly:
  const tiny = kpts.map((p) => ({ x: p.x * 0.1 + 10, y: p.y * 0.1 + 10, c: p.c }));
  const normSvg = buildPuppetSvg(tiny, { width: 300, height: 400, normalize: true, style: "editorial" });
  assert.match(normSvg, /^<svg /);
  assert.match(normSvg, /<\/svg>$/);

  // Empty pose still emits valid SVG:
  const emptySvg = buildPuppetSvg([], { width: 288, height: 384 });
  assert.match(emptySvg, /data-visible-kpts="0"/);
});

test("filterPersonDetections, expandPersonBox, and projectKeypointsToScene handle Stage 1 -> Stage 2 handoff", () => {
  const detections = [
    { label: "car", classId: 2, score: 0.95, box: { xmin: 10, ymin: 10, xmax: 200, ymax: 200 } },
    { label: "person", classId: 0, score: 0.62, box: { xmin: 300, ymin: 150, xmax: 500, ymax: 750 } },
    { label: "person", classId: 0, score: 0.91, box: { xmin: 880, ymin: 180, xmax: 1080, ymax: 820 } },
    { label: "person", classId: 0, score: 0.21, box: { xmin: 50, ymin: 100, xmax: 100, ymax: 300 } },
    { label: "person", classId: 0, score: 0.78, box: { xmin: 560, ymin: 190, xmax: 710, ymax: 790 } },
    { label: "person", classId: 0, score: 0.88, box: { xmin: 10, ymin: 10, xmax: 10, ymax: 50 } }, // zero width
  ];
  const kept = filterPersonDetections(detections, { minScore: 0.3, maxPeople: 2 });
  assert.equal(kept.length, 2);
  assert.equal(kept[0].score, 0.91);
  assert.equal(kept[1].score, 0.78);

  const expanded = expandPersonBox({ xmin: 10, ymin: 20, xmax: 110, ymax: 220 }, 1280, 855, 0.2);
  assert.equal(expanded.x, 0); // 10 - 20 clamped to 0
  assert.equal(expanded.y, 0); // 20 - 40 clamped to 0
  assert.equal(expanded.w, 130); // 130 - 0
  assert.equal(expanded.h, 260); // 260 - 0
  assert.deepEqual(expanded.box, [0, 0, 130, 260]);

  // Round-trip projection check: center of crop (IN_W/2, IN_H/2) maps back to exact box center!
  const cropBox = [300, 150, 200, 600];
  const aspectRect = computeAspectCropRect(cropBox, IN_W, IN_H);
  assert.ok(Math.abs(aspectRect.w / aspectRect.h - IN_W / IN_H) < 1e-6);
  const projected = projectKeypointsToScene([{ x: IN_W / 2, y: IN_H / 2, c: 0.9 }], cropBox, IN_W, IN_H);
  assert.ok(Math.abs(projected[0].x - 400) < 1e-6);
  assert.ok(Math.abs(projected[0].y - 450) < 1e-6);
  assert.equal(projected[0].c, 0.9);
});

test("all 5 DWPose routes satisfy design tokens, loader, ladder-nav, provenance, and ORT pin invariants", () => {
  const routes = [
    { rel: "models/dwpose-wholebody/index.html", rung: null },
    { rel: "models/dwpose-wholebody/basics/index.html", rung: "basics" },
    { rel: "models/dwpose-wholebody/practical/index.html", rung: "practical" },
    { rel: "models/dwpose-wholebody/wild/index.html", rung: "wild" },
    { rel: "models/dwpose-wholebody/multi-model/index.html", rung: "multi-model" },
  ];

  for (const { rel, rung } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/, `${rel} uses shared styles.css`);
    assert.match(html, /createModelLoader/, `${rel} uses createModelLoader`);
    assert.match(html, /class="ladder-nav"/, `${rel} includes ladder-nav`);
    assert.match(html, /\/web-ai-showcase\/public\/image-credit\.js/, `${rel} includes image-credit.js`);

    // Zero raw hex colors in CSS <style> blocks
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens, never raw hex`,
      );
    }

    if (rung) {
      assert.match(
        html,
        new RegExp(`href="https://webai\\.show/models/dwpose-wholebody/${rung}/"`),
        `${rel} has canonical URL`,
      );
      assert.match(html, /pagehide/, `${rel} disposes worker on pagehide`);
      assert.match(html, /class="status err"/, `${rel} exposes visible .status.err`);
      assert.match(html, /min-block-size:\s*44px/, `${rel} enforces >=44px interactive targets`);
    }
  }

  // Basics includes Show the code panels, synced swatches, and touch pointerdown inspection
  const basicsHtml = fs.readFileSync(path.join(ROOT, "models/dwpose-wholebody/basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  assert.match(basicsHtml, /class="show-code"/);
  assert.match(basicsHtml, /data-lines="1-128"/);
  assert.match(basicsHtml, /addEventListener\("pointerdown"/);
  assert.match(basicsHtml, /SWATCH_MAP/);

  // Practical enforces >=44px summary tap target and previews both CSV & JSON
  const practicalHtml = fs.readFileSync(path.join(ROOT, "models/dwpose-wholebody/practical/index.html"), "utf8");
  assert.match(practicalHtml, /\.dw-export-preview\s*>\s*summary[\s\S]*?min-block-size:\s*44px/);
  assert.match(practicalHtml, /id="preview-csv"/);
  assert.match(practicalHtml, /id="preview-json"/);

  // Multi-model chains YOLOv10n + DWPose and resets in-flight lock on dispose
  const multiHtml = fs.readFileSync(path.join(ROOT, "models/dwpose-wholebody/multi-model/index.html"), "utf8");
  assert.match(multiHtml, /onnx-community\/yolov10n/);
  assert.match(multiHtml, /yzd-v\/DWPose/);
  assert.match(multiHtml, /YoloEngine/);
  assert.match(multiHtml, /PoseEngine/);
  assert.equal((multiHtml.match(/runSeq\+\+;\s*running = false;\s*syncRunButton\(\);/g) || []).length, 2);

  // All 4 new rungs guard catch blocks against superseded runs
  for (const rel of [
    "models/dwpose-wholebody/basics/index.html",
    "models/dwpose-wholebody/practical/index.html",
    "models/dwpose-wholebody/wild/index.html",
    "models/dwpose-wholebody/multi-model/index.html",
  ]) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /catch\s*\(err\)\s*\{\s*if\s*\(mySeq\s*!==\s*runSeq\)\s*return;/, `${rel} guards catch against stale runs`);
  }

  // Worker keeps ORT 1.21.0 pin unchanged
  const workerJs = fs.readFileSync(path.join(ROOT, "models/dwpose-wholebody/worker.js"), "utf8");
  assert.match(workerJs, /onnxruntime-web@1\.21\.0/);

  // Zero bundled raster images under models/dwpose-wholebody/
  const walk = (dir) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else assert.doesNotMatch(ent.name, /\.(png|jpe?g|webp|avif|gif)$/i, `no new raster images: ${full}`);
    }
  };
  walk(path.join(ROOT, "models/dwpose-wholebody"));
});
