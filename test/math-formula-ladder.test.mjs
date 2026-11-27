import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  PLOT_PRESETS,
  SAMPLE_EQUATIONS,
  STUDY_SHEET_REGIONS,
  buildExplainPrompt,
  buildNoteExport,
  cleanLatexBody,
  evaluateLatexDetailed,
  extractPlottableRHS,
  parseLatexMetadata,
  safeEvalLatexExpression,
  sampleCurvePoints,
} from "../models/math-formula-ocr/math-core.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

function assertClose(actual, expected, eps = 1e-6, msg = "") {
  assert.ok(
    Number.isFinite(actual) && Math.abs(actual - expected) <= eps,
    `${msg ? msg + ": " : ""}expected ${expected}, got ${actual}`,
  );
}

test("cleanLatexBody strips paired LaTeX math delimiters cleanly", () => {
  assert.equal(cleanLatexBody("$$x^{2}+y^{2}=z^{2}$$"), "x^{2}+y^{2}=z^{2}");
  assert.equal(cleanLatexBody("\\[ \\frac{a+b}{c} \\]"), "\\frac{a+b}{c}");
  assert.equal(cleanLatexBody("$y = \\sin(x)$"), "y = \\sin(x)");
  assert.equal(cleanLatexBody("\\(2x + 1\\)"), "2x + 1");
  assert.equal(cleanLatexBody("  a^2 + b^2 = c^2  "), "a^2 + b^2 = c^2");
});

test("parseLatexMetadata extracts badges, variables, counts, and plottability", () => {
  const quad = parseLatexMetadata("$$x = \\frac{-b \\pm \\sqrt{b^{2} - 4ac}}{2a}$$");
  assert.equal(quad.body, "x = \\frac{-b \\pm \\sqrt{b^{2} - 4ac}}{2a}");
  const quadIds = quad.badges.map((b) => b.id);
  assert.ok(quadIds.includes("fraction"), "detects fraction");
  assert.ok(quadIds.includes("root"), "detects root");
  assert.ok(quadIds.includes("power"), "detects power");
  assert.ok(quad.variables.includes("x") && quad.variables.includes("a") && quad.variables.includes("b") && quad.variables.includes("c"));
  assert.equal(quad.isPlottable, false, "multi-variable formula with ± is not y = f(x)");

  const integral = parseLatexMetadata("\\int_{0}^{1} x^{2} \\, dx = \\frac{1}{3}");
  const intIds = integral.badges.map((b) => b.id);
  assert.ok(intIds.includes("integral"));
  assert.ok(intIds.includes("fraction"));
  assert.ok(intIds.includes("power"));
  assert.ok(intIds.includes("subscript"));
  assert.equal(integral.isPlottable, false);

  const gauss = parseLatexMetadata("\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}");
  assert.ok(gauss.badges.some((b) => b.id === "summation"));
  assert.ok(gauss.badges.some((b) => b.id === "fraction"));

  const trigGreek = parseLatexMetadata("y = \\sin(\\pi x) + \\alpha");
  assert.ok(trigGreek.badges.some((b) => b.id === "greek"));
  assert.ok(trigGreek.greek.includes("pi") && trigGreek.greek.includes("alpha"));
  assert.ok(trigGreek.badges.some((b) => b.id === "function"));

  const plottable = parseLatexMetadata("$$y = \\frac{x^{2}}{4} - 1$$");
  assert.equal(plottable.isPlottable, true);
});

test("buildNoteExport compiles Markdown ($$...$$) and LaTeX (\\begin{equation}) cleanly", () => {
  const items = [
    { title: "Pythagoras", latex: "$$a^2 + b^2 = c^2$$" },
    { title: "Definite Integral", latex: "\\int_{0}^{1} x^2 dx = \\frac{1}{3}", note: "Area under parabola" },
    { title: "Empty ignored", latex: "   " },
  ];

  const md = buildNoteExport(items, "md");
  assert.match(md, /^# Recognised Equation Notes/);
  assert.match(md, /## 1\. Pythagoras/);
  assert.match(md, /\$\$\na\^2 \+ b\^2 = c\^2\n\$\$/);
  assert.match(md, /## 2\. Definite Integral/);
  assert.match(md, /Area under parabola/);
  assert.doesNotMatch(md, /Empty ignored/);

  const tex = buildNoteExport(items, "tex");
  assert.match(tex, /\\documentclass\{article\}/);
  assert.match(tex, /\\begin\{equation\}\n  a\^2 \+ b\^2 = c\^2\n\\end\{equation\}/);
  assert.match(tex, /\\begin\{equation\}\n  \\int_\{0\}\^\{1\} x\^2 dx = \\frac\{1\}\{3\}\n\\end\{equation\}/);
  assert.match(tex, /\\end\{document\}$/);

  assert.match(buildNoteExport([], "md"), /No equations recognised yet/);
  assert.match(buildNoteExport([], "tex"), /% No equations added yet/);
});

test("safeEvalLatexExpression evaluates arithmetic, algebra, LaTeX macros, and implicit multiplication", () => {
  // Arithmetic & operator precedence
  assertClose(safeEvalLatexExpression("2 + 3 * 4", 0), 14);
  assertClose(safeEvalLatexExpression("(2 + 3) * 4", 0), 20);
  assertClose(safeEvalLatexExpression("-x^2", 3), -9, 1e-6, "unary minus binds lower than ^");
  assertClose(safeEvalLatexExpression("(-x)^2", 3), 9);
  assertClose(safeEvalLatexExpression("2^{3^{2}}", 0), 512, 1e-6, "right-associative ^");
  assertClose(safeEvalLatexExpression("2^{-3}", 0), 0.125);

  // Implicit multiplication & polynomials
  assertClose(safeEvalLatexExpression("2x", 4), 8);
  assertClose(safeEvalLatexExpression("x^2 - 3x + 2", 5), 12);
  assertClose(safeEvalLatexExpression("3(x + 1)", 2), 9);
  assertClose(safeEvalLatexExpression("(x - 1)(x + 1)", 4), 15);
  assertClose(safeEvalLatexExpression("2\\pi x", 0.5), Math.PI);

  // Equation RHS extraction & Texify formatting noise
  assertClose(safeEvalLatexExpression("$$y = x^{2} - 2$$", 3), 7);
  assertClose(safeEvalLatexExpression("f(x) = \\frac{x^{2}}{4} - 1", 4), 3);
  assertClose(safeEvalLatexExpression("{\\frac{x^{2}}{4}}-1.", 4), 3);
  assertClose(safeEvalLatexExpression("y = \\dfrac{1}{1 + x^{2}}", 1), 0.5);
  assertClose(safeEvalLatexExpression("\\frac12 x + 1", 6), 4);
  assertClose(safeEvalLatexExpression("\\frac{\\frac{1}{2}}{x}", 0.25), 2);

  // Roots, trig, log, exp, abs, constants
  assertClose(safeEvalLatexExpression("y = \\sqrt{x + 4}", 5), 3);
  assertClose(safeEvalLatexExpression("\\sqrt[3]{-8}", 0), -2);
  assertClose(safeEvalLatexExpression("y = \\sin(x)", Math.PI / 2), 1);
  assertClose(safeEvalLatexExpression("y = \\cos(x) + 0.5x", 0), 1);
  assertClose(safeEvalLatexExpression("\\sin^{2}(x) + \\cos^{2}(x)", 1.23), 1);
  assertClose(safeEvalLatexExpression("\\sin x", Math.PI / 2), 1);
  assertClose(safeEvalLatexExpression("\\ln(e)", 0), 1);
  assertClose(safeEvalLatexExpression("\\exp(0)", 0), 1);
  assertClose(safeEvalLatexExpression("e^{-x^2}", 0), 1);
  assertClose(safeEvalLatexExpression("\\left| x - 3 \\right|", 1), 2);
  assertClose(safeEvalLatexExpression("\\tan(x)", Math.PI / 4), 1);
});

test("safeEvalLatexExpression fails closed (NaN, no throw) on domain errors, unknown variables, and attacks", () => {
  assert.ok(Number.isNaN(safeEvalLatexExpression("1 / x", 0)), "division by zero -> NaN");
  assert.ok(Number.isNaN(safeEvalLatexExpression("\\sqrt{x}", -4)), "negative sqrt -> NaN");
  assert.ok(Number.isNaN(safeEvalLatexExpression("\\ln(x)", -1)), "negative ln -> NaN");
  assert.ok(Number.isNaN(safeEvalLatexExpression("a^2 + b^2 = c^2", 2)), "non-y=f(x) identity -> NaN");
  assert.ok(Number.isNaN(safeEvalLatexExpression("y = ax + b", 2)), "unknown free vars -> NaN");
  assert.ok(Number.isNaN(safeEvalLatexExpression("", 0)), "empty -> NaN");
  assert.ok(Number.isNaN(safeEvalLatexExpression("((x + 1)", 2)), "unbalanced parens -> NaN");
  assert.ok(Number.isNaN(safeEvalLatexExpression("process.exit(1)", 0)), "code injection -> NaN");
  assert.ok(Number.isNaN(safeEvalLatexExpression("constructor.constructor('return 1')()", 0)), "prototype escape -> NaN");
  assert.ok(Number.isNaN(safeEvalLatexExpression("(".repeat(100) + "x" + ")".repeat(100), 1)), "excess nesting -> NaN");

  const detailed = evaluateLatexDetailed("y = ax + b", 2);
  assert.equal(detailed.ok, false);
  assert.match(detailed.error, /free variable/i);
  assert.equal(extractPlottableRHS("a^2 + b^2 = c^2"), "");
});

test("math-core.mjs contains zero eval() and zero Function() calls", () => {
  const raw = fs.readFileSync(path.join(ROOT, "models/math-formula-ocr/math-core.mjs"), "utf8");
  const codeOnly = raw
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/\/\/[^\n]*/g, "");
  assert.doesNotMatch(codeOnly, /\beval\s*\(/, "must not call eval()");
  assert.doesNotMatch(codeOnly, /\bnew\s+Function\b/, "must not use new Function");
  assert.doesNotMatch(codeOnly, /\bFunction\s*\(/, "must not call Function()");
});

test("sampleCurvePoints returns finite [x, y] segments and splits domain gaps & asymptotes", () => {
  // Continuous parabola -> single segment with steps + 1 points
  const parabola = sampleCurvePoints("y = x^2 - 2", -4, 4, 80);
  assert.equal(parabola.length, 1);
  assert.equal(parabola[0].length, 81);
  for (const [x, y] of parabola[0]) {
    assert.ok(Number.isFinite(x) && Number.isFinite(y));
  }

  // Domain gap: sqrt(x) on [-4, 4] has only x >= 0 points
  const rootSegs = sampleCurvePoints("y = \\sqrt{x}", -4, 4, 80);
  assert.equal(rootSegs.length, 1);
  assert.ok(rootSegs[0].every(([x, y]) => x >= -1e-9 && y >= 0));

  // Asymptote: 1/x on [-4, 4] must split into at least 2 segments across x = 0
  const invSegs = sampleCurvePoints("y = \\frac{1}{x}", -4, 4, 81);
  assert.ok(invSegs.length >= 2, `expected >= 2 segments across asymptote, got ${invSegs.length}`);

  // All built-in PLOT_PRESETS evaluate cleanly across their default ranges
  assert.ok(PLOT_PRESETS.length >= 4);
  for (const preset of PLOT_PRESETS) {
    const segs = sampleCurvePoints(preset.latex, preset.xMin, preset.xMax, 60);
    const total = segs.reduce((sum, s) => sum + s.length, 0);
    assert.ok(total >= 20, `preset ${preset.id} should yield >= 20 finite points`);
  }
});

test("buildExplainPrompt builds Stage 2 ChatML messages grounded in LaTeX metadata", () => {
  const built = buildExplainPrompt("$$x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$$", { level: "student" });
  assert.equal(built.messages.length, 2);
  assert.equal(built.messages[0].role, "system");
  assert.equal(built.messages[1].role, "user");
  assert.match(built.user, /\\frac\{-b \\pm \\sqrt\{b\^2 - 4ac\}\}\{2a\}/);
  assert.match(built.user, /Fraction/);
  assert.match(built.promptText, /System:/);
  assert.match(built.promptText, /User:/);
  assert.equal(built.metadata.counts.fractions, 1);
});

test("sample and study sheet presets reference only the 4 existing ledgered PNGs", () => {
  assert.equal(SAMPLE_EQUATIONS.length, 4);
  assert.equal(STUDY_SHEET_REGIONS.length, 4);
  const allowed = new Set([
    "sample-quadratic.png",
    "sample-pythagoras.png",
    "sample-integral.png",
    "sample-gauss.png",
  ]);
  const dirFiles = fs.readdirSync(path.join(ROOT, "models/math-formula-ocr"));
  const rasterFiles = dirFiles.filter((f) => /\.(png|jpe?g|webp|gif|avif)$/i.test(f));
  assert.deepEqual(new Set(rasterFiles), allowed, "no new bundled raster images may be added");
});

test("all 5 Math-formula OCR routes preserve design tokens, shared loader, ladder-nav, and zero raw hex", () => {
  const routes = [
    { rel: "models/math-formula-ocr/index.html", isRung: false },
    { rel: "models/math-formula-ocr/basics/index.html", isRung: true, rung: "basics" },
    { rel: "models/math-formula-ocr/practical/index.html", isRung: true, rung: "practical" },
    { rel: "models/math-formula-ocr/wild/index.html", isRung: true, rung: "wild" },
    { rel: "models/math-formula-ocr/multi-model/index.html", isRung: true, rung: "multi-model" },
  ];

  for (const { rel, isRung, rung } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/, `${rel} links shared styles.css`);
    assert.match(html, /createModelLoader/, `${rel} uses shared createModelLoader`);
    assert.match(html, /class="ladder-nav"/, `${rel} includes .ladder-nav`);
    assert.match(html, /role="status"/, `${rel} includes accessible status live region`);
    assert.match(html, /Xenova\/texify/, `${rel} references Xenova/texify`);

    // Zero raw hex colors inside <style> blocks
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens, not raw hex`,
      );
    }

    if (isRung) {
      assert.match(
        html,
        new RegExp(`<link rel="canonical" href="https://webai\\.show/models/math-formula-ocr/${rung}/" />`),
        `${rel} has exact canonical URL`,
      );
      assert.match(html, /<main>[\s\S]*<\/main>/, `${rel} wraps sections in <main> landmark`);
      assert.match(html, /\.model-loader button\s*\{\s*min-block-size:\s*44px;/, `${rel} enforces >=44px button targets`);
      assert.doesNotMatch(html, /\.innerHTML\s*=/, `${rel} avoids innerHTML assignments`);
      assert.match(html, /pagehide/, `${rel} disposes worker on pagehide`);
      assert.match(html, /dispose:/, `${rel} hooks createModelLoader dispose`);
      assert.match(html, /status err/, `${rel} surfaces errors visibly via .status.err`);
    } else {
      // Durable-demo contract: preserve all original overview IDs and ladder links
      for (const id of [
        "model-loader",
        "runStatus",
        "drop",
        "pickBtn",
        "file",
        "samples",
        "preview",
        "previewImg",
        "outwrap",
        "copyBtn",
        "latex",
        "rendered",
        "readout",
        "rBackend",
        "rMs",
        "rTok",
      ]) {
        assert.match(html, new RegExp(`id="${id}"`), `overview preserves id="${id}"`);
      }
      for (const link of ["./basics/", "./practical/", "./wild/", "./multi-model/"]) {
        assert.ok(html.includes(`href="${link}"`), `overview links ${link}`);
      }
    }
  }
});
