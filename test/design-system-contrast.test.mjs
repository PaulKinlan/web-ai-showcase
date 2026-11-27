// Browser-free design-system unit tests for public/styles.css.
// Parses light and dark :root tokens directly from public/styles.css and verifies:
//   1. Backwards-compatible CSS custom property contract (all legacy token names intact + --bg alias)
//   2. WCAG 2.1 AA contrast (>= 4.5:1) on every semantic text/surface pair in BOTH light and dark mode
//   3. WCAG 2.1 AA contrast (>= 4.5:1) on primary buttons, hover buttons, soft-tinted tag pills, and inline code
//   4. WCAG 2.1 AA non-text UI contrast (>= 3.0:1) on focus rings and strong control borders
//   5. Preserved architectural invariants (@view-transition, content-visibility, mobile overflow guards, reduced motion)

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const CSS_PATH = resolve(import.meta.dirname, "..", "public", "styles.css");
const RAW_CSS = readFileSync(CSS_PATH, "utf8");

function stripComments(css) {
  return css.replace(/\/\*[\s\S]*?\*\//g, "");
}

function parseProps(block) {
  const props = {};
  const re = /(--[a-z0-9-]+)\s*:\s*([^;]+);/gi;
  for (const m of block.matchAll(re)) {
    props[m[1].trim()] = m[2].trim();
  }
  return props;
}

function extractBalancedBlock(text, openBraceIndex) {
  let depth = 0;
  for (let i = openBraceIndex; i < text.length; i++) {
    if (text[i] === "{") depth++;
    else if (text[i] === "}") {
      depth--;
      if (depth === 0) return text.slice(openBraceIndex + 1, i);
    }
  }
  throw new Error("Unbalanced CSS braces while parsing public/styles.css");
}

function parseThemes(rawCss) {
  const css = stripComments(rawCss);

  // Extract light-mode :root block (first top-level :root outside @media).
  const mediaMatch = /@media\s*\(\s*prefers-color-scheme\s*:\s*dark\s*\)\s*\{/i.exec(css);
  assert.ok(mediaMatch, "Expected @media (prefers-color-scheme: dark) block in public/styles.css");
  const darkMediaBody = extractBalancedBlock(css, mediaMatch.index + mediaMatch[0].length - 1);

  const beforeDark = css.slice(0, mediaMatch.index);
  const lightRootMatch = /:root\s*\{/.exec(beforeDark);
  assert.ok(lightRootMatch, "Expected light-mode :root block before dark @media in public/styles.css");
  const lightRootBody = extractBalancedBlock(beforeDark, lightRootMatch.index + lightRootMatch[0].length - 1);

  const darkRootMatch = /:root\s*\{/.exec(darkMediaBody);
  assert.ok(darkRootMatch, "Expected :root block inside @media (prefers-color-scheme: dark)");
  const darkRootBody = extractBalancedBlock(darkMediaBody, darkRootMatch.index + darkRootMatch[0].length - 1);

  const light = parseProps(lightRootBody);
  const dark = { ...light, ...parseProps(darkRootBody) };
  return { light, dark };
}

function resolveToken(theme, name, seen = new Set()) {
  if (seen.has(name)) throw new Error(`Circular CSS variable reference: ${name}`);
  seen.add(name);
  const val = theme[name];
  assert.ok(val, `Missing CSS token ${name}`);
  const varMatch = /^var\(\s*(--[a-z0-9-]+)\s*\)$/i.exec(val);
  if (varMatch) return resolveToken(theme, varMatch[1], seen);
  return val;
}

function hexToRgb(hex) {
  const clean = hex.trim().replace(/^#/, "");
  if (clean.length === 3) {
    return clean.split("").map((c) => parseInt(c + c, 16));
  }
  if (clean.length === 6) {
    const n = parseInt(clean, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  throw new Error(`Unsupported hex color format: ${hex}`);
}

function relativeLuminance([r, g, b]) {
  const [rs, gs, bs] = [r, g, b].map((v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * rs + 0.7152 * gs + 0.0722 * bs;
}

function contrastRatio(rgbA, rgbB) {
  const l1 = relativeLuminance(rgbA);
  const l2 = relativeLuminance(rgbB);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}

function mixSrgb(rgbA, rgbB, weightA) {
  const weightB = 1 - weightA;
  return [
    rgbA[0] * weightA + rgbB[0] * weightB,
    rgbA[1] * weightA + rgbB[1] * weightB,
    rgbA[2] * weightA + rgbB[2] * weightB,
  ];
}

const THEMES = parseThemes(RAW_CSS);

const REQUIRED_TOKENS = [
  "--color",
  "--background",
  "--bg",
  "--bg-secondary",
  "--bg-raised",
  "--border",
  "--border-strong",
  "--muted",
  "--accent",
  "--accent-hover",
  "--accent-ink",
  "--good",
  "--bad",
  "--warn",
  "--space",
  "--radius",
  "--font-display",
  "--font-body",
  "--font-mono",
];

test("design system preserves every required CSS custom property and --bg alias", () => {
  for (const mode of ["light", "dark"]) {
    const theme = THEMES[mode];
    for (const token of REQUIRED_TOKENS) {
      assert.ok(theme[token], `${mode} theme missing required token ${token}`);
    }
    assert.equal(
      resolveToken(theme, "--bg"),
      resolveToken(theme, "--background"),
      `${mode} theme --bg must resolve to --background`,
    );
  }
});

test("WCAG AA (>= 4.5:1) contrast holds for all semantic text/surface pairs in light and dark modes", () => {
  const surfaces = ["--background", "--bg-secondary", "--bg-raised"];
  const inks = ["--color", "--muted", "--accent", "--good", "--bad", "--warn"];

  for (const mode of ["light", "dark"]) {
    const theme = THEMES[mode];
    for (const surface of surfaces) {
      const bgRgb = hexToRgb(resolveToken(theme, surface));
      for (const ink of inks) {
        const fgRgb = hexToRgb(resolveToken(theme, ink));
        const ratio = contrastRatio(fgRgb, bgRgb);
        assert.ok(
          ratio >= 4.5,
          `${mode}: ${ink} (${resolveToken(theme, ink)}) on ${surface} (${resolveToken(theme, surface)}) has contrast ${ratio.toFixed(2)}:1 (< 4.5:1 AA)`,
        );
      }
    }
  }
});

test("WCAG AA (>= 4.5:1) contrast holds for buttons, hover buttons, soft-tinted tags, and inline code", () => {
  for (const mode of ["light", "dark"]) {
    const theme = THEMES[mode];
    const accentInk = hexToRgb(resolveToken(theme, "--accent-ink"));
    const accent = hexToRgb(resolveToken(theme, "--accent"));
    const accentHover = hexToRgb(resolveToken(theme, "--accent-hover"));

    const btnRatio = contrastRatio(accentInk, accent);
    assert.ok(btnRatio >= 4.5, `${mode}: --accent-ink on --accent = ${btnRatio.toFixed(2)}:1 (< 4.5:1)`);

    const btnHoverRatio = contrastRatio(accentInk, accentHover);
    assert.ok(
      btnHoverRatio >= 4.5,
      `${mode}: --accent-ink on --accent-hover = ${btnHoverRatio.toFixed(2)}:1 (< 4.5:1)`,
    );

    // Soft-tinted pills (.tag-run, .tag-webgpu, .tag-flag: 8% semantic color mixed into --bg-raised)
    for (const token of ["--good", "--accent", "--warn"]) {
      const fg = hexToRgb(resolveToken(theme, token));
      for (const base of ["--bg-raised", "--bg-secondary"]) {
        const pillBg = mixSrgb(fg, hexToRgb(resolveToken(theme, base)), 0.08);
        const ratio = contrastRatio(fg, pillBg);
        assert.ok(
          ratio >= 4.5,
          `${mode}: ${token} on 8% tinted ${base} pill = ${ratio.toFixed(2)}:1 (< 4.5:1)`,
        );
      }
    }

    // Inline code surface: color-mix(in srgb, var(--bg-secondary) 82%, var(--border))
    const codeBg = mixSrgb(
      hexToRgb(resolveToken(theme, "--bg-secondary")),
      hexToRgb(resolveToken(theme, "--border")),
      0.82,
    );
    const codeRatio = contrastRatio(hexToRgb(resolveToken(theme, "--color")), codeBg);
    assert.ok(codeRatio >= 4.5, `${mode}: --color on inline code bg = ${codeRatio.toFixed(2)}:1 (< 4.5:1)`);

    // .lede softened ink: color-mix(in srgb, var(--color) 88%, var(--muted))
    const ledeInk = mixSrgb(
      hexToRgb(resolveToken(theme, "--color")),
      hexToRgb(resolveToken(theme, "--muted")),
      0.88,
    );
    const ledeRatio = contrastRatio(ledeInk, hexToRgb(resolveToken(theme, "--background")));
    assert.ok(ledeRatio >= 4.5, `${mode}: .lede ink on --background = ${ledeRatio.toFixed(2)}:1 (< 4.5:1)`);
  }
});

test("WCAG AA non-text UI contrast (>= 3.0:1) holds for focus rings and strong borders", () => {
  for (const mode of ["light", "dark"]) {
    const theme = THEMES[mode];
    const accent = hexToRgb(resolveToken(theme, "--accent"));
    const borderStrong = hexToRgb(resolveToken(theme, "--border-strong"));

    for (const surface of ["--background", "--bg-secondary", "--bg-raised"]) {
      const bg = hexToRgb(resolveToken(theme, surface));
      const focusRatio = contrastRatio(accent, bg);
      assert.ok(
        focusRatio >= 3.0,
        `${mode}: focus ring --accent on ${surface} = ${focusRatio.toFixed(2)}:1 (< 3.0:1)`,
      );
    }

    for (const surface of ["--background", "--bg-secondary", "--bg-raised"]) {
      const bg = hexToRgb(resolveToken(theme, surface));
      const borderRatio = contrastRatio(borderStrong, bg);
      assert.ok(
        borderRatio >= 3.0,
        `${mode}: --border-strong on ${surface} = ${borderRatio.toFixed(2)}:1 (< 3.0:1)`,
      );
    }
  }
});

test("public/styles.css avoids specificity collisions on .site-nav, .crumbs, and native inputs", () => {
  const css = stripComments(RAW_CSS);
  assert.match(css, /:where\(\.site-nav:not\(:has\(ul\)\)\)/);
  assert.match(css, /:where\(\.site-nav a:not\(\.button,\s*\.nav-link\)\)/);
  assert.match(css, /:where\(p\.crumbs,\s*nav\.crumbs\)/);
  assert.match(css, /:where\(input,\s*textarea,\s*select\)\s*\{[\s\S]*border:\s*1px solid var\(--border\);/);
  assert.match(css, /:where\(input\[type="range"\],\s*input\[type="checkbox"\],\s*input\[type="radio"\]\)/);
});

test("public/styles.css preserves critical layout, motion, and accessibility invariants", () => {
  assert.match(RAW_CSS, /@view-transition\s*\{\s*navigation:\s*auto;/);
  assert.match(RAW_CSS, /content-visibility:\s*auto;/);
  assert.match(RAW_CSS, /contain-intrinsic-size:\s*auto 200px;/);
  assert.match(RAW_CSS, /min-inline-size:\s*0;/);
  assert.match(RAW_CSS, /max-inline-size:\s*100%;/);
  assert.match(RAW_CSS, /body\s+\.grid-2\s*\{/);
  assert.match(RAW_CSS, /body\s+\[style\*="minmax\(300px"\]/);
  assert.match(RAW_CSS, /body\s+\.tr-io\s*\{/);
  assert.match(RAW_CSS, /:where\(a:any-link,\s*button,\s*input,\s*select,\s*textarea,\s*summary,\s*\[tabindex\]\):focus-visible/);
  assert.match(RAW_CSS, /@media\s*\(prefers-reduced-motion:\s*reduce\)/);
  assert.match(RAW_CSS, /\.exg\s+\.exg-item\[aria-pressed="true"\]::after/);
});
