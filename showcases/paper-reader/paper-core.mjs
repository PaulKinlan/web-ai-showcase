// Pure, browser-free academic paper synthesis, Markdown/LaTeX parser, LaTeX-to-Math-AST engine,
// Qwen3.5 prompt builder, and .md / .tex / OWASP-safe JSON exporters for
// /showcases/paper-reader/ (Signature Showcase #37: Pocket Paper & Math Reader).
//
// Zero DOM dependencies and zero raw hex literals so Node 22 unit tests verify every parser,
// AST transform, procedural preset draw pass, and export invariant deterministically.

export const GLM_OCR_SIZE_MB_Q4F16 = 658.1;
export const GLM_OCR_SIZE_MB_Q4 = 742.4;
export const QWEN35_SIZE_MB_Q4F16 = 666.1;
export const QWEN35_SIZE_MB_Q4 = 736.8;
export const WEBGPU_PACK_SIZE_MB = Number((GLM_OCR_SIZE_MB_Q4F16 + QWEN35_SIZE_MB_Q4F16).toFixed(1));
export const PP_OCRV5_SIZE_MB = 21.5;

export const PAPER_WIDTH = 960;
export const PAPER_HEIGHT = 640;
export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;
export const MAX_UPLOAD_SIDE = 1600;

export const OCR_MODES = Object.freeze([
  Object.freeze({
    id: "text",
    label: "Full Paper",
    prompt: "Text Recognition:",
    hint: "Extracts headings, paragraphs, inline math, and display equations into Markdown + LaTeX.",
  }),
  Object.freeze({
    id: "formula",
    label: "Formula Crop",
    prompt: "Formula Recognition:",
    hint: "Focuses GLM-OCR purely on a cropped equation region to emit clean display LaTeX.",
  }),
  Object.freeze({
    id: "table",
    label: "Table Crop",
    prompt: "Table Recognition:",
    hint: "Reconstructs a cropped table region into structured rows, columns, and Markdown/LaTeX.",
  }),
]);

export const TUTOR_ACTIONS = Object.freeze([
  Object.freeze({
    id: "explain",
    label: "Explain Step-by-Step",
    shortLabel: "Explain",
    hint: "Define every variable, explain intuition, and highlight edge cases.",
  }),
  Object.freeze({
    id: "js-code",
    label: "Convert to JS",
    shortLabel: "JS Code",
    hint: "Generate a clean ES module JavaScript function with edge-case guards.",
  }),
  Object.freeze({
    id: "py-code",
    label: "Convert to Python",
    shortLabel: "Python",
    hint: "Generate a typed Python 3 function using math/NumPy conventions.",
  }),
  Object.freeze({
    id: "check-units",
    label: "Check Units",
    shortLabel: "Units",
    hint: "Verify SI dimensional consistency between LHS and RHS plus domain constraints.",
  }),
]);

export const PAPER_PRESETS = Object.freeze([
  Object.freeze({
    id: "quadratic-theorem",
    label: "Quadratic & Energy",
    shortLabel: "Theorem 1",
    category: "Algebra & Relativity",
    defaultOcrMode: "text",
    defaultCrop: Object.freeze({ x: 0.14, y: 0.34, w: 0.72, h: 0.28 }),
    summary: "Journal theorem excerpt with the quadratic formula fraction and relativistic rest energy E = mc².",
  }),
  Object.freeze({
    id: "gaussian-integral",
    label: "Gaussian & Euler",
    shortLabel: "Integrals",
    category: "Analysis & Probability",
    defaultOcrMode: "text",
    defaultCrop: Object.freeze({ x: 0.12, y: 0.25, w: 0.76, h: 0.25 }),
    summary: "Seminar handout featuring the Gaussian integral, Euler's identity, and normal density formula.",
  }),
  Object.freeze({
    id: "transformer-attention",
    label: "Attention & Table",
    shortLabel: "Paper + Table",
    category: "Machine Learning",
    defaultOcrMode: "text",
    defaultCrop: Object.freeze({ x: 0.06, y: 0.50, w: 0.88, h: 0.38 }),
    summary: "ArXiv-style page with Scaled Dot-Product Attention plus a 3-layer complexity comparison table.",
  }),
  Object.freeze({
    id: "whiteboard-kinematics",
    label: "Physics Whiteboard",
    shortLabel: "Whiteboard",
    category: "Classical Mechanics",
    defaultOcrMode: "text",
    defaultCrop: Object.freeze({ x: 0.10, y: 0.28, w: 0.80, h: 0.30 }),
    summary: "Gridded physics lecture board with harmonic oscillator ω = √(k/m) and escape velocity for SI unit checks.",
  }),
]);

export function getPaperPreset(id) {
  return PAPER_PRESETS.find((p) => p.id === id) || PAPER_PRESETS[0];
}

export function getOcrMode(id) {
  return OCR_MODES.find((m) => m.id === id) || OCR_MODES[0];
}

export function getTutorAction(id) {
  return TUTOR_ACTIONS.find((a) => a.id === id) || TUTOR_ACTIONS[0];
}

export function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

// ── 1. First-Party Procedural Academic Paper & Whiteboard Canvas Presets ──────
// Rendered purely with Canvas 2D primitives and rgb(...) colors (zero external images, zero hex).

function drawJournalChrome(ctx, W, H, runningHead, folio) {
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, W, H);
  // Subtle archival top hairline and running header
  ctx.fillStyle = "rgb(248 247 243)";
  ctx.fillRect(0, 0, W, 56);
  ctx.strokeStyle = "rgb(212 208 198)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(44, 56);
  ctx.lineTo(W - 44, 56);
  ctx.stroke();

  ctx.fillStyle = "rgb(82 78 72)";
  ctx.font = "600 15px Georgia, serif";
  ctx.textAlign = "left";
  ctx.fillText(runningHead, 44, 36);
  ctx.textAlign = "right";
  ctx.fillText(folio, W - 44, 36);
  ctx.textAlign = "left";
}

function drawFraction(ctx, { cx, barY, num, den, numFont, denFont, minBarW = 110, padX = 18 }) {
  ctx.save();
  ctx.textAlign = "center";
  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = numFont || "32px Georgia, serif";
  const numW = ctx.measureText(num).width;
  ctx.font = denFont || numFont || "32px Georgia, serif";
  const denW = ctx.measureText(den).width;
  const barW = Math.max(minBarW, Math.max(numW, denW) + padX * 2);

  ctx.font = numFont || "32px Georgia, serif";
  ctx.fillText(num, cx, barY - 14);
  ctx.fillRect(cx - barW / 2, barY, barW, 2.5);
  ctx.font = denFont || numFont || "32px Georgia, serif";
  ctx.fillText(den, cx, barY + 38);
  ctx.restore();
  return barW;
}

function drawQuadraticTheoremPreset(ctx, W, H) {
  drawJournalChrome(ctx, W, H, "JOURNAL OF FOUNDATIONAL ANALYSIS · PREPRINT", "p. 14");

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 30px Georgia, serif";
  ctx.fillText("Theorem 1 (Quadratic Roots & Relativistic Energy).", 48, 114);

  ctx.font = "23px Georgia, serif";
  ctx.fillText("For any real coefficients with a ≠ 0, the roots of ax² + bx + c = 0 satisfy:", 48, 168);

  // Subtle shaded equation band (high contrast for GLM-OCR)
  ctx.fillStyle = "rgb(250 250 248)";
  ctx.fillRect(92, 206, W - 184, 146);
  ctx.strokeStyle = "rgb(220 216 206)";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(92, 206, W - 184, 146);

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "italic 40px Georgia, serif";
  ctx.fillText("x =", 245, 290);
  drawFraction(ctx, {
    cx: 492,
    barY: 277,
    num: "−b ± √(b² − 4ac)",
    den: "2a",
    numFont: "36px Georgia, serif",
    denFont: "36px Georgia, serif",
    minBarW: 310,
  });
  ctx.font = "20px Georgia, serif";
  ctx.fillStyle = "rgb(70 68 64)";
  ctx.textAlign = "right";
  ctx.fillText("(1)", W - 112, 286);
  ctx.textAlign = "left";

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "23px Georgia, serif";
  ctx.fillText("The discriminant Δ = b² − 4ac determines whether roots are real or complex.", 48, 412);
  ctx.fillText("In relativistic kinematics, total rest-mass energy satisfies the invariant:", 48, 466);

  ctx.font = "italic 36px Georgia, serif";
  ctx.textAlign = "center";
  ctx.fillText("E = mc²   (c = 2.998 × 10⁸ m/s)", W / 2, 536);
  ctx.textAlign = "left";

  ctx.fillStyle = "rgb(90 86 80)";
  ctx.font = "18px Georgia, serif";
  ctx.fillText("Remark: Evaluate Δ before taking the square root to preserve numerical stability.", 48, 594);
}

function drawGaussianIntegralPreset(ctx, W, H) {
  drawJournalChrome(ctx, W, H, "SEMINAR NOTES IN PROBABILITY & COMPLEX ANALYSIS", "Lecture 4");

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 29px Georgia, serif";
  ctx.fillText("2. The Gaussian Integral & Normal Density", 48, 110);

  ctx.font = "22px Georgia, serif";
  ctx.fillText("Evaluating the polar Jacobian gives the fundamental improper integral:", 48, 156);

  // Integral equation
  ctx.fillStyle = "rgb(250 250 248)";
  ctx.fillRect(88, 184, W - 176, 120);
  ctx.strokeStyle = "rgb(220 216 206)";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(88, 184, W - 176, 120);

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "54px Georgia, serif";
  ctx.fillText("∫", 242, 260);
  ctx.font = "19px Georgia, serif";
  ctx.fillText("∞", 272, 214);
  ctx.fillText("−∞", 268, 286);
  ctx.font = "italic 36px Georgia, serif";
  ctx.fillText("e", 316, 254);
  ctx.font = "24px Georgia, serif";
  ctx.fillText("−x²", 336, 232);
  ctx.font = "italic 36px Georgia, serif";
  ctx.fillText("dx = √π", 392, 254);
  ctx.font = "20px Georgia, serif";
  ctx.fillStyle = "rgb(70 68 64)";
  ctx.textAlign = "right";
  ctx.fillText("(2.1)", W - 108, 252);
  ctx.textAlign = "left";

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "22px Georgia, serif";
  ctx.fillText("Normalizing by σ > 0 yields the Gaussian probability density function:", 48, 356);

  ctx.font = "italic 34px Georgia, serif";
  ctx.fillText("f(x) =", 148, 446);
  drawFraction(ctx, {
    cx: 342,
    barY: 432,
    num: "1",
    den: "σ√(2π)",
    numFont: "30px Georgia, serif",
    denFont: "30px Georgia, serif",
    minBarW: 136,
  });
  ctx.font = "32px Georgia, serif";
  ctx.fillText("exp(−(x − μ)² / (2σ²))", 436, 446);

  ctx.font = "22px Georgia, serif";
  ctx.fillText("Related complex identity (Euler's formula at θ = π):   e^(iπ) + 1 = 0.", 48, 560);
}

function drawTransformerAttentionPreset(ctx, W, H) {
  drawJournalChrome(ctx, W, H, "NEURAL SEQUENCE ARCHITECTURES · SECTION 3.2", "arXiv Preprint");

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 28px Georgia, serif";
  ctx.fillText("3.2 Scaled Dot-Product Attention", 48, 106);

  ctx.font = "21px Georgia, serif";
  ctx.fillText("Given queries Q, keys K of dimension d_k, and values V, attention weights are:", 48, 146);

  // Attention formula
  ctx.font = "italic 31px Georgia, serif";
  ctx.fillText("Attention(Q, K, V) = softmax(", 84, 232);
  drawFraction(ctx, {
    cx: 562,
    barY: 220,
    num: "Q Kᵀ",
    den: "√d_k",
    numFont: "30px Georgia, serif",
    denFont: "30px Georgia, serif",
    minBarW: 112,
  });
  ctx.font = "italic 31px Georgia, serif";
  ctx.fillText(") V", 630, 232);

  // Clean Table 1 for Table Recognition + Text Recognition
  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 20px Georgia, serif";
  ctx.fillText("Table 1: Per-layer complexity and maximum path length for sequence length n.", 48, 322);

  const x0 = 48;
  const y0 = 342;
  const colW = [245, 215, 200, 204];
  const headers = ["Layer Type", "Complexity", "Seq. Ops", "Max Path"];
  const rows = [
    ["Self-Attention", "O(n² · d)", "O(1)", "O(1)"],
    ["Recurrent", "O(n · d²)", "O(n)", "O(n)"],
    ["Convolutional", "O(k · n · d²)", "O(1)", "O(log_k n)"],
  ];
  const totalW = colW.reduce((a, b) => a + b, 0);
  const hdrH = 50;
  const rowH = 54;
  const totalH = hdrH + rows.length * rowH;

  ctx.fillStyle = "rgb(242 239 232)";
  ctx.fillRect(x0, y0, totalW, hdrH);

  for (let r = 0; r < rows.length; r++) {
    const ry = y0 + hdrH + r * rowH;
    ctx.fillStyle = r % 2 === 1 ? "rgb(250 249 246)" : "rgb(255 255 255)";
    ctx.fillRect(x0, ry, totalW, rowH);
  }

  ctx.strokeStyle = "rgb(60 58 54)";
  ctx.lineWidth = 1.6;
  ctx.strokeRect(x0, y0, totalW, totalH);

  ctx.beginPath();
  ctx.moveTo(x0, y0 + hdrH);
  ctx.lineTo(x0 + totalW, y0 + hdrH);
  ctx.stroke();

  let cx = x0;
  ctx.strokeStyle = "rgb(180 175 166)";
  ctx.lineWidth = 1.2;
  for (let c = 0; c < colW.length - 1; c++) {
    cx += colW[c];
    ctx.beginPath();
    ctx.moveTo(cx, y0);
    ctx.lineTo(cx, y0 + totalH);
    ctx.stroke();
  }
  for (let r = 1; r < rows.length; r++) {
    const ry = y0 + hdrH + r * rowH;
    ctx.beginPath();
    ctx.moveTo(x0, ry);
    ctx.lineTo(x0 + totalW, ry);
    ctx.stroke();
  }

  // Draw header text
  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 20px Georgia, serif";
  let tx = x0;
  for (let c = 0; c < headers.length; c++) {
    ctx.fillText(headers[c], tx + 16, y0 + 32);
    tx += colW[c];
  }

  // Draw row text
  ctx.font = "20px Georgia, serif";
  for (let r = 0; r < rows.length; r++) {
    const ry = y0 + hdrH + r * rowH + 34;
    let rx = x0;
    for (let c = 0; c < rows[r].length; c++) {
      ctx.fillText(rows[r][c], rx + 16, ry);
      rx += colW[c];
    }
  }

  ctx.fillStyle = "rgb(82 78 72)";
  ctx.font = "17px Georgia, serif";
  ctx.fillText("Scaling by 1 / √d_k prevents softmax gradients from saturating for large d_k.", 48, 596);
}

function drawWhiteboardKinematicsPreset(ctx, W, H) {
  // Subtle physics whiteboard with faint drafting grid
  ctx.fillStyle = "rgb(252 252 250)";
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "rgb(236 238 242)";
  ctx.lineWidth = 1;
  for (let x = 40; x < W; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
    ctx.stroke();
  }
  for (let y = 40; y < H; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
    ctx.stroke();
  }
  // Whiteboard aluminum frame border
  ctx.strokeStyle = "rgb(168 172 180)";
  ctx.lineWidth = 6;
  ctx.strokeRect(3, 3, W - 6, H - 6);

  // Dark marker heading
  ctx.fillStyle = "rgb(24 46 118)";
  ctx.font = "bold 30px Georgia, serif";
  ctx.fillText("Physics 101 Whiteboard: Oscillators & Escape Velocity", 48, 76);
  ctx.fillRect(48, 90, 590, 3);

  // Equation 1: Harmonic Oscillator
  ctx.fillStyle = "rgb(20 24 32)";
  ctx.font = "bold 22px Georgia, serif";
  ctx.fillText("1) Simple Harmonic Oscillator (k in N/m, m in kg):", 48, 152);

  ctx.font = "italic 34px Georgia, serif";
  ctx.fillText("F = −kx ,      ω = √(", 98, 232);
  drawFraction(ctx, {
    cx: 452,
    barY: 220,
    num: "k",
    den: "m",
    numFont: "30px Georgia, serif",
    denFont: "30px Georgia, serif",
    minBarW: 54,
  });
  ctx.font = "italic 34px Georgia, serif";
  ctx.fillText(")   [rad/s]", 492, 232);

  // Equation 2: Escape Velocity
  ctx.fillStyle = "rgb(20 24 32)";
  ctx.font = "bold 22px Georgia, serif";
  ctx.fillText("2) Gravitational Escape Velocity (G in m³·kg⁻¹·s⁻², M in kg, R in m):", 48, 344);

  ctx.font = "italic 36px Georgia, serif";
  ctx.fillText("v_e = √(", 154, 434);
  drawFraction(ctx, {
    cx: 368,
    barY: 422,
    num: "2 G M",
    den: "R",
    numFont: "34px Georgia, serif",
    denFont: "34px Georgia, serif",
    minBarW: 120,
  });
  ctx.font = "italic 36px Georgia, serif";
  ctx.fillText(")   [m/s]", 442, 434);

  // Marker note at bottom
  ctx.fillStyle = "rgb(21 108 50)";
  ctx.font = "21px Georgia, serif";
  ctx.fillText("Check: √(m³·kg⁻¹·s⁻² · kg / m) = √(m² / s²) = m/s.", 48, 562);
}

export function renderPaperPreset(ctx, presetId, width = PAPER_WIDTH, height = PAPER_HEIGHT) {
  ctx.save();
  if (presetId === "gaussian-integral") {
    drawGaussianIntegralPreset(ctx, width, height);
  } else if (presetId === "transformer-attention") {
    drawTransformerAttentionPreset(ctx, width, height);
  } else if (presetId === "whiteboard-kinematics") {
    drawWhiteboardKinematicsPreset(ctx, width, height);
  } else {
    drawQuadraticTheoremPreset(ctx, width, height);
  }
  ctx.restore();
  return getPaperPreset(presetId);
}

// ── 2. Crop Region Geometry & Clamping ────────────────────────────────────────

export function normalizeCropRect(rect, minSpan = 0.08) {
  if (!rect) return null;
  let x = Number(rect.x);
  let y = Number(rect.y);
  let w = Number(rect.w);
  let h = Number(rect.h);
  if (![x, y, w, h].every(Number.isFinite)) return null;
  if (w < 0) {
    x += w;
    w = -w;
  }
  if (h < 0) {
    y += h;
    h = -h;
  }
  x = clamp(x, 0, 1 - minSpan);
  y = clamp(y, 0, 1 - minSpan);
  w = clamp(w, minSpan, 1 - x);
  h = clamp(h, minSpan, 1 - y);
  return {
    x: Number(x.toFixed(4)),
    y: Number(y.toFixed(4)),
    w: Number(w.toFixed(4)),
    h: Number(h.toFixed(4)),
  };
}

export function cropRectToPixels(normRect, imgW, imgH) {
  const r = normalizeCropRect(normRect);
  if (!r) return { sx: 0, sy: 0, sw: imgW, sh: imgH };
  const sx = Math.max(0, Math.floor(r.x * imgW));
  const sy = Math.max(0, Math.floor(r.y * imgH));
  const sw = Math.max(24, Math.min(imgW - sx, Math.round(r.w * imgW)));
  const sh = Math.max(24, Math.min(imgH - sy, Math.round(r.h * imgH)));
  return { sx, sy, sw, sh };
}

// ── 3. Structured Markdown + LaTeX Document Parser ────────────────────────────
// Parses real GLM-OCR output (Markdown, $$...$$, \[...\], $...$, pipe tables, or HTML <table>)
// into clickable semantic blocks so every equation and table can be sent straight to Qwen3.5.

function stripHtmlTags(s) {
  return String(s || "")
    .replace(/<br\s*\/?>/gi, " ")
    .replace(/<[^>]+>/g, "")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\s+/g, " ")
    .trim();
}

export function parseHtmlTableBlock(htmlText) {
  const rows = [];
  const trMatches = [...String(htmlText || "").matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)];
  for (const m of trMatches) {
    const cells = [...m[1].matchAll(/<(t[hd])\b[^>]*>([\s\S]*?)<\/\1>/gi)].map((c) => ({
      isHeader: c[1].toLowerCase() === "th",
      text: stripHtmlTags(c[2]),
    }));
    if (cells.length > 0) rows.push(cells);
  }
  if (rows.length === 0) return null;
  const firstIsHeader = rows[0].every((c) => c.isHeader) || rows.length > 1;
  const headers = firstIsHeader ? rows[0].map((c) => c.text) : [];
  const bodyRows = firstIsHeader ? rows.slice(1).map((r) => r.map((c) => c.text)) : rows.map((r) => r.map((c) => c.text));
  return { headers, rows: bodyRows };
}

function parsePipeRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((cell) => cell.trim());
}

function isPipeSeparator(line) {
  const cells = parsePipeRow(line);
  return cells.length >= 2 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

export function extractInlineSegments(text) {
  const src = String(text || "");
  const segments = [];
  const re = /\$([^$\n]+?)\$|\\\(([\s\S]+?)\\\)/g;
  let last = 0;
  let m;
  while ((m = re.exec(src)) !== null) {
    if (m.index > last) {
      segments.push({ type: "text", value: src.slice(last, m.index) });
    }
    const latex = (m[1] ?? m[2] ?? "").trim();
    if (latex) {
      segments.push({ type: "math", value: latex });
    }
    last = m.index + m[0].length;
  }
  if (last < src.length) {
    segments.push({ type: "text", value: src.slice(last) });
  }
  return segments;
}

export function parseOcrDocument(rawMarkdown) {
  const normalized = String(rawMarkdown || "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) {
    return { blocks: [], equations: [], tables: [], raw: "" };
  }

  const blocks = [];
  const lines = normalized.split("\n");
  let idx = 0;
  let blockSeq = 0;

  const pushBlock = (b) => {
    blockSeq += 1;
    blocks.push({ id: `blk-${blockSeq}`, ...b });
  };

  while (idx < lines.length) {
    const line = lines[idx];
    const trimmed = line.trim();
    if (!trimmed) {
      idx += 1;
      continue;
    }

    // 1. HTML <table>...</table> block (GLM-OCR Table Recognition output)
    if (/^<table\b/i.test(trimmed)) {
      const buf = [line];
      idx += 1;
      while (idx < lines.length && !/<\/table>/i.test(buf[buf.length - 1])) {
        buf.push(lines[idx]);
        idx += 1;
      }
      const rawHtml = buf.join("\n");
      const parsed = parseHtmlTableBlock(rawHtml);
      if (parsed) {
        pushBlock({
          kind: "table",
          headers: parsed.headers,
          rows: parsed.rows,
          raw: formatTableAsMarkdown(parsed.headers, parsed.rows),
        });
      } else {
        pushBlock({ kind: "paragraph", raw: stripHtmlTags(rawHtml), segments: extractInlineSegments(stripHtmlTags(rawHtml)) });
      }
      continue;
    }

    // 2. Display equation $$ ... $$ or \[ ... \]
    if (trimmed.startsWith("$$") || trimmed.startsWith("\\[")) {
      const isDollar = trimmed.startsWith("$$");
      const openTok = isDollar ? "$$" : "\\[";
      const closeTok = isDollar ? "$$" : "\\]";
      const afterOpen = trimmed.slice(openTok.length);
      if (afterOpen.includes(closeTok)) {
        const endPos = afterOpen.indexOf(closeTok);
        const latex = afterOpen.slice(0, endPos).trim();
        if (latex) {
          pushBlock({ kind: "equation", latex, raw: `$$${latex}$$`, display: true });
        }
        idx += 1;
        continue;
      }
      const buf = [afterOpen];
      idx += 1;
      while (idx < lines.length) {
        const cur = lines[idx];
        const closePos = cur.indexOf(closeTok);
        if (closePos !== -1) {
          buf.push(cur.slice(0, closePos));
          idx += 1;
          break;
        }
        buf.push(cur);
        idx += 1;
      }
      const latex = buf.join("\n").trim();
      if (latex) {
        pushBlock({ kind: "equation", latex, raw: `$$\n${latex}\n$$`, display: true });
      }
      continue;
    }

    // 3. Markdown pipe table
    if (trimmed.includes("|") && idx + 1 < lines.length && isPipeSeparator(lines[idx + 1])) {
      const headers = parsePipeRow(trimmed);
      idx += 2;
      const rows = [];
      while (idx < lines.length && lines[idx].trim().includes("|")) {
        rows.push(parsePipeRow(lines[idx]));
        idx += 1;
      }
      pushBlock({
        kind: "table",
        headers,
        rows,
        raw: formatTableAsMarkdown(headers, rows),
      });
      continue;
    }

    // 4. Markdown heading
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const text = headingMatch[2].trim();
      pushBlock({
        kind: "heading",
        level,
        raw: text,
        segments: extractInlineSegments(text),
      });
      idx += 1;
      continue;
    }

    // 5. Paragraph (collect contiguous lines until blank, heading, math, or table)
    const paraLines = [trimmed];
    idx += 1;
    while (idx < lines.length) {
      const next = lines[idx].trim();
      if (
        !next ||
        next.startsWith("$$") ||
        next.startsWith("\\[") ||
        /^<table\b/i.test(next) ||
        /^#{1,4}\s+/.test(next) ||
        (next.includes("|") && idx + 1 < lines.length && isPipeSeparator(lines[idx + 1]))
      ) {
        break;
      }
      paraLines.push(next);
      idx += 1;
    }
    const paraText = paraLines.join(" ");
    const segments = extractInlineSegments(paraText);
    const inlineEquations = segments.filter((s) => s.type === "math").map((s) => s.value);
    pushBlock({
      kind: "paragraph",
      raw: paraText,
      segments,
      inlineEquations,
    });
  }

  // Collect selectable math/table items, prioritizing display equations and tables over inline symbols.
  const displayEquations = [];
  const tableItems = [];
  const inlineEquations = [];
  const tables = [];
  let eqIdx = 0;
  let inlineIdx = 0;
  for (const blk of blocks) {
    if (blk.kind === "equation") {
      eqIdx += 1;
      displayEquations.push({
        id: blk.id,
        blockId: blk.id,
        kind: "equation",
        label: `Equation ${eqIdx}`,
        latex: blk.latex,
        raw: blk.raw,
      });
    } else if (blk.kind === "table") {
      tables.push(blk);
      tableItems.push({
        id: blk.id,
        blockId: blk.id,
        kind: "table",
        label: `Table ${tables.length} (${blk.rows.length}×${blk.headers.length})`,
        latex: blk.raw,
        raw: blk.raw,
      });
    } else if (blk.kind === "paragraph" && blk.inlineEquations?.length) {
      for (const eq of blk.inlineEquations) {
        if (eq.length >= 4 && /[=+\-*/^_]/.test(eq)) {
          inlineIdx += 1;
          inlineEquations.push({
            id: `${blk.id}-eq-${inlineIdx}`,
            blockId: blk.id,
            kind: "inline-equation",
            label: `Inline Math ${inlineIdx}`,
            latex: eq,
            raw: `$${eq}$`,
          });
        }
      }
    }
  }
  const equations = [...displayEquations, ...tableItems, ...inlineEquations];

  return { blocks, equations, tables, raw: normalized };
}

export function formatTableAsMarkdown(headers, rows) {
  const cols = Math.max(
    headers?.length || 0,
    ...(rows || []).map((r) => r.length),
  );
  if (cols === 0) return "";
  const padRow = (arr) =>
    Array.from({ length: cols }, (_, i) => String(arr?.[i] ?? "").replace(/\|/g, "\\|").trim());
  const h = padRow(headers && headers.length ? headers : Array.from({ length: cols }, (_, i) => `Col ${i + 1}`));
  const sep = Array.from({ length: cols }, () => "---");
  const lines = [`| ${h.join(" | ")} |`, `| ${sep.join(" | ")} |`];
  for (const r of rows || []) {
    lines.push(`| ${padRow(r).join(" | ")} |`);
  }
  return lines.join("\n");
}

// ── 4. Pure-JS Safe LaTeX-to-Math-AST Parser (Zero CDN KaTeX/MathJax, createElement only) ──

const GREEK_AND_SYMBOLS = Object.freeze({
  alpha: "α",
  beta: "β",
  gamma: "γ",
  delta: "δ",
  epsilon: "ε",
  varepsilon: "ε",
  zeta: "ζ",
  eta: "η",
  theta: "θ",
  vartheta: "ϑ",
  iota: "ι",
  kappa: "κ",
  lambda: "λ",
  mu: "μ",
  nu: "ν",
  xi: "ξ",
  pi: "π",
  rho: "ρ",
  sigma: "σ",
  tau: "τ",
  upsilon: "υ",
  phi: "φ",
  varphi: "φ",
  chi: "χ",
  psi: "ψ",
  omega: "ω",
  Gamma: "Γ",
  Delta: "Δ",
  Theta: "Θ",
  Lambda: "Λ",
  Xi: "Ξ",
  Pi: "Π",
  Sigma: "Σ",
  Upsilon: "Υ",
  Phi: "Φ",
  Psi: "Ψ",
  Omega: "Ω",
  pm: "±",
  mp: "∓",
  times: "×",
  cdot: "·",
  div: "÷",
  neq: "≠",
  ne: "≠",
  leq: "≤",
  le: "≤",
  geq: "≥",
  ge: "≥",
  approx: "≈",
  equiv: "≡",
  sim: "∼",
  propto: "∝",
  infty: "∞",
  partial: "∂",
  nabla: "∇",
  to: "→",
  rightarrow: "→",
  leftarrow: "←",
  Rightarrow: "⇒",
  Leftrightarrow: "⇔",
  in: "∈",
  notin: "∉",
  subset: "⊂",
  subseteq: "⊆",
  cup: "∪",
  cap: "∩",
  forall: "∀",
  exists: "∃",
  ldots: "…",
  cdots: "⋯",
  dots: "…",
  ell: "ℓ",
  hbar: "ℏ",
  top: "ᵀ",
  prime: "′",
  degree: "°",
  ",": "\u2009",
  ";": "\u2005",
  ":": "\u2005",
  "!": "",
  quad: "\u2001",
  qquad: "\u2001\u2001",
  " ": " ",
  "{": "{",
  "}": "}",
  "%": "%",
  "_": "_",
});

const BIG_OPERATORS = Object.freeze({
  int: "∫",
  iint: "∬",
  oint: "∮",
  sum: "∑",
  prod: "∏",
  lim: "lim",
  sup: "sup",
  inf: "inf",
  max: "max",
  min: "min",
});

const NAMED_FUNCTIONS = new Set([
  "sin",
  "cos",
  "tan",
  "cot",
  "sec",
  "csc",
  "arcsin",
  "arccos",
  "arctan",
  "sinh",
  "cosh",
  "tanh",
  "exp",
  "log",
  "ln",
  "lg",
  "det",
  "dim",
  "ker",
  "arg",
  "gcd",
  "softmax",
  "sigmoid",
  "ReLU",
]);

function tokenizeLatex(src) {
  const tokens = [];
  const s = String(src || "");
  let i = 0;
  while (i < s.length) {
    const ch = s[i];
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    if (ch === "\\") {
      let j = i + 1;
      if (j < s.length && /[a-zA-Z]/.test(s[j])) {
        while (j < s.length && /[a-zA-Z]/.test(s[j])) j += 1;
        tokens.push({ type: "cmd", value: s.slice(i + 1, j) });
        i = j;
      } else if (j < s.length) {
        tokens.push({ type: "cmd", value: s[j] });
        i = j + 1;
      } else {
        i += 1;
      }
      continue;
    }
    if (ch === "{" || ch === "}" || ch === "[" || ch === "]" || ch === "^" || ch === "_") {
      tokens.push({ type: ch, value: ch });
      i += 1;
      continue;
    }
    if (/[0-9]/.test(ch)) {
      let j = i + 1;
      while (j < s.length && /[0-9.]/.test(s[j])) j += 1;
      tokens.push({ type: "num", value: s.slice(i, j) });
      i = j;
      continue;
    }
    if (/[a-zA-Z]/.test(ch)) {
      tokens.push({ type: "ident", value: ch });
      i += 1;
      continue;
    }
    tokens.push({ type: "sym", value: ch });
    i += 1;
  }
  return tokens;
}

export function parseLatexToAst(latex) {
  const cleaned = String(latex || "")
    .trim()
    .replace(/^\$\$\s*|\s*\$\$$/g, "")
    .replace(/^\$\s*|\s*\$$/g, "")
    .replace(/^\\\[\s*|\s*\\\]$/g, "")
    .trim();
  const tokens = tokenizeLatex(cleaned);
  let pos = 0;

  const peek = () => tokens[pos] || null;
  const next = () => tokens[pos++] || null;

  function parseGroupOrAtom() {
    const t = peek();
    if (!t) return { type: "row", children: [] };
    if (t.type === "{") {
      next();
      const children = [];
      while (peek() && peek().type !== "}") {
        const node = parseExpressionUnit();
        if (node) children.push(node);
      }
      if (peek()?.type === "}") next();
      return children.length === 1 ? children[0] : { type: "row", children };
    }
    return parseAtom();
  }

  function parseOptionalBracketGroup() {
    if (peek()?.type !== "[") return null;
    next();
    const children = [];
    while (peek() && peek().type !== "]") {
      const node = parseExpressionUnit();
      if (node) children.push(node);
    }
    if (peek()?.type === "]") next();
    return children.length === 1 ? children[0] : { type: "row", children };
  }

  function readRawTextArg() {
    if (peek()?.type !== "{") {
      const t = next();
      return t ? t.value : "";
    }
    next();
    let depth = 1;
    const parts = [];
    while (peek() && depth > 0) {
      const t = next();
      if (t.type === "{") depth += 1;
      else if (t.type === "}") {
        depth -= 1;
        if (depth === 0) break;
      } else if (t.type === "cmd") {
        parts.push(GREEK_AND_SYMBOLS[t.value] ?? t.value);
      } else {
        parts.push(t.value);
      }
    }
    return parts.join("");
  }

  function parseAtom() {
    const t = next();
    if (!t) return null;

    if (t.type === "num") return { type: "num", value: t.value };
    if (t.type === "ident") return { type: "ident", value: t.value };
    if (t.type === "sym") {
      if (t.value === "-") return { type: "op", value: "−" };
      if ("=+<>|,".includes(t.value)) return { type: "op", value: t.value };
      if ("()".includes(t.value)) return { type: "delim", value: t.value };
      return { type: "sym", value: t.value };
    }
    if (t.type === "[" || t.type === "]") return { type: "delim", value: t.value };

    if (t.type === "cmd") {
      const cmd = t.value;
      if (cmd === "frac" || cmd === "dfrac" || cmd === "tfrac") {
        const num = parseGroupOrAtom();
        const den = parseGroupOrAtom();
        return { type: "frac", num, den };
      }
      if (cmd === "sqrt") {
        const index = parseOptionalBracketGroup();
        const body = parseGroupOrAtom();
        return { type: "sqrt", index, body };
      }
      if (cmd === "left" || cmd === "right" || cmd === "big" || cmd === "Big" || cmd === "bigl" || cmd === "bigr") {
        const d = next();
        if (!d || d.value === ".") return null;
        const val = d.type === "cmd" ? (GREEK_AND_SYMBOLS[d.value] ?? d.value) : d.value;
        return { type: "delim", value: val };
      }
      if (cmd === "text" || cmd === "mathrm" || cmd === "operatorname" || cmd === "mathbf" || cmd === "boldsymbol") {
        const val = readRawTextArg();
        return { type: cmd === "mathbf" || cmd === "boldsymbol" ? "bold" : "text", value: val };
      }
      if (cmd === "hat" || cmd === "bar" || cmd === "vec" || cmd === "tilde" || cmd === "overline") {
        const body = parseGroupOrAtom();
        return { type: "accent", accent: cmd, body };
      }
      if (BIG_OPERATORS[cmd]) {
        return { type: "bigop", value: BIG_OPERATORS[cmd], cmd };
      }
      if (NAMED_FUNCTIONS.has(cmd)) {
        return { type: "func", value: cmd };
      }
      if (cmd in GREEK_AND_SYMBOLS) {
        const mapped = GREEK_AND_SYMBOLS[cmd];
        if (!mapped) return null;
        const isGreek = /^[α-ωΑ-Ωϑℓℏ]$/.test(mapped);
        return { type: isGreek ? "ident" : "op", value: mapped };
      }
      return { type: "text", value: cmd };
    }

    if (t.type === "{") {
      const children = [];
      while (peek() && peek().type !== "}") {
        const node = parseExpressionUnit();
        if (node) children.push(node);
      }
      if (peek()?.type === "}") next();
      return children.length === 1 ? children[0] : { type: "row", children };
    }

    return null;
  }

  function parseExpressionUnit() {
    let base = parseAtom();
    if (!base) return null;

    let sub = null;
    let sup = null;
    while (peek() && (peek().type === "_" || peek().type === "^")) {
      const op = next().type;
      const arg = parseGroupOrAtom();
      if (op === "_") sub = arg;
      else sup = arg;
    }

    if (sub && sup) return { type: "subsup", base, sub, sup };
    if (sup) return { type: "sup", base, sup };
    if (sub) return { type: "sub", base, sub };
    return base;
  }

  const children = [];
  while (peek()) {
    if (peek().type === "}") {
      next();
      continue;
    }
    const unit = parseExpressionUnit();
    if (unit) children.push(unit);
  }
  return { type: "row", children };
}

export function formatMathPlainText(node) {
  if (!node) return "";
  switch (node.type) {
    case "row":
      return node.children.map(formatMathPlainText).join(" ").replace(/\s+/g, " ").trim();
    case "frac":
      return `(${formatMathPlainText(node.num)}) / (${formatMathPlainText(node.den)})`;
    case "sqrt":
      return node.index
        ? `${formatMathPlainText(node.index)}-root(${formatMathPlainText(node.body)})`
        : `√(${formatMathPlainText(node.body)})`;
    case "sup":
      return `${formatMathPlainText(node.base)}^(${formatMathPlainText(node.sup)})`;
    case "sub":
      return `${formatMathPlainText(node.base)}_${formatMathPlainText(node.sub)}`;
    case "subsup":
      return `${formatMathPlainText(node.base)}_${formatMathPlainText(node.sub)}^(${formatMathPlainText(node.sup)})`;
    case "accent":
      return `${node.accent}(${formatMathPlainText(node.body)})`;
    default:
      return String(node.value || "");
  }
}

// ── 5. Stage 2 Qwen3.5 Math Tutor Prompt Builders ─────────────────────────────

export function buildTutorPrompt(item, actionId, documentExcerpt = "") {
  const action = getTutorAction(actionId);
  const formula = String(item?.latex || item?.raw || "").trim();
  const excerpt = String(documentExcerpt || "").trim().slice(0, 600);
  const contextLine = excerpt ? `\nPaper context:\n${excerpt}\n` : "";

  if (action.id === "js-code") {
    return {
      action: action.id,
      systemPrompt:
        "You are a concise scientific JavaScript engineer. Output one clean ES module function inside a ```javascript code block with edge-case guards and a 1-line example call. Do not write verbose JSDoc.",
      userPrompt:
        `Write one concise JavaScript function implementing this formula (with edge-case guards and a 1-line example call):\n\n${formula}${contextLine}`,
    };
  }
  if (action.id === "py-code") {
    return {
      action: action.id,
      systemPrompt:
        "You are a concise scientific Python programmer. Output one clean typed Python 3 function inside a ```python code block with edge-case validation and a 1-line example call.",
      userPrompt:
        `Write one concise typed Python 3 function implementing this formula (using the math module, edge-case guards, and a 1-line example call):\n\n${formula}${contextLine}`,
    };
  }
  if (action.id === "check-units") {
    return {
      action: action.id,
      systemPrompt:
        "You are a physics and applied-mathematics dimensional analysis reviewer. Check SI base units on both sides rigorously and concisely.",
      userPrompt:
        `Perform a dimensional and SI unit consistency check on:\n\n${formula}${contextLine}\nList: (1) each symbol and its SI unit or dimensionless status, (2) LHS vs RHS dimensional reduction, and (3) any domain/singularity constraints.`,
    };
  }
  return {
    action: "explain",
    systemPrompt:
      "You are a concise mathematics tutor. Explain formulas clearly in plain English with bullet points for each symbol and key edge cases.",
    userPrompt:
      `Explain the following extracted equation or table step-by-step in 3-4 concise bullet points (symbol definitions, intuition, and edge cases):\n\n${formula}${contextLine}`,
  };
}

// ── 6. Markdown (.md), LaTeX (.tex), and OWASP-Safe JSON Exporters ────────────

export function sanitizeReportText(value) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

export function escapeLatexProse(text) {
  return String(text || "")
    .replace(/\\/g, "\\textbackslash{}")
    .replace(/([&%$#_{}])/g, "\\$1")
    .replace(/~/g, "\\textasciitilde{}")
    .replace(/\^/g, "\\textasciicircum{}");
}

export function buildMarkdownExport({ title, rawMarkdown, tutorNotes = [], engineLabel = "GLM-OCR + Qwen3.5-0.8B" }) {
  const safeTitle = String(title || "Extracted Paper").trim();
  const parts = [
    `# ${safeTitle}`,
    "",
    `> Extracted locally in-browser via **Pocket Paper & Math Reader** (${engineLabel}). Zero bytes uploaded.`,
    "",
    String(rawMarkdown || "").trim(),
  ];
  if (tutorNotes.length > 0) {
    parts.push("", "---", "", "## Local Qwen3.5-0.8B Math Tutor Notes", "");
    for (const note of tutorNotes) {
      parts.push(`### ${note.label} — ${note.actionLabel}`, "");
      parts.push("```latex", note.latex, "```", "");
      parts.push(note.answer, "");
    }
  }
  return `${parts.join("\n").trim()}\n`;
}

export function buildLatexExport({ title, parsedDoc, tutorNotes = [] }) {
  const docTitle = escapeLatexProse(title || "Extracted Academic Paper");
  const lines = [
    "\\documentclass[11pt]{article}",
    "\\usepackage[utf8]{inputenc}",
    "\\usepackage{amsmath,amssymb,booktabs}",
    `\\title{${docTitle}}`,
    "\\date{\\today}",
    "\\begin{document}",
    "\\maketitle",
    "",
  ];

  const blocks = parsedDoc?.blocks || [];
  for (const blk of blocks) {
    if (blk.kind === "heading") {
      const cmd = blk.level <= 1 ? "\\section*" : "\\subsection*";
      lines.push(`${cmd}{${escapeLatexProse(blk.raw)}}`, "");
    } else if (blk.kind === "equation") {
      lines.push("\\[", `  ${blk.latex}`, "\\]", "");
    } else if (blk.kind === "table") {
      const colCount = Math.max(1, blk.headers?.length || blk.rows?.[0]?.length || 1);
      const spec = "l".repeat(colCount);
      lines.push("\\begin{table}[h]", "\\centering", `\\begin{tabular}{${spec}}`, "\\toprule");
      if (blk.headers?.length) {
        lines.push(`${blk.headers.map(escapeLatexProse).join(" & ")} \\\\`, "\\midrule");
      }
      for (const row of blk.rows || []) {
        lines.push(`${row.map(escapeLatexProse).join(" & ")} \\\\`);
      }
      lines.push("\\bottomrule", "\\end{tabular}", "\\end{table}", "");
    } else if (blk.kind === "paragraph") {
      const rendered = (blk.segments || [])
        .map((seg) => (seg.type === "math" ? `$${seg.value}$` : escapeLatexProse(seg.value)))
        .join("");
      lines.push(rendered, "");
    }
  }

  if (tutorNotes.length > 0) {
    lines.push("\\section*{Local Qwen3.5-0.8B Notes}", "");
    for (const note of tutorNotes) {
      lines.push(
        `\\subsection*{${escapeLatexProse(note.label)} (${escapeLatexProse(note.actionLabel)})}`,
        "\\begin{verbatim}",
        String(note.answer || "").replace(/\\end\{verbatim\}/g, "\\end {verbatim}"),
        "\\end{verbatim}",
        "",
      );
    }
  }

  lines.push("\\end{document}", "");
  return lines.join("\n");
}

export function buildSessionReportJson({
  documentName,
  ocrMode,
  ocrBackend,
  parsedDoc,
  tutorNotes = [],
  diagnostics = {},
}) {
  return JSON.stringify(
    {
      schema: "webai.paper-reader-session.v1",
      generatedAt: new Date().toISOString(),
      document: {
        name: sanitizeReportText(documentName || "Untitled Paper"),
        ocrMode: sanitizeReportText(ocrMode || "text"),
        ocrBackend: sanitizeReportText(ocrBackend || "none"),
        blockCount: parsedDoc?.blocks?.length || 0,
        equationCount: parsedDoc?.equations?.length || 0,
        tableCount: parsedDoc?.tables?.length || 0,
      },
      models: {
        stage1GlmOcr: {
          hfRepo: "onnx-community/GLM-OCR-ONNX",
          runtime: "@huggingface/transformers@4.3.2 (local worker override)",
          license: "MIT",
          dtype: diagnostics.glmDtype || "q4f16",
          sizeMB: GLM_OCR_SIZE_MB_Q4F16,
          ms: diagnostics.glmMs ?? null,
          tokPerSec: diagnostics.glmTokPerSec ?? null,
          nanCount: diagnostics.glmNanCount ?? 0,
        },
        stage2Qwen35: {
          hfRepo: "onnx-community/Qwen3.5-0.8B-ONNX",
          runtime: "@huggingface/transformers@4.3.2 (local worker override)",
          license: "Apache-2.0",
          dtype: diagnostics.qwenDtype || "q4f16",
          sizeMB: QWEN35_SIZE_MB_Q4F16,
          ms: diagnostics.qwenMs ?? null,
          tokPerSec: diagnostics.qwenTokPerSec ?? null,
          nanCount: diagnostics.qwenNanCount ?? 0,
        },
        optionalCpuFallback: {
          hfRepo: "PaddlePaddle/PP-OCRv5_mobile_det_onnx",
          runtime: "onnxruntime-web@1.21.0 WASM (reused sibling worker)",
          license: "Apache-2.0",
          sizeMB: PP_OCRV5_SIZE_MB,
          ms: diagnostics.cpuOcrMs ?? null,
        },
      },
      equations: (parsedDoc?.equations || []).map((eq) => ({
        id: eq.id,
        label: sanitizeReportText(eq.label),
        kind: eq.kind,
        latex: sanitizeReportText(eq.latex),
      })),
      tutorNotes: tutorNotes.map((n) => ({
        label: sanitizeReportText(n.label),
        action: sanitizeReportText(n.action),
        answerPreview: sanitizeReportText(String(n.answer || "").slice(0, 320)),
      })),
    },
    null,
    2,
  );
}
