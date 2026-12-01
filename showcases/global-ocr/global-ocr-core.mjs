// Pure ESM core for Signature Showcase #55: Global Script & Multi-Orientation OCR Workbench
// (/showcases/global-ocr/, standalone PWA: scripts.webai.show).
//
// Zero DOM access at module top level so Node 22 unit tests can import every helper cleanly.
// Zero raw hex literals anywhere (Canvas 2D uses rgb(...) palette strings).

// ── Grounded Model Budgets (Decimal MB = bytes / 10^6, verified via HF ?blobs=true) ──

export const PP_LCNET_SIZE_MB = 6.8; // 6,788,835 B (inference.onnx 6,788,069 B + inference.yml 766 B)
export const LIGHTON_OCR_SIZE_MB_Q4F16 = 713.2; // 713,228,543 B (vision_encoder q4 + embed_tokens/decoder q4f16 + tokenizer/configs)
export const LIGHTON_OCR_SIZE_MB_Q4 = 764.5; // 764,524,352 B (pure q4 fallback when WebGPU lacks shader-f16)
export const PP_OCRV5_SIZE_MB = 21.5; // 21,508,900 B (PP-OCRv5 Mobile det + rec + 18,383-char dict)
export const WEBGPU_PACK_SIZE_MB = Number((PP_LCNET_SIZE_MB + LIGHTON_OCR_SIZE_MB_Q4F16).toFixed(1)); // 720.0 MB

export const DOC_WIDTH = 860;
export const DOC_HEIGHT = 640;
export const MAX_UPLOAD_BYTES = 18 * 1024 * 1024;
export const MAX_UPLOAD_SIDE = 2048;

export const ROTATION_ANGLES = Object.freeze([0, 90, 180, 270]);

export const DOCUMENT_PRESETS = Object.freeze([
  Object.freeze({
    id: "multilingual-sign-receipt",
    label: "Sign & Receipt",
    category: "0° · EN · FR · JP · AR",
    title: "Multilingual Transit Sign & Receipt",
    initialRotation: 0,
    scripts: Object.freeze(["Latin", "CJK", "Arabic"]),
    description:
      "Upright transit station bulletin and itemized multi-currency receipt mixing English, French, Japanese, and RTL Arabic.",
  }),
  Object.freeze({
    id: "jp-en-invoice-90",
    label: "90° JP/EN Invoice",
    category: "90° CW · 日本語 + EN",
    title: "90°-Rotated Japanese & Latin Invoice",
    initialRotation: 90,
    scripts: Object.freeze(["CJK", "Hiragana/Katakana", "Latin"]),
    description:
      "Sideways (90° CW) Tokyo logistics invoice with Kanji/Kana line items and English totals — ready for PP-LCNet auto-deskew.",
  }),
  Object.freeze({
    id: "ar-ru-abstract-180",
    label: "180° AR/RU Abstract",
    category: "180° · العربية + RU",
    title: "180°-Inverted Arabic & Cyrillic Abstract",
    initialRotation: 180,
    scripts: Object.freeze(["Arabic", "Cyrillic", "Latin"]),
    description:
      "Upside-down (180°) bilingual scientific abstract combining RTL Arabic paragraphs, Cyrillic notes, and Latin metadata.",
  }),
  Object.freeze({
    id: "math-devanagari-270",
    label: "270° Math & Hindi",
    category: "270° CW · हिन्दी + Math",
    title: "Multi-Column Math, Table & Devanagari Sheet",
    initialRotation: 270,
    scripts: Object.freeze(["Devanagari", "Latin", "Greek/Math"]),
    description:
      "Rotated (270° CW) bilingual physics sheet featuring Devanagari headers, symbolic equations, and a structured comparison table.",
  }),
]);

export function getDocumentPreset(id) {
  return DOCUMENT_PRESETS.find((p) => p.id === id) || DOCUMENT_PRESETS[0];
}

// ── Orientation & Deskew Geometry ────────────────────────────────────────────

export function normalizeRotationAngle(deg) {
  const n = Number(deg);
  if (!Number.isFinite(n)) return 0;
  const snapped = Math.round(n / 90) * 90;
  return ((snapped % 360) + 360) % 360;
}

/**
 * Given a PP-LCNet predicted clockwise rotation angle (0, 90, 180, 270),
 * return the clockwise correction angle needed to straighten the page to 0 degrees.
 */
export function computeDeskewCorrectionCW(predictedAngle) {
  const norm = normalizeRotationAngle(predictedAngle);
  return (360 - norm) % 360;
}

export function describeDeskewAction(predictedAngle) {
  const norm = normalizeRotationAngle(predictedAngle);
  if (norm === 0) return "Already upright (0°)";
  if (norm === 90) return "Rotated 90° CW → deskew -90° CCW";
  if (norm === 180) return "Inverted 180° → flip 180°";
  return "Rotated 270° CW → deskew +90° CW";
}

export function rotatedDimensions(width, height, angleCW) {
  const norm = normalizeRotationAngle(angleCW);
  if (norm === 90 || norm === 270) {
    return { width: height, height: width };
  }
  return { width, height };
}

/**
 * Compute dimensions for rotating a source bitmap onto a target canvas context.
 * Caller sets outCanvas.width / height to the returned dimensions before calling drawRotatedToContext.
 */
export function drawRotatedToContext(ctx, source, srcWidth, srcHeight, angleCW) {
  const norm = normalizeRotationAngle(angleCW);
  const { width, height } = rotatedDimensions(srcWidth, srcHeight, norm);
  ctx.save();
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, width, height);
  ctx.translate(width / 2, height / 2);
  ctx.rotate((norm * Math.PI) / 180);
  ctx.drawImage(source, -srcWidth / 2, -srcHeight / 2, srcWidth, srcHeight);
  ctx.restore();
  return { width, height, angleCW: norm };
}

// ── First-Party Procedural Multilingual Document Starters (Zero People, Zero Hex) ──

const INK_DARK = "rgb(22 21 19)";
const INK_MUTED = "rgb(82 78 72)";
const PAPER_BG = "rgb(253 252 248)";
const PANEL_TINT = "rgb(242 239 232)";
const RULE_STRONG = "rgb(48 45 40)";
const RULE_SOFT = "rgb(185 179 168)";
const ACCENT_INK = "rgb(52 44 196)";
const GOOD_INK = "rgb(21 108 50)";

function drawPaperFrame(ctx, w, h, kicker, headerTitle, headerRight) {
  ctx.save();
  ctx.fillStyle = PAPER_BG;
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = RULE_SOFT;
  ctx.lineWidth = 2;
  ctx.strokeRect(18, 18, w - 36, h - 36);

  ctx.fillStyle = ACCENT_INK;
  ctx.font = "600 14px 'SF Mono', Menlo, monospace";
  ctx.textAlign = "left";
  ctx.fillText(kicker, 42, 54);

  if (headerRight) {
    ctx.fillStyle = INK_MUTED;
    ctx.textAlign = "right";
    ctx.fillText(headerRight, w - 42, 54);
    ctx.textAlign = "left";
  }

  ctx.fillStyle = INK_DARK;
  ctx.font = "bold 28px Georgia, serif";
  ctx.fillText(headerTitle, 42, 92);

  ctx.strokeStyle = RULE_STRONG;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(42, 108);
  ctx.lineTo(w - 42, 108);
  ctx.stroke();
  ctx.restore();
}

function drawTableGrid(ctx, x, y, colWidths, rowHeights, headers, rows) {
  const totalW = colWidths.reduce((a, b) => a + b, 0);
  const totalH = rowHeights.reduce((a, b) => a + b, 0);

  ctx.save();
  ctx.fillStyle = PANEL_TINT;
  ctx.fillRect(x, y, totalW, rowHeights[0]);

  ctx.strokeStyle = RULE_STRONG;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x, y, totalW, totalH);

  let cy = y;
  for (let r = 0; r < rowHeights.length - 1; r++) {
    cy += rowHeights[r];
    ctx.beginPath();
    ctx.moveTo(x, cy);
    ctx.lineTo(x + totalW, cy);
    ctx.stroke();
  }

  let cx = x;
  for (let c = 0; c < colWidths.length - 1; c++) {
    cx += colWidths[c];
    ctx.beginPath();
    ctx.moveTo(cx, y);
    ctx.lineTo(cx, y + totalH);
    ctx.stroke();
  }

  ctx.fillStyle = INK_DARK;
  ctx.font = "bold 16px 'Avenir Next', 'Segoe UI', sans-serif";
  ctx.textAlign = "left";
  cx = x;
  for (let c = 0; c < headers.length; c++) {
    ctx.fillText(headers[c], cx + 12, y + 26);
    cx += colWidths[c];
  }

  ctx.font = "16px 'Avenir Next', 'Hiragino Sans', 'Arial', sans-serif";
  cy = y + rowHeights[0];
  for (let r = 0; r < rows.length; r++) {
    cx = x;
    for (let c = 0; c < rows[r].length; c++) {
      ctx.fillText(rows[r][c], cx + 12, cy + 25);
      cx += colWidths[c];
    }
    cy += rowHeights[r + 1] || 38;
  }
  ctx.restore();
}

export function renderDocumentPreset(ctx, presetId, width = DOC_WIDTH, height = DOC_HEIGHT) {
  const preset = getDocumentPreset(presetId);

  if (preset.id === "jp-en-invoice-90") {
    drawPaperFrame(
      ctx,
      width,
      height,
      "TOKYO LOGISTICS · INVOICE #JP-2026-884",
      "領収書 / COMMERCIAL INVOICE",
      "DATE: 2026-11-18",
    );
    ctx.save();
    ctx.fillStyle = INK_DARK;
    ctx.font = "600 20px 'Hiragino Sans', 'Yu Gothic', sans-serif";
    ctx.fillText("発行元: 東京ポート貿易株式会社 (東京都港区芝浦 3-14-2)", 42, 148);
    ctx.font = "18px 'Avenir Next', sans-serif";
    ctx.fillStyle = INK_MUTED;
    ctx.fillText("Recipient: Nordic Precision Optics AB — Gothenburg Terminal 4", 42, 180);

    drawTableGrid(
      ctx,
      42,
      206,
      [120, 340, 110, 206],
      [40, 42, 42, 42, 42],
      ["SKU", "品目 / Description", "数量 Qty", "金額 Amount"],
      [
        ["OPT-402", "広角光学レンズ (Wide Optical Lens)", "4", "¥128,000"],
        ["CAL-118", "防湿キャリブレーション板 (Target)", "2", "¥36,400"],
        ["PKG-009", "航空便緩衝梱包 (Air Freight Crate)", "1", "¥14,600"],
        ["TOTAL", "合計金額 (Subtotal + 10% 消費税)", "7 pcs", "¥196,900"],
      ],
    );

    ctx.fillStyle = PANEL_TINT;
    ctx.fillRect(42, 444, width - 84, 142);
    ctx.strokeStyle = RULE_SOFT;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(42, 444, width - 84, 142);

    ctx.fillStyle = INK_DARK;
    ctx.font = "bold 18px 'Hiragino Sans', sans-serif";
    ctx.fillText("備考 / Shipping & Customs Declaration", 58, 476);
    ctx.font = "17px 'Hiragino Sans', 'Avenir Next', sans-serif";
    ctx.fillText("・精密機器につき天地無用 (This Side Up — Fragile Optical Glass)", 58, 512);
    ctx.fillText("・税関申告コード HS 9002.11 · Origin: Tokyo, Japan (NRT -> GOT)", 58, 544);
    ctx.fillStyle = GOOD_INK;
    ctx.font = "bold 17px 'SF Mono', monospace";
    ctx.fillText("PAYMENT STATUS: SETTLED BY WIRE · REF JP884-OK", 58, 574);
    ctx.restore();
    return preset;
  }

  if (preset.id === "ar-ru-abstract-180") {
    drawPaperFrame(
      ctx,
      width,
      height,
      "BILINGUAL SYMPOSIUM ARCHIVE · DOI 10.4855/OCR.2026",
      "Multilingual Optical Archival Abstract",
      "ARABIC (RTL) · CYRILLIC",
    );
    ctx.save();
    // Arabic RTL block
    ctx.fillStyle = PANEL_TINT;
    ctx.fillRect(42, 130, width - 84, 180);
    ctx.strokeStyle = RULE_SOFT;
    ctx.strokeRect(42, 130, width - 84, 180);

    ctx.fillStyle = ACCENT_INK;
    ctx.font = "bold 16px 'Avenir Next', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("SECTION A — ARABIC SUMMARY (RTL)", 58, 158);

    ctx.fillStyle = INK_DARK;
    ctx.font = "24px 'Geeza Pro', 'Arial', sans-serif";
    ctx.textAlign = "right";
    ctx.fillText("ملخص البحث: استعادة الوثائق متعددة اللغات محلياً داخل المتصفح", width - 58, 200);
    ctx.font = "21px 'Geeza Pro', 'Arial', sans-serif";
    ctx.fillText("يعمل النظام على تصحيح اتجاه الصفحة تلقائياً بزاوية 0 أو 90 أو 180 أو 270 درجة", width - 58, 240);
    ctx.fillText("قبل استخراج النصوص العربية والجداول بدقة عالية دون إرسال أي ملفات إلى الخادم.", width - 58, 280);

    // Cyrillic block
    ctx.textAlign = "left";
    ctx.fillStyle = ACCENT_INK;
    ctx.font = "bold 16px 'Avenir Next', sans-serif";
    ctx.fillText("SECTION B — CYRILLIC TECHNICAL NOTE (LTR)", 42, 348);

    ctx.fillStyle = INK_DARK;
    ctx.font = "21px 'Avenir Next', 'Helvetica Neue', sans-serif";
    ctx.fillText("Аннотация: Локальное распознавание многоязычных документов", 42, 386);
    ctx.font = "18px 'Avenir Next', sans-serif";
    ctx.fillText("Модуль классификации ориентации определяет поворот скана за 11 мс", 42, 420);
    ctx.fillText("на процессоре WebAssembly и передаёт выровненную страницу в модель OCR.", 42, 452);

    drawTableGrid(
      ctx,
      42,
      482,
      [210, 210, 170, 186],
      [38, 38, 38],
      ["Language / Язык", "Script / الخط", "Direction", "Archive Code"],
      [
        ["Arabic / العربية", "Arabic Unicode", "RTL", "ARC-0180-AR"],
        ["Russian / Русский", "Cyrillic Unicode", "LTR", "ARC-0180-RU"],
      ],
    );
    ctx.restore();
    return preset;
  }

  if (preset.id === "math-devanagari-270") {
    drawPaperFrame(
      ctx,
      width,
      height,
      "STEM & DEVANAGARI LAB SHEET · SHEET 04",
      "भौतिकी एवं गणित पत्रक / Physics & Math Sheet",
      "DEVANAGARI · MATH",
    );
    ctx.save();
    ctx.fillStyle = INK_DARK;
    ctx.font = "600 22px 'Kohinoor Devanagari', 'Devanagari Sangam MN', sans-serif";
    ctx.fillText("अध्याय 4: ऊर्जा संरक्षण तथा द्विघात समीकरण विश्लेषण", 42, 150);
    ctx.font = "19px 'Kohinoor Devanagari', sans-serif";
    ctx.fillStyle = INK_MUTED;
    ctx.fillText("प्रयोगशाला टिप्पणियाँ: सभी गणनाएँ मानक एसआई इकाइयों (SI Units) में सत्यापित हैं।", 42, 184);

    // Two-column math box
    ctx.fillStyle = PANEL_TINT;
    ctx.fillRect(42, 208, 376, 158);
    ctx.fillRect(442, 208, 376, 158);
    ctx.strokeStyle = RULE_STRONG;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(42, 208, 376, 158);
    ctx.strokeRect(442, 208, 376, 158);

    ctx.fillStyle = ACCENT_INK;
    ctx.font = "bold 15px 'SF Mono', monospace";
    ctx.fillText("COLUMN 1 · QUADRATIC ROOTS", 58, 236);
    ctx.fillText("COLUMN 2 · GAUSSIAN INTEGRAL", 458, 236);

    ctx.fillStyle = INK_DARK;
    ctx.font = "italic 23px Georgia, serif";
    ctx.fillText("ax² + bx + c = 0   (a ≠ 0)", 58, 278);
    ctx.fillText("x = (-b ± √(b² - 4ac)) / 2a", 58, 318);
    ctx.font = "16px 'Avenir Next', sans-serif";
    ctx.fillStyle = INK_MUTED;
    ctx.fillText("Discriminant: Δ = b² - 4ac ≥ 0", 58, 348);

    ctx.fillStyle = INK_DARK;
    ctx.font = "italic 23px Georgia, serif";
    ctx.fillText("∫ exp(-x²) dx = √π", 458, 278);
    ctx.fillText("E² = (pc)² + (mc²)²", 458, 318);
    ctx.font = "16px 'Avenir Next', sans-serif";
    ctx.fillStyle = INK_MUTED;
    ctx.fillText("Relativistic dispersion relation", 458, 348);

    drawTableGrid(
      ctx,
      42,
      392,
      [216, 190, 180, 190],
      [40, 42, 42, 42],
      ["राशि / Quantity", "Symbol", "Formula", "SI Unit"],
      [
        ["गतिज ऊर्जा / Kinetic", "Ek", "0.5 * m * v^2", "Joule (J)"],
        ["संवेग / Momentum", "p", "m * v", "kg·m/s"],
        ["तरंग दैर्ध्य / Wavelength", "λ", "h / p", "meter (m)"],
      ],
    );

    ctx.fillStyle = INK_MUTED;
    ctx.font = "16px 'Kohinoor Devanagari', 'Avenir Next', sans-serif";
    ctx.fillText("सत्यापन कोड: LAB-IND-270 · स्थानीय ब्राउज़र OCR परीक्षण पृष्ठ", 42, 594);
    ctx.restore();
    return preset;
  }

  // Default: multilingual-sign-receipt (0° upright)
  drawPaperFrame(
    ctx,
    width,
    height,
    "GLOBAL TRANSIT HUB · RECEIPT & MULTILINGUAL NOTICE",
    "International Rail & Duty Receipt",
    "ORDER #INTL-4092",
  );
  ctx.save();
  ctx.fillStyle = INK_DARK;
  ctx.font = "600 19px 'Avenir Next', sans-serif";
  ctx.fillText("EN / FR: Gare Centrale — Departure 09:45 · Platform 4 (Voie 4)", 42, 146);

  ctx.font = "21px 'Hiragino Sans', 'Yu Gothic', sans-serif";
  ctx.fillText("日本語: 東京駅 国際連絡きっぷ — 新幹線 のぞみ 24号 (指定席)", 42, 188);

  ctx.font = "22px 'Geeza Pro', 'Arial', sans-serif";
  ctx.textAlign = "right";
  ctx.fillText("العربية: تذكرة قطار دولية — البوابة رقم 4 — المبلغ المدفوع مؤكد", width - 42, 232);
  ctx.textAlign = "left";

  ctx.font = "19px 'Avenir Next', sans-serif";
  ctx.fillText("Кириллица: Международный экспресс · Вагон 7 · Место 18", 42, 272);

  drawTableGrid(
    ctx,
    42,
    300,
    [130, 320, 150, 176],
    [40, 42, 42, 42, 42],
    ["Code", "Item / 品目 / Описание", "Region", "Fare"],
    [
      ["RAIL-EU", "Express Pass · Paris -> Zurich", "Europe (EUR)", "€148.50"],
      ["SHINK-24", "特急指定席 (Nozomi Seat)", "Japan (JPY)", "¥14,720"],
      ["DXB-TRF", "نقل المطار السريع (Airport Link)", "UAE (AED)", "AED 85.00"],
      ["TOTAL", "Verified Local Zero-Egress Total", "3 Currencies", "PAID"],
    ],
  );

  ctx.fillStyle = PANEL_TINT;
  ctx.fillRect(42, 534, width - 84, 54);
  ctx.strokeStyle = RULE_SOFT;
  ctx.strokeRect(42, 534, width - 84, 54);
  ctx.fillStyle = INK_DARK;
  ctx.font = "16px 'SF Mono', Menlo, monospace";
  ctx.fillText("VERIFICATION: Rotate this card 90°/180°/270° to test PP-LCNet Auto-Deskew", 58, 567);
  ctx.restore();
  return preset;
}

// ── Unicode Script & BiDi Directionality Analyzer ────────────────────────────

const SCRIPT_RULES = Object.freeze([
  Object.freeze({ id: "latin", label: "Latin", dir: "ltr", re: /\p{Script=Latin}/gu }),
  Object.freeze({ id: "han", label: "CJK / Han", dir: "ltr", re: /\p{Script=Han}/gu }),
  Object.freeze({
    id: "kana",
    label: "Hiragana / Katakana",
    dir: "ltr",
    re: /[\p{Script=Hiragana}\p{Script=Katakana}]/gu,
  }),
  Object.freeze({ id: "hangul", label: "Hangul", dir: "ltr", re: /\p{Script=Hangul}/gu }),
  Object.freeze({ id: "arabic", label: "Arabic (RTL)", dir: "rtl", re: /\p{Script=Arabic}/gu }),
  Object.freeze({ id: "hebrew", label: "Hebrew (RTL)", dir: "rtl", re: /\p{Script=Hebrew}/gu }),
  Object.freeze({ id: "cyrillic", label: "Cyrillic", dir: "ltr", re: /\p{Script=Cyrillic}/gu }),
  Object.freeze({ id: "devanagari", label: "Devanagari", dir: "ltr", re: /\p{Script=Devanagari}/gu }),
  Object.freeze({ id: "greek", label: "Greek / Math", dir: "ltr", re: /[\p{Script=Greek}∑∫√±≠≤≥∞πΔλ]/gu }),
]);

export function analyzeTextScripts(text) {
  const str = String(text || "");
  const counts = [];
  let rtlChars = 0;
  let ltrChars = 0;

  for (const rule of SCRIPT_RULES) {
    const matches = str.match(rule.re);
    const count = matches ? matches.length : 0;
    if (count > 0) {
      counts.push({ id: rule.id, label: rule.label, dir: rule.dir, count });
      if (rule.dir === "rtl") rtlChars += count;
      else ltrChars += count;
    }
  }
  counts.sort((a, b) => b.count - a.count);

  let direction = "ltr";
  if (rtlChars > 0 && ltrChars === 0) direction = "rtl";
  else if (rtlChars > 0 && rtlChars >= ltrChars * 0.45) direction = "rtl";
  else if (rtlChars > 0) direction = "bidi";

  return {
    scripts: counts,
    rtlChars,
    ltrChars,
    hasRtl: rtlChars > 0,
    direction,
    primaryScript: counts[0]?.id || "other",
    primaryLabel: counts[0]?.label || "Plain / Numeric",
  };
}

// ── Markdown, HTML-Table & Math Document Parser (Zero HTML Injection) ────────

function decodeBasicEntities(text) {
  return String(text || "")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&nbsp;/g, " ");
}

function stripTags(raw) {
  return decodeBasicEntities(String(raw || "").replace(/<[^>]+>/g, " "))
    .replace(/\s+/g, " ")
    .trim();
}

export function parseHtmlTableBlock(htmlSnippet) {
  const str = String(htmlSnippet || "");
  const trMatches = [...str.matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)];
  if (trMatches.length === 0) return null;
  const parsedRows = [];
  let hasExplicitHeader = false;
  for (const tr of trMatches) {
    const cells = [...tr[1].matchAll(/<(th|td)\b[^>]*>([\s\S]*?)<\/\1>/gi)].map((m) => ({
      isHeader: m[1].toLowerCase() === "th",
      text: stripTags(m[2]),
    }));
    if (cells.length === 0) continue;
    if (parsedRows.length === 0 && cells.some((c) => c.isHeader)) hasExplicitHeader = true;
    parsedRows.push(cells.map((c) => c.text));
  }
  if (parsedRows.length === 0) return null;
  const headers = parsedRows[0];
  const rows = parsedRows.slice(1);
  return { headers, rows, hasExplicitHeader };
}

function splitMarkdownRow(line) {
  let s = String(line || "").trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|")) s = s.slice(0, -1);
  return s.split("|").map((c) => c.trim());
}

function isMarkdownDivider(line) {
  const cells = splitMarkdownRow(line);
  return cells.length >= 2 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

export function formatTableAsMarkdown(headers, rows) {
  const cols = Math.max(headers.length, ...rows.map((r) => r.length), 1);
  const pad = (arr) => Array.from({ length: cols }, (_, i) => String(arr[i] ?? "").replace(/\|/g, "\\|"));
  const h = pad(headers);
  const lines = [
    `| ${h.join(" | ")} |`,
    `| ${h.map(() => "---").join(" | ")} |`,
  ];
  for (const r of rows) {
    lines.push(`| ${pad(r).join(" | ")} |`);
  }
  return lines.join("\n");
}

export function parseOcrDocument(rawMarkdown) {
  const source = String(rawMarkdown || "").replace(/\r\n/g, "\n").trim();
  if (!source) {
    return {
      raw: "",
      blocks: [],
      tables: [],
      scriptSummary: analyzeTextScripts(""),
    };
  }

  const blocks = [];
  const tables = [];

  // Split around <table>...</table> blocks cleanly first
  const segments = [];
  const tableRe = /<table\b[^>]*>[\s\S]*?<\/table>/gi;
  let lastIdx = 0;
  let match;
  while ((match = tableRe.exec(source)) !== null) {
    if (match.index > lastIdx) {
      segments.push({ kind: "text", content: source.slice(lastIdx, match.index) });
    }
    segments.push({ kind: "html-table", content: match[0] });
    lastIdx = match.index + match[0].length;
  }
  if (lastIdx < source.length) {
    segments.push({ kind: "text", content: source.slice(lastIdx) });
  }

  for (const seg of segments) {
    if (seg.kind === "html-table") {
      const parsed = parseHtmlTableBlock(seg.content);
      if (parsed) {
        const flatText = [parsed.headers.join(" "), ...parsed.rows.map((r) => r.join(" "))].join("\n");
        const block = {
          id: `blk-${blocks.length + 1}`,
          kind: "table",
          headers: parsed.headers,
          rows: parsed.rows,
          text: formatTableAsMarkdown(parsed.headers, parsed.rows),
          scripts: analyzeTextScripts(flatText),
        };
        blocks.push(block);
        tables.push(block);
      }
      continue;
    }

    const lines = seg.content.split("\n");
    let i = 0;
    while (i < lines.length) {
      const trimmed = lines[i].trim();
      if (!trimmed) {
        i += 1;
        continue;
      }

      // Display math block $$ ... $$
      if (trimmed.startsWith("$$")) {
        let eqText = trimmed;
        if (trimmed === "$$" || !trimmed.endsWith("$$") || trimmed.length === 2) {
          const buf = [trimmed];
          i += 1;
          while (i < lines.length) {
            buf.push(lines[i]);
            if (lines[i].trim().endsWith("$$")) break;
            i += 1;
          }
          eqText = buf.join("\n").trim();
        }
        const inner = eqText.replace(/^\$\$/, "").replace(/\$\$$/, "").trim();
        blocks.push({
          id: `blk-${blocks.length + 1}`,
          kind: "equation",
          text: inner || eqText,
          scripts: analyzeTextScripts(inner || eqText),
        });
        i += 1;
        continue;
      }

      // Markdown heading
      const headMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
      if (headMatch) {
        const text = headMatch[2].trim();
        blocks.push({
          id: `blk-${blocks.length + 1}`,
          kind: "heading",
          level: headMatch[1].length,
          text,
          scripts: analyzeTextScripts(text),
        });
        i += 1;
        continue;
      }

      // Markdown pipe table
      if (trimmed.includes("|") && i + 1 < lines.length && isMarkdownDivider(lines[i + 1])) {
        const headers = splitMarkdownRow(lines[i]);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
          rows.push(splitMarkdownRow(lines[i]));
          i += 1;
        }
        const flatText = [headers.join(" "), ...rows.map((r) => r.join(" "))].join("\n");
        const block = {
          id: `blk-${blocks.length + 1}`,
          kind: "table",
          headers,
          rows,
          text: formatTableAsMarkdown(headers, rows),
          scripts: analyzeTextScripts(flatText),
        };
        blocks.push(block);
        tables.push(block);
        continue;
      }

      // List item or paragraph (keep lines with different scripts/directions separated cleanly)
      const paraLines = [trimmed];
      const baseDir = analyzeTextScripts(trimmed).direction;
      i += 1;
      while (i < lines.length) {
        const next = lines[i].trim();
        if (
          !next ||
          /^#{1,4}\s+/.test(next) ||
          next.startsWith("$$") ||
          (next.includes("|") && i + 1 < lines.length && isMarkdownDivider(lines[i + 1]))
        ) {
          break;
        }
        const nextDir = analyzeTextScripts(next).direction;
        if (nextDir !== baseDir && (nextDir === "rtl" || baseDir === "rtl")) {
          break;
        }
        paraLines.push(next);
        i += 1;
      }
      const text = paraLines.join("\n");
      blocks.push({
        id: `blk-${blocks.length + 1}`,
        kind: "paragraph",
        text,
        scripts: analyzeTextScripts(text),
      });
    }
  }

  return {
    raw: source,
    blocks,
    tables,
    scriptSummary: analyzeTextScripts(source),
  };
}

// ── OWASP Formula-Injection Neutralization & Exports (.md / .txt / .json) ────

export function sanitizeReportText(value) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, "")
    .replace(/\r?\n/g, " ")
    .trim();
  if (/^[=+\-@\t]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

export function buildMarkdownExport({
  title,
  rawMarkdown,
  orientation = null,
  engineLabel = "Global Script OCR Workbench",
  scriptSummary = null,
}) {
  const lines = [
    `# ${String(title || "Global Script OCR Document").trim()}`,
    "",
    `> Extracted locally in-browser via ${engineLabel} (zero bytes uploaded).`,
  ];
  if (orientation) {
    lines.push(
      `> Orientation: detected ${orientation.predictedAngle}° (${(orientation.confidence * 100).toFixed(1)}%), deskew applied ${orientation.correctionCW}° CW.`,
    );
  }
  if (scriptSummary?.scripts?.length) {
    const names = scriptSummary.scripts.map((s) => `${s.label} (${s.count})`).join(", ");
    lines.push(`> Detected Unicode scripts: ${names}.`);
  }
  lines.push("", String(rawMarkdown || "").trim(), "");
  return lines.join("\n");
}

export function buildPlainTextExport({ title, parsedDoc }) {
  const doc = parsedDoc || { blocks: [] };
  const parts = [String(title || "Global Script OCR Document").trim(), "=".repeat(40), ""];
  for (const blk of doc.blocks || []) {
    if (blk.kind === "table") {
      parts.push((blk.headers || []).join("\t"));
      for (const row of blk.rows || []) parts.push(row.join("\t"));
      parts.push("");
    } else {
      parts.push(String(blk.text || ""));
      parts.push("");
    }
  }
  return parts.join("\n").trim() + "\n";
}

export function buildSessionReportJson({
  documentName,
  physicalRotationCW = 0,
  deskewAppliedCW = 0,
  orientationResult = null,
  ocrBackend = "none",
  parsedDoc = null,
  diagnostics = {},
}) {
  const doc = parsedDoc || { blocks: [], tables: [], scriptSummary: analyzeTextScripts("") };
  const report = {
    schema: "webai.global-ocr-session.v1",
    generatedAt: new Date().toISOString(),
    privacy: "100% client-side execution — zero bytes uploaded",
    document: {
      name: sanitizeReportText(documentName || "Untitled Document"),
      physicalRotationCW: normalizeRotationAngle(physicalRotationCW),
      deskewAppliedCW: normalizeRotationAngle(deskewAppliedCW),
      ocrBackend: sanitizeReportText(ocrBackend),
    },
    orientation: orientationResult
      ? {
          predictedAngle: normalizeRotationAngle(orientationResult.predictedAngle),
          correctionCW: normalizeRotationAngle(orientationResult.correctionCW),
          confidence: Number(orientationResult.confidence ?? 0),
          ms: Number(orientationResult.ms ?? 0),
          nanCount: Number(orientationResult.nanCount ?? 0),
          scores: (orientationResult.scores || []).map((s) => ({
            angle: normalizeRotationAngle(s.angle),
            probability: Number(s.probability ?? 0),
          })),
        }
      : null,
    scripts: {
      direction: doc.scriptSummary?.direction || "ltr",
      hasRtl: Boolean(doc.scriptSummary?.hasRtl),
      detected: (doc.scriptSummary?.scripts || []).map((s) => ({
        id: s.id,
        label: sanitizeReportText(s.label),
        dir: s.dir,
        count: Number(s.count || 0),
      })),
    },
    extraction: {
      blockCount: (doc.blocks || []).length,
      tableCount: (doc.tables || []).length,
      blocks: (doc.blocks || []).map((b) => ({
        id: b.id,
        kind: b.kind,
        direction: b.scripts?.direction || "ltr",
        primaryScript: b.scripts?.primaryScript || "other",
        text: sanitizeReportText(b.text),
      })),
    },
    models: {
      stage1Orientation: {
        hfRepo: "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx",
        license: "Apache-2.0",
        runtime: "onnxruntime-web@1.21.0 (CPU WASM)",
        sizeMB: PP_LCNET_SIZE_MB,
      },
      stage2GlobalOcr: {
        hfRepo: "onnx-community/LightOnOCR-2-1B-ONNX",
        license: "Apache-2.0",
        runtime: "@huggingface/transformers@4.3.2 (WebGPU)",
        sizeMBQ4f16: LIGHTON_OCR_SIZE_MB_Q4F16,
        sizeMBQ4: LIGHTON_OCR_SIZE_MB_Q4,
      },
      optionalCpuFallback: {
        hfRepo: "PaddlePaddle/PP-OCRv5_mobile_det_onnx",
        license: "Apache-2.0",
        runtime: "onnxruntime-web@1.21.0 (CPU WASM)",
        sizeMB: PP_OCRV5_SIZE_MB,
      },
    },
    diagnostics: {
      orientationMs: diagnostics.oriMs ?? null,
      lightOnMs: diagnostics.lightOnMs ?? null,
      lightOnTtftMs: diagnostics.lightOnTtftMs ?? null,
      lightOnTokPerSec: diagnostics.lightOnTokPerSec ?? null,
      cpuFallbackMs: diagnostics.cpuOcrMs ?? null,
      nanCount: Number(diagnostics.nanCount ?? 0),
    },
  };
  return JSON.stringify(report, null, 2);
}
