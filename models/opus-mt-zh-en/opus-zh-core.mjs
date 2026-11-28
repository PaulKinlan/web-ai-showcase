// Pure, zero-DOM core logic for Helsinki-NLP/opus-mt-zh-en (Xenova/opus-mt-zh-en, CC-BY-4.0):
//   - Canonical model metadata (encoder 52.90 MB + decoder_merged 60.21 MB = 113.11 MB q8 WASM)
//   - Chinese sentence segmentation & safe chunking under MarianMT's 512-token ceiling
//   - CJK / Latin / Traditional-vs-Simplified script analytics & translation throughput metrics
//   - Deterministic word-level diffing for Greedy vs Beam Search and Idiom/Paragraph stress labs
//   - Verbatim-timestamp .SRT subtitle parser & formatter (English-only and Bilingual ZH+EN)
//   - RFC 4180 CSV parser & OWASP formula-injection-safe CSV / JSON exporters
//   - Curated presets for all 5 routes (Overview, Basics, Practical, Wild, Multi-Model)

export const UPSTREAM_REPO = "Helsinki-NLP/opus-mt-zh-en";
export const MODEL_REPO = "Xenova/opus-mt-zh-en";
export const LICENSE_NAME = "CC-BY-4.0";
export const LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/";
export const MODEL_TASK = "translation";
export const MODEL_DTYPE = "q8";
export const MODEL_RUNTIME = "transformers.js";
export const ENCODER_FILE = "onnx/encoder_model_quantized.onnx";
export const DECODER_FILE = "onnx/decoder_model_merged_quantized.onnx";
export const ENCODER_BYTES = 52899742; // 52.90 MB
export const DECODER_BYTES = 60212804; // 60.21 MB
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 113,112,546 bytes = 113.11 MB
export const MODEL_SIZE_MB = 113.11;
export const MODEL_VOCAB_SIZE = 65001;
export const MODEL_MAX_LENGTH = 512;

export const PP_OCR_DET_REPO = "PaddlePaddle/PP-OCRv5_mobile_det_onnx";
export const PP_OCR_REC_REPO = "PaddlePaddle/PP-OCRv5_mobile_rec_onnx";
export const PP_OCR_SIZE_MB = 21.5;
export const COMBINED_MULTI_MB = 134.6;

// High-signal Simplified vs Traditional indicator sets (transparent heuristic — never claimed as model output).
const TRAD_HINTS = new Set([
  ..."學習電腦網絡軟體硬體語言翻譯數據資料開發設計實際應用環境系統測試瀏覽器模型訓練計算機處理時間問題經濟社會國家歷史文化藝術電影音樂餐廳車站機場風景旅遊品質價格訂單收據傳統繁體簡體閱讀書寫語義結構變化強調觀察實驗結果記錄輸出輸入".split(""),
]);
const SIMP_HINTS = new Set([
  ..."学习电脑网络软件硬件语言翻译数据资料开发设计实际应用环境系统测试浏览器模型训练计算机处理时间问题经济社会国家历史文化艺术电影音乐餐厅车站机场风景旅游品质价格订单收据传统繁体简体阅读书写语义结构变化强调观察实验结果记录输出输入".split(""),
]);

/**
 * Analyze script composition of a Chinese / mixed-script string.
 */
export function analyzeChineseText(rawText) {
  const text = String(rawText ?? "");
  let hanCount = 0;
  let latinCount = 0;
  let digitCount = 0;
  let punctCount = 0;
  let tradHits = 0;
  let simpHits = 0;

  for (const ch of text) {
    if (/\p{Script=Han}/u.test(ch)) {
      hanCount++;
      if (TRAD_HINTS.has(ch)) tradHits++;
      if (SIMP_HINTS.has(ch)) simpHits++;
    } else if (/[A-Za-z]/.test(ch)) {
      latinCount++;
    } else if (/[0-9]/.test(ch)) {
      digitCount++;
    } else if (/[^\s]/.test(ch)) {
      punctCount++;
    }
  }

  let scriptHint = "No CJK detected";
  if (hanCount > 0) {
    if (tradHits > simpHits && tradHits >= 1) {
      scriptHint = latinCount > 4 ? "Traditional Chinese + Latin" : "Traditional Chinese";
    } else if (simpHits > tradHits && simpHits >= 1) {
      scriptHint = latinCount > 4 ? "Simplified Chinese + Latin" : "Simplified Chinese";
    } else {
      scriptHint = latinCount > 4 ? "Chinese (Han) + Latin" : "Chinese (Han)";
    }
  } else if (latinCount > 0) {
    scriptHint = "Latin / English";
  }

  return {
    totalChars: [...text].length,
    nonSpaceChars: [...text.replace(/\s+/g, "")].length,
    hanCount,
    latinCount,
    digitCount,
    punctCount,
    tradHits,
    simpHits,
    scriptHint,
  };
}

/**
 * Segment Chinese (and mixed Chinese/English) text into sentence-sized chunks suitable for
 * MarianMT's 512-token context window. Preserves paired closing quotes/brackets with their
 * sentence, respects paragraph breaks, and gracefully subdivides extra-long unpunctuated runs.
 */
export function splitChineseSentences(rawText, { maxChars = 220 } = {}) {
  const normalized = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) return [];
  const cap = Math.max(40, Math.floor(Number(maxChars) || 220));

  const paragraphs = normalized
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const out = [];
  for (const para of paragraphs) {
    // Split after Chinese terminators (。！？；) or ASCII sentence enders followed by whitespace,
    // keeping trailing closing quotes/brackets attached to the sentence.
    const rawParts = [];
    let buf = "";
    const chars = [...para];
    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      buf += ch;
      const isZhEnd = ch === "。" || ch === "！" || ch === "？" || ch === "；";
      const isAsciiEnd =
        (ch === "." || ch === "!" || ch === "?") &&
        (i === chars.length - 1 || /\s/.test(chars[i + 1])) &&
        !/\d/.test(chars[i - 1] || "");
      if (isZhEnd || isAsciiEnd) {
        while (
          i + 1 < chars.length &&
          /[”’」』》）】\])"']/.test(chars[i + 1])
        ) {
          i++;
          buf += chars[i];
        }
        const trimmed = buf.trim();
        if (trimmed) rawParts.push(trimmed);
        buf = "";
      }
    }
    if (buf.trim()) rawParts.push(buf.trim());

    for (const part of rawParts) {
      if ([...part].length <= cap) {
        out.push(part);
        continue;
      }
      // Subdivide overlong sentences at clause punctuation (，、：,) first, then hard cap.
      const clauses = part
        .split(/(?<=[，、：,:])/u)
        .map((s) => s.trim())
        .filter(Boolean);
      let chunk = "";
      for (const clause of clauses) {
        const clauseLen = [...clause].length;
        if (clauseLen > cap) {
          if (chunk) {
            out.push(chunk.trim());
            chunk = "";
          }
          const cArr = [...clause];
          for (let j = 0; j < cArr.length; j += cap) {
            const slice = cArr.slice(j, j + cap).join("").trim();
            if (slice) out.push(slice);
          }
          continue;
        }
        if ([...chunk].length + clauseLen > cap && chunk) {
          out.push(chunk.trim());
          chunk = clause;
        } else {
          chunk = chunk ? `${chunk}${clause}` : clause;
        }
      }
      if (chunk.trim()) out.push(chunk.trim());
    }
  }
  return out;
}

/**
 * Compute live translation throughput, length ratio, and English word counts.
 */
export function computeTranslationMetrics({ source, translation, inTokens = 0, outTokens = 0, ms = 0 }) {
  const srcChars = [...String(source ?? "").trim()].length;
  const tgtText = String(translation ?? "").trim();
  const tgtChars = [...tgtText].length;
  const enWords = tgtText ? tgtText.split(/\s+/).filter(Boolean).length : 0;
  const safeMs = Math.max(0.1, Number(ms) || 0);
  const tokensPerSec = outTokens > 0 ? Math.round((outTokens / (safeMs / 1000)) * 10) / 10 : 0;
  const charsPerSec = srcChars > 0 ? Math.round((srcChars / (safeMs / 1000)) * 10) / 10 : 0;
  const tokenRatio = inTokens > 0 ? Math.round((outTokens / inTokens) * 100) / 100 : 0;
  const charRatio = srcChars > 0 ? Math.round((tgtChars / srcChars) * 100) / 100 : 0;

  return {
    srcChars,
    tgtChars,
    enWords,
    inTokens,
    outTokens,
    tokenRatio,
    charRatio,
    tokensPerSec,
    charsPerSec,
    ms: Math.round(Number(ms) || 0),
  };
}

/**
 * Compute a lightweight deterministic word-level LCS diff between two English translations.
 * Returns { aTokens, bTokens, identical, overlapRatio } where each token has { text, kind: "same"|"changed" }.
 */
export function computeWordDiff(textA, textB) {
  const tokenize = (s) =>
    String(s ?? "")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
  const norm = (w) => w.toLowerCase().replace(/^[^\w]+|[^\w]+$/g, "");

  const a = tokenize(textA);
  const b = tokenize(textB);
  const n = a.length;
  const m = b.length;

  if (n === 0 && m === 0) {
    return { aTokens: [], bTokens: [], identical: true, overlapRatio: 1 };
  }

  // Standard DP LCS over normalized lowercase words (capped safely for interactive UI).
  const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    const ai = norm(a[i]);
    for (let j = m - 1; j >= 0; j--) {
      if (ai && ai === norm(b[j])) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
      }
    }
  }

  const aSame = new Uint8Array(n);
  const bSame = new Uint8Array(m);
  let i = 0;
  let j = 0;
  let matched = 0;
  while (i < n && j < m) {
    const ai = norm(a[i]);
    if (ai && ai === norm(b[j]) && dp[i][j] === dp[i + 1][j + 1] + 1) {
      aSame[i] = 1;
      bSame[j] = 1;
      matched++;
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      i++;
    } else {
      j++;
    }
  }

  const aTokens = a.map((text, idx) => ({ text, kind: aSame[idx] ? "same" : "changed" }));
  const bTokens = b.map((text, idx) => ({ text, kind: bSame[idx] ? "same" : "changed" }));
  const identical = a.join(" ") === b.join(" ");
  const denom = Math.max(1, Math.max(n, m));
  const overlapRatio = Math.round((matched / denom) * 1000) / 1000;

  return { aTokens, bTokens, identical, overlapRatio };
}

// ── SRT Subtitle Parser & Formatter ──────────────────────────────────────────

const SRT_TIME_RE = /^(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})(.*)$/;

/**
 * Parse a SubRip (.srt) string into structured cue objects, preserving index numbers and exact
 * timestamp strings verbatim.
 */
export function parseSrt(rawText) {
  const normalized = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) throw new Error("SRT input is empty.");

  const blocks = normalized.split(/\n{2,}/);
  const cues = [];

  for (const block of blocks) {
    const lines = block
      .split("\n")
      .map((l) => l.trimEnd())
      .filter((l) => l.length > 0);
    if (lines.length < 2) continue;

    let timeLineIdx = -1;
    for (let k = 0; k < Math.min(2, lines.length); k++) {
      if (SRT_TIME_RE.test(lines[k].trim())) {
        timeLineIdx = k;
        break;
      }
    }
    if (timeLineIdx < 0) continue;

    const index = timeLineIdx === 1 ? lines[0].trim() : String(cues.length + 1);
    const timeMatch = lines[timeLineIdx].trim().match(SRT_TIME_RE);
    const start = timeMatch[1];
    const end = timeMatch[2];
    const trailingSettings = timeMatch[3] || "";
    const timingLine = `${start} --> ${end}${trailingSettings}`;
    const textLines = lines.slice(timeLineIdx + 1).map((l) => l.trim()).filter(Boolean);
    const sourceText = textLines.join(" ");
    if (!sourceText) continue;

    cues.push({
      index,
      start,
      end,
      timingLine,
      sourceLines: textLines,
      sourceText,
    });
  }

  if (cues.length === 0) {
    throw new Error("No valid SRT cues found (expected index + HH:MM:SS,mmm --> HH:MM:SS,mmm timing line).");
  }
  return cues;
}

/**
 * Format translated cues back to valid SubRip (.srt), preserving cue indices and timing lines verbatim.
 * @param {Array} cues
 * @param {{ bilingual?: boolean }} [opts]
 */
export function formatSrt(cues, { bilingual = false } = {}) {
  return cues
    .map((cue, idx) => {
      const num = cue.index || String(idx + 1);
      const timing = cue.timingLine || `${cue.start} --> ${cue.end}`;
      const body = bilingual
        ? `${cue.translation || ""}\n${cue.sourceText || ""}`
        : `${cue.translation || ""}`;
      return `${num}\n${timing}\n${body}`;
    })
    .join("\n\n") + "\n";
}

// ── RFC 4180 CSV Parser & Formula-Safe Exporters ─────────────────────────────

/**
 * Parse CSV or TSV text into { headers, rows, delimiter }.
 * Handles quoted fields, embedded commas, and escaped double quotes ("").
 */
export function parseCsv(rawText) {
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!text) throw new Error("CSV input is empty.");

  const firstLine = text.split("\n")[0] || "";
  const delimiter = firstLine.includes("\t") && !firstLine.includes(",") ? "\t" : ",";

  const rowsRaw = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          cell += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      row.push(cell);
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      rowsRaw.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  row.push(cell);
  rowsRaw.push(row);

  const nonEmpty = rowsRaw.filter((r) => r.some((c) => c.trim().length > 0));
  if (nonEmpty.length < 2) {
    throw new Error("CSV needs a header row and at least 1 data row.");
  }

  const headers = nonEmpty[0].map((h, idx) => h.trim() || `col_${idx + 1}`);
  const rows = nonEmpty.slice(1).map((r) => {
    const obj = {};
    for (let i = 0; i < headers.length; i++) {
      obj[headers[i]] = (r[i] ?? "").trim();
    }
    return obj;
  });

  // Auto-select the first column containing Chinese text (or last text column).
  let defaultTextCol = headers[0];
  let bestHan = -1;
  for (const h of headers) {
    let han = 0;
    for (const r of rows) {
      han += analyzeChineseText(r[h]).hanCount;
    }
    if (han > bestHan) {
      bestHan = han;
      defaultTextCol = h;
    }
  }

  return { headers, rows, delimiter, defaultTextCol };
}

/**
 * OWASP formula-injection-safe RFC 4180 CSV cell escaping.
 * Neutralizes cells starting with =, +, -, @, TAB, CR (including after leading whitespace)
 * by prepending a single quote ('), then RFC-4180 quotes any cell containing quotes, commas, or newlines.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r]/.test(s) || /^\s*[=+\-@]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Format translated SRT cues or catalog rows into formula-safe RFC 4180 CSV.
 */
export function formatBatchCsv(mode, items, headers = []) {
  if (mode === "srt") {
    const cols = ["cue_index", "timing", "zh_source", "en_translation", "in_tokens", "out_tokens", "ms"];
    const lines = [cols.map(escapeCsvCell).join(",")];
    for (const it of items) {
      lines.push(
        [it.index, it.timingLine, it.sourceText, it.translation, it.inTokens ?? "", it.outTokens ?? "", it.ms ?? ""]
          .map(escapeCsvCell)
          .join(","),
      );
    }
    return lines.join("\r\n") + "\r\n";
  }

  const outHeaders = [...headers, "en_translation", "in_tokens", "out_tokens", "ms"];
  const lines = [outHeaders.map(escapeCsvCell).join(",")];
  for (const it of items) {
    const vals = headers.map((h) => it.row?.[h] ?? "");
    vals.push(it.translation ?? "", it.inTokens ?? "", it.outTokens ?? "", it.ms ?? "");
    lines.push(vals.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

/**
 * Format a snapshot-aligned JSON export with full model & CC-BY-4.0 attribution metadata.
 */
export function formatTranslationJson({ route, mode, items, stats, numBeams, maxNewTokens }) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route,
      mode,
      upstreamModel: UPSTREAM_REPO,
      onnxRepo: MODEL_REPO,
      license: LICENSE_NAME,
      licenseUrl: LICENSE_URL,
      runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
      params: { numBeams, maxNewTokens },
      stats,
      items,
    },
    null,
    2,
  );
}

/**
 * Format multi-model OCR → ZH→EN results into formula-safe RFC 4180 CSV.
 */
export function formatOcrTranslationCsv(items) {
  const cols = [
    "line_number",
    "ocr_zh_text",
    "ocr_rec_confidence",
    "ocr_det_confidence",
    "en_translation",
    "bbox_x0",
    "bbox_y0",
    "bbox_x1",
    "bbox_y1",
    "mt_ms",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const b = it.box || {};
    lines.push(
      [
        i + 1,
        it.ocrText ?? "",
        it.recScore != null ? it.recScore.toFixed(4) : "",
        it.detScore != null ? it.detScore.toFixed(4) : "",
        it.translation ?? "",
        b.x0 != null ? Math.round(b.x0) : "",
        b.y0 != null ? Math.round(b.y0) : "",
        b.x1 != null ? Math.round(b.x1) : "",
        b.y1 != null ? Math.round(b.y1) : "",
        it.mtMs ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

/**
 * Format multi-model OCR → ZH→EN snapshot into JSON with both model attributions.
 */
export function formatOcrTranslationJson({ presetLabel, ocrStats, mtStats, numBeams, items }) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      sourceLabel: presetLabel,
      stage1Ocr: {
        detectorRepo: PP_OCR_DET_REPO,
        recognizerRepo: PP_OCR_REC_REPO,
        license: "Apache-2.0",
        runtime: "onnxruntime-web@1.21.0 (WASM fp32)",
        ...ocrStats,
      },
      stage2Translation: {
        upstreamModel: UPSTREAM_REPO,
        onnxRepo: MODEL_REPO,
        license: LICENSE_NAME,
        runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
        numBeams,
        ...mtStats,
      },
      items: items.map((it, idx) => ({
        line: idx + 1,
        ocrText: it.ocrText,
        recScore: it.recScore,
        detScore: it.detScore,
        box: it.box,
        translation: it.translation,
        inTokens: it.inTokens,
        outTokens: it.outTokens,
        mtMs: it.mtMs,
      })),
    },
    null,
    2,
  );
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "tech-news",
    title: "Tech News (Simplified)",
    sub: "Browser AI & WebAssembly · 3 sentences",
    text: "人工智能模型现在可以直接在浏览器中运行。通过 WebAssembly 量化推理，翻译过程无需将任何隐私文本上传到云端服务器。即使设备离线，本地缓存的神经网络依然可以快速完成中译英任务。",
  },
  {
    id: "street-menu",
    title: "Street Signs & Menu",
    sub: "Travel notices & dining items · 4 lines",
    text: "前方施工，请绕行右侧人行道。\n高铁二等座候车室位于二楼东侧。\n招牌红烧牛肉面（微辣）售价四十五元。\n本店支持扫码点餐，营业时间每日上午九点至晚上十点。",
  },
  {
    id: "product-specs",
    title: "Product Specs (Hardware)",
    sub: "Portable SSD datasheet · 3 sentences",
    text: "这款便携式固态硬盘支持最高每秒两千兆字节的顺序读取速度。铝合金机身搭配硅胶保护套，具备防尘防水与两米抗跌落能力。包装内附带一条双头数据线，兼容笔记本电脑、平板与智能手机。",
  },
  {
    id: "classical-trad",
    title: "Classical Proverb (Traditional)",
    sub: "Traditional Han script · Confucian maxim",
    text: "學而不思則罔，思而不學則殆。讀書不僅需要累積知識，更要結合獨立思考與實際驗證，才能真正掌握其中的道理。",
  },
  {
    id: "mixed-cjk-en",
    title: "Mixed CJK + English",
    sub: "Developer release notes · code-switching",
    text: "新版本在 Chrome 与 Safari 中均默认启用 ONNX q8 量化权重，首次加载后自动写入 Cache Storage。开发者可以通过 Web Worker 异步调用 pipeline()，避免阻塞主线程并保持低 INP 延迟。",
  },
];

export const BASICS_PRESETS = [
  {
    id: "ai-browser",
    title: "Browser AI Headline",
    sub: "Short technical clause",
    text: "人工智能模型现在可以直接在浏览器中运行，而且不需要向云端发送任何数据。",
  },
  {
    id: "clause-reorder",
    title: "Clause Reordering (Topic-Comment)",
    sub: "Tests beam search fluency vs greedy",
    text: "尽管昨晚下了一场大雨，清晨的西湖依然挤满了前来晨练和拍照的市民。",
  },
  {
    id: "financial-brief",
    title: "Quarterly Earnings Summary",
    sub: "Numbers, percentages & passive voice",
    text: "得益于海外市场需求强劲，该公司第三季度营业收入同比增长百分之十八点五，净利润创下历史新高。",
  },
  {
    id: "traditional-heritage",
    title: "Traditional Script Museum Plaque",
    sub: "Traditional Han tokenization check",
    text: "這座古老的木結構橋樑建於明代，歷經數百年風雨洗禮，至今仍保存完好。",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,200 --> 00:00:04,400
欢迎收看本期科技观察节目，今天我们聊聊端侧人工智能。

2
00:00:04,800 --> 00:00:08,500
过去，运行神经网络翻译模型几乎必须依赖昂贵的云端显卡。

3
00:00:08,900 --> 00:00:13,100
而现在，经过八位整数量化的编码器与解码器只有一百多兆字节。

4
00:00:13,500 --> 00:00:17,600
浏览器可以在本地缓存权重文件，并在后台线程中逐句完成翻译。

5
00:00:18,000 --> 00:00:22,200
对于企业字幕制作和隐私文档审阅来说，数据完全不离开本机至关重要。

6
00:00:22,600 --> 00:00:26,000
感谢您的观看，请订阅频道并在评论区分享您的使用体验。
`;

export const PRACTICAL_CSV_SAMPLE = `sku,category,zh_title,price_cny
SKU-101,音频设备,降噪无线蓝牙耳机支持主动环境声透传,599
SKU-102,智能家居,恒温手冲咖啡壶不锈钢细口精准控温,249
SKU-103,电脑外设,机械键盘三模无线热插拔静音红轴,329
SKU-104,户外旅行,超轻碳纤维折叠登山杖双支套装,198
SKU-105,厨房电器,多功能破壁料理机低音降噪预约定时,469
SKU-106,办公照明,护眼桌面台灯无频闪自动感光调光,189`;

export const IDIOM_CASES = [
  {
    id: "hua-she-tian-zu",
    title: "画蛇添足",
    pinyin: "huà shé tiān zú",
    category: "Chengyu · Idiom",
    referenceGloss: "Literal: 'draw a snake and add feet' · Idiomatic: ruin something by overdoing it / gild the lily.",
    isolatedText: "画蛇添足。",
    contextualText: "这份设计本来已经非常简洁明了，再增加复杂的动画效果反而显得画蛇添足。",
  },
  {
    id: "yi-shi-er-niao",
    title: "一石二鸟",
    pinyin: "yī shí èr niǎo",
    category: "Chengyu · Idiom",
    referenceGloss: "Literal: 'one stone, two birds' · Idiomatic: kill two birds with one stone.",
    isolatedText: "一石二鸟。",
    contextualText: "把翻译模型缓存在本地既节省了服务器带宽，又保护了用户隐私，真是一石二鸟。",
  },
  {
    id: "po-fu-chen-zhou",
    title: "破釜沉舟",
    pinyin: "pò fǔ chén zhōu",
    category: "Chengyu · Idiom",
    referenceGloss: "Literal: 'smash cauldrons and sink boats' · Idiomatic: burn one's bridges / commit with no retreat.",
    isolatedText: "破釜沉舟。",
    contextualText: "团队决定破釜沉舟，彻底重写旧版架构以彻底解决性能瓶颈。",
  },
  {
    id: "dui-niu-tan-qin",
    title: "对牛弹琴",
    pinyin: "duì niú tán qín",
    category: "Chengyu · Idiom",
    referenceGloss: "Literal: 'play the lute to a cow' · Idiomatic: cast pearls before swine / talk to an uncomprehending audience.",
    isolatedText: "对牛弹琴。",
    contextualText: "向完全不懂财务的人解释复杂的衍生品定价公式，简直是对牛弹琴。",
  },
  {
    id: "sai-weng-shi-ma",
    title: "塞翁失马，焉知非福",
    pinyin: "sài wēng shī mǎ, yān zhī fēi fú",
    category: "Proverb · 8-char",
    referenceGloss: "Literal: 'Old man at the frontier loses a horse — how know it isn't fortune?' · Idiomatic: a blessing in disguise.",
    isolatedText: "塞翁失马，焉知非福。",
    contextualText: "虽然错过了那趟早班火车，却意外在车站遇见了多年未见的老朋友，真是塞翁失马，焉知非福。",
  },
  {
    id: "simp-vs-trad",
    title: "Simplified vs Traditional Pair",
    pinyin: "Jiǎntǐ vs Fántǐ",
    category: "Script Robustness",
    referenceGloss: "Compares identical Chinese meaning written in Simplified (left) vs Traditional (right) characters.",
    isolatedLabel: "Simplified Chinese (简体)",
    contextualLabel: "Traditional Chinese (繁體)",
    isolatedText: "图书馆的计算机网络系统将于本周末进行软件升级，届时电子资源检索将暂停两小时。",
    contextualText: "圖書館的計算機網絡系統將於本週末進行軟件升級，屆時電子資源檢索將暫停兩小時。",
  },
];

export const PARAGRAPH_STRESS_CASES = [
  {
    id: "long-tech-essay",
    title: "Dense 8-Sentence Engineering Essay (380+ Han chars)",
    text: "近年来，浏览器端机器学习生态经历了飞速发展。借助 WebAssembly 与量化压缩技术，原本只能在数据中心运行的神经网络模型如今已经能够直接部署到普通用户的笔记本电脑甚至智能手机上。以中英神经机器翻译为例，编码器与解码器经过八位整数量化后，总下载体积控制在约一百一十三兆字节。当用户首次访问页面时，浏览器会将权重文件安全地保存在本地缓存中。此后再次打开页面时，模型能够自动完成初始化而无需重复消耗网络流量。更重要的是，所有待翻译的商业合同、字幕稿件与个人笔记都仅在设备内存中处理，彻底消除了第三方云接口带来的数据泄露隐患。不过，经典的编码器解码器模型通常具有五百一十二个词元的长度上限。如果不对长段落进行合理的句子切分，模型在处理末尾信息时就可能出现遗漏、重复或提前截断的现象。",
  },
  {
    id: "long-travel-diary",
    title: "Multi-Clause Travel Journal (Simplified + Numbers)",
    text: "星期六清晨七点半，我们从杭州东站乘坐高速列车出发，不到一小时便抵达了苏州北站。走出车站时，空气里还带着淡淡的细雨气息。上午我们沿着平江路慢慢步行，沿途经过许多白墙黛瓦的老宅和临河而建的小茶馆。中午在一家开了三十年的面馆里，大家点了一碗焖肉面、两笼蟹粉小笼和一壶刚泡好的碧螺春绿茶。下午雨停以后，我们参观了拙政园和苏州博物馆，对建筑中光影与水面的巧妙结合赞叹不已。傍晚返回车站前，我们还顺路买了几盒桂花糕和苏式月饼准备带给同事们品尝。虽然一整天走了两万多步，但每个人都觉得这次短途旅行非常轻松愉快。",
  },
];

export const OCR_TRANSLATE_PRESETS = [
  {
    id: "zh-metro-sign",
    kind: "canvas",
    title: "Chinese Metro Station Sign",
    sub: "Procedural CJK card · 4 Chinese lines",
    alt: "High-contrast Chinese railway station directional sign with platform, waiting hall, safety reminder, and opening hours",
  },
  {
    id: "zh-teahouse-menu",
    kind: "canvas",
    title: "Tea House Menu",
    sub: "Procedural CJK card · dishes & prices",
    alt: "High-contrast Chinese tea house menu listing Longjing green tea, braised beef noodles, soup dumplings, and QR ordering notice",
  },
  {
    id: "zh-parcel-receipt",
    kind: "canvas",
    title: "Express Parcel Label",
    sub: "Procedural CJK card · logistics & invoice",
    alt: "High-contrast Chinese express parcel shipping label with recipient, Beijing address, item description, and total paid",
  },
  {
    id: "city-street-photo",
    kind: "image",
    src: "/web-ai-showcase/media/assets/city-street.webp",
    title: "Real Street Photo (Verified Asset)",
    sub: "media/assets/city-street.webp · scene OCR test",
    alt: "Real city street photograph from the verified web-ai-showcase media library for natural scene OCR testing",
  },
];
