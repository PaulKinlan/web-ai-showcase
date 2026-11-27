// Pure, browser-free DocTags + OTSL parser and Markdown/HTML/JSON exporters
// for IBM Granite-Docling 258M (/models/granite-docling-258m/).

export function escapeHTML(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/**
 * Decode an OTSL (Optimized Table Structure Language) table body emitted by Granite-Docling
 * into a 2D array of `{ text, isHeader }` cells.
 * OTSL tags: <ched> (column header), <rhed> (row header), <fcel> (filled cell), <ecel> (empty cell),
 * <lcel>/<ucel>/<xcel> (spans), <nl> (new row).
 */
export function parseOtslTable(rawOtsl) {
  const cleaned = String(rawOtsl ?? "")
    .replace(/<loc_\d+>/g, "")
    .replace(/<\/?otsl>/g, "")
    .trim();
  if (!cleaned) return [];

  const rowStrings = cleaned.split(/<nl>/i).map((r) => r.trim()).filter(Boolean);
  const rows = [];

  for (const rowStr of rowStrings) {
    const cells = [];
    const cellRe = /<(ched|rhed|srow|fcel|ecel|lcel|ucel|xcel)>([^<]*)/gi;
    let m;
    while ((m = cellRe.exec(rowStr)) !== null) {
      const kind = m[1].toLowerCase();
      const text = m[2].trim();
      cells.push({
        kind,
        text: kind === "ecel" ? "" : text,
        isHeader: kind === "ched" || kind === "rhed" || kind === "srow",
      });
    }
    if (cells.length) rows.push(cells);
  }
  return rows;
}

/**
 * Map a DocTags tag name into a clean semantic category for filtering and badge coloring.
 */
export function docTagCategory(tag) {
  const t = String(tag || "").toLowerCase();
  if (t.includes("header") || t === "title") return "header";
  if (t === "otsl" || t === "table") return "table";
  if (t === "formula" || t === "equation") return "formula";
  if (t === "code" || t === "code_block") return "code";
  if (t === "picture" || t === "figure" || t === "chart") return "picture";
  if (t === "list_item" || t === "unordered_list" || t === "ordered_list") return "list";
  return "text";
}

/**
 * Parse a Granite-Docling DocTags string into ordered elements:
 *   { index, type, category, text, box: [x1, y1, x2, y2] | null, tableRows: Array | null }
 * Note: Granite-Docling encodes <loc_0>..<loc_500> normalized coordinates on a 500x500 grid.
 */
export function parseDocTags(rawDoc) {
  const src = String(rawDoc ?? "")
    .replace(/<\/?doctag>/gi, "")
    .trim();
  if (!src) return [];

  const elements = [];
  const blockRe = /<([a-z][a-z0-9_]*)>((?:<loc_\d+>)*)([\s\S]*?)<\/\1>/gi;
  let m;
  let idx = 0;
  let lastEnd = 0;

  while ((m = blockRe.exec(src)) !== null) {
    lastEnd = blockRe.lastIndex;
    const type = m[1].toLowerCase();
    if (type === "doctag" || type === "document") continue;

    const locPart = m[2] || "";
    let body = m[3] || "";

    // Sometimes nested tags carry inner <loc_*> or only the outer tag carries 4 locs
    const locMatches = (locPart.match(/<loc_(\d+)>/g) || []).map((t) =>
      Number(t.replace(/\D/g, ""))
    );
    const box = locMatches.length >= 4 ? locMatches.slice(0, 4) : null;

    let tableRows = null;
    let plainText = "";
    let codeLang = "";

    if (type === "otsl") {
      tableRows = parseOtslTable(body);
      plainText = tableRows
        .map((row) => row.map((c) => c.text).join(" | "))
        .join("\n");
    } else if (type === "code" || type === "code_block") {
      const langMatch = body.match(/<_([A-Za-z0-9+#-]+)_>/);
      if (langMatch) codeLang = langMatch[1].toLowerCase();
      plainText = body
        .replace(/<loc_\d+>/g, "")
        .replace(/<_[A-Za-z0-9+#-]+_>/g, "")
        .replace(/<\/?[a-z][a-z0-9_]*>/gi, "")
        .trim();
    } else {
      // Strip inner loc markers and unwrap inline tags cleanly
      plainText = body
        .replace(/<loc_\d+>/g, "")
        .replace(/<\/?[a-z][a-z0-9_]*>/gi, " ")
        .replace(/\s+/g, " ")
        .trim();
    }

    elements.push({
      index: idx++,
      type,
      category: docTagCategory(type),
      text: plainText,
      lang: codeLang || null,
      rawBody: body.trim(),
      box,
      tableRows,
    });
  }

  // Rescue a trailing unclosed block (e.g. <code> or <text> truncated when max_new_tokens is hit)
  const tail = src.slice(lastEnd).trim();
  const openTail = tail.match(/^<([a-z][a-z0-9_]*)>((?:<loc_\d+>)*)([\s\S]+)$/i);
  if (openTail) {
    const type = openTail[1].toLowerCase();
    if (type !== "doctag" && type !== "document") {
      const locs = (openTail[2].match(/<loc_(\d+)>/g) || []).map((t) => Number(t.replace(/\D/g, "")));
      const box = locs.length >= 4 ? locs.slice(0, 4) : null;
      const body = openTail[3];
      let codeLang = "";
      let plainText = "";
      let tableRows = null;
      if (type === "otsl") {
        tableRows = parseOtslTable(body);
        plainText = tableRows.map((r) => r.map((c) => c.text).join(" | ")).join("\n");
      } else if (type === "code" || type === "code_block") {
        const lm = body.match(/<_([A-Za-z0-9+#-]+)_>/);
        if (lm) codeLang = lm[1].toLowerCase();
        plainText = body.replace(/<loc_\d+>/g, "").replace(/<_[A-Za-z0-9+#-]+_>/g, "").replace(/<\/?[a-z][a-z0-9_]*>/gi, "").trim();
      } else {
        plainText = body.replace(/<loc_\d+>/g, "").replace(/<\/?[a-z][a-z0-9_]*>/gi, " ").replace(/\s+/g, " ").trim();
      }
      if (plainText) {
        elements.push({
          index: idx++,
          type,
          category: docTagCategory(type),
          text: plainText,
          lang: codeLang || null,
          rawBody: body.trim(),
          box,
          tableRows,
        });
      }
    }
  }

  // Fallback if the model emitted raw OTSL or LaTeX without outer closing tag (e.g. truncated at max_new_tokens)
  if (elements.length === 0 && src.length > 0) {
    if (/<(?:ched|fcel|ecel|nl)>/i.test(src)) {
      const tableRows = parseOtslTable(src);
      if (tableRows.length) {
        elements.push({
          index: 0,
          type: "otsl",
          category: "table",
          text: tableRows.map((r) => r.map((c) => c.text).join(" | ")).join("\n"),
          rawBody: src,
          box: null,
          tableRows,
        });
      }
    }
    if (elements.length === 0) {
      const stripped = src.replace(/<loc_\d+>/g, "").replace(/<\/?[a-z][a-z0-9_]*>/gi, " ").replace(/\s+/g, " ").trim();
      if (stripped) {
        elements.push({
          index: 0,
          type: "text",
          category: "text",
          text: stripped,
          rawBody: src,
          box: null,
          tableRows: null,
        });
      }
    }
  }

  return elements;
}

/**
 * Convert parsed DocTags elements into clean GitHub-Flavored Markdown.
 */
export function docTagsToMarkdown(elements) {
  const lines = [];
  for (const el of elements || []) {
    if (el.type === "title" || el.type === "section_header_level_1" || el.type === "page_header") {
      if (el.text) lines.push(`# ${el.text}`);
    } else if (el.type === "section_header_level_2") {
      if (el.text) lines.push(`## ${el.text}`);
    } else if (el.type.startsWith("section_header")) {
      if (el.text) lines.push(`### ${el.text}`);
    } else if (el.type === "list_item") {
      if (el.text) lines.push(`- ${el.text}`);
    } else if (el.type === "formula" || el.type === "equation") {
      if (el.text) lines.push(`$$\n${el.text}\n$$`);
    } else if (el.type === "code" || el.type === "code_block") {
      if (el.text) lines.push(`\`\`\`${el.lang || ""}\n${el.text}\n\`\`\``);
    } else if (el.type === "otsl" && el.tableRows?.length) {
      const colCount = Math.max(...el.tableRows.map((r) => r.length));
      const padRow = (r) => {
        const vals = r.map((c) => c.text.replace(/\|/g, "\\|"));
        while (vals.length < colCount) vals.push("");
        return `| ${vals.join(" | ")} |`;
      };
      lines.push(padRow(el.tableRows[0]));
      lines.push(`| ${Array(colCount).fill("---").join(" | ")} |`);
      for (let i = 1; i < el.tableRows.length; i++) {
        lines.push(padRow(el.tableRows[i]));
      }
    } else if (el.type === "picture" || el.type === "figure") {
      lines.push(`*[Picture / Figure${el.text ? `: ${el.text}` : ""}]*`);
    } else if (el.text) {
      lines.push(el.text);
    }
  }
  return lines.join("\n\n").trim();
}

/**
 * Convert parsed DocTags elements into clean, XSS-escaped semantic HTML.
 */
export function docTagsToSafeHtml(elements) {
  const parts = [];
  for (const el of elements || []) {
    if (el.type === "title" || el.type === "section_header_level_1" || el.type === "page_header") {
      if (el.text) parts.push(`<h2>${escapeHTML(el.text)}</h2>`);
    } else if (el.type === "section_header_level_2") {
      if (el.text) parts.push(`<h3>${escapeHTML(el.text)}</h3>`);
    } else if (el.type.startsWith("section_header")) {
      if (el.text) parts.push(`<h4>${escapeHTML(el.text)}</h4>`);
    } else if (el.type === "list_item") {
      if (el.text) parts.push(`<p>• ${escapeHTML(el.text)}</p>`);
    } else if (el.type === "formula" || el.type === "equation") {
      if (el.text) parts.push(`<pre class="doc-formula"><code>${escapeHTML(el.text)}</code></pre>`);
    } else if (el.type === "code" || el.type === "code_block") {
      if (el.text) parts.push(`<pre class="doc-code"><code>${escapeHTML(el.text)}</code></pre>`);
    } else if (el.type === "otsl" && el.tableRows?.length) {
      const trs = el.tableRows
        .map((row, rIdx) => {
          const cells = row
            .map((c) => {
              const tag = rIdx === 0 || c.isHeader ? "th" : "td";
              return `<${tag}>${escapeHTML(c.text)}</${tag}>`;
            })
            .join("");
          return `<tr>${cells}</tr>`;
        })
        .join("");
      parts.push(`<div class="doc-table-wrap"><table>${trs}</table></div>`);
    } else if (el.type === "picture" || el.type === "figure") {
      parts.push(`<p class="muted">[Figure${el.text ? `: ${escapeHTML(el.text)}` : ""}]</p>`);
    } else if (el.text) {
      parts.push(`<p>${escapeHTML(el.text)}</p>`);
    }
  }
  return parts.join("\n");
}

/**
 * Convert a 0..500 DocTags location tuple `[x1, y1, x2, y2]` into canvas pixel rect `{x, y, w, h}`.
 */
export function docLocToPixelRect(box, imgW, imgH) {
  if (!Array.isArray(box) || box.length < 4) return null;
  const [x1, y1, x2, y2] = box.map((n) => Math.max(0, Math.min(500, Number(n) || 0)));
  const px0 = Math.round((Math.min(x1, x2) / 500) * imgW);
  const py0 = Math.round((Math.min(y1, y2) / 500) * imgH);
  const px1 = Math.round((Math.max(x1, x2) / 500) * imgW);
  const py1 = Math.round((Math.max(y1, y2) / 500) * imgH);
  return { x: px0, y: py0, w: Math.max(2, px1 - px0), h: Math.max(2, py1 - py0) };
}
