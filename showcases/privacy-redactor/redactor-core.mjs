// Pure, browser-free core geometry and span-to-pixel projection for the
// Privacy Screenshot & Document Redactor (/showcases/privacy-redactor/).
// Maps DeBERTa PII character spans detected across OCR lines back onto exact
// pixel sub-boxes on the canvas using PP-OCRv5 CTC character timesteps (when
// available) or proportional character offsets.

/**
 * Stitch OCR lines into a single document string while recording each line's
 * exact [start, end) character offset in the stitched string.
 * Boxes on the same horizontal visual row (e.g. "Contact Email:" + "elena@...")
 * are joined with a space rather than a newline so NER/PII models retain the
 * key-value context that dramatically boosts recall on emails, cards, and IPs.
 */
export function buildOcrTranscript(lines) {
  const safeLines = Array.isArray(lines) ? lines : [];
  const segments = [];
  let offset = 0;
  let out = "";
  let prev = null;

  for (let i = 0; i < safeLines.length; i++) {
    const line = safeLines[i];
    const text = String(line?.text ?? "");
    if (i > 0) {
      let sep = "\n";
      const pb = prev?.box;
      const cb = line?.box;
      if (pb && cb) {
        const pCy = (pb.y0 + pb.y1) / 2;
        const cCy = (cb.y0 + cb.y1) / 2;
        const pH = Math.max(1, pb.y1 - pb.y0);
        const cH = Math.max(1, cb.y1 - cb.y0);
        if (Math.abs(pCy - cCy) <= Math.min(pH, cH) * 0.65 && cb.x0 >= pb.x0) {
          sep = " ";
        }
      }
      out += sep;
      offset += sep.length;
    }
    const start = offset;
    const end = start + text.length;
    segments.push({ lineIndex: i, start, end, line });
    out += text;
    offset = end;
    prev = line;
  }
  return { text: out, segments };
}

/**
 * Compute horizontal fraction [f0, f1] inside an OCR line's bounding box for
 * character range [localStart, localEnd). Uses PP-OCRv5 CTC timestep indices
 * when aligned with line.text length, otherwise falls back cleanly to
 * proportional character fractions.
 */
export function spanHorizontalFraction(line, localStart, localEnd) {
  const text = String(line?.text ?? "");
  const len = Math.max(1, text.length);
  const s = Math.max(0, Math.min(len, localStart));
  const e = Math.max(s + 1, Math.min(len, localEnd));

  const chars = Array.isArray(line?.chars) ? line.chars : null;
  const T = Number(line?.timeSteps) || 0;
  if (chars && chars.length === text.length && T > 1) {
    const first = chars[s];
    const last = chars[Math.min(chars.length - 1, e - 1)];
    if (first && last && Number.isFinite(first.t) && Number.isFinite(last.t)) {
      // Each CTC peak sits near the glyph center; add half a character-step margin on both ends
      const avgStep = Math.max(1, T / len);
      const t0 = Math.max(0, first.t - avgStep * 0.55);
      const t1 = Math.min(T, last.t + avgStep * 0.75);
      const f0 = Math.max(0, Math.min(1, t0 / T));
      const f1 = Math.max(f0 + 0.02, Math.min(1, t1 / T));
      return { f0, f1, method: "ctc" };
    }
  }

  return {
    f0: Math.max(0, Math.min(1, s / len)),
    f1: Math.max(Math.min(1, s / len) + 0.02, Math.min(1, e / len)),
    method: "proportional",
  };
}

function ptX(p) {
  return Array.isArray(p) ? Number(p[0]) : Number(p?.x);
}

function ptY(p) {
  return Array.isArray(p) ? Number(p[1]) : Number(p?.y);
}

/**
 * Project a sub-range [f0, f1] along an OCR line's bounding box (or oriented quad)
 * into an axis-aligned pixel rect clamped to [0..imgW, 0..imgH].
 * Supports both `{x, y}` point objects (PP-OCRv5 worker output) and `[x, y]` tuples.
 */
export function subBoxForFraction(line, f0, f1, imgW, imgH) {
  const b = line?.box || { x0: 0, y0: 0, x1: 0, y1: 0 };
  const pts =
    Array.isArray(line?.points) &&
    line.points.length === 4 &&
    line.points.every((p) => Number.isFinite(ptX(p)) && Number.isFinite(ptY(p)))
      ? line.points
      : null;

  let x0;
  let y0;
  let x1;
  let y1;

  if (pts) {
    // Interpolate along top edge (p0 -> p1) and bottom edge (p3 -> p2) for oriented text lines
    const [p0, p1, p2, p3] = pts;
    const x0p = ptX(p0), y0p = ptY(p0);
    const x1p = ptX(p1), y1p = ptY(p1);
    const x2p = ptX(p2), y2p = ptY(p2);
    const x3p = ptX(p3), y3p = ptY(p3);
    const tl = [x0p + (x1p - x0p) * f0, y0p + (y1p - y0p) * f0];
    const tr = [x0p + (x1p - x0p) * f1, y0p + (y1p - y0p) * f1];
    const br = [x3p + (x2p - x3p) * f1, y3p + (y2p - y3p) * f1];
    const bl = [x3p + (x2p - x3p) * f0, y3p + (y2p - y3p) * f0];
    x0 = Math.min(tl[0], tr[0], br[0], bl[0]);
    y0 = Math.min(tl[1], tr[1], br[1], bl[1]);
    x1 = Math.max(tl[0], tr[0], br[0], bl[0]);
    y1 = Math.max(tl[1], tr[1], br[1], bl[1]);
  } else {
    const w = Math.max(1, b.x1 - b.x0);
    x0 = b.x0 + w * f0;
    x1 = b.x0 + w * f1;
    y0 = b.y0;
    y1 = b.y1;
  }

  const maxW = Number.isFinite(imgW) && imgW > 0 ? imgW : Infinity;
  const maxH = Number.isFinite(imgH) && imgH > 0 ? imgH : Infinity;
  const rx0 = Math.max(0, Math.min(maxW, Math.floor(x0)));
  const ry0 = Math.max(0, Math.min(maxH, Math.floor(y0)));
  const rx1 = Math.max(rx0 + 2, Math.min(maxW, Math.ceil(x1)));
  const ry1 = Math.max(ry0 + 2, Math.min(maxH, Math.ceil(y1)));
  return { x: rx0, y: ry0, w: rx1 - rx0, h: ry1 - ry0 };
}

/**
 * Map DeBERTa PII spans (with offsets in the stitched transcript) onto concrete
 * redaction regions attached to their source OCR line and exact pixel rect.
 * Handles spans that occasionally cross a newline by emitting one box per line.
 */
export function projectSpansToRegions({
  spans,
  segments,
  imgW,
  imgH,
  groupOf,
}) {
  const safeSpans = Array.isArray(spans) ? spans : [];
  const safeSegs = Array.isArray(segments) ? segments : [];
  const resolveGroup = typeof groupOf === "function" ? groupOf : () => "other";
  const regions = [];
  let idSeq = 0;

  for (const span of safeSpans) {
    if (!span || span.end <= span.start) continue;
    for (const seg of safeSegs) {
      const ovStart = Math.max(span.start, seg.start);
      const ovEnd = Math.min(span.end, seg.end);
      if (ovEnd <= ovStart) continue;

      const localStart = ovStart - seg.start;
      const localEnd = ovEnd - seg.start;
      const sliceText = String(seg.line?.text ?? "").slice(localStart, localEnd).trim();
      if (!sliceText) continue;

      const { f0, f1, method } = spanHorizontalFraction(seg.line, localStart, localEnd);
      const rect = subBoxForFraction(seg.line, f0, f1, imgW, imgH);
      const type = String(span.type || "PII");
      regions.push({
        id: `pii-${++idSeq}`,
        type,
        group: resolveGroup(type),
        text: sliceText,
        score: Number(span.score) || 0,
        lineIndex: seg.lineIndex,
        lineText: String(seg.line?.text ?? ""),
        rect,
        projectionMethod: method,
        manualOverride: null, // null = follow category + threshold; true/false = explicit user toggle
      });
    }
  }
  return regions;
}

/**
 * Determine whether a single region should currently be redacted given active
 * confidence threshold, enabled PII groups, and any per-region user click toggle.
 */
export function isRegionRedacted(region, { minConfidence = 0.45, disabledGroups = new Set() } = {}) {
  if (!region) return false;
  if (region.manualOverride === true) return true;
  if (region.manualOverride === false) return false;
  if (disabledGroups.has(region.group)) return false;
  return region.score >= minConfidence;
}

/**
 * Expand a region's rect by padding pixels while clamping cleanly to image bounds.
 */
export function paddedRect(rect, padPx, imgW, imgH) {
  const p = Math.max(0, Math.round(Number(padPx) || 0));
  const x = Math.max(0, rect.x - p);
  const y = Math.max(0, rect.y - p);
  const x1 = Math.min(imgW, rect.x + rect.w + p);
  const y1 = Math.min(imgH, rect.y + rect.h + p);
  return { x, y, w: Math.max(1, x1 - x), h: Math.max(1, y1 - y) };
}

/**
 * Hit-test canvas coordinates (in image pixel space) against projected PII regions.
 */
export function hitTestRegion(regions, px, py, padPx = 4) {
  const list = Array.isArray(regions) ? regions : [];
  for (let i = list.length - 1; i >= 0; i--) {
    const r = list[i]?.rect;
    if (!r) continue;
    if (
      px >= r.x - padPx &&
      px <= r.x + r.w + padPx &&
      py >= r.y - padPx &&
      py <= r.y + r.h + padPx
    ) {
      return list[i];
    }
  }
  return null;
}

/**
 * Summarize counts by PII group for dynamic filter pills.
 */
export function summarizeGroups(regions, state) {
  const counts = new Map();
  for (const reg of regions || []) {
    const entry = counts.get(reg.group) || { group: reg.group, total: 0, active: 0 };
    entry.total++;
    if (isRegionRedacted(reg, state)) entry.active++;
    counts.set(reg.group, entry);
  }
  return [...counts.values()].sort((a, b) => b.total - a.total || a.group.localeCompare(b.group));
}
