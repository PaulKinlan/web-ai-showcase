// Client controller for /showcases/privacy-redactor/
// Chains two real in-browser AI models in isolated Web Workers:
//   Stage 1: PP-OCRv5 Mobile (21.5 MB, onnxruntime-web WASM) — DBNet text boxes + CTC OCR
//   Stage 2: DeBERTa-v3 PII (143 MB, transformers.js q8 WASM) — 60-category PII token tagging
// Zero uploads, zero bundled images, pixel-destructive PNG export.

import { createModelLoader, createModelPack } from "../../lib/model-loader.js";
import { MODEL_INFO as OCR_MODEL_INFO, PpOcrEngine } from "../../models/pp-ocrv5-mobile/ocr.js";
import { groupOf, GROUPS, PIIEngine } from "../../models/pii-detection-redaction/pii.js";
import {
  buildOcrTranscript,
  hitTestRegion,
  isRegionRedacted,
  paddedRect,
  projectSpansToRegions,
  summarizeGroups,
} from "./redactor-core.mjs";

const PII_MODEL_INFO = {
  modelId: "phatvo/deberta_finetuned_pii-ONNX",
  runtime: "transformers.js",
  dtype: "q8",
  sizeMB: 143,
  requiresWebGPU: false,
};

const TOTAL_PACK_MB = Number(((OCR_MODEL_INFO.sizeMB || 21.5) + PII_MODEL_INFO.sizeMB).toFixed(1));
const MAX_UPLOAD_SIDE = 1200;

// ── Procedural Canvas Document Generators (100% synthetic, zero bundled rasters, RFC 2606) ───────

function roundRectPath(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

function drawSupportTicketScene(ctx, W, H) {
  // Crisp helpdesk ticket screenshot — realistic layout with clear high-contrast typography for OCR
  ctx.fillStyle = "#f4f3ee";
  ctx.fillRect(0, 0, W, H);

  // Top app bar
  ctx.fillStyle = "#1d2230";
  ctx.fillRect(0, 0, W, 56);
  ctx.fillStyle = "#ffffff";
  ctx.font = "600 20px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Northstar Support Desk", 28, 35);
  ctx.fillStyle = "#9aa7c7";
  ctx.font = "500 15px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("Ticket #NS-4092  |  Priority: High", W - 340, 34);

  // Main white card
  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = "#d8d4ca";
  ctx.lineWidth = 1.5;
  roundRectPath(ctx, 28, 76, W - 56, H - 104, 14);
  ctx.fill();
  ctx.stroke();

  // Header
  ctx.fillStyle = "#191816";
  ctx.font = "700 24px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Billing Receipt & Account Recovery Request", 54, 120);

  ctx.strokeStyle = "#e6e2d8";
  ctx.beginPath();
  ctx.moveTo(54, 138);
  ctx.lineTo(W - 54, 138);
  ctx.stroke();

  // Structured customer metadata block (spaced generously for clean OCR line separation)
  const rows = [
    ["Customer Name:", "Elena Vance"],
    ["Contact Email:", "elena.vance@northstar.example"],
    ["Phone Number:", "+1-415-555-0194"],
    ["Mailing Address:", "742 Evergreen Terrace, Austin, TX 78701"],
    ["Card on File:", "4532-8910-4421-0098"],
    ["Last Login IP:", "198.51.100.42"],
  ];

  let y = 178;
  for (const [label, value] of rows) {
    ctx.fillStyle = "#5c574f";
    ctx.font = "600 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText(label, 54, y);
    ctx.fillStyle = "#111111";
    ctx.font = "500 18px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText(value, 240, y);
    y += 40;
  }

  // Divider + Non-PII troubleshooting body
  ctx.strokeStyle = "#e6e2d8";
  ctx.beginPath();
  ctx.moveTo(54, y + 6);
  ctx.lineTo(W - 54, y + 6);
  ctx.stroke();

  y += 42;
  ctx.fillStyle = "#191816";
  ctx.font = "700 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Issue Summary (safe to share with engineering):", 54, y);

  y += 34;
  ctx.fillStyle = "#2b2926";
  ctx.font = "400 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText(
    "Exporting annual invoices as PDF returns HTTP 502 after switching browsers.",
    54,
    y,
  );
  y += 32;
  ctx.fillText("Please escalate the PDF worker timeout to the billing backend team.", 54, y);
  y += 34;
  ctx.fillStyle = "#5c574f";
  ctx.font = "500 15px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("Submitted on 2026-11-18 by Marcus Chen (Support Lead)", 54, y);
}

function drawInvoiceScene(ctx, W, H) {
  ctx.fillStyle = "#f7f5ef";
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = "#d5d0c5";
  ctx.lineWidth = 1.5;
  roundRectPath(ctx, 32, 26, W - 64, H - 52, 12);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#2836a8";
  ctx.font = "700 28px Georgia, serif";
  ctx.fillText("INVOICE #INV-2026-884", 60, 76);

  ctx.fillStyle = "#5c574f";
  ctx.font = "500 16px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("Issue Date: 2026-11-22", W - 290, 72);

  ctx.fillStyle = "#191816";
  ctx.font = "600 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Bill To: David Morales", 60, 130);
  ctx.fillText("Email: david.morales@acmelabs.example", 60, 166);
  ctx.fillText("Address: 221B Baker Street, London NW1 6XE", 60, 202);
  ctx.fillText("Phone: +44 20 7946 0958", 60, 238);

  // Payment box
  ctx.fillStyle = "#f4f2ec";
  roundRectPath(ctx, 60, 266, W - 120, 110, 10);
  ctx.fill();
  ctx.fillStyle = "#191816";
  ctx.font = "700 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Wire Transfer Instructions", 80, 298);
  ctx.font = "500 17px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("IBAN: DE89370400440532013000", 80, 330);
  ctx.fillText("Account Holder: Clara Lindqvist", 80, 360);

  // Line items (safe product info)
  ctx.fillStyle = "#191816";
  ctx.font = "700 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Deliverables", 60, 422);
  ctx.fillStyle = "#2d2b28";
  ctx.font = "400 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("1. WebGPU shader optimization and profiling sprint", 60, 460);
  ctx.fillText("2. Browser caching and service worker architecture audit", 60, 496);
  ctx.font = "700 20px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("Total Due: $4,250.00 USD", 60, 544);
}

function drawIncidentLogScene(ctx, W, H) {
  ctx.fillStyle = "#faf9f5";
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = "#d5d0c5";
  ctx.lineWidth = 1.5;
  roundRectPath(ctx, 28, 28, W - 56, H - 56, 12);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#8a1c1c";
  ctx.font = "700 21px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("INCIDENT LOG SNAPSHOT — AUTH GATEWAY", 54, 72);

  ctx.strokeStyle = "#e6e2d8";
  ctx.beginPath();
  ctx.moveTo(54, 90);
  ctx.lineTo(W - 54, 90);
  ctx.stroke();

  const lines = [
    "2026-11-26 09:14:22 WARN  Retry storm detected in worker pool us-west-2",
    "On-call Engineer: Priya Nair (priya.nair@cloudops.example)",
    "Source Client IP: 203.0.113.77  User-Agent: Chrome/131",
    "Escalation Phone: +1-206-555-0148",
    "Customer Account: 8841-2209-7731  Owner: Thomas Weber",
    "Bitcoin Payout Ref: 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa",
    "Root Cause: stale cache manifest triggered retry loop on edge node",
    "Mitigation: rolled back manifest v42 and cleared worker queue",
  ];

  let y = 138;
  ctx.font = "500 17px ui-monospace, SFMono-Regular, Menlo, monospace";
  for (const line of lines) {
    ctx.fillStyle = "#191816";
    ctx.fillText(line, 54, y);
    y += 52;
  }
}

const SCENES = {
  ticket: {
    label: "Support Ticket",
    draw: drawSupportTicketScene,
  },
  invoice: {
    label: "Freelance Invoice",
    draw: drawInvoiceScene,
  },
  incident: {
    label: "Incident Log",
    draw: drawIncidentLogScene,
  },
};

function waitForSettledCheck(controller, timeoutMs = 3000) {
  if (!controller?.getSnapshot || !controller?.subscribe) return Promise.resolve();
  if (controller.getSnapshot()?.state !== "checking") return Promise.resolve();
  return new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      unsub();
      resolve();
    };
    const timer = setTimeout(finish, timeoutMs);
    const unsub = controller.subscribe((snap) => {
      if (snap?.state !== "checking") finish();
    });
  });
}

function buildSafeRedactedTranscript(transcript, spans, regions, filterState) {
  if (!transcript) return "";
  if (!regions.length) return transcript;
  const activeSpans = [];
  for (const reg of regions) {
    if (!isRegionRedacted(reg, filterState)) continue;
    const sp = spans?.[reg.spanIndex];
    if (sp && Number.isFinite(sp.start) && Number.isFinite(sp.end) && sp.end > sp.start) {
      activeSpans.push({ start: sp.start, end: sp.end, type: reg.type || "PII" });
    }
  }
  if (!activeSpans.length) return transcript;
  activeSpans.sort((a, b) => a.start - b.start || b.end - a.end);
  // Deduplicate overlapping spans so offsets stay monotonic
  const merged = [];
  for (const sp of activeSpans) {
    const prev = merged[merged.length - 1];
    if (prev && sp.start < prev.end) {
      if (sp.end > prev.end) prev.end = sp.end;
    } else {
      merged.push({ ...sp });
    }
  }
  let out = "";
  let cursor = 0;
  for (const sp of merged) {
    if (sp.start > cursor) out += transcript.slice(cursor, sp.start);
    out += `[${sp.type}]`;
    cursor = sp.end;
  }
  if (cursor < transcript.length) out += transcript.slice(cursor);
  return out;
}

export function initPrivacyRedactor() {
  const $ = (id) => document.getElementById(id);

  const stageCanvas = $("stageCanvas");
  const stageCtx = stageCanvas.getContext("2d", { willReadFrequently: true });
  const stageFrame = $("stageFrame");
  const fileInput = $("fileInput");
  const uploadBtn = $("uploadBtn");
  const runBtn = $("runBtn");
  const peekBtn = $("peekBtn");
  const exportBtn = $("exportBtn");
  const copySafeBtn = $("copySafeBtn");
  const resetTogglesBtn = $("resetTogglesBtn");
  const padInput = $("padInput");
  const padOut = $("padOut");
  const confInput = $("confInput");
  const confOut = $("confOut");
  const sceneMeta = $("sceneMeta");
  const stageStatus = $("stageStatus");
  const redactProgress = $("redactProgress");
  const groupPills = $("groupPills");
  const auditBody = $("auditBody");
  const auditEmpty = $("auditEmpty");
  const ledgerSummary = $("ledgerSummary");
  const redactionLedger = $("redactionLedger");
  const safeTranscriptPreview = $("safeTranscriptPreview");

  // Offscreen pristine copy of the current document/photo so we can re-render styles & peek non-destructively
  const sourceCanvas = document.createElement("canvas");
  const sourceCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });

  const ocrEngine = new PpOcrEngine();
  let piiEngine = null;

  let ocrReady = false;
  let piiReady = false;
  let ocrLoading = false;
  let piiLoading = false;
  let packBusy = false;
  let running = false;
  let currentSceneKey = "ticket";
  let currentStyle = "blackout"; // "blackout" | "blur" | "pixelate" | "inspect"
  let peeking = false;
  let minConfidence = 0.45;
  let padPx = 4;
  const disabledGroups = new Set();

  let lastOcr = null;
  let lastPii = null;
  let lastTranscript = "";
  let lastSafeTranscript = "";
  let regions = [];

  function setStatus(text, cls = "") {
    stageStatus.textContent = text;
    stageStatus.className = cls ? `status ${cls}` : "status";
  }

  function setInlineProgress(ratio, indeterminate = false) {
    if (!redactProgress) return;
    if (ratio == null) {
      redactProgress.hidden = true;
      redactProgress.value = 0;
      return;
    }
    redactProgress.hidden = false;
    if (indeterminate) {
      redactProgress.removeAttribute("value");
    } else {
      redactProgress.value = Math.max(0, Math.min(100, Math.round(ratio * 100)));
    }
  }

  function updateRunButtonState() {
    const bothReady = ocrReady && piiReady;
    const loadingAny = packBusy || ocrLoading || piiLoading;
    runBtn.disabled = running || loadingAny;
    runBtn.textContent = bothReady
      ? running ? "Scanning…" : "Scan & redact"
      : loadingAny
      ? `Downloading (~${TOTAL_PACK_MB} MB)…`
      : `Download & Redact (~${TOTAL_PACK_MB} MB)`;
    exportBtn.disabled = regions.length === 0 && !lastOcr;
    if (copySafeBtn) copySafeBtn.disabled = !lastSafeTranscript;
    resetTogglesBtn.disabled = regions.length === 0;
  }

  function renderProceduralScene(key) {
    const spec = SCENES[key] || SCENES.ticket;
    currentSceneKey = key;
    const W = 960;
    const H = 600;
    sourceCanvas.width = W;
    sourceCanvas.height = H;
    spec.draw(sourceCtx, W, H);
    stageCanvas.width = W;
    stageCanvas.height = H;
    sceneMeta.textContent = `${spec.label} · ${W} × ${H}`;
    for (const btn of document.querySelectorAll("[data-scene]")) {
      const active = btn.dataset.scene === key;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
    clearAnalysis();
    drawStage();
    if (ocrReady && piiReady) runPipeline();
  }

  async function loadUploadedFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      setStatus("Please choose a valid PNG, JPEG, or WebP image file.", "err");
      return;
    }
    try {
      const bitmap = await createImageBitmap(file);
      const scale = Math.min(1, MAX_UPLOAD_SIDE / Math.max(bitmap.width, bitmap.height));
      const W = Math.max(1, Math.round(bitmap.width * scale));
      const H = Math.max(1, Math.round(bitmap.height * scale));
      sourceCanvas.width = W;
      sourceCanvas.height = H;
      sourceCtx.clearRect(0, 0, W, H);
      sourceCtx.drawImage(bitmap, 0, 0, W, H);
      bitmap.close?.();

      stageCanvas.width = W;
      stageCanvas.height = H;
      currentSceneKey = "upload";
      sceneMeta.textContent = `${file.name} · ${W} × ${H}`;
      for (const btn of document.querySelectorAll("[data-scene]")) {
        btn.classList.remove("active");
        btn.setAttribute("aria-pressed", "false");
      }
      clearAnalysis();
      drawStage();
      if (ocrReady && piiReady) {
        runPipeline();
      } else {
        setStatus(
          "Image loaded locally. Download the local models below to detect and redact sensitive fields.",
        );
      }
    } catch (err) {
      setStatus(`Could not decode uploaded image: ${err?.message || err}`, "err");
    }
  }

  function clearAnalysis() {
    lastOcr = null;
    lastPii = null;
    lastTranscript = "";
    lastSafeTranscript = "";
    regions = [];
    disabledGroups.clear();
    groupPills.replaceChildren();
    auditBody.replaceChildren();
    auditEmpty.hidden = false;
    $("rOcrMs").textContent = "–";
    $("rPiiMs").textContent = "–";
    $("rLines").textContent = "–";
    $("rRedacted").textContent = "0 / 0";
    if (ledgerSummary) ledgerSummary.textContent = "Awaiting local scan";
    if (redactionLedger) delete redactionLedger.dataset.posture;
    if (safeTranscriptPreview) {
      safeTranscriptPreview.textContent =
        "Run a local scan to generate a PII-scrubbed text transcript ready for safe copy.";
    }
    updateRunButtonState();
  }

  function currentFilterState() {
    return { minConfidence, disabledGroups };
  }

  /**
   * Paint the clean source image + active redactions onto `targetCtx` (used both for live preview
   * and for pixel-destructive PNG export!).
   */
  function paintRedactedCanvas(targetCtx, { showOriginal = false, forExport = false } = {}) {
    const W = sourceCanvas.width;
    const H = sourceCanvas.height;
    targetCtx.clearRect(0, 0, W, H);
    targetCtx.drawImage(sourceCanvas, 0, 0);
    if (showOriginal || regions.length === 0) return;

    const filterState = currentFilterState();

    // Optional subtle OCR outlines in inspect mode
    if (!forExport && currentStyle === "inspect" && lastOcr?.lines?.length) {
      targetCtx.save();
      targetCtx.strokeStyle = "rgba(70, 90, 140, 0.35)";
      targetCtx.lineWidth = 1;
      for (const line of lastOcr.lines) {
        const b = line.box;
        targetCtx.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
      }
      targetCtx.restore();
    }

    for (const reg of regions) {
      const active = isRegionRedacted(reg, filterState);
      const r = paddedRect(reg.rect, padPx, W, H);
      const color = GROUPS[reg.group]?.color || "#3b4cca";

      if (!active) {
        if (!forExport) {
          targetCtx.save();
          targetCtx.setLineDash([4, 4]);
          targetCtx.strokeStyle = "rgba(100, 100, 100, 0.55)";
          targetCtx.lineWidth = 1.5;
          targetCtx.strokeRect(r.x, r.y, r.w, r.h);
          targetCtx.restore();
        }
        continue;
      }

      if (currentStyle === "blackout" || (forExport && currentStyle === "inspect")) {
        targetCtx.save();
        targetCtx.fillStyle = "#111111";
        roundRectPath(targetCtx, r.x, r.y, r.w, r.h, 4);
        targetCtx.fill();
        if (!forExport) {
          targetCtx.fillStyle = "#f2efe8";
          targetCtx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
          const tag = reg.type.length > 14 ? reg.type.slice(0, 13) + "…" : reg.type;
          if (r.w >= 44 && r.h >= 16) {
            targetCtx.fillText(tag, r.x + 5, r.y + Math.min(r.h - 4, 13));
          }
        }
        targetCtx.restore();
      } else if (currentStyle === "blur") {
        targetCtx.save();
        roundRectPath(targetCtx, r.x, r.y, r.w, r.h, 4);
        targetCtx.clip();
        targetCtx.filter = "blur(9px)";
        // Draw slightly oversized source slice so blur edges stay opaque
        targetCtx.drawImage(sourceCanvas, 0, 0);
        targetCtx.filter = "none";
        targetCtx.fillStyle = "rgba(20, 20, 24, 0.22)";
        targetCtx.fillRect(r.x, r.y, r.w, r.h);
        targetCtx.restore();
        if (!forExport) {
          targetCtx.strokeStyle = color;
          targetCtx.lineWidth = 1.5;
          targetCtx.strokeRect(r.x, r.y, r.w, r.h);
        }
      } else if (currentStyle === "pixelate") {
        const block = Math.max(7, Math.round(r.h / 2.6));
        const sw = Math.max(1, Math.ceil(r.w / block));
        const sh = Math.max(1, Math.ceil(r.h / block));
        const tiny = document.createElement("canvas");
        tiny.width = sw;
        tiny.height = sh;
        const tctx = tiny.getContext("2d");
        tctx.drawImage(sourceCanvas, r.x, r.y, r.w, r.h, 0, 0, sw, sh);
        targetCtx.save();
        targetCtx.imageSmoothingEnabled = false;
        targetCtx.drawImage(tiny, 0, 0, sw, sh, r.x, r.y, r.w, r.h);
        targetCtx.restore();
        if (!forExport) {
          targetCtx.strokeStyle = color;
          targetCtx.lineWidth = 1.5;
          targetCtx.strokeRect(r.x, r.y, r.w, r.h);
        }
      } else if (currentStyle === "inspect") {
        targetCtx.save();
        targetCtx.fillStyle = color + "33";
        targetCtx.fillRect(r.x, r.y, r.w, r.h);
        targetCtx.strokeStyle = color;
        targetCtx.lineWidth = 2;
        targetCtx.strokeRect(r.x, r.y, r.w, r.h);
        // Pill badge above box
        const label = `${reg.type} ${Math.round(reg.score * 100)}%`;
        targetCtx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        const tw = targetCtx.measureText(label).width + 10;
        const by = Math.max(0, r.y - 18);
        targetCtx.fillStyle = color;
        targetCtx.fillRect(r.x, by, tw, 17);
        targetCtx.fillStyle = "#ffffff";
        targetCtx.fillText(label, r.x + 5, by + 12);
        targetCtx.restore();
      }
    }
  }

  function drawStage() {
    paintRedactedCanvas(stageCtx, { showOriginal: peeking, forExport: false });
  }

  function renderControlsAndAudit() {
    const state = currentFilterState();
    const activeCount = regions.filter((r) => isRegionRedacted(r, state)).length;
    $("rRedacted").textContent = `${activeCount} / ${regions.length}`;

    // Dynamic PII category filter pills
    const summary = summarizeGroups(regions, state);
    groupPills.replaceChildren();
    for (const item of summary) {
      const btn = document.createElement("button");
      btn.type = "button";
      const enabled = !disabledGroups.has(item.group);
      btn.className = `secondary toggle-btn${enabled ? " active" : ""}`;
      btn.setAttribute("aria-pressed", String(enabled));
      const label = GROUPS[item.group]?.label || item.group;
      btn.textContent = `${label} (${item.active}/${item.total})`;
      btn.addEventListener("click", () => {
        if (disabledGroups.has(item.group)) disabledGroups.delete(item.group);
        else disabledGroups.add(item.group);
        drawStage();
        renderControlsAndAudit();
      });
      groupPills.append(btn);
    }

    // Privacy Audit Table
    auditBody.replaceChildren();
    auditEmpty.hidden = regions.length > 0;
    for (const reg of regions) {
      const redacted = isRegionRedacted(reg, state);
      const tr = document.createElement("tr");
      if (redacted) tr.className = "row-redacted";
      tr.title = `Region ${reg.rect.x},${reg.rect.y} (${reg.rect.w}×${reg.rect.h} px)`;

      const tdCat = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = "pii-tag";
      badge.textContent = reg.type;
      tdCat.append(badge);

      const tdVal = document.createElement("td");
      const code = document.createElement("code");
      code.textContent = redacted
        ? "█".repeat(Math.min(18, Math.max(4, reg.text.length)))
        : reg.text;
      code.title = redacted ? "Masked in export; click Unredact to inspect" : reg.text;
      tdVal.append(code);

      const tdConf = document.createElement("td");
      tdConf.textContent = `${Math.round(reg.score * 100)}%`;

      const tdAct = document.createElement("td");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "secondary table-toggle";
      btn.setAttribute("aria-pressed", String(redacted));
      btn.textContent = redacted ? "Unredact" : "Redact";
      btn.addEventListener("click", () => {
        reg.manualOverride = !redacted;
        drawStage();
        renderControlsAndAudit();
      });
      tdAct.append(btn);

      tr.append(tdCat, tdVal, tdConf, tdAct);
      auditBody.append(tr);
    }
    if (ledgerSummary) {
      ledgerSummary.textContent = regions.length
        ? `${activeCount} / ${regions.length} masked`
        : lastOcr
        ? "0 sensitive fields"
        : "Awaiting local scan";
    }
    if (redactionLedger) {
      if (!lastOcr) delete redactionLedger.dataset.posture;
      else if (regions.length === 0 || activeCount === regions.length) {
        redactionLedger.dataset.posture = "sealed";
      } else redactionLedger.dataset.posture = "exposed";
    }
    if (lastTranscript) {
      lastSafeTranscript = buildSafeRedactedTranscript(
        lastTranscript,
        lastPii?.spans || [],
        regions,
        state,
      );
      if (safeTranscriptPreview) safeTranscriptPreview.textContent = lastSafeTranscript;
    } else {
      lastSafeTranscript = "";
    }
    updateRunButtonState();
  }

  async function runPipeline() {
    if (!ocrReady || !piiReady || running) return;
    running = true;
    updateRunButtonState();
    try {
      setStatus("Reading text on device…");
      const bitmap = await createImageBitmap(sourceCanvas);
      const ocrRes = await ocrEngine.recognize(bitmap, {
        detThresh: 0.3,
        boxThresh: 0.5,
        unclipRatio: 1.5,
        minRecScore: 0.3,
      });
      lastOcr = ocrRes;
      $("rOcrMs").textContent = `${ocrRes.totalMs} ms`;
      $("rLines").textContent = `${ocrRes.lines.length}`;

      const { text: transcript, segments } = buildOcrTranscript(ocrRes.lines);
      lastTranscript = transcript;
      if (!transcript.trim()) {
        regions = [];
        lastSafeTranscript = "";
        drawStage();
        renderControlsAndAudit();
        setStatus(
          `OCR finished in ${ocrRes.totalMs} ms — no readable text lines detected on this image.`,
        );
        return;
      }

      setStatus(
        `Read ${ocrRes.lines.length} text lines — scanning for sensitive fields locally…`,
      );
      const piiRes = await piiEngine.detect(transcript);
      lastPii = piiRes;
      $("rPiiMs").textContent = `${piiRes.ms} ms`;

      regions = projectSpansToRegions({
        spans: piiRes.spans,
        segments,
        imgW: sourceCanvas.width,
        imgH: sourceCanvas.height,
        groupOf,
      });

      drawStage();
      renderControlsAndAudit();

      const activeCount = regions.filter((r) => isRegionRedacted(r, currentFilterState())).length;
      setStatus(
        `Masked ${activeCount} of ${regions.length} detected fields locally (${
          ocrRes.totalMs + piiRes.ms
        } ms). Click any box on the image to toggle.`,
        "ok",
      );
    } catch (err) {
      setStatus(`Local scan failed: ${err?.message || err}`, "err");
    } finally {
      running = false;
      updateRunButtonState();
    }
  }

  // ── Shared auto-init model loaders for both stages ────────────────────────────────────────────
  const ocrLoader = createModelLoader({
    mount: $("loader-ocr"),
    group: false,
    label: "PP-OCRv5 Mobile",
    model: OCR_MODEL_INFO,
    load: async (onProgress) => {
      await ocrEngine.load(onProgress);
      return ocrEngine;
    },
    dispose: async () => {
      await ocrEngine.dispose();
    },
    onReady: () => {
      ocrReady = true;
      ocrLoading = false;
      updateRunButtonState();
      if (piiReady) void runPipeline();
      else if (!packBusy) {
        setStatus("Text recognition ready. Download sensitive-field detection to scan.");
      }
    },
    onDispose: () => {
      ocrReady = false;
      ocrLoading = false;
      updateRunButtonState();
    },
    onError: (err) => {
      ocrReady = false;
      ocrLoading = false;
      setInlineProgress(null);
      updateRunButtonState();
      setStatus(`Text recognition model failed to load: ${err?.message || err}`, "err");
    },
  });

  const piiLoader = createModelLoader({
    mount: $("loader-pii"),
    group: false,
    label: "DeBERTa-v3 PII",
    model: PII_MODEL_INFO,
    load: async (onProgress) => {
      if (!piiEngine) piiEngine = new PIIEngine();
      await piiEngine.load(onProgress);
      return piiEngine;
    },
    dispose: async () => {
      if (piiEngine) {
        piiEngine.worker?.terminate?.();
        piiEngine = null;
      }
    },
    onReady: () => {
      piiReady = true;
      piiLoading = false;
      updateRunButtonState();
      if (ocrReady) void runPipeline();
      else if (!packBusy) {
        setStatus("Sensitive-field detection ready. Download text recognition to scan.");
      }
    },
    onDispose: () => {
      piiReady = false;
      piiLoading = false;
      updateRunButtonState();
    },
    onError: (err) => {
      piiReady = false;
      piiLoading = false;
      setInlineProgress(null);
      updateRunButtonState();
      setStatus(`Sensitive-field detection model failed to load: ${err?.message || err}`, "err");
    },
  });

  let packBar = null;
  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    packBar = createModelPack({
      mount: packMount,
      loaders: [ocrLoader, piiLoader],
      title: `Privacy Redactor Models (~${TOTAL_PACK_MB} MB)`,
      description:
        "Downloads and initialises PP-OCRv5 Mobile (21.5 MB) and DeBERTa-v3 PII (143 MB) locally in WebAssembly.",
      tuckIndividual: true,
    });
    packBar.subscribe((snap) => {
      packBusy = snap?.state === "busy";
      if (packBusy) {
        const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
        setInlineProgress(
          pct != null ? pct / 100 : 0,
          snap?.progress?.indeterminate || pct == null,
        );
        if (pct != null) {
          setStatus(`Downloading & initialising local redaction models (${pct}%)…`);
        }
      } else if (!ocrLoading && !piiLoading) {
        setInlineProgress(null);
      }
      updateRunButtonState();
    });
  }

  ocrLoader?.subscribe?.((snap) => {
    ocrLoading = snap?.state === "downloading" || snap?.state === "initialising";
    if (ocrLoading && !packBusy) {
      const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
      setInlineProgress(pct != null ? pct / 100 : 0, pct == null);
    } else if (!ocrLoading && !piiLoading && !packBusy) {
      setInlineProgress(null);
    }
    updateRunButtonState();
  });

  piiLoader?.subscribe?.((snap) => {
    piiLoading = snap?.state === "downloading" || snap?.state === "initialising";
    if (piiLoading && !packBusy) {
      const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
      setInlineProgress(pct != null ? pct / 100 : 0, pct == null);
    } else if (!ocrLoading && !piiLoading && !packBusy) {
      setInlineProgress(null);
    }
    updateRunButtonState();
  });

  // ── UI Event Wiring ───────────────────────────────────────────────────────────────────────────
  for (const btn of document.querySelectorAll("[data-scene]")) {
    btn.addEventListener("click", () => renderProceduralScene(btn.dataset.scene));
  }

  if (uploadBtn) uploadBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) loadUploadedFile(file);
    fileInput.value = "";
  });

  // Drag & drop onto canvas stage
  stageFrame.addEventListener("dragover", (e) => {
    e.preventDefault();
    stageFrame.dataset.dropHover = "true";
  });
  stageFrame.addEventListener("dragleave", () => {
    delete stageFrame.dataset.dropHover;
  });
  stageFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    delete stageFrame.dataset.dropHover;
    const file = e.dataTransfer?.files?.[0];
    if (file) loadUploadedFile(file);
  });

  runBtn.addEventListener("click", async () => {
    if (ocrReady && piiReady) {
      void runPipeline();
      return;
    }
    if (packBar?.triggerPrimaryAction) {
      await waitForSettledCheck(packBar);
      if (ocrReady && piiReady) {
        void runPipeline();
        return;
      }
      setStatus(`Starting local model download (~${TOTAL_PACK_MB} MB, cached for offline reuse)…`);
      setInlineProgress(0, true);
      await packBar.triggerPrimaryAction();
      return;
    }
    await Promise.all([
      ocrLoader?.triggerPrimaryAction?.(),
      piiLoader?.triggerPrimaryAction?.(),
    ]);
  });

  if (copySafeBtn) {
    copySafeBtn.addEventListener("click", async () => {
      if (!lastSafeTranscript) return;
      try {
        await navigator.clipboard.writeText(lastSafeTranscript);
        setStatus("Copied PII-redacted text transcript to clipboard.", "ok");
      } catch {
        setStatus(
          "Clipboard permission unavailable — select and copy from Safe Redacted Text.",
          "err",
        );
      }
    });
  }

  for (const btn of document.querySelectorAll("[data-style]")) {
    btn.addEventListener("click", () => {
      currentStyle = btn.dataset.style;
      for (const b of document.querySelectorAll("[data-style]")) {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", String(active));
      }
      drawStage();
    });
  }

  // Click any box on the canvas to toggle individual redaction on/off
  stageCanvas.addEventListener("click", (e) => {
    if (!regions.length) return;
    const bounds = stageCanvas.getBoundingClientRect();
    const px = ((e.clientX - bounds.left) / bounds.width) * stageCanvas.width;
    const py = ((e.clientY - bounds.top) / bounds.height) * stageCanvas.height;
    const hit = hitTestRegion(regions, px, py, padPx + 4);
    if (!hit) return;
    const currentlyRedacted = isRegionRedacted(hit, currentFilterState());
    hit.manualOverride = !currentlyRedacted;
    drawStage();
    renderControlsAndAudit();
  });

  // Hold-to-peek original (pointer + keyboard accessible toggle)
  const setPeeking = (on) => {
    peeking = on;
    peekBtn.classList.toggle("active", on);
    peekBtn.setAttribute("aria-pressed", String(on));
    drawStage();
  };
  peekBtn.addEventListener("pointerdown", () => setPeeking(true));
  peekBtn.addEventListener("pointerup", () => setPeeking(false));
  peekBtn.addEventListener("pointerleave", () => {
    if (peeking) setPeeking(false);
  });
  peekBtn.addEventListener("keydown", (e) => {
    if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      setPeeking(!peeking);
    }
  });

  padInput.addEventListener("input", () => {
    padPx = Number(padInput.value);
    padOut.textContent = `${padPx} px`;
    drawStage();
  });

  confInput.addEventListener("input", () => {
    minConfidence = Number(confInput.value);
    confOut.textContent = `${Math.round(minConfidence * 100)}%`;
    drawStage();
    renderControlsAndAudit();
  });

  resetTogglesBtn.addEventListener("click", () => {
    disabledGroups.clear();
    for (const r of regions) r.manualOverride = null;
    drawStage();
    renderControlsAndAudit();
  });

  exportBtn.addEventListener("click", () => {
    const outCanvas = document.createElement("canvas");
    outCanvas.width = sourceCanvas.width;
    outCanvas.height = sourceCanvas.height;
    const outCtx = outCanvas.getContext("2d");
    paintRedactedCanvas(outCtx, { showOriginal: false, forExport: true });
    outCanvas.toBlob((blob) => {
      if (!blob) {
        setStatus("Could not encode redacted PNG.", "err");
        return;
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `redacted-${currentSceneKey}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
      setStatus(
        "Exported clean redacted PNG locally — masked pixels are permanently overwritten.",
        "ok",
      );
    }, "image/png");
  });

  // Boot with first synthetic document canvas
  renderProceduralScene("ticket");
}
