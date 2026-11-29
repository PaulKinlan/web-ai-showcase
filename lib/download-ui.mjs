// download-ui.mjs — accessible, low-jitter renderer for a multi-file model download.
//
// Consumes snapshots from lib/download-tracker.mjs and paints a calm, honest download panel:
//   • a high-level PHASE (checking → discovering → downloading → verifying → preparing → ready) — a
//     config reaching 100% never implies the whole model is ready;
//   • a byte-weighted aggregate (real transferred / known-total bytes, or an honest "known so far" /
//     indeterminate state) — never a mean of per-file percentages;
//   • an expandable per-file table (name, state, bytes, per-file bar) — concurrent files update
//     independently; and
//   • real controls only when the action genuinely works (Pause/Resume the resumable prefetch, Discard
//     partials, Retry) plus a storage estimate before a large transfer.
//
// modern-web-guidance consulted (npx -y modern-web-guidance@latest): html (native <progress>,
// <details>/<summary> progressive disclosure, ONE polite live region for phase transitions),
// performance (rAF-coalesced paints; reserved row order ⇒ zero CLS/jitter), safe DOM primitives
// (no raw HTML string injection).

import { formatBytes, PHASE_LABEL } from "./download-tracker.mjs";

export function createDownloadUI({ mount, sizeMB, controls = {} }) {
  const doc = mount.ownerDocument || document;

  const root = doc.createElement("div");
  root.className = "dl-panel";
  root.dataset.phase = "checking";

  const phaseEl = doc.createElement("p");
  phaseEl.className = "dl-phase status";
  phaseEl.setAttribute("role", "status");
  phaseEl.setAttribute("aria-live", "polite");

  const bar = doc.createElement("progress");
  bar.className = "dl-bar";
  bar.setAttribute("max", "100");
  bar.setAttribute("aria-label", "Overall download progress");

  const aggEl = doc.createElement("p");
  aggEl.className = "dl-agg muted";

  const actionsEl = doc.createElement("div");
  actionsEl.className = "dl-actions";

  const filesDetails = doc.createElement("details");
  filesDetails.className = "dl-files";
  filesDetails.hidden = true;

  const filesSummary = doc.createElement("summary");
  filesSummary.textContent = "Show file details";

  const fileList = doc.createElement("div");
  fileList.className = "dl-file-list";
  fileList.setAttribute("role", "group");
  fileList.setAttribute("aria-label", "Per-file download status");
  filesDetails.append(filesSummary, fileList);

  const storageEl = doc.createElement("p");
  storageEl.className = "dl-storage muted";

  root.append(phaseEl, bar, aggEl, actionsEl, filesDetails, storageEl);
  mount.replaceChildren(root);

  let lastPhase = "";
  let raf = 0;
  let pending = null;
  const fileRows = new Map(); // id → {row, state, bytes, bar}

  // Debounce the live-region phase text so a burst of updates isn't announced repeatedly.
  let phaseAnnounceTimer = 0;
  function announcePhase(text) {
    clearTimeout(phaseAnnounceTimer);
    phaseAnnounceTimer = setTimeout(() => {
      phaseEl.textContent = text;
    }, 250);
  }

  function paint(snap) {
    root.dataset.phase = snap.phase;
    const label = PHASE_LABEL[snap.phase] || snap.phase;
    if (snap.phase !== lastPhase) {
      lastPhase = snap.phase;
      announcePhase(label);
    } else if (!phaseEl.textContent) {
      phaseEl.textContent = label;
    }

    const a = snap.aggregate;
    // Aggregate bar: definite % only when we truly have it; else indeterminate (no fake number).
    if (snap.phase === "ready") {
      bar.value = 100;
      bar.removeAttribute("data-indeterminate");
    } else if (a.ratio != null) {
      bar.value = Math.round(a.ratio * 100);
      bar.removeAttribute("data-indeterminate");
    } else {
      bar.removeAttribute("value"); // indeterminate native bar
      bar.setAttribute("data-indeterminate", "true");
    }

    // Honest aggregate text: bytes always; % only if known; "known so far" while the set may grow.
    if (snap.phase === "ready") {
      aggEl.textContent = "";
    } else if (a.runtimeOwned) {
      // A library owns the transfer (WebLLM fraction / MediaPipe indeterminate): show the runtime's own
      // overall % (or an honest "size not reported"), never fabricated per-file byte counts.
      const label = a.runtimeLabel || "model";
      aggEl.textContent = a.ratio != null
        ? `${label} — ${Math.round(a.ratio * 100)}% (downloaded by the runtime)`
        : `${label} — downloading (size not reported by the runtime)`;
    } else if (a.indeterminate) {
      aggEl.textContent = `${formatBytes(a.loadedBytes)} downloaded so far (sizes still resolving)`;
    } else if (a.totalBytes) {
      const pct = a.ratio != null ? ` (${Math.round(a.ratio * 100)}%)` : "";
      const soFar = a.knownSoFar ? " known so far" : "";
      aggEl.textContent = `${formatBytes(a.loadedBytes)} of ${
        formatBytes(a.totalBytes)
      }${soFar}${pct} · ${a.complete}/${a.fileCount} files`;
    } else {
      aggEl.textContent = `${formatBytes(a.loadedBytes)} downloaded`;
    }
    if (a.failed) aggEl.textContent += ` · ${a.failed} failed`;

    // Per-file rows — reserved order (by first-seen); update in place (no reordering ⇒ no jitter).
    filesDetails.hidden = snap.files.length === 0;
    for (const f of snap.files) {
      let r = fileRows.get(f.id);
      if (!r) {
        const row = doc.createElement("div");
        row.className = "dl-file";
        const nameEl = doc.createElement("span");
        nameEl.className = "dl-fname";
        const stateEl = doc.createElement("span");
        stateEl.className = "dl-fstate";
        const bytesEl = doc.createElement("span");
        bytesEl.className = "dl-fbytes";
        const fbEl = doc.createElement("progress");
        fbEl.className = "dl-fbar";
        fbEl.setAttribute("max", "100");
        row.append(nameEl, stateEl, bytesEl, fbEl);
        fileList.append(row);
        r = {
          row,
          name: nameEl,
          st: stateEl,
          by: bytesEl,
          fb: fbEl,
        };
        r.name.textContent = displayName(f.name || f.id);
        fileRows.set(f.id, r);
      }
      r.st.textContent = f.state;
      r.st.dataset.state = f.state;
      r.by.textContent = f.total
        ? `${formatBytes(f.loaded)} / ${formatBytes(f.total)}`
        : formatBytes(f.loaded);
      if (f.state === "complete" || f.state === "cached") {
        r.fb.value = 100;
      } else if (f.ratio != null) {
        r.fb.value = Math.round(f.ratio * 100);
      } else {
        r.fb.removeAttribute("value");
      }
      r.row.dataset.state = f.state;
    }
  }

  return {
    /** Coalesce paints to one animation frame (throttle → no layout jitter, no live-region spam). */
    update(snap) {
      pending = snap;
      if (raf) return;
      raf = requestAnimationFrame(() => {
        raf = 0;
        const s = pending;
        pending = null;
        if (s) paint(s);
      });
    },
    setActions(buttons) {
      actionsEl.replaceChildren();
      for (const b of buttons) {
        if (!b) continue;
        const btn = doc.createElement("button");
        btn.type = "button";
        btn.textContent = b.label;
        if (b.className) btn.className = b.className;
        if (b.disabled) btn.disabled = true;
        if (b.onClick) btn.addEventListener("click", b.onClick);
        actionsEl.append(btn);
      }
    },
    async showStorage() {
      const need = sizeMB ? `Needs ~${sizeMB} MB. ` : "";
      if (need) storageEl.textContent = need; // useful immediately; quota detail is optional.
      try {
        let timer;
        const est = navigator.storage?.estimate
          ? await Promise.race([
            navigator.storage.estimate(),
            new Promise((resolve) => {
              timer = setTimeout(() => resolve(null), 600);
            }),
          ]).finally(() => clearTimeout(timer))
          : null;
        if (est) {
          const free = Math.max(0, (est.quota || 0) - (est.usage || 0));
          storageEl.textContent = `${need}${formatBytes(free)} free of ${formatBytes(est.quota)} (${
            formatBytes(est.usage)
          } used).`;
        }
      } catch { /* estimate unavailable or slow: never block model use */ }
    },
    setStorageMessage(msg) {
      storageEl.textContent = msg;
    },
  };
}

// Path-safe display name (keep the subfolder so "onnx/decoder…" is distinguishable, escape nothing —
// textContent handles it, but trim a huge path for narrow screens).
function displayName(p) {
  const s = String(p);
  return s.length > 48 ? "…" + s.slice(-46) : s;
}
