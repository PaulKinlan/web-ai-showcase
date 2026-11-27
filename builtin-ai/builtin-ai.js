// Interactive controller for the Chrome Built-in AI Hub (/builtin-ai/).
// Strictly honest capability probing — never fakes model output when an API is unavailable.

import {
  BUILTIN_AI_APIS,
  CHROME_GENERAL_REQUIREMENTS,
  COMPARISON_ROWS,
  createManagedSession,
  destroySession,
  formatError,
  getApiSpec,
  isAbortError,
  LANGUAGE_OPTIONS,
  probeAllApis,
  probeApi,
  readSessionDiagnostics,
  resolveLanguageModelSampling,
  runApiSession,
} from "./apis.mjs";

const els = {
  probeSummary: document.getElementById("probe-summary"),
  reprobeBtn: document.getElementById("reprobe-btn"),
  capMatrix: document.getElementById("cap-matrix"),
  tablist: document.getElementById("api-tablist"),
  tabpanel: document.getElementById("api-tabpanel"),
  diagAvailabilityBody: document.getElementById("diag-availability-body"),
  diagParams: document.getElementById("diag-params"),
  diagTiming: document.getElementById("diag-timing"),
  diagSparkline: document.getElementById("diag-sparkline"),
  diagDownloadSummary: document.getElementById("diag-download-summary"),
  diagDownloadLog: document.getElementById("diag-download-log"),
  comparisonBody: document.getElementById("comparison-body"),
  snippetsMount: document.getElementById("snippets-mount"),
  copyAnnounce: document.getElementById("copy-announce"),
};

// State per API id — kept in memory so switching tabs preserves inputs, sessions, and outputs.
const state = {
  activeId: "prompt",
  probes: new Map(),
  sessions: new Map(), // apiId -> { session, key, diagnostics, createdMs }
  controllers: new Map(), // apiId -> AbortController
  running: new Map(), // apiId -> boolean
  outputs: new Map(), // apiId -> { kind, text, detections, elapsedMs, firstChunkMs, chunkCount, chunkTimings, charsPerSec, estTokensPerSec, estTokens, streamed }
  errors: new Map(), // apiId -> string | null
  downloadProgress: new Map(), // apiId -> { percent, loaded, total, active }
  downloadLog: [], // global recent downloadprogress events for "See inside"
  formValues: new Map(), // apiId -> object of current user inputs/options
  lastRunApiId: null,
};

// Live DOM refs inside the currently mounted tabpanel so streaming chunks and downloadprogress
// events update strictly in place without tearing down <form>, Stop button focus, or aria-live.
let mountedPanelRefs = null;

const langDisplayNames = (() => {
  try {
    return new Intl.DisplayNames(["en"], { type: "language" });
  } catch {
    return null;
  }
})();

function initDefaultFormValues() {
  for (const api of BUILTIN_AI_APIS) {
    const sample = api.sampleInputs[0] || {};
    if (api.id === "prompt") {
      state.formValues.set(api.id, {
        systemPrompt: sample.systemPrompt || "You are a concise, technically accurate assistant.",
        input: sample.text || "",
        temperature: "",
        topK: "",
      });
    } else if (api.id === "summarizer") {
      state.formValues.set(api.id, {
        type: "key-points",
        format: "markdown",
        length: "short",
        sharedContext: sample.sharedContext || "",
        input: sample.text || "",
      });
    } else if (api.id === "translator") {
      state.formValues.set(api.id, {
        sourceLanguage: sample.sourceLanguage || "en",
        targetLanguage: sample.targetLanguage || "es",
        input: sample.text || "",
      });
    } else if (api.id === "language-detector") {
      state.formValues.set(api.id, {
        input: sample.text || "",
      });
    } else if (api.id === "writer") {
      state.formValues.set(api.id, {
        tone: "neutral",
        format: "plain-text",
        length: "short",
        sharedContext: sample.sharedContext || "",
        input: sample.text || "",
      });
    } else if (api.id === "rewriter") {
      state.formValues.set(api.id, {
        tone: "more-formal",
        format: "as-is",
        length: "shorter",
        sharedContext: sample.sharedContext || "",
        input: sample.text || "",
      });
    }
  }
}

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "className") node.className = v;
    else if (k === "textContent") node.textContent = v;
    else if (k === "dataset") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (k in node && !k.startsWith("aria-") && k !== "role" && k !== "for") {
      node[k] = v;
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function stateLabel(availability) {
  switch (availability) {
    case "available":
      return "available";
    case "downloadable":
      return "downloadable";
    case "downloading":
      return "downloading";
    case "unavailable":
      return "unavailable";
    case "missing":
      return "not in browser";
    case "error":
      return "probe error";
    default:
      return "checking";
  }
}

function makeStatePill(availability) {
  return el("span", {
    className: "state-pill",
    dataset: { state: availability || "checking" },
    textContent: stateLabel(availability),
  });
}

function renderComparisonTable() {
  els.comparisonBody.replaceChildren();
  for (const row of COMPARISON_ROWS) {
    els.comparisonBody.append(
      el(
        "tr",
        {},
        el("th", { scope: "row", textContent: row.dimension }),
        el("td", { textContent: row.builtin }),
        el("td", { textContent: row.bundled }),
      ),
    );
  }
}

function renderAllSnippets() {
  els.snippetsMount.replaceChildren();
  for (const api of BUILTIN_AI_APIS) {
    const copyBtn = el("button", {
      type: "button",
      className: "secondary copy-btn",
      textContent: "Copy snippet",
      onClick: () => copySnippet(api.snippet, copyBtn, api.name),
    });
    const card = el(
      "article",
      { className: "snippet-card" },
      el(
        "div",
        { className: "snippet-head" },
        el("h3", { textContent: `${api.name} (${api.globalName})` }),
        copyBtn,
      ),
      el("pre", {}, el("code", { textContent: api.snippet })),
    );
    els.snippetsMount.append(card);
  }
}

async function copySnippet(text, button, label) {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.append(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    const prev = button.textContent;
    button.textContent = "Copied!";
    els.copyAnnounce.textContent = `Copied ${label} code snippet to clipboard.`;
    setTimeout(() => {
      button.textContent = prev;
    }, 1800);
  } catch (err) {
    els.copyAnnounce.textContent = `Could not copy ${label} snippet: ${formatError(err)}`;
  }
}

function renderCapabilityMatrix() {
  const existing = els.capMatrix.querySelectorAll(".cap-card");
  if (existing.length === BUILTIN_AI_APIS.length) {
    BUILTIN_AI_APIS.forEach((api, idx) => {
      const card = existing[idx];
      const probe = state.probes.get(api.id);
      const availability = probe ? probe.availability : "checking";
      if (state.activeId === api.id) card.setAttribute("aria-current", "true");
      else card.removeAttribute("aria-current");
      const pill = card.querySelector(".state-pill");
      if (pill) {
        pill.dataset.state = availability;
        pill.textContent = stateLabel(availability);
      }
    });
    return;
  }

  els.capMatrix.replaceChildren();
  for (const api of BUILTIN_AI_APIS) {
    const probe = state.probes.get(api.id);
    const availability = probe ? probe.availability : "checking";
    const isSelected = state.activeId === api.id;
    const card = el(
      "button",
      {
        type: "button",
        className: "cap-card",
        "aria-current": isSelected ? "true" : null,
        onClick: () => selectApi(api.id, { focusPanel: false }),
      },
      el(
        "div",
        { className: "cap-card-head" },
        el("span", { className: "cap-card-title", textContent: api.name }),
        makeStatePill(availability),
      ),
      el("span", { className: "cap-card-ctor", textContent: `globalThis.${api.globalName}` }),
      el("span", { className: "cap-card-desc", textContent: api.summary }),
    );
    els.capMatrix.append(el("li", {}, card));
  }
}

function renderTablist() {
  const existing = els.tablist.querySelectorAll('[role="tab"]');
  if (existing.length === BUILTIN_AI_APIS.length) {
    BUILTIN_AI_APIS.forEach((api, idx) => {
      const btn = existing[idx];
      const probe = state.probes.get(api.id);
      const availability = probe ? probe.availability : "checking";
      const selected = state.activeId === api.id;
      btn.setAttribute("aria-selected", selected ? "true" : "false");
      btn.setAttribute("tabindex", selected ? "0" : "-1");
      btn.dataset.state = availability;
    });
    return;
  }

  els.tablist.replaceChildren();
  BUILTIN_AI_APIS.forEach((api, idx) => {
    const probe = state.probes.get(api.id);
    const availability = probe ? probe.availability : "checking";
    const selected = state.activeId === api.id;
    const btn = el(
      "button",
      {
        id: `tab-${api.id}`,
        type: "button",
        role: "tab",
        className: "tab-btn",
        "aria-selected": selected ? "true" : "false",
        "aria-controls": "api-tabpanel",
        tabindex: selected ? "0" : "-1",
        dataset: { apiId: api.id, state: availability },
        onClick: () => selectApi(api.id),
        onKeydown: (e) => handleTabKeydown(e, idx),
      },
      el("span", { className: "tab-dot", "aria-hidden": "true" }),
      el("span", { textContent: api.shortName }),
    );
    els.tablist.append(btn);
  });
}

function handleTabKeydown(event, index) {
  const count = BUILTIN_AI_APIS.length;
  let next = null;
  if (event.key === "ArrowRight") next = (index + 1) % count;
  else if (event.key === "ArrowLeft") next = (index - 1 + count) % count;
  else if (event.key === "Home") next = 0;
  else if (event.key === "End") next = count - 1;
  if (next === null) return;
  event.preventDefault();
  const nextApi = BUILTIN_AI_APIS[next];
  selectApi(nextApi.id);
  const nextTab = document.getElementById(`tab-${nextApi.id}`);
  if (nextTab) nextTab.focus();
}

function selectApi(apiId, { focusPanel = false } = {}) {
  if (!getApiSpec(apiId)) return;
  state.activeId = apiId;
  els.tabpanel.setAttribute("aria-labelledby", `tab-${apiId}`);
  renderCapabilityMatrix();
  renderTablist();
  renderActivePanel();
  renderDiagnostics();
  if (focusPanel) els.tabpanel.focus();
}

function renderFallbackCards(api) {
  return el(
    "ul",
    { className: "fallback-grid", role: "list" },
    api.fallbacks.map((fb) =>
      el(
        "li",
        {},
        el(
          "a",
          {
            className: "fallback-card",
            href: `../models/${fb.slug}/`,
          },
          el("span", { className: "fallback-name", textContent: `${fb.name} →` }),
          el(
            "div",
            { className: "tags" },
            el("span", { className: "tag", textContent: fb.task }),
            el("span", {
              className: fb.backend === "webgpu" ? "tag tag-webgpu" : "tag tag-run",
              textContent: fb.backend.toUpperCase(),
            }),
            el("span", { className: "tag", textContent: `~${fb.sizeMB} MB` }),
          ),
          el("span", { className: "fallback-why", textContent: fb.why }),
        ),
      )
    ),
  );
}

function renderUnavailableCallout(api, probe) {
  const reasonText = probe?.error
    ? probe.error
    : probe?.rawAvailability !== null && probe?.rawAvailability !== undefined
    ? `${api.globalName}.availability() returned "${probe.rawAvailability}" on this browser/device.`
    : `${api.globalName} is not currently available on this browser/device.`;

  const flagItems = [
    `Enable ${api.chromeFlag} in Chrome and relaunch.`,
    ...api.secondaryFlags.map(
      (f) => `Also check ${f} (set to Enabled BypassPerfRequirement only for local testing).`,
    ),
    ...CHROME_GENERAL_REQUIREMENTS,
  ];

  return el(
    "div",
    { className: "callout bad" },
    el("p", {
      className: "callout-title",
      textContent: `${api.name} is not available in this browser right now`,
    }),
    el("p", { textContent: reasonText }),
    el("p", {
      textContent:
        "No synthetic or canned output is shown here. To enable Chrome Built-in AI on a supported desktop:",
    }),
    el(
      "ul",
      {},
      flagItems.map((item) => el("li", { textContent: item })),
    ),
    el("p", {
      textContent:
        "Want to run this capability locally right now in any browser? Open one of the verified cross-browser WASM / WebGPU demos built on webai.show:",
    }),
    renderFallbackCards(api),
  );
}

function renderDownloadableCallout(api, probe) {
  const isDownloading = probe.availability === "downloading";
  return el(
    "div",
    { className: "callout warn" },
    el("p", {
      className: "callout-title",
      textContent: isDownloading
        ? `${api.globalName} weights are currently downloading in Chrome`
        : `${api.globalName} is supported on this device (browser download required)`,
    }),
    el("p", {
      textContent: isDownloading
        ? "Chrome is downloading the on-device model. Click the action button below to attach a monitor listener and run once ready."
        : "Chrome requires an explicit user gesture to start the browser-managed download. Click the button below to trigger create({ monitor }) and watch real downloadprogress events.",
    }),
  );
}

function buildApiControls(api, vals, probe) {
  const disabled = !probe || !probe.canCreate;
  const controls = [];

  if (api.id === "prompt") {
    const params = probe?.params;
    const tempPlaceholder = params && params.defaultTemperature !== null
      ? `default ${params.defaultTemperature} (max ${params.maxTemperature ?? "?"})`
      : "browser default";
    const topKPlaceholder = params && params.defaultTopK !== null
      ? `default ${params.defaultTopK} (max ${params.maxTopK ?? "?"})`
      : "browser default";

    controls.push(
      el(
        "div",
        { className: "field" },
        el("label", { for: "prompt-system", textContent: "System prompt (initialPrompts)" }),
        el("input", {
          id: "prompt-system",
          type: "text",
          value: vals.systemPrompt,
          disabled,
          onInput: (e) => {
            vals.systemPrompt = e.target.value;
          },
        }),
      ),
      el(
        "div",
        { className: "control-grid" },
        el(
          "div",
          { className: "field" },
          el("label", { for: "prompt-temp", textContent: "Temperature (optional)" }),
          el("input", {
            id: "prompt-temp",
            type: "number",
            step: "0.1",
            min: "0",
            max: params?.maxTemperature ? String(params.maxTemperature) : "2",
            placeholder: tempPlaceholder,
            value: vals.temperature,
            disabled,
            onInput: (e) => {
              vals.temperature = e.target.value;
            },
          }),
        ),
        el(
          "div",
          { className: "field" },
          el("label", { for: "prompt-topk", textContent: "Top-K (optional)" }),
          el("input", {
            id: "prompt-topk",
            type: "number",
            step: "1",
            min: "1",
            max: params?.maxTopK ? String(params.maxTopK) : "128",
            placeholder: topKPlaceholder,
            value: vals.topK,
            disabled,
            onInput: (e) => {
              vals.topK = e.target.value;
            },
          }),
        ),
      ),
    );
  } else if (api.id === "summarizer") {
    controls.push(
      el(
        "div",
        { className: "control-grid" },
        makeSelectField(
          "sum-type",
          "Summary type",
          vals.type,
          [
            ["key-points", "key-points (bullets)"],
            ["tldr", "tldr (short paragraph)"],
            ["teaser", "teaser"],
            ["headline", "headline"],
          ],
          disabled,
          (v) => {
            vals.type = v;
          },
        ),
        makeSelectField(
          "sum-format",
          "Format",
          vals.format,
          [
            ["markdown", "markdown"],
            ["plain-text", "plain-text"],
          ],
          disabled,
          (v) => {
            vals.format = v;
          },
        ),
        makeSelectField(
          "sum-length",
          "Length",
          vals.length,
          [
            ["short", "short"],
            ["medium", "medium"],
            ["long", "long"],
          ],
          disabled,
          (v) => {
            vals.length = v;
          },
        ),
      ),
      el(
        "div",
        { className: "field" },
        el("label", { for: "sum-context", textContent: "Shared context (optional)" }),
        el("input", {
          id: "sum-context",
          type: "text",
          value: vals.sharedContext,
          disabled,
          onInput: (e) => {
            vals.sharedContext = e.target.value;
          },
        }),
      ),
    );
  } else if (api.id === "translator") {
    const langOpts = LANGUAGE_OPTIONS.map((o) => [o.code, o.label]);
    controls.push(
      el(
        "div",
        { className: "control-grid" },
        makeSelectField(
          "tr-source",
          "Source language",
          vals.sourceLanguage,
          langOpts,
          false,
          async (v) => {
            vals.sourceLanguage = v;
            await reprobeTranslatorPair();
          },
        ),
        makeSelectField(
          "tr-target",
          "Target language",
          vals.targetLanguage,
          langOpts,
          false,
          async (v) => {
            vals.targetLanguage = v;
            await reprobeTranslatorPair();
          },
        ),
        el(
          "div",
          { className: "swap-wrap" },
          el("button", {
            type: "button",
            className: "secondary",
            textContent: "⇄ Swap pair",
            onClick: async () => {
              const prev = vals.sourceLanguage;
              vals.sourceLanguage = vals.targetLanguage;
              vals.targetLanguage = prev;
              await reprobeTranslatorPair();
            },
          }),
        ),
      ),
    );
  } else if (api.id === "writer") {
    controls.push(
      el(
        "div",
        { className: "control-grid" },
        makeSelectField(
          "wr-tone",
          "Tone",
          vals.tone,
          [
            ["formal", "formal"],
            ["neutral", "neutral"],
            ["casual", "casual"],
          ],
          disabled,
          (v) => {
            vals.tone = v;
          },
        ),
        makeSelectField(
          "wr-format",
          "Format",
          vals.format,
          [
            ["plain-text", "plain-text"],
            ["markdown", "markdown"],
          ],
          disabled,
          (v) => {
            vals.format = v;
          },
        ),
        makeSelectField(
          "wr-length",
          "Length",
          vals.length,
          [
            ["short", "short"],
            ["medium", "medium"],
            ["long", "long"],
          ],
          disabled,
          (v) => {
            vals.length = v;
          },
        ),
      ),
      el(
        "div",
        { className: "field" },
        el("label", { for: "wr-context", textContent: "Shared context (optional)" }),
        el("input", {
          id: "wr-context",
          type: "text",
          value: vals.sharedContext,
          disabled,
          onInput: (e) => {
            vals.sharedContext = e.target.value;
          },
        }),
      ),
    );
  } else if (api.id === "rewriter") {
    controls.push(
      el(
        "div",
        { className: "control-grid" },
        makeSelectField(
          "rw-tone",
          "Tone shift",
          vals.tone,
          [
            ["more-formal", "more-formal"],
            ["as-is", "as-is"],
            ["more-casual", "more-casual"],
          ],
          disabled,
          (v) => {
            vals.tone = v;
          },
        ),
        makeSelectField(
          "rw-format",
          "Format",
          vals.format,
          [
            ["as-is", "as-is"],
            ["markdown", "markdown"],
            ["plain-text", "plain-text"],
          ],
          disabled,
          (v) => {
            vals.format = v;
          },
        ),
        makeSelectField(
          "rw-length",
          "Length shift",
          vals.length,
          [
            ["shorter", "shorter"],
            ["as-is", "as-is"],
            ["longer", "longer"],
          ],
          disabled,
          (v) => {
            vals.length = v;
          },
        ),
      ),
      el(
        "div",
        { className: "field" },
        el("label", { for: "rw-context", textContent: "Shared context (optional)" }),
        el("input", {
          id: "rw-context",
          type: "text",
          value: vals.sharedContext,
          disabled,
          onInput: (e) => {
            vals.sharedContext = e.target.value;
          },
        }),
      ),
    );
  }

  return controls;
}

function makeSelectField(id, labelText, currentValue, options, disabled, onChange) {
  const select = el(
    "select",
    {
      id,
      disabled,
      onChange: (e) => onChange(e.target.value),
    },
    options.map(([value, label]) =>
      el("option", { value, selected: value === currentValue, textContent: label })
    ),
  );
  return el(
    "div",
    { className: "field" },
    el("label", { for: id, textContent: labelText }),
    select,
  );
}

function formatOutputMetrics(out, isRunning) {
  const metrics = [];
  if (out) {
    metrics.push(`elapsed: ${out.elapsedMs} ms`);
    if (out.firstChunkMs !== null && out.firstChunkMs !== undefined) {
      metrics.push(`first chunk: ${out.firstChunkMs} ms`);
    }
    if (out.kind === "text") {
      metrics.push(`chunks: ${out.chunkCount}`);
      if (out.charsPerSec !== null) metrics.push(`${out.charsPerSec} chars/s`);
      if (out.estTokensPerSec !== null) metrics.push(`~${out.estTokensPerSec} tok/s (est.)`);
      metrics.push(out.streamed ? "mode: streaming" : "mode: single-shot");
    } else if (out.kind === "detections") {
      metrics.push(`languages ranked: ${out.detections.length}`);
    }
  } else if (isRunning) {
    metrics.push("Running on-device…");
  }
  return metrics;
}

function renderOutputArea(api) {
  const out = state.outputs.get(api.id);
  const isRunning = Boolean(state.running.get(api.id));
  const metrics = formatOutputMetrics(out, isRunning);

  const telemetryStrip = el(
    "div",
    { className: "telemetry-strip" },
    metrics.map((m) => el("span", { textContent: m })),
  );

  const body = el("div", {
    className: "output-body",
    "aria-live": "polite",
    "aria-busy": isRunning ? "true" : "false",
  });

  if (!out) {
    body.dataset.empty = "true";
    body.textContent = isRunning
      ? "Waiting for first chunk from browser model…"
      : "Live model output will appear here after you run a real on-device request.";
  } else if (out.kind === "detections") {
    if (!out.detections.length) {
      body.dataset.empty = "true";
      body.textContent = "LanguageDetector returned an empty detection list.";
    } else {
      const list = el("ul", { className: "detect-list", role: "list" });
      for (const item of out.detections.slice(0, 6)) {
        const pct = Math.round(item.confidence * 1000) / 10;
        const human = langDisplayNames && item.detectedLanguage !== "und"
          ? (() => {
            try {
              return langDisplayNames.of(item.detectedLanguage);
            } catch {
              return null;
            }
          })()
          : null;
        const label = human ? `${human} (${item.detectedLanguage})` : item.detectedLanguage;
        const barFill = el("div", { className: "detect-bar-fill" });
        barFill.style.width = `${Math.max(1, Math.min(100, pct))}%`;
        list.append(
          el(
            "li",
            { className: "detect-row" },
            el("span", { textContent: label }),
            el("span", { className: "status", textContent: `${pct.toFixed(1)}%` }),
            el("div", { className: "detect-bar-track" }, barFill),
          ),
        );
      }
      body.append(list);
    }
  } else {
    body.textContent = out.text || (isRunning ? "Streaming…" : "(empty response)");
  }

  const panel = el(
    "div",
    { className: "output-panel" },
    el(
      "div",
      { className: "output-head" },
      el("span", { className: "output-title", textContent: "Live on-device output" }),
      telemetryStrip,
    ),
    body,
  );
  return { panel, telemetryStrip, outputBody: body };
}

function updateDownloadProgressInPlace(apiId) {
  if (!mountedPanelRefs || mountedPanelRefs.apiId !== apiId) return;
  const dlProg = state.downloadProgress.get(apiId);
  const active = Boolean(dlProg && dlProg.active);
  mountedPanelRefs.progressBox.hidden = !active;
  if (active) {
    mountedPanelRefs.progressLabel.textContent = `Browser model download: ${
      dlProg.percent.toFixed(1)
    }% (${dlProg.loaded} / ${dlProg.total})`;
    mountedPanelRefs.progressBar.value = dlProg.percent;
  }
}

function updateStreamingOutputInPlace(apiId) {
  if (!mountedPanelRefs || mountedPanelRefs.apiId !== apiId) return;
  const out = state.outputs.get(apiId);
  const isRunning = Boolean(state.running.get(apiId));
  if (!out) return;

  const metrics = formatOutputMetrics(out, isRunning);
  mountedPanelRefs.telemetryStrip.replaceChildren(
    ...metrics.map((m) => el("span", { textContent: m })),
  );
  mountedPanelRefs.outputBody.setAttribute("aria-busy", isRunning ? "true" : "false");
  delete mountedPanelRefs.outputBody.dataset.empty;
  mountedPanelRefs.outputBody.textContent = out.text ||
    (isRunning ? "Streaming…" : "(empty response)");
}

function renderActivePanel() {
  const api = getApiSpec(state.activeId);
  if (!api) return;
  const probe = state.probes.get(api.id);
  const vals = state.formValues.get(api.id);
  const isRunning = Boolean(state.running.get(api.id));
  const activeSession = state.sessions.get(api.id);
  const errText = state.errors.get(api.id);
  const dlProg = state.downloadProgress.get(api.id);
  const canRun = Boolean(probe && probe.canCreate);

  const head = el(
    "div",
    { className: "api-head" },
    el(
      "div",
      {},
      el("h3", { textContent: `${api.name} — ${api.globalName}` }),
      el("p", { textContent: `${api.modelClass} · ${api.chromeStatus}` }),
    ),
    el(
      "div",
      { className: "tags" },
      makeStatePill(probe?.availability),
      el("a", {
        className: "tag",
        href: api.docsUrl,
        target: "_blank",
        rel: "noopener",
        textContent: "Chrome docs ↗",
      }),
    ),
  );

  const children = [head];

  if (probe && !probe.canCreate) {
    children.push(renderUnavailableCallout(api, probe));
  } else if (
    probe && (probe.availability === "downloadable" || probe.availability === "downloading")
  ) {
    children.push(renderDownloadableCallout(api, probe));
  }

  // Controls + input form
  const sampleRow = el(
    "div",
    { className: "sample-row" },
    el("span", { className: "sample-label", textContent: "Load sample input:" }),
    api.sampleInputs.map((sample) =>
      el("button", {
        type: "button",
        className: "chip-btn",
        textContent: sample.label,
        onClick: async () => {
          vals.input = sample.text;
          if (sample.systemPrompt !== undefined) vals.systemPrompt = sample.systemPrompt;
          if (sample.sharedContext !== undefined) vals.sharedContext = sample.sharedContext;
          if (sample.sourceLanguage && sample.targetLanguage) {
            vals.sourceLanguage = sample.sourceLanguage;
            vals.targetLanguage = sample.targetLanguage;
            await reprobeTranslatorPair();
            return;
          }
          renderActivePanel();
        },
      })
    ),
  );

  const inputLabel = api.id === "prompt"
    ? "Prompt"
    : api.id === "writer"
    ? "Writing prompt"
    : api.id === "rewriter"
    ? "Draft text to rewrite"
    : api.id === "summarizer"
    ? "Text to summarize"
    : api.id === "translator"
    ? "Text to translate"
    : "Text for language detection";

  const textarea = el("textarea", {
    id: `input-${api.id}`,
    value: vals.input,
    disabled: !canRun,
    onInput: (e) => {
      vals.input = e.target.value;
    },
  });

  const runBtnLabel = isRunning
    ? "Running…"
    : !canRun
    ? `${api.globalName} unavailable on this device`
    : probe.availability === "downloadable"
    ? `Download & run ${api.shortName}`
    : `Run ${api.shortName}`;

  const runBtn = el("button", {
    type: "submit",
    disabled: !canRun || isRunning,
    textContent: runBtnLabel,
  });

  const abortBtn = el("button", {
    type: "button",
    className: "secondary",
    disabled: !isRunning,
    textContent: "Stop (Abort)",
    onClick: () => abortApiRun(api.id),
  });

  const destroyBtn = el("button", {
    type: "button",
    className: "secondary",
    disabled: !activeSession || isRunning,
    textContent: activeSession ? "Destroy session" : "No active session",
    onClick: () => destroyApiSession(api.id),
  });

  const clearBtn = el("button", {
    type: "button",
    className: "secondary",
    disabled: isRunning || (!state.outputs.get(api.id) && !errText),
    textContent: "Clear output",
    onClick: () => {
      state.outputs.delete(api.id);
      state.errors.delete(api.id);
      renderActivePanel();
      renderDiagnostics();
    },
  });

  const form = el(
    "form",
    {
      onSubmit: (e) => {
        e.preventDefault();
        executeApiRun(api.id);
      },
    },
    ...buildApiControls(api, vals, probe),
    sampleRow,
    el(
      "div",
      { className: "field" },
      el("label", { for: `input-${api.id}`, textContent: inputLabel }),
      textarea,
    ),
    el("div", { className: "action-row" }, runBtn, abortBtn, destroyBtn, clearBtn),
  );
  children.push(form);

  const progressLabel = el("p", {
    className: "status",
    textContent: dlProg && dlProg.active
      ? `Browser model download: ${dlProg.percent.toFixed(1)}% (${dlProg.loaded} / ${dlProg.total})`
      : "",
  });
  const progressBar = el("progress", {
    value: dlProg && dlProg.active ? dlProg.percent : 0,
    max: 100,
  });
  const progressBox = el(
    "div",
    {
      className: "progress-box",
      role: "status",
      "aria-live": "polite",
      hidden: !(dlProg && dlProg.active),
    },
    progressLabel,
    progressBar,
  );
  children.push(progressBox);

  if (errText) {
    children.push(
      el("p", {
        className: "status err",
        role: "alert",
        textContent: errText,
      }),
    );
  }

  const outputArea = renderOutputArea(api);
  children.push(outputArea.panel);

  // Always show verified cross-browser equivalents when the API is available too
  if (canRun) {
    children.push(
      el("h3", { textContent: "Cross-browser WASM / WebGPU equivalents on webai.show" }),
      el("p", {
        className: "muted",
        textContent:
          "Need this task to work on Safari, Firefox, mobile, or pinned checkpoints? Try these live models:",
      }),
      renderFallbackCards(api),
    );
  }

  els.tabpanel.replaceChildren(...children);
  mountedPanelRefs = {
    apiId: api.id,
    progressBox,
    progressLabel,
    progressBar,
    telemetryStrip: outputArea.telemetryStrip,
    outputBody: outputArea.outputBody,
  };
}

function buildCreateOptions(api, vals, probe) {
  if (api.id === "prompt") {
    const opts = {
      expectedInputs: [{ type: "text", languages: ["en"] }],
      expectedOutputs: [{ type: "text", languages: ["en"] }],
    };
    if (vals.systemPrompt && vals.systemPrompt.trim()) {
      opts.initialPrompts = [{ role: "system", content: vals.systemPrompt.trim() }];
    }
    Object.assign(
      opts,
      resolveLanguageModelSampling({
        temperature: vals.temperature,
        topK: vals.topK,
        params: probe?.params,
      }),
    );
    return opts;
  }
  if (api.id === "summarizer") {
    return {
      type: vals.type,
      format: vals.format,
      length: vals.length,
      sharedContext: vals.sharedContext.trim() || undefined,
    };
  }
  if (api.id === "translator") {
    return {
      sourceLanguage: vals.sourceLanguage,
      targetLanguage: vals.targetLanguage,
    };
  }
  if (api.id === "language-detector") {
    return {};
  }
  if (api.id === "writer" || api.id === "rewriter") {
    return {
      tone: vals.tone,
      format: vals.format,
      length: vals.length,
      sharedContext: vals.sharedContext.trim() || undefined,
    };
  }
  return {};
}

async function executeApiRun(apiId) {
  const api = getApiSpec(apiId);
  const probe = state.probes.get(apiId);
  if (!api || !probe || !probe.canCreate) return;
  if (state.running.get(apiId)) return;

  const vals = state.formValues.get(apiId);
  const input = String(vals.input || "").trim();
  if (!input) {
    state.errors.set(apiId, "Enter some text before running the model.");
    renderActivePanel();
    return;
  }

  const controller = new AbortController();
  state.controllers.set(apiId, controller);
  state.running.set(apiId, true);
  state.errors.set(apiId, null);
  state.lastRunApiId = apiId;
  renderActivePanel();

  try {
    const createOptions = buildCreateOptions(api, vals, probe);
    const sessionKey = JSON.stringify(createOptions);
    let managed = state.sessions.get(apiId);

    if (!managed || managed.key !== sessionKey) {
      if (managed) {
        destroySession(managed.session);
        state.sessions.delete(apiId);
      }
      managed = await createManagedSession(apiId, {
        createOptions,
        signal: controller.signal,
        onDownloadProgress: (rec) => {
          state.downloadProgress.set(apiId, { ...rec, active: true });
          state.downloadLog.unshift({ apiId, globalName: api.globalName, ...rec });
          if (state.downloadLog.length > 40) state.downloadLog.length = 40;
          if (state.activeId === apiId) updateDownloadProgressInPlace(apiId);
          renderDownloadLogDiagnostics();
        },
      });
      managed.key = sessionKey;
      state.sessions.set(apiId, managed);
      state.downloadProgress.set(apiId, { percent: 100, loaded: 1, total: 1, active: false });
      if (state.activeId === apiId) updateDownloadProgressInPlace(apiId);
      // Refresh probe state after successful creation (e.g. downloadable -> available).
      const updated = await probeApi(apiId, {
        options: apiId === "translator"
          ? { sourceLanguage: vals.sourceLanguage, targetLanguage: vals.targetLanguage }
          : undefined,
      });
      state.probes.set(apiId, updated);
      renderCapabilityMatrix();
      renderTablist();
    }

    const result = await runApiSession(apiId, managed.session, {
      input,
      signal: controller.signal,
      onChunk: ({ text, chunkIndex, elapsedMs, firstChunkMs }) => {
        const seconds = elapsedMs > 0 ? elapsedMs / 1000 : 0;
        const estTokens = text.length > 0 ? Math.max(1, Math.round(text.length / 4)) : 0;
        state.outputs.set(apiId, {
          kind: "text",
          streamed: true,
          text,
          detections: null,
          elapsedMs,
          firstChunkMs,
          chunkCount: chunkIndex + 1,
          chunkTimings: [],
          totalChars: text.length,
          estTokens,
          charsPerSec: seconds > 0 ? Math.round((text.length / seconds) * 10) / 10 : null,
          estTokensPerSec: seconds > 0 ? Math.round((estTokens / seconds) * 10) / 10 : null,
        });
        if (state.activeId === apiId) updateStreamingOutputInPlace(apiId);
      },
    });

    managed.diagnostics = result.diagnostics || readSessionDiagnostics(managed.session);
    state.outputs.set(apiId, result);
  } catch (err) {
    if (isAbortError(err)) {
      state.errors.set(apiId, "Request aborted by user.");
    } else {
      state.errors.set(apiId, `Execution failed: ${formatError(err)}`);
    }
  } finally {
    state.running.set(apiId, false);
    state.controllers.delete(apiId);
    const dl = state.downloadProgress.get(apiId);
    if (dl) dl.active = false;
    renderActivePanel();
    renderDiagnostics();
  }
}

function abortApiRun(apiId) {
  const controller = state.controllers.get(apiId);
  if (controller) controller.abort();
}

function destroyApiSession(apiId) {
  const managed = state.sessions.get(apiId);
  if (!managed) return;
  const res = destroySession(managed.session);
  state.sessions.delete(apiId);
  if (res.error) {
    state.errors.set(apiId, `Session destroy reported an error: ${res.error}`);
  }
  renderActivePanel();
  renderDiagnostics();
}

async function reprobeTranslatorPair() {
  const vals = state.formValues.get("translator");
  const probe = await probeApi("translator", {
    options: {
      sourceLanguage: vals.sourceLanguage,
      targetLanguage: vals.targetLanguage,
    },
  });
  state.probes.set("translator", probe);
  renderCapabilityMatrix();
  renderTablist();
  if (state.activeId === "translator") renderActivePanel();
  renderDiagnostics();
}

function renderDiagnostics() {
  // 1. Raw availability table
  els.diagAvailabilityBody.replaceChildren();
  for (const api of BUILTIN_AI_APIS) {
    const p = state.probes.get(api.id);
    els.diagAvailabilityBody.append(
      el(
        "tr",
        {},
        el("th", { scope: "row", textContent: api.name }),
        el("td", {}, el("code", { textContent: api.globalName })),
        el("td", {}, el("code", { textContent: p ? String(p.rawAvailability ?? "null") : "…" })),
        el("td", {}, makeStatePill(p?.availability)),
        el("td", { textContent: p ? (p.legacyPresent ? "present" : "absent") : "…" }),
        el("td", { textContent: p ? `${p.durationMs} ms` : "…" }),
      ),
    );
  }

  // 2. LanguageModel.params() & active session quota
  const promptProbe = state.probes.get("prompt");
  const activeSession = state.sessions.get(state.activeId);
  const diag = activeSession?.diagnostics || readSessionDiagnostics(activeSession?.session);
  const kvRows = [];

  if (promptProbe?.params) {
    kvRows.push(
      ["LanguageModel.defaultTopK", String(promptProbe.params.defaultTopK ?? "—")],
      ["LanguageModel.maxTopK", String(promptProbe.params.maxTopK ?? "—")],
      ["LanguageModel.defaultTemperature", String(promptProbe.params.defaultTemperature ?? "—")],
      ["LanguageModel.maxTemperature", String(promptProbe.params.maxTemperature ?? "—")],
    );
  } else {
    kvRows.push(["LanguageModel.params()", "Not exposed on this browser"]);
  }

  if (diag) {
    kvRows.push(
      ["Active tab session", `${activeSession.globalName} (${activeSession.createdMs} ms create)`],
      [
        "inputUsage / inputQuota",
        diag.inputUsage !== null || diag.inputQuota !== null
          ? `${diag.inputUsage ?? "?"} / ${diag.inputQuota ?? "?"} tokens`
          : "Not reported by this API",
      ],
    );
    if (diag.usageRatio !== null) {
      kvRows.push(["Quota utilization", `${Math.round(diag.usageRatio * 1000) / 10}%`]);
    }
  } else {
    kvRows.push(["Active tab session", "None created yet"]);
  }

  els.diagParams.replaceChildren();
  for (const [k, v] of kvRows) {
    els.diagParams.append(el("dt", { textContent: k }), el("dd", { textContent: v }));
  }

  // 3. Streaming chunk timing & sparkline
  const targetOut = state.outputs.get(state.activeId) ||
    (state.lastRunApiId ? state.outputs.get(state.lastRunApiId) : null);
  els.diagTiming.replaceChildren();
  els.diagSparkline.replaceChildren();

  if (!targetOut) {
    els.diagTiming.append(
      el("dt", { textContent: "Status" }),
      el("dd", { textContent: "No live run recorded yet." }),
    );
    els.diagSparkline.setAttribute(
      "aria-label",
      "Streaming chunk timing chart — no chunks recorded yet",
    );
  } else {
    const timingRows = [
      ["First chunk (TTFT)", `${targetOut.firstChunkMs} ms`],
      ["Total elapsed", `${targetOut.elapsedMs} ms`],
      ["Chunks received", String(targetOut.chunkCount)],
      ["Chars / sec", targetOut.charsPerSec !== null ? String(targetOut.charsPerSec) : "—"],
      [
        "Est. tokens / sec",
        targetOut.estTokensPerSec !== null ? `~${targetOut.estTokensPerSec}` : "—",
      ],
    ];
    for (const [k, v] of timingRows) {
      els.diagTiming.append(el("dt", { textContent: k }), el("dd", { textContent: v }));
    }

    const timings = targetOut.chunkTimings || [];
    if (timings.length > 0) {
      const deltas = timings.map((t, i) =>
        i === 0 ? t.elapsedMs : Math.max(0.5, t.elapsedMs - timings[i - 1].elapsedMs)
      );
      const maxDelta = Math.max(...deltas, 1);
      for (const d of deltas.slice(-48)) {
        const bar = el("span", {
          className: "spark-bar",
          title: `${Math.round(d * 10) / 10} ms`,
        });
        bar.style.height = `${Math.max(12, Math.round((d / maxDelta) * 100))}%`;
        els.diagSparkline.append(bar);
      }
      els.diagSparkline.setAttribute(
        "aria-label",
        `Streaming chunk timing chart showing ${deltas.length} chunks, peak gap ${
          Math.round(maxDelta)
        } ms`,
      );
    }
  }

  // 4. Download monitor log
  renderDownloadLogDiagnostics();
}

function renderDownloadLogDiagnostics() {
  els.diagDownloadLog.replaceChildren();
  if (state.downloadLog.length === 0) {
    els.diagDownloadSummary.textContent =
      "No monitor downloadprogress events recorded in this session.";
  } else {
    els.diagDownloadSummary.textContent =
      `${state.downloadLog.length} downloadprogress event(s) recorded.`;
    for (const ev of state.downloadLog.slice(0, 20)) {
      els.diagDownloadLog.append(
        el("li", {
          textContent: `[${ev.elapsedMs}ms] ${ev.globalName}: ${
            ev.percent.toFixed(1)
          }% (${ev.loaded}/${ev.total})`,
        }),
      );
    }
  }
}

async function runFullProbe() {
  els.reprobeBtn.disabled = true;
  els.probeSummary.className = "status";
  els.probeSummary.textContent = "Probing all 6 Chrome Built-in AI APIs…";

  const trVals = state.formValues.get("translator");
  const { results, summary } = await probeAllApis({
    translatorPair: trVals
      ? { sourceLanguage: trVals.sourceLanguage, targetLanguage: trVals.targetLanguage }
      : undefined,
  });

  for (const r of results) {
    state.probes.set(r.id, r);
  }

  const readyCount = summary.available + summary.downloadable + summary.downloading;
  if (readyCount === summary.total) {
    els.probeSummary.className = "status ok";
    els.probeSummary.textContent =
      `${summary.available} available immediately, ${summary.downloadable} downloadable, ${summary.downloading} downloading (${summary.total}/${summary.total} supported on this browser).`;
  } else if (readyCount > 0) {
    els.probeSummary.className = "status";
    els.probeSummary.textContent =
      `${summary.available} available, ${summary.downloadable} downloadable, ${summary.unavailable} unavailable, ${summary.missing} not exposed in this browser.`;
  } else {
    els.probeSummary.className = "status err";
    els.probeSummary.textContent =
      `0 of ${summary.total} Chrome Built-in AI APIs are runnable on this browser/device (${summary.unavailable} unavailable, ${summary.missing} not exposed). Use the cross-browser WASM/WebGPU models linked below.`;
  }

  els.reprobeBtn.disabled = false;
  renderCapabilityMatrix();
  renderTablist();
  renderActivePanel();
  renderDiagnostics();
}

// Cleanup sessions cleanly if the visitor navigates away.
window.addEventListener("pagehide", () => {
  for (const controller of state.controllers.values()) controller.abort();
  for (const managed of state.sessions.values()) destroySession(managed.session);
  state.sessions.clear();
});

els.reprobeBtn.addEventListener("click", () => {
  runFullProbe();
});

initDefaultFormValues();
renderComparisonTable();
renderAllSnippets();
renderCapabilityMatrix();
renderTablist();
renderActivePanel();
runFullProbe();
