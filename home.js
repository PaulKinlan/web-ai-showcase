// home.js — homepage controller: unified global site shell, 4-column capability strip,
// grouped catalogue with stable linkable section fragments, scoped sticky filter/density toolbar,
// and built-only lexical BM25 search (reusing /explore/'s search worker with zero model download).
//
// modern-web-guidance retained + applied (ids):
// - accessibility: semantic landmarks (<header>/<nav>/<main>/<search>), sequential headings, real
//   <label>+<input type=search>, native <a>/<button>, visible focus (styles.css), a SINGLE debounced
//   polite live region for the result count, skip-friendly jump nav, lists for repeated content.
// - css-layout / interactions-in-complex-layouts: logical properties, CSS Grid + Subgrid showcase
//   strip, content-visibility:auto + contain-intrinsic-size + containment fallback for low INP,
//   zero-rebuild Cards|Compact view density switch.
// - search-hidden-content: the "In the pipeline" disclosure stays a native <details> (Find-in-Page +
//   deep-linkable).
//
// ALL search scoring runs in search/worker.js (CLAUDE.md invariant 15). Safe DOM construction only.

import { mountSiteShell } from "./lib/site-shell.js";
import { safeSourceHref } from "./lib/safe-url.js";
import { WorkerClient } from "./lib/worker-protocol.js";
import { listValidationRecords, settleWithin } from "./lib/model-cache.js";
import {
  capabilityGroupsFor,
  filterBuiltModels,
  homepageSearchPayload,
  INTENT_CHIPS,
  matchCachedSlugs,
  normalizeDensity,
  normalizeFilter,
  orderedSections,
  quickFilterLabel,
  readQuery,
  writeQuery,
} from "./home-core.mjs";

const METHOD = { BUILD: "build", SEARCH: "search" };
const CHANNEL = { SEARCH: "search", BUILD: "build" };
const DENSITY_STORAGE_KEY = "webai-home-density";
// Flipped to true in dist/home.js by scripts/build-cloudflare.mjs when models-built.json is emitted.
const HAS_MODELS_BUILT = false; // __MODELS_BUILT_STAMP__
const $ = (id) => document.getElementById(id);

function safeSameOriginHref(rawHref) {
  if (typeof rawHref !== "string") return null;
  const trimmed = rawHref.trim();
  if (!trimmed || /^[a-z][a-z\d+.-]*:/i.test(trimmed) || /^[\\/]{2}/.test(trimmed) || trimmed.includes("\\")) {
    return null;
  }
  const base = document.baseURI || location.href;
  const verified = safeSourceHref(trimmed, base);
  if (!verified) return null;
  try {
    if (new URL(verified).origin !== new URL(base).origin) return null;
  } catch {
    return null;
  }
  return trimmed;
}

function readStoredDensity() {
  try {
    return normalizeDensity(localStorage.getItem(DENSITY_STORAGE_KEY));
  } catch {
    return "cards";
  }
}

function storeDensity(density) {
  try {
    localStorage.setItem(DENSITY_STORAGE_KEY, normalizeDensity(density));
  } catch { /* storage restricted */ }
}

// ── fragment scrolling that CONVERGES despite content-visibility height estimation ─────────────────
function scrollToSection(id) {
  const el = document.getElementById(id);
  if (!el) return;
  const groups = $("catalogue-groups");
  groups?.classList.add("render-all");
  requestAnimationFrame(() => {
    el.scrollIntoView({ block: "start" });
    el.setAttribute("tabindex", "-1");
    el.focus({ preventScroll: true });
    setTimeout(() => groups?.classList.remove("render-all"), 400);
  });
}

// ── build a safe model card (all untrusted text via textContent) ──────────────────────────────────
function card(m) {
  const el = document.createElement("a");
  el.className = "model-card";
  el.href = `models/${encodeURIComponent(m.slug)}/`;
  el.style.viewTransitionName = `card-${m.slug}`;

  const h3 = document.createElement("h3");
  h3.textContent = m.name;
  el.append(h3);

  const blurb = document.createElement("p");
  blurb.className = "muted";
  blurb.textContent = m.blurb || m.task;
  el.append(blurb);

  const tags = document.createElement("div");
  tags.className = "tags";
  const tag = (text, cls) => {
    const s = document.createElement("span");
    s.className = "tag" + (cls ? " " + cls : "");
    s.textContent = text;
    return s;
  };
  if (m.task) tags.append(tag(m.task));
  tags.append(m.backend === "webgpu" ? tag("WebGPU", "tag-webgpu") : tag("WASM"));
  if (m.sizeMB) tags.append(tag(`~${m.sizeMB} MB`));
  tags.append(tag("runnable", "tag-run"));
  el.append(tags);

  if (m.unlocks && !String(m.unlocks).startsWith("TODO")) {
    const p = document.createElement("p");
    p.className = "muted model-unlocks";
    p.style.fontSize = ".82rem";
    const strong = document.createElement("strong");
    strong.textContent = "Unlocks: ";
    p.append(strong, document.createTextNode(m.unlocks));
    el.append(p);
  }
  return el;
}

function strongText(text) {
  const s = document.createElement("strong");
  s.textContent = text;
  return s;
}

const els = {
  eyebrow: $("hero-eyebrow"),
  form: $("search-form"),
  q: $("q"),
  clear: $("q-clear"),
  heroCmdBtn: $("hero-cmd-btn"),
  catQ: $("catalogue-q"),
  catClear: $("catalogue-q-clear"),
  count: $("search-count"),
  catCountPill: $("catalogue-count-pill"),
  catalogue: $("catalogue"),
  densityToggle: $("density-toggle"),
  jump: $("jump"),
  results: $("results"),
  resultList: $("result-list"),
  catalogueView: $("catalogue-view"),
  catalogueGroups: $("catalogue-groups"),
};

let BUILT = [];
let SECTIONS = [];
let CACHED_SLUGS = new Set();
let activeFilter = "all";
let activeDensity = readStoredDensity();
let lastSearchState = null;

// ── View density toggle (Cards | Compact) ─────────────────────────────────────────────────────────
function applyDensity(nextDensity, { persist = true } = {}) {
  activeDensity = normalizeDensity(nextDensity);
  if (els.catalogue) els.catalogue.dataset.density = activeDensity;
  if (els.densityToggle) {
    for (const btn of els.densityToggle.querySelectorAll("button[data-density]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.density === activeDensity));
    }
  }
  if (persist) storeDensity(activeDensity);
}

// ── Unified 4-column Capability Band ──────────────────────────────────────────────────────────────
function chipButton(chip, { withArrow = false } = {}) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "chip";
  const textSpan = document.createElement("span");
  textSpan.textContent = chip.label;
  b.append(textSpan);
  if (withArrow) {
    const arrow = document.createElement("span");
    arrow.className = "chip-arrow";
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = "→";
    b.append(arrow);
  }
  b.addEventListener("click", () => {
    syncSearchInputs(chip.q);
    els.q.focus();
    runSearch(false);
  });
  return b;
}

function renderCapabilities(builtModels = []) {
  const mount = $("chips");
  if (!mount) return;
  const groups = capabilityGroupsFor(builtModels);
  const frag = document.createDocumentFragment();

  for (const group of groups) {
    const article = document.createElement("article");
    article.className = "capability-card";

    const h3 = document.createElement("h3");
    h3.textContent = group.title;
    article.append(h3);

    const blurb = document.createElement("p");
    blurb.className = "capability-blurb";
    blurb.textContent = group.blurb;
    article.append(blurb);

    const ul = document.createElement("ul");
    ul.className = "capability-intents";
    ul.setAttribute("role", "list");
    for (const intent of group.intents) {
      const li = document.createElement("li");
      li.append(chipButton(intent, { withArrow: true }));
      ul.append(li);
    }
    article.append(ul);

    const starterWrap = document.createElement("div");
    starterWrap.className = "capability-starter";
    const a = document.createElement("a");
    a.className = "curated-item";
    if (group.starter) {
      a.href = `models/${encodeURIComponent(group.starter.slug)}/`;
      const left = document.createElement("span");
      left.append(document.createTextNode("Start: "), strongText(group.starter.name));
      const arrow = document.createElement("span");
      arrow.setAttribute("aria-hidden", "true");
      arrow.textContent = "→";
      a.append(left, arrow);
    } else {
      a.href = `#${group.sectionAnchor}`;
      const left = document.createElement("span");
      left.append(document.createTextNode("Browse "), strongText(group.title));
      const arrow = document.createElement("span");
      arrow.setAttribute("aria-hidden", "true");
      arrow.textContent = "↓";
      a.append(left, arrow);
    }
    starterWrap.append(a);
    article.append(starterWrap);

    frag.append(article);
  }
  mount.replaceChildren(frag);
}

// ── Jump pills & grouped sections ─────────────────────────────────────────────────────────────────
function renderJumpAndGroups(modelsToShow) {
  SECTIONS = orderedSections(modelsToShow);
  const searching = Boolean(els.results && !els.results.hidden);

  if (els.catCountPill && BUILT.length > 0) {
    els.catCountPill.textContent = activeFilter === "all"
      ? `${BUILT.length} built`
      : `${modelsToShow.length} of ${BUILT.length}`;
  }

  const jump = els.jump;
  jump.replaceChildren();
  if (SECTIONS.length) {
    const jh = document.createElement("h3");
    jh.className = "jump-title";
    jh.id = "jump-heading";
    jh.textContent = "Jump to modality";
    jump.append(jh);
    const jul = document.createElement("ul");
    jul.className = "jump-list";
    for (const s of SECTIONS) {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = `#${s.id}`;
      a.textContent = `${s.label} (${s.count})`;
      li.append(a);
      jul.append(li);
    }
    jump.append(jul);
    jump.hidden = searching;
  } else {
    jump.hidden = true;
  }

  const groups = els.catalogueGroups;
  groups.replaceChildren();
  if (!modelsToShow.length) {
    const empty = document.createElement("div");
    empty.className = "no-results";
    const p = document.createElement("p");
    const msg = activeFilter === "cached"
      ? "No models are cached on this device yet."
      : `No built demos match ${quickFilterLabel(activeFilter, { cachedCount: CACHED_SLUGS.size })}.`;
    p.append(strongText(msg));
    empty.append(p);
    if (activeFilter === "cached") {
      const p2 = document.createElement("p");
      p2.className = "muted";
      p2.textContent =
        "Open any demo and download its model once — cached models stay on your device for instant offline reuse.";
      empty.append(p2);
      const storageLink = document.createElement("p");
      const a = document.createElement("a");
      a.href = "storage/";
      a.textContent = "Open storage & cache manager →";
      storageLink.append(a);
      empty.append(storageLink);
    }
    const reset = document.createElement("button");
    reset.type = "button";
    reset.className = "secondary";
    reset.textContent = "Show all built demos";
    reset.addEventListener("click", () => applyFilter("all"));
    empty.append(reset);
    groups.append(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const s of SECTIONS) {
    const section = document.createElement("section");
    section.className = "cat-section";
    section.setAttribute("aria-labelledby", s.id);

    const h2 = document.createElement("h2");
    h2.id = s.id;
    h2.className = "cat-heading";
    const permalink = document.createElement("a");
    permalink.className = "permalink";
    permalink.href = `#${s.id}`;
    permalink.textContent = s.label;
    const hash = document.createElement("span");
    hash.className = "permalink-hash";
    hash.setAttribute("aria-hidden", "true");
    hash.textContent = "#";
    permalink.append(hash);
    h2.append(permalink);
    section.append(h2);

    if (s.blurb) {
      const p = document.createElement("p");
      p.className = "muted cat-blurb";
      p.textContent = s.blurb;
      section.append(p);
    }

    const grid = document.createElement("div");
    grid.className = "model-grid";
    for (const m of modelsToShow.filter((x) => (x.modality || "other") === s.key)) {
      grid.append(card(m));
    }
    section.append(grid);
    frag.append(section);
  }
  groups.append(frag);
}

function updateFilterButtons() {
  const wrap = $("quick-filters");
  if (!wrap) return;
  for (const btn of wrap.querySelectorAll("button[data-filter]")) {
    const id = btn.dataset.filter;
    btn.setAttribute("aria-pressed", String(id === activeFilter));
    btn.textContent = quickFilterLabel(id, { cachedCount: CACHED_SLUGS.size });
  }
}

function setSearchStatus(text) {
  if (els.count) els.count.textContent = text;
  const filterStatus = $("filter-status");
  if (filterStatus && els.results && !els.results.hidden) {
    filterStatus.textContent = text;
  }
}

function updateFilterStatus(shownCount) {
  const status = $("filter-status");
  if (!status) return;
  if (els.results && !els.results.hidden) {
    status.textContent = els.count?.textContent || "";
    return;
  }
  if (activeFilter === "all") {
    status.textContent = "";
    return;
  }
  const label = quickFilterLabel(activeFilter, { cachedCount: CACHED_SLUGS.size });
  status.textContent =
    `Showing ${shownCount} of ${BUILT.length} built demo${BUILT.length === 1 ? "" : "s"} (${label}).`;
}

function applyFilter(nextFilter, { updateHistory = true, replaceHistory = false } = {}) {
  activeFilter = normalizeFilter(nextFilter);
  updateFilterButtons();
  if (updateHistory) {
    writeState(els.q.value.trim(), activeFilter, replaceHistory);
  }
  const filtered = filterBuiltModels(BUILT, activeFilter, { cachedSlugs: CACHED_SLUGS });
  renderJumpAndGroups(filtered);
  updateFilterStatus(filtered.length);
  if (!els.results.hidden && lastSearchState) {
    renderResults(lastSearchState.res, lastSearchState.q);
  }
}

function populatePipelineRows(container, allModels) {
  const byTask = new Map();
  for (const m of allModels) {
    const t = byTask.get(m.task) || { built: 0, total: 0, ex: [] };
    t.total++;
    if (m.status === "built") t.built++;
    else if (t.ex.length < 3) t.ex.push(m.hfId);
    byTask.set(m.task, t);
  }
  const frag = document.createDocumentFragment();
  for (const [task, t] of [...byTask.entries()].sort((a, b) => b[1].total - a[1].total)) {
    const row = document.createElement("div");
    row.className = "task-row";
    const left = document.createElement("span");
    left.append(
      strongText(task),
      document.createTextNode(` — ${t.built} built / ${t.total} eligible`),
    );
    const right = document.createElement("span");
    right.className = "ex";
    right.textContent = t.ex.join(", ") + (t.total > t.built + t.ex.length ? " …" : "");
    row.append(left, right);
    frag.append(row);
  }
  container.replaceChildren(frag);
}

// ── render the grouped, linkable catalogue + Band 4 coverage/pipeline ─────────────────────────────
function renderCatalogue({ built, counts, taskCount, allModels }) {
  BUILT = built;
  const totalCount = counts?.total ?? built.length;
  const remainingCount = Math.max(0, totalCount - built.length);
  const tasksTotal = taskCount || new Set(built.map((m) => m.task).filter(Boolean)).size;

  // Keep hero eyebrow & search placeholder dynamically fresh
  if (els.eyebrow) {
    els.eyebrow.textContent = `web ai showcase · ${built.length} built demos · zero servers`;
  }
  if (els.q) {
    els.q.placeholder = `Search ${built.length} built demos…`;
  }

  // Hydrate Band 2 starter links with real built models
  renderCapabilities(built);

  // Reveal progressive-enhancement quick filters and render active subset
  const quickFilters = $("quick-filters");
  if (quickFilters) quickFilters.hidden = false;
  applyFilter(activeFilter, { updateHistory: false });

  // Band 4: Honest coverage denominator meter
  const pct = totalCount ? ((built.length / totalCount) * 100).toFixed(1) : "0.0";
  const cov = $("coverage");
  if (cov) {
    const line = document.createElement("p");
    line.style.margin = "0 0 .35rem";
    line.append(
      strongText(String(built.length)),
      document.createTextNode(" interactive demos built · "),
      strongText(String(totalCount)),
      document.createTextNode(" browser-runnable model families catalogued across "),
      strongText(String(tasksTotal)),
      document.createTextNode(" capability tasks."),
    );
    const bar = document.createElement("div");
    bar.className = "bar";
    const barSpan = document.createElement("span");
    barSpan.style.width = `${Math.max(Number(pct), 1.5)}%`;
    bar.append(barSpan);
    const note = document.createElement("p");
    note.className = "muted";
    note.style.cssText = "font-size:.82rem;margin:0";
    note.textContent =
      `Built ${built.length}/${totalCount} (${pct}%). New model pages ship regularly — the routine keeps closing the gap.`;
    cov.replaceChildren(line, bar, note);
  }

  // Band 4: Pending universe — native <details> (lazy-loads full models.json on open)
  const det = document.createElement("details");
  det.className = "pipeline";
  const sum = document.createElement("summary");
  sum.textContent =
    `In the pipeline — ${remainingCount} more model families across ${tasksTotal} tasks`;
  det.append(sum);
  const body = document.createElement("div");
  body.className = "pipeline-body";
  det.append(body);

  let pipelineLoaded = false;
  let pipelineLoading = false;
  if (Array.isArray(allModels)) {
    populatePipelineRows(body, allModels);
    pipelineLoaded = true;
  } else {
    const hint = document.createElement("p");
    hint.className = "muted";
    hint.style.cssText = "font-size:.85rem;margin:.4rem 0 0";
    hint.textContent = "Open to load the full pipeline breakdown by task.";
    body.append(hint);
    det.addEventListener("toggle", async () => {
      if (!det.open || pipelineLoaded || pipelineLoading) return;
      pipelineLoading = true;
      const loading = document.createElement("p");
      loading.className = "status";
      loading.textContent = "Loading full pipeline breakdown…";
      body.replaceChildren(loading);
      try {
        const res = await fetch("models.json");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        populatePipelineRows(body, data.models || []);
        pipelineLoaded = true;
      } catch (err) {
        const errP = document.createElement("p");
        errP.className = "status err";
        errP.textContent = `Couldn't load the full pipeline: ${err?.message || err}`;
        body.replaceChildren(errP);
      } finally {
        pipelineLoading = false;
      }
    });
  }
  $("pipeline-mount")?.replaceChildren(det);
}

async function loadCatalogueData() {
  if (HAS_MODELS_BUILT) {
    try {
      const res = await fetch("models-built.json");
      if (res.ok) {
        const data = await res.json();
        if (Array.isArray(data?.built) && data?.counts) {
          return {
            built: data.built,
            counts: data.counts,
            taskCount: data.taskCount ??
              new Set(data.built.map((m) => m.task).filter(Boolean)).size,
            allModels: null,
          };
        }
      }
    } catch { /* fall back to models.json if slim payload is unavailable */ }
  }

  const res = await fetch("models.json");
  if (!res.ok) throw new Error(`HTTP ${res.status} loading models.json`);
  const { models = [] } = await res.json();
  const built = models.filter((m) => m.status === "built");
  return {
    built,
    counts: {
      total: models.length,
      built: built.length,
      pending: models.filter((m) => m.status === "pending").length,
      blocked: models.filter((m) => m.status === "blocked").length,
    },
    taskCount: new Set(models.map((m) => m.task).filter(Boolean)).size,
    allModels: models,
  };
}

async function detectCachedModels(builtModels) {
  try {
    const [records, cacheUrls] = await settleWithin(
      Promise.all([
        listValidationRecords().catch(() => []),
        (async () => {
          if (typeof caches === "undefined" || typeof caches.keys !== "function") return [];
          const urls = [];
          try {
            const names = await caches.keys();
            const targetNames = names.filter((n) => !n.startsWith("webai-shell-"));
            for (const name of targetNames) {
              try {
                const cache = await caches.open(name);
                const reqs = await cache.keys();
                for (let i = 0; i < reqs.length; i++) urls.push(reqs[i].url);
              } catch { /* skip unreadable cache */ }
            }
          } catch {
            try {
              const cache = await caches.open("transformers-cache");
              const reqs = await cache.keys();
              for (let i = 0; i < reqs.length; i++) urls.push(reqs[i].url);
            } catch { /* unavailable on restricted origins */ }
          }
          return urls;
        })(),
      ]),
      1500,
      "Local model cache inspection",
    );
    const recordModelIds = Array.isArray(records)
      ? records.map((r) => r?.modelId).filter(Boolean)
      : [];
    return matchCachedSlugs(builtModels, { recordModelIds, cacheUrls });
  } catch {
    return new Set();
  }
}

// ── search: reuse the /explore/ worker for built-only lexical results ─────────────────────────────
let client = null;
let indexReady = false;
let initPromise = null;
let lastSearchAC = null;

function syncSearchInputs(value, source = null) {
  if (els.q && source !== els.q) els.q.value = value;
  if (els.catQ && source !== els.catQ) els.catQ.value = value;
  const hasVal = Boolean(value);
  if (els.clear) els.clear.hidden = !hasVal;
  if (els.catClear) els.catClear.hidden = !hasVal;
}

async function ensureSearch() {
  if (indexReady) return true;
  if (initPromise) return initPromise;
  initPromise = (async () => {
    setSearchStatus("Loading search…");
    client = new WorkerClient({
      url: new URL("./search/worker.js", import.meta.url),
      name: "home-search",
      maxInFlight: 1,
      maxQueue: 4,
    });
    let checksum;
    try {
      const meta = await fetch(new URL("./search/index/meta.json", import.meta.url)).then((r) =>
        r.ok ? r.json() : null
      ).catch(() => null);
      checksum = meta?.checksum;
    } catch { /* build without a checksum hint */ }
    await client.ready;
    await client.request(METHOD.BUILD, { expectChecksum: checksum }, { channel: CHANNEL.BUILD });
    indexReady = true;
    if (!els.q.value.trim()) setSearchStatus("");
    return true;
  })().catch((err) => {
    initPromise = null;
    setSearchStatus(
      `Search unavailable: ${err?.message || err}. Browse the catalogue below.`,
    );
    throw err;
  });
  return initPromise;
}

let searchTimer = null;
function scheduleSearch() {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => runSearch(false), 160);
}

function setMode(searching) {
  els.results.hidden = !searching;
  els.catalogueView.hidden = searching;
  els.catalogueGroups.hidden = searching;
  els.jump.hidden = searching || SECTIONS.length === 0;
  const hasVal = Boolean(els.q.value);
  els.clear.hidden = !hasVal;
  if (els.catClear) els.catClear.hidden = !hasVal;
}

async function runSearch(replaceHistory) {
  const q = els.q.value.trim();
  writeState(q, activeFilter, replaceHistory);

  if (!q) {
    lastSearchState = null;
    setMode(false);
    els.count.textContent = "";
    els.resultList.replaceChildren();
    const filtered = filterBuiltModels(BUILT, activeFilter, { cachedSlugs: CACHED_SLUGS });
    updateFilterStatus(filtered.length);
    return;
  }
  setMode(true);
  updateFilterStatus(0);

  let ok = true;
  try {
    await ensureSearch();
  } catch {
    ok = false;
  }
  if (!ok || !indexReady) return;

  lastSearchAC?.abort();
  const ac = new AbortController();
  lastSearchAC = ac;
  try {
    const { result } = await client.request(
      METHOD.SEARCH,
      homepageSearchPayload(q, { builtCount: BUILT.length }),
      { channel: CHANNEL.SEARCH, signal: ac.signal },
    );
    lastSearchState = { res: result, q };
    renderResults(result, q);
  } catch (err) {
    if (err?.name === "AbortError" || err?.name === "SupersededError") return;
    if (err?.name === "QueueOverflowError") return;
    setSearchStatus(`Search failed: ${err?.message || err}`);
  }
}

function renderResults(res, q) {
  const rawHits = (res.hits || []).filter((h) => h.meta?.status === "built");
  const hits = activeFilter === "all"
    ? rawHits
    : rawHits.filter((h) => {
      const m = h.meta || {};
      const model = {
        slug: h.slug,
        backend: m.backend,
        sizeMB: h.sizeMB ?? m.sizeMB,
      };
      return filterBuiltModels([model], activeFilter, { cachedSlugs: CACHED_SLUGS }).length === 1;
    });
  const total = activeFilter === "all" && typeof res.total === "number" ? res.total : hits.length;
  const shownNote = hits.length < total ? ` (showing first ${hits.length})` : "";
  const filterNote = activeFilter === "all"
    ? ""
    : ` · ${quickFilterLabel(activeFilter, { cachedCount: CACHED_SLUGS.size })}`;
  setSearchStatus(`${total} demo${total === 1 ? "" : "s"} for “${q}”${shownNote}${filterNote}`);

  if (!hits.length) {
    const empty = document.createElement("div");
    empty.className = "no-results";
    const p = document.createElement("p");
    p.append(strongText("No built demos match “"), document.createTextNode(q), strongText("”."));
    empty.append(p);
    const p2 = document.createElement("p");
    p2.className = "muted";
    p2.textContent = "Try a broader phrase or a capability word. Or:";
    empty.append(p2);
    const ul = document.createElement("ul");
    ul.className = "chip-row";
    for (const chip of INTENT_CHIPS.slice(0, 6)) {
      const li = document.createElement("li");
      li.append(chipButton(chip));
      ul.append(li);
    }
    empty.append(ul);
    const explore = document.createElement("p");
    explore.style.marginTop = ".6rem";
    const a = document.createElement("a");
    a.href = `explore/?q=${encodeURIComponent(q)}`;
    a.textContent = "Search all models (including pending) in the explorer →";
    explore.append(a);
    empty.append(explore);
    els.resultList.replaceChildren(empty);
    return;
  }

  const grid = document.createElement("div");
  grid.className = "model-grid";
  for (const h of hits) grid.append(resultCard(h));
  els.resultList.replaceChildren(grid);
}

function resultCard(h) {
  const m = h.meta || {};
  const model = {
    slug: h.slug,
    name: h.name || m.name,
    blurb: m.blurb,
    task: h.task || m.task,
    backend: m.backend,
    sizeMB: h.sizeMB || m.sizeMB,
    unlocks: m.unlocks,
  };
  const el = card(model);
  const safeRoute = safeSameOriginHref(m.demoRoute);
  if (safeRoute) el.href = safeRoute;
  return el;
}

// ── URL <-> state (?q=&filter=) ───────────────────────────────────────────────────────────────────
function writeState(q, filter, replace) {
  const url = location.pathname + writeQuery({ q, filter }) + location.hash;
  const cur = location.pathname + location.search + location.hash;
  if (url === cur) return;
  history[replace ? "replaceState" : "pushState"]({}, "", url);
}

// ── events ────────────────────────────────────────────────────────────────────────────────────────
function clearSearch(focusEl) {
  syncSearchInputs("");
  runSearch(false);
  focusEl?.focus();
}

els.q.addEventListener("input", () => {
  syncSearchInputs(els.q.value, els.q);
  scheduleSearch();
});
els.q.addEventListener("focus", () => {
  ensureSearch().catch(() => {});
}, { once: true });
els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  clearTimeout(searchTimer);
  runSearch(false);
});
els.clear.addEventListener("click", () => clearSearch(els.q));

els.catQ?.addEventListener("input", () => {
  syncSearchInputs(els.catQ.value, els.catQ);
  scheduleSearch();
});
els.catQ?.addEventListener("focus", () => {
  ensureSearch().catch(() => {});
}, { once: true });
els.catQ?.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    clearTimeout(searchTimer);
    runSearch(false);
  }
});
els.catClear?.addEventListener("click", () => clearSearch(els.catQ));

$("quick-filters")?.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-filter]");
  if (!btn) return;
  applyFilter(btn.dataset.filter);
});

els.densityToggle?.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-density]");
  if (!btn) return;
  applyDensity(btn.dataset.density);
});

window.addEventListener("popstate", () => {
  const { q, filter } = readQuery(location.search);
  activeFilter = filter;
  applyFilter(filter, { updateHistory: false });
  syncSearchInputs(q);
  runSearch(true);
  if (!q && location.hash) scrollToSection(location.hash.slice(1));
});

// Intercept in-page modality links (jump nav + permalink headings) so scroll CONVERGES past
// content-visibility height estimation while keeping copyable + back/forward URL fragments.
document.addEventListener("click", (e) => {
  const a = e.target.closest('a[href^="#cat-"]');
  if (!a) return;
  const id = a.getAttribute("href").slice(1);
  if (!document.getElementById(id)) return;
  e.preventDefault();
  if (location.hash.slice(1) !== id) {
    history.pushState(null, "", location.pathname + location.search + "#" + id);
  }
  scrollToSection(id);
});

// ── boot ──────────────────────────────────────────────────────────────────────────────────────────
(async () => {
  const siteShell = mountSiteShell({ active: "home", rootPrefix: "" });
  els.heroCmdBtn?.addEventListener("click", () => siteShell.palette?.open());

  applyDensity(activeDensity, { persist: false });
  renderCapabilities([]);

  const initialState = readQuery(location.search);
  activeFilter = initialState.filter;

  try {
    const catalogue = await loadCatalogueData();
    renderCatalogue(catalogue);
    detectCachedModels(BUILT).then((cached) => {
      CACHED_SLUGS = cached;
      updateFilterButtons();
      if (activeFilter === "cached") {
        applyFilter("cached", { updateHistory: false });
      }
    });
  } catch (e) {
    const p = document.createElement("p");
    p.className = "status err";
    p.textContent = `Couldn't load the catalogue: ${e.message}`;
    els.catalogueGroups.replaceChildren(p);
  }

  // Restore search from ?q= (bookmark/back-forward). A #fragment with no query = catalogue deep link.
  if (initialState.q) {
    syncSearchInputs(initialState.q);
    runSearch(true);
  } else if (location.hash && location.hash.startsWith("#cat-")) {
    scrollToSection(location.hash.slice(1));
  }

  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
})();
