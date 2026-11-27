// Multi-Model Workflows Hub — pure filter/sort helpers + browser UI controller.
// Pure helpers are exported so unit tests can verify filtering/sorting without a DOM.

export function normalizeBackend(backend = "") {
  const b = String(backend).toLowerCase();
  if (b.includes("webgpu")) return "webgpu";
  if (b.includes("wasm")) return "wasm";
  return b || "wasm";
}

export function filterWorkflows(workflows, state = {}) {
  const query = String(state.q || "").trim().toLowerCase();
  const terms = query ? query.split(/\s+/).filter(Boolean) : [];
  const category = state.category || "all";
  const maxSizeMB = state.maxSizeMB != null ? Number(state.maxSizeMB) : null;
  const backend = state.backend || "all";

  return workflows.filter((wf) => {
    if (category !== "all" && wf.category !== category) return false;
    if (backend !== "all" && normalizeBackend(wf.backend) !== backend) return false;
    if (maxSizeMB != null && Number.isFinite(maxSizeMB)) {
      if (wf.sizeMB == null || Number(wf.sizeMB) > maxSizeMB) return false;
    }
    if (terms.length > 0) {
      const hay = `${wf.title} ${wf.modelName} ${wf.description} ${wf.category} ${wf.modality} ${wf.task} ${wf.slug}`.toLowerCase();
      for (const term of terms) {
        if (!hay.includes(term)) return false;
      }
    }
    return true;
  });
}

export function sortWorkflows(workflows, sortBy = "featured") {
  const copy = [...workflows];
  if (sortBy === "size-asc") {
    copy.sort((a, b) => {
      const sa = a.sizeMB ?? Number.POSITIVE_INFINITY;
      const sb = b.sizeMB ?? Number.POSITIVE_INFINITY;
      if (sa !== sb) return sa - sb;
      return a.title.localeCompare(b.title);
    });
  } else if (sortBy === "title-asc") {
    copy.sort((a, b) => a.title.localeCompare(b.title));
  } else {
    // featured first, then smaller models, then alphabetical
    copy.sort((a, b) => {
      if (Boolean(b.featured) !== Boolean(a.featured)) return b.featured ? 1 : -1;
      return a.title.localeCompare(b.title);
    });
  }
  return copy;
}

export function formatSizeMB(sizeMB) {
  if (sizeMB == null || !Number.isFinite(Number(sizeMB))) return "size varies";
  const n = Number(sizeMB);
  if (n >= 1000) return `${(n / 1000).toFixed(1)} GB`;
  return n < 10 ? `${n} MB` : `${Math.round(n)} MB`;
}

const ALLOWED_BACKENDS = new Set(["all", "webgpu", "wasm"]);
const ALLOWED_SORTS = new Set(["featured", "size-asc", "title-asc"]);
const SAFE_MODEL_HREF_RE = /^\.\.\/models\/[a-z0-9._-]+\/(?:multi-model\/)?$/i;

export function isSafeWorkflowHref(href) {
  return typeof href === "string" && SAFE_MODEL_HREF_RE.test(href);
}

export function sanitizeUrlState(search = "") {
  const params = new URLSearchParams(search);
  const rawMax = params.get("maxMB");
  const parsedMax = rawMax != null && rawMax !== "" ? Number(rawMax) : null;
  const maxSizeMB =
    parsedMax != null && Number.isFinite(parsedMax) && parsedMax > 0 ? parsedMax : null;

  const rawBackend = String(params.get("backend") || "all").toLowerCase();
  const backend = ALLOWED_BACKENDS.has(rawBackend) ? rawBackend : "all";

  const rawSort = String(params.get("sort") || "featured");
  const sort = ALLOWED_SORTS.has(rawSort) ? rawSort : "featured";

  return {
    q: String(params.get("q") || "").slice(0, 200),
    category: String(params.get("cat") || "all"),
    maxSizeMB,
    backend,
    sort,
  };
}

function createWorkflowCard(wf, { isFeatured = false } = {}) {
  const safeHref = isSafeWorkflowHref(wf.href) ? wf.href : "../";
  const safeModelHref = isSafeWorkflowHref(wf.modelHref) ? wf.modelHref : "../";

  const article = document.createElement("article");
  article.className = isFeatured ? "wf-card wf-card-featured" : "wf-card wf-card-deferred";

  const eyebrow = document.createElement("p");
  eyebrow.className = "eyebrow wf-eyebrow";
  eyebrow.textContent = wf.category;

  const h3 = document.createElement("h3");
  const link = document.createElement("a");
  link.href = safeHref;
  link.className = "wf-title-link";
  link.textContent = wf.title;
  h3.append(link);

  const desc = document.createElement("p");
  desc.className = "wf-desc";
  desc.textContent = wf.description;

  const tags = document.createElement("div");
  tags.className = "tags";

  const modelTag = document.createElement("span");
  modelTag.className = "tag";
  modelTag.textContent = wf.modelName;
  tags.append(modelTag);

  const backendTag = document.createElement("span");
  const normBackend = normalizeBackend(wf.backend);
  backendTag.className = normBackend === "webgpu" ? "tag tag-webgpu" : "tag tag-run";
  backendTag.textContent = normBackend === "webgpu" ? "WebGPU" : "WASM";
  tags.append(backendTag);

  const sizeTag = document.createElement("span");
  sizeTag.className = "tag";
  sizeTag.textContent = `~${formatSizeMB(wf.sizeMB)}`;
  tags.append(sizeTag);

  const footer = document.createElement("div");
  footer.className = "wf-card-links";

  const openWorkflow = document.createElement("a");
  openWorkflow.href = safeHref;
  openWorkflow.textContent = "Run workflow →";

  const openModel = document.createElement("a");
  openModel.href = safeModelHref;
  openModel.className = "muted";
  openModel.textContent = "Model page";

  footer.append(openWorkflow, openModel);
  article.append(eyebrow, h3, desc, tags, footer);
  return article;
}

function readStateFromUrl() {
  return sanitizeUrlState(location.search);
}

function writeStateToUrl(state) {
  const params = new URLSearchParams();
  if (state.q.trim()) params.set("q", state.q.trim());
  if (state.category !== "all") params.set("cat", state.category);
  if (state.maxSizeMB != null) params.set("maxMB", String(state.maxSizeMB));
  if (state.backend !== "all") params.set("backend", state.backend);
  if (state.sort && state.sort !== "featured") params.set("sort", state.sort);
  const qs = params.toString();
  const next = qs ? `${location.pathname}?${qs}` : location.pathname;
  history.replaceState(null, "", next);
}

async function initWorkflowsHub() {
  const searchInput = document.getElementById("wf-search");
  const categoryBar = document.getElementById("wf-categories");
  const sizeToggle = document.getElementById("filter-small");
  const webgpuToggle = document.getElementById("filter-webgpu");
  const wasmToggle = document.getElementById("filter-wasm");
  const sortSelect = document.getElementById("wf-sort");
  const clearBtn = document.getElementById("wf-clear");
  const countEl = document.getElementById("wf-count");
  const errorEl = document.getElementById("wf-error");
  const featuredSection = document.getElementById("wf-featured-section");
  const featuredGrid = document.getElementById("wf-featured-grid");
  const grid = document.getElementById("wf-grid");
  const totalStat = document.getElementById("wf-total-stat");

  const state = readStateFromUrl();
  let allWorkflows = [];
  let categories = [];

  function syncControls() {
    searchInput.value = state.q;
    sortSelect.value = state.sort;
    sizeToggle.setAttribute("aria-pressed", String(state.maxSizeMB === 100));
    webgpuToggle.setAttribute("aria-pressed", String(state.backend === "webgpu"));
    wasmToggle.setAttribute("aria-pressed", String(state.backend === "wasm"));

    for (const btn of categoryBar.querySelectorAll("button[data-cat]")) {
      const active = btn.dataset.cat === state.category;
      btn.setAttribute("aria-pressed", String(active));
    }

    const hasFilters =
      state.q.trim().length > 0 ||
      state.category !== "all" ||
      state.maxSizeMB != null ||
      state.backend !== "all";
    clearBtn.hidden = !hasFilters;
    featuredSection.hidden = hasFilters;
  }

  function render() {
    syncControls();
    writeStateToUrl(state);

    const filtered = sortWorkflows(filterWorkflows(allWorkflows, state), state.sort);
    const activeParts = [];
    if (state.category !== "all") activeParts.push(state.category);
    if (state.maxSizeMB === 100) activeParts.push("≤ 100 MB");
    if (state.backend !== "all") activeParts.push(state.backend.toUpperCase());
    if (state.q.trim()) activeParts.push(`“${state.q.trim()}”`);

    countEl.textContent = activeParts.length
      ? `Showing ${filtered.length} of ${allWorkflows.length} multi-model workflows (${activeParts.join(" · ")})`
      : `Showing all ${filtered.length} live multi-model workflows`;

    grid.textContent = "";
    if (filtered.length === 0) {
      const empty = document.createElement("div");
      empty.className = "wf-empty panel";
      const p = document.createElement("p");
      p.textContent = "No multi-model workflows match those filters.";
      const reset = document.createElement("button");
      reset.type = "button";
      reset.className = "secondary";
      reset.textContent = "Reset all filters";
      reset.addEventListener("click", resetFilters);
      empty.append(p, reset);
      grid.append(empty);
      return;
    }

    const frag = document.createDocumentFragment();
    for (const wf of filtered) {
      frag.append(createWorkflowCard(wf, { isFeatured: false }));
    }
    grid.append(frag);
  }

  function resetFilters() {
    state.q = "";
    state.category = "all";
    state.maxSizeMB = null;
    state.backend = "all";
    state.sort = "featured";
    render();
    searchInput.focus();
  }

  function buildCategoryPills() {
    categoryBar.textContent = "";
    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.className = "pill";
    allBtn.dataset.cat = "all";
    allBtn.setAttribute("aria-pressed", String(state.category === "all"));
    allBtn.textContent = `All (${allWorkflows.length})`;
    allBtn.addEventListener("click", () => {
      state.category = "all";
      render();
    });
    categoryBar.append(allBtn);

    for (const cat of categories) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pill";
      btn.dataset.cat = cat.name;
      btn.setAttribute("aria-pressed", String(state.category === cat.name));
      btn.textContent = `${cat.name} (${cat.count})`;
      btn.addEventListener("click", () => {
        state.category = state.category === cat.name ? "all" : cat.name;
        render();
      });
      categoryBar.append(btn);
    }
  }

  function renderFeatured(featuredSlugs) {
    featuredGrid.textContent = "";
    const bySlug = new Map(allWorkflows.map((w) => [w.slug, w]));
    const frag = document.createDocumentFragment();
    for (const slug of featuredSlugs) {
      const wf = bySlug.get(slug);
      if (wf) frag.append(createWorkflowCard(wf, { isFeatured: true }));
    }
    featuredGrid.append(frag);
  }

  searchInput.addEventListener("input", () => {
    state.q = searchInput.value;
    render();
  });

  sizeToggle.addEventListener("click", () => {
    state.maxSizeMB = state.maxSizeMB === 100 ? null : 100;
    render();
  });

  webgpuToggle.addEventListener("click", () => {
    state.backend = state.backend === "webgpu" ? "all" : "webgpu";
    render();
  });

  wasmToggle.addEventListener("click", () => {
    state.backend = state.backend === "wasm" ? "all" : "wasm";
    render();
  });

  sortSelect.addEventListener("change", () => {
    state.sort = sortSelect.value;
    render();
  });

  clearBtn.addEventListener("click", resetFilters);

  try {
    const res = await fetch("./workflows.json");
    if (!res.ok) throw new Error(`HTTP ${res.status} loading workflows.json`);
    const data = await res.json();
    allWorkflows = Array.isArray(data.workflows) ? data.workflows : [];
    categories = Array.isArray(data.categories) ? data.categories : [];
    if (state.category !== "all" && !categories.some((c) => c.name === state.category)) {
      state.category = "all";
    }
    const featuredSlugs = Array.isArray(data.featuredSlugs) ? data.featuredSlugs : [];

    if (totalStat) {
      totalStat.textContent = `${allWorkflows.length} runnable multi-model chains`;
    }
    buildCategoryPills();
    renderFeatured(featuredSlugs);
    render();
  } catch (err) {
    errorEl.hidden = false;
    errorEl.textContent = `Could not load the workflows index: ${err?.message || err}`;
    countEl.textContent = "Unable to load workflows.";
  }
}

if (typeof document !== "undefined") {
  initWorkflowsHub();
}
