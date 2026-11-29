// admin/admin.js — Protected Newsletter, Cron Digest & Ideas Admin Dashboard.
// Safe DOM creation only (no innerHTML); sandboxed <iframe srcdoc> for HTML email preview.

const SVG_NS = "http://www.w3.org/2000/svg";

const state = {
  subStatus: "all",
  subQuery: "",
  subOffset: 0,
  subLimit: 25,
  ideaStatus: "all",
  previewTab: "html",
};

function setStatus(el, msg, tone = "") {
  if (!el) return;
  el.textContent = msg;
  if (tone) el.dataset.tone = tone;
  else delete el.dataset.tone;
}

function formatDate(iso) {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString(undefined, {
      dateStyle: "medium",
      timeStyle: "short",
    });
  } catch {
    return String(iso);
  }
}

function safeHttpHref(raw) {
  try {
    const u = new URL(raw);
    if (u.protocol === "https:" || u.protocol === "http:") return u.href;
  } catch {
    /* ignore */
  }
  return null;
}

function makePill(text, tone = "") {
  const span = document.createElement("span");
  span.className = tone === "good"
    ? "tag tag-run"
    : tone === "accent"
    ? "tag tag-webgpu"
    : tone === "warn"
    ? "tag tag-flag"
    : "tag";
  span.textContent = text;
  return span;
}

function statusTone(status) {
  if (status === "active" || status === "sent" || status === "built") return "good";
  if (status === "pending" || status === "planned" || status === "skipped_rate_limit") {
    return "warn";
  }
  if (status === "failed" || status === "unsubscribed" || status === "bounced") return "accent";
  return "";
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    credentials: "same-origin",
    ...options,
    headers: {
      ...(options.body ? { "Content-Type": "application/json" } : {}),
      ...(options.headers || {}),
    },
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function renderKpis(overview) {
  const container = document.getElementById("kpi-grid");
  if (!container) return;
  const subs = overview.subscribers || {};
  const ideas = overview.ideas || {};
  const diff = overview.pendingDiff || {};
  const counts = diff.counts || {};

  const diffLabel = diff.error
    ? "Feed unavailable"
    : diff.isInitialBaseline
    ? "Needs initial seed"
    : `+${counts.newShowcases || 0} showcases · +${counts.newModels || 0} models`;

  const cards = [
    {
      label: "Active Subscribers",
      value: String(subs.active ?? 0),
      sub: `${subs.total ?? 0} total records`,
    },
    {
      label: "Pending Double Opt-In",
      value: String(subs.pending ?? 0),
      sub: "Awaiting confirmation click",
    },
    {
      label: "Unsubscribed",
      value: String(subs.unsubscribed ?? 0),
      sub: "Instant 1-click opt-outs",
    },
    {
      label: "Demo Ideas Inbox",
      value: String(ideas.new ?? 0),
      sub: `${ideas.total ?? 0} total (${ideas.planned ?? 0} planned)`,
    },
    { label: "Pending Catalog Diff", value: diff.hasChanges ? "Ready" : "Quiet", sub: diffLabel },
  ];

  const nodes = cards.map((c) => {
    const card = document.createElement("div");
    card.className = "kpi-card";
    const lbl = document.createElement("p");
    lbl.className = "kpi-label";
    lbl.textContent = c.label;
    const val = document.createElement("p");
    val.className = "kpi-value";
    val.textContent = c.value;
    const sub = document.createElement("p");
    sub.className = "kpi-sub";
    sub.textContent = c.sub;
    card.append(lbl, val, sub);
    return card;
  });

  container.replaceChildren(...nodes);
}

function renderTimeseriesChart(timeseries = []) {
  const wrap = document.getElementById("timeseries-chart");
  if (!wrap) return;

  if (!Array.isArray(timeseries) || timeseries.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No subscriber activity recorded in the last 30 days yet.";
    wrap.replaceChildren(empty);
    return;
  }

  const width = 560;
  const height = 180;
  const padX = 28;
  const padY = 18;
  const plotW = width - padX * 2;
  const plotH = height - padY * 2;
  const maxVal = Math.max(
    1,
    ...timeseries.map((d) => Math.max(d.signups || 0, d.unsubscribes || 0)),
  );

  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "chart-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "30-day subscriber signups and unsubscribes bar chart");

  const titleEl = document.createElementNS(SVG_NS, "title");
  titleEl.textContent = "30-day subscriber signups and unsubscribes";
  svg.append(titleEl);

  // Baseline axis
  const axis = document.createElementNS(SVG_NS, "line");
  axis.setAttribute("x1", String(padX));
  axis.setAttribute("x2", String(width - padX));
  axis.setAttribute("y1", String(height - padY));
  axis.setAttribute("y2", String(height - padY));
  axis.setAttribute("stroke", "currentColor");
  axis.setAttribute("stroke-opacity", "0.25");
  svg.append(axis);

  const slotW = plotW / timeseries.length;
  const barW = Math.max(4, Math.min(18, slotW * 0.36));

  timeseries.forEach((d, idx) => {
    const xBase = padX + idx * slotW + slotW * 0.15;
    const sH = ((d.signups || 0) / maxVal) * plotH;
    const uH = ((d.unsubscribes || 0) / maxVal) * plotH;

    if (sH > 0) {
      const rect = document.createElementNS(SVG_NS, "rect");
      rect.setAttribute("x", xBase.toFixed(1));
      rect.setAttribute("y", (height - padY - sH).toFixed(1));
      rect.setAttribute("width", barW.toFixed(1));
      rect.setAttribute("height", sH.toFixed(1));
      rect.setAttribute("rx", "2");
      rect.setAttribute("fill", "var(--accent)");
      const tip = document.createElementNS(SVG_NS, "title");
      tip.textContent = `${d.day}: ${d.signups} signup(s)`;
      rect.append(tip);
      svg.append(rect);
    }

    if (uH > 0) {
      const rect = document.createElementNS(SVG_NS, "rect");
      rect.setAttribute("x", (xBase + barW + 2).toFixed(1));
      rect.setAttribute("y", (height - padY - uH).toFixed(1));
      rect.setAttribute("width", barW.toFixed(1));
      rect.setAttribute("height", uH.toFixed(1));
      rect.setAttribute("rx", "2");
      rect.setAttribute("fill", "var(--bad)");
      const tip = document.createElementNS(SVG_NS, "title");
      tip.textContent = `${d.day}: ${d.unsubscribes} unsubscribe(s)`;
      rect.append(tip);
      svg.append(rect);
    }
  });

  wrap.replaceChildren(svg);
}

function renderSources(sources = []) {
  const list = document.getElementById("sources-list");
  if (!list) return;
  if (!sources.length) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "No subscriber sources recorded yet.";
    list.replaceChildren(li);
    return;
  }
  const nodes = sources.map((s) => {
    const li = document.createElement("li");
    li.className = "source-row";
    const name = document.createElement("span");
    name.textContent = s.source || "unknown";
    const count = document.createElement("strong");
    count.textContent = String(s.count ?? 0);
    li.append(name, count);
    return li;
  });
  list.replaceChildren(...nodes);
}

function renderIssuesTable(issues = []) {
  const tbody = document.getElementById("issues-tbody");
  if (!tbody) return;
  if (!issues.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 6;
    td.className = "muted";
    td.textContent = "No digest runs recorded yet.";
    tr.append(td);
    tbody.replaceChildren(tr);
    return;
  }
  const rows = issues.map((iss) => {
    const tr = document.createElement("tr");

    const cNum = document.createElement("td");
    cNum.textContent = `#${iss.issue_number} (${iss.week_key})`;

    const cSubject = document.createElement("td");
    cSubject.textContent = iss.subject || "—";

    const cStatus = document.createElement("td");
    cStatus.append(makePill(iss.status, statusTone(iss.status)));

    const cDiff = document.createElement("td");
    cDiff.textContent = `+${iss.new_showcases_count || 0} showcases / +${
      iss.new_models_count || 0
    } models / ~${iss.updated_count || 0}`;

    const cSent = document.createElement("td");
    cSent.textContent = `${iss.sent_count || 0} / ${iss.recipient_count || 0}` +
      (iss.failed_count ? ` (${iss.failed_count} failed)` : "");

    const cWhen = document.createElement("td");
    cWhen.textContent = `${iss.trigger_source} · ${formatDate(iss.sent_at || iss.created_at)}`;

    tr.append(cNum, cSubject, cStatus, cDiff, cSent, cWhen);
    return tr;
  });
  tbody.replaceChildren(...rows);
}

async function loadOverview() {
  const data = await apiJson("/api/admin/overview");
  renderKpis(data);
  renderTimeseriesChart(data.timeseries || []);
  renderSources(data.sources || []);
  renderIssuesTable(data.recentIssues || []);
}

async function loadDigestPreview() {
  const metaEl = document.getElementById("digest-preview-meta");
  const frame = document.getElementById("digest-preview-frame");
  const textEl = document.getElementById("digest-preview-text");
  if (!metaEl || !frame || !textEl) return;

  metaEl.textContent = "Rendering live diff…";
  try {
    const data = await apiJson("/api/admin/issues/preview");
    const baselineNote = data.isInitialBaseline
      ? "Initial catalog unseeded — showing sample highlight (click Seed Catalog Baseline before first cron)."
      : data.hasChanges
      ? `Pending diff: +${data.counts?.newShowcases || 0} showcases, +${
        data.counts?.newModels || 0
      } models, ~${data.counts?.updated || 0} updated`
      : "No new changes since last digest — showing fallback sample preview.";

    metaEl.textContent = `${data.subject} · ${baselineNote}`;
    let previewHtml = data.html || "";
    if (location.origin !== "https://webai.show") {
      previewHtml = previewHtml.replaceAll("https://webai.show/", `${location.origin}/`);
    }
    frame.srcdoc = previewHtml;
    textEl.textContent = data.text || "";
    return true;
  } catch (err) {
    metaEl.textContent = err.message;
    throw err;
  }
}

async function loadSubscribers() {
  const tbody = document.getElementById("subs-tbody");
  const pageInfo = document.getElementById("subs-page-info");
  const prevBtn = document.getElementById("subs-prev");
  const nextBtn = document.getElementById("subs-next");
  const csvLink = document.getElementById("subs-csv-link");
  if (!tbody) return;

  const params = new URLSearchParams({
    status: state.subStatus,
    q: state.subQuery,
    limit: String(state.subLimit),
    offset: String(state.subOffset),
  });
  if (csvLink) {
    const csvParams = new URLSearchParams({ status: state.subStatus, q: state.subQuery });
    csvLink.href = `/api/admin/subscribers.csv?${csvParams.toString()}`;
  }

  const data = await apiJson(`/api/admin/subscribers?${params.toString()}`);
  const subs = data.subscribers || [];
  const total = Number(data.total || 0);

  if (!subs.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "muted";
    td.textContent = "No matching subscribers.";
    tr.append(td);
    tbody.replaceChildren(tr);
  } else {
    const rows = subs.map((s) => {
      const tr = document.createElement("tr");
      const cEmail = document.createElement("td");
      cEmail.textContent = s.email;
      const cName = document.createElement("td");
      cName.textContent = s.name || "—";
      const cStatus = document.createElement("td");
      cStatus.append(makePill(s.status, statusTone(s.status)));
      const cSource = document.createElement("td");
      cSource.textContent = s.source || "—";
      const cDate = document.createElement("td");
      cDate.textContent = formatDate(s.confirmed_at || s.subscribed_at);
      tr.append(cEmail, cName, cStatus, cSource, cDate);
      return tr;
    });
    tbody.replaceChildren(...rows);
  }

  if (pageInfo) {
    const from = total === 0 ? 0 : state.subOffset + 1;
    const to = Math.min(total, state.subOffset + subs.length);
    pageInfo.textContent = `Showing ${from}–${to} of ${total}`;
  }
  if (prevBtn) prevBtn.disabled = state.subOffset <= 0;
  if (nextBtn) nextBtn.disabled = state.subOffset + subs.length >= total;
}

async function loadIdeas() {
  const list = document.getElementById("ideas-list");
  if (!list) return;

  const params = new URLSearchParams({ status: state.ideaStatus, limit: "50", offset: "0" });
  const data = await apiJson(`/api/admin/ideas?${params.toString()}`);
  const ideas = data.ideas || [];

  if (!ideas.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "No demo ideas in this view yet.";
    list.replaceChildren(p);
    return;
  }

  const nodes = ideas.map((idea) => {
    const card = document.createElement("article");
    card.className = "idea-item";

    const head = document.createElement("div");
    head.className = "idea-meta";
    head.append(
      makePill(idea.source, idea.source === "email" ? "accent" : "neutral"),
      makePill(idea.status, statusTone(idea.status)),
    );
    const sender = document.createElement("span");
    sender.textContent = [idea.from_name, idea.from_email].filter(Boolean).join(" · ") ||
      "Web visitor";
    const when = document.createElement("span");
    when.textContent = formatDate(idea.received_at);
    head.append(sender, when);

    const h3 = document.createElement("h3");
    h3.style.margin = "0";
    h3.textContent = idea.subject || "(no subject)";

    const bodyPre = document.createElement("pre");
    bodyPre.className = "idea-body-pre";
    bodyPre.textContent = idea.body_text || "";

    card.append(head, h3, bodyPre);

    const urls = Array.isArray(idea.extractedUrls) ? idea.extractedUrls : [];
    if (urls.length > 0) {
      const linksRow = document.createElement("div");
      linksRow.className = "idea-links";
      for (const u of urls) {
        const href = safeHttpHref(u.url);
        if (!href) continue;
        const a = document.createElement("a");
        a.href = href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = `${u.kind || "link"}: ${href}`;
        linksRow.append(a);
      }
      if (linksRow.children.length > 0) card.append(linksRow);
    }

    const controls = document.createElement("div");
    controls.className = "idea-controls";

    const statusField = document.createElement("div");
    statusField.className = "field";
    const statusLabel = document.createElement("label");
    statusLabel.htmlFor = `idea-status-${idea.id}`;
    statusLabel.textContent = "Status";
    const select = document.createElement("select");
    select.id = `idea-status-${idea.id}`;
    for (const optVal of ["new", "planned", "built", "archived"]) {
      const opt = document.createElement("option");
      opt.value = optVal;
      opt.textContent = optVal;
      if (idea.status === optVal) opt.selected = true;
      select.append(opt);
    }
    statusField.append(statusLabel, select);

    const notesField = document.createElement("div");
    notesField.className = "field notes";
    const notesLabel = document.createElement("label");
    notesLabel.htmlFor = `idea-notes-${idea.id}`;
    notesLabel.textContent = "Admin notes";
    const notesInput = document.createElement("input");
    notesInput.id = `idea-notes-${idea.id}`;
    notesInput.type = "text";
    notesInput.value = idea.admin_notes || "";
    notesInput.placeholder = "Notes for next build wave…";
    notesField.append(notesLabel, notesInput);

    const saveBtn = document.createElement("button");
    saveBtn.type = "button";
    saveBtn.className = "secondary";
    saveBtn.textContent = "Save";

    const saveMsg = document.createElement("span");
    saveMsg.className = "status";
    saveMsg.setAttribute("role", "status");
    saveMsg.setAttribute("aria-live", "polite");

    saveBtn.addEventListener("click", async () => {
      saveBtn.disabled = true;
      setStatus(saveMsg, "Saving…");
      try {
        await apiJson(`/api/admin/ideas/${encodeURIComponent(idea.id)}`, {
          method: "PATCH",
          body: JSON.stringify({ status: select.value, adminNotes: notesInput.value }),
        });
        setStatus(saveMsg, "Saved", "ok");
        await loadOverview();
      } catch (err) {
        setStatus(saveMsg, err.message, "err");
      } finally {
        saveBtn.disabled = false;
      }
    });

    controls.append(statusField, notesField, saveBtn, saveMsg);
    card.append(controls);
    return card;
  });

  list.replaceChildren(...nodes);
}

function wireDigestActions() {
  const actionStatus = document.getElementById("digest-action-status");
  const refreshBtn = document.getElementById("btn-refresh-preview");
  const testBtn = document.getElementById("btn-test-send");
  const dryRunBtn = document.getElementById("btn-dry-run");
  const seedBtn = document.getElementById("btn-seed-catalog");
  const sendBtn = document.getElementById("btn-send-issue");
  const forceChk = document.getElementById("chk-force-send");
  const dialog = document.getElementById("confirm-send-dialog");
  const confirmCancel = document.getElementById("confirm-send-cancel");
  const confirmGo = document.getElementById("confirm-send-go");

  const tabHtml = document.getElementById("tab-html");
  const tabText = document.getElementById("tab-text");
  const panelHtml = document.getElementById("panel-html");
  const panelText = document.getElementById("panel-text");

  const selectTab = (which) => {
    const isHtml = which === "html";
    tabHtml?.setAttribute("aria-selected", isHtml ? "true" : "false");
    tabText?.setAttribute("aria-selected", isHtml ? "false" : "true");
    if (panelHtml) panelHtml.hidden = !isHtml;
    if (panelText) panelText.hidden = isHtml;
  };
  tabHtml?.addEventListener("click", () => selectTab("html"));
  tabText?.addEventListener("click", () => selectTab("text"));

  refreshBtn?.addEventListener("click", async () => {
    setStatus(actionStatus, "Refreshing preview…");
    try {
      await loadDigestPreview();
      setStatus(actionStatus, "Preview updated.", "ok");
    } catch (err) {
      setStatus(actionStatus, err.message || "Failed to refresh preview.", "err");
    }
  });

  testBtn?.addEventListener("click", async () => {
    testBtn.disabled = true;
    setStatus(actionStatus, "Sending test email to your admin address…");
    try {
      const res = await apiJson("/api/admin/issues/test-send", { method: "POST", body: "{}" });
      setStatus(actionStatus, `Test email sent to ${res.to} (${res.subject}).`, "ok");
      await loadOverview();
    } catch (err) {
      setStatus(actionStatus, err.message, "err");
    } finally {
      testBtn.disabled = false;
    }
  });

  dryRunBtn?.addEventListener("click", async () => {
    dryRunBtn.disabled = true;
    setStatus(actionStatus, "Running dry-run cron check…");
    try {
      const res = await apiJson("/api/admin/issues/run", {
        method: "POST",
        body: JSON.stringify({ dryRun: true, force: Boolean(forceChk?.checked) }),
      });
      setStatus(
        actionStatus,
        `Dry-run result: ${res.status} (${res.recipientCount ?? 0} active recipients).`,
        "ok",
      );
    } catch (err) {
      setStatus(actionStatus, err.message, "err");
    } finally {
      dryRunBtn.disabled = false;
    }
  });

  seedBtn?.addEventListener("click", async () => {
    seedBtn.disabled = true;
    setStatus(actionStatus, "Seeding catalog baseline…");
    try {
      const res = await apiJson("/api/admin/catalog/seed", { method: "POST", body: "{}" });
      setStatus(
        actionStatus,
        `Seeded ${res.seededCount} items (${res.showcases} showcases, ${res.models} models).`,
        "ok",
      );
      await Promise.all([loadOverview(), loadDigestPreview()]);
    } catch (err) {
      setStatus(actionStatus, err.message, "err");
    } finally {
      seedBtn.disabled = false;
    }
  });

  const executeLiveSend = async () => {
    if (sendBtn) sendBtn.disabled = true;
    setStatus(actionStatus, "Sending weekly digest issue…");
    try {
      const res = await apiJson("/api/admin/issues/run", {
        method: "POST",
        body: JSON.stringify({ dryRun: false, force: Boolean(forceChk?.checked) }),
      });
      setStatus(
        actionStatus,
        `Run complete: ${res.status} (sent ${res.sentCount ?? 0}/${res.recipientCount ?? 0}).`,
        res.status === "failed" ? "err" : "ok",
      );
      await Promise.all([loadOverview(), loadDigestPreview()]);
    } catch (err) {
      setStatus(actionStatus, err.message, "err");
    } finally {
      if (sendBtn) sendBtn.disabled = false;
    }
  };

  sendBtn?.addEventListener("click", () => {
    if (typeof dialog?.showModal === "function") {
      dialog.showModal();
    } else {
      void executeLiveSend();
    }
  });

  confirmCancel?.addEventListener("click", () => dialog?.close());
  confirmGo?.addEventListener("click", () => {
    dialog?.close();
    void executeLiveSend();
  });
}

function wireFiltersAndLogout() {
  const subStatus = document.getElementById("subs-status-filter");
  const subSearch = document.getElementById("subs-search");
  const prevBtn = document.getElementById("subs-prev");
  const nextBtn = document.getElementById("subs-next");
  const ideaFilter = document.getElementById("ideas-status-filter");
  const logoutBtn = document.getElementById("btn-logout");

  subStatus?.addEventListener("change", () => {
    state.subStatus = subStatus.value;
    state.subOffset = 0;
    void loadSubscribers();
  });

  let timer = null;
  subSearch?.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      state.subQuery = subSearch.value.trim();
      state.subOffset = 0;
      void loadSubscribers();
    }, 200);
  });

  prevBtn?.addEventListener("click", () => {
    state.subOffset = Math.max(0, state.subOffset - state.subLimit);
    void loadSubscribers();
  });

  nextBtn?.addEventListener("click", () => {
    state.subOffset += state.subLimit;
    void loadSubscribers();
  });

  ideaFilter?.addEventListener("change", () => {
    state.ideaStatus = ideaFilter.value;
    void loadIdeas();
  });

  logoutBtn?.addEventListener("click", async () => {
    await fetch("/api/admin/logout", { method: "POST", credentials: "same-origin" });
    location.reload();
  });
}

async function init() {
  const globalStatus = document.getElementById("admin-global-status");
  wireDigestActions();
  wireFiltersAndLogout();
  setStatus(globalStatus, "Loading dashboard telemetry…");
  try {
    await Promise.all([loadOverview(), loadDigestPreview(), loadSubscribers(), loadIdeas()]);
    setStatus(globalStatus, "Dashboard synchronized.", "ok");
  } catch (err) {
    setStatus(globalStatus, err.message || "Failed to load admin data.", "err");
  }
}

void init();
