// lib/newsletter-template.mjs — Catalog diff engine and visual HTML + plain-text email
// renderer for the Web AI Showcase Weekly Visual Mailing List.
// Zero external dependencies; strict HTML escaping and safe http(s) URL enforcement.

export function sanitizeHeaderText(value) {
  return String(value ?? "").replace(/[\r\n]+/g, " ").trim();
}

export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function safeHttpUrl(rawUrl, fallback = "") {
  if (!rawUrl || typeof rawUrl !== "string") return fallback;
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return parsed.href;
    }
  } catch {
    return fallback;
  }
  return fallback;
}

export function fnv1aHex(input) {
  const str = String(input ?? "");
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + i;
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return (h1 >>> 0).toString(16).padStart(8, "0") + (h2 >>> 0).toString(16).padStart(8, "0");
}

export function getIsoWeekKey(date = new Date()) {
  const d = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()));
  const dayNum = d.getUTCDay() || 7;
  d.setUTCDate(d.getUTCDate() + 4 - dayNum);
  const yearStart = new Date(Date.UTC(d.getUTCFullYear(), 0, 1));
  const weekNo = Math.ceil((((d - yearStart) / 86400000) + 1) / 7);
  return `${d.getUTCFullYear()}-W${String(weekNo).padStart(2, "0")}`;
}

function normalizeFeedShowcase(s, siteUrl) {
  const slug = String(s?.slug || "").trim();
  if (!slug) return null;
  const href = safeHttpUrl(s.href, `${siteUrl}/showcases/${encodeURIComponent(slug)}/`);
  const thumb = safeHttpUrl(
    s.thumb,
    `${siteUrl}/showcases/thumbs/${encodeURIComponent(slug)}.webp`,
  );
  const payload = {
    kind: "showcase",
    itemKey: `showcase:${slug}`,
    slug,
    title: String(s.title || slug).trim(),
    kicker: String(s.kicker || "Signature Showcase").trim(),
    description: String(s.description || "").trim(),
    thumb,
    href,
    category: String(s.category || "workflows").trim(),
    subdomain: s.subdomain ? String(s.subdomain).trim() : null,
    tags: Array.isArray(s.tags) ? s.tags.map((t) => String(t).trim()).filter(Boolean) : [],
  };
  payload.contentHash = fnv1aHex(
    JSON.stringify([
      payload.title,
      payload.kicker,
      payload.description,
      payload.thumb,
      payload.subdomain,
      payload.category,
    ]),
  );
  return payload;
}

function normalizeFeedModel(m, siteUrl) {
  const slug = String(m?.slug || "").trim();
  if (!slug) return null;
  const href = safeHttpUrl(m.href, `${siteUrl}/models/${encodeURIComponent(slug)}/`);
  const payload = {
    kind: "model",
    itemKey: `model:${slug}`,
    slug,
    title: String(m.name || slug).trim(),
    hfId: String(m.hfId || "").trim(),
    task: String(m.task || "other").trim(),
    modality: String(m.modality || "other").trim(),
    backend: String(m.backend || "wasm").trim(),
    dtype: m.dtype ? String(m.dtype).trim() : null,
    sizeMB: typeof m.sizeMB === "number" ? m.sizeMB : null,
    blurb: String(m.blurb || "").trim(),
    unlocks: String(m.unlocks || "").trim(),
    lastChecked: m.lastChecked ? String(m.lastChecked).trim() : null,
    href,
  };
  payload.contentHash = fnv1aHex(
    JSON.stringify([
      payload.title,
      payload.hfId,
      payload.task,
      payload.modality,
      payload.backend,
      payload.dtype,
      payload.sizeMB,
      payload.blurb,
      payload.unlocks,
    ]),
  );
  return payload;
}

export function computeCatalogDiff(
  feed,
  knownItemsMap = new Map(),
  { siteUrl = "https://webai.show" } = {},
) {
  const baseUrl = String(siteUrl || "https://webai.show").replace(/\/+$/, "");
  const known = knownItemsMap instanceof Map
    ? knownItemsMap
    : new Map(Object.entries(knownItemsMap || {}));
  const isInitialBaseline = known.size === 0;

  const showcases = (Array.isArray(feed?.showcases) ? feed.showcases : [])
    .map((s) => normalizeFeedShowcase(s, baseUrl))
    .filter(Boolean);
  const models = (Array.isArray(feed?.models) ? feed.models : [])
    .map((m) => normalizeFeedModel(m, baseUrl))
    .filter(Boolean);

  const newShowcases = [];
  const newModels = [];
  const updatedItems = [];

  for (const item of showcases) {
    const prev = known.get(item.itemKey);
    if (!prev) {
      newShowcases.push(item);
    } else if (prev.content_hash !== item.contentHash) {
      updatedItems.push({ ...item, previousTitle: prev.title || item.title });
    }
  }

  for (const item of models) {
    const prev = known.get(item.itemKey);
    if (!prev) {
      newModels.push(item);
    } else if (prev.content_hash !== item.contentHash) {
      updatedItems.push({ ...item, previousTitle: prev.title || item.title });
    }
  }

  const allItems = [...showcases, ...models];
  const hasChanges = newShowcases.length > 0 || newModels.length > 0 || updatedItems.length > 0;

  return {
    isInitialBaseline,
    hasChanges,
    newShowcases,
    newModels,
    updatedItems,
    allItems,
    counts: {
      newShowcases: newShowcases.length,
      newModels: newModels.length,
      updated: updatedItems.length,
      totalShowcases: showcases.length,
      totalModels: models.length,
    },
  };
}

function formatSizeBadge(sizeMB) {
  if (typeof sizeMB !== "number" || !Number.isFinite(sizeMB)) return "";
  return sizeMB >= 1000
    ? `${(sizeMB / 1000).toFixed(1)} GB`
    : `~${Math.round(sizeMB * 10) / 10} MB`;
}

function renderPillHtml(label, tone = "neutral") {
  const palette = tone === "accent"
    ? "background:#eef0ff;border:1px solid #c7cdfa;color:#3128cc;"
    : tone === "good"
    ? "background:#edf7f0;border:1px solid #b9dfc4;color:#156c32;"
    : "background:#f2efe8;border:1px solid #e2ddd3;color:#57534e;";
  return `<span style="display:inline-block;margin:0 6px 6px 0;padding:3px 9px;border-radius:999px;font-family:'SF Mono',Menlo,Consolas,monospace;font-size:11px;line-height:1.3;${palette}">${
    escapeHtml(label)
  }</span>`;
}

function renderShowcaseCardHtml(item) {
  const href = safeHttpUrl(item.href, "https://webai.show/showcases/");
  const thumb = safeHttpUrl(item.thumb);
  const subUrl = item.subdomain ? safeHttpUrl(`https://${item.subdomain}/`) : "";
  const tagsHtml = (item.tags || []).slice(0, 3).map((t) => renderPillHtml(t)).join("");

  return `
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="margin:0 0 18px 0;background:#ffffff;border:1px solid #e2ddd3;border-radius:12px;overflow:hidden;">
    ${
    thumb
      ? `<tr>
      <td style="padding:0;background:#f2efe8;border-bottom:1px solid #e2ddd3;">
        <a href="${escapeHtml(href)}" style="display:block;text-decoration:none;">
          <img src="${escapeHtml(thumb)}" width="560" height="373" alt="${
        escapeHtml(item.title)
      }" style="display:block;width:100%;max-width:560px;height:auto;border:0;object-fit:cover;" />
        </a>
      </td>
    </tr>`
      : ""
  }
    <tr>
      <td style="padding:18px 20px 20px 20px;">
        <p style="margin:0 0 6px 0;font-family:'SF Mono',Menlo,Consolas,monospace;font-size:11px;letter-spacing:0.08em;text-transform:uppercase;color:#57534e;">
          ${escapeHtml(item.kicker || "Signature Showcase")}
        </p>
        <h3 style="margin:0 0 8px 0;font-family:Georgia,'Times New Roman',serif;font-weight:400;font-size:20px;line-height:1.25;color:#191816;">
          <a href="${escapeHtml(href)}" style="color:#191816;text-decoration:none;">${
    escapeHtml(item.title)
  }</a>
        </h3>
        ${
    item.description
      ? `<p style="margin:0 0 12px 0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:14px;line-height:1.55;color:#57534e;">${
        escapeHtml(item.description)
      }</p>`
      : ""
  }
        ${tagsHtml ? `<div style="margin:0 0 12px 0;">${tagsHtml}</div>` : ""}
        <table role="presentation" cellspacing="0" cellpadding="0" border="0">
          <tr>
            <td style="border-radius:8px;background:#3f35e8;">
              <a href="${
    escapeHtml(href)
  }" style="display:inline-block;padding:10px 16px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:14px;font-weight:600;color:#ffffff;text-decoration:none;">
                Try live demo &rarr;
              </a>
            </td>
            ${
    subUrl
      ? `<td style="padding-left:10px;">
              <a href="${
        escapeHtml(subUrl)
      }" style="display:inline-block;padding:9px 14px;border-radius:8px;border:1px solid #e2ddd3;background:#f9f8f4;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:13px;font-weight:600;color:#191816;text-decoration:none;">
                Open ${escapeHtml(item.subdomain)}
              </a>
            </td>`
      : ""
  }
          </tr>
        </table>
      </td>
    </tr>
  </table>`;
}

function renderModelCardHtml(item) {
  const href = safeHttpUrl(item.href, "https://webai.show/");
  const backendLabel = item.backend === "webgpu" ? "WebGPU" : "WASM";
  const sizeLabel = formatSizeBadge(item.sizeMB);
  const pills = [
    renderPillHtml(item.task, "neutral"),
    renderPillHtml(backendLabel, item.backend === "webgpu" ? "accent" : "good"),
    sizeLabel ? renderPillHtml(sizeLabel, "neutral") : "",
    item.dtype ? renderPillHtml(item.dtype, "neutral") : "",
  ].filter(Boolean).join("");

  return `
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="margin:0 0 14px 0;background:#ffffff;border:1px solid #e2ddd3;border-radius:12px;">
    <tr>
      <td style="padding:16px 18px;">
        <h3 style="margin:0 0 4px 0;font-family:Georgia,'Times New Roman',serif;font-weight:400;font-size:17px;line-height:1.3;color:#191816;">
          <a href="${escapeHtml(href)}" style="color:#191816;text-decoration:none;">${
    escapeHtml(item.title)
  }</a>
        </h3>
        ${
    item.hfId
      ? `<p style="margin:0 0 8px 0;font-family:'SF Mono',Menlo,Consolas,monospace;font-size:12px;color:#57534e;">${
        escapeHtml(item.hfId)
      }</p>`
      : ""
  }
        <div style="margin:0 0 8px 0;">${pills}</div>
        ${
    item.blurb
      ? `<p style="margin:0 0 8px 0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:14px;line-height:1.5;color:#191816;">${
        escapeHtml(item.blurb)
      }</p>`
      : ""
  }
        ${
    item.unlocks
      ? `<p style="margin:0 0 10px 0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:13px;line-height:1.45;color:#57534e;"><strong>Unlocks:</strong> ${
        escapeHtml(item.unlocks)
      }</p>`
      : ""
  }
        <a href="${
    escapeHtml(href)
  }" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:13px;font-weight:600;color:#3f35e8;text-decoration:underline;">
          Run locally in browser &rarr;
        </a>
      </td>
    </tr>
  </table>`;
}

export function renderWeeklyDigestEmail({
  issueNumber = 1,
  weekKey = getIsoWeekKey(),
  diff,
  stats = {},
  fromName = "Paul Kinlan",
  ideasEmail = "ideas@webai.show",
  unsubscribeUrl = "https://webai.show/newsletter/",
  siteUrl = "https://webai.show",
} = {}) {
  const baseUrl = String(siteUrl || "https://webai.show").replace(/\/+$/, "");
  const safeUnsub = safeHttpUrl(unsubscribeUrl, `${baseUrl}/newsletter/`);
  const safeNewsletterPage = `${baseUrl}/newsletter/`;
  const newShowcases = Array.isArray(diff?.newShowcases) ? diff.newShowcases : [];
  const newModels = Array.isArray(diff?.newModels) ? diff.newModels : [];
  const updatedItems = Array.isArray(diff?.updatedItems) ? diff.updatedItems : [];

  const maxShowcasesInEmail = 6;
  const maxModelsInEmail = 14;
  const maxUpdatedInEmail = 10;

  const shownShowcases = newShowcases.slice(0, maxShowcasesInEmail);
  const shownModels = newModels.slice(0, maxModelsInEmail);
  const shownUpdated = updatedItems.slice(0, maxUpdatedInEmail);
  const extraModels = Math.max(0, newModels.length - shownModels.length);
  const extraShowcases = Math.max(0, newShowcases.length - shownShowcases.length);

  const builtCount = Number(stats.builtCount ?? diff?.counts?.totalModels ?? 0);
  const showcaseCount = Number(stats.showcaseCount ?? diff?.counts?.totalShowcases ?? 0);
  const subdomainCount = Number(stats.subdomainCount ?? 0);

  const subjectParts = [];
  if (newShowcases.length > 0) {
    subjectParts.push(`${newShowcases.length} new showcase${newShowcases.length === 1 ? "" : "s"}`);
  }
  if (newModels.length > 0) {
    subjectParts.push(`${newModels.length} new local model${newModels.length === 1 ? "" : "s"}`);
  }
  if (subjectParts.length === 0 && updatedItems.length > 0) {
    subjectParts.push(`${updatedItems.length} updated demo${updatedItems.length === 1 ? "" : "s"}`);
  }
  if (subjectParts.length === 0) {
    subjectParts.push("Weekly browser AI dispatch");
  }
  const subject = sanitizeHeaderText(
    `Web AI Showcase #${issueNumber} (${weekKey}): ${subjectParts.join(" & ")}`,
  );

  const preheader = `Automated weekly digest from webai.show (${weekKey}): ${
    subjectParts.join(", ")
  }. Runs locally in your browser.`;

  const html = `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <meta name="color-scheme" content="light dark" />
    <meta name="supported-color-schemes" content="light dark" />
    <title>${escapeHtml(subject)}</title>
  </head>
  <body style="margin:0;padding:0;background-color:#f9f8f4;color:#191816;-webkit-text-size-adjust:100%;">
    <div style="display:none;max-height:0;overflow:hidden;opacity:0;mso-hide:all;">${
    escapeHtml(preheader)
  }</div>
    <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="background-color:#f9f8f4;">
      <tr>
        <td align="center" style="padding:24px 12px 36px 12px;">
          <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="max-width:600px;width:100%;">
            <!-- Header & Automated Disclosure -->
            <tr>
              <td style="padding:0 0 18px 0;border-bottom:1px solid #e2ddd3;">
                <p style="margin:0 0 6px 0;font-family:'SF Mono',Menlo,Consolas,monospace;font-size:11px;letter-spacing:0.1em;text-transform:uppercase;color:#57534e;">
                  WEBAI.SHOW &middot; ISSUE #${escapeHtml(String(issueNumber))} &middot; ${
    escapeHtml(weekKey)
  }
                </p>
                <h1 style="margin:0 0 10px 0;font-family:Georgia,'Times New Roman',serif;font-weight:400;font-size:28px;line-height:1.18;color:#191816;">
                  Weekly Web AI Dispatch
                </h1>
                <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="background:#f2efe8;border:1px solid #e2ddd3;border-radius:10px;">
                  <tr>
                    <td style="padding:10px 14px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:12px;line-height:1.5;color:#57534e;">
                      <strong style="color:#191816;">Automated weekly digest:</strong> Automatically generated from new additions and updates on <a href="${
    escapeHtml(baseUrl)
  }/" style="color:#3f35e8;">webai.show</a>. Sent at most once per week and automatically skipped whenever nothing changed.
                    </td>
                  </tr>
                </table>
              </td>
            </tr>

            <!-- Stats Strip -->
            <tr>
              <td style="padding:16px 0 8px 0;">
                <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="background:#ffffff;border:1px solid #e2ddd3;border-radius:12px;">
                  <tr>
                    <td width="33%" align="center" style="padding:12px 8px;border-right:1px solid #e2ddd3;">
                      <div style="font-family:Georgia,'Times New Roman',serif;font-size:22px;color:#191816;">${
    escapeHtml(String(builtCount))
  }</div>
                      <div style="font-family:'SF Mono',Menlo,Consolas,monospace;font-size:10px;text-transform:uppercase;letter-spacing:0.06em;color:#57534e;">Built Demos</div>
                    </td>
                    <td width="33%" align="center" style="padding:12px 8px;border-right:1px solid #e2ddd3;">
                      <div style="font-family:Georgia,'Times New Roman',serif;font-size:22px;color:#191816;">${
    escapeHtml(String(showcaseCount))
  }</div>
                      <div style="font-family:'SF Mono',Menlo,Consolas,monospace;font-size:10px;text-transform:uppercase;letter-spacing:0.06em;color:#57534e;">Showcases</div>
                    </td>
                    <td width="34%" align="center" style="padding:12px 8px;">
                      <div style="font-family:Georgia,'Times New Roman',serif;font-size:22px;color:#3f35e8;">${
    escapeHtml(String(subdomainCount))
  }</div>
                      <div style="font-family:'SF Mono',Menlo,Consolas,monospace;font-size:10px;text-transform:uppercase;letter-spacing:0.06em;color:#57534e;">Standalone Apps</div>
                    </td>
                  </tr>
                </table>
              </td>
            </tr>

            ${
    shownShowcases.length > 0
      ? `<!-- New Visual Showcases -->
            <tr>
              <td style="padding:18px 0 6px 0;">
                <h2 style="margin:0 0 12px 0;font-family:Georgia,'Times New Roman',serif;font-weight:400;font-size:21px;color:#191816;border-bottom:1px solid #e2ddd3;padding-bottom:6px;">
                  New Visual Showcases (${newShowcases.length})
                </h2>
                ${shownShowcases.map(renderShowcaseCardHtml).join("\n")}
                ${
        extraShowcases > 0
          ? `<p style="margin:4px 0 12px 0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:13px;color:#57534e;">Plus ${extraShowcases} more showcase${
            extraShowcases === 1 ? "" : "s"
          } at <a href="${
            escapeHtml(baseUrl)
          }/showcases/" style="color:#3f35e8;">webai.show/showcases/</a>.</p>`
          : ""
      }
              </td>
            </tr>`
      : ""
  }

            ${
    shownModels.length > 0
      ? `<!-- New Browser-Runnable Models -->
            <tr>
              <td style="padding:14px 0 6px 0;">
                <h2 style="margin:0 0 12px 0;font-family:Georgia,'Times New Roman',serif;font-weight:400;font-size:21px;color:#191816;border-bottom:1px solid #e2ddd3;padding-bottom:6px;">
                  New In-Browser Models (${newModels.length})
                </h2>
                ${shownModels.map(renderModelCardHtml).join("\n")}
                ${
        extraModels > 0
          ? `<p style="margin:4px 0 12px 0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:13px;color:#57534e;">Plus ${extraModels} more built model${
            extraModels === 1 ? "" : "s"
          } in the <a href="${
            escapeHtml(baseUrl)
          }/explore/" style="color:#3f35e8;">model explorer</a>.</p>`
          : ""
      }
              </td>
            </tr>`
      : ""
  }

            ${
    shownUpdated.length > 0
      ? `<!-- Updated Items -->
            <tr>
              <td style="padding:14px 0 6px 0;">
                <h2 style="margin:0 0 10px 0;font-family:Georgia,'Times New Roman',serif;font-weight:400;font-size:19px;color:#191816;border-bottom:1px solid #e2ddd3;padding-bottom:6px;">
                  Updated Demos &amp; Showcases (${updatedItems.length})
                </h2>
                <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="background:#ffffff;border:1px solid #e2ddd3;border-radius:12px;">
                  <tr>
                    <td style="padding:14px 18px;">
                      <ul style="margin:0;padding-left:18px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:14px;line-height:1.6;color:#191816;">
                        ${
        shownUpdated.map((u) =>
          `<li style="margin-bottom:4px;"><a href="${
            escapeHtml(safeHttpUrl(u.href, `${baseUrl}/`))
          }" style="color:#3f35e8;font-weight:600;text-decoration:none;">${
            escapeHtml(u.title)
          }</a> <span style="color:#57534e;">(${escapeHtml(u.kind)})</span></li>`
        ).join("\n")
      }
                      </ul>
                    </td>
                  </tr>
                </table>
              </td>
            </tr>`
      : ""
  }

            <!-- Send an Idea Box -->
            <tr>
              <td style="padding:18px 0 12px 0;">
                <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="background:#ffffff;border:1px solid #3f35e8;border-radius:12px;">
                  <tr>
                    <td style="padding:18px 20px;">
                      <p style="margin:0 0 4px 0;font-family:'SF Mono',Menlo,Consolas,monospace;font-size:11px;letter-spacing:0.08em;text-transform:uppercase;color:#3f35e8;">
                        FROM ${escapeHtml(fromName.toUpperCase())}
                      </p>
                      <h2 style="margin:0 0 8px 0;font-family:Georgia,'Times New Roman',serif;font-weight:400;font-size:19px;color:#191816;">
                        Suggest a model or Web AI demo
                      </h2>
                      <p style="margin:0 0 12px 0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:14px;line-height:1.55;color:#57534e;">
                        Have a Hugging Face model, ONNX export, or creative browser AI workflow you want integrated into <strong style="color:#191816;">webai.show</strong>? <strong style="color:#191816;">Reply directly to this email</strong> or write to <a href="mailto:${
    escapeHtml(ideasEmail)
  }?subject=Demo%20idea%20for%20webai.show" style="color:#3f35e8;font-weight:600;">${
    escapeHtml(ideasEmail)
  }</a>.
                      </p>
                      <a href="${
    escapeHtml(safeNewsletterPage)
  }#ideas" style="display:inline-block;padding:9px 14px;border-radius:8px;border:1px solid #e2ddd3;background:#f9f8f4;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:13px;font-weight:600;color:#191816;text-decoration:none;">
                        Submit an idea on the web &rarr;
                      </a>
                    </td>
                  </tr>
                </table>
              </td>
            </tr>

            <!-- Footer -->
            <tr>
              <td style="padding:16px 0 0 0;border-top:1px solid #e2ddd3;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:12px;line-height:1.6;color:#57534e;">
                <p style="margin:0 0 6px 0;">
                  Sent by <strong>${
    escapeHtml(fromName)
  }</strong> &middot; Automated weekly digest from <a href="${
    escapeHtml(baseUrl)
  }/" style="color:#3f35e8;">webai.show</a>. Generated automatically from catalog changes (max 1 email/week, skipped if nothing changed).
                </p>
                <p style="margin:0;">
                  <a href="${
    escapeHtml(safeUnsub)
  }" style="color:#3f35e8;font-weight:600;">Unsubscribe in one click</a>
                  &nbsp;&middot;&nbsp;
                  <a href="${
    escapeHtml(safeNewsletterPage)
  }" style="color:#57534e;">Newsletter &amp; Ideas</a>
                </p>
              </td>
            </tr>
          </table>
        </td>
      </tr>
    </table>
  </body>
</html>`;

  const textLines = [
    `WEBAI.SHOW — WEEKLY WEB AI DISPATCH · ISSUE #${issueNumber} (${weekKey})`,
    `Sent by ${fromName} (${baseUrl}/)`,
    "",
    "AUTOMATED DISCLOSURE: This digest is automatically generated from new additions and updates on webai.show.",
    "It is sent at most once per week and skipped automatically whenever nothing changed.",
    "",
    `Catalog stats: ${builtCount} built demos · ${showcaseCount} showcases · ${subdomainCount} standalone apps`,
    "",
  ];

  if (shownShowcases.length > 0) {
    textLines.push(`NEW VISUAL SHOWCASES (${newShowcases.length})`, "=".repeat(32));
    for (const s of shownShowcases) {
      textLines.push(`- ${s.title}`);
      if (s.description) textLines.push(`  ${s.description}`);
      textLines.push(`  Try it: ${s.href}${s.subdomain ? ` (or https://${s.subdomain}/)` : ""}`);
      textLines.push("");
    }
    if (extraShowcases > 0) {
      textLines.push(`+ ${extraShowcases} more at ${baseUrl}/showcases/`, "");
    }
  }

  if (shownModels.length > 0) {
    textLines.push(`NEW IN-BROWSER MODELS (${newModels.length})`, "=".repeat(32));
    for (const m of shownModels) {
      const meta = [m.task, m.backend === "webgpu" ? "WebGPU" : "WASM", formatSizeBadge(m.sizeMB)]
        .filter(Boolean)
        .join(" · ");
      textLines.push(`- ${m.title}${m.hfId ? ` (${m.hfId})` : ""} [${meta}]`);
      if (m.blurb) textLines.push(`  ${m.blurb}`);
      textLines.push(`  Run locally: ${m.href}`);
      textLines.push("");
    }
    if (extraModels > 0) {
      textLines.push(`+ ${extraModels} more at ${baseUrl}/explore/`, "");
    }
  }

  if (shownUpdated.length > 0) {
    textLines.push(`UPDATED DEMOS & SHOWCASES (${updatedItems.length})`, "=".repeat(32));
    for (const u of shownUpdated) {
      textLines.push(`- ${u.title} (${u.kind}): ${u.href}`);
    }
    textLines.push("");
  }

  textLines.push(
    "SUGGEST A MODEL OR DEMO",
    `Reply to this email or write to ${ideasEmail} with models or demos you want integrated.`,
    `Web form: ${safeNewsletterPage}#ideas`,
    "",
    `Unsubscribe in one click: ${safeUnsub}`,
  );

  return {
    subject,
    html,
    text: textLines.join("\n"),
  };
}

export function renderConfirmEmail({
  confirmUrl,
  fromName = "Paul Kinlan",
  ideasEmail = "ideas@webai.show",
  siteUrl = "https://webai.show",
} = {}) {
  const baseUrl = String(siteUrl || "https://webai.show").replace(/\/+$/, "");
  const safeConfirm = safeHttpUrl(confirmUrl, `${baseUrl}/newsletter/`);
  const subject = "Confirm your subscription to the Web AI Showcase Weekly Dispatch";

  const html = `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>${escapeHtml(subject)}</title>
  </head>
  <body style="margin:0;padding:0;background:#f9f8f4;color:#191816;">
    <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="background:#f9f8f4;">
      <tr>
        <td align="center" style="padding:28px 14px;">
          <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="max-width:560px;background:#ffffff;border:1px solid #e2ddd3;border-radius:12px;">
            <tr>
              <td style="padding:24px;">
                <p style="margin:0 0 6px 0;font-family:'SF Mono',Menlo,Consolas,monospace;font-size:11px;letter-spacing:0.1em;text-transform:uppercase;color:#57534e;">
                  WEBAI.SHOW &middot; DOUBLE OPT-IN
                </p>
                <h1 style="margin:0 0 12px 0;font-family:Georgia,'Times New Roman',serif;font-weight:400;font-size:24px;line-height:1.22;color:#191816;">
                  Confirm your Weekly Web AI Dispatch subscription
                </h1>
                <p style="margin:0 0 14px 0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:15px;line-height:1.6;color:#191816;">
                  Click the button below to confirm you want to receive the automated weekly visual digest of new in-browser AI models and showcases on <a href="${
    escapeHtml(baseUrl)
  }/" style="color:#3f35e8;">webai.show</a>.
                </p>
                <p style="margin:0 0 18px 0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:13px;line-height:1.55;color:#57534e;">
                  Sent from <strong>${
    escapeHtml(fromName)
  }</strong> &middot; Automatically generated &middot; At most 1 email per week &middot; Skipped when nothing new lands &middot; One-click unsubscribe in every issue.
                </p>
                <table role="presentation" cellspacing="0" cellpadding="0" border="0" style="margin:0 0 18px 0;">
                  <tr>
                    <td style="border-radius:8px;background:#3f35e8;">
                      <a href="${
    escapeHtml(safeConfirm)
  }" style="display:inline-block;padding:12px 20px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:15px;font-weight:600;color:#ffffff;text-decoration:none;">
                        Confirm subscription &rarr;
                      </a>
                    </td>
                  </tr>
                </table>
                <p style="margin:0 0 10px 0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:12px;line-height:1.5;color:#57534e;">
                  Got a model or demo idea right now? Reply to this email or write to <a href="mailto:${
    escapeHtml(ideasEmail)
  }" style="color:#3f35e8;">${escapeHtml(ideasEmail)}</a>.
                </p>
                <p style="margin:0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:12px;line-height:1.5;color:#57534e;">
                  If you didn't request this, you can safely ignore this email — you won't be subscribed.
                </p>
              </td>
            </tr>
          </table>
        </td>
      </tr>
    </table>
  </body>
</html>`;

  const text = [
    "Confirm your subscription to the Web AI Showcase Weekly Dispatch",
    "",
    `Click to confirm: ${safeConfirm}`,
    "",
    `Sent from ${fromName}. This digest is automatically generated at most once per week (skipped when nothing changed) and includes a one-click unsubscribe link in every email.`,
    `Have an idea for a demo? Email ${ideasEmail}.`,
    "",
    "If you didn't request this, ignore this email and you will not be subscribed.",
  ].join("\n");

  return { subject, html, text };
}

export function renderIdeaNotificationEmail(idea, { siteUrl = "https://webai.show" } = {}) {
  const baseUrl = String(siteUrl || "https://webai.show").replace(/\/+$/, "");
  const urls = Array.isArray(idea?.extractedUrls) ? idea.extractedUrls : [];
  const subject = sanitizeHeaderText(
    `[webai.show idea] ${String(idea?.subject || "New demo suggestion").slice(0, 120)}`,
  );
  const sender = [idea?.fromName, idea?.fromEmail].filter(Boolean).join(" · ") ||
    "Anonymous web visitor";

  const html = `<!doctype html>
<html lang="en">
  <head><meta charset="utf-8" /><title>${escapeHtml(subject)}</title></head>
  <body style="margin:0;padding:20px;background:#f9f8f4;color:#191816;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;">
    <div style="max-width:580px;margin:0 auto;background:#ffffff;border:1px solid #e2ddd3;border-radius:12px;padding:20px;">
      <p style="margin:0 0 6px 0;font-family:'SF Mono',Menlo,Consolas,monospace;font-size:11px;text-transform:uppercase;color:#57534e;">NEW DEMO IDEA · ${
    escapeHtml(idea?.source || "web_form")
  }</p>
      <h1 style="margin:0 0 10px 0;font-family:Georgia,serif;font-weight:400;font-size:21px;">${
    escapeHtml(idea?.subject || "New demo idea")
  }</h1>
      <p style="margin:0 0 12px 0;font-size:13px;color:#57534e;">From: <strong style="color:#191816;">${
    escapeHtml(sender)
  }</strong></p>
      <div style="padding:12px 14px;background:#f9f8f4;border:1px solid #e2ddd3;border-radius:8px;white-space:pre-wrap;font-size:14px;line-height:1.55;">${
    escapeHtml(idea?.bodyText || "")
  }</div>
      ${
    urls.length > 0
      ? `<p style="margin:14px 0 6px 0;font-size:12px;font-weight:600;color:#57534e;">Extracted links:</p>
         <ul style="margin:0;padding-left:18px;font-size:13px;">${
        urls.map((u) =>
          `<li><a href="${escapeHtml(safeHttpUrl(u.url, "#"))}" style="color:#3f35e8;">${
            escapeHtml(u.url)
          }</a> (${escapeHtml(u.kind || "other")})</li>`
        ).join("")
      }</ul>`
      : ""
  }
      <p style="margin:16px 0 0 0;font-size:12px;color:#57534e;">Triage in <a href="${
    escapeHtml(baseUrl)
  }/admin/" style="color:#3f35e8;">${escapeHtml(baseUrl)}/admin/</a></p>
    </div>
  </body>
</html>`;

  const text = [
    `New demo idea (${idea?.source || "web_form"})`,
    `From: ${sender}`,
    `Subject: ${idea?.subject || "New demo idea"}`,
    "",
    idea?.bodyText || "",
    "",
    urls.length > 0
      ? `Extracted URLs:\n${urls.map((u) => `- ${u.url} (${u.kind})`).join("\n")}`
      : "",
  ].filter(Boolean).join("\n");

  return { subject, html, text };
}
