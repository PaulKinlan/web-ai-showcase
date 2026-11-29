// lib/newsletter-mime.mjs — Pure zero-dependency RFC 2822 / MIME inbound email parser
// and Hugging Face / GitHub URL extractor for Web AI Showcase.
// Works identically in Cloudflare Workers Email Routing and Node.js.

const latin1Decoder = new TextDecoder("latin1");

function safeTextDecode(bytes, charset = "utf-8") {
  const norm = String(charset || "utf-8").trim().toLowerCase();
  try {
    return new TextDecoder(norm).decode(bytes);
  } catch {
    return new TextDecoder("utf-8").decode(bytes);
  }
}

export function decodeBase64Bytes(input) {
  const clean = String(input || "").replace(/\s+/g, "");
  if (!clean) return new Uint8Array(0);
  try {
    const bin = atob(clean);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  } catch {
    return new TextEncoder().encode(String(input || ""));
  }
}

export function decodeQuotedPrintableBytes(input) {
  const str = String(input || "").replace(/=\r?\n/g, "");
  const out = [];
  for (let i = 0; i < str.length; i++) {
    if (str[i] === "=" && i + 2 < str.length && /^[0-9a-fA-F]{2}$/.test(str.slice(i + 1, i + 3))) {
      out.push(Number.parseInt(str.slice(i + 1, i + 3), 16));
      i += 2;
    } else {
      const code = str.charCodeAt(i);
      out.push(code & 0xff);
    }
  }
  return new Uint8Array(out);
}

export function decodeQuotedPrintable(input, charset = "utf-8") {
  return safeTextDecode(decodeQuotedPrintableBytes(input), charset);
}

export function decodeRfc2047(value) {
  if (!value || typeof value !== "string") return "";
  // Collapse linear whitespace between adjacent RFC 2047 encoded-words per RFC 2047 §6.2.
  const collapsed = value.replace(/\?=\s+=\?/g, "?==?");
  return collapsed.replace(
    /=\?([^?]+)\?([BbQq])\?([^?]*)\?=/g,
    (_, charset, enc, payload) => {
      try {
        if (enc.toUpperCase() === "B") {
          return safeTextDecode(decodeBase64Bytes(payload), charset);
        }
        const qText = payload.replaceAll("_", " ");
        return safeTextDecode(decodeQuotedPrintableBytes(qText), charset);
      } catch {
        return payload;
      }
    },
  );
}

export function parseContentType(raw = "text/plain; charset=utf-8") {
  const parts = String(raw || "text/plain").split(";");
  const mimeType = parts[0].trim().toLowerCase() || "text/plain";
  const params = {};
  for (let i = 1; i < parts.length; i++) {
    const eq = parts[i].indexOf("=");
    if (eq <= 0) continue;
    const key = parts[i].slice(0, eq).trim().toLowerCase();
    let val = parts[i].slice(eq + 1).trim();
    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
      val = val.slice(1, -1);
    }
    params[key] = val;
  }
  return { mimeType, params };
}

export function parseAddressHeader(raw) {
  const decoded = decodeRfc2047(String(raw || "")).trim();
  if (!decoded) return { email: "", name: "" };
  const angleMatch = /^(.*?)\s*<([^<>@\s]+@[^<>@\s]+)>\s*$/.exec(decoded);
  if (angleMatch) {
    const name = angleMatch[1].trim().replace(/^["']|["']$/g, "");
    const email = angleMatch[2].trim().toLowerCase();
    return { email, name };
  }
  const bareMatch = /([a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+)/.exec(
    decoded,
  );
  if (bareMatch) {
    return { email: bareMatch[1].trim().toLowerCase(), name: "" };
  }
  return { email: "", name: decoded };
}

export function stripHtmlToText(html) {
  if (!html || typeof html !== "string") return "";
  return html
    .replace(/<style\b[\s\S]*?<\/style>/gi, " ")
    .replace(/<script\b[\s\S]*?<\/script>/gi, " ")
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<\/(?:p|div|li|tr|h[1-6]|blockquote)>/gi, "\n")
    .replace(/<[^>]+>/g, "")
    .replaceAll("&nbsp;", " ")
    .replaceAll("&amp;", "&")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&quot;", '"')
    .replaceAll("&#39;", "'")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export function extractUrls(text) {
  if (!text || typeof text !== "string") return [];
  const matches = text.match(/https?:\/\/[^\s<>"'`]+/gi) || [];
  const seen = new Set();
  const results = [];
  for (const raw of matches) {
    const cleaned = raw.replace(/[.,;:!?)\]}]+$/g, "");
    let parsed;
    try {
      parsed = new URL(cleaned);
    } catch {
      continue;
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") continue;
    const href = parsed.href;
    if (seen.has(href)) continue;
    seen.add(href);
    const host = parsed.hostname.toLowerCase();
    let kind = "other";
    if (host === "huggingface.co" || host.endsWith(".huggingface.co") || host === "hf.co") {
      kind = "huggingface";
    } else if (host === "github.com" || host.endsWith(".github.com")) {
      kind = "github";
    }
    results.push({ url: href, host, kind });
  }
  return results;
}

function splitHeadersAndBody(rawStr) {
  const sepMatch = /\r?\n\r?\n/.exec(rawStr);
  if (!sepMatch) {
    return { headerText: rawStr, bodyText: "" };
  }
  return {
    headerText: rawStr.slice(0, sepMatch.index),
    bodyText: rawStr.slice(sepMatch.index + sepMatch[0].length),
  };
}

function parseHeaders(headerText) {
  const unfolded = headerText.replace(/\r?\n[ \t]+/g, " ");
  const headers = new Map();
  for (const line of unfolded.split(/\r?\n/)) {
    const colon = line.indexOf(":");
    if (colon <= 0) continue;
    const name = line.slice(0, colon).trim().toLowerCase();
    const val = line.slice(colon + 1).trim();
    if (!headers.has(name)) headers.set(name, val);
  }
  return headers;
}

function decodeBody(bodyText, transferEncoding, charset) {
  const enc = String(transferEncoding || "7bit").trim().toLowerCase();
  if (enc === "base64") {
    return safeTextDecode(decodeBase64Bytes(bodyText), charset);
  }
  if (enc === "quoted-printable") {
    return decodeQuotedPrintable(bodyText, charset);
  }
  // 8bit / 7bit: rawStr was decoded as latin1, re-interpret bytes as target charset
  const rawBytes = new Uint8Array(bodyText.length);
  for (let i = 0; i < bodyText.length; i++) rawBytes[i] = bodyText.charCodeAt(i) & 0xff;
  return safeTextDecode(rawBytes, charset);
}

function splitMultipartBody(bodyText, boundary) {
  if (!boundary) return [];
  const escaped = boundary.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const delimiterRe = new RegExp(`(?:^|\\r?\\n)--${escaped}(?:--)?(?:[ \\t]*\\r?\\n|$)`, "g");
  const markers = [];
  let match;
  while ((match = delimiterRe.exec(bodyText)) !== null) {
    markers.push({
      start: match.index,
      end: match.index + match[0].length,
      isClosing: match[0].includes(`--${boundary}--`),
    });
    if (match[0].includes(`--${boundary}--`)) break;
  }
  const parts = [];
  for (let i = 0; i < markers.length - 1; i++) {
    if (markers[i].isClosing) break;
    const chunk = bodyText.slice(markers[i].end, markers[i + 1].start);
    if (chunk.trim()) parts.push(chunk);
  }
  return parts;
}

function collectTextBodies(rawStr, out, depth = 0) {
  if (depth > 8) return;
  const { headerText, bodyText } = splitHeadersAndBody(rawStr);
  const headers = parseHeaders(headerText);
  const { mimeType, params } = parseContentType(headers.get("content-type"));
  const cte = headers.get("content-transfer-encoding") || "";
  const disposition = String(headers.get("content-disposition") || "").toLowerCase();

  if (mimeType.startsWith("multipart/") && params.boundary) {
    const parts = splitMultipartBody(bodyText, params.boundary);
    for (const part of parts) {
      collectTextBodies(part, out, depth + 1);
    }
    return;
  }

  if (disposition.startsWith("attachment")) return;

  const charset = params.charset || "utf-8";
  if (mimeType === "text/plain") {
    out.plain.push(decodeBody(bodyText, cte, charset));
  } else if (mimeType === "text/html") {
    out.html.push(decodeBody(bodyText, cte, charset));
  }
}

export function parseInboundEmail(rawInput) {
  let rawStr;
  if (typeof rawInput === "string") {
    rawStr = rawInput;
  } else if (rawInput instanceof ArrayBuffer) {
    rawStr = latin1Decoder.decode(new Uint8Array(rawInput));
  } else if (ArrayBuffer.isView(rawInput)) {
    rawStr = latin1Decoder.decode(
      new Uint8Array(rawInput.buffer, rawInput.byteOffset, rawInput.byteLength),
    );
  } else {
    rawStr = String(rawInput || "");
  }

  const { headerText } = splitHeadersAndBody(rawStr);
  const headers = parseHeaders(headerText);
  const from = parseAddressHeader(headers.get("from") || "");
  const to = parseAddressHeader(headers.get("to") || "");
  const subject = decodeRfc2047(headers.get("subject") || "").trim();
  const messageId = (headers.get("message-id") || "").trim();

  const bodies = { plain: [], html: [] };
  collectTextBodies(rawStr, bodies);

  const htmlBody = bodies.html.join("\n").trim();
  const plainBody = bodies.plain.join("\n").trim();
  const textBody = plainBody || stripHtmlToText(htmlBody);
  const extractedUrls = extractUrls(`${subject}\n${textBody}\n${htmlBody}`);

  return {
    fromEmail: from.email,
    fromName: from.name,
    toAddress: to.email,
    subject,
    messageId,
    textBody,
    htmlBody,
    extractedUrls,
  };
}
