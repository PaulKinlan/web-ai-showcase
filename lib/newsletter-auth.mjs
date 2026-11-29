// lib/newsletter-auth.mjs — Fail-closed admin authentication (Cloudflare Access JWT + optional
// ADMIN_API_TOKEN fallback) and Web Crypto HMAC/SHA-256 token helpers for Web AI Showcase.
// Zero external dependencies; works identically in Cloudflare Workers and Node.js.

const encoder = new TextEncoder();
const decoder = new TextDecoder();

const DEFAULT_ADMIN_EMAIL = "paul.kinlan@gmail.com";
const JWKS_CACHE_TTL_MS = 5 * 60 * 1000;
const jwksCache = new Map();

export const ADMIN_SESSION_COOKIE = "webai_admin_session";

function bytesToHex(bytes) {
  return [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export function base64UrlEncode(input) {
  const bytes = typeof input === "string" ? encoder.encode(input) : new Uint8Array(input);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
}

export function base64UrlDecodeBytes(str) {
  const clean = String(str || "").replaceAll("-", "+").replaceAll("_", "/");
  const pad = clean.length % 4 === 0 ? "" : "=".repeat(4 - (clean.length % 4));
  const bin = atob(clean + pad);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

export function base64UrlDecodeText(str) {
  return decoder.decode(base64UrlDecodeBytes(str));
}

export async function sha256Hex(value) {
  const digest = await crypto.subtle.digest("SHA-256", encoder.encode(String(value ?? "")));
  return bytesToHex(new Uint8Array(digest));
}

export async function hashIp(ip, salt = "") {
  const clean = String(ip || "unknown").trim() || "unknown";
  return sha256Hex(`${salt || "webai-newsletter-ip"}:${clean}`);
}

export function timingSafeEqual(a, b) {
  const aBytes = encoder.encode(String(a ?? ""));
  const bBytes = encoder.encode(String(b ?? ""));
  const maxLen = Math.max(aBytes.length, bBytes.length, 1);
  let diff = aBytes.length ^ bBytes.length;
  for (let i = 0; i < maxLen; i++) {
    const x = i < aBytes.length ? aBytes[i] : 0;
    const y = i < bBytes.length ? bBytes[i] : 0;
    diff |= x ^ y;
  }
  return diff === 0;
}

export function randomToken(byteCount = 24) {
  const bytes = new Uint8Array(byteCount);
  crypto.getRandomValues(bytes);
  return base64UrlEncode(bytes);
}

async function importHmacKey(secret, usages) {
  return crypto.subtle.importKey(
    "raw",
    encoder.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    usages,
  );
}

export async function signToken(payload, secret) {
  if (!secret || typeof secret !== "string") {
    throw new Error("Token signing requires a non-empty secret");
  }
  const body = base64UrlEncode(JSON.stringify(payload));
  const key = await importHmacKey(secret, ["sign"]);
  const sig = await crypto.subtle.sign("HMAC", key, encoder.encode(body));
  return `${body}.${base64UrlEncode(sig)}`;
}

export async function verifyToken(token, secret, { nowMs = Date.now() } = {}) {
  if (!secret || typeof secret !== "string" || typeof token !== "string") return null;
  const parts = token.split(".");
  if (parts.length !== 2 || !parts[0] || !parts[1]) return null;
  try {
    const key = await importHmacKey(secret, ["verify"]);
    const sigBytes = base64UrlDecodeBytes(parts[1]);
    const ok = await crypto.subtle.verify("HMAC", key, sigBytes, encoder.encode(parts[0]));
    if (!ok) return null;
    const payload = JSON.parse(base64UrlDecodeText(parts[0]));
    if (!payload || typeof payload !== "object") return null;
    if (typeof payload.exp === "number" && nowMs > payload.exp) return null;
    return payload;
  } catch {
    return null;
  }
}

export function parseCookies(cookieHeader) {
  const out = new Map();
  if (!cookieHeader || typeof cookieHeader !== "string") return out;
  for (const part of cookieHeader.split(";")) {
    const eq = part.indexOf("=");
    if (eq <= 0) continue;
    const name = part.slice(0, eq).trim();
    const val = part.slice(eq + 1).trim();
    if (!name) continue;
    try {
      out.set(name, decodeURIComponent(val));
    } catch {
      out.set(name, val);
    }
  }
  return out;
}

export function getAdminEmails(env) {
  const raw = String(env?.ADMIN_EMAILS || DEFAULT_ADMIN_EMAIL);
  return raw
    .split(",")
    .map((e) => e.trim().toLowerCase())
    .filter(Boolean);
}

export function normalizeAccessTeamDomain(rawDomain) {
  const trimmed = String(rawDomain || "").trim().toLowerCase().replace(/^https?:\/\//, "").replace(
    /\/+$/,
    "",
  );
  if (!trimmed) return null;
  if (/^[a-z0-9-]+$/.test(trimmed)) return `${trimmed}.cloudflareaccess.com`;
  if (/^[a-z0-9-]+\.cloudflareaccess\.com$/.test(trimmed)) return trimmed;
  return null;
}

export function clearJwksCache() {
  jwksCache.clear();
}

async function fetchJwksKeys(
  domain,
  { fetchFn = fetch, forceRefresh = false, nowMs = Date.now() } = {},
) {
  const cached = jwksCache.get(domain);
  if (!forceRefresh && cached && nowMs - cached.fetchedAt < JWKS_CACHE_TTL_MS) {
    return cached.keys;
  }
  const certsUrl = `https://${domain}/cdn-cgi/access/certs`;
  const res = await fetchFn(certsUrl, { headers: { accept: "application/json" } });
  if (!res || !res.ok) {
    throw new Error(`Failed to fetch Cloudflare Access JWKS (${res?.status ?? "network"})`);
  }
  const data = await res.json();
  const keys = Array.isArray(data?.keys) ? data.keys : [];
  jwksCache.set(domain, { keys, fetchedAt: nowMs });
  return keys;
}

export async function verifyAccessJwt(
  jwt,
  env,
  { fetchFn = fetch, nowSec = Math.floor(Date.now() / 1000) } = {},
) {
  if (!jwt || typeof jwt !== "string") {
    return { ok: false, status: 401, reason: "Missing Cloudflare Access token" };
  }
  const domain = normalizeAccessTeamDomain(env?.CF_ACCESS_TEAM_DOMAIN);
  const expectedAud = String(env?.CF_ACCESS_AUD || "").trim();
  if (!domain || !expectedAud) {
    return { ok: false, status: 403, reason: "Cloudflare Access is not configured" };
  }

  const parts = jwt.split(".");
  if (parts.length !== 3 || !parts[0] || !parts[1] || !parts[2]) {
    return { ok: false, status: 403, reason: "Malformed Access JWT" };
  }

  let header;
  let payload;
  try {
    header = JSON.parse(base64UrlDecodeText(parts[0]));
    payload = JSON.parse(base64UrlDecodeText(parts[1]));
  } catch {
    return { ok: false, status: 403, reason: "Unreadable Access JWT" };
  }

  if (header?.alg !== "RS256" || typeof header?.kid !== "string" || !header.kid) {
    return { ok: false, status: 403, reason: "Unsupported Access JWT algorithm" };
  }

  let keys;
  try {
    keys = await fetchJwksKeys(domain, { fetchFn, nowMs: nowSec * 1000 });
  } catch {
    return { ok: false, status: 403, reason: "Access JWKS unavailable" };
  }

  let jwk = keys.find((k) => k?.kid === header.kid);
  if (!jwk) {
    try {
      keys = await fetchJwksKeys(domain, { fetchFn, forceRefresh: true, nowMs: nowSec * 1000 });
      jwk = keys.find((k) => k?.kid === header.kid);
    } catch {
      jwk = null;
    }
  }
  if (!jwk) {
    return { ok: false, status: 403, reason: "Unknown Access signing key" };
  }

  let verified = false;
  try {
    const publicKey = await crypto.subtle.importKey(
      "jwk",
      jwk,
      { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
      false,
      ["verify"],
    );
    const sigBytes = base64UrlDecodeBytes(parts[2]);
    const signedInput = encoder.encode(`${parts[0]}.${parts[1]}`);
    verified = await crypto.subtle.verify("RSASSA-PKCS1-v1_5", publicKey, sigBytes, signedInput);
  } catch {
    verified = false;
  }
  if (!verified) {
    return { ok: false, status: 403, reason: "Invalid Access JWT signature" };
  }

  const audList = Array.isArray(payload?.aud)
    ? payload.aud
    : typeof payload?.aud === "string"
    ? [payload.aud]
    : [];
  if (!audList.includes(expectedAud)) {
    return { ok: false, status: 403, reason: "Access JWT audience mismatch" };
  }

  const expectedIss = `https://${domain}`;
  if (String(payload?.iss || "").replace(/\/+$/, "") !== expectedIss) {
    return { ok: false, status: 403, reason: "Access JWT issuer mismatch" };
  }

  if (typeof payload?.exp !== "number" || nowSec >= payload.exp) {
    return { ok: false, status: 403, reason: "Access JWT expired" };
  }
  if (typeof payload?.nbf === "number" && nowSec < payload.nbf - 60) {
    return { ok: false, status: 403, reason: "Access JWT not yet active" };
  }

  const email = String(payload?.email || "").trim().toLowerCase();
  const allowedEmails = getAdminEmails(env);
  if (!email || !allowedEmails.includes(email)) {
    return { ok: false, status: 403, reason: "Access identity is not an authorized admin" };
  }

  return { ok: true, method: "cloudflare-access", email };
}

export async function createAdminSessionCookieValue(env, { ttlMs = 12 * 60 * 60 * 1000 } = {}) {
  const apiToken = String(env?.ADMIN_API_TOKEN || "").trim();
  const secret = String(env?.NEWSLETTER_SECRET || apiToken).trim();
  if (!apiToken || !secret) {
    throw new Error("ADMIN_API_TOKEN is required to issue an admin session cookie");
  }
  const tokHash = await sha256Hex(apiToken);
  return signToken(
    { role: "admin", tokHash, exp: Date.now() + ttlMs },
    secret,
  );
}

export async function verifyAdminRequest(
  request,
  env = {},
  { fetchFn = fetch, nowSec = Math.floor(Date.now() / 1000) } = {},
) {
  const cookies = parseCookies(request.headers.get("cookie"));
  const accessJwt = request.headers.get("cf-access-jwt-assertion") ||
    cookies.get("CF_Authorization") || "";

  if (accessJwt) {
    return verifyAccessJwt(accessJwt, env, { fetchFn, nowSec });
  }

  const configuredToken = String(env?.ADMIN_API_TOKEN || "").trim();
  if (configuredToken) {
    const authHeader = request.headers.get("authorization") || "";
    const bearerMatch = /^Bearer\s+(.+)$/i.exec(authHeader);
    if (bearerMatch) {
      if (timingSafeEqual(bearerMatch[1].trim(), configuredToken)) {
        return {
          ok: true,
          method: "api-token",
          email: getAdminEmails(env)[0] || DEFAULT_ADMIN_EMAIL,
        };
      }
      return { ok: false, status: 403, reason: "Invalid admin bearer token" };
    }

    const sessionCookie = cookies.get(ADMIN_SESSION_COOKIE) || "";
    if (sessionCookie) {
      const secret = String(env?.NEWSLETTER_SECRET || configuredToken).trim();
      const payload = await verifyToken(sessionCookie, secret, { nowMs: nowSec * 1000 });
      const expectedHash = await sha256Hex(configuredToken);
      if (payload?.role === "admin" && timingSafeEqual(payload.tokHash, expectedHash)) {
        return {
          ok: true,
          method: "session-cookie",
          email: getAdminEmails(env)[0] || DEFAULT_ADMIN_EMAIL,
        };
      }
      return { ok: false, status: 401, reason: "Invalid or expired admin session" };
    }
  }

  return { ok: false, status: 401, reason: "Admin authentication required" };
}
