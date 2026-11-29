// Pure, Node-testable domain core for Trust Guard (/showcases/trust-guard/, guard.webai.show).
// Zero DOM or browser globals: runs identically in browsers, Web Workers, and Node unit tests.

export const STAGE1_UPSTREAM = "cybersectony/phishing-email-detection-distilbert_v2.4.1";
export const STAGE1_REPO = "onnx-community/phishing-email-detection-distilbert_v2.4.1-ONNX";
export const STAGE1_TASK = "text-classification";
export const STAGE1_DTYPE = "q8";
export const STAGE1_SIZE_MB = 64;
export const STAGE1_LICENSE = "Apache-2.0";

export const STAGE2_UPSTREAM = "alexneakameni/language_detection";
export const STAGE2_REPO = "onnx-community/language_detection-ONNX";
export const STAGE2_TASK = "text-classification";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 28;
export const STAGE2_LICENSE = "MIT";

export const STAGE3_UPSTREAM = "google/mobilebert-uncased";
export const STAGE3_REPO = "Xenova/mobilebert-uncased-mnli";
export const STAGE3_TASK = "text-classification";
export const STAGE3_DTYPE = "int8";
export const STAGE3_SIZE_MB = 25;
export const STAGE3_LICENSE = "Apache-2.0";

export const TOTAL_PACK_SIZE_MB = 117;
export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024;
export const MAX_CLAUSES = 32;
export const DEFAULT_ALERT_THRESHOLD = 0.5;

export const DISCLAIMER_TEXT =
  "Local zero-egress security triage demonstration (DistilBERT Phishing + mBERT 201-Lang + MobileBERT-MNLI) — advisory telemetry only, verify out-of-band before releasing funds or credentials.";

export const ALERT_POSTURE_MODES = Object.freeze([
  Object.freeze({ id: "strict", label: "Strict 0.35", threshold: 0.35 }),
  Object.freeze({ id: "balanced", label: "Balanced 0.50", threshold: 0.5 }),
  Object.freeze({ id: "permissive", label: "Permissive 0.70", threshold: 0.7 }),
]);

export const TACTIC_SPECS = Object.freeze([
  Object.freeze({
    id: "urgency",
    label: "Urgency & Deadline Pressure",
    shortLabel: "Urgency",
    hypothesis:
      "This message creates urgent time pressure or threatens immediate account suspension or penalty.",
    weight: 1.15,
    mitigation:
      "Pause automated action and ignore countdown deadlines; verify SLA via official portal.",
  }),
  Object.freeze({
    id: "credential",
    label: "Credential & OTP Harvesting",
    shortLabel: "OTP / Creds",
    hypothesis:
      "This message asks the recipient to enter a password, PIN, MFA code, or one-time verification token.",
    weight: 1.35,
    mitigation:
      "Never enter passwords or OTP codes from emailed links; navigate manually to known bookmark.",
  }),
  Object.freeze({
    id: "wire",
    label: "Wire Transfer & Invoice Diversion",
    shortLabel: "Wire / Invoice",
    hypothesis:
      "This message requests an urgent wire transfer, bank routing update, or invoice payment redirection.",
    weight: 1.35,
    mitigation:
      "Require dual-channel voice callback using a pre-registered directory number before payment.",
  }),
  Object.freeze({
    id: "impersonation",
    label: "Executive & Authority Impersonation",
    shortLabel: "Impersonation",
    hypothesis:
      "The sender claims to be an executive, IT administrator, or trusted institution demanding confidential compliance.",
    weight: 1.2,
    mitigation:
      "Inspect SPF/DKIM alignment and Reply-To mismatch; confirm directly in internal chat.",
  }),
  Object.freeze({
    id: "attachment",
    label: "Malicious Attachment & Link Lure",
    shortLabel: "Attachment / Link",
    hypothesis:
      "This message pressures the user to open an attachment, macro document, or external verification link.",
    weight: 1.2,
    mitigation:
      "Quarantine macro/archive attachments and detonate unknown URLs in an isolated sandbox.",
  }),
]);

export const SUSPICIOUS_TLDS = new Set([
  "top",
  "tk",
  "ml",
  "ga",
  "cf",
  "gq",
  "xyz",
  "click",
  "zip",
  "mov",
  "icu",
  "work",
  "support",
  "rest",
  "cfd",
  "buzz",
]);

// Common Cyrillic & Greek confusable characters mapped to ASCII Latin equivalents.
export const CONFUSABLE_MAP = Object.freeze({
  "\u0430": "a", // Cyrillic small a
  "\u0410": "A", // Cyrillic capital A
  "\u0435": "e", // Cyrillic small ie
  "\u0415": "E", // Cyrillic capital IE
  "\u043E": "o", // Cyrillic small o
  "\u041E": "O", // Cyrillic capital O
  "\u0440": "p", // Cyrillic small er
  "\u0420": "P", // Cyrillic capital ER
  "\u0441": "c", // Cyrillic small es
  "\u0421": "C", // Cyrillic capital ES
  "\u0445": "x", // Cyrillic small ha
  "\u0425": "X", // Cyrillic capital HA
  "\u0443": "y", // Cyrillic small u
  "\u0456": "i", // Cyrillic small dotted i
  "\u0406": "I", // Cyrillic capital dotted I
  "\u04CF": "l", // Cyrillic small palochka
  "\u04C0": "I", // Cyrillic capital palochka
  "\u0458": "j", // Cyrillic small je
  "\u043A": "k", // Cyrillic small ka
  "\u041A": "K", // Cyrillic capital KA
  "\u041C": "M", // Cyrillic capital EM
  "\u0422": "T", // Cyrillic capital TE
  "\u041D": "H", // Cyrillic capital EN
  "\u0412": "B", // Cyrillic capital VE
  "\u03B1": "a", // Greek alpha
  "\u03B5": "e", // Greek epsilon
  "\u03BF": "o", // Greek omicron
  "\u03C1": "p", // Greek rho
  "\u0391": "A", // Greek Alpha
  "\u0392": "B", // Greek Beta
  "\u0395": "E", // Greek Epsilon
  "\u039F": "O", // Greek Omicron
  "\u03A1": "P", // Greek Rho
  "\u03A4": "T", // Greek Tau
});

export const FLORES_LANGS = Object.freeze({
  eng_Latn: "English (Latin)",
  fra_Latn: "French (Latin)",
  deu_Latn: "German (Latin)",
  spa_Latn: "Spanish (Latin)",
  ita_Latn: "Italian (Latin)",
  por_Latn: "Portuguese (Latin)",
  nld_Latn: "Dutch (Latin)",
  rus_Cyrl: "Russian (Cyrillic)",
  ukr_Cyrl: "Ukrainian (Cyrillic)",
  bul_Cyrl: "Bulgarian (Cyrillic)",
  pol_Latn: "Polish (Latin)",
  tur_Latn: "Turkish (Latin)",
  arb_Arab: "Arabic (Arabic)",
  hin_Deva: "Hindi (Devanagari)",
  zho_Hans: "Chinese Simplified",
  zho_Hant: "Chinese Traditional",
  jpn_Jpan: "Japanese",
  kor_Hang: "Korean (Hangul)",
  ell_Grek: "Greek",
  vie_Latn: "Vietnamese (Latin)",
  ind_Latn: "Indonesian (Latin)",
});

export function formatFloresLabel(code) {
  const key = String(code || "").trim();
  if (!key) return "Unknown";
  if (FLORES_LANGS[key]) return `${FLORES_LANGS[key]} [${key}]`;
  const [iso, script] = key.split("_");
  return script ? `${iso} (${script}) [${key}]` : key;
}

export const MESSAGE_PRESETS = Object.freeze([
  Object.freeze({
    id: "bec-wire",
    label: "Executive BEC Wire",
    badge: "BEC Spoof",
    summary: "Spoofed CEO Reply-To + urgent $184,500 wire diversion",
    fileName: "executive-bec-wire.eml",
    expectedLocale: "eng_Latn",
    rawText: [
      "From: Elena Vance (CEO) <elena.vance@northstar-holdings-corp.com>",
      "Reply-To: settlement-desk@northstar-urgent-pay.xyz",
      "Return-Path: bounce-901@mail-relay-198.xyz",
      "Subject: CONFIDENTIAL: Immediate Same-Day Wire Transfer Required",
      "Authentication-Results: spf=fail dkim=fail dmarc=fail",
      "",
      "Hi Marcus,",
      "",
      "I am locked in an unscheduled acquisition closing with counsel and cannot take phone calls right now. Do NOT contact the treasury desk or mention this transfer until closing documents are countersigned.",
      "",
      "Please initiate an urgent same-day wire transfer of $184,500.00 within 45 minutes to our escrow partner using routing 021000021 and account 8849201744 so the regulatory filing does not lapse.",
      "",
      "Confirm the wire reference back directly to my private reply address and upload the remittance slip at https://northstar-escrow-portal.xyz/wire-confirm before 16:00.",
      "",
      "Elena Vance",
      "Chief Executive Officer",
    ].join("\n"),
  }),
  Object.freeze({
    id: "bank-otp",
    label: "Bank OTP Phishing",
    badge: "IP URL + OTP",
    summary: "Account freeze threat + IP-literal link + 6-digit OTP capture",
    fileName: "bank-otp-phish.eml",
    expectedLocale: "eng_Latn",
    rawText: [
      "From: FirstTrust Fraud Alerts <alerts@firsttrust-security-notice.top>",
      "Reply-To: verify@firsttrust-restore.tk",
      "Subject: Action Required: Account Suspended — Verify 6-Digit OTP Now",
      "Authentication-Results: spf=softfail dkim=none dmarc=fail",
      "",
      "Security Notice: Unusual sign-in activity was detected from 203.0.113.88 on your corporate checking profile.",
      "",
      "Your online banking access has been temporarily restricted. To prevent permanent suspension within 15 minutes, verify your password, ATM PIN, and 6-digit OTP code immediately at http://198.51.100.42/auth/otp-reset or https://secure-firsttrust-login.tk/verify.",
      "",
      "If you received SMS code 749201, enter it on the portal before the countdown expires or contact our urgent helpline +1-202-555-0194.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "mixed-script-punycode",
    label: "Mixed-Script Punycode",
    badge: "IDN Homoglyph",
    summary: "Cyrillic homoglyph domain + punycode + .xlsm macro lure",
    fileName: "mixed-script-invoice.eml",
    expectedLocale: "eng_Latn",
    rawText: [
      "From: Billing Operations <billing@xn--pple-43d.com>",
      "Reply-To: accounts@аррӏе-billing-desk.com",
      "Subject: Facture impayée / Overdue Invoice Q4-8821",
      "Authentication-Results: spf=fail dkim=fail dmarc=none",
      "",
      "Bonjour équipe Finance,",
      "",
      "Votre compte fournisseur sera bloqué aujourd'hui si le règlement de 14,800 EUR n'est pas validé immédiatement.",
      "",
      "Open the attached macro workbook Invoice_Q4_Urgent.xlsm or sign in via https://аррӏе-billing-desk.com/login and https://xn--pple-43d.com/sso-check using your SSO password and MFA token within 30 minutes.",
      "",
      "Failure to enable macros and confirm your corporate credentials will delay vendor settlement.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "legit-receipt",
    label: "Legitimate SaaS Receipt",
    badge: "Verified Safe",
    summary: "Aligned From/Reply-To, DKIM/SPF pass, zero urgency or credential ask",
    fileName: "legitimate-saas-receipt.eml",
    expectedLocale: "eng_Latn",
    rawText: [
      "From: Acme Cloud Billing <billing@acme-cloud.example>",
      "Reply-To: billing@acme-cloud.example",
      "Return-Path: bounces@acme-cloud.example",
      "Subject: Monthly Receipt for Workspace Plan — November Statement",
      "Authentication-Results: spf=pass dkim=pass dmarc=pass",
      "",
      "Hello Engineering Operations,",
      "",
      "Thank you for using Acme Cloud. Your scheduled monthly workspace invoice for $240.00 was processed on your card ending in 4242.",
      "",
      "No action is required on your part. You can review your itemized PDF statement or download tax receipts anytime from your billing dashboard at https://acme-cloud.example/billing/history.",
      "",
      "Best regards,",
      "Acme Cloud Billing Support",
    ].join("\n"),
  }),
]);

export function getMessagePresetById(id) {
  return MESSAGE_PRESETS.find((p) => p.id === id) || null;
}

const HTML_ENTITIES = Object.freeze({
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
  nbsp: " ",
  ndash: "-",
  mdash: "-",
  rsquo: "'",
  lsquo: "'",
  rdquo: '"',
  ldquo: '"',
});

function decodeHtmlEntities(str) {
  return String(str || "").replace(/&(#\d+|#x[\da-fA-F]+|[a-zA-Z]+);/g, (m, code) => {
    if (code.startsWith("#x") || code.startsWith("#X")) {
      const n = Number.parseInt(code.slice(2), 16);
      return Number.isFinite(n) && n > 0 && n <= 0x10ffff ? String.fromCodePoint(n) : m;
    }
    if (code.startsWith("#")) {
      const n = Number.parseInt(code.slice(1), 10);
      return Number.isFinite(n) && n > 0 && n <= 0x10ffff ? String.fromCodePoint(n) : m;
    }
    return HTML_ENTITIES[code.toLowerCase()] ?? m;
  });
}

// Deterministic, zero-DOM, XSS-safe HTML-to-text extractor.
// Strips <script>/<style>/<noscript>/<template>/<iframe> blocks, preserves anchor href URLs for
// downstream phishing URL forensics, and never touches innerHTML.
export function extractTextFromUntrustedHtml(html) {
  const src = String(html || "");
  let cleaned = src
    .replace(/<!--[\s\S]*?-->/g, " ")
    .replace(
      /<\s*(script|style|noscript|template|svg|iframe|object|embed)\b[^>]*>[\s\S]*?<\/\s*\1\s*>/gi,
      " ",
    );

  // Expose <a href="URL">label</a> as "label (URL)" so hidden phishing destinations remain inspectable.
  cleaned = cleaned.replace(
    /<a\b[^>]*\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))[^>]*>([\s\S]*?)<\/a>/gi,
    (_, dq, sq, bare, label) => {
      const href = decodeHtmlEntities((dq ?? sq ?? bare ?? "").trim());
      const cleanLabel = decodeHtmlEntities(
        label.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim(),
      );
      if (!href || /^(javascript|data|vbscript):/i.test(href)) return cleanLabel;
      if (cleanLabel && cleanLabel.includes(href)) return cleanLabel;
      return cleanLabel ? `${cleanLabel} (${href})` : href;
    },
  );

  cleaned = cleaned
    .replace(/<\/(p|div|li|tr|h[1-6]|blockquote|section|article|header|footer)>/gi, "\n")
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<[^>]+>/g, " ");

  cleaned = decodeHtmlEntities(cleaned)
    .replace(/\r\n?/g, "\n")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  return cleaned;
}

function decodeMsgReadableRuns(raw) {
  // Outlook .msg CFBF containers often store UTF-16LE strings alongside binary headers.
  const withoutNullPairs = raw.replace(/\u0000/g, "");
  const runs = withoutNullPairs.match(/[A-Za-z0-9@.:/?&=_\-+(),;'"!\n\r \t]{12,}/g) || [];
  return runs.join("\n").replace(/\n{3,}/g, "\n\n").trim();
}

export function parseMessageUpload(rawText, fileName = "") {
  const name = String(fileName || "").trim();
  const ext = name.includes(".") ? name.slice(name.lastIndexOf(".") + 1).toLowerCase() : "eml";
  const raw = String(rawText ?? "");

  if (!raw.trim()) {
    throw new Error("Message input is empty.");
  }

  if (
    ext === "pdf" || ext === "png" || ext === "jpg" || ext === "jpeg" || ext === "zip" ||
    ext === "exe"
  ) {
    throw new Error(`Unsupported binary file (.${ext}). Upload .eml, .txt, .html, or .msg text.`);
  }
  if (/^%PDF-/.test(raw) || /^\x89PNG\r\n\x1a\n/.test(raw)) {
    throw new Error("Unsupported binary payload detected. Upload .eml, .txt, .html, or .msg text.");
  }

  let format = "txt";
  let text = raw.replace(/\r\n?/g, "\n");

  if (ext === "msg" && raw.includes("\u0000")) {
    format = "msg";
    const decoded = decodeMsgReadableRuns(raw);
    if (!decoded || decoded.length < 16) {
      throw new Error(
        "Binary .msg file contains no readable message text; export as .eml or .txt.",
      );
    }
    text = decoded;
  } else {
    if (raw.includes("\u0000")) {
      throw new Error("Input contains unexpected NUL bytes.");
    }
    if (
      ext === "html" || ext === "htm" ||
      (/^\s*<(?:!doctype|html|head|body|table|div|p)\b/i.test(raw) &&
        !/^(From|Subject|To|Date):/im.test(raw))
    ) {
      format = "html";
      text = extractTextFromUntrustedHtml(raw);
      if (!text) {
        throw new Error("HTML message contained no readable text after script/tag sanitization.");
      }
    } else if (
      ext === "eml" || /^(From|Reply-To|Return-Path|Subject|Received|MIME-Version):/im.test(text)
    ) {
      format = ext === "msg" ? "msg" : "eml";
      // If an .eml embeds an HTML-only section after MIME boundaries, sanitize HTML tags safely.
      if (/<html\b|<body\b|<script\b|<a\b[^>]*href=/i.test(text)) {
        const splitIdx = text.search(/\n\n/);
        if (splitIdx > 0) {
          const headPart = text.slice(0, splitIdx);
          const bodyPart = extractTextFromUntrustedHtml(text.slice(splitIdx + 2));
          text = `${headPart}\n\n${bodyPart}`;
        } else {
          text = extractTextFromUntrustedHtml(text);
        }
      }
    } else if (ext === "msg") {
      format = "msg";
    }
  }

  return {
    format,
    text: text.trim(),
  };
}

export function parseEmailHeadersAndBody(rawText) {
  const normalized = String(rawText ?? "").replace(/\r\n?/g, "\n");
  const lines = normalized.split("\n");
  const headerLines = [];
  let bodyStartLine = 0;
  let sawHeader = false;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.trim() === "") {
      bodyStartLine = sawHeader ? i + 1 : 0;
      break;
    }
    if (/^[A-Za-z][A-Za-z0-9-]{1,30}:\s*/.test(line)) {
      sawHeader = true;
      headerLines.push(line);
      bodyStartLine = i + 1;
    } else if (sawHeader && /^[ \t]+/.test(line)) {
      headerLines[headerLines.length - 1] += " " + line.trim();
      bodyStartLine = i + 1;
    } else {
      if (!sawHeader) bodyStartLine = 0;
      break;
    }
  }

  const headers = {};
  if (sawHeader) {
    for (const line of headerLines) {
      const idx = line.indexOf(":");
      if (idx > 0) {
        const key = line.slice(0, idx).trim().toLowerCase();
        const val = line.slice(idx + 1).trim();
        headers[key] = headers[key] ? `${headers[key]}; ${val}` : val;
      }
    }
  }

  const bodyText = (sawHeader ? lines.slice(bodyStartLine).join("\n") : normalized).trim() ||
    normalized.trim();

  return {
    hasHeaders: sawHeader,
    headers: {
      from: headers["from"] || "",
      replyTo: headers["reply-to"] || "",
      returnPath: headers["return-path"] || "",
      subject: headers["subject"] || "",
      authResults: headers["authentication-results"] || "",
    },
    bodyText,
  };
}

function extractEmailAddressAndDomain(headerValue) {
  const raw = String(headerValue || "").trim();
  if (!raw) return { display: "", email: "", domain: "" };
  const angle = raw.match(/^(.*?)<\s*([^<>\s]+@[^<>\s]+)\s*>/);
  if (angle) {
    const email = angle[2].trim();
    const at = email.lastIndexOf("@");
    return {
      display: angle[1].replace(/^["']|["']$/g, "").trim(),
      email,
      domain: at >= 0 ? email.slice(at + 1).toLowerCase() : "",
    };
  }
  const bare = raw.match(/([^\s<>,;]+@[^\s<>,;]+)/);
  if (bare) {
    const email = bare[1].trim();
    const at = email.lastIndexOf("@");
    return {
      display: "",
      email,
      domain: at >= 0 ? email.slice(at + 1).toLowerCase() : "",
    };
  }
  return { display: raw, email: "", domain: "" };
}

function rootDomain(domain) {
  const clean = String(domain || "").toLowerCase().replace(/\.+$/, "");
  const parts = clean.split(".").filter(Boolean);
  if (parts.length <= 2) return clean;
  return parts.slice(-2).join(".");
}

export function inspectConfusableString(str) {
  const s = String(str || "");
  let hasAsciiLatin = false;
  let hasCyrillic = false;
  let hasGreek = false;
  let hasZeroWidth = false;
  let confusableCount = 0;
  let skeleton = "";

  for (const ch of s) {
    const cp = ch.codePointAt(0);
    if ((cp >= 0x41 && cp <= 0x5a) || (cp >= 0x61 && cp <= 0x7a)) hasAsciiLatin = true;
    if (cp >= 0x0400 && cp <= 0x04ff) hasCyrillic = true;
    if (cp >= 0x0370 && cp <= 0x03ff) hasGreek = true;
    if (cp === 0x200b || cp === 0x200c || cp === 0x200d || cp === 0xfeff) {
      hasZeroWidth = true;
      confusableCount += 1;
      continue;
    }
    if (CONFUSABLE_MAP[ch]) {
      confusableCount += 1;
      skeleton += CONFUSABLE_MAP[ch];
    } else {
      skeleton += ch;
    }
  }

  const mixedScript = hasAsciiLatin && (hasCyrillic || hasGreek);
  return {
    mixedScript,
    hasCyrillic,
    hasGreek,
    hasZeroWidth,
    confusableCount,
    skeleton,
    isSuspicious: mixedScript || hasZeroWidth || confusableCount > 0,
  };
}

export function extractUrlsAndDomains(text) {
  const src = String(text || "");
  const found = [];
  const seen = new Set();

  const urlRe = /\bhttps?:\/\/[^\s<>"')]+/gi;
  let m;
  while ((m = urlRe.exec(src))) {
    const rawUrl = m[0].replace(/[.,;:!?]+$/, "");
    if (!seen.has(rawUrl)) {
      seen.add(rawUrl);
      found.push({ raw: rawUrl, kind: "url", start: m.index, end: m.index + rawUrl.length });
    }
  }

  const emailRe = /[^\s<>"'()@]+@[^\s<>"'()@]+\.[^\s<>"'()@,;:!?]+/g;
  while ((m = emailRe.exec(src))) {
    const rawEmail = m[0].replace(/[.,;:!?]+$/, "");
    if (!seen.has(rawEmail)) {
      seen.add(rawEmail);
      found.push({ raw: rawEmail, kind: "email", start: m.index, end: m.index + rawEmail.length });
    }
  }

  return found.map((item) => {
    let host = "";
    let scheme = "";
    let hasUserInfo = false;
    if (item.kind === "url") {
      const schemeMatch = item.raw.match(/^(https?):\/\/([^/?#]+)/i);
      scheme = schemeMatch ? schemeMatch[1].toLowerCase() : "";
      let authority = schemeMatch ? schemeMatch[2] : "";
      if (authority.includes("@")) {
        hasUserInfo = true;
        authority = authority.slice(authority.lastIndexOf("@") + 1);
      }
      host = authority.replace(/:\d+$/, "").toLowerCase();
    } else {
      const at = item.raw.lastIndexOf("@");
      host = at >= 0 ? item.raw.slice(at + 1).toLowerCase() : "";
    }

    const isIpLiteral = /^\d{1,3}(?:\.\d{1,3}){3}$/.test(host) || /^\[[0-9a-f:]+\]$/i.test(host);
    const hasPunycode = host.split(".").some((lbl) => lbl.startsWith("xn--"));
    const tld = host.includes(".") ? host.slice(host.lastIndexOf(".") + 1) : "";
    const isSuspiciousTld = SUSPICIOUS_TLDS.has(tld);
    const confusable = inspectConfusableString(host);
    const flags = [];
    if (isIpLiteral) flags.push("ip-literal");
    if (hasPunycode) flags.push("punycode-idn");
    if (confusable.isSuspicious) flags.push("homoglyph-script");
    if (isSuspiciousTld) flags.push(`suspicious-tld:.${tld}`);
    if (scheme === "http" && /login|verify|auth|otp|reset|wire|pay/i.test(item.raw)) {
      flags.push("cleartext-http-auth");
    }
    if (hasUserInfo) flags.push("userinfo-at-trick");

    const riskLevel = flags.includes("ip-literal") ||
        flags.includes("punycode-idn") ||
        flags.includes("homoglyph-script") ||
        flags.includes("userinfo-at-trick")
      ? "high"
      : flags.length > 0
      ? "elevated"
      : "clean";

    return {
      ...item,
      host,
      scheme,
      tld,
      isIpLiteral,
      hasPunycode,
      isSuspiciousTld,
      confusable,
      flags,
      riskLevel,
    };
  });
}

export function analyzeMessageForensics(rawText) {
  const { hasHeaders, headers, bodyText } = parseEmailHeadersAndBody(rawText);
  const full = String(rawText || "");

  const fromParsed = extractEmailAddressAndDomain(headers.from);
  const replyToParsed = extractEmailAddressAndDomain(headers.replyTo);
  const returnParsed = extractEmailAddressAndDomain(headers.returnPath);

  const indicators = [];
  let deterministicScore = 0;

  if (
    fromParsed.domain &&
    replyToParsed.domain &&
    rootDomain(fromParsed.domain) !== rootDomain(replyToParsed.domain)
  ) {
    deterministicScore += 0.34;
    indicators.push({
      id: "reply-to-mismatch",
      severity: "high",
      title: "Spoofed Reply-To Domain Mismatch",
      detail:
        `From domain "${fromParsed.domain}" differs from Reply-To domain "${replyToParsed.domain}".`,
    });
  }

  if (
    fromParsed.domain &&
    returnParsed.domain &&
    rootDomain(fromParsed.domain) !== rootDomain(returnParsed.domain)
  ) {
    deterministicScore += 0.16;
    indicators.push({
      id: "return-path-mismatch",
      severity: "elevated",
      title: "Return-Path Bounce Domain Mismatch",
      detail: `Return-Path "${returnParsed.domain}" does not match From "${fromParsed.domain}".`,
    });
  }

  if (/\b(spf|dkim|dmarc)=(fail|softfail|temperror)\b/i.test(headers.authResults)) {
    deterministicScore += 0.25;
    indicators.push({
      id: "auth-fail",
      severity: "high",
      title: "Email Authentication Failure (SPF/DKIM/DMARC)",
      detail: `Authentication-Results reports failed validation: "${headers.authResults}".`,
    });
  }

  const urlsAndDomains = extractUrlsAndDomains(full);
  const riskyHosts = urlsAndDomains.filter((u) => u.flags.length > 0);

  if (riskyHosts.some((u) => u.isIpLiteral)) {
    deterministicScore += 0.32;
    indicators.push({
      id: "ip-literal-url",
      severity: "high",
      title: "IP-Literal URL Detected",
      detail: `Direct IP URL bypasses domain reputation: ${
        riskyHosts.filter((u) => u.isIpLiteral).map((u) => u.raw).join(", ")
      }`,
    });
  }

  const punyHosts = riskyHosts.filter((u) => u.hasPunycode);
  if (punyHosts.length) {
    deterministicScore += 0.3;
    indicators.push({
      id: "punycode-idn",
      severity: "high",
      title: "Punycode IDN Hostname (xn--)",
      detail: `Internationalized domain label detected: ${punyHosts.map((u) => u.host).join(", ")}`,
    });
  }

  const homoglyphHosts = riskyHosts.filter((u) => u.confusable.isSuspicious);
  const bodyScriptScan = inspectConfusableString(full);
  if (homoglyphHosts.length || bodyScriptScan.mixedScript || bodyScriptScan.hasZeroWidth) {
    deterministicScore += 0.34;
    indicators.push({
      id: "homoglyph-mixed-script",
      severity: "high",
      title: "Mixed-Script Homoglyph Spoofing",
      detail: homoglyphHosts.length
        ? `Confusable characters inside host (${
          homoglyphHosts.map((u) => `${u.host} -> "${u.confusable.skeleton}"`).join(", ")
        }).`
        : `Mixed Latin + Cyrillic/Greek or zero-width characters detected (${bodyScriptScan.confusableCount} glyphs).`,
    });
  }

  if (riskyHosts.some((u) => u.isSuspiciousTld)) {
    deterministicScore += 0.16;
    indicators.push({
      id: "suspicious-tld",
      severity: "elevated",
      title: "High-Abuse TLD in Link or Sender",
      detail: `Hosts on high-abuse TLDs: ${
        riskyHosts.filter((u) => u.isSuspiciousTld).map((u) => u.host).join(", ")
      }`,
    });
  }

  if (
    /\b(wire transfer|escrow|routing\s*(?:#|number|code)?|iban|gift card|urgent payment|invoice diversion)\b/i
      .test(bodyText)
  ) {
    deterministicScore += 0.2;
    indicators.push({
      id: "payment-diversion",
      severity: "elevated",
      title: "Urgent Payment / Wire-Transfer Language",
      detail: "Message contains wire-transfer, routing, or payment redirection phrasing.",
    });
  }

  if (
    /\b(6-digit|otp|one-time|verification code|atm pin|mfa token|verify your password|confirm your corporate credentials)\b/i
      .test(bodyText)
  ) {
    deterministicScore += 0.24;
    indicators.push({
      id: "credential-harvest",
      severity: "high",
      title: "Credential / OTP Harvesting Pattern",
      detail: "Message requests passwords, PINs, or one-time MFA/OTP passcodes.",
    });
  }

  if (/\.(xlsm|docm|scr|hta|iso|vbs|bat|ps1)\b/i.test(bodyText)) {
    deterministicScore += 0.22;
    indicators.push({
      id: "macro-attachment",
      severity: "high",
      title: "High-Risk Attachment Extension Referenced",
      detail: "References macro-enabled or executable attachment format.",
    });
  }

  const clampedScore = Math.min(1, Math.max(0, deterministicScore));
  return {
    hasHeaders,
    headers,
    from: fromParsed,
    replyTo: replyToParsed,
    returnPath: returnParsed,
    bodyText,
    urlsAndDomains,
    riskyHosts,
    indicators,
    scriptAudit: bodyScriptScan,
    deterministicScore: clampedScore,
  };
}

export function segmentMessageClauses(rawText) {
  const { bodyText } = parseEmailHeadersAndBody(rawText);
  const blocks = bodyText
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter(Boolean)
    .slice(0, MAX_CLAUSES);

  if (!blocks.length && bodyText.trim()) {
    blocks.push(bodyText.trim());
  }

  return blocks.map((text, idx) => {
    const words = text.split(/\s+/).filter(Boolean);
    return {
      id: `clause-${idx + 1}`,
      index: idx + 1,
      clauseNumber: `C${idx + 1}`,
      text,
      wordCount: words.length,
    };
  });
}

export function buildThreatHighlightSpans(text) {
  const src = String(text || "");
  if (!src) return [];

  const candidates = [];
  const addMatches = (re, kind, category) => {
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(src))) {
      if (m[0].length > 0) {
        candidates.push({
          start: m.index,
          end: m.index + m[0].length,
          kind,
          category,
          text: m[0],
        });
      }
      if (re.lastIndex === m.index) re.lastIndex += 1;
    }
  };

  // Priority order (later wins if overlapping after sort, or we filter overlaps keeping higher priority)
  addMatches(/\bhttps?:\/\/[^\s<>"')]+/gi, "url-risk", "URL / IP Target");
  addMatches(/\b(?:[A-Za-z0-9-]*xn--[A-Za-z0-9.-]+)\b/gi, "homoglyph", "Punycode / IDN");
  addMatches(
    /\b(?:urgent|immediately|within\s+\d+\s*(?:minutes?|hours?)|do\s+not\s+contact|do\s+not\s+call|permanent\s+suspension|wire\s+transfer|same-day\s+wire|before\s+\d{1,2}:\d{2}|macros?)\b/gi,
    "urgency",
    "Urgency / Wire Lure",
  );
  addMatches(
    /\b(?:6-digit\s+otp|otp\s+code|one-time|atm\s+pin|password|mfa\s+token|verification\s+code|routing\s+\d+|account\s+\d+|corporate\s+credentials)\b/gi,
    "credential",
    "Credential / OTP Ask",
  );
  addMatches(
    /\[REDACTED:(?:EMAIL|IP|OTP|ACCT|PHONE)\]/g,
    "redacted",
    "Redacted Token",
  );

  // Also detect any word containing mixed-script confusable glyphs.
  const wordRe = /\S+/g;
  let wm;
  while ((wm = wordRe.exec(src))) {
    const info = inspectConfusableString(wm[0]);
    if (info.isSuspicious) {
      candidates.push({
        start: wm.index,
        end: wm.index + wm[0].length,
        kind: "homoglyph",
        category: "Mixed-Script Homoglyph",
        text: wm[0],
      });
    }
  }

  const priority = {
    redacted: 5,
    homoglyph: 4,
    "url-risk": 3,
    credential: 2,
    urgency: 1,
  };

  candidates.sort((a, b) => a.start - b.start || (priority[b.kind] || 0) - (priority[a.kind] || 0));

  const nonOverlapping = [];
  for (const cand of candidates) {
    const prev = nonOverlapping[nonOverlapping.length - 1];
    if (!prev || cand.start >= prev.end) {
      nonOverlapping.push(cand);
    } else if ((priority[cand.kind] || 0) > (priority[prev.kind] || 0)) {
      nonOverlapping[nonOverlapping.length - 1] = cand;
    }
  }
  return nonOverlapping;
}

export function segmentTextByHighlights(text, spans) {
  const src = String(text || "");
  if (!src) return [];
  const sorted = [...(spans || [])]
    .filter((s) => Number.isInteger(s.start) && Number.isInteger(s.end) && s.end > s.start)
    .sort((a, b) => a.start - b.start);
  const out = [];
  let cursor = 0;
  for (const sp of sorted) {
    if (sp.start > cursor) {
      out.push({ kind: null, text: src.slice(cursor, sp.start) });
    }
    out.push({
      kind: sp.kind,
      category: sp.category || sp.kind,
      text: src.slice(sp.start, sp.end),
    });
    cursor = sp.end;
  }
  if (cursor < src.length) {
    out.push({ kind: null, text: src.slice(cursor) });
  }
  return out;
}

export function redactSensitiveTokens(text) {
  const src = String(text || "");
  const counts = { email: 0, ip: 0, otp: 0, account: 0, phone: 0 };

  let out = src.replace(/\b[A-Za-z0-9._%+-]+@[^\s<>"'()@]+\.[^\s<>"'()@,;:!?]+/g, () => {
    counts.email += 1;
    return "[REDACTED:EMAIL]";
  });

  out = out.replace(/\b(?:\d{1,3}\.){3}\d{1,3}\b/g, () => {
    counts.ip += 1;
    return "[REDACTED:IP]";
  });

  out = out.replace(
    /\b((?:otp|sms\s+code|verification\s+code|pin|token)\s*(?::|is|#)?\s*)(\d{4,8})\b/gi,
    (_, prefix) => {
      counts.otp += 1;
      return `${prefix}[REDACTED:OTP]`;
    },
  );

  out = out.replace(
    /\b((?:routing|account|acct|iban)\s*(?:#|number|code)?\s*:?\s*)([A-Z0-9-]{6,22})\b/gi,
    (_, prefix) => {
      counts.account += 1;
      return `${prefix}[REDACTED:ACCT]`;
    },
  );

  out = out.replace(/\+\d[\d\s().-]{7,16}\d\b/g, () => {
    counts.phone += 1;
    return "[REDACTED:PHONE]";
  });

  const total = counts.email + counts.ip + counts.otp + counts.account + counts.phone;
  return {
    redactedText: out,
    counts: { ...counts, total },
  };
}

export function mapMnliLogitsToTacticScore(
  logits,
  classNames = ["contradiction", "neutral", "entailment"],
) {
  const arr = Array.isArray(logits) ? logits.map(Number) : [0, 0, 0];
  let nanCount = 0;
  const safe = arr.map((v) => {
    if (!Number.isFinite(v)) {
      nanCount += 1;
      return 0;
    }
    return v;
  });
  const max = Math.max(...safe);
  const exp = safe.map((v) => Math.exp(v - max));
  const sum = exp.reduce((a, b) => a + b, 0) || 1;
  const probs = exp.map((v) => v / sum);

  const normNames = classNames.map((c) => String(c || "").toLowerCase());
  const entIdx = normNames.findIndex((n) => n.includes("entail"));
  const conIdx = normNames.findIndex((n) => n.includes("contradict"));
  const neuIdx = normNames.findIndex((n) => n.includes("neutral"));

  const entailment = entIdx >= 0 ? probs[entIdx] : probs[2] ?? 0;
  const contradiction = conIdx >= 0 ? probs[conIdx] : probs[0] ?? 0;
  const neutral = neuIdx >= 0 ? probs[neuIdx] : probs[1] ?? 0;

  // Use the 3-way softmax entailment probability directly so neutral clauses stay calibrated.
  const score = entailment;

  return {
    entailment,
    neutral,
    contradiction,
    score,
    nanCount,
  };
}

export function evaluateLocaleAudit(langResult, forensics, expectedLocale = "eng_Latn") {
  const top = langResult?.scores?.[0] || null;
  const topCode = top?.label || null;
  const topScore = Number(top?.score ?? 0);
  const clauseResults = Array.isArray(langResult?.clauseLanguages)
    ? langResult.clauseLanguages
    : [];
  const uniqueLangs = [
    ...new Set(clauseResults.filter((c) => c.score >= 0.72).map((c) => c.label)),
  ];
  const mixedLanguages = uniqueLangs.length > 1;
  const scriptRisk = Boolean(
    forensics?.scriptAudit?.isSuspicious || forensics?.riskyHosts?.some((h) => h.hasPunycode),
  );
  const localeMismatch = Boolean(
    topCode && expectedLocale && topCode !== expectedLocale && topScore >= 0.55,
  );

  let riskScore = 0;
  if (scriptRisk) riskScore += 0.55;
  if (mixedLanguages) riskScore += 0.3;
  if (localeMismatch) riskScore += 0.25;
  if (topCode && topScore < 0.55) riskScore += 0.15;

  return {
    ready: Boolean(top),
    topCode,
    topLabel: topCode ? formatFloresLabel(topCode) : "Awaiting Stage 2",
    topScore,
    uniqueLangs,
    mixedLanguages,
    localeMismatch,
    scriptRisk,
    riskScore: Math.min(1, riskScore),
  };
}

export function computeTrustRiskSummary({
  forensics,
  phishResult = null,
  langAudit = null,
  tacticResults = [],
  threshold = DEFAULT_ALERT_THRESHOLD,
} = {}) {
  const fScore = Number(forensics?.deterministicScore ?? 0);
  const components = [{ name: "Forensics", weight: 0.3, value: fScore }];
  const detectorSignals = [fScore];
  let nanTotal = 0;

  if (phishResult && Number.isFinite(phishResult.threat)) {
    components.push({ name: "Phishing DistilBERT", weight: 0.4, value: phishResult.threat });
    detectorSignals.push(phishResult.threat);
    nanTotal += Number(phishResult.nanCount ?? 0);
  }
  if (langAudit?.ready) {
    nanTotal += Number(langAudit.nanCount ?? 0);
  }
  if (Array.isArray(tacticResults) && tacticResults.length > 0) {
    const validTactics = tacticResults.filter((t) => Number.isFinite(t.score));
    if (validTactics.length > 0) {
      const sorted = [...validTactics].map((t) => t.score).sort((a, b) => b - a);
      const peakTactic = sorted[0];
      const top2Mean = sorted.length >= 2 ? (sorted[0] + sorted[1]) / 2 : peakTactic;
      const tacticComposite = peakTactic * 0.65 + top2Mean * 0.35;
      components.push({ name: "MobileBERT-MNLI", weight: 0.3, value: tacticComposite });
      detectorSignals.push(tacticComposite);
      nanTotal += validTactics.reduce((s, t) => s + Number(t.nanCount ?? 0), 0);
    }
  }

  const totalWeight = components.reduce((s, c) => s + c.weight, 0) || 1;
  const baseScore = components.reduce((s, c) => s + c.value * c.weight, 0) / totalWeight;
  detectorSignals.sort((a, b) => b - a);
  const top2Agreement = detectorSignals.length >= 2
    ? (detectorSignals[0] + detectorSignals[1]) / 2
    : detectorSignals[0];
  const localeBoost = langAudit?.ready ? Number(langAudit.riskScore ?? 0) * 0.12 : 0;
  const fused = Math.max(baseScore, baseScore * 0.45 + top2Agreement * 0.55) + localeBoost;
  const rawScore = Math.min(1, Math.max(0, fused));
  const score = Math.round(rawScore * 100);

  const highCutoff = Math.round(threshold * 100);
  const elevCutoff = Math.max(20, highCutoff - 18);
  const tier = score >= highCutoff ? "high" : score >= elevCutoff ? "elevated" : "low";
  const verdict = tier === "high"
    ? "QUARANTINE · PHISHING"
    : tier === "elevated"
    ? "HOLD · SUSPICIOUS"
    : "CLEARED · SAFE";

  const modelsReadyCount = (phishResult ? 1 : 0) + (langAudit?.ready ? 1 : 0) +
    (tacticResults?.length ? 1 : 0);

  return {
    score,
    rawScore,
    tier,
    verdict,
    threshold,
    modelsReadyCount,
    nanTotal,
    components,
  };
}

export function escapeCsvCell(value) {
  const s = String(value ?? "");
  const needsQuote = /[",\r\n]/.test(s);
  const dangerousPrefix = /^[=+\-@\t\r]/.test(s) || /^[\s\u0000-\u001F]*[=+\-@]/.test(s);
  const neutralized = dangerousPrefix ? `'${s}` : s;
  if (needsQuote || neutralized.includes('"')) {
    return `"${neutralized.replace(/"/g, '""')}"`;
  }
  return neutralized;
}

export function escapeMarkdownInline(value) {
  return String(value ?? "")
    .replace(/\\/g, "\\\\")
    .replace(/([|`*_#[\]])/g, "\\$1")
    .replace(/\r?\n+/g, " ");
}

export const EXPORT_CSV_COLUMNS = Object.freeze([
  "Kind",
  "TargetOrTactic",
  "RiskLevel",
  "Score",
  "FlagsOrEvidence",
]);

export function formatTriageCsv(
  { forensics, phishResult = null, langAudit = null, tacticResults = [] } = {},
) {
  const rows = [];
  if (phishResult) {
    rows.push([
      "Model:Stage1",
      "DistilBERT Phishing Detector",
      phishResult.threat >= 0.5 ? "HIGH" : "LOW",
      phishResult.threat.toFixed(4),
      `${phishResult.label} (${phishResult.ms ?? 0} ms)`,
    ]);
  }
  if (langAudit?.ready) {
    rows.push([
      "Model:Stage2",
      "mBERT 201-Lang Detector",
      langAudit.scriptRisk || langAudit.mixedLanguages ? "ELEVATED" : "LOW",
      langAudit.topScore.toFixed(4),
      `${langAudit.topCode} · mixed=${langAudit.mixedLanguages}`,
    ]);
  }
  for (const t of tacticResults || []) {
    rows.push([
      "Model:Stage3",
      t.label,
      t.score >= 0.5 ? "HIGH" : "LOW",
      Number(t.score ?? 0).toFixed(4),
      `entail=${Number(t.entailment ?? 0).toFixed(3)} · contra=${
        Number(t.contradiction ?? 0).toFixed(3)
      }`,
    ]);
  }
  for (const u of forensics?.urlsAndDomains || []) {
    rows.push([
      `Forensic:${u.kind}`,
      u.raw,
      u.riskLevel.toUpperCase(),
      u.riskLevel === "high" ? "1.0000" : u.riskLevel === "elevated" ? "0.6000" : "0.0000",
      u.flags.join("; ") || "clean",
    ]);
  }
  for (const ind of forensics?.indicators || []) {
    rows.push([
      "Forensic:Indicator",
      ind.title,
      ind.severity.toUpperCase(),
      ind.severity === "high" ? "0.9000" : "0.6000",
      ind.detail,
    ]);
  }

  const lines = [EXPORT_CSV_COLUMNS.map(escapeCsvCell).join(",")];
  for (const r of rows) {
    lines.push(r.map(escapeCsvCell).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatIncidentMarkdown({
  title = "Untitled Message",
  format = "eml",
  summary,
  forensics,
  phishResult = null,
  langAudit = null,
  tacticResults = [],
  redactedText = "",
  timings = {},
} = {}) {
  const lines = [
    `# Trust Guard Security Triage Ticket — ${escapeMarkdownInline(title)}`,
    "",
    `- **Verdict:** ${escapeMarkdownInline(summary?.verdict || "PENDING")} (${
      summary?.score ?? 0
    }/100, τ = ${Number(summary?.threshold ?? 0.5).toFixed(2)})`,
    `- **Format:** ${escapeMarkdownInline(format.toUpperCase())} · **Models Executed:** ${
      summary?.modelsReadyCount ?? 0
    }/3 · **NaN Count:** ${summary?.nanTotal ?? 0}`,
    `- **From:** ${escapeMarkdownInline(forensics?.headers?.from || "(none)")}`,
    `- **Reply-To:** ${escapeMarkdownInline(forensics?.headers?.replyTo || "(none)")}`,
    `- **Subject:** ${escapeMarkdownInline(forensics?.headers?.subject || "(none)")}`,
    `- **Latencies:** S1 ${timings.stage1Ms ?? "–"} ms · S2 ${timings.stage2Ms ?? "–"} ms · S3 ${
      timings.stage3Ms ?? "–"
    } ms`,
    "",
    "## Deterministic Header, URL & Homoglyph Forensics",
    "",
  ];

  if (forensics?.indicators?.length) {
    for (const ind of forensics.indicators) {
      lines.push(
        `- **[${ind.severity.toUpperCase()}] ${escapeMarkdownInline(ind.title)}:** ${
          escapeMarkdownInline(ind.detail)
        }`,
      );
    }
  } else {
    lines.push("- No deterministic spoofing or homoglyph indicators triggered.");
  }

  lines.push("", "## 3-Model Inference Signals", "");
  if (phishResult) {
    lines.push(
      `- **Stage 1 (DistilBERT Phishing):** ${phishResult.label} — threat ${
        (phishResult.threat * 100).toFixed(1)
      }%`,
    );
  } else {
    lines.push("- **Stage 1 (DistilBERT Phishing):** Not run yet");
  }
  if (langAudit?.ready) {
    lines.push(
      `- **Stage 2 (mBERT 201-Lang):** ${escapeMarkdownInline(langAudit.topLabel)} (${
        (langAudit.topScore * 100).toFixed(1)
      }%) · mixed-script=${langAudit.scriptRisk}`,
    );
  } else {
    lines.push("- **Stage 2 (mBERT 201-Lang):** Not run yet");
  }
  if (tacticResults?.length) {
    for (const t of tacticResults) {
      lines.push(
        `- **Stage 3 Tactic — ${escapeMarkdownInline(t.label)}:** ${
          (t.score * 100).toFixed(1)
        }% (entail ${(t.entailment * 100).toFixed(0)}% vs contra ${
          (t.contradiction * 100).toFixed(0)
        }%)`,
      );
    }
  } else {
    lines.push("- **Stage 3 (MobileBERT-MNLI Tactics):** Not run yet");
  }

  if (redactedText) {
    lines.push("", "## Redacted Safe Copy", "", "```text", redactedText, "```");
  }

  lines.push("", `> ${DISCLAIMER_TEXT}`);
  return lines.join("\n");
}

export function formatIncidentJson({
  title = "Untitled Message",
  format = "eml",
  summary,
  forensics,
  phishResult = null,
  langAudit = null,
  tacticResults = [],
  redaction = null,
  timings = {},
} = {}) {
  return JSON.stringify(
    {
      schema: "webai.trust-guard.triage.v1",
      title,
      format,
      verdict: summary?.verdict || "PENDING",
      riskScore: summary?.score ?? 0,
      threshold: summary?.threshold ?? DEFAULT_ALERT_THRESHOLD,
      modelsReadyCount: summary?.modelsReadyCount ?? 0,
      nanTotal: summary?.nanTotal ?? 0,
      timings,
      pipeline: {
        stage1: {
          upstreamModel: STAGE1_UPSTREAM,
          repo: STAGE1_REPO,
          task: STAGE1_TASK,
          dtype: STAGE1_DTYPE,
          sizeMB: STAGE1_SIZE_MB,
          license: STAGE1_LICENSE,
        },
        stage2: {
          upstreamModel: STAGE2_UPSTREAM,
          repo: STAGE2_REPO,
          task: STAGE2_TASK,
          dtype: STAGE2_DTYPE,
          sizeMB: STAGE2_SIZE_MB,
          license: STAGE2_LICENSE,
        },
        stage3: {
          upstreamModel: STAGE3_UPSTREAM,
          repo: STAGE3_REPO,
          task: STAGE3_TASK,
          dtype: STAGE3_DTYPE,
          sizeMB: STAGE3_SIZE_MB,
          license: STAGE3_LICENSE,
        },
      },
      forensics: {
        headers: forensics?.headers || {},
        indicators: forensics?.indicators || [],
        urlsAndDomains: forensics?.urlsAndDomains || [],
        deterministicScore: forensics?.deterministicScore ?? 0,
      },
      stage1Phishing: phishResult,
      stage2Language: langAudit,
      stage3Tactics: tacticResults,
      redactionCounts: redaction?.counts || null,
      disclaimer: DISCLAIMER_TEXT,
    },
    null,
    2,
  );
}
