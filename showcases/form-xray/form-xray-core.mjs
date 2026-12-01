// Pure, zero-DOM core logic for Signature Showcase #34: Form X-Ray
// (/showcases/form-xray/, standalone PWA: forms.webai.show).
//
// Shared across app.js, autofill-worker.js, and Node 22 unit tests.
//
// Grounded models (exact HF API decimal sizes, 10^6 bytes):
//   Stage 1: Mozilla/tinybert-address-autofill (Apache-2.0, BertForSequenceClassification, 66 classes)
//            onnx/model_int8.onnx (14,747,815 B) + tokenizer.json (1,483,535 B) + configs = 16.24 MB
//            via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM int8)
//   Stage 2: onnx-community/nym-pii-multilingual-ONNX (MIT, ModernBertForTokenClassification, 81 BIO labels)
//            onnx/model_q4.onnx + onnx/model_q4.onnx_data = 195.27 MB (8,192-token context, 40 PII types)
//            via reused sibling worker ../../models/nym-pii-multilingual/worker.js (Transformers.js 3.7.5, CPU WASM q4)

export const STAGE1_MODEL_ID = "Mozilla/tinybert-address-autofill";
export const STAGE1_DTYPE = "int8";
export const STAGE1_RUNTIME = "Transformers.js 3.7.5 · CPU WASM";
export const STAGE1_LICENSE = "Apache-2.0";
export const STAGE1_WEIGHTS_BYTES = 14_747_815;
export const STAGE1_TOKENIZER_BYTES = 1_483_535;
export const STAGE1_CONFIG_BYTES = 4_524;
export const STAGE1_WEIGHTS_MB = 14.75;
export const STAGE1_SIZE_MB = 16.24;
export const STAGE1_NUM_LABELS = 66;

export const STAGE2_MODEL_ID = "onnx-community/nym-pii-multilingual-ONNX";
export const STAGE2_BASE_MODEL = "Wismut/nym-pii-multilingual";
export const STAGE2_DTYPE = "q4";
export const STAGE2_RUNTIME = "Transformers.js 3.7.5 · CPU WASM";
export const STAGE2_LICENSE = "MIT";
export const STAGE2_SIZE_MB = 195.27;
export const STAGE2_NUM_LABELS = 81;
export const STAGE2_NUM_ENTITY_TYPES = 40;
export const STAGE2_MAX_TOKENS = 8192;

export const COMBINED_PACK_SIZE_MB = Number((STAGE1_SIZE_MB + STAGE2_SIZE_MB).toFixed(2));
export const DEFAULT_PII_THRESHOLD = 0.5;
export const MAX_HTML_INPUT_BYTES = 200_000;

// Exact 66-class id2label taxonomy verified from Mozilla/tinybert-address-autofill/config.json.
export const FIREFOX_AUTOFILL_LABELS = Object.freeze({
  1: "other",
  2: "given-name",
  3: "family-name",
  4: "name",
  5: "additional-name",
  6: "phonetic-given-name",
  7: "phonetic-family-name",
  8: "phonetic-name",
  9: "honorific-prefix",
  10: "honorific-suffix",
  11: "nickname",
  12: "street-address",
  13: "address-lookup",
  14: "address-line1",
  15: "address-line2",
  16: "address-line3",
  17: "address-level1",
  18: "address-level2",
  19: "address-level3",
  20: "address-level4",
  21: "street",
  22: "address-streetname",
  23: "address-housenumber",
  24: "address-extra-housesuffix",
  25: "postal-code",
  26: "postal-code-lookup",
  27: "postal-code-and-city",
  28: "postal-code-or-suburb",
  29: "country",
  30: "country-name",
  31: "tel",
  32: "tel-country-code",
  33: "tel-national",
  34: "tel-area-code",
  35: "tel-local",
  36: "tel-local-prefix",
  37: "tel-local-suffix",
  38: "tel-extension",
  39: "organization",
  40: "organization-title",
  41: "bday",
  42: "bday-day",
  43: "bday-month",
  44: "bday-year",
  45: "email",
  46: "apartment",
  47: "floor",
  48: "stair",
  49: "building",
  50: "block",
  51: "address-extra",
  52: "cc-name",
  53: "cc-given-name",
  54: "cc-additional-name",
  55: "cc-family-name",
  56: "cc-number",
  57: "cc-exp",
  58: "cc-exp-month",
  59: "cc-exp-year",
  60: "cc-csc",
  61: "cc-type",
  62: "sex",
  63: "id-number",
  64: "vat-number",
  65: "reference-point",
  66: "loginname",
});

// Standard WHATWG HTML autofill tokens (HTML Living Standard §4.10.18.7).
const STANDARD_WHATWG_TOKENS = new Set([
  "name",
  "honorific-prefix",
  "given-name",
  "additional-name",
  "family-name",
  "honorific-suffix",
  "nickname",
  "username",
  "email",
  "organization-title",
  "organization",
  "street-address",
  "address-line1",
  "address-line2",
  "address-line3",
  "address-level4",
  "address-level3",
  "address-level2",
  "address-level1",
  "country",
  "country-name",
  "postal-code",
  "cc-name",
  "cc-given-name",
  "cc-additional-name",
  "cc-family-name",
  "cc-number",
  "cc-exp",
  "cc-exp-month",
  "cc-exp-year",
  "cc-csc",
  "cc-type",
  "bday",
  "bday-day",
  "bday-month",
  "bday-year",
  "sex",
  "tel",
  "tel-country-code",
  "tel-national",
  "tel-area-code",
  "tel-local",
  "tel-local-prefix",
  "tel-local-suffix",
  "tel-extension",
]);

// Map Firefox-specific extended classes to closest standard WHATWG HTML autocomplete token.
const MOZILLA_TO_WHATWG = Object.freeze({
  "address-lookup": "street-address",
  street: "address-line1",
  "address-streetname": "address-line1",
  "address-housenumber": "address-line1",
  "address-extra-housesuffix": "address-line2",
  "postal-code-lookup": "postal-code",
  "postal-code-and-city": "postal-code",
  "postal-code-or-suburb": "postal-code",
  apartment: "address-line2",
  floor: "address-line2",
  stair: "address-line2",
  building: "address-line2",
  block: "address-line2",
  "address-extra": "address-line2",
  "phonetic-given-name": "given-name",
  "phonetic-family-name": "family-name",
  "phonetic-name": "name",
  "reference-point": "address-line2",
  loginname: "username",
  "id-number": "off",
  "vat-number": "off",
});

// Close-equivalent pairs (e.g., street-address vs address-line1, country vs country-name)
// treated as compatible rather than a conflicting wrong-autocomplete error.
const EQUIVALENT_TOKEN_GROUPS = [
  new Set(["street-address", "address-line1", "street", "address-streetname"]),
  new Set(["country", "country-name"]),
  new Set(["tel", "tel-national"]),
  new Set(["address-line2", "apartment", "floor", "building", "address-extra"]),
];

export function mapFirefoxLabelToWhatwg(rawLabel) {
  const label = String(rawLabel || "other").trim().toLowerCase();
  if (!label || label === "other") {
    return {
      firefoxLabel: "other",
      whatwgToken: null,
      isMozillaExtension: false,
      recommendedType: null,
      recommendedInputmode: null,
      category: "none",
      piiSensitive: false,
      avoidNumberType: false,
      avoidPasswordType: false,
      guidanceNote: "Non-autofill control; omit autocomplete or keep optional.",
    };
  }

  const mapped = MOZILLA_TO_WHATWG[label];
  const whatwgToken = mapped !== undefined
    ? (mapped === "off" ? null : mapped)
    : (STANDARD_WHATWG_TOKENS.has(label) ? label : null);
  const isMozillaExtension = mapped !== undefined;

  let category = "identity";
  if (label.startsWith("cc-")) category = "payment";
  else if (
    label.startsWith("address") ||
    label.startsWith("postal") ||
    label.startsWith("country") ||
    ["street-address", "street", "apartment", "floor", "stair", "building", "block", "reference-point"].includes(label)
  ) {
    category = "address";
  } else if (label === "email" || label.startsWith("tel")) {
    category = "contact";
  } else if (["id-number", "vat-number", "bday", "bday-day", "bday-month", "bday-year", "sex"].includes(label)) {
    category = "sensitive";
  }

  let recommendedType = "text";
  let recommendedInputmode = null;
  let avoidNumberType = false;
  let avoidPasswordType = false;
  let guidanceNote = `Use autocomplete="${whatwgToken || label}" so password and address managers fill accurately.`;

  if (label === "email") {
    recommendedType = "email";
    recommendedInputmode = "email";
    guidanceNote = 'Use type="email" + autocomplete="email" for mobile @ keyboard and built-in syntax checks.';
  } else if (label.startsWith("tel")) {
    recommendedType = "tel";
    recommendedInputmode = "tel";
    avoidNumberType = true;
    guidanceNote = 'Use type="tel" + autocomplete="' + (whatwgToken || "tel") + '" rather than type="number".';
  } else if (label.startsWith("postal-code")) {
    recommendedType = "text";
    recommendedInputmode = "numeric";
    avoidNumberType = true;
    guidanceNote = 'Use type="text" + inputmode="numeric" + autocomplete="postal-code" (type="number" strips leading zeros like 02138).';
  } else if (label === "cc-number") {
    recommendedType = "text";
    recommendedInputmode = "numeric";
    avoidNumberType = true;
    guidanceNote = 'Use single-input type="text" + inputmode="numeric" + autocomplete="cc-number" (never type="number").';
  } else if (label === "cc-csc") {
    recommendedType = "text";
    recommendedInputmode = "numeric";
    avoidNumberType = true;
    avoidPasswordType = true;
    guidanceNote = 'Use type="text" + inputmode="numeric" + autocomplete="cc-csc" (avoid type="password" on card CSC).';
  } else if (label === "cc-exp" || label === "cc-exp-month" || label === "cc-exp-year") {
    recommendedType = "text";
    recommendedInputmode = "numeric";
    avoidNumberType = true;
    guidanceNote = `Use autocomplete="${whatwgToken}" with format hint above the input so autofill popovers do not obscure it.`;
  } else if (label === "street-address") {
    recommendedType = "text";
    guidanceNote = 'Use autocomplete="street-address" (or <textarea> for flexible international multi-line addresses).';
  } else if (label === "id-number" || label === "vat-number") {
    guidanceNote = "Mozilla Firefox extended class for government/tax IDs; no standard WHATWG autocomplete token.";
  }

  return {
    firefoxLabel: label,
    whatwgToken,
    isMozillaExtension,
    recommendedType,
    recommendedInputmode,
    category,
    piiSensitive: true,
    avoidNumberType,
    avoidPasswordType,
    guidanceNote,
  };
}

export function extractAutocompleteCoreToken(rawAutocomplete) {
  const tokens = String(rawAutocomplete || "")
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  if (tokens.length === 0) return { raw: "", core: "", sectionPrefix: "", isOff: false };
  const last = tokens[tokens.length - 1];
  const isOff = last === "off" || last === "false" || last === "nope" || last === "new-field";
  const prefixTokens = tokens.slice(0, -1).filter((t) => t === "shipping" || t === "billing" || t.startsWith("section-"));
  return {
    raw: tokens.join(" "),
    core: last,
    sectionPrefix: prefixTokens.join(" "),
    isOff,
  };
}

export function areAutofillTokensCompatible(declaredCore, predictedWhatwg, predictedFirefox) {
  const dec = String(declaredCore || "").trim().toLowerCase();
  const whatwg = String(predictedWhatwg || "").trim().toLowerCase();
  const ff = String(predictedFirefox || "").trim().toLowerCase();
  if (!dec) return false;
  if (dec === whatwg || dec === ff) return true;
  for (const grp of EQUIVALENT_TOKEN_GROUPS) {
    if (grp.has(dec) && (grp.has(whatwg) || grp.has(ff))) return true;
  }
  return false;
}

// ── Curated Realistic Broken & Real-World Form Presets ───────────────────────

export const FORM_PRESETS = Object.freeze([
  Object.freeze({
    id: "broken-checkout",
    label: "Broken Checkout",
    shortSummary: "ZIP/card/CVV & shadow leak",
    description:
      "Classic e-commerce checkout with sabotaged autocomplete=\"off\", placeholder-only email, type=\"number\" on ZIP & card (which strips leading zeros), and a delivery note field where users smuggle PII.",
    html: `<form action="/checkout/complete" method="post">
  <div class="row">
    <label for="fname">First name</label>
    <input id="fname" name="firstName" type="text" placeholder="First name" required>
  </div>
  <div class="row">
    <label for="lname">Last name</label>
    <input id="lname" name="lastName" type="text" placeholder="Last name" autocomplete="off" required>
  </div>
  <div class="row">
    <input id="user_email" name="email" type="text" placeholder="Email address" required>
  </div>
  <div class="row">
    <label for="addr1">Street address</label>
    <input id="addr1" name="streetAddress" type="text" placeholder="123 Main St" required>
  </div>
  <div class="row">
    <label for="city">City</label>
    <input id="city" name="city" type="text" placeholder="City" autocomplete="address-level2" required>
  </div>
  <div class="row">
    <label for="zip">ZIP / Postal code</label>
    <input id="zip" name="postalCode" type="number" placeholder="02138" required>
  </div>
  <div class="row">
    <label for="cc_number">Credit card number</label>
    <input id="cc_number" name="cardNumber" type="number" placeholder="Card number" autocomplete="off" required>
  </div>
  <div class="row">
    <label for="cvv">Security code</label>
    <input id="cvv" name="securityCode" type="password" placeholder="CVV" maxlength="4" required>
  </div>
  <div class="row">
    <label for="promo_code">Promo code / delivery notes</label>
    <input id="promo_code" name="promoCode" type="text" placeholder="Optional coupon code or note">
  </div>
  <button type="submit">Complete Order</button>
</form>`,
    sampleValues: Object.freeze({
      fname: "Elena",
      lname: "Morales",
      user_email: "elena.morales@northwind.example",
      addr1: "742 Evergreen Terrace",
      city: "Cambridge",
      zip: "02138",
      cc_number: "4532 8910 2231 9940",
      cvv: "482",
      promo_code: "SAVE15 — call Elena at +1 415-555-0192, gate PIN 4819",
    }),
  }),
  Object.freeze({
    id: "saas-onboarding",
    label: "SaaS Onboarding",
    shortSummary: "GET PII leak & wrong org",
    description:
      "B2B workspace signup with HTTP GET submission (exposing personal data in URLs/logs), mismatched autocomplete=\"name\" on the company field, and an invite box containing a leaked API token.",
    html: `<form action="/onboarding/start" method="get">
  <div class="row">
    <label for="fullName">Full name</label>
    <input id="fullName" name="fullName" type="text" placeholder="Your full name" required>
  </div>
  <div class="row">
    <label for="workEmail">Work email</label>
    <input id="workEmail" name="workEmail" type="text" placeholder="you@company.com" autocomplete="off" required>
  </div>
  <div class="row">
    <label for="companyName">Company</label>
    <input id="companyName" name="company" type="text" placeholder="Organization" autocomplete="name" required>
  </div>
  <div class="row">
    <label for="mobilePhone">Phone number</label>
    <input id="mobilePhone" name="phone" type="text" placeholder="+1 650-555-0148">
  </div>
  <div class="row">
    <label for="postalCode">Postal code</label>
    <input id="postalCode" name="zipCode" type="number" placeholder="94107">
  </div>
  <div class="row">
    <label for="referralCode">Referral code</label>
    <input id="referralCode" name="referralCode" type="text" placeholder="Optional invite code">
  </div>
  <button type="submit">Create Workspace</button>
</form>`,
    sampleValues: Object.freeze({
      fullName: "Marcus Vance",
      workEmail: "m.vance@acme-orbital.example",
      companyName: "Acme Orbital Labs",
      mobilePhone: "+1 650-555-0148",
      postalCode: "94107",
      referralCode: "INVITE-2026 · admin key sk_live_9481a7c2e5b0f318",
    }),
  }),
  Object.freeze({
    id: "global-address",
    label: "Global Address",
    shortSummary: "Multi-line, apt & EU IBAN",
    description:
      "International shipping & tax profile combining valid name/postal tokens with missing line1/line2/city/country hints and a tax/IBAN field.",
    html: `<form action="/shipping/save" method="post">
  <div class="row">
    <label for="recipient">Full name</label>
    <input id="recipient" name="recipientName" type="text" placeholder="Recipient name" autocomplete="name" required>
  </div>
  <div class="row">
    <label for="streetLine1">Address line 1</label>
    <input id="streetLine1" name="addressLine1" type="text" placeholder="Street and house number" required>
  </div>
  <div class="row">
    <label for="aptUnit">Apartment or suite</label>
    <input id="aptUnit" name="apartment" type="text" placeholder="Apt 4B">
  </div>
  <div class="row">
    <label for="townCity">Town / City</label>
    <input id="townCity" name="city" type="text" placeholder="Paris" required>
  </div>
  <div class="row">
    <label for="postCode">Postal code</label>
    <input id="postCode" name="postalCode" type="text" placeholder="75004" autocomplete="postal-code" required>
  </div>
  <div class="row">
    <label for="countryField">Country</label>
    <input id="countryField" name="country" type="text" placeholder="France" required>
  </div>
  <div class="row">
    <label for="vatNumber">VAT / Bank reference</label>
    <input id="vatNumber" name="vatId" type="text" placeholder="Optional VAT or IBAN">
  </div>
  <button type="submit">Save Delivery Address</button>
</form>`,
    sampleValues: Object.freeze({
      recipient: "Sophie Laurent",
      streetLine1: "24 Rue de Rivoli",
      aptUnit: "Apt 4B",
      townCity: "Paris",
      postCode: "75004",
      countryField: "France",
      vatNumber: "IBAN FR76 3000 6000 0112 3456 7890 189",
    }),
  }),
  Object.freeze({
    id: "payment-card",
    label: "Payment Card",
    shortSummary: "cc-* tokens & PAN/CSC",
    description:
      "Focused payment form illustrating WHATWG cc-* tokens, inputmode=\"numeric\", avoiding type=\"number\"/type=\"password\", and scrubbing card PAN/CVV before telemetry.",
    html: `<form action="/billing/charge" method="post">
  <div class="row">
    <label for="cardHolder">Name on card</label>
    <input id="cardHolder" name="ccName" type="text" placeholder="Full name as printed" required>
  </div>
  <div class="row">
    <label for="cardNum">Card number</label>
    <input id="cardNum" name="cardNumber" type="number" placeholder="1234 5678 9012 3456" autocomplete="off" required>
  </div>
  <div class="row">
    <label for="cardExp">Expiration date</label>
    <input id="cardExp" name="ccExpiry" type="text" placeholder="MM/YY" required>
  </div>
  <div class="row">
    <label for="cardCsc">Security code</label>
    <input id="cardCsc" name="cvv" type="password" placeholder="3 or 4 digits" required>
  </div>
  <div class="row">
    <label for="billingZip">Billing postal code</label>
    <input id="billingZip" name="billingPostalCode" type="number" placeholder="94107" required>
  </div>
  <div class="row">
    <label for="receiptEmail">Receipt email</label>
    <input id="receiptEmail" name="receiptEmail" type="text" placeholder="billing@company.example" required>
  </div>
  <button type="submit">Pay $49.00</button>
</form>`,
    sampleValues: Object.freeze({
      cardHolder: "Jordan Patel",
      cardNum: "4242 4242 4242 4242",
      cardExp: "08/29",
      cardCsc: "731",
      billingZip: "07030",
      receiptEmail: "jordan.patel@studio-west.example",
    }),
  }),
]);

export function getFormPreset(id) {
  return FORM_PRESETS.find((p) => p.id === id) || FORM_PRESETS[0];
}

// ── Safe Inert HTML Form Extraction (Zero HTML String Injection) ───────────

const ALLOWED_INPUT_TYPES = new Set([
  "text",
  "email",
  "tel",
  "number",
  "password",
  "url",
  "search",
  "date",
  "month",
]);

function decodeEntities(str) {
  return String(str || "")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
}

function parseTagAttributes(attrStr) {
  const attrs = Object.create(null);
  let handlersStripped = 0;
  let unsafeUrlsStripped = 0;
  const re = /([a-zA-Z_:][a-zA-Z0-9_.:-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(attrStr)) !== null) {
    const key = m[1].toLowerCase();
    const val = decodeEntities(m[2] ?? m[3] ?? m[4] ?? "");
    if (key.startsWith("on")) {
      handlersStripped += 1;
      continue;
    }
    if ((key === "action" || key === "href" || key === "src" || key === "formaction") && /^\s*(?:javascript|vbscript|data):/i.test(val)) {
      unsafeUrlsStripped += 1;
      continue;
    }
    attrs[key] = val;
  }
  return { attrs, handlersStripped, unsafeUrlsStripped };
}

function normalizeActionPath(rawAction) {
  const s = String(rawAction || "").trim();
  if (!s || /^\s*(?:javascript|vbscript|data):/i.test(s)) return "/submit";
  return s.slice(0, 120);
}

/**
 * Pure zero-DOM HTML form parser used in Node tests and as a deterministic fallback.
 * Strips <script>, <iframe>, <object>, <embed>, <style>, inline on* handlers, and javascript: URLs.
 */
export function parseFormHtmlSafe(rawHtml, sampleValues = null) {
  const source = String(rawHtml || "").slice(0, MAX_HTML_INPUT_BYTES);
  let scriptsStripped = 0;
  let handlersStripped = 0;
  let unsafeUrlsStripped = 0;

  const stripped = source
    .replace(/<(script|iframe|object|embed|svg|style)\b[^>]*>[\s\S]*?<\/\1>/gi, () => {
      scriptsStripped += 1;
      return "";
    })
    .replace(/<(script|iframe|object|embed)\b[^>]*\/?>/gi, () => {
      scriptsStripped += 1;
      return "";
    });

  // Extract <form> metadata
  let method = "post";
  let action = "/submit";
  const formMatch = stripped.match(/<form\b([^>]*)>/i);
  if (formMatch) {
    const parsed = parseTagAttributes(formMatch[1]);
    handlersStripped += parsed.handlersStripped;
    unsafeUrlsStripped += parsed.unsafeUrlsStripped;
    if (parsed.attrs.method) {
      method = parsed.attrs.method.trim().toLowerCase() === "get" ? "get" : "post";
    }
    if (parsed.attrs.action) {
      action = normalizeActionPath(parsed.attrs.action);
    }
  }

  // Extract <label for="..."> text map
  const labelsByFor = new Map();
  const labelRe = /<label\b([^>]*)>([\s\S]*?)<\/label>/gi;
  let lm;
  while ((lm = labelRe.exec(stripped)) !== null) {
    const { attrs, handlersStripped: hs, unsafeUrlsStripped: us } = parseTagAttributes(lm[1]);
    handlersStripped += hs;
    unsafeUrlsStripped += us;
    const labelText = decodeEntities(lm[2].replace(/<[^>]+>/g, " "))
      .replace(/\s+/g, " ")
      .trim();
    if (attrs.for && labelText) {
      labelsByFor.set(attrs.for, labelText);
    }
  }

  // Extract submit button text if present
  let submitLabel = "Submit Form";
  const btnRe = /<button\b([^>]*)>([\s\S]*?)<\/button>/gi;
  let bm;
  while ((bm = btnRe.exec(stripped)) !== null) {
    const { attrs, handlersStripped: hs } = parseTagAttributes(bm[1]);
    handlersStripped += hs;
    const t = String(attrs.type || "submit").toLowerCase();
    if (t === "submit") {
      const txt = decodeEntities(bm[2].replace(/<[^>]+>/g, " ")).replace(/\s+/g, " ").trim();
      if (txt) submitLabel = txt;
      break;
    }
  }

  // Extract interactive fields (<input>, <textarea>, <select>) in document order
  const fields = [];
  const fieldRe = /<(input|textarea|select)\b([^>]*)>(?:([\s\S]*?)<\/\1>)?/gi;
  let fm;
  let seq = 0;
  const usedKeys = new Set();

  while ((fm = fieldRe.exec(stripped)) !== null) {
    const tag = fm[1].toLowerCase();
    const { attrs, handlersStripped: hs, unsafeUrlsStripped: us } = parseTagAttributes(fm[2]);
    handlersStripped += hs;
    unsafeUrlsStripped += us;
    const inner = fm[3] || "";

    const rawType = tag === "input" ? String(attrs.type || "text").trim().toLowerCase() : tag;
    if (
      tag === "input" &&
      ["hidden", "submit", "button", "reset", "image", "file", "checkbox", "radio"].includes(rawType)
    ) {
      continue;
    }

    seq += 1;
    const id = String(attrs.id || "").trim();
    const name = String(attrs.name || "").trim();
    const baseKey = id || name || `field_${seq}`;
    let key = baseKey;
    let suffix = 2;
    while (usedKeys.has(key)) {
      key = `${baseKey}_${suffix++}`;
    }
    usedKeys.add(key);

    let label = "";
    let labelSource = "none";
    if (id && labelsByFor.has(id)) {
      label = labelsByFor.get(id);
      labelSource = "label-for";
    } else if (attrs["aria-label"]) {
      label = attrs["aria-label"].trim();
      labelSource = "aria-label";
    }

    let options = [];
    if (tag === "select" && inner) {
      const optRe = /<option\b([^>]*)>([\s\S]*?)<\/option>/gi;
      let om;
      while ((om = optRe.exec(inner)) !== null) {
        const { attrs: oAttrs } = parseTagAttributes(om[1]);
        const oText = decodeEntities(om[2].replace(/<[^>]+>/g, " ")).trim();
        options.push({ value: oAttrs.value ?? oText, label: oText || oAttrs.value || "" });
      }
    }

    const fallbackSample = sampleValues && (sampleValues[key] ?? sampleValues[id] ?? sampleValues[name]);
    const initialValue = attrs.value || (tag === "textarea" ? decodeEntities(inner).trim() : "") ||
      (typeof fallbackSample === "string" ? fallbackSample : "");

    fields.push({
      key,
      index: fields.length,
      tag,
      type: tag === "input" ? (ALLOWED_INPUT_TYPES.has(rawType) ? rawType : "text") : tag,
      id,
      name,
      label,
      labelSource,
      placeholder: String(attrs.placeholder || "").trim(),
      autocomplete: String(attrs.autocomplete || "").trim(),
      inputmode: String(attrs.inputmode || "").trim(),
      enterkeyhint: String(attrs.enterkeyhint || "").trim(),
      maxlength: attrs.maxlength ? Number(attrs.maxlength) || null : null,
      required: Object.prototype.hasOwnProperty.call(attrs, "required"),
      value: initialValue,
      options,
    });
  }

  return {
    method,
    action,
    submitLabel,
    fields,
    sanitized: {
      scriptsStripped,
      handlersStripped,
      unsafeUrlsStripped,
    },
  };
}

/**
 * Browser-side extraction over an inert Document produced by `new DOMParser().parseFromString(html, "text/html")`.
 * Never executes scripts or injects untrusted HTML into the live DOM.
 */
export function extractFormFromInertDocument(doc, sampleValues = null) {
  if (!doc) return parseFormHtmlSafe("", sampleValues);
  let scriptsStripped = 0;
  let handlersStripped = 0;
  let unsafeUrlsStripped = 0;

  const dangerous = doc.querySelectorAll?.("script, iframe, object, embed, svg, style") || [];
  scriptsStripped = dangerous.length;

  const allEls = doc.querySelectorAll?.("*") || [];
  for (const el of allEls) {
    const attrs = el.attributes ? [...el.attributes] : [];
    for (const a of attrs) {
      const n = a.name.toLowerCase();
      if (n.startsWith("on")) handlersStripped += 1;
      if (
        (n === "action" || n === "href" || n === "src" || n === "formaction") &&
        /^\s*(?:javascript|vbscript|data):/i.test(a.value)
      ) {
        unsafeUrlsStripped += 1;
      }
    }
  }

  const formEl = doc.querySelector?.("form");
  const rawMethod = formEl?.getAttribute?.("method") || "post";
  const method = rawMethod.trim().toLowerCase() === "get" ? "get" : "post";
  const action = normalizeActionPath(formEl?.getAttribute?.("action") || "/submit");

  let submitLabel = "Submit Form";
  const scope = formEl || doc.body || doc;
  const submitBtn = scope.querySelector?.('button[type="submit"], button:not([type])');
  if (submitBtn?.textContent?.trim()) {
    submitLabel = submitBtn.textContent.replace(/\s+/g, " ").trim();
  }

  const labelsByFor = new Map();
  for (const lbl of scope.querySelectorAll?.("label[for]") || []) {
    const target = lbl.getAttribute("for")?.trim();
    const txt = lbl.textContent?.replace(/\s+/g, " ").trim();
    if (target && txt) labelsByFor.set(target, txt);
  }

  const controls = scope.querySelectorAll?.("input, textarea, select") || [];
  const fields = [];
  const usedKeys = new Set();
  let seq = 0;

  for (const el of controls) {
    const tag = el.tagName.toLowerCase();
    const rawType = tag === "input" ? (el.getAttribute("type") || "text").trim().toLowerCase() : tag;
    if (
      tag === "input" &&
      ["hidden", "submit", "button", "reset", "image", "file", "checkbox", "radio"].includes(rawType)
    ) {
      continue;
    }
    seq += 1;
    const id = (el.getAttribute("id") || "").trim();
    const name = (el.getAttribute("name") || "").trim();
    const baseKey = id || name || `field_${seq}`;
    let key = baseKey;
    let suffix = 2;
    while (usedKeys.has(key)) key = `${baseKey}_${suffix++}`;
    usedKeys.add(key);

    let label = "";
    let labelSource = "none";
    if (id && labelsByFor.has(id)) {
      label = labelsByFor.get(id);
      labelSource = "label-for";
    } else if (el.closest?.("label")) {
      const clone = el.closest("label").cloneNode(true);
      for (const c of clone.querySelectorAll?.("input, textarea, select") || []) c.remove();
      label = clone.textContent.replace(/\s+/g, " ").trim();
      labelSource = label ? "label-wrap" : "none";
    } else if (el.getAttribute("aria-label")?.trim()) {
      label = el.getAttribute("aria-label").trim();
      labelSource = "aria-label";
    }

    const options = tag === "select"
      ? [...(el.querySelectorAll?.("option") || [])].map((o) => ({
          value: o.getAttribute("value") ?? o.textContent.trim(),
          label: o.textContent.trim(),
        }))
      : [];

    const fallbackSample = sampleValues && (sampleValues[key] ?? sampleValues[id] ?? sampleValues[name]);
    const attrVal = el.getAttribute("value") || (tag === "textarea" ? el.textContent.trim() : "");
    const value = attrVal || (typeof fallbackSample === "string" ? fallbackSample : "");

    fields.push({
      key,
      index: fields.length,
      tag,
      type: tag === "input" ? (ALLOWED_INPUT_TYPES.has(rawType) ? rawType : "text") : tag,
      id,
      name,
      label,
      labelSource,
      placeholder: (el.getAttribute("placeholder") || "").trim(),
      autocomplete: (el.getAttribute("autocomplete") || "").trim(),
      inputmode: (el.getAttribute("inputmode") || "").trim(),
      enterkeyhint: (el.getAttribute("enterkeyhint") || "").trim(),
      maxlength: el.getAttribute("maxlength") ? Number(el.getAttribute("maxlength")) || null : null,
      required: el.hasAttribute("required"),
      value,
      options,
    });
  }

  return {
    method,
    action,
    submitLabel,
    fields,
    sanitized: { scriptsStripped, handlersStripped, unsafeUrlsStripped },
  };
}

// ── Mozilla TinyBERT Input Normalizer (a-c-* + bb/aa Adjacent Context) ───────

export function splitCamelCase(raw) {
  return String(raw || "")
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/[_\-/.:]+/g, " ")
    .replace(/[^\p{L}\p{N}\s]+/gu, " ")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
}

export function buildFieldTokenParts(field, { includeAutocomplete = true } = {}) {
  const parts = [];
  const ac = extractAutocompleteCoreToken(field?.autocomplete);
  let acToken = null;
  if (includeAutocomplete && ac.core && !ac.isOff) {
    acToken = `a-c-${ac.core}`;
    parts.push(acToken);
  }
  const typeNorm = String(field?.type || "").trim().toLowerCase();
  if (typeNorm && typeNorm !== "text" && typeNorm !== "textarea" && typeNorm !== "select") {
    parts.push(splitCamelCase(typeNorm));
  }
  if (field?.id) parts.push(splitCamelCase(field.id));
  if (field?.name) parts.push(splitCamelCase(field.name));
  if (field?.placeholder) parts.push(splitCamelCase(field.placeholder));
  if (field?.label) parts.push(splitCamelCase(field.label));

  const tokens = parts
    .join(" ")
    .split(/\s+/)
    .filter(Boolean);
  return { tokens, acToken };
}

/**
 * Build the exact Firefox Credentials Management TinyBERT feature string for field `index`:
 *   [bb<prevTokens...>] <a-c-token?> <type/id/name/placeholder/label tokens> [aa<nextTokens...>]
 */
export function buildMozillaFeatureString(
  fields,
  index,
  { includeAutocomplete = true, includeContext = true, contextTokenCap = 8 } = {},
) {
  const list = Array.isArray(fields) ? fields : [];
  const field = list[index];
  if (!field) {
    return { text: "other", acToken: null, prevTokens: [], currentTokens: [], nextTokens: [] };
  }

  const cur = buildFieldTokenParts(field, { includeAutocomplete });
  const prevTokens = [];
  const nextTokens = [];

  if (includeContext && index > 0) {
    const prev = buildFieldTokenParts(list[index - 1], { includeAutocomplete });
    for (const t of prev.tokens.slice(0, contextTokenCap)) {
      prevTokens.push(`bb${t}`);
    }
  }
  if (includeContext && index < list.length - 1) {
    const next = buildFieldTokenParts(list[index + 1], { includeAutocomplete });
    for (const t of next.tokens.slice(0, contextTokenCap)) {
      nextTokens.push(`aa${t}`);
    }
  }

  // Match Mozilla README order: current field tokens first, then bb (prev) and aa (next) context tokens.
  const combined = [...cur.tokens, ...prevTokens, ...nextTokens].join(" ").trim() || "other";
  return {
    text: combined,
    acToken: cur.acToken,
    prevTokens,
    currentTokens: cur.tokens,
    nextTokens,
  };
}

// ── Form Audit Engine (Stage 1 ML Prediction + HTML / WCAG Best Practices) ──

export function auditFieldPrediction(field, prediction, { isLastField = false } = {}) {
  if (!prediction) {
    return {
      key: field.key,
      status: "pending",
      statusIcon: "·",
      statusText: "Awaiting TinyBERT X-Ray",
      predictedLabel: null,
      predictedScore: null,
      whatwgToken: null,
      category: "none",
      issues: [],
      recommendedPatch: null,
      guidanceNote: "Run Mozilla TinyBERT X-Ray to inspect Firefox's predicted autofill class.",
    };
  }

  const info = mapFirefoxLabelToWhatwg(prediction.label);
  const declared = extractAutocompleteCoreToken(field.autocomplete);
  const issues = [];

  // Accessibility check: placeholder-only missing <label>
  if (field.labelSource === "none") {
    issues.push({
      code: "missing-label",
      severity: "error",
      summary: "Missing <label for> (placeholder-only input fails WCAG 2.1)",
    });
  }

  // Type & inputmode checks grounded in modern-web-guidance (forms, autofill-address-form, autofill-payment-form)
  if (info.avoidNumberType && field.type === "number") {
    issues.push({
      code: "number-type-antipattern",
      severity: "error",
      summary: `type="number" strips leading zeros & adds spinners — use type="text" + inputmode="numeric"`,
    });
  }
  if (info.avoidPasswordType && field.type === "password") {
    issues.push({
      code: "password-type-csc",
      severity: "warn",
      summary: 'Avoid type="password" on card security codes; use type="text" + inputmode="numeric"',
    });
  }
  if (
    info.recommendedType &&
    (info.recommendedType === "email" || info.recommendedType === "tel") &&
    field.type !== info.recommendedType
  ) {
    issues.push({
      code: "missing-semantic-type",
      severity: "warn",
      summary: `Use type="${info.recommendedType}" instead of type="${field.type}" for mobile keyboards & native validation`,
    });
  }

  // Autocomplete alignment checks
  let status = "valid";
  let statusIcon = "✓";
  let statusText = "Valid autofill";

  if (info.firefoxLabel === "other") {
    status = issues.some((i) => i.severity === "error") ? "error" : "other";
    statusIcon = status === "error" ? "✕" : "○";
    statusText = status === "error" ? "Fix HTML issue" : "Non-autofill (other)";
  } else if (declared.isOff) {
    issues.push({
      code: "autocomplete-off-sabotage",
      severity: "error",
      summary: `autocomplete="${declared.raw}" blocks browser autofill for ${info.whatwgToken || info.firefoxLabel}`,
    });
    status = "error";
    statusIcon = "✕";
    statusText = 'Blocked by autocomplete="off"';
  } else if (!declared.core) {
    if (info.whatwgToken) {
      issues.push({
        code: "missing-autocomplete",
        severity: "warn",
        summary: `Missing autocomplete="${info.whatwgToken}"`,
      });
      status = issues.some((i) => i.severity === "error") ? "error" : "missing";
      statusIcon = status === "error" ? "✕" : "⚠";
      statusText = `Missing autocomplete="${info.whatwgToken}"`;
    } else {
      status = issues.some((i) => i.severity === "error") ? "error" : "other";
      statusIcon = status === "error" ? "✕" : "○";
      statusText = `Extended Firefox class (${info.firefoxLabel})`;
    }
  } else if (!areAutofillTokensCompatible(declared.core, info.whatwgToken, info.firefoxLabel)) {
    issues.push({
      code: "wrong-autocomplete",
      severity: "error",
      summary: `Declared autocomplete="${declared.core}" conflicts with predicted "${info.whatwgToken || info.firefoxLabel}"`,
    });
    status = "error";
    statusIcon = "✕";
    statusText = `Wrong token ("${declared.core}")`;
  } else if (issues.some((i) => i.severity === "error")) {
    status = "error";
    statusIcon = "✕";
    statusText = "Fix input semantics";
  } else if (issues.some((i) => i.severity === "warn")) {
    status = "missing";
    statusIcon = "⚠";
    statusText = "Upgrade input type";
  }

  const fixedAutocomplete = info.whatwgToken
    ? (declared.sectionPrefix ? `${declared.sectionPrefix} ${info.whatwgToken}` : info.whatwgToken)
    : (declared.isOff ? "" : field.autocomplete);

  const recommendedPatch = {
    autocomplete: fixedAutocomplete,
    type: field.tag === "input"
      ? (info.recommendedType || (field.type === "number" && info.avoidNumberType ? "text" : field.type))
      : field.type,
    inputmode: info.recommendedInputmode || field.inputmode || "",
    enterkeyhint: field.enterkeyhint || (isLastField ? "done" : "next"),
    label: field.label || field.placeholder || prettifyFieldName(field.name || field.id || field.key),
  };

  return {
    key: field.key,
    status,
    statusIcon,
    statusText,
    predictedLabel: info.firefoxLabel,
    predictedScore: prediction.score,
    whatwgToken: info.whatwgToken,
    category: info.category,
    piiSensitive: info.piiSensitive,
    issues,
    recommendedPatch,
    guidanceNote: info.guidanceNote,
  };
}

function prettifyFieldName(raw) {
  const words = splitCamelCase(raw);
  if (!words) return "Field";
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function computeFormAuditSummary(parsedForm, auditsByKey) {
  const fields = parsedForm?.fields || [];
  let validCount = 0;
  let missingCount = 0;
  let errorCount = 0;
  let otherCount = 0;
  let pendingCount = 0;
  let totalIssues = 0;
  let piiFieldCount = 0;

  for (const f of fields) {
    const a = auditsByKey?.[f.key];
    if (!a || a.status === "pending") {
      pendingCount += 1;
      continue;
    }
    if (a.status === "valid") validCount += 1;
    else if (a.status === "missing") missingCount += 1;
    else if (a.status === "error") errorCount += 1;
    else otherCount += 1;
    totalIssues += a.issues.length;
    if (a.piiSensitive) piiFieldCount += 1;
  }

  const formIssues = [];
  if (parsedForm?.method === "get" && (piiFieldCount > 0 || fields.length > 0)) {
    formIssues.push({
      code: "get-method-pii",
      severity: "error",
      summary: 'Form uses method="GET" — submitting personal data via GET leaks PII in URLs, history, and server logs. Upgrade to method="POST".',
    });
    totalIssues += 1;
  }

  const autofillableCount = fields.length - otherCount - pendingCount;
  const readinessPct = pendingCount === fields.length
    ? null
    : autofillableCount > 0
      ? Math.round((validCount / autofillableCount) * 100)
      : 100;

  return {
    fieldCount: fields.length,
    validCount,
    missingCount,
    errorCount,
    otherCount,
    pendingCount,
    totalIssues,
    readinessPct,
    formIssues,
  };
}

// ── Fixed Semantic HTML Generator ────────────────────────────────────────────

export function escapeHtmlAttr(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

export function escapeHtmlText(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

export function generateFixedFormHtml(parsedForm, auditsByKey) {
  const fields = parsedForm?.fields || [];
  const changes = [];
  const method = parsedForm?.method === "get" ? "post" : (parsedForm?.method || "post");
  if (parsedForm?.method === "get") {
    changes.push({ field: "<form>", attribute: "method", before: "get", after: "post", reason: "Prevent PII exposure in URL query logs" });
  }

  const lines = [
    `<form action="${escapeHtmlAttr(parsedForm?.action || "/submit")}" method="${escapeHtmlAttr(method)}">`,
  ];

  fields.forEach((field, idx) => {
    const audit = auditsByKey?.[field.key];
    const patch = audit?.recommendedPatch;
    const id = field.id || field.key;
    const name = field.name || id;
    const labelText = patch?.label || field.label || field.placeholder || prettifyFieldName(name);
    const type = patch?.type || field.type || "text";
    const autocomplete = patch ? patch.autocomplete : field.autocomplete;
    const inputmode = patch ? patch.inputmode : field.inputmode;
    const enterkeyhint = patch ? patch.enterkeyhint : (idx === fields.length - 1 ? "done" : "next");

    if (field.labelSource === "none") {
      changes.push({ field: id, attribute: "<label>", before: "(missing)", after: labelText, reason: "Accessible visible label required (WCAG 2.1)" });
    }
    if (field.tag === "input" && type !== field.type) {
      changes.push({ field: id, attribute: "type", before: field.type, after: type, reason: "Semantic input type for keyboard & validation" });
    }
    if ((autocomplete || "") !== (field.autocomplete || "")) {
      changes.push({
        field: id,
        attribute: "autocomplete",
        before: field.autocomplete || "(missing)",
        after: autocomplete || "(removed)",
        reason: `Predicted ${audit?.predictedLabel || "autofill class"}`,
      });
    }
    if (inputmode && inputmode !== field.inputmode) {
      changes.push({ field: id, attribute: "inputmode", before: field.inputmode || "(none)", after: inputmode, reason: "Numeric/contact virtual keyboard without spinners" });
    }

    lines.push('  <div class="form-group">');
    lines.push(`    <label for="${escapeHtmlAttr(id)}">${escapeHtmlText(labelText)}</label>`);

    const attrs = [`id="${escapeHtmlAttr(id)}"`, `name="${escapeHtmlAttr(name)}"`];
    if (field.tag === "input") attrs.push(`type="${escapeHtmlAttr(type)}"`);
    if (autocomplete) attrs.push(`autocomplete="${escapeHtmlAttr(autocomplete)}"`);
    if (inputmode) attrs.push(`inputmode="${escapeHtmlAttr(inputmode)}"`);
    if (enterkeyhint) attrs.push(`enterkeyhint="${escapeHtmlAttr(enterkeyhint)}"`);
    if (field.placeholder) attrs.push(`placeholder="${escapeHtmlAttr(field.placeholder)}"`);
    if (field.maxlength) attrs.push(`maxlength="${field.maxlength}"`);
    if (field.required) attrs.push("required");

    if (field.tag === "textarea") {
      lines.push(`    <textarea ${attrs.join(" ")}></textarea>`);
    } else if (field.tag === "select") {
      lines.push(`    <select ${attrs.join(" ")}>`);
      for (const opt of field.options || []) {
        lines.push(`      <option value="${escapeHtmlAttr(opt.value)}">${escapeHtmlText(opt.label)}</option>`);
      }
      lines.push("    </select>");
    } else {
      lines.push(`    <input ${attrs.join(" ")} />`);
    }
    lines.push("  </div>");
  });

  lines.push(`  <button type="submit">${escapeHtmlText(parsedForm?.submitLabel || "Submit")}</button>`);
  lines.push("</form>");

  return {
    html: lines.join("\n"),
    changes,
  };
}

// ── Submission Payload Builder, Stage 2 PII Scrubber & Cross-Stage Leak Audit ─

export function serializeFormPayload(fields, valuesByKey, format = "json") {
  const list = Array.isArray(fields) ? fields : [];
  const entries = list.map((f) => ({
    key: f.key,
    name: f.name || f.id || f.key,
    label: f.label || f.placeholder || f.name || f.key,
    value: String(valuesByKey?.[f.key] ?? f.value ?? ""),
  }));

  if (format === "urlencoded") {
    return entries.map((e) => `${e.name}=${e.value}`).join("\n");
  }
  if (format === "telemetry") {
    return entries
      .map((e) => `${e.label}: ${e.value || "(empty)"}`)
      .join("\n");
  }
  const obj = {};
  for (const e of entries) obj[e.name] = e.value;
  return JSON.stringify(obj, null, 2);
}

function shortFnvHash(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0").slice(0, 4);
}

const SYNTHETIC_PSEUDONYMS = Object.freeze({
  GIVEN_NAME: "Alex",
  SURNAME: "Taylor",
  EMAIL: "alex.taylor@redacted.example",
  PHONE: "+1 555-0100",
  STREET_ADDRESS: "100 Sample Way",
  STREET_NAME: "Sample Way",
  BUILDING_NUMBER: "100",
  SECONDARY_ADDRESS: "Unit 1",
  CITY: "Metropolis",
  STATE: "CA",
  ZIP_CODE: "00000",
  COUNTRY: "Exampleland",
  CREDIT_DEBIT_CARD: "0000 0000 0000 0000",
  CVV: "000",
  IBAN: "XX00 0000 0000 0000 0000 00",
  ACCOUNT_NUMBER: "ACCT-0000",
  API_KEY: "sk_redacted_00000000",
  PASSWORD: "••••••••",
  PIN: "0000",
  SSN: "000-00-0000",
  TAX_ID: "TAX-000000",
  DATE_OF_BIRTH: "1970-01-01",
  USERNAME: "user_redacted",
});

export function redactPayloadWithSpans(text, spans, { policy = "mask" } = {}) {
  const src = String(text ?? "");
  const sorted = [...(spans || [])]
    .filter((s) => Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start && s.start >= 0 && s.end <= src.length)
    .sort((a, b) => a.start - b.start || b.end - a.end);

  // Deduplicate overlapping spans greedily left-to-right
  const nonOverlapping = [];
  let cursor = 0;
  for (const s of sorted) {
    if (s.start < cursor) continue;
    nonOverlapping.push(s);
    cursor = s.end;
  }

  let out = "";
  let pos = 0;
  for (const s of nonOverlapping) {
    out += src.slice(pos, s.start);
    const rawSlice = src.slice(s.start, s.end);
    const entity = String(s.type || s.entity_group || "PII").toUpperCase();
    if (policy === "pseudonym") {
      out += SYNTHETIC_PSEUDONYMS[entity] || `[${entity.toLowerCase()}_redacted]`;
    } else if (policy === "hash") {
      out += `[${entity}#${shortFnvHash(rawSlice)}]`;
    } else {
      out += `[${entity}]`;
    }
    pos = s.end;
  }
  out += src.slice(pos);

  return {
    redactedText: out,
    appliedSpans: nonOverlapping,
    redactedCount: nonOverlapping.length,
  };
}

/**
 * Cross-Stage Leakage Detector:
 * Correlates Stage 2 Nym PII spans back to form fields and flags "Shadow PII Leaks" —
 * sensitive personal data discovered inside fields that Stage 1 classified as `other`
 * (e.g., promo codes, delivery notes, referral codes) or forms submitted over HTTP GET.
 */
export function detectCrossStageLeaks(parsedForm, valuesByKey, stage1ByKey, stage2Spans) {
  const fields = parsedForm?.fields || [];
  const spans = Array.isArray(stage2Spans) ? stage2Spans : [];
  const leaks = [];

  for (const field of fields) {
    const val = String(valuesByKey?.[field.key] ?? field.value ?? "").trim();
    if (!val) continue;
    const valLower = val.toLowerCase();
    const matchedSpans = spans.filter((s) => {
      const snippet = String(s.text || "").trim().toLowerCase();
      return snippet.length >= 2 && valLower.includes(snippet);
    });
    if (matchedSpans.length === 0) continue;

    const stage1 = stage1ByKey?.[field.key];
    const isOther = stage1?.label === "other";
    const isGetLeak = parsedForm?.method === "get";

    if (isOther || isGetLeak) {
      leaks.push({
        fieldKey: field.key,
        fieldName: field.name || field.id || field.key,
        fieldLabel: field.label || field.placeholder || field.key,
        stage1Label: stage1?.label || "unclassified",
        reason: isOther
          ? `Shadow PII in non-autofill ("other") field: ${[...new Set(matchedSpans.map((s) => s.type))].join(", ")}`
          : `HTTP GET form exposes ${[...new Set(matchedSpans.map((s) => s.type))].join(", ")} in URL query string`,
        entityTypes: [...new Set(matchedSpans.map((s) => s.type))],
        spanCount: matchedSpans.length,
      });
    }
  }

  return leaks;
}

// ── OWASP-Safe JSON Audit Report Export ──────────────────────────────────────

export function sanitizeReportText(raw) {
  const cleaned = String(raw ?? "")
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

export function buildAuditReportJson({
  presetId,
  parsedForm,
  stage1ByKey,
  auditsByKey,
  summary,
  stage2Result,
  crossStageLeaks,
  redactionPolicy,
  fixedHtml,
  diagnostics,
}) {
  const fields = (parsedForm?.fields || []).map((f) => {
    const s1 = stage1ByKey?.[f.key] || null;
    const au = auditsByKey?.[f.key] || null;
    return {
      key: sanitizeReportText(f.key),
      name: sanitizeReportText(f.name || f.id || f.key),
      tag: f.tag,
      declaredType: f.type,
      declaredAutocomplete: sanitizeReportText(f.autocomplete || ""),
      labelSource: f.labelSource,
      firefoxPredictedClass: s1?.label || null,
      confidence: s1 ? Number(s1.score.toFixed(4)) : null,
      recommendedAutocomplete: au?.whatwgToken || null,
      auditStatus: au?.status || "pending",
      issues: (au?.issues || []).map((i) => ({ code: i.code, severity: i.severity, summary: sanitizeReportText(i.summary) })),
    };
  });

  const report = {
    schema: "webai.form-xray-report.v1",
    generatedAt: new Date().toISOString(),
    sourcePreset: sanitizeReportText(presetId || "custom"),
    formMeta: {
      method: parsedForm?.method || "post",
      action: sanitizeReportText(parsedForm?.action || "/submit"),
      fieldCount: fields.length,
      sanitized: parsedForm?.sanitized || { scriptsStripped: 0, handlersStripped: 0, unsafeUrlsStripped: 0 },
    },
    models: {
      stage1AutofillXray: {
        id: STAGE1_MODEL_ID,
        dtype: STAGE1_DTYPE,
        sizeMB: STAGE1_SIZE_MB,
        license: STAGE1_LICENSE,
        runtime: STAGE1_RUNTIME,
        latencyMs: diagnostics?.stage1Ms ?? null,
        nanCount: diagnostics?.stage1Nan ?? 0,
      },
      stage2PayloadPiiScrubber: {
        id: STAGE2_MODEL_ID,
        dtype: STAGE2_DTYPE,
        sizeMB: STAGE2_SIZE_MB,
        license: STAGE2_LICENSE,
        runtime: STAGE2_RUNTIME,
        latencyMs: diagnostics?.stage2Ms ?? null,
        nanCount: diagnostics?.stage2Nan ?? 0,
        detectedSpanCount: stage2Result?.spans?.length ?? 0,
        redactionPolicy: redactionPolicy || "mask",
      },
    },
    summary: {
      readinessPct: summary?.readinessPct ?? null,
      validCount: summary?.validCount ?? 0,
      missingCount: summary?.missingCount ?? 0,
      errorCount: summary?.errorCount ?? 0,
      otherCount: summary?.otherCount ?? 0,
      totalIssues: summary?.totalIssues ?? 0,
      crossStageLeakCount: (crossStageLeaks || []).length,
    },
    crossStageLeaks: (crossStageLeaks || []).map((l) => ({
      fieldKey: sanitizeReportText(l.fieldKey),
      stage1Label: l.stage1Label,
      entityTypes: l.entityTypes,
      reason: sanitizeReportText(l.reason),
    })),
    fields,
    fixedHtmlLength: String(fixedHtml || "").length,
  };

  return JSON.stringify(report, null, 2);
}
