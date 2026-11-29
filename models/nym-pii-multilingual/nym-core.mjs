// Pure core logic for Nym Multilingual ModernBERT PII Detection & Redaction.
// Zero DOM dependencies — shared across worker.js, all 5 frontend routes, and Node tests.
//
// ONNX Repo:    onnx-community/nym-pii-multilingual-ONNX (MIT)
// Base Model:   Wismut/nym-pii-multilingual -> jhu-clsp/mmBERT-base (ModernBertForTokenClassification)
// Artifact:     onnx/model_q4.onnx (701,534 B) + onnx/model_q4.onnx_data (194,565,120 B) = 195,266,654 B (195.27 MB)
// Tokenizer:    tokenizer.json (15,395,262 B, 256,000-piece SentencePiece / TokenizersBackend, 8,192 max context)
// Labels:       81 BIO tags (O + 40 entity types x {B-, I-}) across ~23 languages & 6 scripts.

export const UPSTREAM_MODEL = "onnx-community/nym-pii-multilingual-ONNX";
export const BASE_MODEL = "Wismut/nym-pii-multilingual";
export const BACKBONE_MODEL = "jhu-clsp/mmBERT-base";
export const TASK = "token-classification";
export const LICENSE = "MIT";
export const WASM_DTYPE = "q4";
export const ONNX_GRAPH_BYTES = 701_534;
export const ONNX_DATA_BYTES = 194_565_120;
export const MODEL_BYTES = ONNX_GRAPH_BYTES + ONNX_DATA_BYTES; // 195,266,654 B = 195.27 MB
export const TOKENIZER_BYTES = 15_395_262;
export const WASM_SIZE_MB = 195.27;
export const MAX_TOKENS = 8192;
export const BERT_LEGACY_WINDOW = 512;
export const VOCAB_SIZE = 256_000;
export const NUM_LABELS = 81;
export const NUM_ENTITY_TYPES = 40;
export const DEFAULT_CONFIDENCE_THRESHOLD = 0.5;

// Stage 2 Multi-Model metadata (reuses ../zero-shot-text/worker.js)
export const STAGE2_REPO = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 87.3;
export const STAGE2_LICENSE = "MIT";

// Exact 81-label id2label verified from onnx-community/nym-pii-multilingual-ONNX/config.json.
export const ID2LABEL = Object.freeze({
  0: "O",
  1: "B-ACCOUNT_NUMBER",
  2: "I-ACCOUNT_NUMBER",
  3: "B-AGE",
  4: "I-AGE",
  5: "B-API_KEY",
  6: "I-API_KEY",
  7: "B-BUILDING_NUMBER",
  8: "I-BUILDING_NUMBER",
  9: "B-CITY",
  10: "I-CITY",
  11: "B-COMPANY_NAME",
  12: "I-COMPANY_NAME",
  13: "B-COUNTRY",
  14: "I-COUNTRY",
  15: "B-CREDIT_DEBIT_CARD",
  16: "I-CREDIT_DEBIT_CARD",
  17: "B-CUSTOMER_ID",
  18: "I-CUSTOMER_ID",
  19: "B-CVV",
  20: "I-CVV",
  21: "B-DATE",
  22: "I-DATE",
  23: "B-DATE_OF_BIRTH",
  24: "I-DATE_OF_BIRTH",
  25: "B-DRIVERS_LICENSE",
  26: "I-DRIVERS_LICENSE",
  27: "B-EMAIL",
  28: "I-EMAIL",
  29: "B-EMPLOYEE_ID",
  30: "I-EMPLOYEE_ID",
  31: "B-FAX_NUMBER",
  32: "I-FAX_NUMBER",
  33: "B-GENDER",
  34: "I-GENDER",
  35: "B-GIVEN_NAME",
  36: "I-GIVEN_NAME",
  37: "B-GOVERNMENT_ID",
  38: "I-GOVERNMENT_ID",
  39: "B-IBAN",
  40: "I-IBAN",
  41: "B-LICENSE_PLATE",
  42: "I-LICENSE_PLATE",
  43: "B-MAC_ADDRESS",
  44: "I-MAC_ADDRESS",
  45: "B-MEDICAL_RECORD_NUMBER",
  46: "I-MEDICAL_RECORD_NUMBER",
  47: "B-PASSPORT",
  48: "I-PASSPORT",
  49: "B-PASSWORD",
  50: "I-PASSWORD",
  51: "B-PHONE",
  52: "I-PHONE",
  53: "B-PIN",
  54: "I-PIN",
  55: "B-ROUTING_NUMBER",
  56: "I-ROUTING_NUMBER",
  57: "B-SECONDARY_ADDRESS",
  58: "I-SECONDARY_ADDRESS",
  59: "B-SSN",
  60: "I-SSN",
  61: "B-STATE",
  62: "I-STATE",
  63: "B-STREET_ADDRESS",
  64: "I-STREET_ADDRESS",
  65: "B-STREET_NAME",
  66: "I-STREET_NAME",
  67: "B-SURNAME",
  68: "I-SURNAME",
  69: "B-SWIFT_BIC",
  70: "I-SWIFT_BIC",
  71: "B-TAX_ID",
  72: "I-TAX_ID",
  73: "B-TIME",
  74: "I-TIME",
  75: "B-URL",
  76: "I-URL",
  77: "B-USERNAME",
  78: "I-USERNAME",
  79: "B-ZIP_CODE",
  80: "I-ZIP_CODE",
});

// 5 user-facing PII groups matching Overview filter controls & Practical policy toggles.
export const PRIVACY_GROUPS = Object.freeze({
  identity: Object.freeze({
    id: "identity",
    label: "Identity / Names",
    shortLabel: "Identity",
    description: "Given names, surnames, birth dates, ages, gender, orgs, and timestamps.",
    riskWeight: 2,
  }),
  contact: Object.freeze({
    id: "contact",
    label: "Contact & Location",
    shortLabel: "Contact",
    description: "Emails, phones, faxes, URLs, and street/city/state/postal/country addresses.",
    riskWeight: 3,
  }),
  financial: Object.freeze({
    id: "financial",
    label: "Financial / IBAN / CC",
    shortLabel: "Financial",
    description: "IBANs, payment cards, CVVs, account/routing numbers, and SWIFT/BIC codes.",
    riskWeight: 5,
  }),
  gov: Object.freeze({
    id: "gov",
    label: "Gov ID / Passport",
    shortLabel: "Gov ID",
    description: "Passports, national IDs, SSNs, tax IDs, driver licenses, MRNs, and plates.",
    riskWeight: 5,
  }),
  secrets: Object.freeze({
    id: "secrets",
    label: "Secrets / Network / IP",
    shortLabel: "Secrets",
    description: "API keys, passwords, PINs, usernames, and hardware MAC addresses.",
    riskWeight: 6,
  }),
});

export const ALL_PRIVACY_GROUPS = Object.freeze(Object.keys(PRIVACY_GROUPS));

const META_DEFS = [
  ["GIVEN_NAME", "Given Name", "identity", ["GDPR", "HIPAA"], "Clara, François, 太郎", [
    "Alex",
    "Jordan",
    "Sam",
    "Morgan",
  ]],
  ["SURNAME", "Surname", "identity", ["GDPR", "HIPAA"], "Bennett, Müller, 田中", [
    "Rivera",
    "Novak",
    "Sato",
    "Keller",
  ]],
  ["AGE", "Age", "identity", ["GDPR", "HIPAA"], "37, 64 y.o.", ["30", "40", "50"]],
  ["DATE_OF_BIRTH", "Date of Birth", "identity", ["GDPR", "HIPAA"], "1989-04-18, 1988年5月12日", [
    "1990-01-01",
    "1992-02-02",
    "1994-03-03",
  ]],
  ["DATE", "Date", "identity", ["GDPR", "HIPAA"], "2026-07-20, 12/345/67890", [
    "2000-01-01",
    "2000-01-08",
    "2000-01-15",
  ]],
  ["TIME", "Time", "identity", ["GDPR"], "14:30 UTC", ["09:00", "12:00", "15:00"]],
  ["GENDER", "Gender", "identity", ["GDPR"], "female, non-binary", ["[GENDER_1]", "[GENDER_2]"]],
  ["COMPANY_NAME", "Company / Org", "identity", ["GDPR"], "Northgate Logistics", [
    "Acme Org A",
    "Acme Org B",
    "Acme Org C",
  ]],
  ["EMAIL", "Email Address", "contact", ["GDPR", "HIPAA"], "clara.bennett@northwind.org", [
    "user1@example.invalid",
    "user2@example.invalid",
    "user3@example.invalid",
  ]],
  ["PHONE", "Phone Number", "contact", ["GDPR", "HIPAA"], "+1-415-555-0192, +49 30 5550194", [
    "+1-555-0101",
    "+1-555-0102",
    "+1-555-0103",
  ]],
  ["FAX_NUMBER", "Fax Number", "contact", ["GDPR", "HIPAA"], "+1-415-555-0199", [
    "+1-555-0190",
    "+1-555-0191",
  ]],
  ["URL", "URL", "contact", ["GDPR"], "https://portal.acme.io/u/demo", [
    "https://example.invalid/1",
    "https://example.invalid/2",
  ]],
  [
    "STREET_ADDRESS",
    "Street Address",
    "contact",
    ["GDPR", "HIPAA"],
    "742 Oakridge Avenue, 14 Rue de Rivoli",
    ["100 Example Ave", "200 Sample St", "300 Demo Rd"],
  ],
  ["STREET_NAME", "Street Name", "contact", ["GDPR", "HIPAA"], "Friedrichstraße, Calle Mayor", [
    "Example St",
    "Sample Rd",
    "Demo Ave",
  ]],
  ["BUILDING_NUMBER", "Building No.", "contact", ["GDPR", "HIPAA"], "118, 2-8-1", [
    "100",
    "200",
    "300",
  ]],
  ["SECONDARY_ADDRESS", "Apt / Unit", "contact", ["GDPR", "HIPAA"], "Apt 4B, Suite 310", [
    "Unit 1",
    "Unit 2",
    "Unit 3",
  ]],
  ["CITY", "City", "contact", ["GDPR", "HIPAA"], "Berkeley, Paris, 東京都新宿区", [
    "Exampleville",
    "Sampletown",
    "Metrocity",
  ]],
  ["STATE", "State / Region", "contact", ["GDPR"], "CA, Berlin, 東京都渋谷区", ["EX", "SM", "PL"]],
  ["ZIP_CODE", "Postal / ZIP", "contact", ["GDPR", "HIPAA"], "94704, 10117, 150-0002", [
    "00001",
    "00002",
    "00003",
  ]],
  ["COUNTRY", "Country", "contact", ["GDPR"], "Germany, Japan", ["Country A", "Country B"]],
  ["IBAN", "IBAN", "financial", ["PCI-DSS", "GDPR"], "DE89 3704 0044 0532 0130 00", [
    "IBAN-0000-0001",
    "IBAN-0000-0002",
  ]],
  ["CREDIT_DEBIT_CARD", "Payment Card", "financial", ["PCI-DSS"], "4532-0192-8841-9901", [
    "4000-0000-0000-0001",
    "4000-0000-0000-0002",
  ]],
  ["CVV", "Card CVV", "financial", ["PCI-DSS"], "842", ["000", "001", "002"]],
  ["ACCOUNT_NUMBER", "Account Number", "financial", ["PCI-DSS", "GDPR"], "0041928374", [
    "ACCT-0001",
    "ACCT-0002",
    "ACCT-0003",
  ]],
  ["ROUTING_NUMBER", "Routing Number", "financial", ["PCI-DSS"], "021000021", [
    "000000001",
    "000000002",
  ]],
  ["SWIFT_BIC", "SWIFT / BIC", "financial", ["PCI-DSS", "GDPR"], "DEUTDEFF", [
    "BICEXAMP1",
    "BICEXAMP2",
  ]],
  ["PASSPORT", "Passport", "gov", ["GDPR"], "X94821037", ["PASS-0001", "PASS-0002"]],
  ["GOVERNMENT_ID", "Government ID", "gov", ["GDPR", "HIPAA"], "48291037X", [
    "GOV-00001",
    "GOV-00002",
  ]],
  ["SSN", "SSN", "gov", ["GDPR", "HIPAA", "PCI-DSS"], "472-81-0094", [
    "000-00-0001",
    "000-00-0002",
  ]],
  ["TAX_ID", "Tax ID / TIN", "gov", ["GDPR", "PCI-DSS"], "98-7654321", ["TAX-00001", "TAX-00002"]],
  ["DRIVERS_LICENSE", "Driver's License", "gov", ["GDPR"], "D748-2910-4821", [
    "DL-000001",
    "DL-000002",
  ]],
  ["MEDICAL_RECORD_NUMBER", "Medical Record No.", "gov", ["HIPAA"], "MRN-4829103", [
    "MRN-00001",
    "MRN-00002",
  ]],
  ["CUSTOMER_ID", "Customer ID", "gov", ["GDPR"], "CUST-90412", ["CUST-0001", "CUST-0002"]],
  ["EMPLOYEE_ID", "Employee ID", "gov", ["GDPR"], "EMP-77210", ["EMP-00001", "EMP-00002"]],
  ["LICENSE_PLATE", "License Plate", "gov", ["GDPR"], "B-MW 2026", ["PLT-0001", "PLT-0002"]],
  ["API_KEY", "API Key / Token", "secrets", ["SOC-2"], "sk_live_99482019", [
    "KEY_REDACTED_1",
    "KEY_REDACTED_2",
  ]],
  ["PASSWORD", "Password", "secrets", ["SOC-2"], "Tr0ub4dor&3", [
    "PASS_REDACTED_1",
    "PASS_REDACTED_2",
  ]],
  ["PIN", "PIN Code", "secrets", ["SOC-2", "PCI-DSS"], "4829", ["0000", "0001"]],
  ["USERNAME", "Username", "secrets", ["SOC-2", "GDPR"], "akowalski", [
    "user_a",
    "user_b",
    "user_c",
  ]],
  ["MAC_ADDRESS", "MAC Address", "secrets", ["SOC-2", "GDPR"], "00:1A:2B:3C:4D:5E", [
    "00:00:00:00:00:01",
    "00:00:00:00:00:02",
  ]],
];

export const ENTITY_TYPES = Object.freeze(
  META_DEFS.map(([type, label, group, regimes, example, pseudonyms]) => ({
    type,
    label,
    group,
    regimes,
    example,
    pseudonyms,
  })),
);

export const ENTITY_TYPE_MAP = Object.freeze(
  Object.fromEntries(ENTITY_TYPES.map((item) => [item.type, item])),
);

export const ALL_ENTITY_TYPES = Object.freeze(ENTITY_TYPES.map((item) => item.type));

export const STRUCTURED_BRIDGE_TYPES = new Set([
  "EMAIL",
  "PHONE",
  "FAX_NUMBER",
  "URL",
  "IBAN",
  "CREDIT_DEBIT_CARD",
  "ACCOUNT_NUMBER",
  "ROUTING_NUMBER",
  "SWIFT_BIC",
  "PASSPORT",
  "GOVERNMENT_ID",
  "SSN",
  "TAX_ID",
  "DRIVERS_LICENSE",
  "MEDICAL_RECORD_NUMBER",
  "API_KEY",
  "MAC_ADDRESS",
  "ZIP_CODE",
  "DATE_OF_BIRTH",
  "DATE",
]);

export const REDACTION_MODES = Object.freeze([
  { id: "tag", label: "[TYPE_N] Tags" },
  { id: "block", label: "████ Blocks" },
  { id: "pseudonym", label: "Synthetic Pseudonyms" },
]);

export const AGGREGATION_STRATEGIES = Object.freeze([
  {
    id: "none",
    label: "none (Raw BIO tokens)",
    description: "Every non-O subword piece remains separate with its individual B-/I- score.",
  },
  {
    id: "simple",
    label: "simple (BIO merge · mean score)",
    description:
      "Merges contiguous B-/I- runs and scores the span by arithmetic mean token confidence.",
  },
  {
    id: "max",
    label: "max (BIO merge · max score)",
    description:
      "Merges contiguous B-/I- runs and scores the span by its highest-confidence token.",
  },
]);

export const THRESHOLD_SWEEP_GRID = Object.freeze([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]);

// 5 curated synthetic presets for Overview (zero real PII).
export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "en-support",
    label: "EN · Support + Passport / IBAN",
    text:
      "Hello support, my name is Clara Bennett (DOB 1989-04-18, age 37). My passport number is X94821037, " +
      "IBAN DE89 3704 0044 0532 0130 00, SWIFT DEUTDEFF, email clara.bennett@northwind.org, " +
      "phone +1-415-555-0192 at 742 Oakridge Avenue, Berkeley, CA 94704.",
  },
  {
    id: "eu-gdpr",
    label: "FR / DE / ES · GDPR Notice",
    text:
      "Bonjour François Moreau (14 Rue de Rivoli, Paris 75004, FR76 3000 6000 0112 3456 7890 189). " +
      "Sehr geehrte Frau Hannah Weber, Friedrichstraße 118, Berlin 10117, Tel +49 30 5550194. " +
      "Estimado Carlos Mendoza, Calle Mayor 48, Madrid 28013, DNI 48291037X, carlos@ejemplo.es.",
  },
  {
    id: "cloud-leak",
    label: "Secrets · API Key + Card Leak",
    text:
      "WARN deploy.auth user=alex.kowalski@acme.io api_key=sk_live_99482019384712 password=Tr0ub4dor&3 " +
      "card=4532-0192-8841-9901 cvv=842 mac=00:1A:2B:3C:4D:5E url=https://portal.acme.io/u/akowalski",
  },
  {
    id: "clinical-intake",
    label: "Clinical · Phone / SSN Intake",
    text:
      "Patient Elena Vance, DOB 1974-11-03, MRN-4829103, SSN 472-81-0094, phone (555) 867-5309, " +
      "employer Northgate Logistics, driver license D748-2910-4821.",
  },
  {
    id: "polyglot-invoice",
    label: "Polyglot · EN + JA Invoice",
    text: "Invoice #INV-902 | Tanaka Taro (田中太郎), 東京都渋谷区 150-0002, +81 3-5555-0192, " +
      "taro.tanaka@example.jp | Tax ID 98-7654321 | Account 0041928374, Routing 021000021.",
  },
]);

export const BASICS_SAMPLES = Object.freeze([
  {
    id: "ja-en",
    label: "JA + EN · Mixed Script Subwords",
    text:
      "Invoice #INV-902 | Tanaka Taro (田中太郎), 東京都渋谷区 150-0002, +81 3-5555-0192, taro.tanaka@example.jp.",
  },
  {
    id: "de-street",
    label: "DE · Compound Street & IBAN",
    text:
      "Hannah Weber wohnt in der Friedrichstraße 118, Berlin 10117. IBAN DE89 3704 0044 0532 0130 00, Tel +49 30 5550194.",
  },
  {
    id: "secrets",
    label: "SOC-2 · Credentials & Card",
    text:
      "api_key=sk_live_99482019384712 password=Tr0ub4dor&3 card=4532-0192-8841-9901 cvv=842 mac=00:1A:2B:3C:4D:5E",
  },
]);

export const BASICS_GOLD_BENCHMARK = Object.freeze({
  label: "Multilingual Structured ID vs Name/Address Benchmark",
  text: "Contact Tanaka Taro (田中太郎) at taro.tanaka@example.jp, phone +81 3-5555-0192, " +
    "IBAN DE89 3704 0044 0532 0130 00, passport X94821037, SSN 472-81-0094, " +
    "Hannah Weber, Friedrichstraße 118, Berlin 10117.",
  gold: [
    { text: "Tanaka", type: "GIVEN_NAME", bucket: "personAddress" },
    { text: "Taro", type: "GIVEN_NAME", bucket: "personAddress" },
    { text: "田中", type: "SURNAME", bucket: "personAddress" },
    { text: "太郎", type: "GIVEN_NAME", bucket: "personAddress" },
    { text: "taro.tanaka@example.jp", type: "EMAIL", bucket: "structured" },
    { text: "+81 3-5555-0192", type: "PHONE", bucket: "structured" },
    { text: "DE89 3704 0044 0532 0130 00", type: "IBAN", bucket: "structured" },
    { text: "X94821037", type: "PASSPORT", bucket: "structured" },
    { text: "472-81-0094", type: "SSN", bucket: "structured" },
    { text: "Hannah", type: "GIVEN_NAME", bucket: "personAddress" },
    { text: "Weber", type: "SURNAME", bucket: "personAddress" },
    { text: "Friedrichstraße", type: "STREET_ADDRESS", bucket: "personAddress" },
    { text: "118", type: "BUILDING_NUMBER", bucket: "personAddress" },
    { text: "Berlin", type: "CITY", bucket: "personAddress" },
    { text: "10117", type: "ZIP_CODE", bucket: "structured" },
  ],
});

export const PRACTICAL_PRESETS = Object.freeze([
  {
    id: "gdpr-queue",
    label: "GDPR Support Queue (5 docs)",
    docs: [
      {
        id: "DOC-101",
        title: "EN · Card Refund",
        text:
          "Customer Clara Bennett (clara.bennett@northwind.org, +1-415-555-0192) requested a chargeback review on card 4532-0192-8841-9901.",
      },
      {
        id: "DOC-102",
        title: "FR · Article 17 Erasure",
        text:
          "Bonjour François Moreau, 14 Rue de Rivoli, Paris 75004 — demande d'effacement pour IBAN FR76 3000 6000 0112 3456 7890 189.",
      },
      {
        id: "DOC-103",
        title: "DE · Address Update",
        text:
          "Hannah Weber, Friedrichstraße 118, Berlin 10117, Tel +49 30 5550194, Reisepass X94821037.",
      },
      {
        id: "DOC-104",
        title: "ES · Account Access",
        text:
          "Carlos Mendoza (carlos@ejemplo.es, DNI 48291037X) solicita restablecer su PIN 4829 en Calle Mayor 48, Madrid 28013.",
      },
      {
        id: "DOC-105",
        title: "Clean Telemetry Control",
        text:
          "Service health probe OK: cache hit ratio 99.4%, p95 latency 18 ms across 4 edge workers.",
      },
    ],
  },
  {
    id: "soc2-logs",
    label: "SOC-2 Incident & Secret Logs (4 docs)",
    docs: [
      {
        id: "LOG-201",
        title: "Auth Token Exposure",
        text:
          "WARN deploy.auth user=akowalski email=alex.kowalski@acme.io api_key=sk_live_99482019384712 password=Tr0ub4dor&3",
      },
      {
        id: "LOG-202",
        title: "Device MAC & CVV Leak",
        text:
          "ERROR checkout.gateway mac=00:1A:2B:3C:4D:5E card=4532-0192-8841-9901 cvv=842 phone=+1-415-555-0192",
      },
      {
        id: "LOG-203",
        title: "JA · Support Escalation",
        text:
          "田中太郎 (taro.tanaka@example.jp, 03-5555-0192) reported billing account 0041928374 mismatch.",
      },
      {
        id: "LOG-204",
        title: "Clean Kernel Heartbeat",
        text: "INFO worker.heartbeat queue_depth=0 wasm_simd=true memory_mb=42.1 status=healthy",
      },
    ],
  },
  {
    id: "csv-ragged",
    label: "Ragged Customer CSV (4 rows)",
    csvText: [
      "ticket_id,channel,customer_note,region",
      'CASE-901,email,"Call Clara Bennett at +1-415-555-0192 or clara.bennett@northwind.org re SSN 472-81-0094.",US',
      'CASE-902,web,"=HYPERLINK(""https://example.org"",""Docs"") Wire bounce for Hannah Weber, DE89 3704 0044 0532 0130 00"',
      'CASE-903,chat,"Password Tr0ub4dor&3 reset requested by akowalski, PIN 4829."',
      'CASE-904,ops,"All edge nodes passed automated compliance checks with zero customer identifiers.",EU',
    ].join("\n"),
  },
]);

export const POLICY_TEMPLATES = Object.freeze([
  {
    id: "strict",
    label: "GDPR / SOC-2 Strict (All 5)",
    groups: ["identity", "contact", "financial", "gov", "secrets"],
  },
  {
    id: "secrets-fin",
    label: "Secrets & Financial + Gov IDs",
    groups: ["financial", "gov", "secrets"],
  },
  {
    id: "support-safe",
    label: "Support-Safe (Keep Identity Names)",
    groups: ["contact", "financial", "gov", "secrets"],
  },
]);

export const LONG_CONTEXT_FILLER =
  "System telemetry nominal across edge workers and local IndexedDB shards with zero customer identifiers present. ";

export function buildLongContextProbe(repeatCount = 46) {
  const head = "Head PII (before 512 tokens): Clara Bennett, email clara.bennett@northwind.org. ";
  const body = LONG_CONTEXT_FILLER.repeat(repeatCount);
  const tail =
    "Tail PII (past 512 tokens): Wolfgang Müller, IBAN DE89 3704 0044 0532 0130 00, phone +49 30 5550194.";
  return {
    text: head + body + tail,
    headTargets: ["Clara", "Bennett", "clara.bennett@northwind.org"],
    tailTargets: ["Wolfgang", "Müller", "DE89 3704 0044 0532 0130 00", "+49 30 5550194"],
  };
}

export const WILD_PROBES = Object.freeze([
  {
    id: "obfuscated-email",
    label: "Obfuscated Email & PIN",
    kind: "stress",
    note:
      "Tests bracketed [at]/[dot] email obfuscation, spaced German phone, PIN, and license plate.",
    text: "Contact Alice Meyer via alice [at] northwind [dot] org or +49 (0) 30 / 555 01 94; " +
      "backup PIN 4829 and license plate B-MW 2026.",
  },
  {
    id: "ja-nonlatin",
    label: "Japanese CJK Script",
    kind: "multilingual",
    note: "Cross-script Japanese name, ward/street address, phone, email, and kanji birth date.",
    text:
      "田中太郎さんの自宅は東京都新宿区西新宿2-8-1、電話は03-5555-0192、メールはtaro.tanaka@example.jp、生年月日は1988年5月12日です。",
  },
  {
    id: "eu-multilingual",
    label: "DE / FR / ES Mixed Format",
    kind: "multilingual",
    note: "Mixed German, French, and Spanish addresses, national ID, IBAN, and phone formatting.",
    text: "François Moreau (14 Rue de Rivoli, Paris 75004, FR76 3000 6000 0112 3456 7890 189) · " +
      "Hannah Weber, Friedrichstraße 118, Berlin 10117, +49 30 5550194 · " +
      "Carlos Mendoza, DNI 48291037X, carlos@ejemplo.es.",
  },
  {
    id: "code-fictional-fp",
    label: "Code & Fictional FP Stress",
    kind: "fp-stress",
    note:
      "Probes false-positive restraint on JSON/code keys vs fictional names (Sherlock Holmes) and public URLs.",
    text:
      "const config = { maxRetries: 3, endpoint: 'https://api.example.com/v2/health', timeoutMs: 1500 }; " +
      "// Fictional character Sherlock Holmes at 221B Baker Street.",
  },
  {
    id: "ocr-noise",
    label: "OCR / Case-Drop Noise",
    kind: "stress",
    note: "Lowercase dictation + OCR substitution noise (Carl0s, missing punctuation).",
    text:
      "please email elena vance at elena.vance@example.org or call 415 555 0192 asap id Carl0s Vega ssn 472 81 0094",
  },
]);

export const DEFAULT_COMPLIANCE_LABELS = Object.freeze([
  "GDPR personal data erasure or privacy request",
  "PCI-DSS payment card or bank wire dispute",
  "SOC-2 security credential or API key leak",
  "public technical documentation inquiry",
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "gdpr-erasure",
    label: "FR · GDPR Erasure Request",
    text:
      "Subject: Article 17 GDPR erasure request. I am François Moreau residing at 14 Rue de Rivoli, Paris 75004 " +
      "(email francois.moreau@courriel.fr, passport X94821037). Under EU data protection law, please erase all " +
      "personal records and confirm deletion within 30 days.",
  },
  {
    id: "pci-wire",
    label: "EN · PCI-DSS Card & IBAN Dispute",
    text:
      "Urgent billing chargeback: customer Clara Bennett (clara.bennett@northwind.org, +1-415-555-0192) " +
      "reported duplicate debit on payment card 4532-0192-8841-9901 (CVV 842) and wire IBAN DE89 3704 0044 0532 0130 00. " +
      "Please reconcile the settlement and issue a merchant refund.",
  },
  {
    id: "soc2-secret",
    label: "SOC-2 · Leaked Credential Alert",
    text:
      "Security incident triage: engineer Alex Kowalski (alex.kowalski@acme.io) accidentally committed " +
      "api_key=sk_live_99482019384712 and password=Tr0ub4dor&3 to staging logs. Rotate credentials and revoke the secret token immediately.",
  },
  {
    id: "public-tech",
    label: "Public · Non-PII Tech Inquiry",
    text:
      "How do Cross-Origin-Opener-Policy headers enable WebAssembly multi-threading for static browser inference apps? " +
      "No personal account identifiers or customer records are included in this documentation question.",
  },
]);

// ── 1. BIO Label Parsing & SentencePiece Unicode Offset Alignment ────────────

const COMBINING_MARKS_RE = /[\u0300-\u036f]/g;
const SINGLE_COMBINING_RE = /^[\u0300-\u036f]$/;
const BRIDGE_PUNCT_RE = /^[-./:@_+()[\],;]+$/;
const SPECIAL_TOKENS = new Set([
  "<bos>",
  "<eos>",
  "<pad>",
  "<mask>",
  "[CLS]",
  "[SEP]",
  "[PAD]",
  "[MASK]",
]);

/**
 * Parse a BIO label string ("O", "B-GIVEN_NAME", "I-IBAN") into structured fields.
 */
export function parseBioLabel(label) {
  const raw = String(label ?? "O").trim();
  if (!raw || raw === "O") {
    return { raw: "O", bioTag: "O", entityType: "O" };
  }
  if (raw.startsWith("B-")) {
    return { raw, bioTag: "B", entityType: raw.slice(2) };
  }
  if (raw.startsWith("I-")) {
    return { raw, bioTag: "I", entityType: raw.slice(2) };
  }
  return { raw, bioTag: "B", entityType: raw };
}

/**
 * Build a lowercased, accent-stripped (NFD) index map back to exact UTF-16 character offsets.
 */
export function buildNormalizedIndexMap(text) {
  const src = String(text ?? "");
  let norm = "";
  const starts = [];
  const ends = [];

  for (let i = 0; i < src.length; i++) {
    let origEnd = i + 1;
    while (origEnd < src.length && SINGLE_COMBINING_RE.test(src[origEnd])) {
      origEnd += 1;
    }
    const cluster = src.slice(i, origEnd);
    const stripped = cluster.normalize("NFD").replace(COMBINING_MARKS_RE, "").toLowerCase();
    for (let k = 0; k < stripped.length; k++) {
      norm += stripped[k];
      starts.push(i);
      ends.push(origEnd);
    }
    i = origEnd - 1;
  }

  return { src, norm, starts, ends };
}

function normalizePieceText(raw) {
  return String(raw ?? "")
    .normalize("NFD")
    .replace(COMBINING_MARKS_RE, "")
    .toLowerCase();
}

/**
 * Align raw SentencePiece / TokenizersBackend token-classification predictions from
 * `onnx-community/nym-pii-multilingual-ONNX` onto exact UTF-16 character offsets in `text`.
 *
 * Transformers.js decodes SentencePiece `▁` as a leading space on word-initial pieces
 * (e.g. `" Clara"`, `" Bennett"`, `" Friedrich"`), keeps subwords/digits/CJK unprefixed
 * (`"straße"`, `"nett"`, `"田中"`), and emits standalone `" "` pieces inside spaced IDs.
 */
export function alignTokensToText(rawTokens, text) {
  const src = String(text ?? "");
  const map = buildNormalizedIndexMap(src);
  const aligned = [];
  let srcCursor = 0;
  let normCursor = 0;
  let nanCount = 0;

  const advanceNormTo = (origOffset) => {
    while (normCursor < map.ends.length && map.ends[normCursor] <= origOffset) {
      normCursor += 1;
    }
  };

  const list = Array.isArray(rawTokens) ? rawTokens : [];
  for (let i = 0; i < list.length; i++) {
    const t = list[i];
    if (!t || typeof t !== "object") continue;
    const rawWord = String(t.word ?? "");
    if (!rawWord || SPECIAL_TOKENS.has(rawWord)) continue;

    const rawScore = Number(t.score);
    const score = Number.isFinite(rawScore) ? rawScore : 0;
    if (!Number.isFinite(rawScore)) nanCount += 1;

    const parsed = parseBioLabel(t.entity ?? t.entity_group ?? "O");
    const index = Number.isFinite(Number(t.index)) ? Number(t.index) : i + 1;

    const hadLeadingSpace = /^\s/.test(rawWord) && rawWord.trim().length > 0;
    const isWhitespaceOnly = rawWord.trim().length === 0;
    const trimmedWord = isWhitespaceOnly ? rawWord : rawWord.replace(/^\s+/, "");
    const hasWordPiecePrefix = trimmedWord.startsWith("##");
    const cleanWord = hasWordPiecePrefix ? trimmedWord.slice(2) : trimmedWord;
    const normPiece = normalizePieceText(cleanWord);

    let start = null;
    let end = null;

    if (
      typeof t.start === "number" &&
      typeof t.end === "number" &&
      Number.isFinite(t.start) &&
      Number.isFinite(t.end) &&
      t.start >= 0 &&
      t.end > t.start &&
      t.end <= src.length
    ) {
      start = t.start;
      end = t.end;
      srcCursor = end;
      advanceNormTo(end);
    } else if (isWhitespaceOnly) {
      if (srcCursor < src.length && /\s/.test(src[srcCursor])) {
        start = srcCursor;
        end = srcCursor + 1;
        srcCursor = end;
        advanceNormTo(end);
      }
    } else if (rawWord === "<unk>" || rawWord === "[UNK]") {
      while (srcCursor < src.length && /\s/.test(src[srcCursor])) srcCursor += 1;
      if (srcCursor < src.length) {
        start = srcCursor;
        while (srcCursor < src.length && !/\s/.test(src[srcCursor])) srcCursor += 1;
        end = srcCursor;
        advanceNormTo(end);
      }
    } else if (cleanWord.length > 0) {
      // Exact search from srcCursor (skipping leading whitespace if SentencePiece added leading space).
      const searchFrom = hadLeadingSpace
        ? (() => {
          let p = srcCursor;
          while (p < src.length && /\s/.test(src[p])) p += 1;
          return p;
        })()
        : srcCursor;

      const exactIdx = src.indexOf(cleanWord, searchFrom);
      const localWindow = 64;
      if (exactIdx >= 0 && exactIdx - searchFrom <= localWindow) {
        start = exactIdx;
        end = exactIdx + cleanWord.length;
        srcCursor = end;
        advanceNormTo(end);
      } else if (normPiece.length > 0) {
        advanceNormTo(searchFrom);
        const normAt = map.norm.indexOf(normPiece, normCursor);
        if (normAt >= 0) {
          const endNorm = normAt + normPiece.length - 1;
          start = map.starts[normAt];
          end = map.ends[endNorm];
          srcCursor = end;
          normCursor = normAt + normPiece.length;
        }
      }
    }

    const prevToken = aligned.length > 0 ? aligned[aligned.length - 1] : null;
    const isSubword = !isWhitespaceOnly &&
      !hadLeadingSpace &&
      (hasWordPiecePrefix || (prevToken != null && start != null && prevToken.end === start));

    aligned.push({
      index,
      word: rawWord,
      cleanWord,
      isSubword,
      isWhitespaceOnly,
      hadLeadingSpace,
      entity: parsed.raw,
      bioTag: parsed.bioTag,
      entityType: parsed.entityType,
      score,
      start,
      end,
      surface: start != null && end != null ? src.slice(start, end) : cleanWord,
    });
  }

  return { tokens: aligned, nanCount };
}

/**
 * Deterministic 81-class BIO span merger supporting all three aggregation strategies:
 *   - "none":   raw non-O token predictions (no BIO merging)
 *   - "simple": merge contiguous B-/I- / subword spans, scored by arithmetic mean token score
 *   - "max":    merge contiguous B-/I- / subword spans, scored by max token score
 */
export function mergeBioSpans(rawTokens, text, options = {}) {
  const {
    minScore = DEFAULT_CONFIDENCE_THRESHOLD,
    allowedTypes = null,
    aggregationStrategy = "simple",
    bridgePunctuation = true,
    rescueSubwordTail = true,
  } = options;

  const src = String(text ?? "");
  const { tokens, nanCount } = alignTokensToText(rawTokens, src);

  if (aggregationStrategy === "none") {
    const rawSpans = [];
    for (const t of tokens) {
      if (t.entityType === "O" || t.start == null || t.end == null || t.end <= t.start) continue;
      if (t.isWhitespaceOnly) continue;
      const meta = ENTITY_TYPE_MAP[t.entityType];
      rawSpans.push({
        type: t.entityType,
        label: meta ? meta.label : t.entityType,
        group: meta ? meta.group : "identity",
        start: t.start,
        end: t.end,
        text: src.slice(t.start, t.end),
        score: t.score,
        minTokenScore: t.score,
        maxTokenScore: t.score,
        tokenCount: 1,
        tokens: [t],
      });
    }
    const spans = rawSpans.filter((s) => {
      if (s.score < minScore) return false;
      if (allowedTypes && !allowedTypes.has(s.type)) return false;
      return true;
    });
    const counts = {};
    for (const s of spans) counts[s.type] = (counts[s.type] || 0) + 1;
    return { tokens, allSpans: rawSpans, spans, counts, nanCount };
  }

  const rawSpans = [];
  let cur = null;

  function flushCurrent() {
    if (!cur) return;
    // Trim trailing whitespace tokens from a span.
    while (cur.tokens.length > 0 && cur.tokens[cur.tokens.length - 1].isWhitespaceOnly) {
      cur.tokens.pop();
    }
    const located = cur.tokens.filter((t) =>
      t.start != null && t.end != null && !t.isWhitespaceOnly
    );
    if (located.length > 0) {
      const start = Math.min(...located.map((t) => t.start));
      const end = Math.max(...located.map((t) => t.end));
      const scoredTokens = cur.entityTokens.filter((t) => !t.isWhitespaceOnly);
      const meanScore = scoredTokens.length > 0
        ? scoredTokens.reduce((sum, t) => sum + t.score, 0) / scoredTokens.length
        : 0;
      const maxScore = scoredTokens.length > 0 ? Math.max(...scoredTokens.map((t) => t.score)) : 0;
      const minTokScore = scoredTokens.length > 0
        ? Math.min(...scoredTokens.map((t) => t.score))
        : 0;
      const aggScore = aggregationStrategy === "max" ? maxScore : meanScore;
      const meta = ENTITY_TYPE_MAP[cur.type];
      rawSpans.push({
        type: cur.type,
        label: meta ? meta.label : cur.type,
        group: meta ? meta.group : "identity",
        start,
        end,
        text: src.slice(start, end),
        score: aggScore,
        meanScore,
        minTokenScore: minTokScore,
        maxTokenScore: maxScore,
        tokenCount: cur.tokens.length,
        tokens: cur.tokens.map((t) => ({
          index: t.index,
          word: t.word,
          entity: t.entity,
          bioTag: t.bioTag,
          score: t.score,
          start: t.start,
          end: t.end,
        })),
      });
    }
    cur = null;
  }

  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.start == null || t.end == null) {
      flushCurrent();
      continue;
    }

    if (t.entityType === "O") {
      const prevChar = cur && cur.end > 0 ? src[cur.end - 1] : "";
      const isLatinTailContinuation =
        (t.word.startsWith("##") || /^[a-z\u00e0-\u00ff\u0100-\u017f]+$/.test(t.cleanWord)) &&
        /[a-zA-Z\u00c0-\u024f]/.test(prevChar);
      if (
        rescueSubwordTail &&
        cur &&
        t.isSubword &&
        t.start === cur.end &&
        cur.bridge.length === 0 &&
        isLatinTailContinuation
      ) {
        cur.tokens.push(t);
        cur.end = t.end;
        continue;
      }

      if (
        bridgePunctuation &&
        cur &&
        STRUCTURED_BRIDGE_TYPES.has(cur.type) &&
        BRIDGE_PUNCT_RE.test(t.surface.trim()) &&
        t.start - cur.end <= 1 &&
        cur.bridge.length < 3
      ) {
        cur.bridge.push(t);
        continue;
      }

      flushCurrent();
      continue;
    }

    const type = t.entityType;
    const prevEnd = cur
      ? cur.bridge.length > 0 ? cur.bridge[cur.bridge.length - 1].end : cur.end
      : -1;
    const gapText = cur && t.start >= prevEnd ? src.slice(prevEnd, t.start) : "";
    const tightGap = cur != null && t.start >= prevEnd && gapText.length <= 2 &&
      /^\s*$/.test(gapText);
    const zeroGap = cur != null && t.start === prevEnd;

    const continuesByBio = cur && cur.type === type && t.bioTag === "I";
    const continuesBySubword = cur && cur.type === type && t.isSubword && zeroGap;
    const continuesAcrossBridge = cur &&
      cur.type === type &&
      cur.bridge.length > 0 &&
      STRUCTURED_BRIDGE_TYPES.has(type) &&
      tightGap;

    if (continuesByBio || continuesBySubword || continuesAcrossBridge) {
      if (cur.bridge.length > 0) {
        for (const b of cur.bridge) cur.tokens.push(b);
        cur.bridge = [];
      }
      cur.tokens.push(t);
      cur.entityTokens.push(t);
      cur.end = Math.max(cur.end, t.end);
    } else {
      flushCurrent();
      if (!t.isWhitespaceOnly) {
        cur = {
          type,
          tokens: [t],
          entityTokens: [t],
          bridge: [],
          start: t.start,
          end: t.end,
        };
      }
    }
  }
  flushCurrent();

  const spans = rawSpans.filter((s) => {
    if (s.score < minScore) return false;
    if (allowedTypes && !allowedTypes.has(s.type)) return false;
    return true;
  });

  spans.sort((a, b) => a.start - b.start || b.end - a.end);
  const cleanSpans = [];
  let lastEnd = -1;
  for (const s of spans) {
    if (s.start < lastEnd) continue;
    cleanSpans.push(s);
    lastEnd = s.end;
  }

  const counts = {};
  for (const s of cleanSpans) counts[s.type] = (counts[s.type] || 0) + 1;

  return { tokens, allSpans: rawSpans, spans: cleanSpans, counts, nanCount };
}

// ── 2. Redaction, Policy Filtering & Zero-PII Verification ───────────────────

export function allowedTypesForGroups(enabledGroups) {
  const groups = enabledGroups instanceof Set ? enabledGroups : new Set(enabledGroups || []);
  const out = new Set();
  for (const item of ENTITY_TYPES) {
    if (groups.has(item.group)) out.add(item.type);
  }
  return out;
}

/**
 * Redact detected spans from `text` in one of three deterministic modes:
 *   - "tag":       [GIVEN_NAME_1], [IBAN_1], ... (consistent per repeated value)
 *   - "block":     ████ blocks sized to original span length
 *   - "pseudonym": clearly synthetic placeholder (consistent per repeated value)
 */
export function redactText(text, spans, { mode = "tag", allowedTypes = null } = {}) {
  const src = String(text ?? "");
  const filtered = (Array.isArray(spans) ? spans : [])
    .filter((s) => s && typeof s.start === "number" && typeof s.end === "number" && s.end > s.start)
    .filter((s) => !allowedTypes || allowedTypes.has(s.type))
    .slice()
    .sort((a, b) => a.start - b.start);

  const typeCounters = new Map();
  const valueMap = new Map();
  const replacements = [];

  let out = "";
  let cursor = 0;

  for (const span of filtered) {
    if (span.start < cursor) continue;
    out += src.slice(cursor, span.start);

    const original = src.slice(span.start, span.end);
    const normKey = `${span.type}\0${original.trim().toLowerCase()}`;
    let replacement = "";

    if (mode === "block") {
      const len = Math.max(4, Math.min(original.length, 32));
      replacement = "█".repeat(len);
    } else if (mode === "pseudonym") {
      if (valueMap.has(normKey)) {
        replacement = valueMap.get(normKey);
      } else {
        const nextIdx = (typeCounters.get(span.type) || 0) + 1;
        typeCounters.set(span.type, nextIdx);
        const meta = ENTITY_TYPE_MAP[span.type];
        const pool = meta?.pseudonyms || [`SAMPLE_${span.type}`];
        const base = pool[(nextIdx - 1) % pool.length];
        replacement = nextIdx > pool.length ? `${base}-${nextIdx}` : base;
        valueMap.set(normKey, replacement);
      }
    } else {
      if (valueMap.has(normKey)) {
        replacement = valueMap.get(normKey);
      } else {
        const nextIdx = (typeCounters.get(span.type) || 0) + 1;
        typeCounters.set(span.type, nextIdx);
        replacement = `[${span.type}_${nextIdx}]`;
        valueMap.set(normKey, replacement);
      }
    }

    const redactedStart = out.length;
    out += replacement;
    const redactedEnd = out.length;

    replacements.push({
      index: replacements.length + 1,
      type: span.type,
      label: span.label || ENTITY_TYPE_MAP[span.type]?.label || span.type,
      group: span.group || ENTITY_TYPE_MAP[span.type]?.group || "identity",
      score: span.score,
      start: span.start,
      end: span.end,
      redactedStart,
      redactedEnd,
      original,
      replacement,
    });

    cursor = span.end;
  }

  out += src.slice(cursor);

  return {
    mode,
    originalText: src,
    redactedText: out,
    replacements,
    redactedCount: replacements.length,
  };
}

/**
 * Verify that none of the original detected PII values remain in `redactedText`.
 */
export function verifyZeroPhiHandoff(redactedText, replacements) {
  const hay = String(redactedText ?? "").toLowerCase();
  const seen = new Set();
  const leakedItems = [];
  let checkedCount = 0;

  for (const r of replacements || []) {
    const orig = String(r?.original ?? "").trim();
    if (orig.length < 3) continue;
    const key = orig.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    checkedCount += 1;
    if (hay.includes(key)) {
      leakedItems.push({ type: r.type, original: orig });
    }
  }

  return {
    clean: leakedItems.length === 0,
    checkedCount,
    leakedCount: leakedItems.length,
    leakedItems,
  };
}

export function summarizeComplianceRisk(spans) {
  const list = Array.isArray(spans) ? spans : [];
  const groupCounts = { identity: 0, contact: 0, financial: 0, gov: 0, secrets: 0 };
  const regimes = new Set();
  let riskPoints = 0;

  for (const s of list) {
    const grp = ENTITY_TYPE_MAP[s.type]?.group || s.group || "identity";
    groupCounts[grp] = (groupCounts[grp] || 0) + 1;
    riskPoints += PRIVACY_GROUPS[grp]?.riskWeight ?? 2;
    for (const r of ENTITY_TYPE_MAP[s.type]?.regimes || []) regimes.add(r);
  }

  let level = "Low (No PII detected)";
  let severity = "good";
  if (
    groupCounts.secrets > 0 || groupCounts.financial > 0 || groupCounts.gov > 0 || riskPoints >= 12
  ) {
    level = "High (Secrets / Financial / Gov ID PII)";
    severity = "bad";
  } else if (list.length > 0) {
    level = "Moderate (Identity / Contact PII)";
    severity = "warn";
  }

  return {
    totalSpans: list.length,
    groupCounts,
    regimes: [...regimes].sort(),
    riskPoints,
    level,
    severity,
  };
}

// ── 3. Gold Evaluation, Threshold Sweep & Dynamic Stage 2 NLI Mapping ────────

/**
 * Evaluate predicted spans against annotated gold spans by substring overlap.
 */
export function evaluatePiiGold(spans, gold, text) {
  const src = String(text ?? "");
  const preds = (Array.isArray(spans) ? spans : []).map((s, idx) => ({ ...s, _idx: idx }));
  const matchedPredIdx = new Set();
  const missed = [];
  let tp = 0;

  let searchCursor = 0;
  for (const g of gold || []) {
    let gStart = g.start;
    let gEnd = g.end;
    if (gStart == null || gEnd == null) {
      const at = src.indexOf(g.text, searchCursor);
      if (at >= 0) {
        gStart = at;
        gEnd = at + g.text.length;
        searchCursor = gEnd;
      } else {
        const fallbackAt = src.indexOf(g.text);
        gStart = fallbackAt >= 0 ? fallbackAt : 0;
        gEnd = fallbackAt >= 0 ? fallbackAt + g.text.length : 0;
      }
    }

    const match = preds.find((p) =>
      !matchedPredIdx.has(p._idx) &&
      p.start < gEnd &&
      p.end > gStart
    );
    if (match) {
      matchedPredIdx.add(match._idx);
      tp += 1;
    } else {
      missed.push({ text: g.text, type: g.type, bucket: g.bucket || "structured" });
    }
  }

  const totalGold = (gold || []).length;
  const fn = Math.max(0, totalGold - tp);
  const fp = Math.max(0, preds.length - matchedPredIdx.size);
  const recall = totalGold > 0 ? tp / totalGold : 1;
  const precision = preds.length > 0 ? tp / preds.length : (totalGold === 0 ? 1 : 0);
  const f1 = recall + precision > 0 ? (2 * recall * precision) / (recall + precision) : 0;

  return { totalGold, tp, fp, fn, recall, precision, f1, missed };
}

export function sweepConfidenceThresholds(allSpans, gold, text, grid = THRESHOLD_SWEEP_GRID) {
  const structuredGold = (gold || []).filter((g) => g.bucket === "structured");
  const personAddrGold = (gold || []).filter((g) => g.bucket !== "structured");

  return (grid || THRESHOLD_SWEEP_GRID).map((threshold) => {
    const kept = (allSpans || []).filter((s) => s.score >= threshold);
    const overall = evaluatePiiGold(kept, gold, text);
    const structured = evaluatePiiGold(
      kept.filter((s) => STRUCTURED_BRIDGE_TYPES.has(s.type) || s.type === "ZIP_CODE"),
      structuredGold,
      text,
    );
    const personAddr = evaluatePiiGold(
      kept.filter((s) => !STRUCTURED_BRIDGE_TYPES.has(s.type) && s.type !== "ZIP_CODE"),
      personAddrGold,
      text,
    );
    return {
      threshold,
      ...overall,
      structuredRecall: structured.recall,
      personAddressRecall: personAddr.recall,
    };
  });
}

/**
 * Dynamically map zero-shot-text/worker.js NLI rows using `res.classNames` rather than
 * hardcoded indices, because DeBERTa-v3 id2label ordering varies by checkpoint config.
 */
export function mapNliClassProbabilities(nliRows, classNames) {
  const names = Array.isArray(classNames) && classNames.length > 0
    ? classNames.map((n) => String(n).toLowerCase())
    : ["contradiction", "neutral", "entailment"];

  const findIdx = (needle, fallback) => {
    const idx = names.findIndex((n) => n.includes(needle));
    return idx >= 0 ? idx : fallback;
  };

  const entailIdx = findIdx("entail", Math.min(2, names.length - 1));
  const contraIdx = findIdx("contra", 0);
  const neutralIdx = findIdx(
    "neutr",
    [0, 1, 2].find((i) => i !== entailIdx && i !== contraIdx && i < names.length) ?? 1,
  );

  const rows = (Array.isArray(nliRows) ? nliRows : []).map((row) => {
    const probs = Array.isArray(row?.probs) ? row.probs : [];
    const logits = Array.isArray(row?.logits) ? row.logits : [];
    return {
      label: String(row?.label ?? ""),
      entailment: Number.isFinite(probs[entailIdx]) ? probs[entailIdx] : 0,
      neutral: Number.isFinite(probs[neutralIdx]) ? probs[neutralIdx] : 0,
      contradiction: Number.isFinite(probs[contraIdx]) ? probs[contraIdx] : 0,
      entailmentLogit: Number.isFinite(logits[entailIdx]) ? logits[entailIdx] : 0,
      neutralLogit: Number.isFinite(logits[neutralIdx]) ? logits[neutralIdx] : 0,
      contradictionLogit: Number.isFinite(logits[contraIdx]) ? logits[contraIdx] : 0,
    };
  });

  return {
    classNames: names,
    indices: { entailment: entailIdx, neutral: neutralIdx, contradiction: contraIdx },
    rows,
  };
}

// ── 4. RFC 4180 CSV Parsing, Auto-Column Detection & OWASP Formula-Safe Exports ──

const FORMULA_PREFIX_RE = /^[=+\-@\t\r]/;

/**
 * Neutralize spreadsheet formula injection (=, +, -, @, TAB, CR) and quote per RFC 4180.
 */
export function csvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_PREFIX_RE.test(s) || FORMULA_PREFIX_RE.test(s.trimStart())) {
    s = `'${s}`;
  }
  if (/[",\n\r]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export const AUDIT_CSV_COLUMNS = Object.freeze([
  "docId",
  "docTitle",
  "spanIndex",
  "entityType",
  "group",
  "score",
  "start",
  "end",
  "originalText",
  "replacement",
  "mode",
]);

export function formatExportCsv(rows, columns = AUDIT_CSV_COLUMNS) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map(csvCell).join(",")];
  for (const row of rows || []) {
    lines.push(cols.map((c) => csvCell(row?.[c])).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

/**
 * Parse RFC 4180 CSV text (quoted fields, doubled quotes, embedded newlines, ragged rows).
 */
export function parseCsvRows(csvText) {
  const src = String(csvText ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"' && field.length === 0) {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r") {
      if (src[i + 1] === "\n") i += 1;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }

  if (inQuotes) {
    throw new Error("Malformed CSV: unterminated quoted field.");
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  return rows.filter((r) => r.some((cell) => cell.trim().length > 0));
}

export function normalizeCsvRow(row, headerLength) {
  const src = Array.isArray(row) ? row : [];
  const out = [];
  for (let c = 0; c < headerLength; c++) out.push(src[c] ?? "");
  return out;
}

const PREFERRED_TEXT_COL_RE =
  /^(text|note|notes|body|message|content|customer_note|ticket|transcript|description|prompt)$/i;
const PREFERRED_ID_COL_RE = /^(id|doc_id|ticket_id|case_id|row_id)$/i;

/**
 * Auto-select the primary text column from a ragged RFC 4180 CSV header + rows.
 */
export function detectCsvTextColumn(header, dataRows) {
  const cols = Array.isArray(header) ? header : [];
  if (!cols.length) return { textCol: 0, idCol: -1 };
  const idCol = cols.findIndex((h) => PREFERRED_ID_COL_RE.test(String(h).trim()));
  const namedTextCol = cols.findIndex((h) => PREFERRED_TEXT_COL_RE.test(String(h).trim()));
  if (namedTextCol >= 0) return { textCol: namedTextCol, idCol };

  // Fallback: pick the column with the longest mean non-empty character length.
  let bestIdx = 0;
  let bestScore = -1;
  for (let c = 0; c < cols.length; c++) {
    if (c === idCol) continue;
    let totalLen = 0;
    let count = 0;
    for (const r of dataRows) {
      const val = String(r[c] ?? "").trim();
      if (val) {
        totalLen += val.length;
        count += 1;
      }
    }
    const avg = count > 0 ? totalLen / count : 0;
    if (avg > bestScore) {
      bestScore = avg;
      bestIdx = c;
    }
  }
  return { textCol: bestIdx, idCol };
}

/**
 * Parse uploaded .csv, .json, .md, or .txt content into uniform document items.
 */
export function parseUploadedDocuments(rawText, filename = "upload.txt") {
  const ext = String(filename || "").split(".").pop()?.toLowerCase() || "txt";
  const warnings = [];

  if (ext === "json") {
    let parsed;
    try {
      parsed = JSON.parse(rawText);
    } catch (err) {
      throw new Error(`Invalid JSON in "${filename}": ${err.message}`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.docs)
      ? parsed.docs
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : Array.isArray(parsed?.notes)
      ? parsed.notes
      : null;
    if (!list) {
      throw new Error(
        `JSON in "${filename}" must be an array or object with docs/documents/notes.`,
      );
    }
    const docs = [];
    list.forEach((entry, idx) => {
      if (typeof entry === "string" && entry.trim()) {
        docs.push({ id: `DOC-${idx + 1}`, title: `Item ${idx + 1}`, text: entry.trim() });
      } else if (entry && typeof entry === "object") {
        const txt = String(entry.text ?? entry.body ?? entry.content ?? entry.note ?? "").trim();
        if (txt) {
          docs.push({
            id: String(entry.id || `DOC-${idx + 1}`),
            title: String(entry.title || `Item ${idx + 1}`),
            text: txt,
          });
        }
      }
    });
    if (!docs.length) throw new Error(`No non-empty documents found in "${filename}".`);
    return { format: "json", docs, warnings };
  }

  if (ext === "csv") {
    const rows = parseCsvRows(rawText);
    if (rows.length < 2) {
      throw new Error(`CSV "${filename}" must have a header row and at least 1 data row.`);
    }
    const header = rows[0];
    const bodyRows = rows.slice(1).map((r) => normalizeCsvRow(r, header.length));
    const { textCol, idCol } = detectCsvTextColumn(header, bodyRows);
    const docs = [];
    let skippedEmpty = 0;
    bodyRows.forEach((r, idx) => {
      const txt = String(r[textCol] ?? "").trim();
      if (!txt) {
        skippedEmpty += 1;
        return;
      }
      docs.push({
        id: idCol >= 0 && r[idCol] ? String(r[idCol]).trim() : `ROW-${idx + 1}`,
        title: `${header[textCol] || "text"} · row ${idx + 1}`,
        text: txt,
      });
    });
    if (skippedEmpty > 0) warnings.push(`Skipped ${skippedEmpty} empty CSV row(s).`);
    if (!docs.length) {
      throw new Error(`No non-empty text cells found in column "${header[textCol]}".`);
    }
    return { format: "csv", textColumn: header[textCol], docs, warnings };
  }

  if (ext === "md" || ext === "markdown") {
    const sections = String(rawText ?? "")
      .split(/\n(?=#{1,3}\s+)/)
      .map((s) => s.trim())
      .filter(Boolean);
    const docs = sections.map((sec, idx) => {
      const lines = sec.split(/\r?\n/);
      const headMatch = /^#{1,3}\s+(.+)$/.exec(lines[0] || "");
      const title = headMatch ? headMatch[1].trim() : `Section ${idx + 1}`;
      const body = headMatch ? lines.slice(1).join("\n").trim() : sec;
      return { id: `SEC-${idx + 1}`, title, text: body || title };
    });
    if (!docs.length) throw new Error(`Markdown file "${filename}" is empty.`);
    return { format: "md", docs, warnings };
  }

  const lines = String(rawText ?? "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (!lines.length) throw new Error(`Text file "${filename}" is empty.`);
  return {
    format: "txt",
    docs: lines.map((text, idx) => ({
      id: `LINE-${idx + 1}`,
      title: `${filename} #${idx + 1}`,
      text,
    })),
    warnings,
  };
}

export function buildBatchAuditRows(items) {
  const rows = [];
  for (const item of items || []) {
    const reps = item?.redacted?.replacements || [];
    for (const r of reps) {
      rows.push({
        docId: item.id,
        docTitle: item.title,
        spanIndex: r.index,
        entityType: r.type,
        group: r.group,
        score: Number(r.score ?? 0).toFixed(4),
        start: r.start,
        end: r.end,
        originalText: r.original,
        replacement: r.replacement,
        mode: item.redacted.mode,
      });
    }
  }
  return rows;
}

export function formatBatchMarkdownBundle(items, metadata = {}) {
  const lines = [
    "# Nym Multilingual PII Redacted Bundle",
    "",
    `- **Upstream model:** \`${UPSTREAM_MODEL}\` (base: \`${BASE_MODEL}\`)`,
    `- **Mode:** \`${metadata.mode || "tag"}\` · **Threshold:** \`${
      Number(metadata.threshold ?? 0.5).toFixed(2)
    }\``,
    `- **Documents:** ${items.length}`,
    "",
  ];
  for (const item of items || []) {
    lines.push(`## ${item.id} — ${item.title}`);
    lines.push("");
    lines.push(item.redacted?.redactedText || item.text || "");
    lines.push("");
  }
  return lines.join("\n");
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      baseModel: BASE_MODEL,
      task: TASK,
      license: LICENSE,
      dtype: WASM_DTYPE,
      ...payload,
    },
    null,
    2,
  ) + "\n";
}
