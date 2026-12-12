import {
  handleInboundEmail,
  handleNewsletterHttpRequest,
  handleScheduledDigest,
} from "./lib/newsletter-service.mjs";

export const SITE_PREFIX = "/web-ai-showcase";
export const CANONICAL_ORIGIN = "https://webai.show";
const CANONICAL_HOST = new URL(CANONICAL_ORIGIN).hostname;

const IMAGE_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "image/png": Object.freeze([".png"]),
      "image/jpeg": Object.freeze([".jpg", ".jpeg"]),
      "image/webp": Object.freeze([".webp"]),
    }),
  }),
]);

const AUDIO_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "audio/wav": Object.freeze([".wav"]),
      "audio/mpeg": Object.freeze([".mp3"]),
      "audio/ogg": Object.freeze([".ogg"]),
      "audio/webm": Object.freeze([".webm"]),
    }),
  }),
]);

const DOCUMENT_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "text/plain": Object.freeze([".txt"]),
      "text/markdown": Object.freeze([".md", ".markdown"]),
      "application/json": Object.freeze([".json"]),
    }),
  }),
]);

const TABULAR_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "text/csv": Object.freeze([".csv"]),
      "text/tab-separated-values": Object.freeze([".tsv"]),
      "application/json": Object.freeze([".json"]),
      "text/plain": Object.freeze([".txt"]),
    }),
  }),
]);

const LOCALIZATION_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "application/json": Object.freeze([".json"]),
      "text/csv": Object.freeze([".csv"]),
      "text/vtt": Object.freeze([".vtt"]),
      "application/x-subrip": Object.freeze([".srt"]),
      "text/plain": Object.freeze([".srt", ".txt", ".md"]),
    }),
  }),
]);

const CLINICAL_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "text/plain": Object.freeze([".txt"]),
      "text/markdown": Object.freeze([".md"]),
      "application/json": Object.freeze([".json"]),
      "text/csv": Object.freeze([".csv"]),
    }),
  }),
]);

const PULSE_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "text/csv": Object.freeze([".csv"]),
      "application/json": Object.freeze([".json"]),
      "text/plain": Object.freeze([".txt"]),
      "text/markdown": Object.freeze([".md"]),
    }),
  }),
]);

const MOTION_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "image/*": Object.freeze([".png", ".jpg", ".jpeg", ".webp", ".avif", ".gif"]),
      "video/*": Object.freeze([".mp4", ".webm", ".mov", ".m4v"]),
    }),
  }),
]);

const CONTRACT_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "text/plain": Object.freeze([".txt"]),
      "text/markdown": Object.freeze([".md", ".markdown"]),
      "text/csv": Object.freeze([".csv"]),
      "application/json": Object.freeze([".json"]),
    }),
  }),
]);

const SOUND_LAB_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "audio/*": Object.freeze([".wav", ".mp3", ".ogg", ".webm", ".flac", ".m4a"]),
      "audio/wav": Object.freeze([".wav"]),
      "audio/mpeg": Object.freeze([".mp3"]),
      "audio/ogg": Object.freeze([".ogg"]),
      "audio/webm": Object.freeze([".webm"]),
      "audio/flac": Object.freeze([".flac"]),
    }),
  }),
]);

const VOICE_COPILOT_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "audio/*": Object.freeze([".wav", ".mp3", ".webm", ".ogg", ".m4a", ".flac", ".aac"]),
      "audio/wav": Object.freeze([".wav"]),
      "audio/mpeg": Object.freeze([".mp3"]),
      "audio/webm": Object.freeze([".webm"]),
      "audio/ogg": Object.freeze([".ogg"]),
    }),
  }),
]);

const TRUST_GUARD_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "message/rfc822": Object.freeze([".eml"]),
      "text/plain": Object.freeze([".txt", ".msg"]),
      "text/html": Object.freeze([".html", ".htm"]),
    }),
  }),
]);

const CLEAR_WRITE_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "text/plain": Object.freeze([".txt", ".md", ".markdown"]),
      "text/html": Object.freeze([".html", ".htm"]),
    }),
  }),
]);

const MAGIC_CANVAS_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "image/*": Object.freeze([".png", ".jpg", ".jpeg", ".webp", ".avif", ".bmp"]),
    }),
  }),
]);

const VIDEO_NARRATOR_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "video/*": Object.freeze([".mp4", ".webm", ".mov", ".m4v", ".ogv"]),
      "video/mp4": Object.freeze([".mp4", ".m4v"]),
      "video/webm": Object.freeze([".webm"]),
      "video/quicktime": Object.freeze([".mov"]),
    }),
  }),
]);

const FORM_XRAY_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "text/html": Object.freeze([".html", ".htm"]),
      "text/plain": Object.freeze([".txt"]),
      "application/json": Object.freeze([".json"]),
    }),
  }),
]);

const OMNI_DESK_FILE_HANDLERS = Object.freeze([
  Object.freeze({
    action: "/",
    accept: Object.freeze({
      "image/*": Object.freeze([".png", ".jpg", ".jpeg", ".webp", ".avif"]),
      "audio/*": Object.freeze([".wav", ".mp3", ".ogg", ".webm", ".m4a", ".flac"]),
      "text/plain": Object.freeze([".txt"]),
      "text/markdown": Object.freeze([".md", ".markdown"]),
      "application/json": Object.freeze([".json"]),
    }),
  }),
]);

// Fail-closed allowlist of Signature Showcase apps exposed as standalone installable PWAs on
// dedicated subdomains. Any *.webai.show hostname absent from this map fails closed with 404.
// Least-privilege Permissions-Policy: camera=(self) ONLY on lens.webai.show; microphone=(self)
// ONLY on voice.webai.show; geolocation=() denied everywhere.
export const SUBDOMAIN_APPS = Object.freeze({
  "lens.webai.show": Object.freeze({
    host: "lens.webai.show",
    slug: "ai-lens",
    mount: "/showcases/ai-lens",
    name: "AI Vision Lens",
    shortName: "AI Lens",
    description:
      "Drag a local AI lens across monocular depth heatmaps, COCO object radar, and document table structure.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "◎",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
  }),
  "redact.webai.show": Object.freeze({
    host: "redact.webai.show",
    slug: "privacy-redactor",
    mount: "/showcases/privacy-redactor",
    name: "Privacy Screenshot Redactor",
    shortName: "Redactor",
    description:
      "Automatically detect and black out PII on screenshots and documents 100% locally before sharing.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🛡️",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: IMAGE_FILE_HANDLERS,
  }),
  "voice.webai.show": Object.freeze({
    host: "voice.webai.show",
    slug: "voice-deck",
    mount: "/showcases/voice-deck",
    name: "Voice Memo Cassette Deck",
    shortName: "Voice Deck",
    description:
      "Offline Silero VAD, Moonshine ASR, and Kokoro TTS voice cassette deck running in isolated Web Workers.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "📼",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: AUDIO_FILE_HANDLERS,
  }),
  "docs.webai.show": Object.freeze({
    host: "docs.webai.show",
    slug: "doc-scanner",
    mount: "/showcases/doc-scanner",
    name: "Document & Table Scanner",
    shortName: "Doc Scanner",
    description:
      "Scan documents and tables into linked interactive grids, Markdown, CSV, and JSON 100% locally.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "⊞",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: IMAGE_FILE_HANDLERS,
  }),
  "rag.webai.show": Object.freeze({
    host: "rag.webai.show",
    slug: "rag-workbench",
    mount: "/showcases/rag-workbench",
    name: "Hybrid Search & Rerank Workbench",
    shortName: "RAG Workbench",
    description:
      "Explore BM25, MiniLM dense embeddings, Reciprocal Rank Fusion, and MS MARCO cross-encoder reranking locally.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "✦",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: DOCUMENT_FILE_HANDLERS,
  }),
  "cutout.webai.show": Object.freeze({
    host: "cutout.webai.show",
    slug: "cutout-studio",
    mount: "/showcases/cutout-studio",
    name: "3D Parallax Cutout Studio",
    shortName: "Cutout Studio",
    description:
      "Create 3D parallax posters, depth-guided bokeh, and die-cut PNG cutouts locally with ORMBG and Depth Anything v2.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "❖",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: IMAGE_FILE_HANDLERS,
  }),
  "studio.webai.show": Object.freeze({
    host: "studio.webai.show",
    slug: "podcast-studio",
    mount: "/showcases/podcast-studio",
    name: "Podcast & Meeting Cleaner Studio",
    shortName: "Podcast Studio",
    description:
      "Clean speech with GTCRN, trim silence with Silero VAD, diarize speakers with Pyannote, and export SRT/VTT/WAV locally.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🎙",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: AUDIO_FILE_HANDLERS,
  }),
  "melody.webai.show": Object.freeze({
    host: "melody.webai.show",
    slug: "melody-studio",
    mount: "/showcases/melody-studio",
    name: "Hum-to-MIDI & Practice Loop Studio",
    shortName: "Melody Studio",
    description:
      "Hum or play into an editable Piano Roll, Guitar TAB, Chromatic Tuner, and binary .mid export locally.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "♫",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: AUDIO_FILE_HANDLERS,
  }),
  "darkroom.webai.show": Object.freeze({
    host: "darkroom.webai.show",
    slug: "photo-darkroom",
    mount: "/showcases/photo-darkroom",
    name: "Photo Darkroom & Restoration Lab",
    shortName: "Photo Darkroom",
    description:
      "Restore dark, hazy, curled, or low-res photos locally with IAT Low-Light, MicroDehaze, UVDoc Dewarp, and Real-ESRGAN 4x.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "◐",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    fileHandlers: IMAGE_FILE_HANDLERS,
  }),
  "radio.webai.show": Object.freeze({
    host: "radio.webai.show",
    slug: "codec-radio",
    mount: "/showcases/codec-radio",
    name: "Codec Radio — 1 kbps Neural Voice Postcard",
    shortName: "Codec Radio",
    description:
      "Compress voice messages into ~600-byte ~1 kbps URL #hash postcards locally with SNAC 24kHz, Smart-Turn v3, and WeSpeaker.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "📻",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: AUDIO_FILE_HANDLERS,
  }),
  "ml.webai.show": Object.freeze({
    host: "ml.webai.show",
    slug: "instant-ml",
    mount: "/showcases/instant-ml",
    name: "Instant ML Studio — Browser Time-Series & Tabular AutoML",
    shortName: "Instant ML",
    description:
      "Paint What-If shocks onto 7-channel telemetry for instant PatchTST + Timestral-5M forecasting and zero-training Kumo Tabular risk & LOCO attribution locally.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "📈",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: TABULAR_FILE_HANDLERS,
  }),
  "3d.webai.show": Object.freeze({
    host: "3d.webai.show",
    slug: "photo-3d",
    mount: "/showcases/photo-3d",
    name: "Photo 3D Studio — Parallax, Point Cloud & Cutout Lab",
    shortName: "Photo 3D",
    description:
      "Turn any photo into an interactive 3D parallax scene, RGBD point cloud, and EdgeTAM foreground pop-out with .PLY and 16-bit depth PNG export locally.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🧊",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    fileHandlers: IMAGE_FILE_HANDLERS,
  }),
  "scribe.webai.show": Object.freeze({
    host: "scribe.webai.show",
    slug: "meeting-scribe",
    mount: "/showcases/meeting-scribe",
    name: "Meeting Scribe Studio — Local ASR, Diarizer & PII Minutes",
    shortName: "Meeting Scribe",
    description:
      "Transcribe meetings with Moonshine Base, cluster speakers with WeSpeaker ResNet34-LM voiceprints, scrub 35 PII types with Rampart, and export MD/SRT/VTT/JSON locally.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "📝",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: AUDIO_FILE_HANDLERS,
  }),
  "vault.webai.show": Object.freeze({
    host: "vault.webai.show",
    slug: "photo-vault",
    mount: "/showcases/photo-vault",
    name: "Smart Photo Vault — Local Visual Search & Duplicate Finder",
    shortName: "Photo Vault",
    description:
      "Search local photo libraries by natural language with MobileCLIP-S0, explore 2D DINOv3 visual clusters and near-duplicates, and auto-tag 365 objects with D-FINE offline.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🗂️",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    fileHandlers: IMAGE_FILE_HANDLERS,
  }),
  "translate.webai.show": Object.freeze({
    host: "translate.webai.show",
    slug: "polyglot-studio",
    mount: "/showcases/polyglot-studio",
    name: "Polyglot Localization & Subtitle Studio",
    shortName: "Polyglot Studio",
    description:
      "Localize i18n JSON, .SRT/.VTT subtitles, and CSV macros into FR/ES/IT/PT/RO with live MiniLM cross-lingual fidelity QA and lazy FR-to-EN round-trip verification offline.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🌐",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: LOCALIZATION_FILE_HANDLERS,
  }),
  "clinic.webai.show": Object.freeze({
    host: "clinic.webai.show",
    slug: "clinical-vault",
    mount: "/showcases/clinical-vault",
    name: "Clinical Vault — HIPAA Safe Harbor De-ID & Zero-PHI Chart Q&A · Web AI Showcase",
    shortName: "Clinical Vault",
    description:
      "De-identify synthetic clinical notes locally with DeID-BERT i2b2 (108.5 MB) and query the zero-PHI redacted chart with MobileBERT SQuAD2 (26.9 MB) — 100% CPU WASM, 0 bytes uploaded.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🏥",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: CLINICAL_FILE_HANDLERS,
  }),
  "pulse.webai.show": Object.freeze({
    host: "pulse.webai.show",
    slug: "brand-pulse",
    mount: "/showcases/brand-pulse",
    name: "Brand Pulse — Social vs Financial Divergence & Zero-Shot Topic Desk · Web AI Showcase",
    shortName: "Brand Pulse",
    description:
      "Compare Social Sentiment (Twitter-RoBERTa 125.9 MB) vs Financial Sentiment (DistilRoBERTa 82.8 MB) and Zero-Shot Topic Triage (DeBERTa-v3 87.3 MB) locally in CPU WebAssembly — 0 bytes uploaded.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "📊",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: PULSE_FILE_HANDLERS,
  }),
  "motion.webai.show": Object.freeze({
    host: "motion.webai.show",
    slug: "motion-lab",
    mount: "/showcases/motion-lab",
    name: "Motion Lab — Spatial Camera, Air-Pinch, Posture Coach & Blendshape Theremin · Web AI Showcase",
    shortName: "Motion Lab",
    description:
      "Real-time 60 fps spatial camera lab running MediaPipe Hand, Face, Pose, and Gesture models (~30 MB) off the main thread for hands-free Air-Pinch DOM control, ergonomic posture coaching, and blendshape Web Audio synthesis.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🖐️",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    fileHandlers: MOTION_FILE_HANDLERS,
  }),
  "contract.webai.show": Object.freeze({
    host: "contract.webai.show",
    slug: "contract-desk",
    mount: "/showcases/contract-desk",
    name: "Contract Desk — Clause Risk Auditor, Entity Map & Due-Diligence Workbench · Web AI Showcase",
    shortName: "Contract Desk",
    description:
      "Audit contract clauses locally in CPU WebAssembly by chaining DistilBERT-NER (65.8 MB), DeBERTa-v3 Zero-Shot NLI (87.3 MB), and DistilBERT SQuAD Extractive Q&A (67.0 MB) — 220 MB total, zero WebGPU required, zero bytes uploaded.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "⚖️",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: CONTRACT_FILE_HANDLERS,
  }),
  "foley.webai.show": Object.freeze({
    host: "foley.webai.show",
    slug: "sound-lab",
    mount: "/showcases/sound-lab",
    name: "Sound Lab — Acoustic Stem Separator & CLAP Event Timeline · Web AI Showcase",
    shortName: "Sound Lab",
    description:
      "Zero-upload acoustic stem separator, speech-noise profiler, and zero-shot CLAP sound-event timeline studio chaining GTCRN (1 MB), Silero VAD v5 (2 MB), and LAION CLAP (160 MB) off the main thread in CPU WebAssembly.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🎧",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: SOUND_LAB_FILE_HANDLERS,
  }),
  "guard.webai.show": Object.freeze({
    host: "guard.webai.show",
    slug: "trust-guard",
    mount: "/showcases/trust-guard",
    name: "Trust Guard — Local Security & Email Triage Firewall · Web AI Showcase",
    shortName: "Trust Guard",
    description:
      "Triage emails, headers, URLs, and homoglyph lures locally in CPU WebAssembly by chaining DistilBERT Phishing Detection (64 MB), mBERT 201-Language ID (28 MB), and MobileBERT-MNLI Social-Engineering Tactic Breakdown (25 MB) — ~117 MB total, zero bytes uploaded.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🛡️",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: TRUST_GUARD_FILE_HANDLERS,
  }),
  "write.webai.show": Object.freeze({
    host: "write.webai.show",
    slug: "clear-write",
    mount: "/showcases/clear-write",
    name: "Clear Write — Accessible Reading & Writing Studio · Web AI Showcase",
    shortName: "Clear Write",
    description:
      "Zero-egress accessible reading and writing studio in CPU WebAssembly: Xenova/grammar-synthesis-small proofing (95 MB q8), KittenTTS Nano 0.8 8-voice StyleTTS 2 read-aloud (27.6 MB int8), and optional FLAN-T5 plain-language simplification (98 MB q8) plus Focus Reader controls and progressive Built-in AI.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "✍️",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: CLEAR_WRITE_FILE_HANDLERS,
  }),
  "erase.webai.show": Object.freeze({
    host: "erase.webai.show",
    slug: "magic-canvas",
    mount: "/showcases/magic-canvas",
    name: "Magic Canvas — Generative Object Removal Studio · Web AI Showcase",
    shortName: "Magic Canvas",
    description:
      "Zero-egress Magic Eraser and generative inpainting studio running SAM 2.1 Hiera Tiny (~90 MB) and Carve/LaMa-ONNX (208 MB) locally in your browser with interactive mask refinement, undo/redo history, and split-screen before/after inspection.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🪄",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "stems.webai.show": Object.freeze({
    host: "stems.webai.show",
    slug: "stem-deck",
    mount: "/showcases/stem-deck",
    name: "Stem Deck — Stem Splitter & Karaoke Remix Deck · Web AI Showcase",
    shortName: "Stem Deck",
    description:
      "Zero-upload 4-stem music splitter, karaoke remix console, and polyphonic audio-to-MIDI studio chaining Hybrid Transformer Demucs (303 MB) and Spotify Basic Pitch (0.3 MB) in CPU WebAssembly.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🎛️",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: SOUND_LAB_FILE_HANDLERS,
  }),
  "narrator.webai.show": Object.freeze({
    host: "narrator.webai.show",
    slug: "video-narrator",
    mount: "/showcases/video-narrator",
    name: "Video Narrator — Live Video Audio-Description & Alt-Text Studio · Web AI Showcase",
    shortName: "Video Narrator",
    description:
      "Zero-upload WCAG 2.2 AA video audio-description and alt-text storyboard studio chaining Meta DINOv3 shot-cut detection (21.94 MB), ViT-GPT2 scene captioning (~250 MB), and KittenTTS Nano 0.8 narration (27.65 MB) off the main thread.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🎬",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    fileHandlers: VIDEO_NARRATOR_FILE_HANDLERS,
  }),
  "copilot.webai.show": Object.freeze({
    host: "copilot.webai.show",
    slug: "voice-copilot",
    mount: "/showcases/voice-copilot",
    name: "Voice Copilot — Hands-Free Local Voice Agent & Tool Co-Pilot · Web AI Showcase",
    shortName: "Voice Copilot",
    description:
      "Zero-upload 5-stage browser voice agent chaining Silero VAD v5 (2.24 MB), Smart-Turn v3 (8.6 MB), Moonshine Tiny ASR (28.2 MB), DeBERTa-v3 Zero-Shot Tool Router (95.9 MB), and KittenTTS Nano 0.8 (27.65 MB) with live barge-in interrupt, stateful workspace tools, and WebMCP.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🎙️",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: VOICE_COPILOT_FILE_HANDLERS,
  }),
  "stickers.webai.show": Object.freeze({
    host: "stickers.webai.show",
    slug: "sticker-forge",
    mount: "/showcases/sticker-forge",
    name: "Sticker Forge — Tactile Die-Cut Vinyl Sticker & Poster Studio · Web AI Showcase",
    shortName: "Sticker Forge",
    description:
      "Zero-egress die-cut vinyl sticker studio chaining RT-DETRv2 (~21 MB q8) object proposals and SAM ViT-Base (105.99 MB q8) point segmentation locally in your browser with Marching Squares vector contours, tactile collage board, and PNG/SVG/Print Sheet exports.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🏷️",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "sql.webai.show": Object.freeze({
    host: "sql.webai.show",
    slug: "local-sql-analyst",
    mount: "/showcases/local-sql-analyst",
    name: "Local SQL Analyst — Browser SQL & Spreadsheet Analyst · Web AI Showcase",
    shortName: "Local SQL Analyst",
    description:
      "Zero-egress 2-model browser SQL & spreadsheet workbench in CPU WebAssembly: Xenova/bge-small-en-v1.5 schema linking (34.73 MB q8, MIT) + Xenova/t5-small-awesome-text-to-sql SQL generation (80.52 MB q8, Apache-2.0) — ~115.25 MB total, pure-ESM relational SQL engine, SVG charts, OPFS persistence, and OWASP-safe exports.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🧮",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: TABULAR_FILE_HANDLERS,
  }),
  "room.webai.show": Object.freeze({
    host: "room.webai.show",
    slug: "room-studio",
    mount: "/showcases/room-studio",
    name: "Room & Scene Material Studio — Local Interior Visualizer · Web AI Showcase",
    shortName: "Room Studio",
    description:
      "Zero-egress 3-model browser room & scene material studio in CPU WebAssembly (~64.55 MB total): SegFormer-B2 ADE20K surface masking (28.94 MB q8), D-FINE Small Obj365 furniture guard boxes (11.33 MB q8), and TinyCLIP ViT-8M/16 before-vs-after ambience shift scoring (24.28 MB q8).",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🛋️",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "portrait.webai.show": Object.freeze({
    host: "portrait.webai.show",
    slug: "portrait-studio",
    mount: "/showcases/portrait-studio",
    name: "Portrait Studio — Hair-Strand Matting & ICAO Passport / Badge Lab · Web AI Showcase",
    shortName: "Portrait Studio",
    description:
      "Zero-egress CPU WebAssembly hair-strand matting and ICAO passport / ID badge lab (~32.30 MB base / ~39.57 MB with optional eDifFIQA biometric audit): YuNet 5-landmark eye leveling (0.23 MB), U-2-Netp portrait saliency trimap (4.57 MB), and ViTMatte-Small fine hair alpha matting (27.50 MB q8) with live 4x6-inch 300 DPI cut-guide print-sheet export.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🪪",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "sprites.webai.show": Object.freeze({
    host: "sprites.webai.show",
    slug: "sprite-forge",
    mount: "/showcases/sprite-forge",
    name: "Sprite Forge — Pixel-Art Cartridge Studio · Web AI Showcase",
    shortName: "Sprite Forge",
    description:
      "Zero-egress CPU WebAssembly pixel-art cartridge studio (~84.87 MB core pack): PixelSprite Canvas v2 (80.30 MB autoregressive transformer, CC BY-NC 4.0) + U-2-Netp silhouette extraction (4.57 MB, Apache-2.0) + optional MiniLM-L12-v2 custom captions (+118.31 MB q8) with Game Boy / PICO-8 / NES palette quantization, pixel touch-up, and PNG, sprite-sheet, CSS, and favicon .ICO exports.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "👾",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "redpen.webai.show": Object.freeze({
    host: "redpen.webai.show",
    slug: "redpen",
    mount: "/showcases/redpen",
    name: "Redpen Desk — AI-Slop Linter & Contextual Autocorrect Copy Desk · Web AI Showcase",
    shortName: "Redpen Desk",
    description:
      "Zero-egress CPU WebAssembly editorial newsprint copy desk (~48.1 MB total): dempfi/redpen-slop-11m (44.52 MB fp32 BERT token classifier) underlines AI-slop clichés word-by-word while paperweight/tinyfix (3.55 MB bidirectional GRU + 80k lexicon) fixes real-word contextual typos locally.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "✎",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: DOCUMENT_FILE_HANDLERS,
  }),
  "isolate.webai.show": Object.freeze({
    host: "isolate.webai.show",
    slug: "voice-lock",
    mount: "/showcases/voice-lock",
    name: "Voice Lock Booth — Target-Speaker Isolation & Barge-In Console · Web AI Showcase",
    shortName: "Voice Lock Booth",
    description:
      "Zero-upload CPU WebAssembly pocket hardware console (~54.3 MB across 3 models): enroll a 5-second target speaker voiceprint with VoxLock v2 fp16 (49.84 MB), separate conversational backchannels from floor barge-ins with Pipecat Backchannel Detector (3.87 MB fp32), and polish room tone with GTCRN (0.54 MB).",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🎙️",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: AUDIO_FILE_HANDLERS,
  }),
  "forms.webai.show": Object.freeze({
    host: "forms.webai.show",
    slug: "form-xray",
    mount: "/showcases/form-xray",
    name: "Form X-Ray — Browser Autofill Inspector & Zero-Egress PII Scrubber · Web AI Showcase",
    shortName: "Form X-Ray",
    description:
      "Zero-egress CPU WebAssembly HTML form-autofill inspector and submission payload PII scrubber: Mozilla TinyBERT 66-class Firefox autofill classifier (16.24 MB int8) paired with Nym Multilingual ModernBERT 81-label PII redactor (195.27 MB q4, 8192-token context) for semantic HTML export and shadow PII leak detection.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🩻",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: FORM_XRAY_FILE_HANDLERS,
  }),
  "sam3.webai.show": Object.freeze({
    host: "sam3.webai.show",
    slug: "motion-mask",
    mount: "/showcases/motion-mask",
    name: "Motion Mask — SAM 3 Video Tracker & BiRefNet Cutout Studio · Web AI Showcase",
    shortName: "Motion Mask",
    description:
      "Click an object on Frame 1 to segment and propagate SAM 3 Tracker masks across video and animation frames (WebGPU q4f16 ~302.3 MB / CPU WASM q4 ~378.8 MB, Transformers.js 4.3.2), refine fine edges with BiRefNet-lite 512 (~98.5 MB fp16 MIT), apply Color Pop, Privacy Blur, or Transparent Cutout, and export lossless PNG sequence ZIPs or WebM video strictly on device.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🎞️",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MOTION_FILE_HANDLERS,
  }),
  "papers.webai.show": Object.freeze({
    host: "papers.webai.show",
    slug: "paper-reader",
    mount: "/showcases/paper-reader",
    name: "Pocket Paper & Math Reader — GLM-OCR + Qwen3.5 Equation Lab · Web AI Showcase",
    shortName: "Paper Reader",
    description:
      "Zero-egress 2-pane academic paper and equation reader on WebGPU (Transformers.js 4.3.2): GLM-OCR (658.1 MB q4f16, MIT) extracts Markdown, LaTeX formulas, and tables, and Qwen3.5-0.8B (666.1 MB q4f16, Apache-2.0) explains equations step-by-step, converts math to JS/Python code, or checks SI units — with an optional 21.5 MB PP-OCRv5 Mobile CPU WASM text fallback.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "📐",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "where.webai.show": Object.freeze({
    host: "where.webai.show",
    slug: "geo-detective",
    mount: "/showcases/geo-detective",
    name: "Photo Geo-Detective — Visual Privacy & Geolocation Audit Studio · Web AI Showcase",
    shortName: "Geo-Detective",
    description:
      "Zero-egress visual privacy and neural geolocation audit studio: strip every EXIF and GPS byte client-side, run GeoCLIP ViT-L/14 (q4 + int8, ~208.1 MB CPU WASM) against 180 world coordinates on an interactive zero-network SVG world map, and optionally audit visual clues with Qwen3.5-0.8B on WebGPU.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🌐",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "dub.webai.show": Object.freeze({
    host: "dub.webai.show",
    slug: "voice-director",
    mount: "/showcases/voice-director",
    name: "Voice Director — Screenplay Cue-Sheet & Zero-Shot Voice Cloning Studio · Web AI Showcase",
    shortName: "Voice Director",
    description:
      "On-device screenplay cue-sheet and ADR voice-directing studio: instant ~13.5 MB CPU WASM draft read-through via Kitten TTS 2 Pico int8, 2.2 MB Silero VAD reference trimming, and ~561.8 MB WebGPU zero-shot voice cloning via Chatterbox Turbo (Transformers.js 4.3.2) with inline [sigh], [chuckle], [laugh], and [cough] cues plus stitched 24 kHz .wav and .srt export.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🎙️",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: VOICE_COPILOT_FILE_HANDLERS,
  }),
  "beats.webai.show": Object.freeze({
    host: "beats.webai.show",
    slug: "beat-grid",
    mount: "/showcases/beat-grid",
    name: "Beat Grid & Loop Slicer — Neural Beat Tracker, 4×4 MPC Slicer & Quantized MIDI · Web AI Showcase",
    shortName: "Beat Grid Slicer",
    description:
      "Zero-upload browser rhythm workstation (~191.2 MB across 2 models): track exact beats, bar-1 downbeats, BPM, and meter with Beat This! (190.91 MB MIT, WebGPU + CPU WASM), chop into an interactive 4×4 MPC loop pad bank, transcribe beat-quantized polyphonic MIDI with Spotify Basic Pitch (0.3 MB), and export bar-trimmed .WAV, .MID, and cue-markers .JSON.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🥁",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: AUDIO_FILE_HANDLERS,
  }),
  "forecast.webai.show": Object.freeze({
    host: "forecast.webai.show",
    slug: "forecast-lab",
    mount: "/showcases/forecast-lab",
    name: "Time-Series Forecast Lab — 3-Model Neural Forecasting Workbench · Web AI Showcase",
    shortName: "Forecast Lab",
    description:
      "Zero-egress CPU WebAssembly neural time-series forecasting workbench (~22.3 MB combined): drag points directly on the chart to inject shocks, trend shifts, or missing-value NaN dropouts and compare Mistral Timestral-5M (21-quantile fan), IBM Granite PatchTST (0.77 MB q8), and IBM Granite PatchTSMixer (0.29 MB int8) across 512 -> 96 horizons with walk-forward MAE/RMSE/sMAPE leaderboards and anomaly residual flags.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "📈",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: TABULAR_FILE_HANDLERS,
  }),
  "stitch.webai.show": Object.freeze({
    host: "stitch.webai.show",
    slug: "pano-stitch",
    mount: "/showcases/pano-stitch",
    name: "Panorama & Stitch Studio — Neural Feature Matching & Homography Workbench · Web AI Showcase",
    shortName: "Pano Stitch",
    description:
      "Zero-egress CPU WebAssembly panorama stitching workbench (~51.4 MB pack): ALIKED keypoint extraction + LightGlue neural matching (51 MB) with 8-DOF RANSAC projective homographies, side-by-side correspondence threads, optional IAT low-light exposure leveling (0.42 MB), interactive Feather/Wipe/Heatmap/Mesh seam modes, and full-res PNG/WebP + Homography JSON exports.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🏔️",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "ink.webai.show": Object.freeze({
    host: "ink.webai.show",
    slug: "ink-color",
    mount: "/showcases/ink-color",
    name: "Colorize & Manga Ink Studio · Web AI Showcase",
    shortName: "Ink & Color",
    description:
      "Zero-egress CPU WebAssembly darkroom and manga studio (~155 MB full pack: DDColor 130 MB Lab-space photo colorization + Informative Drawings 17 MB ink line-art + AnimeGANv2 Hayao 8 MB cel-paint synthesis) with live Split Wipe, archival sepia grading, procedural 45-degree screentone dot halftones, printable coloring-book line sheets, and PNG / WebP / layered JSON preset exports.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🖋️",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "outfit.webai.show": Object.freeze({
    host: "outfit.webai.show",
    slug: "wardrobe-lab",
    mount: "/showcases/wardrobe-lab",
    name: "Wardrobe & Outfit Stylist — OKLCH Garment Recoloring & FashionSigLIP Radar · Web AI Showcase",
    shortName: "Wardrobe Lab",
    description:
      "Zero-egress in-browser wardrobe stylist: segment 18 clothing zones locally with SegFormer-B0 Clothes (4.4 MB q8 CPU WASM), recolor garments in OKLCH with matte/satin finish while strictly locking skin and background, and measure live before-vs-after style tag shifts with Marqo-FashionSigLIP.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🧥",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "tone.webai.show": Object.freeze({
    host: "tone.webai.show",
    slug: "prosody-coach",
    mount: "/showcases/prosody-coach",
    name: "Subtext & Prosody Coach — What You Said vs. How You Sounded · Web AI Showcase",
    shortName: "Prosody Coach",
    description:
      "Zero-upload CPU WebAssembly speech delivery coach (~83.8 MB across 3 models): pair Pipecat Voice Reader rc6-tiny (53.38 MB fp32) vocal tone, sarcasm, arousal, laughter, and speech rate with Silero VAD v5 (2.2 MB) pause tracking and Moonshine Tiny (28.18 MB q8) English transcripts to catch Word-vs-Tone mismatches locally.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🎯",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: VOICE_COPILOT_FILE_HANDLERS,
  }),
  "plates.webai.show": Object.freeze({
    host: "plates.webai.show",
    slug: "street-blur",
    mount: "/showcases/street-blur",
    name: "Street & Dashcam Privacy Blur — RF-DETR + PP-OCRv6 + YuNet Redactor · Web AI Showcase",
    shortName: "Street Blur",
    description:
      "Automatic 100% client-side street and dashcam privacy redactor chaining RF-DETR Nano (25 MB WebGPU q4 / 28.8 MB CPU WASM int8, Transformers.js 4.3.2), PP-OCRv6 Small Det+Rec (31.2 MB CPU WASM, ORT 1.21.0), and OpenCV YuNet (0.23 MB CPU WASM) to mosaic, blur, or redact license plates, house numbers, street signs, vehicles, and bystander faces with manual brush touch-up, zero-EXIF PNG/WebP export, and OWASP-safe audit manifests.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🚘",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "readalong.webai.show": Object.freeze({
    host: "readalong.webai.show",
    slug: "read-along",
    mount: "/showcases/read-along",
    name: "Read-Along & Karaoke TTS Studio · Web AI Showcase",
    shortName: "Read-Along Studio",
    description:
      "On-device read-along and karaoke speech studio: stream 24 kHz neural audio locally with Phonon-31M (Transformers.js 4.3.2, 35.0 MB WebGPU q4f16 / 64.4 MB CPU WASM int8) or Kokoro-82M Timestamped (92.9 MB CPU WASM q8 with native phoneme durations), sweep words live via CSS.highlights, click any word to seek, toggle Reading Ruler or Dyslexia Spacing, and export .wav, karaoke .vtt, and timestamp .json.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "📖",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: DOCUMENT_FILE_HANDLERS,
  }),
  "imagine.webai.show": Object.freeze({
    host: "imagine.webai.show",
    slug: "imagine-studio",
    mount: "/showcases/imagine-studio",
    name: "Imagine Studio — Emoji & Compact Text-to-Image Studio · Web AI Showcase",
    shortName: "Imagine Studio",
    description:
      "Zero-egress on-device emoji, Slack-moji, and compact text-to-image studio combining Tessera-small ONNX (117.13 MB int8, CC BY-NC 4.0), MiniT2I-B-16-MF Compact (313.95 MB int8, MIT), and U-2-Netp (4.57 MB fp32, Apache-2.0) transparent die-cut sticker cutout with PNG, WebP, vectorized SVG, .ICO favicon, 4-up contact sheet, and reproducible JSON recipe exports.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🎨",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "upscale.webai.show": Object.freeze({
    host: "upscale.webai.show",
    slug: "upscale-lab",
    mount: "/showcases/upscale-lab",
    name: "4× Upscale, Deblur & Rescue Darkroom · Web AI Showcase",
    shortName: "4× Upscale Lab",
    description:
      "Zero-egress CPU WebAssembly 4× super-resolution, motion-deblur, and sensor-denoise darkroom: Xenova/4x_APISR_GRL_GAN_generator-onnx (6.5 MB fp32, GPL-3.0) paired with Real-ESRGAN x4plus (67 MB), NAFNet motion deblurring (92 MB), and SCUNet blind denoising (75 MB) featuring a 4× magnifying split-wipe loupe, degradation simulator, live sharpness/PSNR/SSIM metrics, and lossless PNG, WebP, and JSON benchmark exports.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🔍",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "coach.webai.show": Object.freeze({
    host: "coach.webai.show",
    slug: "sports-coach",
    mount: "/showcases/sports-coach",
    name: "Sports Form Coach — Multi-Athlete Pose & Optical Flow Analyzer · Web AI Showcase",
    shortName: "Sports Coach",
    description:
      "Track multiple athletes simultaneously in CPU WebAssembly with Xenova/RTMO-s (19.9 MB fp16 precision) and MoveNet MultiPose Lightning (19.0 MB fp32, 30 fps live camera), overlay live knee/hip/elbow joint protractors and L/R symmetry diffs, compute dense RAFT Optical Flow velocity vectors (64.0 MB), and export annotated PNGs plus OWASP-safe CSV/JSON reports strictly on device.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🏃",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    fileHandlers: MOTION_FILE_HANDLERS,
  }),
  "captions.webai.show": Object.freeze({
    host: "captions.webai.show",
    slug: "live-captions",
    mount: "/showcases/live-captions",
    name: "Live Diarizer & 88-Language Punctuator · Web AI Showcase",
    shortName: "Live Captions",
    description:
      "Zero-upload multi-speaker diarization, fast speech recognition, and 88-language neural punctuation & truecasing in CPU WebAssembly: Nemotron-3-Diarization (83.1 MB q4), Moonshine Tiny ASR (28.2 MB q8), and Horizon-Labs ModernBERT Punctuator (302.9 MB q8) with synced speaker timelines, side-by-side diffs, talk-time analytics, and .SRT/.VTT/.MD/.JSON export.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "💬",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: VOICE_COPILOT_FILE_HANDLERS,
  }),
  "arena.webai.show": Object.freeze({
    host: "arena.webai.show",
    slug: "arch-arena",
    mount: "/showcases/arch-arena",
    name: "Pocket Architecture Arena — Mamba-2, 1-Bit & Compact Transformers · Web AI Showcase",
    shortName: "Arch Arena",
    description:
      "Zero-egress 3-pane streaming LLM architecture arena comparing IBM Granite 4.0-H 350M (Hybrid Mamba-2 SSM, 264.8 MB q4 WebGPU), PrismML Bonsai 1.7B (1-Bit q1 Qwen3, 300.2 MB WebGPU), PleIAs Baguettotron 321M (80-Layer Deep Llama, WebGPU + CPU WASM), and Alibaba MNN-Pocket 0.3B (Compact Qwen3, 368.5 MB int8 CPU WASM) side-by-side in isolated Web Workers.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "⚡",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: DOCUMENT_FILE_HANDLERS,
  }),
  "arcade.webai.show": Object.freeze({
    host: "arcade.webai.show",
    slug: "rl-arcade",
    mount: "/showcases/rl-arcade",
    name: "Neural RL Policy Sandbox — Decision Transformer Hopper · Web AI Showcase",
    shortName: "RL Arcade",
    description:
      "Zero-egress CPU WebAssembly Reinforcement Learning sandbox (4.6 MB): run onnx-community/decision-transformer-gym-hopper-expert live over a 6-DOF planar Hopper physics engine with Return-to-Go conditioning, wind/gravity/friction perturbations, 1-click impulse push, High-RTG vs Low-RTG comparison, K=20 sequence-window heatmap, and OWASP-safe CSV, SVG, and JSON telemetry exports.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🕹️",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: DOCUMENT_FILE_HANDLERS,
  }),
  "omni.webai.show": Object.freeze({
    host: "omni.webai.show",
    slug: "omni-desk",
    mount: "/showcases/omni-desk",
    name: "Multimodal Omni Desk — Gemma 4 E2B Local Text, Vision & Audio Assistant · Web AI Showcase",
    shortName: "Omni Desk",
    description:
      "100% client-side unified multimodal assistant running Gemma 4 E2B Instruct QAT Mobile ONNX (~2,603.9 MB, Apache-2.0, Transformers.js 4.3.2 on WebGPU) combining live token-streaming chat, interactive Canvas sketch VQA, direct audio and microphone understanding, collapsible <|channel>thought reasoning traces, modality token telemetry, and OWASP-safe Markdown/JSON export.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "✦",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: OMNI_DESK_FILE_HANDLERS,
  }),
  "speechllm.webai.show": Object.freeze({
    host: "speechllm.webai.show",
    slug: "speech-llm",
    mount: "/showcases/speech-llm",
    name: "Speech-to-Text Conversational LLM — Direct Audio-to-LLM Workbench · Web AI Showcase",
    shortName: "Speech LLM",
    description:
      "Zero-upload voice-native conversational LLM powered by Ultravox v0.5 Llama-3.2-1B ONNX (~1,382.7 MB on Transformers.js 4.3.2 WebGPU + threaded WASM audio encoder, MIT): feed raw 16 kHz audio straight into Llama-3.2-1B without a separate Whisper or Moonshine ASR front-end for direct Q&A, prosody reads, structured JSON action items, and acoustic-vs-intent checks — plus optional 2.2 MB CPU Silero VAD.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🎙️",
    permissionsPolicy: "camera=(), microphone=(self), geolocation=()",
    fileHandlers: AUDIO_FILE_HANDLERS,
  }),
  "scripts.webai.show": Object.freeze({
    host: "scripts.webai.show",
    slug: "global-ocr",
    mount: "/showcases/global-ocr",
    name: "Global Script & Multi-Orientation OCR Workbench — PP-LCNet + LightOnOCR-2-1B · Web AI Showcase",
    shortName: "Global Script OCR",
    description:
      "Zero-egress 100% Apache-2.0 multi-script and multi-orientation document OCR workbench: PP-LCNet (6.8 MB CPU WASM) classifies 0/90/180/270-degree page rotation and auto-deskews scans before LightOnOCR-2-1B (713.2 MB mixed q4/q4f16 WebGPU, Transformers.js 4.3.2) extracts Latin, CJK, Arabic RTL, Cyrillic, Devanagari, semantic tables, and math — with a 21.5 MB PP-OCRv5 Mobile CPU WASM fallback.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🌐",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "firewall.webai.show": Object.freeze({
    host: "firewall.webai.show",
    slug: "ai-firewall",
    mount: "/showcases/ai-firewall",
    name: "Local AI Safety & Privacy Firewall — Pre-Inference Security Gateway · Web AI Showcase",
    shortName: "AI Firewall",
    description:
      "Zero-egress client-side pre-inference AI security firewall chaining Horizon Prompt Injection Guard Small (302.8 MB ModernBERT q8), ZLM v1 Moderation Edge (186.9 MB DeBERTa v6 13-category isotonic calibration), and BERT-Small 49-Label PII (28.75 MB) + secret prefix guard with Allow/Sanitize/Block policy gates, scrubbed safe payload preview, and OWASP-safe audit exports.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🛡",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: DOCUMENT_FILE_HANDLERS,
  }),
  "code.webai.show": Object.freeze({
    host: "code.webai.show",
    slug: "code-architect",
    mount: "/showcases/code-architect",
    name: "Local Code Architect & Secret Scanner — Semantic Search, Redaction & PR Review · Web AI Showcase",
    shortName: "Code Architect",
    description:
      "Zero-egress client-side code architect chaining Jina Code Embeddings (162 MB q8), BERT-Small 49-Label PII (28.75 MB q8) + deterministic secret guard, and Alibaba MNN-Pocket 0.3B (368.5 MB int8 CPU WASM) for semantic symbol search, scrubbed safe patches, and streamed local PR reviews.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "⌘",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: DOCUMENT_FILE_HANDLERS,
  }),
  "agent.webai.show": Object.freeze({
    host: "agent.webai.show",
    slug: "browser-agent",
    mount: "/showcases/browser-agent",
    name: "Tool-Calling Agent & Prompt-Injection Sandbox — Dual-Gate Local AI Agent · Web AI Showcase",
    shortName: "Agent Sandbox",
    description:
      "Zero-egress client-side tool-calling AI agent pairing Horizon Prompt Injection Guard Small (302.8 MB ModernBERT q8) at both prompt ingress and tool-output gates with Qwen3.5-0.8B (666.1 MB q4f16 WebGPU) and MNN-Pocket-0.3B (368.5 MB int8 CPU WASM fallback) over deterministic in-memory browser tools.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "🛡",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: DOCUMENT_FILE_HANDLERS,
  }),
  "charts.webai.show": Object.freeze({
    host: "charts.webai.show",
    slug: "chart-digitizer",
    mount: "/showcases/chart-digitizer",
    name: "Chart-to-CSV & Live SVG Re-Plotter — PP-OCRv5 + Qwen3.5-0.8B · Web AI Showcase",
    shortName: "Chart Digitizer",
    description:
      "Zero-egress Apache-2.0 visual chart digitizer and live vector SVG re-plotter: Stage 1 PP-OCRv5 Mobile (21.5 MB CPU WASM) + deterministic bar, grouped-bar, line, and donut pixel geometry prober runs on every browser, fused with Stage 2 Qwen3.5-0.8B (666.1 MB q4f16 WebGPU, local Transformers.js 4.3.2) into an editable table, 4-mode live SVG chart, and OWASP formula-safe CSV/SVG/JSON exports.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "📊",
    permissionsPolicy: "camera=(), microphone=(), geolocation=()",
    fileHandlers: MAGIC_CANVAS_FILE_HANDLERS,
  }),
  "ink-notes.webai.show": Object.freeze({
    host: "ink-notes.webai.show",
    slug: "ink-notes",
    mount: "/showcases/ink-notes",
    name: "Ink Notes — Curled-Page Dewarp & Handwritten Notebook Digitizer · Web AI Showcase",
    shortName: "Ink Notes",
    description:
      "Zero-egress CPU WebAssembly handwritten notebook digitizer (~97.0 MB core pack, +3.55 MB optional TinyFix): flatten curled pages with UVDoc, edit DBNet line boxes, transcribe with TrOCR, proof with TinyFix via CSS.highlights, persist in OPFS, and export .md/.txt/.png/.webp/.json.",
    themeColor: "#3f35e8",
    backgroundColor: "#f9f8f4",
    iconGlyph: "✒️",
    permissionsPolicy: "camera=(self), microphone=(), geolocation=()",
    fileHandlers: IMAGE_FILE_HANDLERS,
  }),
});

const BLOCKED_SUBDOMAIN_SEGMENTS = new Set([
  "admin",
  "api",
  "internal-admin",
  "migrations",
  "scripts",
  "test",
  "test-browser",
  "inventory",
  "node_modules",
  "worker.mjs",
  "wrangler.jsonc",
  "package.json",
  "package-lock.json",
  "deno.json",
  "deno.lock",
  "claude.md",
  "agents.md",
]);

const NAVIGATION_LINK_RELS = new Set([
  "canonical",
  "alternate",
  "prev",
  "next",
  "up",
  "home",
  "help",
  "author",
  "license",
]);

export const PUBLIC_ROOT_FILES = new Set([
  "download-routes.json",
  "favicon.ico",
  "home-core.mjs",
  "home.js",
  "index.html",
  "llms.txt",
  "models-built.json",
  "models.json",
  "newsletter-feed.json",
  "sitemap.xml",
  "sw.js",
]);

export const PUBLIC_DIRECTORIES = new Set([
  "architecture",
  "builtin-ai",
  "compare",
  "explore",
  "image-credits",
  "image-provenance",
  "lib",
  "media",
  "models",
  "newsletter",
  "public",
  "reports",
  "search",
  "showcases",
  "storage",
  "workflows",
]);

export const ISOLATION_HEADERS = Object.freeze({
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin",
  "Origin-Agent-Cluster": "?1",
  "Referrer-Policy": "strict-origin-when-cross-origin",
  "X-Content-Type-Options": "nosniff",
});

export const CACHE_CONTROL = "public, max-age=0, must-revalidate";
export const STATIC_ASSET_CACHE_CONTROL =
  "public, max-age=86400, stale-while-revalidate=604800";

export const STATIC_CACHE_PATHS = Object.freeze([
  "/media/*",
  "/search/index/vectors.i8.bin",
  "/*.png",
  "/*.jpg",
  "/*.jpeg",
  "/*.webp",
  "/*.avif",
  "/*.svg",
  "/*.wav",
  "/*.mp3",
  "/*.ogg",
  "/*.flac",
  "/*.webm",
]);

export const LEGACY_DEPLOY_HOSTS = new Set([
  "web-ai-showcase.paulkinlan-ea.deno.net",
  "web-ai-showcase-isolated.paulkinlan-ea.deno.net",
]);

const ASSET_REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308]);

export function isolated(response) {
  const headers = new Headers(response.headers);
  headers.delete("set-cookie");
  for (const [name, value] of Object.entries(ISOLATION_HEADERS)) headers.set(name, value);
  headers.set("Cache-Control", CACHE_CONTROL);
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

export function formatHeadersFile() {
  const blocks = [];
  const rootLines = ["/*"];
  for (const [name, value] of Object.entries(ISOLATION_HEADERS)) {
    rootLines.push(`  ${name}: ${value}`);
  }
  rootLines.push(`  Cache-Control: ${CACHE_CONTROL}`);
  blocks.push(rootLines.join("\n"));

  // Longer edge/browser caching for media, search vector binary, and static image/audio assets.
  // Detach only Cache-Control so all 6 ISOLATION_HEADERS from /* remain intact on every response.
  for (const pattern of STATIC_CACHE_PATHS) {
    blocks.push(
      [
        pattern,
        "  ! Cache-Control",
        `  Cache-Control: ${STATIC_ASSET_CACHE_CONTROL}`,
      ].join("\n"),
    );
  }

  return `${blocks.join("\n\n")}\n`;
}

export function publicPath(pathname) {
  const relative = pathname.replace(/^\/+|\/+$/g, "");
  if (!relative) return true;
  const segments = relative.split("/");
  if (segments.some((segment) => !segment || segment.startsWith("."))) return false;
  return segments.length === 1
    ? PUBLIC_ROOT_FILES.has(segments[0]) || PUBLIC_DIRECTORIES.has(segments[0])
    : PUBLIC_DIRECTORIES.has(segments[0]);
}

export function stripLegacyPrefix(pathname) {
  if (pathname === SITE_PREFIX || pathname === `${SITE_PREFIX}/`) return "/";
  if (pathname.startsWith(`${SITE_PREFIX}/`)) return pathname.slice(SITE_PREFIX.length);
  return null;
}

// Every URL emitted by the Worker or build step — a redirect Location, a Link: rel="canonical"
// header, or an injected <link rel="canonical">/og:url — MUST resolve onto CANONICAL_ORIGIN.
// WHATWG URL resolution treats a leading "//" (or "\", a path separator for special schemes) as a
// network-path reference, so new URL("//evil.com", CANONICAL_ORIGIN) resolves to https://evil.com/,
// and new URL("//", CANONICAL_ORIGIN) has an empty host and throws. Validate the RESOLVED target's
// origin — never the raw input string — and refuse anything off-origin or unparseable.
export function canonicalTarget(pathname) {
  let target;
  try {
    target = new URL(pathname, CANONICAL_ORIGIN);
  } catch {
    return null;
  }
  return target.origin === CANONICAL_ORIGIN ? target : null;
}

export function canonicalRedirectTarget(pathname, search = "") {
  const target = canonicalTarget(pathname);
  if (!target) return null;
  target.search = search;
  return target;
}

export function isLegacyDeployHost(hostname) {
  return LEGACY_DEPLOY_HOSTS.has(hostname);
}

export function isRewritableContentType(contentType) {
  return /(?:text\/(?:html|css|javascript)|application\/(?:javascript|json|manifest\+json)|image\/svg\+xml)/i
    .test(contentType);
}

export function rewriteApplicationUrls(source) {
  let text = source;
  for (
    const base of [
      "https://paulkinlan.github.io/web-ai-showcase/",
      "https://web-ai-showcase.paulkinlan-ea.deno.net/web-ai-showcase/",
      "https://web-ai-showcase-isolated.paulkinlan-ea.deno.net/web-ai-showcase/",
    ]
  ) {
    text = text.replaceAll(base, `${CANONICAL_ORIGIN}/`);
  }
  // Rewrite quoted/root-relative application URLs without corrupting repository URLs such as
  // https://github.com/PaulKinlan/web-ai-showcase/… .
  return text.replace(/(["'`(=])\/web-ai-showcase\//g, "$1/");
}

export function htmlWithCanonical(source, canonical) {
  const href = canonical.href.replaceAll("&", "&amp;").replaceAll('"', "&quot;");
  const withoutOld = source
    .replace(/<link\s+[^>]*rel=["']canonical["'][^>]*>\s*/gi, "")
    .replace(/<meta\s+[^>]*(?:property|name)=["']og:url["'][^>]*>\s*/gi, "");
  const metadata =
    `<link rel="canonical" href="${href}" />\n    <meta property="og:url" content="${href}" />\n    `;
  return withoutOld.replace(/<head(\s[^>]*)?>/i, (head) => `${head}\n    ${metadata}`);
}

function normalizeHostname(hostname) {
  return String(hostname || "").trim().toLowerCase().replace(/\.$/, "");
}

export function resolveSubdomainApp(hostname) {
  const host = normalizeHostname(hostname);
  if (!host || !Object.prototype.hasOwnProperty.call(SUBDOMAIN_APPS, host)) {
    return null;
  }
  return SUBDOMAIN_APPS[host];
}

export function isUnknownSubdomainHost(hostname) {
  const host = normalizeHostname(hostname);
  return host.endsWith(`.${CANONICAL_HOST}`) && !resolveSubdomainApp(host);
}

function buildSvgIconDataUri(glyph) {
  const safeGlyph = String(glyph || "◎")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">` +
    `<rect width="128" height="128" rx="28" fill="#3f35e8"/>` +
    `<text x="64" y="84" text-anchor="middle" font-size="64" fill="#f9f8f4">${safeGlyph}</text>` +
    `</svg>`;
  return `data:image/svg+xml,${encodeURIComponent(svg)}`;
}

export function buildAppManifest(app) {
  const manifest = {
    id: "/",
    name: app.name,
    short_name: app.shortName,
    description: app.description,
    start_url: "/",
    scope: "/",
    display: "standalone",
    theme_color: app.themeColor,
    background_color: app.backgroundColor,
    icons: [
      {
        src: buildSvgIconDataUri(app.iconGlyph),
        sizes: "any",
        type: "image/svg+xml",
        purpose: "any",
      },
      {
        src: "/favicon.ico",
        sizes: "48x48",
        type: "image/x-icon",
      },
    ],
  };
  if (Array.isArray(app.fileHandlers) && app.fileHandlers.length > 0) {
    manifest.file_handlers = app.fileHandlers.map((handler) => ({
      action: handler.action,
      accept: Object.fromEntries(
        Object.entries(handler.accept).map(([mime, exts]) => [mime, [...exts]]),
      ),
    }));
  }
  return manifest;
}

export function resolveSubdomainAssetPath(pathname, app) {
  if (!pathname || !pathname.startsWith("/")) return null;
  if (pathname.startsWith("//") || pathname.includes("\\")) return null;

  // Fetch `${app.mount}/` (directory trailing slash, NOT `${app.mount}/index.html`):
  // under wrangler.jsonc `html_handling: "auto-trailing-slash"`, requesting `.../index.html`
  // from ASSETS produces a 307 redirect to `${app.mount}/` and bypasses HTML rewriting.
  if (pathname === "/" || pathname === "/index.html") {
    return { pathname: `${app.mount}/`, isEntryHtml: true, isSharedAsset: false };
  }

  const trailingSlash = pathname.endsWith("/");
  const relative = pathname.replace(/^\/+|\/+$/g, "");
  if (!relative) {
    return { pathname: `${app.mount}/`, isEntryHtml: true, isSharedAsset: false };
  }

  const segments = relative.split("/");
  for (const segment of segments) {
    if (!segment || segment.startsWith(".")) return null;
    let decoded;
    try {
      decoded = decodeURIComponent(segment);
    } catch {
      return null;
    }
    if (
      !decoded ||
      decoded.startsWith(".") ||
      decoded.includes("/") ||
      decoded.includes("\\") ||
      decoded.includes("\0")
    ) {
      return null;
    }
  }

  const first = segments[0];
  // Shared root files (/sw.js, /favicon.ico, /models.json, …) and shared public directories
  // (/lib/*, /public/*, /models/*, /media/*, /showcases/*, …) pass straight through to ASSETS.
  if ((segments.length === 1 && PUBLIC_ROOT_FILES.has(first)) || PUBLIC_DIRECTORIES.has(first)) {
    return { pathname, isEntryHtml: false, isSharedAsset: true };
  }

  if (BLOCKED_SUBDOMAIN_SEGMENTS.has(first.toLowerCase())) {
    return null;
  }

  const suffix = trailingSlash ? "/" : "";
  return {
    pathname: `${app.mount}/${segments.join("/")}${suffix}`,
    isEntryHtml: false,
    isSharedAsset: false,
  };
}

function isNavigationLinkRel(relAttr) {
  if (!relAttr) return false;
  return relAttr
    .toLowerCase()
    .split(/\s+/)
    .some((token) => NAVIGATION_LINK_RELS.has(token));
}

export function rewriteSubdomainUrl(tagName, attrName, rawValue, app, relAttr = "") {
  if (typeof rawValue !== "string") return rawValue;
  const trimmed = rawValue.trim();
  if (!trimmed || trimmed.startsWith("#")) return rawValue;
  if (trimmed.startsWith("//") || /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed)) {
    return rawValue;
  }

  let resolved;
  try {
    resolved = new URL(trimmed, `${CANONICAL_ORIGIN}${app.mount}/`);
  } catch {
    return rawValue;
  }
  if (resolved.origin !== CANONICAL_ORIGIN) return rawValue;

  const tag = String(tagName || "").toLowerCase();
  const attr = String(attrName || "").toLowerCase();
  const mountPrefix = `${app.mount}/`;
  const insideMount = resolved.pathname === app.mount || resolved.pathname.startsWith(mountPrefix);

  // Navigation links (<a href> and document-relation <link rel="canonical|alternate|..." href>)
  // pointing outside this app rewrite to absolute https://webai.show/... URLs so backlinks
  // cleanly return to the main catalogue instead of looping inside the standalone subdomain.
  // Require attr === "href" so subresource attributes such as [data-src] on <a> stay same-origin.
  const isNavigation =
    attr === "href" && (tag === "a" || (tag === "link" && isNavigationLinkRel(relAttr)));
  if (isNavigation) {
    if (insideMount) {
      if (trimmed.startsWith("/")) return rawValue;
      const localPath = resolved.pathname.slice(app.mount.length) || "/";
      return `${localPath}${resolved.search}${resolved.hash}`;
    }
    return resolved.href;
  }

  // Subresources (<link rel="stylesheet|preload|icon">, <script src>, <img src>, <source src>,
  // [data-src]) stay same-origin root-relative because webai.show sends CORP: same-origin and
  // subdomains enforce COEP: require-corp (+ CORS for ES modules). Parent-traversing paths
  // (../../public/styles.css, ../thumbs/...) normalize to /public/styles.css, /showcases/thumbs/...
  // (served from ASSETS at $0 CPU), while app-local ./foo or bare foo.js normalize to /foo.js.
  if (insideMount) {
    if (trimmed.startsWith("/")) return rawValue;
    const localPath = resolved.pathname.slice(app.mount.length) || "/";
    return `${localPath}${resolved.search}${resolved.hash}`;
  }
  return `${resolved.pathname}${resolved.search}${resolved.hash}`;
}

function findHtmlTagEnd(html, start) {
  let quote = "";
  for (let i = start; i < html.length; i++) {
    const ch = html[i];
    if (quote) {
      if (ch === quote) quote = "";
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === ">") {
      return i;
    }
  }
  return -1;
}

function parseHtmlAttributes(attrText) {
  const attrs = [];
  let i = 0;
  const len = attrText.length;
  while (i < len) {
    while (i < len && /\s/.test(attrText[i])) i++;
    if (i >= len) break;
    const nameStart = i;
    while (i < len && !/[\s=/>]/.test(attrText[i])) i++;
    if (i === nameStart) {
      i++;
      continue;
    }
    const rawName = attrText.slice(nameStart, i);
    const name = rawName.toLowerCase();
    let j = i;
    while (j < len && /\s/.test(attrText[j])) j++;
    if (j >= len || attrText[j] !== "=") {
      attrs.push({
        name,
        rawName,
        hasValue: false,
        quote: "",
        value: "",
        valueStart: i,
        valueEnd: i,
      });
      i = j;
      continue;
    }
    j++;
    while (j < len && /\s/.test(attrText[j])) j++;
    let quote = "";
    let valueStart = j;
    let valueEnd = j;
    if (j < len && (attrText[j] === '"' || attrText[j] === "'")) {
      quote = attrText[j];
      valueStart = j + 1;
      j++;
      while (j < len && attrText[j] !== quote) j++;
      valueEnd = j;
      if (j < len) j++;
    } else {
      valueStart = j;
      while (j < len && !/[\s>]/.test(attrText[j])) j++;
      valueEnd = j;
    }
    attrs.push({
      name,
      rawName,
      hasValue: true,
      quote,
      value: attrText.slice(valueStart, valueEnd),
      valueStart,
      valueEnd,
    });
    i = j;
  }
  return attrs;
}

function decodeHtmlAttr(value) {
  return value
    .replaceAll("&quot;", '"')
    .replaceAll("&#39;", "'")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&amp;", "&");
}

function encodeHtmlAttr(value, quote) {
  const escaped = value.replaceAll("&", "&amp;");
  if (quote === "'") return escaped.replaceAll("'", "&#39;");
  return escaped.replaceAll('"', "&quot;");
}

function findRawTextCloseEnd(html, start, tagName) {
  const closePattern = new RegExp(`</${tagName}\\s*>`, "gi");
  closePattern.lastIndex = start;
  const match = closePattern.exec(html);
  return match ? match.index + match[0].length : html.length;
}

// Pure-JS quote-aware HTML rewriter fallback (used in Node unit tests where Cloudflare's
// native HTMLRewriter is unavailable). Mirrors createSubdomainHtmlRewriter() semantics without
// corrupting inline <script>/<style> bodies or quoted ">" inside data:image/svg+xml icons.
export function rewriteSubdomainHtml(html, app) {
  let out = "";
  let i = 0;
  let manifestInjected = false;
  const len = html.length;

  while (i < len) {
    const lt = html.indexOf("<", i);
    if (lt === -1) {
      out += html.slice(i);
      break;
    }
    if (lt > i) {
      out += html.slice(i, lt);
      i = lt;
    }

    if (html.startsWith("<!--", i)) {
      const endComment = html.indexOf("-->", i + 4);
      const next = endComment === -1 ? len : endComment + 3;
      out += html.slice(i, next);
      i = next;
      continue;
    }

    if (html.startsWith("<!", i) || html.startsWith("<?", i)) {
      const gt = html.indexOf(">", i + 2);
      const next = gt === -1 ? len : gt + 1;
      out += html.slice(i, next);
      i = next;
      continue;
    }

    const gt = findHtmlTagEnd(html, i + 1);
    if (gt === -1) {
      out += html.slice(i);
      break;
    }

    const rawTag = html.slice(i, gt + 1);

    if (rawTag.startsWith("</")) {
      const closeNameMatch = /^<\/([a-zA-Z][a-zA-Z0-9-]*)/.exec(rawTag);
      if (closeNameMatch && closeNameMatch[1].toLowerCase() === "head" && !manifestInjected) {
        out += '\n    <link rel="manifest" href="/manifest.webmanifest" />\n  ';
        manifestInjected = true;
      }
      out += rawTag;
      i = gt + 1;
      continue;
    }

    const openMatch = /^<([a-zA-Z][a-zA-Z0-9-]*)([\s\S]*?)(\/?)>$/.exec(rawTag);
    if (!openMatch) {
      out += rawTag;
      i = gt + 1;
      continue;
    }

    const rawTagName = openMatch[1];
    const tagName = rawTagName.toLowerCase();
    const attrText = openMatch[2];
    const selfClose = openMatch[3];
    const needsInspection =
      tagName === "html" ||
      tagName === "a" ||
      tagName === "link" ||
      tagName === "script" ||
      tagName === "img" ||
      tagName === "source" ||
      /\bdata-src\s*=/i.test(attrText);

    let emittedTag = rawTag;
    if (needsInspection) {
      const attrs = parseHtmlAttributes(attrText);
      const relEntry = tagName === "link" ? attrs.find((a) => a.name === "rel") : null;
      const relValue = relEntry && relEntry.hasValue ? decodeHtmlAttr(relEntry.value) : "";

      if (tagName === "link" && /\bmanifest\b/i.test(relValue)) {
        emittedTag = "";
      } else {
        const edits = [];
        for (const attr of attrs) {
          if (!attr.hasValue) continue;
          const shouldRewrite =
            (tagName === "a" && attr.name === "href") ||
            (tagName === "link" && attr.name === "href") ||
            ((tagName === "script" || tagName === "img" || tagName === "source") &&
              attr.name === "src") ||
            attr.name === "data-src";
          if (shouldRewrite) {
            const decoded = decodeHtmlAttr(attr.value);
            const next = rewriteSubdomainUrl(tagName, attr.name, decoded, app, relValue);
            if (next !== decoded) {
              edits.push({
                start: attr.valueStart,
                end: attr.valueEnd,
                replacement: attr.quote
                  ? encodeHtmlAttr(next, attr.quote)
                  : `"${encodeHtmlAttr(next, '"')}"`,
              });
            }
          } else if (tagName === "html" && attr.name === "data-host-mode") {
            if (attr.value !== "standalone") {
              edits.push({
                start: attr.valueStart,
                end: attr.valueEnd,
                replacement: attr.quote ? "standalone" : '"standalone"',
              });
            }
          }
        }

        let nextAttrText = attrText;
        if (edits.length > 0) {
          edits.sort((a, b) => b.start - a.start);
          for (const edit of edits) {
            nextAttrText =
              nextAttrText.slice(0, edit.start) +
              edit.replacement +
              nextAttrText.slice(edit.end);
          }
        }
        if (tagName === "html" && !attrs.some((a) => a.name === "data-host-mode")) {
          nextAttrText = `${nextAttrText} data-host-mode="standalone"`;
        }
        if (nextAttrText !== attrText) {
          emittedTag = `<${rawTagName}${nextAttrText}${selfClose}>`;
        }
      }
    }

    out += emittedTag;
    i = gt + 1;

    if ((tagName === "script" || tagName === "style") && !selfClose) {
      const rawEnd = findRawTextCloseEnd(html, i, tagName);
      out += html.slice(i, rawEnd);
      i = rawEnd;
    }
  }

  return out;
}

function createSubdomainHtmlRewriter(app, RewriterCtor) {
  const rewriteAttr = (tag, attr) => ({
    element(el) {
      const value = el.getAttribute(attr);
      if (value == null) return;
      const next = rewriteSubdomainUrl(tag, attr, value, app);
      if (next !== value) el.setAttribute(attr, next);
    },
  });

  return new RewriterCtor()
    .on("html", {
      element(el) {
        el.setAttribute("data-host-mode", "standalone");
      },
    })
    .on("head", {
      element(el) {
        el.append('\n    <link rel="manifest" href="/manifest.webmanifest" />\n  ', {
          html: true,
        });
      },
    })
    .on("a[href]", rewriteAttr("a", "href"))
    .on("link", {
      element(el) {
        const rel = el.getAttribute("rel") || "";
        if (/\bmanifest\b/i.test(rel)) {
          el.remove();
          return;
        }
        const value = el.getAttribute("href");
        if (value == null) return;
        const next = rewriteSubdomainUrl("link", "href", value, app, rel);
        if (next !== value) el.setAttribute("href", next);
      },
    })
    .on("script[src]", rewriteAttr("script", "src"))
    .on("img[src]", rewriteAttr("img", "src"))
    .on("source[src]", rewriteAttr("source", "src"))
    .on("[data-src]", {
      element(el) {
        const value = el.getAttribute("data-src");
        if (value == null) return;
        const next = rewriteSubdomainUrl(el.tagName || "div", "data-src", value, app);
        if (next !== value) el.setAttribute("data-src", next);
      },
    });
}

const ENTRY_HTML_STRIPPED_REQUEST_HEADERS = Object.freeze([
  "range",
  "if-range",
  "if-none-match",
  "if-modified-since",
  "if-match",
  "if-unmodified-since",
]);

function withSubdomainHeaders(response, app) {
  const res = isolated(response);
  const headers = new Headers(res.headers);
  headers.set("Permissions-Policy", app.permissionsPolicy);
  return new Response(res.body, {
    status: res.status,
    statusText: res.statusText,
    headers,
  });
}

async function handleSubdomainRequest(request, url, app, fetchAsset, RewriterCtor) {
  if (url.pathname === "/manifest.webmanifest") {
    const manifestJson = JSON.stringify(buildAppManifest(app), null, 2);
    const headers = new Headers({
      "Content-Type": "application/manifest+json; charset=utf-8",
      "Permissions-Policy": app.permissionsPolicy,
      "Cache-Control": CACHE_CONTROL,
    });
    for (const [name, value] of Object.entries(ISOLATION_HEADERS)) headers.set(name, value);
    return new Response(request.method === "HEAD" ? null : `${manifestJson}\n`, {
      status: 200,
      headers,
    });
  }

  const resolved = resolveSubdomainAssetPath(url.pathname, app);
  if (!resolved || typeof fetchAsset !== "function") {
    return withSubdomainHeaders(new Response("Not found", { status: 404 }), app);
  }

  let assetRequest = request;
  if (!resolved.isSharedAsset) {
    const assetUrl = new URL(resolved.pathname, url.origin);
    assetUrl.search = url.search;
    const assetHeaders = new Headers(request.headers);
    if (resolved.isEntryHtml) {
      // Strip byte-range and conditional headers before fetching HTML we are going to rewrite so
      // ASSETS never serves a truncated 206 Partial Content or stale 304 validator for the
      // unrewritten bytes.
      for (const name of ENTRY_HTML_STRIPPED_REQUEST_HEADERS) assetHeaders.delete(name);
    }
    assetRequest = new Request(assetUrl.href, {
      method: request.method,
      headers: assetHeaders,
    });
  }

  let response;
  try {
    response = await fetchAsset(assetRequest);
  } catch {
    return withSubdomainHeaders(new Response("Asset service unavailable", { status: 502 }), app);
  }

  if (ASSET_REDIRECT_STATUSES.has(response.status)) {
    const location = response.headers.get("location");
    if (location) {
      let next;
      try {
        next = new URL(location, url);
      } catch {
        return withSubdomainHeaders(new Response("Asset redirect refused", { status: 502 }), app);
      }
      if (next.origin !== url.origin) {
        return withSubdomainHeaders(new Response("Asset redirect refused", { status: 502 }), app);
      }
    }
    return withSubdomainHeaders(response, app);
  }

  const headers = new Headers(response.headers);
  headers.delete("set-cookie");
  for (const [name, value] of Object.entries(ISOLATION_HEADERS)) headers.set(name, value);
  headers.set("Permissions-Policy", app.permissionsPolicy);
  headers.set("Cache-Control", CACHE_CONTROL);

  if (response.status >= 200 && response.status < 300) {
    const canonicalPath = resolved.isEntryHtml ? `${app.mount}/` : resolved.pathname;
    const canonical = canonicalTarget(canonicalPath);
    if (canonical) headers.set("Link", `<${canonical.href}>; rel="canonical"`);
  }

  if (resolved.isEntryHtml && response.status === 200) {
    const contentType = headers.get("content-type") || "";
    const isHtml = !contentType || /text\/html/i.test(contentType);
    if (isHtml) {
      headers.delete("content-length");
      headers.delete("etag");
      headers.delete("last-modified");
      headers.delete("accept-ranges");
      if (request.method === "HEAD" || !response.body) {
        return new Response(null, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
      }
      if (typeof RewriterCtor === "function") {
        const base = new Response(response.body, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
        return createSubdomainHtmlRewriter(app, RewriterCtor).transform(base);
      }
      const html = await response.text();
      return new Response(rewriteSubdomainHtml(html, app), {
        status: response.status,
        statusText: response.statusText,
        headers,
      });
    }
  }

  if (request.method === "HEAD" || !response.body) {
    return new Response(null, {
      status: response.status,
      statusText: response.statusText,
      headers,
    });
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

export function createHandler(
  fetchAsset,
  { HTMLRewriter: RewriterCtor = globalThis.HTMLRewriter, env = {}, verifyAdmin } = {},
) {
  return async (request) => {
    const url = new URL(request.url);

    if (isUnknownSubdomainHost(url.hostname)) {
      return isolated(new Response("Not found", { status: 404 }));
    }

    const legacyPath = stripLegacyPrefix(url.pathname);
    if (legacyPath !== null) {
      if (request.method !== "GET" && request.method !== "HEAD") {
        return isolated(
          new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } }),
        );
      }
      const target = canonicalRedirectTarget(legacyPath, url.search);
      if (!target) return isolated(new Response("Not found", { status: 404 }));
      return isolated(Response.redirect(target.href, 308));
    }

    if (isLegacyDeployHost(url.hostname)) {
      if (request.method !== "GET" && request.method !== "HEAD") {
        return isolated(
          new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } }),
        );
      }
      const target = canonicalRedirectTarget(url.pathname, url.search);
      if (!target) return isolated(new Response("Not found", { status: 404 }));
      return isolated(Response.redirect(target.href, 308));
    }

    const subdomainApp = resolveSubdomainApp(url.hostname);
    if (subdomainApp) {
      if (request.method !== "GET" && request.method !== "HEAD") {
        return withSubdomainHeaders(
          new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } }),
          subdomainApp,
        );
      }
      return handleSubdomainRequest(request, url, subdomainApp, fetchAsset, RewriterCtor);
    }

    const newsletterResponse = await handleNewsletterHttpRequest(
      request,
      url,
      env,
      fetchAsset,
      verifyAdmin ? { verifyAdmin } : undefined,
    );
    if (newsletterResponse) {
      return newsletterResponse;
    }

    if (request.method !== "GET" && request.method !== "HEAD") {
      return isolated(
        new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } }),
      );
    }

    if (!publicPath(url.pathname) || typeof fetchAsset !== "function") {
      return isolated(new Response("Not found", { status: 404 }));
    }

    let response;
    try {
      response = await fetchAsset(request);
    } catch {
      return isolated(new Response("Asset service unavailable", { status: 502 }));
    }

    if (ASSET_REDIRECT_STATUSES.has(response.status)) {
      const location = response.headers.get("location");
      if (location) {
        let next;
        try {
          next = new URL(location, url);
        } catch {
          return isolated(new Response("Asset redirect refused", { status: 502 }));
        }
        if (next.origin !== url.origin) {
          return isolated(new Response("Asset redirect refused", { status: 502 }));
        }
      }
      return isolated(response);
    }

    const headers = new Headers(response.headers);
    headers.delete("set-cookie");
    for (const [name, value] of Object.entries(ISOLATION_HEADERS)) headers.set(name, value);
    headers.set("Cache-Control", CACHE_CONTROL);
    if (response.status >= 200 && response.status < 300) {
      const canonical = canonicalTarget(url.pathname);
      if (canonical) headers.set("Link", `<${canonical.href}>; rel="canonical"`);
    }

    if (request.method === "HEAD" || !response.body) {
      return new Response(null, {
        status: response.status,
        statusText: response.statusText,
        headers,
      });
    }
    return new Response(response.body, {
      status: response.status,
      statusText: response.statusText,
      headers,
    });
  };
}

export default {
  async fetch(request, env) {
    const fetchAsset = env?.ASSETS ? (req) => env.ASSETS.fetch(req) : null;
    return createHandler(fetchAsset, { env })(request);
  },
  async scheduled(controller, env, ctx) {
    return handleScheduledDigest(controller, env, ctx);
  },
  async email(message, env, ctx) {
    return handleInboundEmail(message, env, ctx);
  },
};
