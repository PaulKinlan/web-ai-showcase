// lib/media-input-enhance.js — Universal progressive media-input enhancer for Web AI Showcase.
//
// Automatically upgrades every media <input type="file"> across ~630+ image, video, and audio
// demos with:
//   • Drag-and-Drop (both local drop bar and full-page frosted indigo overlay with dragCounter)
//   • Clipboard Paste (Ctrl/Cmd+V global listener + explicit Paste button for image inputs)
//   • Camera Photo modal (<dialog closedby="any"> + Safari backdrop fallback, Flip camera, review)
//   • Webcam Video modal (15s bounded MediaRecorder clip, role="timer" countdown, review)
//   • Microphone Audio modal (30s bounded capture → universal 16-bit mono PCM RIFF WAV)
//
// Guidance applied (modern-web-guidance):
//   • privacy: explicit local-only permission rationale shown BEFORE any getUserMedia call; zero
//     eager device requests on page load or dialog open.
//   • light-dismiss-a-dialog + animate-to-from-top-layer: native <dialog closedby="any"> opened
//     via showModal(), Safari backdrop-click fallback, @starting-style + allow-discrete + overlay.
//   • accessibility: role="status" polite updates, role="alert" errors, role="timer" countdown,
//     labelled controls, focus restoration, prefers-reduced-motion calm dB fallback.
//   • forms + css-layout: >=44×44px tap targets on every button, 0px horizontal overflow at 360px
//     & 1280px, design-system CSS tokens only (zero raw hex literals), zero HTML string sinks.
//
// Zero external dependencies. Safe DOM construction only.

const STYLE_ID = "media-input-enhance-css";
const SVG_NS = "http://www.w3.org/2000/svg";
const MAX_VIDEO_MS = 15_000;
const MAX_AUDIO_MS = 30_000;

const IMAGE_EXTS = new Set([
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
  ".avif",
  ".gif",
  ".bmp",
  ".svg",
  ".jfif",
]);
const VIDEO_EXTS = new Set([".mp4", ".webm", ".mov", ".m4v", ".ogv", ".mkv"]);
const AUDIO_EXTS = new Set([".wav", ".mp3", ".ogg", ".m4a", ".flac", ".aac", ".opus", ".weba"]);

const MIME_ALIAS = Object.freeze({
  "image/jpg": "image/jpeg",
  "audio/x-wav": "audio/wav",
  "audio/wave": "audio/wav",
  "audio/vnd.wave": "audio/wav",
  "audio/mp3": "audio/mpeg",
  "audio/x-m4a": "audio/mp4",
  "video/quicktime": "video/mov",
});

const MIME_TO_EXTS = Object.freeze({
  "image/png": [".png"],
  "image/jpeg": [".jpg", ".jpeg", ".jfif"],
  "image/webp": [".webp"],
  "image/avif": [".avif"],
  "image/gif": [".gif"],
  "image/bmp": [".bmp"],
  "image/svg+xml": [".svg"],
  "video/mp4": [".mp4", ".m4v"],
  "video/webm": [".webm"],
  "video/mov": [".mov"],
  "video/quicktime": [".mov"],
  "video/ogg": [".ogv"],
  "audio/wav": [".wav"],
  "audio/mpeg": [".mp3"],
  "audio/ogg": [".ogg", ".opus"],
  "audio/mp4": [".m4a"],
  "audio/flac": [".flac"],
  "audio/aac": [".aac"],
  "audio/webm": [".webm", ".weba"],
});

const NON_MEDIA_HINT_RE =
  /\b(csv|json|txt|text|markdown|md|pdf|doc|docx|xls|xlsx|zip|tar|xml|yaml|yml|onnx|model|weight|weights|lora|config|dataset|table|spreadsheet)\b/i;

const IMAGE_HINT_RE = /\b(image|img|photo|picture|portrait|screenshot|avatar|frame|pic)\b/i;
const VIDEO_HINT_RE = /\b(video|movie|webcam|footage|film)\b/i;
const AUDIO_HINT_RE = /\b(audio|sound|speech|voice|song|music|track|wav|mp3|recording|mic|podcast)\b/i;

const EXISTING_CAMERA_ID_RE =
  /^(cam|camera|webcam|startcam|camstart|cambtn|webcambtn|takephoto|snapbtn|livecam|recordcam|recordwebcam)$/i;
const EXISTING_CAMERA_ID_PART_RE =
  /(?:^|[-_])(webcam|camera|live[-_]?cam|start[-_]?cam|take[-_]?photo|use[-_]?cam|record[-_]?webcam)(?:$|[-_])/i;
const EXISTING_CAMERA_TEXT_RE =
  /\b(webcam|take\s+(?:a\s+)?photo|use\s+(?:the\s+)?camera|start\s+(?:the\s+)?(?:camera|webcam)|enable\s+(?:the\s+)?camera|open\s+(?:the\s+)?camera|live\s+camera|camera\s+capture|record\s+webcam|record\s+video|snap\s+from\s+webcam|capture\s+(?:from\s+)?(?:camera|webcam)|play\s+with\s+webcam)\b/i;

const EXISTING_MIC_ID_RE =
  /^(rec|recbtn|mic|micbtn|mica|micb|record|recordbtn|startrec|micrecord|startmic)$/i;
const EXISTING_MIC_ID_PART_RE =
  /(?:^|[-_])(rec[-_]?btn|mic[-_]?btn|record[-_]?mic|start[-_]?mic|live[-_]?mic)(?:$|[-_])/i;
const EXISTING_MIC_TEXT_RE =
  /\b(record\s+(?:from\s+)?(?:mic|microphone|audio|voice|speech|live\s+mic|(?:a|your)\s+(?:clip|note|sentence|question|riff|reaction|call|snippet|sample|speech|voice)|\d+(?:\.\d+)?\s*s)|hold-free\s+record|live\s+mic|hum\s+into\s+mic|use\s+(?:the\s+)?mic(?:rophone)?|enable\s+(?:the\s+)?mic(?:rophone)?|start\s+(?:recording|mic|microphone|tuner\s*\(mic\))|dictat(?:e|ion))\b/i;
const EXISTING_MIC_EXACT_RE = /^[\s●•⏺🎙️🎤🔴]*record(?:\s+(?:mic(?:rophone)?|audio|voice|speech|\(\s*max\s*\d+\s*s\s*\)|\(\s*\d+\s*s\s*\)))?$/i;

const EXISTING_PASTE_ID_RE = /(?:^|[-_])(paste[-_]?(?:btn|img|image|photo|clipboard)|clipboard[-_]?paste)(?:$|[-_])/i;
const EXISTING_PASTE_TEXT_RE = /^\s*paste(?:\s+(?:image|photo|picture|from\s+clipboard))?\s*$/i;

const UPLOAD_ONLY_RE = /\b(upload|choose|browse|pick|select|open|load|import)\b/i;
const TTS_SPEAK_RE = /\b(speak|read\s+aloud|say\s+it|synthesi[sz]e|tts)\b/i;

function normMime(raw) {
  const base = String(raw || "").toLowerCase().split(";")[0].trim();
  return MIME_ALIAS[base] || base;
}

function getAttr(el, name) {
  if (!el) return "";
  if (typeof el.getAttribute === "function") {
    const v = el.getAttribute(name);
    if (v != null) return String(v);
  }
  const prop = name === "aria-label" ? "ariaLabel" : name;
  return el[prop] != null ? String(el[prop]) : "";
}

function hasAttr(el, name) {
  if (!el) return false;
  if (typeof el.hasAttribute === "function") return el.hasAttribute(name);
  if (name === "data-no-media-enhance") {
    return Boolean(el.dataset && Object.prototype.hasOwnProperty.call(el.dataset, "noMediaEnhance"));
  }
  return el[name] != null && el[name] !== false;
}

function parseAcceptTokens(accept) {
  return String(accept || "")
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
}

/**
 * Strictly classify a file input into `"image" | "video" | "audio" | null`.
 * Never misclassifies CSV/JSON/text/PDF or unlabelled generic file inputs.
 */
export function classifyMediaInput(input) {
  if (!input || typeof input !== "object") return null;
  if (input.tagName && String(input.tagName).toLowerCase() !== "input") return null;
  const type = String(getAttr(input, "type") || input.type || "").toLowerCase();
  if (type !== "file") return null;
  if (hasAttr(input, "data-no-media-enhance")) return null;
  if (getAttr(input, "data-media-enhanced") === "1" || input.dataset?.mediaEnhanced === "1") {
    return null;
  }
  if (
    typeof input.closest === "function" &&
    input.closest("[data-no-media-enhance], .cap, .mie-dialog")
  ) {
    return null;
  }

  const accept = getAttr(input, "accept").trim();
  const hintText = [
    getAttr(input, "id"),
    getAttr(input, "name"),
    getAttr(input, "aria-label"),
  ]
    .filter(Boolean)
    .join(" ")
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/[_-]+/g, " ");

  if (accept) {
    const tokens = parseAcceptTokens(accept);
    if (!tokens.length) return null;

    let hasImage = false;
    let hasVideo = false;
    let hasAudio = false;

    for (const tok of tokens) {
      if (tok === "*" || tok === "*/*") continue;
      if (tok.startsWith("image/")) {
        hasImage = true;
      } else if (tok.startsWith("video/")) {
        hasVideo = true;
      } else if (tok.startsWith("audio/")) {
        hasAudio = true;
      } else if (IMAGE_EXTS.has(tok)) {
        hasImage = true;
      } else if (tok === ".webm") {
        if (AUDIO_HINT_RE.test(hintText) && !VIDEO_HINT_RE.test(hintText)) hasAudio = true;
        else hasVideo = true;
      } else if (VIDEO_EXTS.has(tok)) {
        hasVideo = true;
      } else if (AUDIO_EXTS.has(tok)) {
        hasAudio = true;
      }
    }

    if (hasVideo && !hasImage && !hasAudio) return "video";
    if (hasAudio && !hasImage && !hasVideo) return "audio";
    if (hasImage && !hasVideo && !hasAudio) return "image";
    // If multiple media kinds appear in one accept attribute, prefer the first declared media token.
    if (hasImage || hasVideo || hasAudio) {
      for (const tok of tokens) {
        if (tok.startsWith("image/") || IMAGE_EXTS.has(tok)) return "image";
        if (tok === ".webm") {
          return AUDIO_HINT_RE.test(hintText) && !VIDEO_HINT_RE.test(hintText) ? "audio" : "video";
        }
        if (tok.startsWith("video/") || VIDEO_EXTS.has(tok)) return "video";
        if (tok.startsWith("audio/") || AUDIO_EXTS.has(tok)) return "audio";
      }
    }
    return null;
  }

  // Empty accept: only classify when id/name/aria-label explicitly indicates a media kind
  // and does not mention non-media formats (CSV, JSON, TXT, PDF, etc.).
  if (!hintText || NON_MEDIA_HINT_RE.test(hintText)) return null;
  if (VIDEO_HINT_RE.test(hintText)) return "video";
  if (AUDIO_HINT_RE.test(hintText)) return "audio";
  if (IMAGE_HINT_RE.test(hintText)) return "image";
  return null;
}

function extensionForName(name) {
  const clean = String(name || "").toLowerCase().trim();
  const dot = clean.lastIndexOf(".");
  return dot >= 0 ? clean.slice(dot) : "";
}

function majorKindFromExt(ext) {
  if (IMAGE_EXTS.has(ext)) return "image";
  if (VIDEO_EXTS.has(ext)) return "video";
  if (AUDIO_EXTS.has(ext)) return "audio";
  return "";
}

/**
 * Validate whether a File/Blob satisfies an HTML `accept` filter string.
 * Handles MIME parameters (e.g. `audio/webm;codecs=opus`), extension aliases,
 * and empty MIME types from OS drops.
 */
export function matchesAccept(file, accept) {
  if (!file || typeof file !== "object") return false;
  const trimmed = String(accept || "").trim();
  if (!trimmed || trimmed === "*" || trimmed === "*/*") return true;

  const mime = normMime(file.type);
  const ext = extensionForName(file.name);
  const tokens = parseAcceptTokens(trimmed);
  if (!tokens.length) return true;

  return tokens.some((tok) => {
    if (tok === "*" || tok === "*/*") return true;
    if (tok.startsWith(".")) {
      if (ext && ext === tok) return true;
      const mappedExts = MIME_TO_EXTS[mime];
      if (mappedExts && mappedExts.includes(tok)) return true;
      return false;
    }
    if (tok.endsWith("/*")) {
      const prefix = tok.slice(0, -1); // e.g. "image/"
      if (mime) return mime.startsWith(prefix);
      if (ext) {
        const major = majorKindFromExt(ext);
        if (ext === ".webm" && (prefix === "video/" || prefix === "audio/")) return true;
        return major !== "" && `${major}/` === prefix;
      }
      return false;
    }
    const normTok = normMime(tok);
    if (mime) return mime === normTok;
    const mappedExts = MIME_TO_EXTS[normTok];
    return Boolean(ext && mappedExts && mappedExts.includes(ext));
  });
}

/**
 * Encode mono Float32 PCM samples ([-1, 1]) into a standard 16-bit signed LE RIFF/WAVE Uint8Array.
 * Safe against NaN/Infinity and out-of-range samples.
 */
export function encodeMonoPcmWav(samples, sampleRate = 16000) {
  const sr = Number.isFinite(sampleRate) && sampleRate > 0 ? Math.round(sampleRate) : 16000;
  const len = samples && typeof samples.length === "number" ? samples.length : 0;
  const dataBytes = len * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // AudioFormat = 1 (PCM)
  view.setUint16(22, 1, true); // NumChannels = 1 (mono)
  view.setUint32(24, sr, true); // SampleRate
  view.setUint32(28, sr * 2, true); // ByteRate = sr * channels * bytesPerSample
  view.setUint16(32, 2, true); // BlockAlign = channels * bytesPerSample
  view.setUint16(34, 16, true); // BitsPerSample
  writeAscii(view, 36, "data");
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < len; i += 1) {
    const raw = samples[i];
    const clamped = Number.isFinite(raw) ? Math.max(-1, Math.min(1, raw)) : 0;
    const int16 = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    view.setInt16(offset, Math.max(-32768, Math.min(32767, int16)), true);
    offset += 2;
  }

  return new Uint8Array(buffer);
}

function writeAscii(view, offset, str) {
  for (let i = 0; i < str.length; i += 1) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

function mergeFloat32Chunks(chunks) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Float32Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

function audioBufferToMono(audioBuffer) {
  const channels = audioBuffer.numberOfChannels || 1;
  const length = audioBuffer.length || 0;
  if (channels === 1) return new Float32Array(audioBuffer.getChannelData(0));
  const mono = new Float32Array(length);
  for (let ch = 0; ch < channels; ch += 1) {
    const data = audioBuffer.getChannelData(ch);
    for (let i = 0; i < length; i += 1) mono[i] += data[i] / channels;
  }
  return mono;
}

/**
 * Inspect nearby/page controls so we never duplicate an existing camera/webcam/mic capture button
 * or `lib/capture-ux.js` widget (`.cap`), while still adding Drag-and-Drop & Paste.
 */
export function detectExistingControls(root, kind) {
  const result = {
    hasCaptureUx: false,
    hasLiveCapture: false,
    hasCamera: false,
    hasWebcam: false,
    hasMic: false,
    hasPaste: false,
    matchedElements: [],
  };
  if (!root || typeof root.querySelectorAll !== "function") return result;

  // 1) Detect lib/capture-ux.js mounts (.cap)
  const capNodes = Array.from(root.querySelectorAll(".cap"));
  for (const cap of capNodes) {
    const capKind = String(getAttr(cap, "data-kind") || "").toLowerCase();
    const matchesLive =
      (kind === "image" && capKind === "photo") ||
      (kind === "video" && capKind === "video") ||
      (kind === "audio" && capKind === "audio");
    const matchesFileOnly = capKind === "file";
    if (matchesLive || matchesFileOnly) {
      result.hasCaptureUx = true;
      if (matchesLive) {
        result.hasLiveCapture = true;
        if (kind === "image" || kind === "video") {
          result.hasCamera = true;
          result.hasWebcam = true;
        }
        if (kind === "audio") result.hasMic = true;
      }
      result.matchedElements.push(cap);
    }
  }

  // 2) Scan existing page interactive controls (ignoring our own .mie-* elements)
  const candidates = Array.from(
    root.querySelectorAll('button, [role="button"], input[type="button"], input[type="submit"], label'),
  );
  for (const el of candidates) {
    if (typeof el.closest === "function" && el.closest(".mie-bar, .mie-dialog, .mie-drop-overlay")) {
      continue;
    }
    const id = getAttr(el, "id").trim();
    const aria = getAttr(el, "aria-label").trim();
    const text = String(el.textContent || el.value || "").replace(/\s+/g, " ").trim();
    const labelText = `${aria} ${text}`.trim();

    if (kind === "image") {
      if (EXISTING_PASTE_ID_RE.test(id) || EXISTING_PASTE_TEXT_RE.test(labelText)) {
        result.hasPaste = true;
        result.matchedElements.push(el);
      }
    }

    // Ignore plain upload/choose/browse buttons unless they explicitly mention camera/webcam/mic/record.
    if (
      UPLOAD_ONLY_RE.test(labelText) &&
      !/\b(camera|webcam|mic|microphone|record)\b/i.test(labelText) &&
      !EXISTING_CAMERA_ID_RE.test(id) &&
      !EXISTING_MIC_ID_RE.test(id)
    ) {
      continue;
    }

    if (kind === "image" || kind === "video") {
      const isCam =
        EXISTING_CAMERA_ID_RE.test(id) ||
        EXISTING_CAMERA_ID_PART_RE.test(id) ||
        EXISTING_CAMERA_TEXT_RE.test(labelText);
      if (isCam) {
        result.hasLiveCapture = true;
        result.hasCamera = true;
        result.hasWebcam = true;
        result.matchedElements.push(el);
      }
    } else if (kind === "audio") {
      if (
        TTS_SPEAK_RE.test(labelText) &&
        !/\b(mic|microphone|record)\b/i.test(labelText) &&
        !EXISTING_MIC_ID_RE.test(id)
      ) {
        continue;
      }
      const isMic =
        EXISTING_MIC_ID_RE.test(id) ||
        EXISTING_MIC_ID_PART_RE.test(id) ||
        EXISTING_MIC_TEXT_RE.test(labelText) ||
        EXISTING_MIC_EXACT_RE.test(text) ||
        EXISTING_MIC_EXACT_RE.test(aria);
      if (isMic) {
        result.hasLiveCapture = true;
        result.hasMic = true;
        result.matchedElements.push(el);
      }
    }
  }

  return result;
}

/**
 * Safely inject a File into any existing <input type="file"> via DataTransfer and trigger both
 * `input` and `change` events so existing demo pipelines run automatically with zero code changes.
 */
export function injectFileIntoInput(
  input,
  file,
  {
    DataTransferCtor = globalThis.DataTransfer,
    EventCtor = globalThis.Event,
  } = {},
) {
  if (!input || !file || input.disabled) return false;
  if (typeof DataTransferCtor === "function") {
    const dt = new DataTransferCtor();
    dt.items.add(file);
    input.files = dt.files;
  } else {
    input.files = [file];
  }
  if (typeof input.dispatchEvent === "function" && typeof EventCtor === "function") {
    input.dispatchEvent(new EventCtor("input", { bubbles: true }));
    input.dispatchEvent(new EventCtor("change", { bubbles: true }));
  }
  return true;
}

/**
 * Map a getUserMedia / capture error to a structured accessible state and user guidance.
 */
export function classifyMediaError(err, deviceLabel = "camera") {
  const name = err?.name || "";
  const cap = deviceLabel[0].toUpperCase() + deviceLabel.slice(1);
  if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
    return {
      code: "denied",
      title: `${cap} permission was denied.`,
      detail: `Allow ${deviceLabel} access in your browser's address bar site settings, then click Retry — or close this dialog and drop/upload a file instead.`,
      canRetry: true,
    };
  }
  if (
    name === "NotFoundError" ||
    name === "DevicesNotFoundError" ||
    name === "OverconstrainedError" ||
    name === "ConstraintNotSatisfiedError"
  ) {
    return {
      code: "unavailable",
      title: `No ${deviceLabel} was found on this device.`,
      detail: `Connect a ${deviceLabel} and click Retry, or close this dialog to upload or drop a local file instead.`,
      canRetry: true,
    };
  }
  if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
    return {
      code: "busy",
      title: `Your ${deviceLabel} is currently busy.`,
      detail: `Close any other app or browser tab using the ${deviceLabel}, then click Retry.`,
      canRetry: true,
    };
  }
  if (name === "UnsupportedError") {
    return {
      code: "unsupported",
      title: err?.message || `${cap} capture is unavailable in this browser context.`,
      detail: "Camera and microphone capture require HTTPS (or localhost) and a supported browser. Drag-and-drop and file upload still work locally.",
      canRetry: false,
    };
  }
  return {
    code: "error",
    title: `Could not access your ${deviceLabel}.`,
    detail: err?.message ? String(err.message) : "An unexpected media error occurred. Try again or upload a file instead.",
    canRetry: true,
  };
}

/**
 * Generation-guarded resource lifecycle manager for pending `getUserMedia`, active streams,
 * recorders, AudioContexts, animation frames, and object URLs.
 * Guarantees zero hot-camera / hot-mic leaks even when cancelled mid-prompt or double-started.
 */
export function createMediaSessionGuard(deps = {}) {
  const revoke = deps.revokeObjectURL || ((u) => globalThis.URL?.revokeObjectURL?.(u));
  const cancelRaf = deps.cancelAnimationFrame || ((id) => globalThis.cancelAnimationFrame?.(id));
  let startGen = 0;
  let activeStream = null;
  let activeRecorder = null;
  let activeAudioCtx = null;
  let audioNodes = [];
  let rafId = 0;
  const urls = new Set();

  function stopTracks(stream) {
    if (!stream || typeof stream.getTracks !== "function") return;
    for (const track of stream.getTracks()) {
      try {
        track.stop();
      } catch {
        // Track already stopped
      }
    }
  }

  function nextGeneration() {
    startGen += 1;
    return startGen;
  }

  function isCurrent(token) {
    return token === startGen;
  }

  async function acquireStream(getUserMediaFn, constraints, { token: expectedToken } = {}) {
    const token = expectedToken !== undefined ? expectedToken : nextGeneration();
    if (token !== startGen) {
      return { aborted: true, stream: null, token };
    }
    releaseStream();
    const stream = await getUserMediaFn(constraints);
    if (token !== startGen) {
      stopTracks(stream);
      return { aborted: true, stream: null, token };
    }
    activeStream = stream;
    return { aborted: false, stream, token };
  }

  /**
   * Run a primary `getUserMedia` request with an optional fallback constraint set,
   * strictly checking `isCurrent(token)` and `isOpen()` before attempting any fallback so
   * closing or superseding a request can never launch a late `getUserMedia`.
   */
  async function acquireStreamWithFallback(
    getUserMediaFn,
    primaryConstraints,
    fallbackConstraints,
    {
      token: expectedToken,
      isOpen = () => true,
      shouldFallback = (err) => err?.name === "OverconstrainedError",
    } = {},
  ) {
    const token = expectedToken !== undefined ? expectedToken : nextGeneration();
    if (!isCurrent(token) || !isOpen()) {
      return { aborted: true, stream: null, token };
    }
    try {
      return await acquireStream(getUserMediaFn, primaryConstraints, { token });
    } catch (err) {
      if (!isCurrent(token) || !isOpen()) {
        return { aborted: true, stream: null, token };
      }
      if (fallbackConstraints && shouldFallback(err)) {
        return await acquireStream(getUserMediaFn, fallbackConstraints, { token });
      }
      throw err;
    }
  }

  function releaseStream() {
    if (activeStream) {
      stopTracks(activeStream);
      activeStream = null;
    }
  }

  function setRecorder(rec) {
    activeRecorder = rec || null;
  }

  function stopRecorder() {
    if (activeRecorder) {
      const rec = activeRecorder;
      activeRecorder = null;
      if (rec.state && rec.state !== "inactive") {
        try {
          rec.stop();
        } catch {
          // Already stopped
        }
      }
    }
  }

  function setAudioGraph(ctx, nodes = []) {
    if (ctx && ctx === activeAudioCtx) {
      registerAudioNodes(...nodes);
      return;
    }
    releaseAudioGraph();
    activeAudioCtx = ctx || null;
    audioNodes = Array.isArray(nodes) ? nodes.filter(Boolean) : [];
  }

  function registerAudioNodes(...nodes) {
    for (const node of nodes) {
      if (node && !audioNodes.includes(node)) audioNodes.push(node);
    }
  }

  function releaseAudioGraph() {
    for (const node of audioNodes) {
      if (typeof node.disconnect === "function") {
        try {
          node.disconnect();
        } catch {
          // Already disconnected
        }
      }
      if ("onaudioprocess" in node) node.onaudioprocess = null;
    }
    audioNodes = [];
    if (activeAudioCtx) {
      const ctx = activeAudioCtx;
      activeAudioCtx = null;
      if (typeof ctx.close === "function" && ctx.state !== "closed") {
        try {
          const p = ctx.close();
          if (p && typeof p.catch === "function") p.catch(() => {});
        } catch {
          // Already closed
        }
      }
    }
  }

  function setRaf(id) {
    clearRaf();
    rafId = id || 0;
  }

  function clearRaf() {
    if (rafId) {
      try {
        cancelRaf(rafId);
      } catch {
        // Ignore
      }
      rafId = 0;
    }
  }

  function trackUrl(url) {
    if (url) urls.add(url);
    return url;
  }

  function revokeUrl(url) {
    if (url && urls.has(url)) {
      try {
        revoke(url);
      } catch {
        // Ignore
      }
      urls.delete(url);
    }
  }

  function revokeAllUrls() {
    for (const u of [...urls]) {
      try {
        revoke(u);
      } catch {
        // Ignore
      }
    }
    urls.clear();
  }

  function abort({ keepUrls = false } = {}) {
    startGen += 1;
    clearRaf();
    stopRecorder();
    releaseAudioGraph();
    releaseStream();
    if (!keepUrls) revokeAllUrls();
    return startGen;
  }

  return {
    get generation() {
      return startGen;
    },
    get stream() {
      return activeStream;
    },
    get urlCount() {
      return urls.size;
    },
    nextGeneration,
    isCurrent,
    acquireStream,
    acquireStreamWithFallback,
    releaseStream,
    setRecorder,
    stopRecorder,
    setAudioGraph,
    registerAudioNodes,
    releaseAudioGraph,
    setRaf,
    clearRaf,
    trackUrl,
    revokeUrl,
    revokeAllUrls,
    abort,
  };
}

const UNSAFE_ANCHOR_SELECTOR =
  'label, [role="button"], button, a, .dropzone, .om-dropzone, [class*="dropzone"], [hidden]';

function findOutermostMatchingAncestor(startNode, selector) {
  let cur = startNode;
  let outermost = null;
  while (cur && cur.nodeType === 1) {
    if (cur.tagName && /^(BODY|HTML)$/i.test(cur.tagName)) break;
    if (typeof cur.matches === "function" && cur.matches(selector)) {
      outermost = cur;
    }
    cur = cur.parentElement;
  }
  return outermost;
}

/**
 * Determine the safest visible element right after which `.mie-bar` should be inserted.
 * Escapes to the outermost matching interactive, dropzone, or `[hidden]` ancestor so
 * buttons are never nested inside clickable wrappers or trapped inside hidden containers.
 */
export function resolveAnchorElement(input, doc = input?.ownerDocument || globalThis.document) {
  if (!input) return null;

  const hiddenAncestor = findOutermostMatchingAncestor(input.parentElement, "[hidden]");
  if (hiddenAncestor) {
    const id = getAttr(input, "id");
    if (id && doc && typeof doc.querySelector === "function") {
      try {
        const escaped = typeof CSS !== "undefined" && typeof CSS.escape === "function"
          ? CSS.escape(id)
          : id.replace(/["\\]/g, "\\$&");
        const labels = typeof doc.querySelectorAll === "function"
          ? Array.from(doc.querySelectorAll(`label[for="${escaped}"]`))
          : [doc.querySelector(`label[for="${escaped}"]`)].filter(Boolean);
        const visibleLabel = labels.find(
          (lbl) => !hasAttr(lbl, "hidden") && !lbl.closest?.("[hidden]"),
        );
        if (visibleLabel) {
          return findOutermostMatchingAncestor(visibleLabel, UNSAFE_ANCHOR_SELECTOR) || visibleLabel;
        }
      } catch {
        // Fall through to outermost hidden ancestor escape below
      }
    }
    return findOutermostMatchingAncestor(hiddenAncestor, UNSAFE_ANCHOR_SELECTOR) || hiddenAncestor;
  }

  const outermostUnsafe = findOutermostMatchingAncestor(input.parentElement, UNSAFE_ANCHOR_SELECTOR);
  if (outermostUnsafe) return outermostUnsafe;

  return input;
}

/** Inject the token-only stylesheet once per document. */
export function injectMediaInputStyles(doc = globalThis.document) {
  if (!doc || !doc.head) return null;
  const existing = doc.getElementById?.(STYLE_ID);
  if (existing) return existing;
  const style = doc.createElement("style");
  style.id = STYLE_ID;
  style.textContent = MEDIA_INPUT_CSS;
  doc.head.appendChild(style);
  return style;
}

// ── Safe DOM helpers (pure DOM & SVG NS, zero HTML string sinks) ───────────────────────────────────

function el(doc, tag, attrs = {}, ...children) {
  const node = doc.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = String(v);
    else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const child of children) {
    if (child == null || child === false) continue;
    node.append(child.nodeType ? child : doc.createTextNode(String(child)));
  }
  return node;
}

function svgIcon(doc, shapes) {
  if (!doc || typeof doc.createElementNS !== "function") {
    return doc.createElement("span");
  }
  const svg = doc.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", "16");
  svg.setAttribute("height", "16");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("class", "mie-icon");
  for (const [tag, attrs] of shapes) {
    const child = doc.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) child.setAttribute(k, String(v));
    svg.appendChild(child);
  }
  return svg;
}

const ICONS = {
  camera: (doc) =>
    svgIcon(doc, [
      ["path", { d: "M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" }],
      ["circle", { cx: 12, cy: 13, r: 4 }],
    ]),
  video: (doc) =>
    svgIcon(doc, [
      ["polygon", { points: "23 7 16 12 23 17 23 7" }],
      ["rect", { x: 1, y: 5, width: 15, height: 14, rx: 2, ry: 2 }],
    ]),
  mic: (doc) =>
    svgIcon(doc, [
      ["path", { d: "M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" }],
      ["path", { d: "M19 10v2a7 7 0 0 1-14 0v-2" }],
      ["line", { x1: 12, y1: 19, x2: 12, y2: 23 }],
      ["line", { x1: 8, y1: 23, x2: 16, y2: 23 }],
    ]),
  paste: (doc) =>
    svgIcon(doc, [
      ["path", { d: "M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2" }],
      ["rect", { x: 8, y: 2, width: 8, height: 4, rx: 1, ry: 1 }],
    ]),
  drop: (doc) =>
    svgIcon(doc, [
      ["path", { d: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" }],
      ["polyline", { points: "17 8 12 3 7 8" }],
      ["line", { x1: 12, y1: 3, x2: 12, y2: 15 }],
    ]),
  flip: (doc) =>
    svgIcon(doc, [
      ["polyline", { points: "17 1 21 5 17 9" }],
      ["path", { d: "M3 11V9a4 4 0 0 1 4-4h14" }],
      ["polyline", { points: "7 23 3 19 7 15" }],
      ["path", { d: "M21 13v2a4 4 0 0 1-4 4H3" }],
    ]),
  shutter: (doc) =>
    svgIcon(doc, [
      ["circle", { cx: 12, cy: 12, r: 9 }],
      ["circle", { cx: 12, cy: 12, r: 3.5, fill: "currentColor", stroke: "none" }],
    ]),
  stop: (doc) =>
    svgIcon(doc, [
      ["rect", { x: 6, y: 6, width: 12, height: 12, rx: 2, fill: "currentColor", stroke: "none" }],
    ]),
  check: (doc) =>
    svgIcon(doc, [["polyline", { points: "20 6 9 17 4 12" }]]),
  close: (doc) =>
    svgIcon(doc, [
      ["line", { x1: 18, y1: 6, x2: 6, y2: 18 }],
      ["line", { x1: 6, y1: 6, x2: 18, y2: 18 }],
    ]),
};

function isEditableElement(node) {
  if (!node || typeof node !== "object") return false;
  const tag = String(node.tagName || "").toLowerCase();
  if (tag === "textarea" || tag === "select") return true;
  if (tag === "input") {
    const type = String(node.type || "text").toLowerCase();
    return type !== "file" && type !== "button" && type !== "submit" && type !== "reset" &&
      type !== "checkbox" && type !== "radio";
  }
  return Boolean(node.isContentEditable);
}

function pickVideoMime() {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return undefined;
  }
  const candidates = [
    "video/webm;codecs=vp9,opus",
    "video/webm;codecs=vp8,opus",
    "video/webm",
    "video/mp4",
  ];
  for (const c of candidates) {
    try {
      if (MediaRecorder.isTypeSupported(c)) return c;
    } catch {
      // Try next
    }
  }
  return undefined;
}

function pickAudioMime() {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return undefined;
  }
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4",
  ];
  for (const c of candidates) {
    try {
      if (MediaRecorder.isTypeSupported(c)) return c;
    } catch {
      // Try next
    }
  }
  return undefined;
}

function pickPhotoMime(accept) {
  const tokens = parseAcceptTokens(accept);
  if (
    tokens.length > 0 &&
    (tokens.includes("image/png") || tokens.includes(".png")) &&
    !tokens.includes("image/*") &&
    !tokens.includes("image/jpeg") &&
    !tokens.includes(".jpg") &&
    !tokens.includes(".jpeg")
  ) {
    return { mime: "image/png", filename: "camera-photo.png" };
  }
  return { mime: "image/jpeg", filename: "camera-photo.jpg" };
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function computeRmsDb(timeDomain) {
  let sumSq = 0;
  for (let i = 0; i < timeDomain.length; i += 1) {
    const v = timeDomain[i];
    sumSq += v * v;
  }
  const rms = Math.sqrt(sumSq / Math.max(1, timeDomain.length));
  const db = rms > 1e-5 ? Math.max(-60, Math.min(0, Math.round(20 * Math.log10(rms)))) : -60;
  const pct = Math.max(0, Math.min(100, Math.round(((db + 60) / 60) * 100)));
  return { rms, db, pct };
}

// ── Per-document coordinator for full-page Drag-and-Drop & global Clipboard Paste ──────────────────

const DOC_COORDINATORS = new WeakMap();

function getDocumentCoordinator(doc) {
  let coord = DOC_COORDINATORS.get(doc);
  if (coord) return coord;

  const entries = new Set();
  let lastActiveEntry = null;
  let dragCounter = 0;
  let overlayEl = null;
  let overlayLabelEl = null;
  let overlaySubEl = null;

  const win = doc.defaultView || globalThis;

  function ensureOverlay() {
    if (overlayEl && overlayEl.isConnected) return overlayEl;
    if (!doc.body) return null;
    overlayLabelEl = el(doc, "p", { class: "mie-drop-title", text: "Drop media file to load into demo" });
    overlaySubEl = el(doc, "p", { class: "mie-drop-sub", text: "Processed 100% locally in your browser" });
    overlayEl = el(
      doc,
      "div",
      { class: "mie-drop-overlay", "aria-hidden": "true", hidden: true },
      el(
        doc,
        "div",
        { class: "mie-drop-frame" },
        el(doc, "span", { class: "mie-drop-icon" }, ICONS.drop(doc)),
        overlayLabelEl,
        overlaySubEl,
      ),
    );
    doc.body.appendChild(overlayEl);
    return overlayEl;
  }

  function activeEntries() {
    const list = [];
    for (const entry of entries) {
      if (entry.destroyed) continue;
      if (entry.input.isConnected === false) continue;
      list.push(entry);
    }
    return list;
  }

  function updateOverlayCopy() {
    if (!overlayLabelEl) return;
    const kinds = [...new Set(activeEntries().filter((e) => !e.input.disabled).map((e) => e.kind))];
    if (kinds.length === 1) {
      if (kinds[0] === "image") overlayLabelEl.textContent = "Drop image to load into demo";
      else if (kinds[0] === "video") overlayLabelEl.textContent = "Drop video clip to load into demo";
      else overlayLabelEl.textContent = "Drop audio file to load into demo";
    } else if (kinds.length > 1) {
      overlayLabelEl.textContent = `Drop ${kinds.join(" or ")} to load into demo`;
    } else {
      overlayLabelEl.textContent = "Media input is currently busy";
    }
  }

  function showOverlay() {
    const ov = ensureOverlay();
    if (!ov) return;
    updateOverlayCopy();
    ov.hidden = false;
    ov.dataset.active = "true";
  }

  function hideOverlay() {
    dragCounter = 0;
    if (!overlayEl) return;
    overlayEl.dataset.active = "false";
    overlayEl.hidden = true;
  }

  function hasFileTransfer(ev) {
    const dt = ev.dataTransfer;
    if (!dt) return false;
    const types = dt.types;
    if (types && typeof types.includes === "function") return types.includes("Files");
    if (types && typeof types.contains === "function") return types.contains("Files");
    if (types && typeof types[Symbol.iterator] === "function") {
      for (const t of types) if (t === "Files") return true;
    }
    return Boolean(dt.files && dt.files.length > 0);
  }

  function pickTargetForFile(file, preferredKind = null) {
    const live = activeEntries();
    const ordered = lastActiveEntry && live.includes(lastActiveEntry)
      ? [lastActiveEntry, ...live.filter((e) => e !== lastActiveEntry)]
      : live;
    for (const entry of ordered) {
      if (entry.input.disabled) continue;
      if (preferredKind && entry.kind !== preferredKind) continue;
      if (matchesAccept(file, getAttr(entry.input, "accept"))) return entry;
    }
    return null;
  }

  const onDragEnter = (ev) => {
    if (!activeEntries().length || !hasFileTransfer(ev)) return;
    dragCounter += 1;
    if (dragCounter === 1) showOverlay();
  };

  const onDragOver = (ev) => {
    if (!activeEntries().length || !hasFileTransfer(ev)) return;
    ev.preventDefault();
    if (ev.dataTransfer) {
      try {
        ev.dataTransfer.dropEffect = "copy";
      } catch {
        // Read-only in some environments
      }
    }
  };

  const onDragLeave = (ev) => {
    if (dragCounter <= 0) return;
    dragCounter = Math.max(0, dragCounter - 1);
    if (dragCounter === 0 || (ev.relatedTarget == null && ev.target === doc.documentElement)) {
      hideOverlay();
    }
  };

  const onDragEnd = () => hideOverlay();

  const onWindowDrop = (ev) => {
    hideOverlay();
    if (!activeEntries().length) return;
    // Respect custom page drop handlers (e.g. existing demo dropzones) so we never double-fire.
    if (ev.defaultPrevented) return;
    const files = ev.dataTransfer?.files;
    if (!files || !files.length) return;
    const file = files[0];
    if (!file) return;

    ev.preventDefault();
    const target = pickTargetForFile(file);
    if (target) {
      lastActiveEntry = target;
      target.acceptFile(file, "Dropped");
      return;
    }

    // Matching file dropped while its input is busy/disabled — report busy honestly.
    const busyMatch = activeEntries().find(
      (e) => e.input.disabled && matchesAccept(file, getAttr(e.input, "accept")),
    );
    if (busyMatch) {
      busyMatch.reportError("Input is currently busy — wait until ready.");
      return;
    }

    // Wrong file type dropped — report politely inline without crashing or navigating away.
    const fallbackEntry = activeEntries().find((e) => !e.input.disabled) || activeEntries()[0];
    if (fallbackEntry) {
      const expected = getAttr(fallbackEntry.input, "accept") || fallbackEntry.kind;
      fallbackEntry.reportError(
        `Unsupported file "${file.name || file.type || "unknown"}" — expected ${expected}.`,
      );
    }
  };

  const onDocumentPaste = (ev) => {
    if (ev.defaultPrevented) return;
    const imageEntries = activeEntries().filter((e) => e.kind === "image" && !e.input.disabled);
    if (!imageEntries.length) return;
    if (isEditableElement(ev.target) || isEditableElement(doc.activeElement)) return;

    const cd = ev.clipboardData;
    if (!cd) return;
    let file = null;
    if (cd.items && cd.items.length) {
      for (const item of Array.from(cd.items)) {
        if (item.kind === "file" && String(item.type || "").toLowerCase().startsWith("image/")) {
          file = item.getAsFile?.() || null;
          if (file) break;
        }
      }
    }
    if (!file && cd.files && cd.files.length) {
      file = Array.from(cd.files).find((f) => String(f.type || "").toLowerCase().startsWith("image/")) || null;
    }
    if (!file) return;

    const target = pickTargetForFile(file, "image");
    if (!target) return;
    ev.preventDefault();
    lastActiveEntry = target;
    target.acceptFile(file, "Pasted");
  };

  const onPageHide = () => {
    hideOverlay();
    for (const entry of [...entries]) entry.abortActiveCapture();
  };

  win.addEventListener?.("dragenter", onDragEnter);
  win.addEventListener?.("dragover", onDragOver);
  win.addEventListener?.("dragleave", onDragLeave);
  win.addEventListener?.("dragend", onDragEnd);
  win.addEventListener?.("drop", onWindowDrop);
  win.addEventListener?.("pagehide", onPageHide);
  doc.addEventListener?.("paste", onDocumentPaste);

  coord = {
    register(entry) {
      entries.add(entry);
      if (!lastActiveEntry) lastActiveEntry = entry;
    },
    markActive(entry) {
      lastActiveEntry = entry;
    },
    hideOverlay,
    unregister(entry) {
      entries.delete(entry);
      if (lastActiveEntry === entry) lastActiveEntry = entries.values().next().value || null;
      if (entries.size === 0) {
        hideOverlay();
        overlayEl?.remove();
        overlayEl = null;
        win.removeEventListener?.("dragenter", onDragEnter);
        win.removeEventListener?.("dragover", onDragOver);
        win.removeEventListener?.("dragleave", onDragLeave);
        win.removeEventListener?.("dragend", onDragEnd);
        win.removeEventListener?.("drop", onWindowDrop);
        win.removeEventListener?.("pagehide", onPageHide);
        doc.removeEventListener?.("paste", onDocumentPaste);
        DOC_COORDINATORS.delete(doc);
      }
    },
  };

  DOC_COORDINATORS.set(doc, coord);
  return coord;
}

// ── Native <dialog closedby="any"> Modal Capture Flows ─────────────────────────────────────────────

let dialogSeq = 0;

function createCaptureDialog({ doc, kind, input, onCaptured, onClosed }) {
  const seq = ++dialogSeq;
  const titleId = `mie-dlg-title-${seq}`;
  const descId = `mie-dlg-desc-${seq}`;
  const guard = createMediaSessionGuard();

  const deviceLabel = kind === "audio" ? "microphone" : "camera";
  const titles = {
    image: "Take a photo locally",
    video: "Record a short webcam clip",
    audio: "Record from your microphone",
  };
  const rationales = {
    image:
      "Runs 100% locally in your browser — photos never leave your device. Your camera activates only after you click Allow camera and turns off immediately once you capture or close.",
    video:
      "Runs 100% locally in your browser — video clips never leave your device. Recording stops automatically after 15 seconds, and your camera turns off immediately when finished.",
    audio:
      "Runs 100% locally in your browser — recordings never leave your device and are encoded as standard 16-bit mono PCM WAV for every demo. Recording stops automatically after 30 seconds.",
  };

  let facingMode = "user";
  let pendingFile = null;
  let audioChunks = [];
  let audioSampleRate = 48000;
  let audioCaptureMode = null; // "worklet" | "script" | "recorder"
  let audioRecorder = null;
  let audioRecorderChunks = [];
  let recordStartTime = 0;
  let recordDeadline = 0;
  let isRecording = false;
  let startingAudio = false;

  const titleEl = el(doc, "h2", { id: titleId, class: "mie-dialog-title", text: titles[kind] });
  const closeBtn = el(
    doc,
    "button",
    {
      type: "button",
      class: "mie-btn mie-btn--ghost mie-close",
      "aria-label": "Close dialog",
      onClick: () => closeDialog(),
    },
    ICONS.close(doc),
  );
  const headerEl = el(doc, "div", { class: "mie-dialog-head" }, titleEl, closeBtn);

  const rationaleTextEl = el(doc, "p", { id: descId, class: "mie-rationale-text", text: rationales[kind] });
  const alertEl = el(doc, "div", { class: "mie-alert", role: "alert", hidden: true });
  const statusEl = el(doc, "p", { class: "mie-status", role: "status", "aria-live": "polite" });

  // Live viewfinder / recording stage
  const videoEl = el(doc, "video", {
    class: "mie-video",
    playsinline: true,
    muted: true,
    "aria-label": kind === "video" ? "Live webcam preview" : "Live camera preview",
  });
  videoEl.muted = true;
  videoEl.playsInline = true;

  const timerEl = el(doc, "span", { class: "mie-timer", role: "timer", "aria-live": "off", hidden: true });
  const videoWrapEl = el(doc, "div", { class: "mie-video-wrap", hidden: true }, videoEl, timerEl);

  // Audio RMS level meter + calm numeric dB readout (prefers-reduced-motion friendly)
  const levelFillEl = el(doc, "div", { class: "mie-level-fill" });
  const levelTrackEl = el(
    doc,
    "div",
    {
      class: "mie-level-track",
      role: "meter",
      "aria-label": "Microphone input level",
      "aria-valuemin": "0",
      "aria-valuemax": "100",
      "aria-valuenow": "0",
    },
    levelFillEl,
  );
  const levelDbEl = el(doc, "span", { class: "mie-db", text: "-60 dB" });
  const audioTimerEl = el(doc, "span", {
    class: "mie-audio-timer",
    role: "timer",
    "aria-live": "off",
    text: "30s max",
  });
  const audioMeterWrapEl = el(
    doc,
    "div",
    { class: "mie-audio-stage", hidden: true },
    el(
      doc,
      "div",
      { class: "mie-audio-meta" },
      el(doc, "span", { class: "mie-rec-indicator", "aria-hidden": "true" }),
      audioTimerEl,
      levelDbEl,
    ),
    levelTrackEl,
  );

  // Review stage (photo canvas, video player, or audio player)
  const previewCanvasEl = el(doc, "canvas", {
    class: "mie-preview-canvas",
    "aria-label": "Captured photo preview",
    hidden: true,
  });
  const reviewVideoEl = el(doc, "video", {
    class: "mie-review-video",
    controls: true,
    playsinline: true,
    hidden: true,
  });
  const reviewAudioEl = el(doc, "audio", {
    class: "mie-review-audio",
    controls: true,
    hidden: true,
  });
  const reviewMetaEl = el(doc, "p", { class: "mie-review-meta", hidden: true });
  const reviewWrapEl = el(
    doc,
    "div",
    { class: "mie-review-wrap", hidden: true },
    previewCanvasEl,
    reviewVideoEl,
    reviewAudioEl,
    reviewMetaEl,
  );

  const rationaleBoxEl = el(
    doc,
    "div",
    { class: "mie-rationale" },
    el(
      doc,
      "span",
      { class: "mie-rationale-icon" },
      kind === "audio" ? ICONS.mic(doc) : kind === "video" ? ICONS.video(doc) : ICONS.camera(doc),
    ),
    rationaleTextEl,
  );

  const actionsEl = el(doc, "div", { class: "mie-dialog-actions" });
  const bodyEl = el(
    doc,
    "div",
    { class: "mie-dialog-body" },
    rationaleBoxEl,
    alertEl,
    videoWrapEl,
    audioMeterWrapEl,
    reviewWrapEl,
    statusEl,
    actionsEl,
  );

  const dialog = el(
    doc,
    "dialog",
    {
      class: "mie-dialog",
      closedby: "any",
      "aria-labelledby": titleId,
      "aria-describedby": descId,
      "data-kind": kind,
      "data-state": "rationale",
    },
    headerEl,
    bodyEl,
  );

  // Mandatory fallback for browsers without native <dialog closedby="any"> (Safari).
  if (typeof HTMLDialogElement === "undefined" || !("closedBy" in HTMLDialogElement.prototype)) {
    dialog.addEventListener("click", (ev) => {
      if (ev.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        rect.top <= ev.clientY &&
        ev.clientY <= rect.top + rect.height &&
        rect.left <= ev.clientX &&
        ev.clientX <= rect.left + rect.width;
      if (!inside) closeDialog();
    });
  }

  function makeBtn(label, { variant = "secondary", icon = null, onClick, disabled = false } = {}) {
    const cls = variant === "primary"
      ? "mie-btn mie-btn--primary"
      : variant === "danger"
      ? "mie-btn mie-btn--danger"
      : variant === "ghost"
      ? "mie-btn mie-btn--ghost"
      : "mie-btn";
    return el(
      doc,
      "button",
      { type: "button", class: cls, disabled, onClick },
      icon ? icon(doc) : null,
      el(doc, "span", { text: label }),
    );
  }

  function clearAlert() {
    alertEl.hidden = true;
    alertEl.replaceChildren();
  }

  function showAlert(title, detail) {
    alertEl.hidden = false;
    alertEl.replaceChildren(
      el(doc, "strong", { class: "mie-alert-title", text: title }),
      el(doc, "p", { class: "mie-alert-detail", text: detail }),
    );
  }

  function hideAllStages() {
    rationaleBoxEl.hidden = true;
    videoWrapEl.hidden = true;
    timerEl.hidden = true;
    audioMeterWrapEl.hidden = true;
    reviewWrapEl.hidden = true;
    previewCanvasEl.hidden = true;
    reviewVideoEl.hidden = true;
    reviewAudioEl.hidden = true;
    reviewMetaEl.hidden = true;
  }

  function resetMediaElements() {
    videoEl.srcObject = null;
    reviewVideoEl.removeAttribute("src");
    reviewVideoEl.load?.();
    reviewAudioEl.removeAttribute("src");
    reviewAudioEl.load?.();
  }

  function abortCapture({ keepUrls = false } = {}) {
    isRecording = false;
    startingAudio = false;
    audioRecorder = null;
    guard.abort({ keepUrls });
    if (!keepUrls) {
      pendingFile = null;
      resetMediaElements();
    } else {
      videoEl.srcObject = null;
    }
    audioMeterWrapEl.dataset.recording = "false";
  }

  function closeDialog() {
    abortCapture();
    if (dialog.open) {
      try {
        dialog.close();
      } catch {
        dialog.removeAttribute("open");
      }
    }
  }

  dialog.addEventListener("cancel", () => {
    abortCapture();
  });

  dialog.addEventListener("close", () => {
    abortCapture();
    dialog.remove();
    onClosed?.();
  });

  function checkCapabilities() {
    const win = doc.defaultView || globalThis;
    const secure = win.isSecureContext !== false;
    const hasGum = Boolean(navigator?.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function");
    if (!secure) {
      return {
        ok: false,
        err: Object.assign(new Error("HTTPS or localhost is required for camera/microphone access."), {
          name: "UnsupportedError",
        }),
      };
    }
    if (!hasGum) {
      return {
        ok: false,
        err: Object.assign(new Error(`This browser does not expose ${deviceLabel} capture here.`), {
          name: "UnsupportedError",
        }),
      };
    }
    if (kind === "video" && typeof MediaRecorder === "undefined") {
      return {
        ok: false,
        err: Object.assign(new Error("This browser does not support MediaRecorder for webcam video clips."), {
          name: "UnsupportedError",
        }),
      };
    }
    if (kind === "audio" && typeof (win.AudioContext || win.webkitAudioContext) !== "function") {
      return {
        ok: false,
        err: Object.assign(new Error("This browser does not support Web Audio PCM recording."), {
          name: "UnsupportedError",
        }),
      };
    }
    return { ok: true };
  }

  function showErrorState(err) {
    abortCapture();
    dialog.dataset.state = "error";
    hideAllStages();
    const mapped = classifyMediaError(err, deviceLabel);
    showAlert(mapped.title, mapped.detail);
    statusEl.textContent = "";
    const btns = [];
    if (mapped.canRetry) {
      btns.push(
        makeBtn("Retry", {
          variant: "primary",
          onClick: () => startDeviceAccess(),
        }),
      );
    }
    btns.push(makeBtn("Close", { variant: "secondary", onClick: () => closeDialog() }));
    actionsEl.replaceChildren(...btns);
  }

  function showRationaleState() {
    abortCapture();
    clearAlert();
    dialog.dataset.state = "rationale";
    hideAllStages();
    rationaleBoxEl.hidden = false;

    const cap = checkCapabilities();
    if (!cap.ok) {
      showErrorState(cap.err);
      return;
    }

    statusEl.textContent = `Ready. Nothing is captured until you click Allow ${deviceLabel}.`;
    actionsEl.replaceChildren(
      makeBtn(`Allow ${deviceLabel}`, {
        variant: "primary",
        icon: kind === "audio" ? ICONS.mic : kind === "video" ? ICONS.video : ICONS.camera,
        onClick: () => startDeviceAccess(),
      }),
      makeBtn("Cancel", { variant: "secondary", onClick: () => closeDialog() }),
    );
  }

  async function requestStreamForKind(reqToken) {
    const gum = (c) => navigator.mediaDevices.getUserMedia(c);
    const isOpen = () => Boolean(dialog.open);
    if (kind === "image") {
      return await guard.acquireStreamWithFallback(
        gum,
        { video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false },
        { video: true, audio: false },
        { token: reqToken, isOpen, shouldFallback: (err) => err?.name === "OverconstrainedError" },
      );
    }
    if (kind === "video") {
      return await guard.acquireStreamWithFallback(
        gum,
        { video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: true },
        { video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false },
        {
          token: reqToken,
          isOpen,
          shouldFallback: (err) =>
            err?.name === "NotFoundError" || err?.name === "OverconstrainedError",
        },
      );
    }
    // Audio
    return await guard.acquireStreamWithFallback(
      gum,
      { audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }, video: false },
      { audio: true, video: false },
      { token: reqToken, isOpen, shouldFallback: (err) => err?.name === "OverconstrainedError" },
    );
  }

  async function startDeviceAccess() {
    abortCapture({ keepUrls: false });
    const reqToken = guard.generation;
    clearAlert();
    dialog.dataset.state = "requesting";
    hideAllStages();
    rationaleBoxEl.hidden = false;
    statusEl.textContent = `Waiting for ${deviceLabel} permission…`;
    actionsEl.replaceChildren(
      makeBtn(`Allow ${deviceLabel}`, { variant: "primary", disabled: true }),
      makeBtn("Cancel", { variant: "secondary", onClick: () => closeDialog() }),
    );

    try {
      const acquired = await requestStreamForKind(reqToken);
      if (acquired.aborted || !guard.isCurrent(reqToken) || !dialog.open) {
        if (!dialog.open) abortCapture();
        return;
      }

      if (kind === "image") {
        await enterPhotoLive(acquired.stream, acquired.token);
      } else if (kind === "video") {
        await enterVideoPreview(acquired.stream, acquired.token);
      } else {
        await enterAudioPreview(acquired.stream, acquired.token);
      }
    } catch (err) {
      if (!guard.isCurrent(reqToken) || !dialog.open) return;
      showErrorState(err);
    }
  }

  async function enterPhotoLive(stream, token) {
    dialog.dataset.state = "live";
    hideAllStages();
    videoWrapEl.hidden = false;
    videoEl.dataset.facing = facingMode;
    videoEl.srcObject = stream;
    try {
      await videoEl.play();
    } catch {
      // Autoplay may resolve silently when muted
    }
    if (!guard.isCurrent(token) || !dialog.open) {
      if (!dialog.open) abortCapture();
      return;
    }

    statusEl.textContent = "Camera active locally. Frame your shot and press Capture photo.";
    actionsEl.replaceChildren(
      makeBtn("Capture photo", {
        variant: "primary",
        icon: ICONS.shutter,
        onClick: (ev) => {
          ev.currentTarget.disabled = true;
          void capturePhotoFrame();
        },
      }),
      makeBtn("Flip camera", {
        variant: "secondary",
        icon: ICONS.flip,
        onClick: () => {
          facingMode = facingMode === "user" ? "environment" : "user";
          void startDeviceAccess();
        },
      }),
      makeBtn("Cancel", { variant: "ghost", onClick: () => closeDialog() }),
    );
  }

  async function capturePhotoFrame() {
    const w = videoEl.videoWidth || 1280;
    const h = videoEl.videoHeight || 720;
    previewCanvasEl.width = w;
    previewCanvasEl.height = h;
    const ctx = previewCanvasEl.getContext("2d");
    if (ctx) ctx.drawImage(videoEl, 0, 0, w, h);

    // Stop camera tracks immediately once frame is frozen.
    abortCapture({ keepUrls: true });
    const snapToken = guard.generation;

    const { mime, filename } = pickPhotoMime(getAttr(input, "accept"));
    const blob = await new Promise((resolve) => {
      previewCanvasEl.toBlob((b) => resolve(b), mime, mime === "image/jpeg" ? 0.92 : undefined);
    });
    if (!guard.isCurrent(snapToken) || !dialog.open) return;
    if (!blob) {
      showErrorState(new Error("Could not encode photo from camera frame."));
      return;
    }

    pendingFile = new File([blob], filename, { type: blob.type || mime });
    dialog.dataset.state = "review";
    hideAllStages();
    reviewWrapEl.hidden = false;
    previewCanvasEl.hidden = false;
    reviewMetaEl.hidden = false;
    reviewMetaEl.textContent = `${w}×${h} · ${formatBytes(pendingFile.size)} · stays on device`;
    statusEl.textContent = "Photo captured. Review it below, then click Use photo or Retake.";

    actionsEl.replaceChildren(
      makeBtn("Use photo", {
        variant: "primary",
        icon: ICONS.check,
        onClick: () => commitPendingFile(),
      }),
      makeBtn("Retake", {
        variant: "secondary",
        onClick: () => void startDeviceAccess(),
      }),
      makeBtn("Cancel", { variant: "ghost", onClick: () => closeDialog() }),
    );
  }

  async function enterVideoPreview(stream, token) {
    dialog.dataset.state = "preview";
    hideAllStages();
    videoWrapEl.hidden = false;
    videoEl.dataset.facing = facingMode;
    videoEl.srcObject = stream;
    try {
      await videoEl.play();
    } catch {
      // Ignore
    }
    if (!guard.isCurrent(token) || !dialog.open) {
      if (!dialog.open) abortCapture();
      return;
    }

    statusEl.textContent = "Camera active. Press Start recording to capture up to 15 seconds.";
    actionsEl.replaceChildren(
      makeBtn("Start recording", {
        variant: "primary",
        icon: ICONS.shutter,
        onClick: () => startVideoRecording(),
      }),
      makeBtn("Flip camera", {
        variant: "secondary",
        icon: ICONS.flip,
        onClick: () => {
          facingMode = facingMode === "user" ? "environment" : "user";
          void startDeviceAccess();
        },
      }),
      makeBtn("Cancel", { variant: "ghost", onClick: () => closeDialog() }),
    );
  }

  function startVideoRecording() {
    const stream = guard.stream;
    if (!stream) return;
    const token = guard.generation;
    const mime = pickVideoMime();
    const chunks = [];
    let rec;
    try {
      rec = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
    } catch (err) {
      showErrorState(err);
      return;
    }

    guard.setRecorder(rec);
    isRecording = true;
    recordStartTime = performance.now();
    recordDeadline = recordStartTime + MAX_VIDEO_MS;

    rec.addEventListener("dataavailable", (e) => {
      if (e.data && e.data.size > 0) chunks.push(e.data);
    });
    rec.addEventListener("error", (e) => {
      if (!guard.isCurrent(token) || !dialog.open) {
        if (!dialog.open) abortCapture();
        return;
      }
      showErrorState(e.error || new Error("Webcam recording failed."));
    });
    rec.addEventListener(
      "stop",
      () => {
        if (!guard.isCurrent(token) || !dialog.open) {
          if (!dialog.open) abortCapture();
          return;
        }
        const durationSec = Math.max(0.1, (performance.now() - recordStartTime) / 1000);
        const rawMime = rec.mimeType || mime || "video/webm";
        const cleanMime = normMime(rawMime) || "video/webm";
        const ext = cleanMime.includes("mp4") ? "mp4" : "webm";
        abortCapture({ keepUrls: false });

        const blob = new Blob(chunks, { type: rawMime });
        if (!blob.size) {
          showErrorState(new Error("Recorded video clip was empty. Please try recording again."));
          return;
        }
        pendingFile = new File([blob], `webcam-clip.${ext}`, { type: cleanMime });
        const url = guard.trackUrl(URL.createObjectURL(pendingFile));

        dialog.dataset.state = "review";
        hideAllStages();
        reviewWrapEl.hidden = false;
        reviewVideoEl.hidden = false;
        reviewVideoEl.src = url;
        reviewMetaEl.hidden = false;
        reviewMetaEl.textContent =
          `${durationSec.toFixed(1)}s · ${cleanMime} · ${formatBytes(pendingFile.size)} · stays on device`;
        statusEl.textContent = "Clip recorded. Preview it below, then click Use clip or Retake.";

        actionsEl.replaceChildren(
          makeBtn("Use clip", {
            variant: "primary",
            icon: ICONS.check,
            onClick: () => commitPendingFile(),
          }),
          makeBtn("Retake", {
            variant: "secondary",
            onClick: () => void startDeviceAccess(),
          }),
          makeBtn("Cancel", { variant: "ghost", onClick: () => closeDialog() }),
        );
      },
      { once: true },
    );

    rec.start(250);
    dialog.dataset.state = "recording";
    timerEl.hidden = false;
    statusEl.textContent = "Recording webcam clip (stops automatically at 15s)…";
    actionsEl.replaceChildren(
      makeBtn("Stop", {
        variant: "danger",
        icon: ICONS.stop,
        onClick: () => stopActiveRecording(),
      }),
    );

    const tick = () => {
      if (!isRecording || !guard.isCurrent(token)) return;
      const remain = Math.max(0, recordDeadline - performance.now());
      timerEl.textContent = `${Math.ceil(remain / 1000)}s`;
      if (remain <= 0) {
        stopActiveRecording();
        return;
      }
      guard.setRaf(requestAnimationFrame(tick));
    };
    guard.setRaf(requestAnimationFrame(tick));
  }

  async function enterAudioPreview(stream, token) {
    const win = doc.defaultView || globalThis;
    const AudioCtx = win.AudioContext || win.webkitAudioContext;
    const ctx = new AudioCtx();
    // Register ctx immediately so any throw during graph wiring closes it deterministically.
    guard.setAudioGraph(ctx, []);
    audioSampleRate = ctx.sampleRate || 48000;
    const source = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    source.connect(analyser);
    guard.registerAudioNodes(source, analyser);

    if (!guard.isCurrent(token) || !dialog.open) {
      if (!dialog.open) abortCapture();
      return;
    }
    dialog.dataset.state = "preview";
    hideAllStages();
    audioMeterWrapEl.hidden = false;
    audioMeterWrapEl.dataset.recording = "false";
    audioTimerEl.textContent = "30s max";
    statusEl.textContent = "Microphone active. Press Start recording when ready.";

    const reducedMotionQuery = typeof win.matchMedia === "function"
      ? win.matchMedia("(prefers-reduced-motion: reduce)")
      : null;
    let lastMeterPaint = 0;
    const timeData = new Float32Array(analyser.fftSize);
    const meterLoop = () => {
      if (!guard.isCurrent(token) || !dialog.open) {
        if (!dialog.open) abortCapture();
        return;
      }
      const now = performance.now();
      const throttleMs = reducedMotionQuery?.matches ? 250 : 0;
      if (throttleMs === 0 || now - lastMeterPaint >= throttleMs) {
        lastMeterPaint = now;
        analyser.getFloatTimeDomainData(timeData);
        const { db, pct } = computeRmsDb(timeData);
        levelFillEl.style.inlineSize = `${pct}%`;
        levelTrackEl.setAttribute("aria-valuenow", String(pct));
        levelDbEl.textContent = `${db} dB`;
      }
      if (isRecording) {
        const remain = Math.max(0, recordDeadline - now);
        audioTimerEl.textContent = `${Math.ceil(remain / 1000)}s left`;
        if (remain <= 0) {
          void finishAudioRecording();
          return;
        }
      }
      guard.setRaf(requestAnimationFrame(meterLoop));
    };
    guard.setRaf(requestAnimationFrame(meterLoop));

    actionsEl.replaceChildren(
      makeBtn("Start recording", {
        variant: "primary",
        icon: ICONS.shutter,
        onClick: (ev) => {
          ev.currentTarget.disabled = true;
          void startAudioRecording(ctx, source, analyser, stream, token);
        },
      }),
      makeBtn("Cancel", { variant: "ghost", onClick: () => closeDialog() }),
    );
  }

  async function startAudioRecording(ctx, source, analyser, stream, token) {
    if (!guard.isCurrent(token) || startingAudio || isRecording) return;
    startingAudio = true;
    audioChunks = [];
    audioRecorderChunks = [];
    audioRecorder = null;
    audioCaptureMode = null;

    if (ctx.state === "suspended") {
      try {
        await ctx.resume();
      } catch {
        // Continue
      }
    }
    if (!guard.isCurrent(token) || !dialog.open) {
      startingAudio = false;
      return;
    }

    // Path 1: AudioWorkletNode via inline Blob module (zero compression, off-main-thread PCM tap)
    let workletNode = null;
    if (ctx.audioWorklet && typeof ctx.audioWorklet.addModule === "function" && typeof AudioWorkletNode !== "undefined") {
      const workletCode =
        "class MiePcmCapture extends AudioWorkletProcessor {" +
        "  process(inputs) {" +
        "    const ch = inputs[0] && inputs[0][0];" +
        "    if (ch && ch.length) {" +
        "      const copy = new Float32Array(ch.length);" +
        "      copy.set(ch);" +
        "      this.port.postMessage(copy, [copy.buffer]);" +
        "    }" +
        "    return true;" +
        "  }" +
        "}" +
        'registerProcessor("mie-pcm-capture", MiePcmCapture);';
      const modBlob = new Blob([workletCode], { type: "application/javascript" });
      const modUrl = URL.createObjectURL(modBlob);
      try {
        await ctx.audioWorklet.addModule(modUrl);
        if (guard.isCurrent(token) && dialog.open) {
          workletNode = new AudioWorkletNode(ctx, "mie-pcm-capture");
          workletNode.port.onmessage = (ev) => {
            if (isRecording && ev.data instanceof Float32Array) audioChunks.push(ev.data);
          };
          const silentGain = ctx.createGain();
          silentGain.gain.value = 0;
          source.connect(workletNode);
          workletNode.connect(silentGain);
          silentGain.connect(ctx.destination);
          guard.registerAudioNodes(workletNode, silentGain);
          audioCaptureMode = "worklet";
        }
      } catch {
        workletNode = null;
      } finally {
        URL.revokeObjectURL(modUrl);
      }
    }

    if (!guard.isCurrent(token) || !dialog.open) {
      startingAudio = false;
      return;
    }

    // Path 2: ScriptProcessorNode fallback when AudioWorklet is unavailable or blocked by CSP
    if (!audioCaptureMode && typeof ctx.createScriptProcessor === "function") {
      try {
        const scriptNode = ctx.createScriptProcessor(4096, 1, 1);
        const silentGain = ctx.createGain();
        silentGain.gain.value = 0;
        scriptNode.onaudioprocess = (ev) => {
          if (!isRecording) return;
          const inputData = ev.inputBuffer.getChannelData(0);
          audioChunks.push(new Float32Array(inputData));
        };
        source.connect(scriptNode);
        scriptNode.connect(silentGain);
        silentGain.connect(ctx.destination);
        guard.registerAudioNodes(scriptNode, silentGain);
        audioCaptureMode = "script";
      } catch {
        audioCaptureMode = null;
      }
    }

    // Path 3: MediaRecorder + AudioContext.decodeAudioData fallback
    if (!audioCaptureMode && typeof MediaRecorder !== "undefined") {
      try {
        const mime = pickAudioMime();
        const rec = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
        rec.addEventListener("dataavailable", (e) => {
          if (e.data && e.data.size > 0) audioRecorderChunks.push(e.data);
        });
        audioRecorder = rec;
        guard.setRecorder(rec);
        rec.start(250);
        audioCaptureMode = "recorder";
      } catch (err) {
        startingAudio = false;
        showErrorState(err);
        return;
      }
    }

    startingAudio = false;
    if (!audioCaptureMode) {
      showErrorState(new Error("Unable to start PCM audio capture in this browser."));
      return;
    }

    isRecording = true;
    recordStartTime = performance.now();
    recordDeadline = recordStartTime + MAX_AUDIO_MS;
    dialog.dataset.state = "recording";
    audioMeterWrapEl.dataset.recording = "true";
    statusEl.textContent = "Recording audio locally (stops automatically at 30s)…";
    actionsEl.replaceChildren(
      makeBtn("Stop", {
        variant: "danger",
        icon: ICONS.stop,
        onClick: () => void finishAudioRecording(),
      }),
    );
  }

  async function finishAudioRecording() {
    if (!isRecording) return;
    isRecording = false;
    const recToken = guard.generation;
    const mode = audioCaptureMode;
    const sr = audioSampleRate;
    const pcmChunks = audioChunks.slice();
    audioChunks = [];

    let monoSamples = null;
    let finalRate = sr;

    if (mode === "recorder") {
      const rec = audioRecorder;
      const recMime = rec?.mimeType || pickAudioMime() || "audio/webm";
      const blob = await new Promise((resolve) => {
        if (rec && rec.state !== "inactive") {
          let settled = false;
          let fallbackTimer = 0;
          const finish = () => {
            if (settled) return;
            settled = true;
            clearTimeout(fallbackTimer);
            resolve(new Blob(audioRecorderChunks, { type: rec.mimeType || recMime }));
          };
          rec.addEventListener("stop", finish, { once: true });
          guard.stopRecorder();
          fallbackTimer = setTimeout(finish, 500);
        } else {
          resolve(new Blob(audioRecorderChunks, { type: recMime }));
        }
      });
      if (!guard.isCurrent(recToken) || !dialog.open) {
        if (!dialog.open) abortCapture({ keepUrls: false });
        return;
      }
      abortCapture({ keepUrls: false });
      const decodeToken = guard.generation;
      try {
        const win = doc.defaultView || globalThis;
        const AudioCtx = win.AudioContext || win.webkitAudioContext;
        const decodeCtx = new AudioCtx();
        try {
          const decoded = await decodeCtx.decodeAudioData(await blob.arrayBuffer());
          monoSamples = audioBufferToMono(decoded);
          finalRate = decoded.sampleRate || sr;
        } finally {
          decodeCtx.close?.().catch?.(() => {});
        }
      } catch (err) {
        if (guard.isCurrent(decodeToken) && dialog.open) showErrorState(err);
        return;
      }
      if (!guard.isCurrent(decodeToken) || !dialog.open) return;
    } else {
      abortCapture({ keepUrls: false });
      monoSamples = mergeFloat32Chunks(pcmChunks);
    }

    if (!dialog.open) return;
    if (!monoSamples || monoSamples.length === 0) {
      showErrorState(new Error("No audio samples were captured. Check your microphone and retry."));
      return;
    }

    const wavBytes = encodeMonoPcmWav(monoSamples, finalRate);
    pendingFile = new File([wavBytes], "mic-recording.wav", { type: "audio/wav" });
    const url = guard.trackUrl(URL.createObjectURL(pendingFile));
    const durationSec = monoSamples.length / finalRate;

    dialog.dataset.state = "review";
    hideAllStages();
    reviewWrapEl.hidden = false;
    reviewAudioEl.hidden = false;
    reviewAudioEl.src = url;
    reviewMetaEl.hidden = false;
    reviewMetaEl.textContent =
      `16-bit PCM WAV · ${(finalRate / 1000).toFixed(1)} kHz · ${durationSec.toFixed(1)}s · ${formatBytes(pendingFile.size)}`;
    statusEl.textContent = "Recording ready. Listen below, then click Use recording or Retake.";

    actionsEl.replaceChildren(
      makeBtn("Use recording", {
        variant: "primary",
        icon: ICONS.check,
        onClick: () => commitPendingFile(),
      }),
      makeBtn("Retake", {
        variant: "secondary",
        onClick: () => void startDeviceAccess(),
      }),
      makeBtn("Cancel", { variant: "ghost", onClick: () => closeDialog() }),
    );
  }

  function stopActiveRecording() {
    if (!isRecording) return;
    isRecording = false;
    guard.clearRaf();
    guard.stopRecorder();
  }

  function commitPendingFile() {
    const file = pendingFile;
    if (!file) return;
    closeDialog();
    onCaptured(file);
  }

  function open() {
    if (!doc.body) return;
    if (!dialog.isConnected) doc.body.appendChild(dialog);
    showRationaleState();
    if (typeof dialog.showModal === "function") {
      dialog.showModal();
    } else {
      dialog.setAttribute("open", "");
    }
  }

  return {
    dialog,
    open,
    close: closeDialog,
    abort: abortCapture,
  };
}

// ── Single Input Enhancer ──────────────────────────────────────────────────────────────────────────

/**
 * Enhance a single `<input type="file">` element with a compact inline quick-action bar,
 * local + global Drag-and-Drop, Clipboard Paste (for images), and modal Camera / Webcam / Mic
 * capture (omitting duplicate capture buttons when the page already provides one).
 */
export function enhanceMediaInput(input, { root = null } = {}) {
  if (!input || typeof input !== "object") return null;
  if (hasAttr(input, "data-no-media-enhance")) return null;
  if (getAttr(input, "data-media-enhanced") === "1") return null;
  if (typeof input.closest === "function" && input.closest("[data-no-media-enhance], .cap, .mie-dialog")) {
    return null;
  }

  const kind = classifyMediaInput(input);
  if (!kind) return null;

  const doc = input.ownerDocument || globalThis.document;
  if (!doc) return null;

  injectMediaInputStyles(doc);

  const scanRoot = root || doc;
  const existing = detectExistingControls(scanRoot, kind);

  input.setAttribute?.("data-media-enhanced", "1");
  if (input.dataset) input.dataset.mediaEnhanced = "1";

  const buttons = [];
  let activeDialog = null;
  let lastTriggerBtn = null;
  let barDragCounter = 0;

  const bar = el(doc, "div", {
    class: "mie-bar",
    "data-mie-kind": kind,
    role: "group",
    "aria-label":
      kind === "image"
        ? "Quick image input options"
        : kind === "video"
        ? "Quick video input options"
        : "Quick audio input options",
  });

  const hintText =
    kind === "image"
      ? "Drop image here · Ctrl+V paste"
      : kind === "video"
      ? "Drop video here"
      : "Drop audio here";

  const hintEl = el(
    doc,
    "span",
    { class: "mie-hint" },
    ICONS.drop(doc),
    el(doc, "span", { text: hintText }),
  );
  bar.appendChild(hintEl);

  const feedbackEl = el(doc, "span", {
    class: "mie-feedback",
    role: "status",
    "aria-live": "polite",
    hidden: true,
  });

  function showFeedback(message, isError = false) {
    feedbackEl.textContent = message;
    feedbackEl.classList.toggle("is-error", isError);
    feedbackEl.setAttribute("role", isError ? "alert" : "status");
    feedbackEl.hidden = !message;
  }

  function acceptFile(file, sourceVerb = "Loaded") {
    if (!file) return false;
    if (input.disabled) {
      showFeedback("Input is currently busy — wait until ready.", true);
      return false;
    }
    const accept = getAttr(input, "accept");
    if (!matchesAccept(file, accept)) {
      showFeedback(
        `Unsupported file "${file.name || file.type || "unknown"}" — expected ${accept || kind}.`,
        true,
      );
      return false;
    }
    const ok = injectFileIntoInput(input, file);
    if (ok) {
      showFeedback(`${sourceVerb} ${file.name || kind}`, false);
    }
    return ok;
  }

  function openCaptureModal(triggerBtn) {
    if (input.disabled) return;
    coord.markActive(entry);
    lastTriggerBtn = triggerBtn;
    if (activeDialog) activeDialog.close();
    activeDialog = createCaptureDialog({
      doc,
      kind,
      input,
      onCaptured: (file) => acceptFile(file, kind === "image" ? "Captured" : "Recorded"),
      onClosed: () => {
        activeDialog = null;
        if (lastTriggerBtn && lastTriggerBtn.isConnected && !lastTriggerBtn.disabled) {
          lastTriggerBtn.focus?.();
        }
      },
    });
    activeDialog.open();
  }

  // Add live capture button ONLY when the page does not already provide one.
  if (!existing.hasLiveCapture) {
    const captureLabel =
      kind === "image" ? "Take photo" : kind === "video" ? "Record webcam" : "Record mic";
    const captureIcon =
      kind === "image" ? ICONS.camera : kind === "video" ? ICONS.video : ICONS.mic;
    const captureBtn = el(
      doc,
      "button",
      {
        type: "button",
        class: "mie-btn mie-btn--capture",
        "data-mie-action": kind === "image" ? "photo" : kind === "video" ? "webcam" : "mic",
        onClick: (ev) => {
          ev.stopPropagation();
          openCaptureModal(captureBtn);
        },
      },
      captureIcon(doc),
      el(doc, "span", { text: captureLabel }),
    );
    buttons.push(captureBtn);
    bar.appendChild(captureBtn);
  }

  // Add Paste button for image inputs when navigator.clipboard.read is supported and not duplicated.
  const canReadClipboard =
    kind === "image" &&
    !existing.hasPaste &&
    typeof navigator !== "undefined" &&
    Boolean(navigator.clipboard && typeof navigator.clipboard.read === "function");

  if (canReadClipboard) {
    const pasteBtn = el(
      doc,
      "button",
      {
        type: "button",
        class: "mie-btn mie-btn--paste",
        "data-mie-action": "paste",
        onClick: async (ev) => {
          ev.stopPropagation();
          if (input.disabled) return;
          coord.markActive(entry);
          try {
            const items = await navigator.clipboard.read();
            for (const item of items) {
              const imgType = (item.types || []).find((t) => t.toLowerCase().startsWith("image/"));
              if (!imgType) continue;
              const blob = await item.getType(imgType);
              const cleanMime = normMime(imgType) || "image/png";
              const ext = (MIME_TO_EXTS[cleanMime]?.[0] || ".png").replace(/^\./, "");
              const file = new File([blob], `pasted-image.${ext}`, { type: cleanMime });
              acceptFile(file, "Pasted");
              return;
            }
            showFeedback("No image found in clipboard. Copy an image first or press Ctrl+V.", true);
          } catch (err) {
            const denied = err?.name === "NotAllowedError";
            showFeedback(
              denied
                ? "Clipboard permission blocked — press Ctrl+V / Cmd+V on the page to paste instead."
                : "Could not read clipboard — press Ctrl+V / Cmd+V to paste an image.",
              true,
            );
          }
        },
      },
      ICONS.paste(doc),
      el(doc, "span", { text: "Paste" }),
    );
    buttons.push(pasteBtn);
    bar.appendChild(pasteBtn);
  }

  bar.appendChild(feedbackEl);

  // Local dropzone handlers on the .mie-bar itself
  bar.addEventListener("dragenter", (ev) => {
    ev.preventDefault();
    barDragCounter += 1;
    bar.classList.add("is-dragover");
  });
  bar.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    bar.classList.add("is-dragover");
  });
  bar.addEventListener("dragleave", () => {
    barDragCounter = Math.max(0, barDragCounter - 1);
    if (barDragCounter === 0) bar.classList.remove("is-dragover");
  });
  bar.addEventListener("drop", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    barDragCounter = 0;
    bar.classList.remove("is-dragover");
    coord.hideOverlay();
    const file = ev.dataTransfer?.files?.[0];
    if (file) {
      coord.markActive(entry);
      acceptFile(file, "Dropped");
    }
  });

  // Mirror input.disabled onto all added buttons dynamically via MutationObserver
  function syncDisabled() {
    const isDisabled = Boolean(input.disabled || hasAttr(input, "disabled"));
    bar.dataset.disabled = isDisabled ? "true" : "false";
    for (const btn of buttons) btn.disabled = isDisabled;
  }
  syncDisabled();

  let observer = null;
  if (typeof MutationObserver === "function") {
    observer = new MutationObserver(() => syncDisabled());
    try {
      observer.observe(input, { attributes: true, attributeFilter: ["disabled"] });
    } catch {
      observer = null;
    }
  }

  // Insert .mie-bar at the resolved safe anchor position
  const anchor = resolveAnchorElement(input, doc);
  if (anchor && typeof anchor.insertAdjacentElement === "function") {
    anchor.insertAdjacentElement("afterend", bar);
  } else if (anchor?.parentNode && typeof anchor.parentNode.insertBefore === "function") {
    anchor.parentNode.insertBefore(bar, anchor.nextSibling || null);
  }

  const entry = {
    input,
    kind,
    bar,
    buttons,
    existing,
    destroyed: false,
    acceptFile,
    reportError: (msg) => showFeedback(msg, true),
    abortActiveCapture: () => activeDialog?.abort?.(),
    syncDisabled,
    destroy() {
      if (entry.destroyed) return;
      entry.destroyed = true;
      observer?.disconnect();
      activeDialog?.close();
      coord.unregister(entry);
      bar.remove?.();
      input.removeAttribute?.("data-media-enhanced");
      if (input.dataset) delete input.dataset.mediaEnhanced;
    },
  };

  const coord = getDocumentCoordinator(doc);
  coord.register(entry);

  return entry;
}

/**
 * Scan `root` (defaults to `document`) and progressively enhance every eligible media
 * `<input type="file">` element idempotently.
 */
export function autoEnhanceMediaInputs(root = globalThis.document) {
  if (!root || typeof root.querySelectorAll !== "function") {
    return { controllers: [], count: 0, destroy() {} };
  }
  const inputs = Array.from(root.querySelectorAll('input[type="file"]'));
  const controllers = [];
  for (const input of inputs) {
    const ctl = enhanceMediaInput(input, { root });
    if (ctl) controllers.push(ctl);
  }
  return {
    controllers,
    count: controllers.length,
    destroy() {
      for (const ctl of controllers) ctl.destroy();
    },
  };
}

// ── Token-Only Stylesheet (ZERO raw hex literals; design-system variables from public/styles.css) ──

export const MEDIA_INPUT_CSS = `
.mie-bar {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem 0.55rem;
  margin-block: 0.45rem;
  padding: 0.35rem 0.55rem;
  max-inline-size: 100%;
  min-inline-size: 0;
  box-sizing: border-box;
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius);
  background: color-mix(in srgb, var(--bg-raised) 82%, var(--bg-secondary));
  color: var(--color);
  font-family: var(--font-body);
  font-size: 0.84rem;
  line-height: 1.35;
  transition: border-color 0.15s ease, background-color 0.15s ease, box-shadow 0.15s ease;
}
.mie-bar.is-dragover {
  border-color: var(--accent);
  border-style: solid;
  background: color-mix(in srgb, var(--accent) 10%, var(--bg-raised));
  box-shadow: var(--shadow-sm);
}
.mie-bar[data-disabled="true"] {
  opacity: 0.6;
}
.mie-hint {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  color: var(--muted);
  font-family: var(--font-mono);
  font-size: 0.74rem;
  padding-inline: 0.2rem;
  min-inline-size: 0;
  overflow-wrap: anywhere;
}
.mie-icon {
  flex: 0 0 auto;
  display: inline-block;
}
.mie-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.4rem;
  min-block-size: max(2.75rem, 44px);
  min-inline-size: max(2.75rem, 44px);
  padding: 0.45rem 0.85rem;
  margin: 0;
  box-sizing: border-box;
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  background: var(--bg-raised);
  color: var(--color);
  font-family: var(--font-body);
  font-size: 0.84rem;
  font-weight: 500;
  line-height: 1.25;
  text-decoration: none;
  white-space: nowrap;
  cursor: pointer;
  box-shadow: var(--shadow-sm);
  transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease, box-shadow 0.15s ease;
}
.mie-btn:not(:disabled):hover {
  background: color-mix(in srgb, var(--bg-raised) 90%, var(--accent));
  border-color: var(--accent);
  color: var(--color);
}
.mie-btn:focus-visible {
  outline: 3px solid var(--accent);
  outline-offset: 2px;
}
.mie-btn:disabled {
  opacity: 0.48;
  cursor: not-allowed;
  box-shadow: none;
  transform: none;
}
.mie-btn--primary {
  background: var(--accent);
  color: var(--accent-ink);
  border-color: var(--accent);
}
.mie-btn--primary:not(:disabled):hover {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
  color: var(--accent-ink);
}
.mie-btn--danger {
  background: var(--bad);
  color: var(--bg-raised);
  border-color: var(--bad);
}
.mie-btn--danger:not(:disabled):hover {
  background: color-mix(in srgb, var(--bad) 86%, var(--color));
  border-color: var(--bad);
  color: var(--bg-raised);
}
.mie-btn--ghost {
  background: transparent;
  border-color: var(--border);
  box-shadow: none;
}
.mie-btn--ghost:not(:disabled):hover {
  background: var(--bg-secondary);
  border-color: var(--border-strong);
}
.mie-feedback {
  flex: 1 1 100%;
  font-family: var(--font-mono);
  font-size: 0.76rem;
  color: var(--good);
  padding-inline: 0.2rem;
  min-inline-size: 0;
  overflow-wrap: anywhere;
}
.mie-feedback.is-error {
  color: var(--bad);
}

/* Full-page frosted indigo drop overlay (pointer-events:none so custom page dropzones still work) */
.mie-drop-overlay {
  position: fixed;
  inset: 0;
  z-index: 9999;
  pointer-events: none;
  display: grid;
  place-items: center;
  padding: 1.25rem;
  background: color-mix(in srgb, var(--accent) 14%, color-mix(in srgb, var(--bg) 78%, transparent));
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  opacity: 0;
  transition: opacity 0.16s ease;
}
.mie-drop-overlay[hidden] {
  display: none;
}
.mie-drop-overlay[data-active="true"] {
  opacity: 1;
}
.mie-drop-frame {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 0.55rem;
  text-align: center;
  inline-size: min(28rem, calc(100vw - 2.5rem));
  padding: 2rem 1.5rem;
  border: 2px dashed var(--accent);
  border-radius: var(--radius);
  background: color-mix(in srgb, var(--bg-raised) 94%, transparent);
  color: var(--color);
  box-shadow: var(--shadow-md);
}
.mie-drop-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  inline-size: 3rem;
  block-size: 3rem;
  border-radius: 999px;
  background: color-mix(in srgb, var(--accent) 12%, var(--bg-raised));
  color: var(--accent);
}
.mie-drop-title {
  margin: 0;
  font-family: var(--font-display);
  font-size: 1.22rem;
  color: var(--color);
}
.mie-drop-sub {
  margin: 0;
  font-family: var(--font-mono);
  font-size: 0.78rem;
  color: var(--muted);
}

/* Native <dialog closedby="any"> capture modal with @starting-style top-layer animation */
dialog.mie-dialog {
  box-sizing: border-box;
  margin: auto;
  inline-size: min(34rem, calc(100vw - 1.5rem));
  max-inline-size: calc(100vw - 1.5rem);
  max-block-size: min(88dvh, 46rem);
  padding: 0;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--bg-raised);
  color: var(--color);
  font-family: var(--font-body);
  box-shadow: var(--shadow-md);
  overflow-x: hidden;
  overflow-y: auto;
  opacity: 0;
  transform: translateY(6px);
  transition-property: opacity, transform, display, overlay;
  transition-duration: 0.18s;
  transition-timing-function: ease-out;
  transition-behavior: allow-discrete;
}
dialog.mie-dialog[open] {
  display: flex;
  flex-direction: column;
  opacity: 1;
  transform: translateY(0);
  @starting-style {
    opacity: 0;
    transform: translateY(6px);
  }
}
dialog.mie-dialog::backdrop {
  background: rgb(0 0 0 / 0);
  backdrop-filter: blur(0px);
  transition:
    display 0.18s allow-discrete,
    overlay 0.18s allow-discrete,
    background-color 0.18s ease-out,
    backdrop-filter 0.18s ease-out;
}
dialog.mie-dialog[open]::backdrop {
  background: rgb(0 0 0 / 0.52);
  backdrop-filter: blur(3px);
  @starting-style {
    background: rgb(0 0 0 / 0);
    backdrop-filter: blur(0px);
  }
}
.mie-dialog-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.85rem 1.05rem;
  border-block-end: 1px solid var(--border);
  background: var(--bg-secondary);
}
.mie-dialog-title {
  margin: 0;
  padding: 0;
  border: 0;
  font-family: var(--font-display);
  font-size: 1.15rem;
  font-weight: 400;
  line-height: 1.25;
  color: var(--color);
}
.mie-close {
  flex: 0 0 auto;
  padding: 0.45rem;
}
.mie-dialog-body {
  display: flex;
  flex-direction: column;
  gap: 0.85rem;
  padding: 1rem 1.05rem 1.15rem;
  min-inline-size: 0;
}
.mie-rationale {
  display: flex;
  align-items: flex-start;
  gap: 0.7rem;
  padding: 0.9rem;
  border: 1px solid var(--border);
  border-inline-start: 4px solid var(--accent);
  border-radius: var(--radius-sm);
  background: var(--bg-secondary);
}
.mie-rationale[hidden] {
  display: none;
}
.mie-rationale-icon {
  color: var(--accent);
  flex: 0 0 auto;
  margin-block-start: 0.15rem;
}
.mie-rationale-text {
  margin: 0;
  font-size: 0.92rem;
  line-height: 1.55;
  color: var(--color);
}
.mie-alert {
  display: flex;
  flex-direction: column;
  gap: 0.3rem;
  padding: 0.85rem 0.95rem;
  border: 1px solid var(--bad);
  border-inline-start: 4px solid var(--bad);
  border-radius: var(--radius-sm);
  background: color-mix(in srgb, var(--bad) 8%, var(--bg-raised));
  color: var(--color);
}
.mie-alert[hidden] {
  display: none;
}
.mie-alert-title {
  color: var(--bad);
  font-size: 0.94rem;
}
.mie-alert-detail {
  margin: 0;
  font-size: 0.86rem;
  color: var(--muted);
  line-height: 1.5;
}
.mie-video-wrap {
  position: relative;
  inline-size: 100%;
  border-radius: var(--radius-sm);
  overflow: hidden;
  border: 1px solid var(--border);
  background: var(--bg-secondary);
}
.mie-video-wrap[hidden] {
  display: none;
}
.mie-video {
  display: block;
  inline-size: 100%;
  max-block-size: min(52dvh, 22rem);
  object-fit: contain;
  background: var(--bg-secondary);
}
.mie-video[data-facing="user"] {
  transform: scaleX(-1);
}
.mie-timer {
  position: absolute;
  inset-block-start: 0.55rem;
  inset-inline-end: 0.55rem;
  padding: 0.22rem 0.65rem;
  border-radius: 999px;
  background: var(--bad);
  color: var(--bg-raised);
  font-family: var(--font-mono);
  font-size: 0.82rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.mie-audio-stage {
  display: flex;
  flex-direction: column;
  gap: 0.65rem;
  padding: 0.95rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--bg-secondary);
}
.mie-audio-stage[hidden] {
  display: none;
}
.mie-audio-meta {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  font-family: var(--font-mono);
  font-size: 0.84rem;
  font-variant-numeric: tabular-nums;
}
.mie-rec-indicator {
  inline-size: 0.65rem;
  block-size: 0.65rem;
  border-radius: 50%;
  background: var(--muted);
  flex: 0 0 auto;
}
.mie-audio-stage[data-recording="true"] .mie-rec-indicator {
  background: var(--bad);
  animation: mie-pulse 1s ease-in-out infinite;
}
.mie-db {
  margin-inline-start: auto;
  color: var(--muted);
}
.mie-level-track {
  inline-size: 100%;
  block-size: 0.7rem;
  border-radius: 999px;
  overflow: hidden;
  border: 1px solid var(--border);
  background: var(--bg-raised);
}
.mie-level-fill {
  block-size: 100%;
  inline-size: 0%;
  background: var(--accent);
  transition: inline-size 0.08s linear;
}
.mie-audio-stage[data-recording="true"] .mie-level-fill {
  background: var(--bad);
}
.mie-review-wrap {
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
}
.mie-review-wrap[hidden] {
  display: none;
}
.mie-preview-canvas,
.mie-review-video {
  display: block;
  inline-size: 100%;
  max-inline-size: 100%;
  max-block-size: min(52dvh, 22rem);
  height: auto;
  object-fit: contain;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  background: var(--bg-secondary);
}
.mie-review-audio {
  inline-size: 100%;
  max-inline-size: 100%;
}
.mie-review-meta {
  margin: 0;
  font-family: var(--font-mono);
  font-size: 0.76rem;
  color: var(--muted);
}
.mie-dialog [hidden],
.mie-preview-canvas[hidden],
.mie-review-video[hidden],
.mie-review-audio[hidden],
.mie-review-meta[hidden],
.mie-bar [hidden],
.mie-feedback[hidden] {
  display: none;
}
.mie-status {
  margin: 0;
  font-family: var(--font-mono);
  font-size: 0.78rem;
  color: var(--muted);
  min-block-size: 1.2em;
}
.mie-status:empty {
  display: none;
}
.mie-dialog-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.55rem;
}
@keyframes mie-pulse {
  50% {
    opacity: 0.35;
  }
}
@media (prefers-reduced-motion: reduce) {
  .mie-bar,
  .mie-btn,
  .mie-drop-overlay,
  .mie-level-fill,
  dialog.mie-dialog,
  dialog.mie-dialog::backdrop {
    transition: none;
    transform: none;
  }
  dialog.mie-dialog[open] {
    transform: none;
    @starting-style {
      transform: none;
    }
  }
  .mie-audio-stage[data-recording="true"] .mie-rec-indicator {
    animation: none;
  }
}
`;

// Automatic progressive boot in browser environments (idempotent; skipped in Node unit tests
// and opt-outable via globalThis.__MIE_NO_AUTO_BOOT__ = true).
if (typeof document !== "undefined" && !globalThis.__MIE_NO_AUTO_BOOT__) {
  const boot = () => {
    try {
      autoEnhanceMediaInputs(document);
    } catch {
      // Never break host page initialization
    }
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot, { once: true });
  } else {
    queueMicrotask(boot);
  }
}
