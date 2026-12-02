// lib/command-palette.js — Global ⌘K / Ctrl+K / `/` Command Palette for Web AI Showcase.
//
// Zero external dependencies, safe DOM construction only, strict same-origin safe URLs (lib/safe-url.js),
// native <dialog class="cmd-palette" closedby="any"> with Safari/Firefox backdrop-click fallback
// (per modern-web-guidance: light-dismiss-a-dialog + animate-to-from-top-layer), full WAI-ARIA
// combobox/listbox keyboard navigation, and lazy data loading (0 bytes fetched until opened).

import { safeSourceHref } from "./safe-url.js";

/** Curated Signature Showcase apps (immediately searchable before any JSON loads). */
export const SIGNATURE_SHOWCASES = Object.freeze([
  Object.freeze({
    id: "showcase:ai-lens",
    kind: "showcase",
    title: "AI Vision Lens",
    subtitle: "Drag a 60 fps local lens across depth maps, object boxes, and table grids.",
    href: "showcases/ai-lens/",
    meta: "3 Vision Models",
    keywords: ["depth", "yolos", "object detection", "table transformer", "vision", "lens", "signature"],
  }),
  Object.freeze({
    id: "showcase:privacy-redactor",
    kind: "showcase",
    title: "Privacy Screenshot Redactor",
    subtitle: "Detect OCR text lines and surgically redact PII locally before sharing.",
    href: "showcases/privacy-redactor/",
    meta: "PP-OCRv5 + DeBERTa PII",
    keywords: ["ocr", "pii", "redact", "privacy", "screenshot", "blur", "signature"],
  }),
  Object.freeze({
    id: "showcase:voice-deck",
    kind: "showcase",
    title: "Voice Memo Cassette Deck",
    subtitle: "Silero VAD slices silence, Moonshine transcribes, and Kokoro speaks back.",
    href: "showcases/voice-deck/",
    meta: "3 Audio Models",
    keywords: ["voice", "audio", "vad", "asr", "tts", "moonshine", "kokoro", "silero", "cassette", "signature"],
  }),
  Object.freeze({
    id: "showcase:doc-scanner",
    kind: "showcase",
    title: "Document & Table Scanner",
    subtitle: "Cross-link PP-OCRv5 polygons and Table Transformer grids into Markdown and CSV.",
    href: "showcases/doc-scanner/",
    meta: "PP-OCRv5 + Tables · ~52 MB",
    keywords: ["ocr", "document", "table", "markdown", "csv", "invoice", "scanner", "signature"],
  }),
  Object.freeze({
    id: "showcase:rag-workbench",
    kind: "showcase",
    title: "RAG Hybrid Search & Rerank Workbench",
    subtitle: "Compare BM25, MiniLM 2D PCA constellation, RRF, and MS MARCO reranking live.",
    href: "showcases/rag-workbench/",
    meta: "MiniLM + MS MARCO · ~46 MB",
    keywords: ["rag", "search", "bm25", "embeddings", "rerank", "pca", "hybrid", "signature"],
  }),
  Object.freeze({
    id: "showcase:cutout-studio",
    kind: "showcase",
    title: "3D Parallax & Cutout Studio",
    subtitle: "Sandwich editorial typography behind ORMBG cutouts with depth-guided bokeh.",
    href: "showcases/cutout-studio/",
    meta: "ORMBG + Depth v2 · Apache-2.0",
    keywords: ["background removal", "cutout", "parallax", "depth", "bokeh", "sticker", "ormbg", "signature"],
  }),
  Object.freeze({
    id: "showcase:room-studio",
    kind: "showcase",
    title: "Room & Scene Material Studio",
    subtitle: "Re-paint SegFormer-B2 architectural surfaces with D-FINE furniture guards and TinyCLIP ambience scoring.",
    href: "showcases/room-studio/",
    meta: "SegFormer + D-FINE + TinyCLIP · ~65 MB",
    keywords: ["room", "interior", "paint", "material", "segformer", "dfine", "tinyclip", "restyling", "signature"],
  }),
  Object.freeze({
    id: "showcase:portrait-studio",
    kind: "showcase",
    title: "Portrait Studio — Hair-Strand Matting & ICAO Lab",
    subtitle: "Level eyes with YuNet, refine hair trimaps with U-2-Netp + ViTMatte, audit with eDifFIQA, and export 4x6-inch 300 DPI passport sheets.",
    href: "showcases/portrait-studio/",
    meta: "YuNet + U-2-Netp + ViTMatte · ~32.3 MB",
    keywords: [
      "portrait",
      "passport",
      "icao",
      "badge",
      "hair",
      "matting",
      "vitmatte",
      "u2net",
      "yunet",
      "ediffiqa",
      "trimap",
      "print sheet",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:sprite-forge",
    kind: "showcase",
    title: "Sprite Forge — Pixel-Art Cartridge Studio",
    subtitle: "Generate 16x16–32x32 pixel sprites and auto-colorize drawn or U-2-Netp silhouettes with Game Boy / PICO-8 / NES palettes and PNG / CSS / .ICO exports.",
    href: "showcases/sprite-forge/",
    meta: "PixelSprite v2 + U-2-Netp · ~84.9 MB",
    keywords: [
      "sprite",
      "pixel art",
      "pixelsprite",
      "gameboy",
      "pico-8",
      "nes",
      "palette",
      "silhouette",
      "favicon",
      "ico",
      "sprite sheet",
      "css pixel art",
      "u2net",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:redpen",
    kind: "showcase",
    title: "Redpen Desk — AI-Slop Linter & Contextual Autocorrect",
    subtitle: "Red-pencil LLM clichés word-by-word with Redpen Slop 11M, fix real-word contextual typos with TinyFix, and export clean Markdown & diff reports.",
    href: "showcases/redpen/",
    meta: "Redpen 11M + TinyFix · ~48.1 MB",
    keywords: [
      "redpen",
      "slop",
      "ai slop",
      "linter",
      "tinyfix",
      "autocorrect",
      "typos",
      "copy desk",
      "editorial",
      "newsprint",
      "proofread",
      "diff",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:voice-lock",
    kind: "showcase",
    title: "Voice Lock Booth — Target-Speaker Isolation & Barge-In Console",
    subtitle: "Enroll a 5s voiceprint with VoxLock v2, strip interfering bystanders, classify backchannels vs barge-ins with Pipecat, polish with GTCRN, and export clean .WAV.",
    href: "showcases/voice-lock/",
    meta: "VoxLock + Pipecat + GTCRN · ~54.3 MB",
    keywords: [
      "voice lock",
      "voxlock",
      "speaker isolation",
      "target speaker extraction",
      "backchannel",
      "barge-in",
      "turn taking",
      "pipecat",
      "gtcrn",
      "denoise",
      "voice agent",
      "isolate",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:form-xray",
    kind: "showcase",
    title: "Form X-Ray — Browser Autofill Inspector & PII Scrubber",
    subtitle: "Audit HTML form autocomplete attributes with Mozilla TinyBERT (66 classes), export semantic HTML, and scrub submission payloads locally with Nym PII.",
    href: "showcases/form-xray/",
    meta: "Mozilla TinyBERT + Nym PII · CPU WASM",
    keywords: [
      "form",
      "xray",
      "autofill",
      "autocomplete",
      "mozilla",
      "tinybert",
      "firefox",
      "pii",
      "privacy",
      "redaction",
      "scrubber",
      "html",
      "checkout",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:motion-mask",
    kind: "showcase",
    title: "Motion Mask — SAM 3 Video Tracker & BiRefNet Cutout Studio",
    subtitle: "Click an object on Frame 1, propagate SAM 3 masks across timeline frames, polish edges with BiRefNet-lite 512, and export PNG sequences or WebM.",
    href: "showcases/motion-mask/",
    meta: "SAM 3 + BiRefNet 512 · ~302 MB WebGPU",
    keywords: [
      "sam3",
      "sam 3",
      "motion mask",
      "video tracking",
      "segmentation",
      "birefnet",
      "rotoscope",
      "color pop",
      "privacy blur",
      "cutout",
      "png sequence",
      "webm",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:paper-reader",
    kind: "showcase",
    title: "Pocket Paper & Math Reader — GLM-OCR + Qwen3.5 Equation Lab",
    subtitle: "Extract academic papers, LaTeX formulas, and tables with GLM-OCR on WebGPU, then explain, verify SI units, or convert to JS/Python code with Qwen3.5-0.8B.",
    href: "showcases/paper-reader/",
    meta: "GLM-OCR + Qwen3.5-0.8B · WebGPU 4.3.2",
    keywords: [
      "paper",
      "math",
      "latex",
      "ocr",
      "glm-ocr",
      "qwen3.5",
      "equation",
      "formula",
      "table",
      "arxiv",
      "units",
      "tex",
      "markdown",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:geo-detective",
    kind: "showcase",
    title: "Photo Geo-Detective — Visual Privacy & Geolocation Audit",
    subtitle: "Strip EXIF/GPS bytes client-side, geolocate raw pixels with GeoCLIP ViT-L/14 on a zero-network vector map, and audit exposed visual clues with optional Qwen3.5-0.8B.",
    href: "showcases/geo-detective/",
    meta: "GeoCLIP + Qwen3.5-0.8B · ~208 MB WASM",
    keywords: [
      "geo",
      "geoclip",
      "geolocation",
      "exif",
      "gps",
      "privacy",
      "stripper",
      "map",
      "radar",
      "osint",
      "qwen3.5",
      "vlm",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:voice-director",
    kind: "showcase",
    title: "Voice Director — Screenplay Cue-Sheet & Zero-Shot Voice Cloning",
    subtitle: "Draft screenplay cues on CPU with Kitten TTS 2 Pico, trim reference clips with Silero VAD, clone expressive takes via Chatterbox Turbo WebGPU, and export .wav + .srt.",
    href: "showcases/voice-director/",
    meta: "Chatterbox Turbo + Kitten Pico + Silero VAD · WebGPU + CPU WASM",
    keywords: [
      "voice",
      "director",
      "dub",
      "cloning",
      "chatterbox",
      "kitten",
      "pico",
      "tts",
      "screenplay",
      "audiobook",
      "cue sheet",
      "srt",
      "wav",
      "silero vad",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:beat-grid",
    kind: "showcase",
    title: "Beat Grid & Loop Slicer — Neural Beat Tracker, 4×4 MPC Slicer & Quantized MIDI",
    subtitle: "Detect exact beats, bar-1 downbeats, BPM, and meter with Beat This!, chop 4×4 MPC loop pads, quantize Basic Pitch polyphonic MIDI, and export .WAV, .MID, and cue .JSON.",
    href: "showcases/beat-grid/",
    meta: "Beat This! + Basic Pitch · ~191.2 MB",
    keywords: [
      "beat grid",
      "beat this",
      "beat tracking",
      "downbeat",
      "bpm",
      "tempo",
      "loop slicer",
      "mpc",
      "pads",
      "basic pitch",
      "midi",
      "quantize",
      "metronome",
      "wav",
      "beats",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:forecast-lab",
    kind: "showcase",
    title: "Time-Series Forecast Lab — 3-Model Neural Forecasting Workbench",
    subtitle: "Sculpt points directly on 512-step time series and benchmark Mistral Timestral-5M quantiles, IBM Granite PatchTST, and IBM Granite PatchTSMixer across 96 steps locally.",
    href: "showcases/forecast-lab/",
    meta: "Timestral-5M + PatchTST + PatchTSMixer · ~22.3 MB",
    keywords: [
      "forecast",
      "time series",
      "timestral",
      "patchtst",
      "patchtsmixer",
      "granite",
      "mistral",
      "quantiles",
      "walk-forward",
      "anomaly",
      "backtest",
      "csv",
      "workflows",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:pano-stitch",
    kind: "showcase",
    title: "Panorama & Stitch Studio — Neural Feature Matching & Homography Workbench",
    subtitle: "Stitch 2–4 overlapping photos locally with ALIKED + LightGlue, 8-DOF RANSAC homographies, IAT exposure leveling, interactive seam modes, and PNG/WebP/JSON export.",
    href: "showcases/pano-stitch/",
    meta: "ALIKED + LightGlue + IAT · ~51.4 MB",
    keywords: [
      "panorama",
      "stitch",
      "aliked",
      "lightglue",
      "homography",
      "ransac",
      "keypoints",
      "correspondence",
      "iat",
      "exposure",
      "feather",
      "seam",
      "vision",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:ink-color",
    kind: "showcase",
    title: "Colorize & Manga Ink Studio",
    subtitle: "Colorize vintage B&W photos with DDColor Split Wipe & Lab sepia grading, or ink manga panels with Informative Drawings, AnimeGANv2 Hayao cel paint, and 45-degree halftone screentones.",
    href: "showcases/ink-color/",
    meta: "DDColor + Line-Art + Hayao · ~25–155 MB",
    keywords: [
      "colorize",
      "ddcolor",
      "vintage",
      "black and white",
      "sepia",
      "manga",
      "ink",
      "lineart",
      "informative drawings",
      "animegan",
      "hayao",
      "cel paint",
      "screentone",
      "halftone",
      "coloring book",
      "split wipe",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:wardrobe-lab",
    kind: "showcase",
    title: "Wardrobe & Outfit Stylist — OKLCH Garment Recoloring & Style Radar",
    subtitle: "Segment 18 clothing zones with SegFormer-B0 Clothes (4.4 MB), recolor fabrics in OKLCH while locking skin/background, and track live Marqo-FashionSigLIP style shifts.",
    href: "showcases/wardrobe-lab/",
    meta: "SegFormer-B0 + Marqo-FashionSigLIP · 4.4 MB Core",
    keywords: [
      "wardrobe",
      "outfit",
      "stylist",
      "fashion",
      "clothes",
      "segformer",
      "fashionsiglip",
      "oklch",
      "recolor",
      "capsule",
      "monochrome",
      "lookbook",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:prosody-coach",
    kind: "showcase",
    title: "Subtext & Prosody Coach — What You Said vs. How You Sounded",
    subtitle: "Score tone, sarcasm, arousal, laughter, and speech rate with Pipecat Voice Reader, track pauses with Silero VAD, transcribe with Moonshine Tiny, and export coaching reports.",
    href: "showcases/prosody-coach/",
    meta: "Pipecat Voice Reader + Silero VAD + Moonshine Tiny · ~83.8 MB CPU WASM",
    keywords: [
      "prosody",
      "subtext",
      "tone",
      "sarcasm",
      "coach",
      "pipecat",
      "voice reader",
      "arousal",
      "valence",
      "speech rate",
      "laughter",
      "moonshine",
      "silero vad",
      "delivery",
      "presentation",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:street-blur",
    kind: "showcase",
    title: "Street & Dashcam Privacy Blur — RF-DETR + PP-OCRv6 + YuNet Redactor",
    subtitle: "Detect and mosaic/blur license plates, house numbers, street signs, vehicles, and bystander faces locally with zero-EXIF PNG/WebP and audit JSON export.",
    href: "showcases/street-blur/",
    meta: "RF-DETR + PP-OCRv6 + YuNet · ~56.4 MB",
    keywords: [
      "license plate",
      "dashcam",
      "privacy blur",
      "street blur",
      "rf-detr",
      "pp-ocrv6",
      "yunet",
      "redact",
      "mosaic",
      "exif",
      "face blur",
      "security",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:read-along",
    kind: "showcase",
    title: "Read-Along & Karaoke TTS Studio",
    subtitle: "Synthesize local 24 kHz speech with Phonon-31M or Kokoro-82M Timestamped, highlight words live with CSS.highlights, click any word to seek, and export .wav + karaoke .vtt.",
    href: "showcases/read-along/",
    meta: "Phonon-31M + Kokoro-82M Timestamped · WebGPU + CPU WASM",
    keywords: [
      "read along",
      "karaoke",
      "tts",
      "phonon",
      "kokoro",
      "timestamped",
      "speech",
      "highlight",
      "css highlights",
      "reading ruler",
      "dyslexia",
      "bionic",
      "vtt",
      "wav",
      "audiobook",
      "signature",
    ],
  }),
  Object.freeze({
    id: "showcase:imagine-studio",
    kind: "showcase",
    title: "Imagine Studio — Emoji & Compact Text-to-Image Studio",
    subtitle: "Synthesize 16x16 Slack-moji decals (Tessera, CC BY-NC 4.0) and 512x512 visuals (MiniT2I, MIT) locally with U-2-Netp transparent sticker cutout and PNG / WebP / SVG / .ICO / JSON recipe export.",
    href: "showcases/imagine-studio/",
    meta: "Tessera + MiniT2I + U-2-Netp · WebGPU & CPU WASM",
    keywords: ["imagine", "emoji", "slack-moji", "text to image", "t2i", "minit2i", "tessera", "sticker", "cutout", "u2net", "favicon", "ico", "svg", "decal", "signature"],
  }),
  Object.freeze({
    id: "showcase:upscale-lab",
    kind: "showcase",
    title: "4× Upscale, Deblur & Rescue Darkroom",
    subtitle: "Chain NAFNet deblur and SCUNet denoise into tiled 4× APISR (6.5 MB, GPL-3.0) vs Real-ESRGAN (67 MB) with a 4× magnifying split-wipe loupe and live PSNR/SSIM metrics.",
    href: "showcases/upscale-lab/",
    meta: "4× APISR + ESRGAN + NAFNet + SCUNet · 6.5 MB start",
    keywords: ["upscale", "super resolution", "4x", "apisr", "real-esrgan", "nafnet", "deblur", "scunet", "denoise", "darkroom", "loupe", "psnr", "ssim", "restoration", "signature"],
  }),
  Object.freeze({
    id: "showcase:sports-coach",
    kind: "showcase",
    title: "Sports Form Coach — Multi-Athlete Pose & Optical Flow Analyzer",
    subtitle: "Multi-athlete 17-keypoint skeletons (RTMO-s + MoveNet 30 fps), live knee/hip/elbow joint protractors, L/R symmetry diffs, RAFT velocity arrows, and PNG/CSV/JSON exports.",
    href: "showcases/sports-coach/",
    meta: "RTMO-s + MoveNet + RAFT · CPU WASM",
    keywords: ["sports coach", "multi-athlete", "rtmo", "movenet", "multipose", "pose estimation", "biomechanics", "joint angle", "protractor", "symmetry", "raft", "optical flow", "velocity", "signature"],
  }),
  Object.freeze({
    id: "showcase:live-captions",
    kind: "showcase",
    title: "Live Diarizer & 88-Language Punctuator",
    subtitle: "Multi-speaker Nemotron-3 diarization timeline, Moonshine Tiny ASR, Horizon-Labs 88-language punctuation & truecasing diff, talk-time analytics, and .SRT/.VTT/.MD/.JSON export.",
    href: "showcases/live-captions/",
    meta: "Nemotron-3 + Horizon-Labs + Moonshine · ~414.2 MB CPU WASM",
    keywords: ["live captions", "diarization", "nemotron", "speaker timeline", "punctuation", "truecasing", "horizon labs", "modernbert", "moonshine", "subtitles", "srt", "vtt", "transcript diff", "88 languages", "signature"],
  }),
  Object.freeze({
    id: "showcase:arch-arena",
    kind: "showcase",
    title: "Pocket Architecture Arena — Mamba-2, 1-Bit & Compact Transformers",
    subtitle: "Race Granite 4.0-H Mamba-2, Bonsai 1.7B 1-Bit q1, Baguettotron 80L Llama, and MNN-Pocket 0.3B live in isolated workers with TTFT, tok/s, JSON schema grading, SVG telemetry charts, and word diff.",
    href: "showcases/arch-arena/",
    meta: "Mamba-2 · 1-Bit q1 · WebGPU + CPU WASM",
    keywords: ["arena", "mamba", "granite", "bonsai", "1-bit", "q1", "baguettotron", "mnn-pocket", "qwen3", "benchmark", "ttft", "throughput", "json", "diff", "signature"],
  }),
  Object.freeze({
    id: "showcase:rl-arcade",
    kind: "showcase",
    title: "Neural RL Policy Sandbox — Decision Transformer Hopper",
    subtitle: "Steer a real 6-DOF 2D Hopper physics loop with a 4.6 MB Decision Transformer in CPU WASM, compare High-RTG vs Low-RTG policies, and export CSV/SVG/JSON telemetry.",
    href: "showcases/rl-arcade/",
    meta: "Decision Transformer · 4.6 MB CPU WASM",
    keywords: ["rl", "reinforcement learning", "decision transformer", "hopper", "physics", "sandbox", "arcade", "return to go", "rtg", "torque", "policy", "mujoco", "gym", "signature"],
  }),
  Object.freeze({
    id: "showcase:omni-desk",
    kind: "showcase",
    title: "Multimodal Omni Desk — Gemma 4 E2B Local Text, Vision & Audio Assistant",
    subtitle: "Unified on-device WebGPU assistant fusing text chat, annotated image VQA, and native 16 kHz audio/mic understanding in a single Gemma 4 E2B model with modality token telemetry and OWASP-safe export.",
    href: "showcases/omni-desk/",
    meta: "Gemma 4 E2B · ~2.60 GB WebGPU",
    keywords: ["gemma 4", "gemma-4-e2b", "multimodal", "omni", "omni desk", "vision", "vqa", "audio", "voice", "microphone", "thinking", "webgpu", "workflows", "signature"],
  }),
  Object.freeze({
    id: "showcase:speech-llm",
    kind: "showcase",
    title: "Speech-to-Text Conversational LLM — Direct Audio-to-LLM Workbench",
    subtitle: "Feed raw 16 kHz speech directly into Ultravox v0.5 Llama-3.2-1B without an intermediate ASR step for Q&A, prosody reads, action-item JSON, and acoustic-vs-intent audits.",
    href: "showcases/speech-llm/",
    meta: "Ultravox v0.5 Llama-3.2-1B + Silero VAD · WebGPU 4.3.2",
    keywords: ["speech llm", "audio llm", "ultravox", "voice native", "direct audio", "conversational speech", "prosody", "spectrogram", "action items json", "acoustic vs intent", "silero vad", "webgpu", "audio-text-to-text", "signature"],
  }),
  Object.freeze({
    id: "showcase:global-ocr",
    kind: "showcase",
    title: "Global Script & Multi-Orientation OCR Workbench",
    subtitle: "Auto-deskew 0°/90°/180°/270° scans with PP-LCNet (6.8 MB WASM) and extract Latin, CJK, Arabic RTL, Cyrillic, Devanagari, tables & math locally via LightOnOCR-2-1B WebGPU.",
    href: "showcases/global-ocr/",
    meta: "PP-LCNet + LightOnOCR-2-1B · WebGPU + CPU Fallback",
    keywords: ["ocr", "global", "script", "multilingual", "deskew", "orientation", "rotation", "pplcnet", "lightonocr", "arabic", "rtl", "cjk", "japanese", "cyrillic", "devanagari", "tables", "markdown", "signature"],
  }),
  Object.freeze({
    id: "showcase:ai-firewall",
    kind: "showcase",
    title: "Local AI Safety & Privacy Firewall — Pre-Inference Security Gateway",
    subtitle: "Screen prompts, RAG chunks, and tool payloads locally with Horizon Prompt Injection Guard, ZLM v1 Moderation Edge, and BERT-Small 49-Label PII + secret redaction.",
    href: "showcases/ai-firewall/",
    meta: "Horizon + ZLM v6 + BERT-PII · ~518.5 MB",
    keywords: ["ai firewall", "prompt injection", "jailbreak", "rag poisoning", "content moderation", "zlm", "pii", "privacy", "redaction", "api key", "security", "guardrail", "owasp", "signature"],
  }),
  Object.freeze({
    id: "showcase:code-architect",
    kind: "showcase",
    title: "Local Code Architect & Secret Scanner — Semantic Search, Redaction & PR Review",
    subtitle: "Index multi-file PR diffs semantically with Jina Code Embeddings, scrub secrets & PII with BERT-Small + deterministic rules, and stream grounded local PR reviews with MNN-Pocket 0.3B.",
    href: "showcases/code-architect/",
    meta: "Jina Code + BERT-PII + MNN-Pocket · ~559.3 MB",
    keywords: ["code architect", "code review", "pr diff", "secret scanner", "api key", "stripe", "jwt", "jina code embeddings", "semantic code search", "mnn-pocket", "bert-small-pii", "redaction", "patch", "owasp", "signature"],
  }),
  Object.freeze({
    id: "showcase:browser-agent",
    kind: "showcase",
    title: "Tool-Calling Agent & Prompt-Injection Sandbox — Dual-Gate Local AI Agent",
    subtitle: "Toggle Shield ON vs OFF to watch Horizon Prompt Injection Guard defend Qwen3.5-0.8B (WebGPU) with MNN-Pocket-0.3B (CPU WASM fallback) against direct and indirect prompt injections across zero-eval browser tools.",
    href: "showcases/browser-agent/",
    meta: "Horizon Shield + Qwen3.5 / MNN · WebGPU + CPU WASM",
    keywords: ["agent", "tool calling", "prompt injection", "indirect injection", "sandbox", "horizon shield", "qwen3.5", "mnn-pocket", "jailbreak", "owasp", "trace graph", "workflows", "signature"],
  }),
  Object.freeze({
    id: "showcase:chart-digitizer",
    kind: "showcase",
    title: "Chart-to-CSV & Live SVG Re-Plotter",
    subtitle: "Digitize bar, grouped-bar, line & donut charts locally with PP-OCRv5 Mobile (21.5 MB CPU WASM) + pixel geometry + Qwen3.5-0.8B WebGPU into editable tables, live vector SVGs & OWASP-safe CSV.",
    href: "showcases/chart-digitizer/",
    meta: "PP-OCRv5 + Qwen3.5-0.8B · CPU WASM + WebGPU",
    keywords: ["chart", "digitizer", "csv", "svg", "replot", "plot", "graph", "bar chart", "line chart", "donut", "pie", "ocr", "pp-ocrv5", "qwen3.5", "vlm", "vision", "signature"],
  }),
]);

/** Primary site destinations (always searchable immediately). */
export const HUB_DESTINATIONS = Object.freeze([
  Object.freeze({
    id: "hub:showcases",
    kind: "hub",
    title: "Visual Showcases & /lib/ Primitives",
    subtitle: "Outcome-driven flagship browser AI apps and reusable vanilla ES-module primitives.",
    href: "showcases/",
    meta: "Hub",
    keywords: ["showcases", "apps", "gallery", "primitives", "lib"],
  }),
  Object.freeze({
    id: "hub:explore",
    kind: "hub",
    title: "Explore Models by Intent",
    subtitle: "Hybrid lexical + semantic browser model explorer with modality & size facets.",
    href: "explore/",
    meta: "Hub",
    keywords: ["models", "explore", "search", "intent", "catalogue", "directory"],
  }),
  Object.freeze({
    id: "hub:workflows",
    kind: "hub",
    title: "Multi-Model Workflows",
    subtitle: "Chained browser AI pipelines across audio, vision, OCR, search, and text.",
    href: "workflows/",
    meta: "Hub",
    keywords: ["workflows", "pipelines", "multi-model", "chain"],
  }),
  Object.freeze({
    id: "hub:compare",
    kind: "hub",
    title: "Model Compare Arena",
    subtitle: "Run and benchmark browser AI models side-by-side locally.",
    href: "compare/",
    meta: "Hub",
    keywords: ["compare", "arena", "benchmark", "side by side"],
  }),
  Object.freeze({
    id: "hub:storage",
    kind: "hub",
    title: "Downloaded Models & Storage",
    subtitle: "Inspect, verify, and clear locally cached Web AI weights in Cache Storage & OPFS.",
    href: "storage/",
    meta: "Hub",
    keywords: ["storage", "cache", "downloaded", "clear", "quota", "opfs"],
  }),
  Object.freeze({
    id: "hub:builtin-ai",
    kind: "hub",
    title: "Chrome Built-in AI",
    subtitle: "0 MB browser-native Prompt, Summarizer, Translator, and Language Detector APIs.",
    href: "builtin-ai/",
    meta: "0 MB · Native",
    keywords: ["chrome", "built-in", "gemini nano", "prompt api", "translator", "summarizer"],
  }),
  Object.freeze({
    id: "hub:architecture",
    kind: "hub",
    title: "Behind the Scenes: Architecture",
    subtitle: "How local workers, cache integrity, COOP/COEP, and zero-server inference work.",
    href: "architecture/",
    meta: "Docs",
    keywords: ["architecture", "workers", "service worker", "coep", "webgpu", "wasm"],
  }),
  Object.freeze({
    id: "hub:newsletter",
    kind: "hub",
    title: "Weekly Newsletter & Demo Ideas",
    subtitle: "Subscribe to the automated weekly visual dispatch or email Paul an idea.",
    href: "newsletter/",
    meta: "Dispatch",
    keywords: ["newsletter", "mailing list", "digest", "subscribe", "ideas", "email"],
  }),
]);

const KIND_LABELS = Object.freeze({
  showcase: "Showcase",
  model: "Model",
  workflow: "Workflow",
  hub: "Hub",
});

/**
 * Normalize a relative or site-root prefix (e.g. "", "./", "../", "../../", "/web-ai-showcase/").
 * Rejects external origins, protocol schemes, and protocol-relative strings.
 */
export function normalizeRootPrefix(rootPrefix = "") {
  if (typeof rootPrefix !== "string") return "";
  const trimmed = rootPrefix.trim();
  if (!trimmed || trimmed === ".") return "";
  if (/^[a-z][a-z\d+.-]*:/i.test(trimmed) || /^[\\/]{2}/.test(trimmed) || trimmed.includes("\\")) {
    return "";
  }
  return trimmed.endsWith("/") ? trimmed : `${trimmed}/`;
}

/**
 * Resolve a site-root-relative path against `rootPrefix` and verify it via lib/safe-url.js.
 * Returns a safe relative href string or null if invalid/unsafe.
 */
export function resolvePaletteHref(relativePath, rootPrefix = "", base) {
  if (typeof relativePath !== "string") return null;
  const raw = relativePath.trim();
  if (!raw) return null;
  if (/^[a-z][a-z\d+.-]*:/i.test(raw) || /^[\\/]{2}/.test(raw) || raw.includes("\\")) return null;
  const cleanRel = raw.replace(/^\/+/, "");
  const prefix = normalizeRootPrefix(rootPrefix);
  const joined = `${prefix}${cleanRel}`;
  const resolvedBase = base ??
    (typeof document !== "undefined" && document.baseURI ? document.baseURI : "https://webai.show/");
  const verified = safeSourceHref(joined, resolvedBase);
  if (!verified) return null;
  try {
    if (new URL(verified).origin !== new URL(resolvedBase).origin) return null;
  } catch {
    return null;
  }
  return joined;
}

/** Normalize one `models.json` record into a command-palette item (built models only). */
export function normalizeModelItem(model) {
  if (!model || typeof model !== "object" || model.status !== "built") return null;
  const slug = typeof model.slug === "string" ? model.slug.trim() : "";
  if (!slug || !/^[a-z0-9][a-z0-9._-]*$/i.test(slug)) return null;
  const metaBits = [];
  if (model.backend) metaBits.push(String(model.backend).toUpperCase());
  if (Number.isFinite(model.sizeMB) && model.sizeMB > 0) metaBits.push(`${model.sizeMB} MB`);
  return {
    id: `model:${slug}`,
    kind: "model",
    title: String(model.name || slug),
    subtitle: String(model.blurb || model.unlocks || model.task || ""),
    href: `models/${slug}/`,
    meta: metaBits.join(" · "),
    keywords: [slug, model.hfId, model.task, model.modality, model.runtime, model.dtype, model.family, model.unlocks]
      .filter((v) => typeof v === "string" && v.trim()),
  };
}

/** Normalize one `workflows/workflows.json` entry into a command-palette item. */
export function normalizeWorkflowItem(workflow) {
  if (!workflow || typeof workflow !== "object") return null;
  const slug = typeof workflow.slug === "string" ? workflow.slug.trim() : "";
  const rawHref = typeof workflow.href === "string" ? workflow.href.trim() : "";
  if (!rawHref || /^[a-z][a-z\d+.-]*:/i.test(rawHref) || /^[\\/]{2}/.test(rawHref) || rawHref.includes("\\")) {
    return null;
  }
  // workflows.json stores hrefs relative to /workflows/ (e.g. "../models/<slug>/multi-model/").
  const siteRel = rawHref.replace(/^(?:\.\.\/)+/, "").replace(/^\/+/, "");
  if (!siteRel || siteRel.includes("..")) return null;
  const metaBits = [];
  if (workflow.category) metaBits.push(String(workflow.category).split(" ")[0]);
  if (Number.isFinite(workflow.sizeMB) && workflow.sizeMB > 0) metaBits.push(`${workflow.sizeMB} MB`);
  return {
    id: `workflow:${slug || siteRel}`,
    kind: "workflow",
    title: String(workflow.title || workflow.modelName || slug),
    subtitle: String(workflow.description || workflow.modelName || ""),
    href: siteRel,
    meta: metaBits.join(" · "),
    keywords: [slug, workflow.modelName, workflow.category, workflow.modality, workflow.task, workflow.backend]
      .filter((v) => typeof v === "string" && v.trim()),
  };
}

function tokenizeQuery(query) {
  return String(query || "")
    .toLowerCase()
    .trim()
    .split(/[^a-z0-9.+_-]+/)
    .filter(Boolean);
}

const KIND_PRIORITY = Object.freeze({
  showcase: 12,
  hub: 6,
  model: 4,
  workflow: 0,
});

function scoreItem(item, tokens, fullQuery) {
  const title = item.title.toLowerCase();
  const subtitle = (item.subtitle || "").toLowerCase();
  const meta = (item.meta || "").toLowerCase();
  const keywords = (item.keywords || []).join(" ").toLowerCase();
  const haystack = `${title} ${keywords} ${subtitle} ${meta} ${item.id.toLowerCase()}`;

  for (const tok of tokens) {
    if (!haystack.includes(tok)) return -1;
  }

  let score = KIND_PRIORITY[item.kind] ?? 0;
  if (title === fullQuery) score += 120;
  else if (title.startsWith(fullQuery)) score += 70;
  else if (title.includes(fullQuery)) score += 45;

  for (const tok of tokens) {
    if (title === tok) score += 40;
    else if (title.startsWith(tok)) score += 26;
    else if (title.includes(` ${tok}`) || title.includes(`-${tok}`) || title.includes(`(${tok}`)) score += 20;
    else if (title.includes(tok)) score += 14;
    if (keywords.includes(tok)) score += 10;
    if (subtitle.includes(tok)) score += 4;
  }
  return score;
}

/**
 * Filter and rank command-palette items for `query`.
 * Empty query returns curated showcases, hub destinations, and a handful of lightweight models.
 */
export function filterPaletteItems(items, query, { limit = 24 } = {}) {
  const list = Array.isArray(items) ? items : [];
  const fullQuery = String(query || "").toLowerCase().trim();
  const tokens = tokenizeQuery(fullQuery);

  if (tokens.length === 0) {
    const showcases = list.filter((it) => it.kind === "showcase");
    const hubs = list.filter((it) => it.kind === "hub");
    const models = list.filter((it) => it.kind === "model");
    const cap = Math.max(0, limit);
    const hubQuota = Math.min(hubs.length, Math.max(cap > 1 ? 1 : 0, Math.min(6, Math.floor(cap / 3))));
    const modelQuota = Math.min(models.length, Math.max(0, Math.min(4, cap - hubQuota - (showcases.length ? 1 : 0))));
    const showcaseQuota = Math.max(0, cap - hubQuota - modelQuota);
    const featured = [
      ...showcases.slice(0, showcaseQuota),
      ...hubs.slice(0, hubQuota),
      ...models.slice(0, modelQuota),
    ].slice(0, cap);
    return {
      total: showcases.length + hubs.length + Math.min(models.length, 6),
      items: featured,
    };
  }

  const scored = [];
  for (let i = 0; i < list.length; i++) {
    const item = list[i];
    const score = scoreItem(item, tokens, fullQuery);
    if (score >= 0) scored.push({ item, score, index: i });
  }
  scored.sort((a, b) => (b.score - a.score) || a.item.title.localeCompare(b.item.title) || (a.index - b.index));
  return {
    total: scored.length,
    items: scored.slice(0, limit).map((entry) => entry.item),
  };
}

const EDITABLE_SELECTOR =
  'input, textarea, select, [contenteditable=""], [contenteditable="true"], [contenteditable="plaintext-only"]';

/** Return true when `target` is a text/form input or contenteditable surface. */
export function isEditableTarget(target) {
  if (!target || typeof target !== "object") return false;
  if (typeof target.getAttribute === "function") {
    const ce = target.getAttribute("contenteditable");
    if (ce === "false") return false;
    if (ce === "" || ce === "true" || ce === "plaintext-only") return true;
  }
  if (target.isContentEditable === true) return true;
  const tag = String(target.tagName || "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (typeof target.closest === "function") {
    if (target.closest(EDITABLE_SELECTOR)) return true;
  }
  return false;
}

/**
 * Decide whether a keydown event should open/toggle the command palette.
 * - ⌘K / Ctrl+K (no Alt): always triggers ("toggle").
 * - Bare `/` (no Ctrl/Meta/Alt): triggers ("open") ONLY outside inputs/textareas/selects/contenteditable.
 */
export function shouldTriggerPaletteShortcut(event) {
  if (!event || event.defaultPrevented || event.isComposing) return null;
  const key = String(event.key || "");
  if ((event.metaKey || event.ctrlKey) && !event.altKey && key.toLowerCase() === "k") {
    return "toggle";
  }
  const actualTarget = typeof event.composedPath === "function"
    ? (event.composedPath()[0] ?? event.target)
    : event.target;
  if (
    key === "/" &&
    !event.metaKey &&
    !event.ctrlKey &&
    !event.altKey &&
    !isEditableTarget(actualTarget)
  ) {
    return "open";
  }
  return null;
}

/** Step active listbox index cleanly for ArrowDown, ArrowUp, Home, and End. */
export function stepActiveIndex(current, key, length) {
  if (!Number.isInteger(length) || length <= 0) return -1;
  switch (key) {
    case "ArrowDown":
      return current < 0 ? 0 : (current + 1) % length;
    case "ArrowUp":
      return current <= 0 ? length - 1 : current - 1;
    case "Home":
      return 0;
    case "End":
      return length - 1;
    default:
      return current;
  }
}

/** Feature-detect declarative `<dialog closedby="any">` support. */
export function supportsClosedBy(proto = globalThis.HTMLDialogElement?.prototype) {
  return Boolean(proto && "closedBy" in proto);
}

/**
 * Safari/Firefox light-dismiss fallback for `<dialog closedby="any">`
 * (per modern-web-guidance: light-dismiss-a-dialog).
 * Returns a cleanup function removing the listener.
 */
export function attachDialogBackdropFallback(dialog) {
  if (!dialog || typeof dialog.addEventListener !== "function") return () => {};
  const onClick = (event) => {
    if (event.target !== dialog) return;
    // Ignore keyboard-synthesized clicks (e.g. Enter/Space) which have 0,0 coordinates.
    if (event.clientX === 0 && event.clientY === 0) return;
    const rect = dialog.getBoundingClientRect();
    const insideDialog =
      rect.top <= event.clientY &&
      event.clientY <= rect.top + rect.height &&
      rect.left <= event.clientX &&
      event.clientX <= rect.left + rect.width;
    if (!insideDialog) dialog.close();
  };
  dialog.addEventListener("click", onClick);
  return () => dialog.removeEventListener?.("click", onClick);
}

/**
 * Mount the global ⌘K Command Palette `<dialog class="cmd-palette" closedby="any">`.
 * Safe to call once per page (returns existing controller if already mounted for the same document).
 */
export function mountCommandPalette({
  rootPrefix = "",
  triggers = [],
  fetchImpl = globalThis.fetch,
  baseHref,
  onNavigate,
} = {}) {
  if (typeof document === "undefined" || !document.body) {
    return {
      dialog: null,
      open: () => {},
      close: () => {},
      toggle: () => {},
      destroy: () => {},
    };
  }

  const prefix = normalizeRootPrefix(rootPrefix);
  const existing = document.getElementById("webai-cmd-palette");
  if (existing && existing.__webaiPaletteController) {
    for (const trigger of triggers) {
      if (trigger && typeof trigger.addEventListener === "function") {
        trigger.addEventListener("click", () => existing.__webaiPaletteController.open());
      }
    }
    return existing.__webaiPaletteController;
  }

  const dialog = document.createElement("dialog");
  dialog.id = "webai-cmd-palette";
  dialog.className = "cmd-palette";
  dialog.setAttribute("closedby", "any");
  dialog.setAttribute("aria-label", "Search models, showcases, and workflows");

  const header = document.createElement("div");
  header.className = "cmd-header";

  const input = document.createElement("input");
  input.id = "webai-cmd-input";
  input.className = "cmd-input";
  input.type = "search";
  input.autocomplete = "off";
  input.spellcheck = false;
  input.placeholder = "Search models, showcases, workflows…";
  input.setAttribute("aria-label", "Search models, showcases, and workflows");
  input.setAttribute("role", "combobox");
  input.setAttribute("aria-autocomplete", "list");
  input.setAttribute("aria-expanded", "false");
  input.setAttribute("aria-controls", "webai-cmd-listbox");

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "secondary cmd-close";
  closeBtn.textContent = "Esc";
  closeBtn.setAttribute("aria-label", "Close search palette");

  header.append(input, closeBtn);

  const statusEl = document.createElement("p");
  statusEl.className = "cmd-status";
  statusEl.setAttribute("role", "status");
  statusEl.setAttribute("aria-live", "polite");
  statusEl.setAttribute("aria-atomic", "true");

  const listEl = document.createElement("ul");
  listEl.id = "webai-cmd-listbox";
  listEl.className = "cmd-results";
  listEl.setAttribute("role", "listbox");
  listEl.setAttribute("aria-label", "Search results");

  const footer = document.createElement("div");
  footer.className = "cmd-footer";
  const hintLeft = document.createElement("span");
  hintLeft.textContent = "↑↓ Navigate · ↵ Open · Esc Close";
  const hintRight = document.createElement("span");
  hintRight.textContent = "⌘K / Ctrl+K";
  footer.append(hintLeft, hintRight);

  dialog.append(header, statusEl, listEl, footer);
  document.body.append(dialog);

  const baseItems = [...SIGNATURE_SHOWCASES, ...HUB_DESTINATIONS];
  let allItems = [...baseItems];
  let visibleItems = [];
  let activeIndex = -1;
  let loadState = "idle"; // "idle" | "loading" | "loaded" | "partial"
  let loadPromise = null;
  let lastFocused = null;
  let destroyed = false;

  function updateActiveOption(nextIndex, { scroll = true } = {}) {
    const optionEls = [...listEl.querySelectorAll(".cmd-option")];
    activeIndex = optionEls.length > 0 && nextIndex >= 0 && nextIndex < optionEls.length
      ? nextIndex
      : -1;

    for (let i = 0; i < optionEls.length; i++) {
      optionEls[i].setAttribute("aria-selected", i === activeIndex ? "true" : "false");
    }
    if (activeIndex >= 0) {
      const activeEl = optionEls[activeIndex];
      input.setAttribute("aria-activedescendant", activeEl.id);
      if (scroll && typeof activeEl.scrollIntoView === "function") {
        activeEl.scrollIntoView({ block: "nearest" });
      }
    } else {
      input.removeAttribute("aria-activedescendant");
    }
  }

  function renderResults() {
    const query = input.value;
    const { total, items } = filterPaletteItems(allItems, query, { limit: 24 });
    visibleItems = [];
    const frag = document.createDocumentFragment();

    for (const item of items) {
      const safeHref = resolvePaletteHref(item.href, prefix, baseHref);
      if (!safeHref) continue;
      const optIndex = visibleItems.length;
      visibleItems.push({ ...item, resolvedHref: safeHref });

      const li = document.createElement("li");
      li.id = `webai-cmd-opt-${optIndex}`;
      li.className = "cmd-option";
      li.setAttribute("role", "option");
      li.setAttribute("aria-selected", optIndex === 0 ? "true" : "false");

      const link = document.createElement("a");
      link.className = "cmd-link";
      link.href = safeHref;
      link.tabIndex = -1;
      link.addEventListener("click", (event) => {
        if (typeof onNavigate === "function") {
          onNavigate(safeHref, visibleItems[optIndex], event);
        }
        if (dialog.open) dialog.close();
      });

      const main = document.createElement("span");
      main.className = "cmd-main";
      const titleEl = document.createElement("span");
      titleEl.className = "cmd-title";
      titleEl.textContent = item.title;
      main.append(titleEl);

      if (item.subtitle) {
        const subEl = document.createElement("span");
        subEl.className = "cmd-sub";
        subEl.textContent = item.subtitle;
        main.append(subEl);
      }

      const aside = document.createElement("span");
      aside.className = "cmd-aside";
      const kindEl = document.createElement("span");
      kindEl.className = "cmd-kind";
      kindEl.dataset.kind = item.kind;
      kindEl.textContent = KIND_LABELS[item.kind] || item.kind;
      aside.append(kindEl);

      if (item.meta) {
        const metaEl = document.createElement("span");
        metaEl.className = "cmd-meta";
        metaEl.textContent = item.meta;
        aside.append(metaEl);
      }

      link.append(main, aside);
      li.append(link);
      li.addEventListener("pointermove", () => {
        if (activeIndex !== optIndex) updateActiveOption(optIndex, { scroll: false });
      });
      frag.append(li);
    }

    if (visibleItems.length === 0) {
      const empty = document.createElement("li");
      empty.className = "cmd-empty";
      empty.setAttribute("role", "presentation");
      empty.textContent = "No matching demos. Try a task like depth, ocr, speech, chat, or cutout.";
      frag.append(empty);
    }

    listEl.replaceChildren(frag);
    updateActiveOption(visibleItems.length > 0 ? 0 : -1, { scroll: false });

    const trimmed = query.trim();
    const partialNote = loadState === "partial" ? " (some catalogue files unavailable offline)" : "";
    if (loadState === "loading") {
      statusEl.textContent = trimmed
        ? `Searching… (${total} instant match${total === 1 ? "" : "es"} while loading full catalogue)`
        : "Loading models & workflows… curated showcases ready below.";
    } else if (!trimmed) {
      const counts = allItems.reduce(
        (acc, it) => {
          acc[it.kind] = (acc[it.kind] || 0) + 1;
          return acc;
        },
        {},
      );
      statusEl.textContent =
        `${counts.showcase || 0} showcases · ${counts.model || 0} built models · ${counts.workflow || 0} workflows${partialNote}`;
    } else {
      statusEl.textContent = total === 0
        ? `No results for "${trimmed}".${partialNote}`
        : `Showing ${visibleItems.length} of ${total} result${total === 1 ? "" : "s"} for "${trimmed}".${partialNote}`;
    }
  }

  async function ensureDataLoaded() {
    if (loadState === "loaded") return;
    if (loadPromise) return loadPromise;
    if (typeof fetchImpl !== "function") {
      loadState = "partial";
      renderResults();
      return;
    }

    loadState = "loading";
    renderResults();

    const fetchJson = async (rel) => {
      const url = resolvePaletteHref(rel, prefix, baseHref);
      if (!url) throw new Error(`Invalid URL: ${rel}`);
      const res = await fetchImpl(url);
      if (!res || !res.ok) throw new Error(`HTTP ${res?.status ?? "error"} for ${rel}`);
      return res.json();
    };

    loadPromise = Promise.allSettled([
      fetchJson("models.json"),
      fetchJson("workflows/workflows.json"),
    ]).then(([modelsRes, workflowsRes]) => {
      if (destroyed) return;
      const nextItems = [...baseItems];
      let failures = 0;

      if (modelsRes.status === "fulfilled" && Array.isArray(modelsRes.value?.models)) {
        for (const m of modelsRes.value.models) {
          const item = normalizeModelItem(m);
          if (item) nextItems.push(item);
        }
      } else {
        failures++;
      }

      if (workflowsRes.status === "fulfilled" && Array.isArray(workflowsRes.value?.workflows)) {
        for (const w of workflowsRes.value.workflows) {
          const item = normalizeWorkflowItem(w);
          if (item) nextItems.push(item);
        }
      } else {
        failures++;
      }

      allItems = nextItems;
      loadState = failures === 0 ? "loaded" : "partial";
      loadPromise = null;
      if (dialog.open) renderResults();
    });

    return loadPromise;
  }

  function open() {
    if (destroyed) return;
    if (!dialog.open) {
      lastFocused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      if (typeof dialog.showModal === "function") dialog.showModal();
      else dialog.setAttribute("open", "");
    }
    input.setAttribute("aria-expanded", "true");
    renderResults();
    void ensureDataLoaded();
    input.focus();
    input.select?.();
  }

  function close() {
    if (destroyed) return;
    if (dialog.open) {
      if (typeof dialog.close === "function") {
        dialog.close();
      } else {
        dialog.removeAttribute("open");
        try {
          dialog.open = false;
        } catch { /* readonly in some environments */ }
        onClose();
      }
    }
  }

  function toggle() {
    if (dialog.open) close();
    else open();
  }

  const onInput = () => renderResults();
  const onInputKeydown = (event) => {
    if (event.isComposing) return;
    const isArrow = event.key === "ArrowDown" || event.key === "ArrowUp";
    const isListJump = (event.key === "Home" || event.key === "End") && input.value === "";
    if (isArrow || isListJump) {
      if (visibleItems.length > 0) {
        event.preventDefault();
        const next = stepActiveIndex(activeIndex, event.key, visibleItems.length);
        updateActiveOption(next);
      }
      return;
    }
    if (event.key === "Enter" && activeIndex >= 0 && activeIndex < visibleItems.length) {
      event.preventDefault();
      const activeLink = listEl.querySelector(`#webai-cmd-opt-${activeIndex} .cmd-link`);
      if (activeLink) activeLink.click();
    }
  };

  const onClose = () => {
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
    if (lastFocused && lastFocused.isConnected && typeof lastFocused.focus === "function") {
      lastFocused.focus();
    }
    lastFocused = null;
  };

  const onGlobalKeydown = (event) => {
    const action = shouldTriggerPaletteShortcut(event);
    if (!action) return;
    if (action === "open" && document.querySelector?.("dialog[open]")) return;
    event.preventDefault();
    if (action === "toggle") toggle();
    else open();
  };

  input.addEventListener("input", onInput);
  input.addEventListener("keydown", onInputKeydown);
  closeBtn.addEventListener("click", close);
  dialog.addEventListener("close", onClose);
  document.addEventListener("keydown", onGlobalKeydown);

  const removeBackdropFallback = supportsClosedBy()
    ? () => {}
    : attachDialogBackdropFallback(dialog);

  const triggerHandlers = [];
  for (const trigger of triggers) {
    if (trigger && typeof trigger.addEventListener === "function") {
      const handler = () => open();
      trigger.addEventListener("click", handler);
      triggerHandlers.push([trigger, handler]);
    }
  }

  const controller = {
    dialog,
    input,
    open,
    close,
    toggle,
    load: ensureDataLoaded,
    destroy() {
      destroyed = true;
      input.removeEventListener("input", onInput);
      input.removeEventListener("keydown", onInputKeydown);
      closeBtn.removeEventListener("click", close);
      dialog.removeEventListener("close", onClose);
      document.removeEventListener("keydown", onGlobalKeydown);
      removeBackdropFallback();
      for (const [el, handler] of triggerHandlers) {
        el.removeEventListener("click", handler);
      }
      delete dialog.__webaiPaletteController;
      dialog.remove?.();
    },
  };
  dialog.__webaiPaletteController = controller;
  return controller;
}
