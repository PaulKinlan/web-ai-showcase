// Photo Geo-Detective — Pure ESM Forensic Metadata Engine, CLIP Preprocessing,
// GeoCLIP Similarity & Privacy-Risk Math, Audit Card Renderer & OWASP-Safe JSON Builder.
//
// Zero DOM access, zero external imports beyond ./geo-gallery.mjs, zero raw hex literals.
// Shared cleanly between browser workers/app.js and Node 22 unit tests.

import {
  GEO_GALLERY,
  projectLatLon,
  WORLD_LANDMASSES,
} from "./geo-gallery.mjs";

export const GEOCLIP_MODEL_ID = "Xenova/geoclip-large-patch14";
export const GEOCLIP_LOCATION_FILE = "onnx/location_model_int8.onnx";
export const GEOCLIP_VISION_FILE = "onnx/vision_model_q4.onnx";
export const GEOCLIP_LOCATION_SIZE_MB = 9.52;
export const GEOCLIP_VISION_SIZE_MB = 198.56;
export const GEOCLIP_TOTAL_SIZE_MB = Number(
  (GEOCLIP_LOCATION_SIZE_MB + GEOCLIP_VISION_SIZE_MB).toFixed(1),
);
export const GEOCLIP_RUNTIME = "onnxruntime-web 1.21.0";
export const GEOCLIP_DTYPE = "q4+int8";
export const GEOCLIP_LOGIT_SCALE = 3.681034803390503;
export const GEOCLIP_EMBED_DIM = 512;

export const QWEN35_MODEL_ID = "onnx-community/Qwen3.5-0.8B-ONNX";
export const QWEN35_SIZE_MB = 666.1;
export const QWEN35_RUNTIME = "Transformers.js 4.3.2 (WebGPU)";
export const QWEN35_DTYPE = "q4f16";

export const CLIP_IMAGE_SIZE = 224;
export const CLIP_MEAN = Object.freeze([0.48145466, 0.4578275, 0.40821073]);
export const CLIP_STD = Object.freeze([0.26862954, 0.26130258, 0.27577711]);
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

export const AUDIT_CARD_WIDTH = 1200;
export const AUDIT_CARD_HEIGHT = 760;

export const PRIVACY_DEFENSES = Object.freeze([
  {
    id: "stripped",
    label: "EXIF Stripped",
    shortLabel: "0 EXIF",
    description: "Re-encoded raw pixels with 0 EXIF / 0 GPS / 0 XMP bytes.",
  },
  {
    id: "center-crop",
    label: "55% Center Crop",
    shortLabel: "Crop 55%",
    description: "Trims outer 45% framing to test removing perimeter skyline or signs.",
  },
  {
    id: "border-blur",
    label: "Blur Background",
    shortLabel: "BG Blur",
    description: "Heavily blurs outer background border while keeping center subject clear.",
  },
  {
    id: "grayscale",
    label: "Grayscale",
    shortLabel: "Mono",
    description: "Removes sky, foliage, and stone color cues leaving luminance structure only.",
  },
]);

export function getPrivacyDefense(id) {
  return PRIVACY_DEFENSES.find((d) => d.id === id) || PRIVACY_DEFENSES[0];
}

export function clamp(val, min, max) {
  const n = Number(val);
  if (!Number.isFinite(n)) return min;
  return Math.max(min, Math.min(max, n));
}

// ── Binary Image Metadata Forensic Inspector (JPEG EXIF/GPS/XMP/IPTC, PNG, WebP) ──

function readU16(bytes, offset, littleEndian) {
  if (offset < 0 || offset + 2 > bytes.length) return 0;
  return littleEndian
    ? bytes[offset] | (bytes[offset + 1] << 8)
    : (bytes[offset] << 8) | bytes[offset + 1];
}

function readU32(bytes, offset, littleEndian) {
  if (offset < 0 || offset + 4 > bytes.length) return 0;
  return littleEndian
    ? (bytes[offset] |
      (bytes[offset + 1] << 8) |
      (bytes[offset + 2] << 16) |
      (bytes[offset + 3] << 24)) >>> 0
    : ((bytes[offset] << 24) |
      (bytes[offset + 1] << 16) |
      (bytes[offset + 2] << 8) |
      bytes[offset + 3]) >>> 0;
}

function readAscii(bytes, offset, length) {
  const end = Math.min(bytes.length, offset + length);
  let out = "";
  for (let i = offset; i < end; i++) {
    const c = bytes[i];
    if (c === 0) break;
    if (c >= 32 && c <= 126) out += String.fromCharCode(c);
  }
  return out.trim();
}

function readRationals(bytes, offset, count, littleEndian) {
  const vals = [];
  for (let i = 0; i < count; i++) {
    const pos = offset + i * 8;
    if (pos + 8 > bytes.length) break;
    const num = readU32(bytes, pos, littleEndian);
    const den = readU32(bytes, pos + 4, littleEndian);
    vals.push(den ? num / den : 0);
  }
  return vals;
}

const IFD0_TAG_NAMES = Object.freeze({
  0x010f: "Make",
  0x0110: "Model",
  0x0112: "Orientation",
  0x0131: "Software",
  0x0132: "DateTime",
  0x013b: "Artist",
  0x8298: "Copyright",
});

const EXIF_TAG_NAMES = Object.freeze({
  0x9003: "DateTimeOriginal",
  0x9004: "DateTimeDigitized",
  0xa434: "LensModel",
});

function parseTiffExif(bytes, tiffStart, tiffEnd) {
  const tags = [];
  let gpsTagCount = 0;
  let latRef = "";
  let lonRef = "";
  let latDms = null;
  let lonDms = null;
  let altitude = null;

  if (tiffStart + 8 > tiffEnd) {
    return { exifTagCount: 0, gpsTagCount: 0, gps: null, tags };
  }
  const b0 = bytes[tiffStart];
  const b1 = bytes[tiffStart + 1];
  const littleEndian = b0 === 0x49 && b1 === 0x49;
  const bigEndian = b0 === 0x4d && b1 === 0x4d;
  if (!littleEndian && !bigEndian) {
    return { exifTagCount: 0, gpsTagCount: 0, gps: null, tags };
  }
  if (readU16(bytes, tiffStart + 2, littleEndian) !== 42) {
    return { exifTagCount: 0, gpsTagCount: 0, gps: null, tags };
  }

  const ifd0Offset = readU32(bytes, tiffStart + 4, littleEndian);
  let exifIfdPointer = 0;
  let gpsIfdPointer = 0;
  let totalExifEntries = 0;

  function readIfdEntries(relOffset, onEntry) {
    const start = tiffStart + relOffset;
    if (start + 2 > tiffEnd) return 0;
    const count = Math.min(256, readU16(bytes, start, littleEndian));
    for (let i = 0; i < count; i++) {
      const entryOff = start + 2 + i * 12;
      if (entryOff + 12 > tiffEnd) break;
      const tagId = readU16(bytes, entryOff, littleEndian);
      const type = readU16(bytes, entryOff + 2, littleEndian);
      const num = readU32(bytes, entryOff + 4, littleEndian);
      const valOff = readU32(bytes, entryOff + 8, littleEndian);
      onEntry({ tagId, type, num, valOff, entryOff });
    }
    return count;
  }

  function extractAsciiValue(entry) {
    if (entry.type !== 2 || entry.num === 0) return "";
    const pos = entry.num <= 4 ? entry.entryOff + 8 : tiffStart + entry.valOff;
    if (pos < tiffStart || pos >= tiffEnd) return "";
    return readAscii(bytes, pos, Math.min(entry.num, tiffEnd - pos));
  }

  totalExifEntries += readIfdEntries(ifd0Offset, (entry) => {
    if (entry.tagId === 0x8769) {
      exifIfdPointer = entry.valOff;
      return;
    }
    if (entry.tagId === 0x8825) {
      gpsIfdPointer = entry.valOff;
      return;
    }
    const name = IFD0_TAG_NAMES[entry.tagId];
    if (!name) return;
    if (entry.type === 2) {
      const value = extractAsciiValue(entry);
      if (value) tags.push({ group: "EXIF", name, value });
    } else if (entry.type === 3) {
      const v = readU16(bytes, entry.entryOff + 8, littleEndian);
      tags.push({ group: "EXIF", name, value: String(v) });
    }
  });

  if (exifIfdPointer > 0) {
    totalExifEntries += readIfdEntries(exifIfdPointer, (entry) => {
      const name = EXIF_TAG_NAMES[entry.tagId];
      if (!name || entry.type !== 2) return;
      const value = extractAsciiValue(entry);
      if (value) tags.push({ group: "EXIF", name, value });
    });
  }

  if (gpsIfdPointer > 0) {
    gpsTagCount = readIfdEntries(gpsIfdPointer, (entry) => {
      if (entry.tagId === 0x0001) {
        latRef = extractAsciiValue(entry).toUpperCase();
      } else if (entry.tagId === 0x0002 && entry.type === 5 && entry.num >= 3) {
        latDms = readRationals(bytes, tiffStart + entry.valOff, 3, littleEndian);
      } else if (entry.tagId === 0x0003) {
        lonRef = extractAsciiValue(entry).toUpperCase();
      } else if (entry.tagId === 0x0004 && entry.type === 5 && entry.num >= 3) {
        lonDms = readRationals(bytes, tiffStart + entry.valOff, 3, littleEndian);
      } else if (entry.tagId === 0x0006 && entry.type === 5 && entry.num >= 1) {
        const vals = readRationals(bytes, tiffStart + entry.valOff, 1, littleEndian);
        if (vals.length) altitude = Number(vals[0].toFixed(1));
      }
    });
  }

  let gps = null;
  if (latDms && latDms.length === 3 && lonDms && lonDms.length === 3) {
    let lat = latDms[0] + latDms[1] / 60 + latDms[2] / 3600;
    let lon = lonDms[0] + lonDms[1] / 60 + lonDms[2] / 3600;
    if (latRef === "S") lat = -lat;
    if (lonRef === "W") lon = -lon;
    if (Number.isFinite(lat) && Number.isFinite(lon) && Math.abs(lat) <= 90 && Math.abs(lon) <= 180) {
      gps = {
        lat: Number(lat.toFixed(5)),
        lon: Number(lon.toFixed(5)),
        ...(altitude != null ? { altitudeM: altitude } : {}),
      };
      tags.push({
        group: "GPS",
        name: "GPSPosition",
        value: formatCoordinates(gps.lat, gps.lon),
      });
    }
  }

  return {
    exifTagCount: totalExifEntries,
    gpsTagCount,
    gps,
    tags,
  };
}

/**
 * Forensically inspect raw image bytes (JPEG, PNG, WebP, AVIF, GIF) for EXIF, GPS, XMP, IPTC,
 * and comment metadata chunks strictly client-side with zero external dependencies.
 */
export function inspectImageMetadata(input) {
  const bytes = input instanceof Uint8Array
    ? input
    : input instanceof ArrayBuffer
      ? new Uint8Array(input)
      : new Uint8Array(0);

  const report = {
    format: "Unknown",
    byteLength: bytes.byteLength,
    exifTagCount: 0,
    gpsTagCount: 0,
    xmpPresent: false,
    iptcPresent: false,
    commentCount: 0,
    gps: null,
    tags: [],
    strippedClean: true,
  };

  if (bytes.length < 12) return report;

  // JPEG: FF D8
  if (bytes[0] === 0xff && bytes[1] === 0xd8) {
    report.format = "JPEG";
    let offset = 2;
    while (offset + 4 <= bytes.length) {
      if (bytes[offset] !== 0xff) break;
      while (offset < bytes.length && bytes[offset] === 0xff) offset += 1;
      if (offset >= bytes.length) break;
      const marker = bytes[offset++];
      if (marker === 0xd9 || marker === 0xda) break; // EOI or SOS (compressed pixels start)
      if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
      if (offset + 2 > bytes.length) break;
      const segLen = (bytes[offset] << 8) | bytes[offset + 1];
      if (segLen < 2 || offset + segLen > bytes.length) break;
      const segStart = offset + 2;
      const segEnd = offset + segLen;

      if (marker === 0xe1) {
        const sig = readAscii(bytes, segStart, 29);
        if (
          bytes[segStart] === 0x45 &&
          bytes[segStart + 1] === 0x78 &&
          bytes[segStart + 2] === 0x69 &&
          bytes[segStart + 3] === 0x66 &&
          bytes[segStart + 4] === 0x00 &&
          bytes[segStart + 5] === 0x00
        ) {
          const parsed = parseTiffExif(bytes, segStart + 6, segEnd);
          report.exifTagCount += parsed.exifTagCount;
          report.gpsTagCount += parsed.gpsTagCount;
          if (parsed.gps) report.gps = parsed.gps;
          report.tags.push(...parsed.tags);
        } else if (sig.startsWith("http://ns.adobe.com/xap/1.0/")) {
          report.xmpPresent = true;
          report.tags.push({ group: "XMP", name: "APP1 XMP Packet", value: `${segLen - 2} bytes` });
        }
      } else if (marker === 0xed) {
        const sig = readAscii(bytes, segStart, 14);
        if (sig.startsWith("Photoshop 3.0")) {
          report.iptcPresent = true;
          report.tags.push({ group: "IPTC", name: "APP13 IPTC", value: `${segLen - 2} bytes` });
        }
      } else if (marker === 0xfe) {
        report.commentCount += 1;
        const text = readAscii(bytes, segStart, Math.min(80, segEnd - segStart));
        report.tags.push({ group: "COM", name: "JPEG Comment", value: text || `${segLen - 2} bytes` });
      }
      offset = segEnd;
    }
  } else if (
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47
  ) {
    // PNG
    report.format = "PNG";
    let offset = 8;
    while (offset + 12 <= bytes.length) {
      const chunkLen = readU32(bytes, offset, false);
      const chunkType = readAscii(bytes, offset + 4, 4);
      const dataStart = offset + 8;
      const dataEnd = dataStart + chunkLen;
      if (dataEnd + 4 > bytes.length) break;
      if (chunkType === "eXIf") {
        const parsed = parseTiffExif(bytes, dataStart, dataEnd);
        report.exifTagCount += Math.max(1, parsed.exifTagCount);
        report.gpsTagCount += parsed.gpsTagCount;
        if (parsed.gps) report.gps = parsed.gps;
        report.tags.push(...parsed.tags);
      } else if (chunkType === "tEXt" || chunkType === "iTXt" || chunkType === "zTXt") {
        const key = readAscii(bytes, dataStart, Math.min(64, chunkLen));
        if (key.toLowerCase().includes("xmp")) report.xmpPresent = true;
        else report.commentCount += 1;
        report.tags.push({ group: "PNG", name: `${chunkType}:${key || "text"}`, value: `${chunkLen} bytes` });
      }
      if (chunkType === "IEND") break;
      offset = dataEnd + 4;
    }
  } else if (
    readAscii(bytes, 0, 4) === "RIFF" &&
    readAscii(bytes, 8, 4) === "WEBP"
  ) {
    // WebP RIFF container
    report.format = "WebP";
    let offset = 12;
    while (offset + 8 <= bytes.length) {
      const fourcc = readAscii(bytes, offset, 4);
      const chunkLen = readU32(bytes, offset + 4, true);
      const dataStart = offset + 8;
      const dataEnd = Math.min(bytes.length, dataStart + chunkLen);
      if (fourcc === "EXIF") {
        const tiffOff =
          bytes[dataStart] === 0x45 && bytes[dataStart + 1] === 0x78
            ? dataStart + 6
            : dataStart;
        const parsed = parseTiffExif(bytes, tiffOff, dataEnd);
        report.exifTagCount += Math.max(1, parsed.exifTagCount);
        report.gpsTagCount += parsed.gpsTagCount;
        if (parsed.gps) report.gps = parsed.gps;
        report.tags.push(...parsed.tags);
      } else if (fourcc === "XMP") {
        report.xmpPresent = true;
        report.tags.push({ group: "XMP", name: "WebP XMP Chunk", value: `${chunkLen} bytes` });
      }
      offset = dataStart + chunkLen + (chunkLen % 2);
    }
  } else if (readAscii(bytes, 4, 4) === "ftyp") {
    report.format = "AVIF";
  } else if (readAscii(bytes, 0, 3) === "GIF") {
    report.format = "GIF";
  }

  report.strippedClean =
    report.exifTagCount === 0 &&
    report.gpsTagCount === 0 &&
    !report.xmpPresent &&
    !report.iptcPresent &&
    report.commentCount === 0;

  return report;
}

/**
 * Build a valid little-endian JPEG APP1 EXIF/GPS segment and splice it after SOI (FF D8)
 * so visitors can verify live that our client-side stripper deletes real binary GPS EXIF headers.
 */
export function injectDemoExifJpeg(
  jpegBytes,
  {
    lat = 37.7456,
    lon = -119.5936,
    make = "GeoDetective Lab",
    model = "EXIF Leak Test Cam",
    dateTime = "2026:12:01 12:00:00",
  } = {},
) {
  const src = jpegBytes instanceof Uint8Array ? jpegBytes : new Uint8Array(jpegBytes);
  if (src.length < 4 || src[0] !== 0xff || src[1] !== 0xd8) {
    throw new Error("injectDemoExifJpeg requires a JPEG byte buffer starting with FF D8");
  }

  const encoder = new TextEncoder();
  const makeBytes = encoder.encode(`${make}\0`);
  const modelBytes = encoder.encode(`${model}\0`);
  const dtBytes = encoder.encode(`${dateTime}\0`);

  function toDmsRationals(deg) {
    const abs = Math.abs(deg);
    const d = Math.floor(abs);
    const mFloat = (abs - d) * 60;
    const m = Math.floor(mFloat);
    const s = Math.round((mFloat - m) * 60 * 100);
    return [
      [d, 1],
      [m, 1],
      [s, 100],
    ];
  }

  const latRats = toDmsRationals(lat);
  const lonRats = toDmsRationals(lon);
  const latRef = lat >= 0 ? "N" : "S";
  const lonRef = lon >= 0 ? "E" : "W";

  // Little-endian TIFF layout:
  // [0..7]   Header: II 42 0x00000008
  // [8..61]  IFD0: 4 entries (Make, Model, DateTime, GPSInfoIFDPointer) -> 2 + 4*12 + 4 = 54 bytes -> ends at 62
  // [62..]   ASCII strings (make, model, dateTime) padded to even offset
  // [gpsOff] GPS IFD: 4 entries (LatRef, Lat, LonRef, Lon) -> 2 + 4*12 + 4 = 54 bytes
  // [ratOff] Lat rationals (24B) + Lon rationals (24B) = 48 bytes
  const makeOff = 62;
  const modelOff = makeOff + makeBytes.length;
  const dtOff = modelOff + modelBytes.length;
  const gpsOff = (dtOff + dtBytes.length + 1) & ~1;
  const latRatOff = gpsOff + 54;
  const lonRatOff = latRatOff + 24;
  const tiffLen = lonRatOff + 24;

  const tiff = new Uint8Array(tiffLen);
  const dv = new DataView(tiff.buffer);
  const setU16 = (off, v) => dv.setUint16(off, v, true);
  const setU32 = (off, v) => dv.setUint32(off, v, true);
  const setEntry = (off, tag, type, count, val) => {
    setU16(off, tag);
    setU16(off + 2, type);
    setU32(off + 4, count);
    setU32(off + 8, val);
  };

  // TIFF Header
  tiff[0] = 0x49;
  tiff[1] = 0x49;
  setU16(2, 42);
  setU32(4, 8);

  // IFD0 (4 entries)
  setU16(8, 4);
  setEntry(10, 0x010f, 2, makeBytes.length, makeOff);
  setEntry(22, 0x0110, 2, modelBytes.length, modelOff);
  setEntry(34, 0x0132, 2, dtBytes.length, dtOff);
  setEntry(46, 0x8825, 4, 1, gpsOff);
  setU32(58, 0);

  tiff.set(makeBytes, makeOff);
  tiff.set(modelBytes, modelOff);
  tiff.set(dtBytes, dtOff);

  // GPS IFD (4 entries)
  setU16(gpsOff, 4);
  setEntry(gpsOff + 2, 0x0001, 2, 2, latRef.charCodeAt(0));
  setEntry(gpsOff + 14, 0x0002, 5, 3, latRatOff);
  setEntry(gpsOff + 26, 0x0003, 2, 2, lonRef.charCodeAt(0));
  setEntry(gpsOff + 38, 0x0004, 5, 3, lonRatOff);
  setU32(gpsOff + 50, 0);

  for (let i = 0; i < 3; i++) {
    setU32(latRatOff + i * 8, latRats[i][0]);
    setU32(latRatOff + i * 8 + 4, latRats[i][1]);
    setU32(lonRatOff + i * 8, lonRats[i][0]);
    setU32(lonRatOff + i * 8 + 4, lonRats[i][1]);
  }

  // Wrap in JPEG APP1 marker: FF E1 <len:2> "Exif\0\0" <tiff>
  const app1PayloadLen = 6 + tiffLen;
  const app1Total = 4 + app1PayloadLen;
  const out = new Uint8Array(2 + app1Total + (src.length - 2));
  out[0] = 0xff;
  out[1] = 0xd8;
  out[2] = 0xff;
  out[3] = 0xe1;
  out[4] = ((app1PayloadLen + 2) >> 8) & 0xff;
  out[5] = (app1PayloadLen + 2) & 0xff;
  out[6] = 0x45; // E
  out[7] = 0x78; // x
  out[8] = 0x69; // i
  out[9] = 0x66; // f
  out[10] = 0x00;
  out[11] = 0x00;
  out.set(tiff, 12);
  out.set(src.subarray(2), 12 + tiffLen);
  return out;
}

// ── CLIP Preprocessing & Privacy Defense Pixel Transforms ────────────────────

/**
 * Convert a 224x224 RGBA Uint8ClampedArray into CLIP RGB float32 CHW tensor [1, 3, 224, 224].
 * Matches Xenova/geoclip-large-patch14 preprocessor_config.json exactly.
 */
export function rgbaToClipFloat32CHW(rgba, width = CLIP_IMAGE_SIZE, height = CLIP_IMAGE_SIZE) {
  const stride = width * height;
  if (!rgba || rgba.length < stride * 4) {
    throw new Error(`Expected RGBA buffer of at least ${stride * 4} bytes`);
  }
  const chw = new Float32Array(3 * stride);
  const [m0, m1, m2] = CLIP_MEAN;
  const [s0, s1, s2] = CLIP_STD;
  for (let i = 0; i < stride; i++) {
    const p = i * 4;
    chw[i] = (rgba[p] / 255 - m0) / s0;
    chw[stride + i] = (rgba[p + 1] / 255 - m1) / s1;
    chw[2 * stride + i] = (rgba[p + 2] / 255 - m2) / s2;
  }
  return chw;
}

/**
 * Compute shortest-edge-224 resize + center-crop geometry for CLIP 224x224 inference,
 * optionally applying a 55% tight center crop for the privacy defense experiment.
 */
export function computeClipCropRect(srcW, srcH, defenseId = "stripped") {
  const w = Math.max(1, Math.round(Number(srcW) || 1));
  const h = Math.max(1, Math.round(Number(srcH) || 1));
  const baseSide = Math.min(w, h);
  const side = defenseId === "center-crop" ? Math.max(16, Math.round(baseSide * 0.55)) : baseSide;
  const sx = Math.max(0, Math.round((w - side) / 2));
  const sy = Math.max(0, Math.round((h - side) / 2));
  return { sx, sy, sw: side, sh: side };
}

/**
 * Apply optional privacy-defense pixel transform (border-blur or grayscale) onto an RGBA buffer.
 * Pure JS, zero DOM dependencies, fast on 224x224 or display-sized frames.
 */
export function applyPrivacyDefenseToRgba(srcRgba, width, height, defenseId = "stripped") {
  const out = new Uint8ClampedArray(srcRgba);
  if (defenseId === "grayscale") {
    for (let i = 0; i < out.length; i += 4) {
      const y = Math.round(0.2126 * out[i] + 0.7152 * out[i + 1] + 0.0722 * out[i + 2]);
      out[i] = y;
      out[i + 1] = y;
      out[i + 2] = y;
    }
    return out;
  }
  if (defenseId === "border-blur") {
    // Separable box blur (radius = 8% of min dim) blended outside a centered 48% sharp window
    const radius = Math.max(4, Math.min(18, Math.round(Math.min(width, height) * 0.07)));
    const temp = new Uint8ClampedArray(out.length);
    const blurred = new Uint8ClampedArray(out.length);
    // Horizontal pass
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        let r = 0;
        let g = 0;
        let b = 0;
        let n = 0;
        const x0 = Math.max(0, x - radius);
        const x1 = Math.min(width - 1, x + radius);
        for (let k = x0; k <= x1; k++) {
          const idx = (row + k) * 4;
          r += srcRgba[idx];
          g += srcRgba[idx + 1];
          b += srcRgba[idx + 2];
          n += 1;
        }
        const dst = (row + x) * 4;
        temp[dst] = Math.round(r / n);
        temp[dst + 1] = Math.round(g / n);
        temp[dst + 2] = Math.round(b / n);
        temp[dst + 3] = 255;
      }
    }
    // Vertical pass
    for (let y = 0; y < height; y++) {
      const y0 = Math.max(0, y - radius);
      const y1 = Math.min(height - 1, y + radius);
      for (let x = 0; x < width; x++) {
        let r = 0;
        let g = 0;
        let b = 0;
        let n = 0;
        for (let k = y0; k <= y1; k++) {
          const idx = (k * width + x) * 4;
          r += temp[idx];
          g += temp[idx + 1];
          b += temp[idx + 2];
          n += 1;
        }
        const dst = (y * width + x) * 4;
        blurred[dst] = Math.round(r / n);
        blurred[dst + 1] = Math.round(g / n);
        blurred[dst + 2] = Math.round(b / n);
        blurred[dst + 3] = 255;
      }
    }
    const cx = width / 2;
    const cy = height / 2;
    const innerRx = width * 0.24;
    const innerRy = height * 0.24;
    const outerRx = width * 0.36;
    const outerRy = height * 0.36;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const dx = Math.abs(x - cx);
        const dy = Math.abs(y - cy);
        const t = clamp(
          Math.max((dx - innerRx) / Math.max(1, outerRx - innerRx), (dy - innerRy) / Math.max(1, outerRy - innerRy)),
          0,
          1,
        );
        if (t > 0) {
          const idx = (y * width + x) * 4;
          out[idx] = Math.round(srcRgba[idx] * (1 - t) + blurred[idx] * t);
          out[idx + 1] = Math.round(srcRgba[idx + 1] * (1 - t) + blurred[idx + 1] * t);
          out[idx + 2] = Math.round(srcRgba[idx + 2] * (1 - t) + blurred[idx + 2] * t);
        }
      }
    }
    return out;
  }
  return out;
}

// ── GeoCLIP Embedding Similarity, Geodesic Math & Privacy Exposure Engine ────

export function l2Normalize(vec) {
  const out = new Float32Array(vec.length);
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sumSq += v * v;
  }
  const inv = 1 / (Math.sqrt(sumSq) || 1);
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    out[i] = Number.isFinite(v) ? v * inv : 0;
  }
  return out;
}

export function countNonFinite(arr) {
  let count = 0;
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) count += 1;
  }
  return count;
}

/** Exact great-circle Haversine distance in kilometers between two [lat, lon] points. */
export function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371.0088;
  const toRad = Math.PI / 180;
  const dLat = (lat2 - lat1) * toRad;
  const dLon = (lon2 - lon1) * toRad;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
}

export function formatCoordinates(lat, lon) {
  const la = Number(lat) || 0;
  const lo = Number(lon) || 0;
  const ns = la >= 0 ? "N" : "S";
  const ew = lo >= 0 ? "E" : "W";
  return `${Math.abs(la).toFixed(3)}° ${ns}, ${Math.abs(lo).toFixed(3)}° ${ew}`;
}

export function formatDistanceKm(km) {
  if (!Number.isFinite(km) || km < 0) return "—";
  if (km < 1) return `${Math.round(km * 1000)} m`;
  if (km < 100) return `${km.toFixed(1)} km`;
  return `${Math.round(km).toLocaleString("en-US")} km`;
}

/**
 * Rank all gallery entries against a normalized 512-dim GeoCLIP image embedding using
 * exp(logit_scale) * dot(img, loc) + numerically stable softmax.
 */
export function rankGalleryMatches(
  normImageEmbed,
  normLocationMatrix,
  gallery = GEO_GALLERY,
  { topK = 10, logitScale = GEOCLIP_LOGIT_SCALE } = {},
) {
  const dim = normImageEmbed.length;
  const count = gallery.length;
  if (!count || normLocationMatrix.length < count * dim) {
    throw new Error("Location embedding matrix shape mismatch");
  }
  const scale = Math.exp(logitScale);
  const cosines = new Float32Array(count);
  const logits = new Float32Array(count);
  let maxLogit = -Infinity;

  for (let i = 0; i < count; i++) {
    let dot = 0;
    const off = i * dim;
    for (let d = 0; d < dim; d++) {
      dot += normImageEmbed[d] * normLocationMatrix[off + d];
    }
    cosines[i] = dot;
    const l = scale * dot;
    logits[i] = l;
    if (l > maxLogit) maxLogit = l;
  }

  const probs = new Float32Array(count);
  let sumExp = 0;
  for (let i = 0; i < count; i++) {
    const e = Math.exp(logits[i] - maxLogit);
    probs[i] = e;
    sumExp += e;
  }
  const invSum = 1 / (sumExp || 1);
  let entropy = 0;
  const indices = new Array(count);
  for (let i = 0; i < count; i++) {
    const p = probs[i] * invSum;
    probs[i] = p;
    if (p > 1e-12) entropy -= p * Math.log(p);
    indices[i] = i;
  }
  indices.sort((a, b) => probs[b] - probs[a]);

  const top1Idx = indices[0];
  const top1 = gallery[top1Idx];
  const ranked = indices.slice(0, Math.min(topK, count)).map((idx, rankIdx) => {
    const item = gallery[idx];
    return {
      rank: rankIdx + 1,
      ...item,
      probability: probs[idx],
      probPct: Number((probs[idx] * 100).toFixed(2)),
      cosine: Number(cosines[idx].toFixed(4)),
      logit: Number(logits[idx].toFixed(3)),
      distanceFromTop1Km:
        rankIdx === 0 ? 0 : Math.round(haversineKm(top1.lat, top1.lon, item.lat, item.lon)),
    };
  });

  const maxEntropy = Math.log(Math.max(2, count));
  return {
    ranked,
    entropyNorm: Number(clamp(entropy / maxEntropy, 0, 1).toFixed(4)),
    galleryCount: count,
  };
}

/**
 * Evaluate visual location privacy exposure honestly from GeoCLIP probability concentration,
 * raw cosine similarity strength, and geographic dispersion of the top-5 matches.
 */
export function evaluateGeoPrivacyRisk(
  ranked,
  { entropyNorm = 1, referenceGps = null } = {},
) {
  if (!Array.isArray(ranked) || ranked.length === 0) {
    return {
      riskLevel: "pending",
      riskLabel: "Awaiting Audit",
      riskTone: "muted",
      top1Prob: 0,
      top1Cos: 0,
      top3Mass: 0,
      dispersionKm: 0,
      centroid: { lat: 20, lon: 0 },
      ringRadiiKm: [250, 900, 2200],
      referenceErrorKm: null,
      summary: "Run GeoCLIP Stage 1 on the EXIF-stripped photo to score visual location leakage.",
    };
  }

  const top1 = ranked[0];
  const top3Mass = ranked.slice(0, 3).reduce((acc, r) => acc + r.probability, 0);
  const top5 = ranked.slice(0, 5);
  const wSum = top5.reduce((acc, r) => acc + r.probability, 0) || 1;

  // Probability-weighted 3D unit-sphere centroid of top-5 matches
  let sx = 0;
  let sy = 0;
  let sz = 0;
  const toRad = Math.PI / 180;
  for (const r of top5) {
    const w = r.probability / wSum;
    const la = r.lat * toRad;
    const lo = r.lon * toRad;
    sx += w * Math.cos(la) * Math.cos(lo);
    sy += w * Math.cos(la) * Math.sin(lo);
    sz += w * Math.sin(la);
  }
  const centroidLat = Math.atan2(sz, Math.hypot(sx, sy)) * (180 / Math.PI);
  const centroidLon = Math.atan2(sy, sx) * (180 / Math.PI);

  // Probability-weighted RMS distance from Top-1 (km)
  let weightedSq = 0;
  for (const r of top5) {
    const w = r.probability / wSum;
    const d = haversineKm(top1.lat, top1.lon, r.lat, r.lon);
    weightedSq += w * d * d;
  }
  const dispersionKm = Math.round(Math.sqrt(weightedSq));

  let riskLevel = "low";
  let riskLabel = "Low / Ambiguous Signal";
  let riskTone = "good";
  if (top1.cosine >= 0.25 && (top1.probability >= 0.35 || dispersionKm <= 450)) {
    riskLevel = "high";
    riskLabel = "High Location Leak";
    riskTone = "bad";
  } else if (top1.cosine >= 0.17 || (top1.probability >= 0.22 && dispersionKm <= 2400)) {
    riskLevel = "medium";
    riskLabel = "Regional Leak";
    riskTone = "warn";
  }

  const innerRing = riskLevel === "high" ? 140 : riskLevel === "medium" ? 380 : 900;
  const midRing = Math.max(innerRing * 2.4, Math.min(2600, Math.round(dispersionKm * 0.75 + innerRing)));
  const outerRing = Math.max(midRing * 1.9, Math.min(4800, Math.round(dispersionKm * 1.45 + 650)));

  const referenceErrorKm =
    referenceGps && Number.isFinite(referenceGps.lat) && Number.isFinite(referenceGps.lon)
      ? Math.round(haversineKm(top1.lat, top1.lon, referenceGps.lat, referenceGps.lon))
      : null;

  let summary;
  if (riskLevel === "high") {
    summary = `Even with 0 EXIF bytes, pixels strongly lock onto ${top1.name} (${top1.probPct.toFixed(1)}%, cos ${top1.cosine.toFixed(3)}).`;
  } else if (riskLevel === "medium") {
    summary = `Visual clues narrow this EXIF-stripped image to ${top1.region}, ${top1.country} and nearby biomes (top-3 mass ${(top3Mass * 100).toFixed(0)}%).`;
  } else {
    summary = `Low visual geolocation lock (max cos ${top1.cosine.toFixed(3)}, dispersion ${formatDistanceKm(dispersionKm)}) — stripping EXIF effectively obscures location.`;
  }

  return {
    riskLevel,
    riskLabel,
    riskTone,
    top1Prob: Number(top1.probability.toFixed(4)),
    top1Cos: top1.cosine,
    top3Mass: Number(top3Mass.toFixed(4)),
    entropyNorm,
    dispersionKm,
    centroid: {
      lat: Number(centroidLat.toFixed(4)),
      lon: Number(centroidLon.toFixed(4)),
    },
    ringRadiiKm: [Math.round(innerRing), Math.round(midRing), Math.round(outerRing)],
    referenceErrorKm,
    summary,
  };
}

// ── OWASP-Safe JSON Audit Report Builder ─────────────────────────────────────

export function sanitizeReportText(value) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

export function buildAuditReportJson({
  photoName = "Untitled Photo",
  defenseId = "stripped",
  originalMeta = null,
  strippedMeta = null,
  ranked = [],
  risk = null,
  vlmClues = "",
  diagnostics = {},
} = {}) {
  const payload = {
    schema: "webai.geo-detective-report.v1",
    generatedAt: new Date().toISOString(),
    privacyGuarantee: "100% on-device execution; zero image bytes or coordinates uploaded.",
    photo: {
      name: sanitizeReportText(photoName),
      defenseMode: getPrivacyDefense(defenseId).id,
      originalMetadata: originalMeta
        ? {
          format: originalMeta.format,
          bytes: originalMeta.byteLength,
          exifTagCount: originalMeta.exifTagCount,
          gpsTagCount: originalMeta.gpsTagCount,
          xmpPresent: originalMeta.xmpPresent,
          iptcPresent: originalMeta.iptcPresent,
          gpsFound: originalMeta.gps,
        }
        : null,
      strippedVerification: strippedMeta
        ? {
          format: strippedMeta.format,
          bytes: strippedMeta.byteLength,
          exifTagCount: strippedMeta.exifTagCount,
          gpsTagCount: strippedMeta.gpsTagCount,
          xmpPresent: strippedMeta.xmpPresent,
          strippedClean: strippedMeta.strippedClean,
        }
        : null,
    },
    models: {
      stage1GeoClip: {
        id: GEOCLIP_MODEL_ID,
        runtime: GEOCLIP_RUNTIME,
        dtype: GEOCLIP_DTYPE,
        sizeMB: GEOCLIP_TOTAL_SIZE_MB,
        license: "MIT",
        galleryAnchors: GEO_GALLERY.length,
        visionMs: diagnostics.visionMs ?? null,
        locationMs: diagnostics.locationMs ?? null,
        nanCount: diagnostics.nanCount ?? 0,
      },
      stage2OptionalVlm: {
        id: QWEN35_MODEL_ID,
        runtime: QWEN35_RUNTIME,
        dtype: QWEN35_DTYPE,
        sizeMB: QWEN35_SIZE_MB,
        license: "Apache-2.0",
        ran: Boolean(vlmClues && vlmClues.trim().length > 0),
        genMs: diagnostics.vlmMs ?? null,
      },
    },
    assessment: risk
      ? {
        riskLevel: risk.riskLevel,
        riskLabel: risk.riskLabel,
        top1Probability: risk.top1Prob,
        top1Cosine: risk.top1Cos,
        top3Mass: risk.top3Mass,
        dispersionKm: risk.dispersionKm,
        referenceErrorKm: risk.referenceErrorKm,
        summary: sanitizeReportText(risk.summary),
      }
      : null,
    topMatches: (ranked || []).slice(0, 8).map((r) => ({
      rank: r.rank,
      name: sanitizeReportText(r.name),
      region: sanitizeReportText(r.region),
      country: sanitizeReportText(r.country),
      continent: sanitizeReportText(r.continent),
      lat: r.lat,
      lon: r.lon,
      probPct: r.probPct,
      cosine: r.cosine,
      distanceFromTop1Km: r.distanceFromTop1Km,
    })),
    visualCluesReport: vlmClues ? sanitizeReportText(vlmClues) : null,
  };
  return JSON.stringify(payload, null, 2);
}

// ── 1200x760 Editorial Visual Privacy Audit Card Canvas Renderer ─────────────

/**
 * Render a standalone 1200x760 PNG Visual Privacy Audit Card onto any 2D Canvas context
 * using rgb(...) literals only (zero raw hex, zero external image tiles).
 */
export function renderAuditCardCanvas(
  ctx,
  {
    photoSource = null,
    photoName = "Audited Photo",
    defenseId = "stripped",
    strippedMeta = null,
    ranked = [],
    risk = null,
    vlmClues = "",
  } = {},
) {
  const W = AUDIT_CARD_WIDTH;
  const H = AUDIT_CARD_HEIGHT;

  // Warm alabaster paper background
  ctx.save();
  ctx.fillStyle = "rgb(249 248 244)";
  ctx.fillRect(0, 0, W, H);

  // Outer editorial frame
  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.lineWidth = 2;
  ctx.strokeRect(20, 20, W - 40, H - 40);

  // Header band
  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = '400 28px Georgia, "Times New Roman", serif';
  ctx.fillText("Photo Geo-Detective · Visual Privacy Audit Card", 46, 66);

  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = '500 14px ui-monospace, Menlo, monospace';
  const badgeText = strippedMeta?.strippedClean
    ? "VERIFIED: 0 EXIF · 0 GPS · 0 XMP BYTES"
    : "CLIENT-SIDE PIXEL AUDIT";
  ctx.fillText(`${sanitizeReportText(photoName).slice(0, 40)}  |  ${getPrivacyDefense(defenseId).label}  |  ${badgeText}`, 46, 92);

  // Risk verdict pill box (rectangular radius 6, zero pill bloat)
  const riskColor =
    risk?.riskTone === "bad"
      ? "rgb(180 35 24)"
      : risk?.riskTone === "warn"
        ? "rgb(138 90 0)"
        : "rgb(21 108 50)";
  ctx.fillStyle = riskColor;
  ctx.fillRect(W - 290, 42, 244, 42);
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.font = '700 15px "Avenir Next", system-ui, sans-serif';
  ctx.fillText((risk?.riskLabel || "Awaiting Audit").toUpperCase(), W - 274, 68);

  // Left card: EXIF-stripped photo frame
  const photoX = 46;
  const photoY = 116;
  const photoW = 360;
  const photoH = 260;
  ctx.fillStyle = "rgb(242 239 232)";
  ctx.fillRect(photoX, photoY, photoW, photoH);
  ctx.strokeStyle = "rgb(133 126 116)";
  ctx.lineWidth = 1;
  ctx.strokeRect(photoX, photoY, photoW, photoH);

  if (photoSource && photoSource.width && photoSource.height) {
    const scale = Math.min(photoW / photoSource.width, photoH / photoSource.height);
    const dw = Math.round(photoSource.width * scale);
    const dh = Math.round(photoSource.height * scale);
    const dx = photoX + Math.round((photoW - dw) / 2);
    const dy = photoY + Math.round((photoH - dh) / 2);
    ctx.drawImage(photoSource, dx, dy, dw, dh);
  }

  // Right card: Crisp vector world map with confidence rings
  const mapX = 428;
  const mapY = 116;
  const mapW = 726;
  const mapH = 363;
  ctx.fillStyle = "rgb(242 239 232)";
  ctx.fillRect(mapX, mapY, mapW, mapH);
  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.lineWidth = 1;
  ctx.strokeRect(mapX, mapY, mapW, mapH);

  // Graticule lines
  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.lineWidth = 0.8;
  for (let lon = -150; lon <= 150; lon += 30) {
    const p = projectLatLon(0, lon, mapW, mapH);
    ctx.beginPath();
    ctx.moveTo(mapX + p.x, mapY);
    ctx.lineTo(mapX + p.x, mapY + mapH);
    ctx.stroke();
  }
  for (let lat = -60; lat <= 60; lat += 30) {
    const p = projectLatLon(lat, 0, mapW, mapH);
    ctx.beginPath();
    ctx.moveTo(mapX, mapY + p.y);
    ctx.lineTo(mapX + mapW, mapY + p.y);
    ctx.stroke();
  }

  // Continent polygons
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.strokeStyle = "rgb(133 126 116)";
  ctx.lineWidth = 0.9;
  for (const land of WORLD_LANDMASSES) {
    ctx.beginPath();
    for (let i = 0; i < land.ring.length; i++) {
      const [lon, lat] = land.ring[i];
      const p = projectLatLon(lat, lon, mapW, mapH);
      if (i === 0) ctx.moveTo(mapX + p.x, mapY + p.y);
      else ctx.lineTo(mapX + p.x, mapY + p.y);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  // Plot Top-5 matches + confidence rings on map
  if (ranked.length > 0) {
    const top1 = ranked[0];
    const p1 = projectLatLon(top1.lat, top1.lon, mapW, mapH);
    const rings = [18, 36, 58];
    for (let r = 0; r < rings.length; r++) {
      ctx.beginPath();
      ctx.arc(mapX + p1.x, mapY + p1.y, rings[r], 0, Math.PI * 2);
      ctx.strokeStyle = r === 0 ? riskColor : "rgb(63 53 232)";
      ctx.lineWidth = r === 0 ? 2 : 1.1;
      ctx.stroke();
    }
    for (let i = Math.min(4, ranked.length - 1); i >= 0; i--) {
      const item = ranked[i];
      const p = projectLatLon(item.lat, item.lon, mapW, mapH);
      ctx.beginPath();
      ctx.arc(mapX + p.x, mapY + p.y, i === 0 ? 6.5 : 4, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? riskColor : "rgb(63 53 232)";
      ctx.fill();
      ctx.strokeStyle = "rgb(255 255 255)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  // Bottom-left: Ranked Top-4 table
  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = '600 15px "Avenir Next", system-ui, sans-serif';
  ctx.fillText("Top GeoCLIP Pixel Predictions (180 World Anchors)", 46, 408);

  const top4 = ranked.slice(0, 4);
  for (let i = 0; i < top4.length; i++) {
    const r = top4[i];
    const y = 438 + i * 44;
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.fillRect(46, y - 22, 360, 36);
    ctx.strokeStyle = "rgb(226 221 211)";
    ctx.strokeRect(46, y - 22, 360, 36);

    ctx.fillStyle = i === 0 ? riskColor : "rgb(63 53 232)";
    ctx.font = '700 13px ui-monospace, Menlo, monospace';
    ctx.fillText(`#${r.rank}`, 56, y);

    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = '600 13px "Avenir Next", system-ui, sans-serif';
    ctx.fillText(`${r.name}, ${r.country}`.slice(0, 29), 86, y);

    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = '600 13px ui-monospace, Menlo, monospace';
    ctx.fillText(`${r.probPct.toFixed(1)}%`, 346, y);
  }

  // Bottom-right: Risk summary & optional Qwen3.5 clues
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(428, 500, 726, 198);
  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.strokeRect(428, 500, 726, 198);

  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = '600 15px "Avenir Next", system-ui, sans-serif';
  ctx.fillText("Visual Privacy Summary & Exposed Clues", 448, 530);

  const cleanVlm = vlmClues
    ? sanitizeReportText(String(vlmClues).replace(/\*\*/g, "").replace(/\s*#+\s*/g, " "))
    : "";
  const summaryText = cleanVlm
    ? `Qwen3.5-0.8B Clues: ${cleanVlm}`
    : risk?.summary || "No location prediction recorded yet.";

  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = '400 14px "Avenir Next", system-ui, sans-serif';
  const words = summaryText.split(" ");
  let line = "";
  let lineY = 558;
  for (const word of words) {
    const next = line ? `${line} ${word}` : word;
    if (next.length > 82) {
      ctx.fillText(line, 448, lineY);
      line = word;
      lineY += 22;
      if (lineY > 680) break;
    } else {
      line = next;
    }
  }
  if (line && lineY <= 680) ctx.fillText(line, 448, lineY);

  // Footer provenance line
  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = '500 12px ui-monospace, Menlo, monospace';
  ctx.fillText(
    "where.webai.show · Xenova/geoclip-large-patch14 (MIT, CPU WASM) + Optional Qwen3.5-0.8B (Apache-2.0, WebGPU) · 0 bytes uploaded",
    46,
    724,
  );
  ctx.restore();

  return { width: W, height: H, topCount: top4.length };
}
