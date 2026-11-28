// Pure, browser-free domain logic for D-FINE Small Obj365 (dfine-small-obj365).
// Covers model metadata, the exact 365-class Objects365 taxonomy vs COCO-80 split
// (285 Beyond-COCO classes + 80 COCO equivalents), verified media/assets presets,
// box clamping & same-class IoU dedup, threshold sweeps, box area & aspect-ratio
// histograms, split-tier batch inventory aggregation, Beyond-COCO scavenger hunt
// tracking, EdgeTAM mask metrics, and formula-safe RFC 4180 CSV / JSON exports.

export const SLUG = "dfine-small-obj365";
export const UPSTREAM_MODEL = "ustc-community/dfine-small-obj365";
export const ONNX_REPO = "onnx-community/dfine_s_obj365-ONNX";
export const EDGETAM_UPSTREAM = "facebook/EdgeTAM";
export const EDGETAM_ONNX_REPO = "onnx-community/EdgeTAM-ONNX";

export const TASK = "object-detection";
export const FAMILY = "d-fine";
export const ARCHITECTURE = "DFineForObjectDetection";
export const MODEL_TYPE = "d_fine";
export const IMAGE_PROCESSOR = "RTDetrImageProcessor";
export const LICENSE_NAME = "Apache-2.0";
export const EDGETAM_LICENSE = "Apache-2.0";

export const INPUT_SIZE = 640;
export const NUM_QUERIES = 300;
export const NUM_CLASSES = 365;
export const NUM_COCO_CLASSES = 80;
export const NUM_EXTENDED_CLASSES = 285;

export const DEVICE = "wasm";
export const DTYPE = "q8";
export const Q8_SIZE_MB = 11.33;
export const Q8_BYTES = 11333821;
export const FP16_SIZE_MB = 21.34;
export const FP16_BYTES = 21335891;
export const FP32_SIZE_MB = 42.12;
export const FP32_BYTES = 42123225;

export const EDGETAM_WEBGPU_SIZE_MB = 20.59;
export const EDGETAM_WASM_SIZE_MB = 31.08;

export const DETECTION_FLOOR = 0.15;
export const DEFAULT_THRESHOLD = 0.30;
export const DEFAULT_DEDUP_IOU = 0.65;

export const DTYPE_OPTIONS = Object.freeze([
  Object.freeze({
    id: "q8",
    label: "q8 INT8 (11.33 MB · Recommended)",
    sizeMB: Q8_SIZE_MB,
    bytes: Q8_BYTES,
    file: "onnx/model_quantized.onnx",
  }),
  Object.freeze({
    id: "fp16",
    label: "fp16 Half (21.34 MB)",
    sizeMB: FP16_SIZE_MB,
    bytes: FP16_BYTES,
    file: "onnx/model_fp16.onnx",
  }),
  Object.freeze({
    id: "fp32",
    label: "fp32 Full (42.12 MB)",
    sizeMB: FP32_SIZE_MB,
    bytes: FP32_BYTES,
    file: "onnx/model.onnx",
  }),
]);

export function getDtypeOption(dtype) {
  const key = String(dtype || DTYPE).toLowerCase();
  return DTYPE_OPTIONS.find((opt) => opt.id === key) || DTYPE_OPTIONS[0];
}

// Exact 365 foreground Objects365 labels from onnx-community/dfine_s_obj365-ONNX config.json (ids 1..365).
export const OBJECTS365_CLASSES = Object.freeze([
  "Person", "Sneakers", "Chair", "Other Shoes", "Hat", "Car", "Lamp", "Glasses",
  "Bottle", "Desk", "Cup", "Street Lights", "Cabinet/shelf", "Handbag/Satchel", "Bracelet", "Plate",
  "Picture/Frame", "Helmet", "Book", "Gloves", "Storage box", "Boat", "Leather Shoes", "Flower",
  "Bench", "Potted Plant", "Bowl/Basin", "Flag", "Pillow", "Boots", "Vase", "Microphone",
  "Necklace", "Ring", "SUV", "Wine Glass", "Belt", "Monitor/TV", "Backpack", "Umbrella",
  "Traffic Light", "Speaker", "Watch", "Tie", "Trash bin Can", "Slippers", "Bicycle", "Stool",
  "Barrel/bucket", "Van", "Couch", "Sandals", "Basket", "Drum", "Pen/Pencil", "Bus",
  "Wild Bird", "High Heels", "Motorcycle", "Guitar", "Carpet", "Cell Phone", "Bread", "Camera",
  "Canned", "Truck", "Traffic cone", "Cymbal", "Lifesaver", "Towel", "Stuffed Toy", "Candle",
  "Sailboat", "Laptop", "Awning", "Bed", "Faucet", "Tent", "Horse", "Mirror",
  "Power outlet", "Sink", "Apple", "Air Conditioner", "Knife", "Hockey Stick", "Paddle", "Pickup Truck",
  "Fork", "Traffic Sign", "Balloon", "Tripod", "Dog", "Spoon", "Clock", "Pot",
  "Cow", "Cake", "Dinning Table", "Sheep", "Hanger", "Blackboard/Whiteboard", "Napkin", "Other Fish",
  "Orange/Tangerine", "Toiletry", "Keyboard", "Tomato", "Lantern", "Machinery Vehicle", "Fan", "Green Vegetables",
  "Banana", "Baseball Glove", "Airplane", "Mouse", "Train", "Pumpkin", "Soccer", "Skiboard",
  "Luggage", "Nightstand", "Tea pot", "Telephone", "Trolley", "Head Phone", "Sports Car", "Stop Sign",
  "Dessert", "Scooter", "Stroller", "Crane", "Remote", "Refrigerator", "Oven", "Lemon",
  "Duck", "Baseball Bat", "Surveillance Camera", "Cat", "Jug", "Broccoli", "Piano", "Pizza",
  "Elephant", "Skateboard", "Surfboard", "Gun", "Skating and Skiing shoes", "Gas stove", "Donut", "Bow Tie",
  "Carrot", "Toilet", "Kite", "Strawberry", "Other Balls", "Shovel", "Pepper", "Computer Box",
  "Toilet Paper", "Cleaning Products", "Chopsticks", "Microwave", "Pigeon", "Baseball", "Cutting/chopping Board", "Coffee Table",
  "Side Table", "Scissors", "Marker", "Pie", "Ladder", "Snowboard", "Cookies", "Radiator",
  "Fire Hydrant", "Basketball", "Zebra", "Grape", "Giraffe", "Potato", "Sausage", "Tricycle",
  "Violin", "Egg", "Fire Extinguisher", "Candy", "Fire Truck", "Billiards", "Converter", "Bathtub",
  "Wheelchair", "Golf Club", "Briefcase", "Cucumber", "Cigar/Cigarette", "Paint Brush", "Pear", "Heavy Truck",
  "Hamburger", "Extractor", "Extension Cord", "Tong", "Tennis Racket", "Folder", "American Football", "earphone",
  "Mask", "Kettle", "Tennis", "Ship", "Swing", "Coffee Machine", "Slide", "Carriage",
  "Onion", "Green beans", "Projector", "Frisbee", "Washing Machine/Drying Machine", "Chicken", "Printer", "Watermelon",
  "Saxophone", "Tissue", "Toothbrush", "Ice cream", "Hot-air balloon", "Cello", "French Fries", "Scale",
  "Trophy", "Cabbage", "Hot dog", "Blender", "Peach", "Rice", "Wallet/Purse", "Volleyball",
  "Deer", "Goose", "Tape", "Tablet", "Cosmetics", "Trumpet", "Pineapple", "Golf Ball",
  "Ambulance", "Parking meter", "Mango", "Key", "Hurdle", "Fishing Rod", "Medal", "Flute",
  "Brush", "Penguin", "Megaphone", "Corn", "Lettuce", "Garlic", "Swan", "Helicopter",
  "Green Onion", "Sandwich", "Nuts", "Speed Limit Sign", "Induction Cooker", "Broom", "Trombone", "Plum",
  "Rickshaw", "Goldfish", "Kiwi fruit", "Router/modem", "Poker Card", "Toaster", "Shrimp", "Sushi",
  "Cheese", "Notepaper", "Cherry", "Pliers", "CD", "Pasta", "Hammer", "Cue",
  "Avocado", "Hamimelon", "Flask", "Mushroom", "Screwdriver", "Soap", "Recorder", "Bear",
  "Eggplant", "Board Eraser", "Coconut", "Tape Measure/Ruler", "Pig", "Showerhead", "Globe", "Chips",
  "Steak", "Crosswalk Sign", "Stapler", "Camel", "Formula 1", "Pomegranate", "Dishwasher", "Crab",
  "Hoverboard", "Meat ball", "Rice Cooker", "Tuba", "Calculator", "Papaya", "Antelope", "Parrot",
  "Seal", "Butterfly", "Dumbbell", "Donkey", "Lion", "Urinal", "Dolphin", "Electric Drill",
  "Hair Dryer", "Egg tart", "Jellyfish", "Treadmill", "Lighter", "Grapefruit", "Game board", "Mop",
  "Radish", "Baozi", "Target", "French", "Spring Rolls", "Monkey", "Rabbit", "Pencil Case",
  "Yak", "Red Cabbage", "Binoculars", "Asparagus", "Barbell", "Scallop", "Noddles", "Comb",
  "Dumpling", "Oyster", "Table Tennis paddle", "Cosmetics Brush/Eyeliner Pencil", "Chainsaw", "Eraser", "Lobster", "Durian",
  "Okra", "Lipstick", "Cosmetics Mirror", "Curling", "Table Tennis",
]);

// Exact 80 Objects365 labels that correspond directly to the standard COCO-80 taxonomy.
// All remaining 285 Objects365 classes are "Beyond-COCO" (Extended Objects365).
export const COCO_EQUIVALENT_LABELS = Object.freeze([
  "Person", "Bicycle", "Car", "Motorcycle", "Airplane", "Bus", "Train", "Truck", "Boat",
  "Traffic Light", "Fire Hydrant", "Stop Sign", "Parking meter", "Bench",
  "Wild Bird", "Cat", "Dog", "Horse", "Sheep", "Cow", "Elephant", "Bear", "Zebra", "Giraffe",
  "Backpack", "Umbrella", "Handbag/Satchel", "Tie", "Luggage",
  "Frisbee", "Skiboard", "Snowboard", "Other Balls", "Kite", "Baseball Bat", "Baseball Glove", "Skateboard", "Surfboard", "Tennis Racket",
  "Bottle", "Wine Glass", "Cup", "Fork", "Knife", "Spoon", "Bowl/Basin",
  "Banana", "Apple", "Sandwich", "Orange/Tangerine", "Broccoli", "Carrot", "Hot dog", "Pizza", "Donut", "Cake",
  "Chair", "Couch", "Potted Plant", "Bed", "Dinning Table", "Toilet",
  "Monitor/TV", "Laptop", "Mouse", "Remote", "Keyboard", "Cell Phone",
  "Microwave", "Oven", "Toaster", "Sink", "Refrigerator",
  "Book", "Clock", "Vase", "Scissors", "Stuffed Toy", "Hair Dryer", "Toothbrush",
]);

const COCO_EQUIVALENT_LOWER = new Set(COCO_EQUIVALENT_LABELS.map((l) => l.toLowerCase()));

export function isBeyondCocoClass(label) {
  const norm = String(label || "").trim().toLowerCase();
  if (!norm || norm === "none") return false;
  return !COCO_EQUIVALENT_LOWER.has(norm);
}

export function getClassTier(label) {
  return isBeyondCocoClass(label) ? "extended" : "coco";
}

export const TAXONOMY_ENTRIES = Object.freeze(
  OBJECTS365_CLASSES.map((label, idx) =>
    Object.freeze({
      id: idx + 1,
      label,
      isBeyondCoco: isBeyondCocoClass(label),
      tier: getClassTier(label),
    }),
  ),
);

export function filterTaxonomy({ query = "", tier = "all" } = {}) {
  const q = String(query || "").trim().toLowerCase();
  const mode = String(tier || "all").toLowerCase();
  return TAXONOMY_ENTRIES.filter((entry) => {
    if (mode === "extended" && !entry.isBeyondCoco) return false;
    if (mode === "coco" && entry.isBeyondCoco) return false;
    if (q && !entry.label.toLowerCase().includes(q) && String(entry.id) !== q) return false;
    return true;
  });
}

// Verified rights-safe photos from media/manifest.json (exact paths, dims, alt, credits).
// Ordered so obj-room.jpg (Picture/Frame, Pillow, Chair, Carpet) leads immediately.
export const PRESET_IMAGES = Object.freeze([
  Object.freeze({
    id: "obj-room",
    label: "Bedroom Interior",
    repoPath: "media/assets/obj-room.jpg",
    alt: "A furnished bedroom interior",
    width: 1280,
    height: 854,
    creator: "Sgerbic",
    license: "CC BY-SA 4.0",
    spotlightHint: "Picture/Frame, Pillow, Carpet, Lamp, Chair",
  }),
  Object.freeze({
    id: "fashion-sneaker",
    label: "Vintage Sneaker",
    repoPath: "media/assets/fashion-sneaker.jpg",
    alt: "A white 1916 Keds Champion women's sneaker photographed as a museum object",
    width: 960,
    height: 595,
    creator: "Daderot",
    license: "CC0 1.0",
    spotlightHint: "Sneakers, Other Shoes",
  }),
  Object.freeze({
    id: "face-colombia",
    label: "Cap & Sunglasses",
    repoPath: "media/assets/face-colombia.jpg",
    alt: "Young man wearing a cap and round sunglasses, close-up portrait",
    width: 1191,
    height: 1459,
    creator: "RForster",
    license: "CC BY-SA 4.0",
    spotlightHint: "Hat, Glasses",
  }),
  Object.freeze({
    id: "food-pizza",
    label: "Pizza Plate",
    repoPath: "media/assets/food-pizza.jpg",
    alt: "A pizza on a round plate with a fork",
    width: 1280,
    height: 960,
    creator: "JIP",
    license: "CC BY-SA 4.0",
    spotlightHint: "Plate, Pizza, Fork",
  }),
  Object.freeze({
    id: "city-street",
    label: "Evora Street",
    repoPath: "media/assets/city-street.jpg",
    alt: "Narrow historic street scene in Evora with pedestrians and parked cars",
    width: 1063,
    height: 1600,
    creator: "Ken & Nyetta",
    license: "CC BY 2.0",
    spotlightHint: "Street Lights, Lamp, Car, Person",
  }),
  Object.freeze({
    id: "food-sushi",
    label: "Sushi Platter",
    repoPath: "media/assets/food-sushi.jpg",
    alt: "Sushi rolls on a plate",
    width: 1024,
    height: 768,
    creator: "Priscila Guimarães",
    license: "CC BY-SA 2.0",
    spotlightHint: "Sushi, Plate",
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Cat on Sofa",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    spotlightHint: "Cat, Pillow, Couch",
  }),
  Object.freeze({
    id: "people-group-hike",
    label: "Group Hike",
    repoPath: "media/assets/people-group-hike.jpg",
    alt: "A group of friends walking on a casual hike",
    width: 1280,
    height: 853,
    creator: "Altitonantis",
    license: "CC0",
    spotlightHint: "Sneakers, Hat, Glasses, Backpack",
  }),
]);

// Curated Beyond-COCO Scavenger Hunt targets for Wild route.
export const SCAVENGER_TARGETS = Object.freeze([
  Object.freeze({ label: "Picture/Frame", hint: "Try Bedroom Interior or point camera at wall art" }),
  Object.freeze({ label: "Pillow", hint: "Try Bedroom Interior, Cat on Sofa, or your couch" }),
  Object.freeze({ label: "Carpet", hint: "Try Bedroom Interior or aim down at a rug" }),
  Object.freeze({ label: "Sneakers", hint: "Try Vintage Sneaker, Group Hike, or your shoes" }),
  Object.freeze({ label: "Hat", hint: "Try Cap & Sunglasses or Group Hike" }),
  Object.freeze({ label: "Glasses", hint: "Try Cap & Sunglasses or hold up eyewear" }),
  Object.freeze({ label: "Plate", hint: "Try Pizza Plate or Sushi Platter" }),
  Object.freeze({ label: "Lamp", hint: "Try Bedroom Interior, Evora Street, or a desk lamp" }),
  Object.freeze({ label: "Street Lights", hint: "Try Evora Street or outdoor road scenes" }),
  Object.freeze({ label: "Sushi", hint: "Try Sushi Platter" }),
  Object.freeze({ label: "Head Phone", hint: "Point camera at headphones or upload a desk photo" }),
  Object.freeze({ label: "Desk", hint: "Point camera at your workstation or upload a room photo" }),
]);

// High-contrast RGB tuples for bounding boxes & instance overlays (zero raw hex).
// Extended Objects365 (Beyond-COCO) uses vivid indigo/magenta/amber/teal accents;
// Standard COCO uses cooler slate/steel/olive accents so Beyond-COCO stands out visually.
export const EXTENDED_PALETTE = Object.freeze([
  Object.freeze([63, 53, 232]),
  Object.freeze([156, 39, 134]),
  Object.freeze([196, 86, 18]),
  Object.freeze([14, 122, 95]),
  Object.freeze([194, 58, 92]),
  Object.freeze([111, 66, 193]),
  Object.freeze([180, 35, 24]),
  Object.freeze([22, 132, 148]),
]);

export const COCO_PALETTE = Object.freeze([
  Object.freeze([52, 94, 132]),
  Object.freeze([74, 110, 78]),
  Object.freeze([110, 96, 62]),
  Object.freeze([88, 82, 118]),
  Object.freeze([64, 108, 118]),
  Object.freeze([118, 76, 66]),
]);

export const CLASS_PALETTE = Object.freeze([...EXTENDED_PALETTE, ...COCO_PALETTE]);

export function colorRgbForLabel(label) {
  const s = String(label || "object");
  let hash = 2166136261;
  for (let i = 0; i < s.length; i++) {
    hash ^= s.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const palette = isBeyondCocoClass(s) ? EXTENDED_PALETTE : COCO_PALETTE;
  return palette[Math.abs(hash) % palette.length];
}

export function rgbToCss(rgb, alpha = 1) {
  const [r, g, b] = Array.isArray(rgb) ? rgb : EXTENDED_PALETTE[0];
  if (alpha >= 1) return `rgb(${r}, ${g}, ${b})`;
  const a = Math.max(0, Math.min(1, Number(alpha) || 0));
  return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
}

// ── Image Dimension Guards & White-Flatten Prep ──────────────────────────────

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return {
      ok: false,
      width: 0,
      height: 0,
      error: "Image has invalid 0×0 dimensions and cannot be processed.",
    };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h), error: null };
}

export function computeBoundedDimensions(width, height, maxEdge = INPUT_SIZE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) return { width: 0, height: 0, scale: 0 };
  const limit = Math.max(32, Number(maxEdge) || INPUT_SIZE);
  const longest = Math.max(check.width, check.height);
  if (longest <= limit) {
    return { width: check.width, height: check.height, scale: 1 };
  }
  const scale = limit / longest;
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

/** Flatten RGBA pixel data onto a solid white background into packed RGB Uint8ClampedArray. */
export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const count = check.width * check.height;
  if (!rgba || rgba.length < count * 4) {
    throw new Error(`RGBA buffer too small (${rgba?.length ?? 0} < ${count * 4}).`);
  }
  const rgb = new Uint8ClampedArray(count * 3);
  for (let i = 0; i < count; i++) {
    const si = i * 4;
    const di = i * 3;
    const alpha = rgba[si + 3];
    if (alpha === 255) {
      rgb[di] = rgba[si];
      rgb[di + 1] = rgba[si + 1];
      rgb[di + 2] = rgba[si + 2];
    } else if (alpha === 0) {
      rgb[di] = 255;
      rgb[di + 1] = 255;
      rgb[di + 2] = 255;
    } else {
      const a = alpha / 255;
      const inv = 1 - a;
      rgb[di] = Math.round(rgba[si] * a + 255 * inv);
      rgb[di + 1] = Math.round(rgba[si + 1] * a + 255 * inv);
      rgb[di + 2] = Math.round(rgba[si + 2] * a + 255 * inv);
    }
  }
  return rgb;
}

// ── D-FINE Box Clamping, IoU Dedup & Post-Processing ─────────────────────────

export function clampBox(rawBox, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok || !rawBox || typeof rawBox !== "object") return null;

  const rx1 = Number(rawBox.xmin);
  const ry1 = Number(rawBox.ymin);
  const rx2 = Number(rawBox.xmax);
  const ry2 = Number(rawBox.ymax);
  if (![rx1, ry1, rx2, ry2].every(Number.isFinite)) return null;

  const rawMinX = Math.min(rx1, rx2);
  const rawMaxX = Math.max(rx1, rx2);
  const rawMinY = Math.min(ry1, ry2);
  const rawMaxY = Math.max(ry1, ry2);

  const xmin = Math.max(0, Math.min(check.width, rawMinX));
  const xmax = Math.max(0, Math.min(check.width, rawMaxX));
  const ymin = Math.max(0, Math.min(check.height, rawMinY));
  const ymax = Math.max(0, Math.min(check.height, rawMaxY));

  const w = xmax - xmin;
  const h = ymax - ymin;
  if (w < 1 || h < 1) return null;

  const wasClamped =
    rawMinX < 0 || rawMinY < 0 || rawMaxX > check.width || rawMaxY > check.height;

  const imgArea = check.width * check.height;
  return {
    box: {
      xmin: Math.round(xmin),
      ymin: Math.round(ymin),
      xmax: Math.round(xmax),
      ymax: Math.round(ymax),
    },
    rawBox: {
      xmin: Math.round(rawMinX),
      ymin: Math.round(rawMinY),
      xmax: Math.round(rawMaxX),
      ymax: Math.round(rawMaxY),
    },
    normBox: [
      xmin / check.width,
      ymin / check.height,
      xmax / check.width,
      ymax / check.height,
    ],
    width: Math.round(w),
    height: Math.round(h),
    area: Math.round(w * h),
    areaPct: imgArea > 0 ? ((w * h) / imgArea) * 100 : 0,
    aspectRatio: h > 0 ? w / h : 1,
    wasClamped,
  };
}

export function computeBoxIoU(a, b) {
  if (!a || !b) return 0;
  const ix1 = Math.max(a.xmin, b.xmin);
  const iy1 = Math.max(a.ymin, b.ymin);
  const ix2 = Math.min(a.xmax, b.xmax);
  const iy2 = Math.min(a.ymax, b.ymax);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.xmax - a.xmin) * Math.max(0, a.ymax - a.ymin);
  const areaB = Math.max(0, b.xmax - b.xmin) * Math.max(0, b.ymax - b.ymin);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

export function dedupSameClassDetections(detections, { iouThreshold = DEFAULT_DEDUP_IOU } = {}) {
  const list = Array.isArray(detections) ? [...detections] : [];
  list.sort((a, b) => (b.score || 0) - (a.score || 0));
  const thresh = Math.max(0.1, Math.min(1, Number(iouThreshold) || DEFAULT_DEDUP_IOU));

  const kept = [];
  const suppressed = [];
  for (const det of list) {
    let duplicateOf = null;
    for (const prev of kept) {
      if (prev.label === det.label) {
        const iou = computeBoxIoU(prev.box, det.box);
        if (iou > thresh) {
          duplicateOf = { label: prev.label, score: prev.score, iou };
          break;
        }
      }
    }
    if (duplicateOf) {
      suppressed.push({ ...det, duplicateOf });
    } else {
      kept.push(det);
    }
  }
  return { kept, suppressed };
}

/**
 * Full D-FINE 365 post-processing: filter id-0 "None", clamp boxes to [0,width]/[0,height],
 * tag each box as Beyond-COCO ("extended") vs COCO-80 ("coco"), apply threshold & optional
 * beyondCocoOnly / class allowlist filters, and optionally suppress overlapping same-class duplicates.
 */
export function postProcessDetections(
  rawDetections,
  width,
  height,
  {
    threshold = DEFAULT_THRESHOLD,
    dedupIou = DEFAULT_DEDUP_IOU,
    enableDedup = true,
    beyondCocoOnly = false,
    allowedClasses = null,
    maxDetections = null,
  } = {},
) {
  const raw = Array.isArray(rawDetections) ? rawDetections : [];
  const minScore = Math.max(0, Math.min(1, Number(threshold) || 0));
  const allowSet =
    allowedClasses && allowedClasses.size > 0
      ? allowedClasses
      : Array.isArray(allowedClasses) && allowedClasses.length > 0
        ? new Set(allowedClasses)
        : null;

  let clampedCount = 0;
  let nanCount = 0;
  const clampedAll = [];
  for (const d of raw) {
    const score = Number(d?.score);
    if (!Number.isFinite(score)) {
      nanCount += 1;
      continue;
    }
    const label = String(d?.label ?? "").trim();
    if (!label || label.toLowerCase() === "none") continue;
    const clamped = clampBox(d?.box, width, height);
    if (!clamped) continue;
    if (clamped.wasClamped) clampedCount += 1;
    const beyond = isBeyondCocoClass(label);
    clampedAll.push({
      label,
      score,
      isBeyondCoco: beyond,
      tier: beyond ? "extended" : "coco",
      box: clamped.box,
      rawBox: clamped.rawBox,
      normBox: clamped.normBox,
      width: clamped.width,
      height: clamped.height,
      area: clamped.area,
      areaPct: clamped.areaPct,
      aspectRatio: clamped.aspectRatio,
      wasClamped: clamped.wasClamped,
      rgb: colorRgbForLabel(label),
    });
  }

  const aboveThreshold = clampedAll
    .filter(
      (d) =>
        d.score >= minScore &&
        (!beyondCocoOnly || d.isBeyondCoco) &&
        (!allowSet || allowSet.has(d.label)),
    )
    .sort((a, b) => b.score - a.score);

  const cap =
    Number.isFinite(Number(maxDetections)) && Number(maxDetections) > 0
      ? Math.floor(Number(maxDetections))
      : null;

  const { kept, suppressed } = enableDedup
    ? dedupSameClassDetections(aboveThreshold, { iouThreshold: dedupIou })
    : { kept: aboveThreshold, suppressed: [] };

  const detections = cap ? kept.slice(0, cap) : kept;
  const beyondCocoCount = detections.filter((d) => d.isBeyondCoco).length;
  const cocoCount = detections.length - beyondCocoCount;

  return {
    detections,
    suppressed,
    rawCount: raw.length,
    nanCount,
    clampedCount,
    aboveThresholdCount: aboveThreshold.length,
    beyondCocoCount,
    cocoCount,
  };
}

// ── Threshold Sweep & Box Geometry Histograms (Basics) ───────────────────────

export const SWEEP_THRESHOLDS = Object.freeze([0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]);

export function computeThresholdSweep(
  rawDetections,
  width,
  height,
  thresholds = SWEEP_THRESHOLDS,
) {
  return (Array.isArray(thresholds) ? thresholds : SWEEP_THRESHOLDS).map((t) => {
    const proc = postProcessDetections(rawDetections, width, height, {
      threshold: t,
      enableDedup: true,
    });
    const meanScore = proc.detections.length
      ? proc.detections.reduce((s, d) => s + d.score, 0) / proc.detections.length
      : 0;
    const distinctClasses = new Set(proc.detections.map((d) => d.label)).size;
    return {
      threshold: Number(t.toFixed(2)),
      total: proc.detections.length,
      beyondCoco: proc.beyondCocoCount,
      coco: proc.cocoCount,
      distinctClasses,
      meanScore,
    };
  });
}

export function computeBoxGeometryHistogram(detections) {
  const list = Array.isArray(detections) ? detections : [];
  const areaBuckets = [
    { id: "tiny", label: "Tiny (<1% area)", count: 0 },
    { id: "small", label: "Small (1–5%)", count: 0 },
    { id: "medium", label: "Medium (5–20%)", count: 0 },
    { id: "large", label: "Large (>20%)", count: 0 },
  ];
  const aspectBuckets = [
    { id: "tall", label: "Tall (<0.75 w/h)", count: 0 },
    { id: "square", label: "Square (0.75–1.35)", count: 0 },
    { id: "wide", label: "Wide (>1.35 w/h)", count: 0 },
  ];

  for (const d of list) {
    const pct = Number(d?.areaPct) || 0;
    if (pct < 1) areaBuckets[0].count += 1;
    else if (pct < 5) areaBuckets[1].count += 1;
    else if (pct < 20) areaBuckets[2].count += 1;
    else areaBuckets[3].count += 1;

    const ar = Number(d?.aspectRatio) || 1;
    if (ar < 0.75) aspectBuckets[0].count += 1;
    else if (ar <= 1.35) aspectBuckets[1].count += 1;
    else aspectBuckets[2].count += 1;
  }

  return { areaBuckets, aspectBuckets, total: list.length };
}

// ── Split-Tier Class Histogram & Batch Inventory (Practical) ─────────────────

export function aggregateClassCounts(detections) {
  const map = new Map();
  for (const d of Array.isArray(detections) ? detections : []) {
    const label = String(d?.label ?? "unknown");
    const score = Number(d?.score) || 0;
    const beyond = typeof d?.isBeyondCoco === "boolean" ? d.isBeyondCoco : isBeyondCocoClass(label);
    const entry = map.get(label) || {
      label,
      isBeyondCoco: beyond,
      tier: beyond ? "extended" : "coco",
      count: 0,
      maxScore: 0,
      sumScore: 0,
      rgb: colorRgbForLabel(label),
    };
    entry.count += 1;
    if (score > entry.maxScore) entry.maxScore = score;
    entry.sumScore += score;
    map.set(label, entry);
  }
  return [...map.values()]
    .map((e) => ({
      label: e.label,
      isBeyondCoco: e.isBeyondCoco,
      tier: e.tier,
      count: e.count,
      maxScore: e.maxScore,
      avgScore: e.count > 0 ? e.sumScore / e.count : 0,
      rgb: e.rgb,
    }))
    .sort((a, b) => b.count - a.count || b.maxScore - a.maxScore || a.label.localeCompare(b.label));
}

export function aggregateBatchInventory(photoResults) {
  const photos = Array.isArray(photoResults) ? photoResults : [];
  const allDetections = [];
  const photoRows = [];

  for (const p of photos) {
    const dets = Array.isArray(p?.detections) ? p.detections : [];
    for (const d of dets) allDetections.push(d);
    const counts = aggregateClassCounts(dets);
    const extendedDets = dets.filter((d) =>
      typeof d.isBeyondCoco === "boolean" ? d.isBeyondCoco : isBeyondCocoClass(d.label),
    );
    const cocoDets = dets.length - extendedDets.length;
    photoRows.push({
      id: String(p?.id || ""),
      name: String(p?.name || "Photo"),
      width: Number(p?.width) || 0,
      height: Number(p?.height) || 0,
      ms: Number(p?.ms) || 0,
      objectCount: dets.length,
      extendedCount: extendedDets.length,
      cocoCount: cocoDets,
      distinctClasses: counts.length,
      topExtended:
        aggregateClassCounts(extendedDets)
          .slice(0, 4)
          .map((c) => `${c.label} (${c.count})`)
          .join("; ") || "None",
      topCoco:
        aggregateClassCounts(dets.filter((d) => !extendedDets.includes(d)))
          .slice(0, 4)
          .map((c) => `${c.label} (${c.count})`)
          .join("; ") || "None",
      topConfidence: dets.length > 0 ? Math.max(...dets.map((d) => d.score || 0)) : 0,
    });
  }

  const classSummary = aggregateClassCounts(allDetections);
  const extendedSummary = classSummary.filter((c) => c.isBeyondCoco);
  const cocoSummary = classSummary.filter((c) => !c.isBeyondCoco);

  return {
    totalPhotos: photos.length,
    totalDetections: allDetections.length,
    uniqueClasses: classSummary.length,
    extendedTotal: extendedSummary.reduce((s, c) => s + c.count, 0),
    cocoTotal: cocoSummary.reduce((s, c) => s + c.count, 0),
    extendedUnique: extendedSummary.length,
    cocoUnique: cocoSummary.length,
    classSummary,
    extendedSummary,
    cocoSummary,
    photoRows,
  };
}

// ── Beyond-COCO Scavenger Hunt Tracker (Wild) ────────────────────────────────

export function evaluateScavengerHunt(
  detections,
  {
    targets = SCAVENGER_TARGETS,
    foundMap = new Map(),
    sourceName = "Scene",
    minScore = DEFAULT_THRESHOLD,
  } = {},
) {
  const targetSet = new Set(
    (Array.isArray(targets) ? targets : SCAVENGER_TARGETS).map((t) =>
      typeof t === "string" ? t : t.label,
    ),
  );
  const nextFound = new Map(foundMap instanceof Map ? foundMap : []);
  const newlyFound = [];
  const matchedInFrame = [];
  const extraBeyondInFrame = [];

  for (const det of Array.isArray(detections) ? detections : []) {
    const score = Number(det?.score) || 0;
    if (score < minScore) continue;
    const beyond =
      typeof det.isBeyondCoco === "boolean" ? det.isBeyondCoco : isBeyondCocoClass(det.label);
    if (!beyond) continue;

    if (targetSet.has(det.label)) {
      matchedInFrame.push(det);
      const prev = nextFound.get(det.label);
      if (!prev) {
        const rec = {
          label: det.label,
          bestScore: score,
          source: String(sourceName || "Scene"),
          hits: 1,
        };
        nextFound.set(det.label, rec);
        newlyFound.push(rec);
      } else {
        nextFound.set(det.label, {
          ...prev,
          bestScore: Math.max(prev.bestScore, score),
          source: score > prev.bestScore ? String(sourceName || "Scene") : prev.source,
          hits: prev.hits + 1,
        });
      }
    } else {
      extraBeyondInFrame.push(det);
    }
  }

  return {
    foundMap: nextFound,
    foundCount: nextFound.size,
    totalTargets: targetSet.size,
    newlyFound,
    matchedInFrame,
    extraBeyondInFrame,
  };
}

// ── Mask Metrics Helper (for D-FINE 365 -> EdgeTAM Multi-Model) ──────────────

export function computeMaskMetrics(plane, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok || !plane || plane.length < check.width * check.height) {
    return { areaPx: 0, totalPx: 0, coveragePct: 0, bboxPx: null };
  }
  const w = check.width;
  const h = check.height;
  const totalPx = w * h;
  let areaPx = 0;
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      if (plane[rowOff + x]) {
        areaPx += 1;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  return {
    areaPx,
    totalPx,
    coveragePct: totalPx > 0 ? (areaPx / totalPx) * 100 : 0,
    bboxPx:
      areaPx > 0
        ? {
            x1: minX,
            y1: minY,
            x2: maxX + 1,
            y2: maxY + 1,
            w: maxX - minX + 1,
            h: maxY - minY + 1,
          }
        : null,
  };
}

// ── Formula-Safe RFC 4180 CSV & JSON Exporters ───────────────────────────────

const FORMULA_TRIGGER_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_TRIGGER_RE.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c])).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return `${JSON.stringify(
    {
      model: "dfine-small-obj365",
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE_NAME,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  )}\n`;
}
