// Pure, browser-free helpers & metadata for Bird Species Classification
// (/models/bird-species-classification/). Zero DOM / Worker / Web API dependencies so every
// softmax normalization, entropy/margin metric, ambiguity verdict, taxonomy tagger, crop clamp,
// detector-to-crop conversion, and formula-safe CSV / Darwin-Core JSON exporter is unit-testable.

export const MODEL_ID = "dennisjooo/Birds-Classifier-EfficientNetB2";
export const TASK = "image-classification";
export const ARCHITECTURE = "EfficientNet-B2";
export const CLASS_COUNT = 525;
export const DEVICE = "wasm";
export const DTYPE = "fp32";
export const SIZE_MB = 34;
export const LICENSE = "Apache-2.0";

// Stage 1 companion detector for the Multi-model Wildlife Pipeline (reuses models/rf-detr-nano/worker.js).
export const DETECTOR_MODEL_ID = "onnx-community/rfdetr_nano-ONNX";
export const DETECTOR_UPSTREAM = "roboflow/rf-detr";
export const DETECTOR_TASK = "object-detection";
export const DETECTOR_DEVICE = "wasm";
export const DETECTOR_DTYPE = "q8";
export const DETECTOR_SIZE_MB = 28.8;
export const DETECTOR_LICENSE = "Apache-2.0";
export const DETECTOR_FLOOR = 0.15;
export const DEFAULT_BIRD_THRESHOLD = 0.4;

export const MIN_TOP_K = 3;
export const DEFAULT_TOP_K = 5;
export const MAX_TOP_K = 10;
export const DEFAULT_CONFIDENCE_FLOOR = 0.25;

/**
 * Curated rights-cleared bird samples bundled inside models/bird-species-classification/.
 * Every asset is already ledgered in image-provenance/ledger.json — zero new rasters added.
 */
export const BIRD_SAMPLES = [
  {
    id: "flamingo",
    name: "American Flamingo",
    expectedSpecies: "AMERICAN FLAMINGO",
    file: "sample-flamingo.jpg",
    repoPath: "models/bird-species-classification/sample-flamingo.jpg",
    width: 1024,
    height: 680,
    alt: "Close-up photograph of a bright coral-orange American Flamingo with its downward-curved black-tipped bill against dark green foliage",
    creator: "Wilfredor",
    license: "CC0 1.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Phoenicopterus_ruber_in_S%C3%A3o_Paulo_Zoo.jpg",
    fieldNotes: "Portrait view with diagnostic curved filter-feeding bill and vibrant carotenoid plumage.",
    crops: [
      {
        id: "full",
        label: "Full frame",
        region: "Baseline",
        x: 0,
        y: 0,
        w: 1,
        h: 1,
        hypothesis: "Baseline full photograph showing head, curved bill, neck, and coral back plumage.",
      },
      {
        id: "head-beak",
        label: "Head & bill",
        region: "Anatomical cue",
        x: 0.36,
        y: 0.04,
        w: 0.36,
        h: 0.84,
        hypothesis: "Isolates the unmistakable black-tipped bent bill and pale yellow eye.",
      },
      {
        id: "plumage",
        label: "Back plumage (no head)",
        region: "Head occluded",
        x: 0.16,
        y: 0.62,
        w: 0.78,
        h: 0.38,
        hypothesis: "Occludes the head and bill completely to test coral feather texture alone.",
      },
      {
        id: "shifted",
        label: "Foliage + neck edge",
        region: "Shifted crop",
        x: 0.0,
        y: 0.05,
        w: 0.48,
        h: 0.78,
        hypothesis: "Off-center crop dominated by green foliage with only the curved orange neck.",
      },
    ],
  },
  {
    id: "bald-eagle",
    name: "Bald Eagle",
    expectedSpecies: "BALD EAGLE",
    file: "sample-bald-eagle.jpg",
    repoPath: "models/bird-species-classification/sample-bald-eagle.jpg",
    width: 681,
    height: 1024,
    alt: "Portrait photograph of an adult Bald Eagle with white head feathers, yellow hooked beak, and dark brown body feathers",
    creator: "Paul Friel",
    license: "CC BY 2.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Bald_Eagle_-_%22Helga%22_-_Haliaeetus_leucocephalus2.jpg",
    fieldNotes: "Portrait aspect ratio (681×1024); strong contrast between white hood, yellow cere/beak, and dark brown body.",
    crops: [
      {
        id: "full",
        label: "Full frame",
        region: "Baseline",
        x: 0,
        y: 0,
        w: 1,
        h: 1,
        hypothesis: "Full portrait combining white head, hooked yellow beak, and dark body plumage.",
      },
      {
        id: "head-beak",
        label: "White head & beak",
        region: "Anatomical cue",
        x: 0.08,
        y: 0.02,
        w: 0.84,
        h: 0.46,
        hypothesis: "Isolates the diagnostic white head, fierce yellow eye, and heavy hooked bill.",
      },
      {
        id: "plumage",
        label: "Brown body (no head)",
        region: "Head occluded",
        x: 0.0,
        y: 0.5,
        w: 0.82,
        h: 0.5,
        hypothesis: "Removes the white head and beak completely — dark brown feathers resemble many raptors.",
      },
      {
        id: "shifted",
        label: "Beak tip + backdrop",
        region: "Shifted crop",
        x: 0.44,
        y: 0.04,
        w: 0.54,
        h: 0.42,
        hypothesis: "Off-center crop with mostly green bokeh and the yellow hooked beak.",
      },
    ],
  },
  {
    id: "peacock",
    name: "Indian Peacock",
    expectedSpecies: "PEACOCK",
    file: "sample-peacock.jpg",
    repoPath: "models/bird-species-classification/sample-peacock.jpg",
    width: 350,
    height: 263,
    alt: "Close-up of an Indian Peacock head displaying iridescent blue crown feathers, fan-tipped crest plumes, white eye stripe, and beak",
    creator: "M. Betley",
    license: "CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Pavo_cristatus_head001xx.jpg",
    fieldNotes: "Compact headshot (350×263) rich in crest plumes and metallic blue-green neck iridescence.",
    crops: [
      {
        id: "full",
        label: "Full frame",
        region: "Baseline",
        x: 0,
        y: 0,
        w: 1,
        h: 1,
        hypothesis: "Full headshot showing fan-tipped crest, white eye stripe, and blue neck.",
      },
      {
        id: "head-beak",
        label: "Crest, eye & bill",
        region: "Anatomical cue",
        x: 0.06,
        y: 0.0,
        w: 0.84,
        h: 0.76,
        hypothesis: "Focuses tightly on the crown crest, white facial markings, and bill.",
      },
      {
        id: "plumage",
        label: "Neck & coverts (no head)",
        region: "Head occluded",
        x: 0.0,
        y: 0.56,
        w: 0.65,
        h: 0.44,
        hypothesis: "Hides the crest and eye — iridescent blue-green feathers only.",
      },
      {
        id: "shifted",
        label: "Crown crest plumes",
        region: "Shifted crop",
        x: 0.04,
        y: 0.0,
        w: 0.48,
        h: 0.54,
        hypothesis: "Only the delicate fan-tipped crest plumes against bright grass bokeh.",
      },
    ],
  },
  {
    id: "puffin",
    name: "Atlantic Puffin",
    expectedSpecies: "PUFFIN",
    file: "sample-puffin.jpg",
    repoPath: "models/bird-species-classification/sample-puffin.jpg",
    width: 1024,
    height: 683,
    alt: "An Atlantic Puffin standing on a mossy cliff rock spreading its dark wings, showing its colourful striped bill and orange webbed feet",
    creator: "Boaworm",
    license: "CC BY 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Puffin_Latrabjarg_Iceland.jpg",
    fieldNotes: "Full-body seabird on rock with diagnostic orange-striped triangular bill and spread wings.",
    crops: [
      {
        id: "full",
        label: "Full frame",
        region: "Baseline",
        x: 0,
        y: 0,
        w: 1,
        h: 1,
        hypothesis: "Full seabird posture with triangular striped bill, black-and-white body, and orange feet.",
      },
      {
        id: "head-beak",
        label: "Triangular bill & face",
        region: "Anatomical cue",
        x: 0.22,
        y: 0.14,
        w: 0.28,
        h: 0.38,
        hypothesis: "Isolates the brightly grooved breeding bill and grey cheek patch.",
      },
      {
        id: "plumage",
        label: "Spread wing (no head)",
        region: "Head occluded",
        x: 0.52,
        y: 0.08,
        w: 0.45,
        h: 0.46,
        hypothesis: "Hides the striped bill and orange feet — tests dark seabird wing alone.",
      },
      {
        id: "shifted",
        label: "Belly & orange feet",
        region: "Shifted crop",
        x: 0.3,
        y: 0.44,
        w: 0.48,
        h: 0.52,
        hypothesis: "White belly, webbed orange feet, and lichen-covered cliff rock without the head.",
      },
    ],
  },
];

/**
 * Verified non-bird control photographs from media/assets/ (ledgered in image-provenance/ledger.json).
 * Used honestly to demonstrate closed-set forced-choice behavior (classifier always picks a bird)
 * versus two-stage RF-DETR gating (detector finds 0 birds and prevents hallucinated species IDs).
 */
export const CONTROL_SAMPLES = [
  {
    id: "dog-outdoor",
    name: "Dog on Grass (Non-Bird Control)",
    expectedSpecies: null,
    isNonBirdControl: true,
    file: "dog-outdoor.jpg",
    repoPath: "media/assets/dog-outdoor.jpg",
    width: 1275,
    height: 978,
    alt: "A dog standing outdoors on grass in front of a wire fence — non-bird control photo",
    creator: "Collins, Tudor Washington",
    license: "CC BY 4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3APortrait_of_a_dog_standing_on_the_grass_(AM_76499-1).jpg",
    fieldNotes: "Non-bird negative control: tests whether closed-set softmax hallucinates a bird vs RF-DETR gating.",
  },
  {
    id: "obj-river",
    name: "Yosemite River (Empty Habitat)",
    expectedSpecies: null,
    isNonBirdControl: true,
    file: "obj-river.jpg",
    repoPath: "media/assets/obj-river.jpg",
    width: 1280,
    height: 848,
    alt: "A river and mountain valley in Yosemite with trees and water and no visible birds — empty habitat control",
    creator: "King of Hearts",
    license: "CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Valley_View_Yosemite_August_2013_002.jpg",
    fieldNotes: "Empty wildlife habitat with zero birds present — tests empty-frame rejection in Stage 1.",
  },
];

/** Resolve a sample's relative URL from either Overview (depth=0) or a rung subfolder (depth=1). */
export function sampleRelativeUrl(sample, depth = 1) {
  if (!sample) return "";
  if (sample.repoPath.startsWith("models/bird-species-classification/")) {
    return depth === 0 ? sample.file : `../${sample.file}`;
  }
  return depth === 0 ? `../../${sample.repoPath}` : `../../../${sample.repoPath}`;
}

/**
 * Format an ALL-CAPS BIRDS 525 SPECIES dataset label ("AMERICAN FLAMINGO", "RED-TAILED HAWK")
 * into clean Title Case for display.
 */
export function prettySpeciesName(label) {
  const raw = String(label ?? "").trim();
  if (!raw) return "Unknown Species";
  return raw
    .toLowerCase()
    .replace(/(^|[\s\-/('"])([a-z])/g, (_, sep, ch) => `${sep}${ch.toUpperCase()}`);
}

/**
 * Normalize raw image-classification outputs into a deduplicated, descending-sorted top-K list
 * with clamped probabilities in [0, 1].
 */
export function normalizePredictions(raw, { topK = MAX_TOP_K } = {}) {
  const list = Array.isArray(raw) ? raw : raw ? [raw] : [];
  const limit = Math.max(1, Math.min(CLASS_COUNT, Math.round(Number(topK) || MAX_TOP_K)));
  const bestByLabel = new Map();

  for (const item of list) {
    if (!item || typeof item !== "object") continue;
    const rawLabel = String(item.label ?? "").trim();
    if (!rawLabel) continue;
    const numScore = Number(item.score);
    const score = Number.isFinite(numScore) ? Math.max(0, Math.min(1, numScore)) : 0;
    const prev = bestByLabel.get(rawLabel);
    if (prev == null || score > prev) {
      bestByLabel.set(rawLabel, score);
    }
  }

  return [...bestByLabel.entries()]
    .map(([label, score]) => ({
      label,
      displayName: prettySpeciesName(label),
      score,
      pct: score * 100,
    }))
    .sort((a, b) => b.score - a.score || a.label.localeCompare(b.label))
    .slice(0, limit)
    .map((entry, idx) => ({
      rank: idx + 1,
      ...entry,
    }));
}

/**
 * Slice a cached top-10 prediction list by live Top-K (3..10) and confidence floor (0..1)
 * without re-running model inference.
 */
export function filterTopK(predictions, { topK = DEFAULT_TOP_K, minConfidence = 0 } = {}) {
  const norm = normalizePredictions(predictions, { topK: MAX_TOP_K });
  const k = Math.max(MIN_TOP_K, Math.min(MAX_TOP_K, Math.round(Number(topK) || DEFAULT_TOP_K)));
  const floor = Number.isFinite(Number(minConfidence))
    ? Math.max(0, Math.min(1, Number(minConfidence)))
    : 0;

  const sliced = norm.slice(0, k);
  const visible = sliced.map((entry) => ({
    ...entry,
    meetsFloor: entry.score >= floor,
  }));
  const passing = visible.filter((entry) => entry.meetsFloor);
  const sumTopK = sliced.reduce((acc, e) => acc + e.score, 0);
  const residualMass = Math.max(0, 1 - sumTopK);

  return {
    topK: k,
    minConfidence: floor,
    visible,
    passing,
    passingCount: passing.length,
    belowFloorCount: visible.length - passing.length,
    totalAvailable: norm.length,
    sumTopK: Math.min(1, sumTopK),
    residualMass,
  };
}

/**
 * Compute calibration diagnostics from a ranked top-K species distribution:
 *   - top1 / top2 scores and top-1 vs top-2 margin
 *   - Shannon entropy (bits) over the top-K probabilities plus residual tail mass (1 - sum(topK))
 *   - normalized entropy in [0, 1] and effective species count (perplexity = 2^H)
 */
export function computeConfidenceMetrics(predictions) {
  const norm = normalizePredictions(predictions, { topK: MAX_TOP_K });
  if (norm.length === 0) {
    return {
      top1: null,
      top2: null,
      margin: 0,
      marginPct: 0,
      sumTopK: 0,
      residualMass: 1,
      entropyBits: 0,
      maxEntropyBits: 0,
      normalizedEntropy: 0,
      effectiveSpecies: 0,
    };
  }

  const top1 = norm[0];
  const top2 = norm[1] || null;
  const rawSum = norm.reduce((acc, e) => acc + e.score, 0);
  const scale = rawSum > 1 ? rawSum : 1;
  const probs = norm.map((e) => e.score / scale);
  const sumTopK = Math.min(1, rawSum);
  const residualMass = Math.max(0, 1 - rawSum);

  const buckets = probs.slice();
  if (residualMass > 1e-6) {
    buckets.push(residualMass);
  }

  let entropyBits = 0;
  for (const p of buckets) {
    if (p > 1e-12) {
      entropyBits -= p * Math.log2(p);
    }
  }
  const maxEntropyBits = buckets.length > 1 ? Math.log2(buckets.length) : 0;
  const normalizedEntropy = maxEntropyBits > 0 ? Math.min(1, Math.max(0, entropyBits / maxEntropyBits)) : 0;
  const effectiveSpecies = Math.pow(2, entropyBits);
  const margin = Math.max(0, top1.score - (top2 ? top2.score : 0));

  return {
    top1,
    top2,
    margin,
    marginPct: margin * 100,
    sumTopK,
    residualMass,
    entropyBits,
    maxEntropyBits,
    normalizedEntropy,
    effectiveSpecies,
  };
}

/**
 * Produce an honest ambiguity verdict from top-1 score and top-1/top-2 margin.
 * Exact labels:
 *   - "Confident ID"
 *   - "Close Lookalike"
 *   - "Uncertain — check crop"
 */
export function classifyAmbiguityVerdict(
  predictions,
  { confidentFloor = 0.75, uncertainFloor = 0.35, marginFloor = 0.35 } = {},
) {
  const metrics = computeConfidenceMetrics(predictions);
  if (!metrics.top1 || metrics.top1.score < uncertainFloor) {
    const pct = metrics.top1 ? `${(metrics.top1.score * 100).toFixed(1)}%` : "0.0%";
    return {
      code: "uncertain",
      label: "Uncertain — check crop",
      tone: "bad",
      reason: `Top-1 probability (${pct}) is below ${(uncertainFloor * 100).toFixed(0)}%; tighten crop or check lighting.`,
    };
  }
  if (metrics.top1.score >= confidentFloor && metrics.margin >= marginFloor) {
    return {
      code: "confident",
      label: "Confident ID",
      tone: "good",
      reason: `Top-1 (${(metrics.top1.score * 100).toFixed(1)}%) leads #2 by ${(metrics.margin * 100).toFixed(1)} pp.`,
    };
  }
  return {
    code: "lookalike",
    label: "Close Lookalike",
    tone: "warn",
    reason: metrics.top2
      ? `Top-1 (${metrics.top1.displayName}) leads ${metrics.top2.displayName} by only ${(metrics.margin * 100).toFixed(1)} pp.`
      : `Moderate confidence (${(metrics.top1.score * 100).toFixed(1)}%) — review runner-up species.`,
  };
}

const TAXONOMY_RULES = [
  {
    pattern: /\b(FLAMINGO)\b/i,
    familyGroup: "Phoenicopteridae · Flamingos",
    habitatTags: ["Coastal lagoons", "Shallow wetlands", "Alkaline lakes"],
    plumageCues: ["Bent filter-feeding bill", "Long neck & legs", "Pink/coral plumage"],
  },
  {
    pattern: /\b(EAGLE|HAWK|FALCON|OSPREY|KESTREL|HARRIER|KITE|BUZZARD|CONDOR|VULTURE|CARACARA|SECRETARY)\b/i,
    familyGroup: "Accipitriformes / Falconiformes · Raptors",
    habitatTags: ["Open sky", "Cliffs & tall trees", "Coastal rivers"],
    plumageCues: ["Hooked raptorial beak", "Sharp brow ridge", "Broad soaring wings"],
  },
  {
    pattern: /\b(OWL)\b/i,
    familyGroup: "Strigiformes · Owls",
    habitatTags: ["Woodlands", "Nocturnal meadows", "Barns & hollows"],
    plumageCues: ["Facial disc", "Forward-facing eyes", "Cryptic barred plumage"],
  },
  {
    pattern: /\b(PUFFIN|AUK|GUILLEMOT|MURRE|RAZORBILL|ALBATROSS|PETREL|SHEARWATER|GANNET|BOOBY|FRIGATE|PELICAN|CORMORANT|GULL|TERN|SKUA|TROPICBIRD)\b/i,
    familyGroup: "Alcidae / Charadriiformes · Seabirds",
    habitatTags: ["Sea cliffs", "Open ocean", "Rocky islands"],
    plumageCues: ["Waterproof plumage", "Webbed feet", "Fish-catching bill"],
  },
  {
    pattern: /\b(PENGUIN)\b/i,
    familyGroup: "Spheniscidae · Penguins",
    habitatTags: ["Southern oceans", "Subantarctic coasts", "Ice shelves"],
    plumageCues: ["Countershaded black-and-white body", "Flipper wings"],
  },
  {
    pattern: /\b(PEACOCK|PEAFOWL|PHEASANT|QUAIL|GROUSE|PARTRIDGE|TURKEY|GUINEAFOWL|TRAGOPAN|CURASSOW|CHACHALACA|MONAL)\b/i,
    familyGroup: "Phasianidae · Peafowl & Gamebirds",
    habitatTags: ["Forest edges", "Scrubland", "Open grasslands"],
    plumageCues: ["Ornamental crest or train", "Iridescent coverts", "Short stout bill"],
  },
  {
    pattern: /\b(DUCK|GOOSE|SWAN|TEAL|MALLARD|MERGANSER|EIDER|SHOVELER|PINTAIL|WIGEON|GREBE|LOON|COOT|MOORHEN)\b/i,
    familyGroup: "Anatidae · Waterfowl",
    habitatTags: ["Freshwater lakes", "Marshes", "Estuaries"],
    plumageCues: ["Flattened lamellate bill", "Webbed feet", "Speculum wing patch"],
  },
  {
    pattern: /\b(HERON|EGRET|BITTERN|STORK|CRANE|IBIS|SPOONBILL|SHOEBILL|AVOCET|STILT|PLOVER|SANDPIPER|CURLEW|SNIPE|OYSTERCATCHER|LAPWING|JACANA)\b/i,
    familyGroup: "Ardeidae / Shorebirds · Waders",
    habitatTags: ["Wetlands & mudflats", "Riverbanks", "Tidal flats"],
    plumageCues: ["Long wading legs", "Spear or probing bill", "Slender neck"],
  },
  {
    pattern: /\b(PARROT|MACAW|COCKATOO|LORIKEET|PARAKEET|CONURE|LOVEBIRD|BUDGERIGAR|KEA|KAKAPO|ROSELLAS?|AMAZONA?)\b/i,
    familyGroup: "Psittaciformes · Parrots & Macaws",
    habitatTags: ["Tropical canopy", "Woodland savannas", "Subtropical forests"],
    plumageCues: ["Curved zygodactyl bill", "Vibrant green/red/blue plumage"],
  },
  {
    pattern: /\b(TOUCAN|ARACARI|HORNBILL|BARBET|JACAMAR|MOTMOT|TROGON|QUETZAL|HOOPOE|BEE EATER|ROLLER)\b/i,
    familyGroup: "Piciformes / Bucerotiformes · Tropical Canopy",
    habitatTags: ["Rainforest canopy", "Cloud forests", "Wooded savannas"],
    plumageCues: ["Oversized colourful bill", "Bold throat & breast contrast"],
  },
  {
    pattern: /\b(HUMMINGBIRD|SUNBIRD|HONEYEATER|WOODSTAR|HERMIT|SYLPH|COQUETTE|VIOLETEAR|MANGO)\b/i,
    familyGroup: "Trochilidae / Nectarivores · Hummingbirds",
    habitatTags: ["Flowering gardens", "Cloud forests", "Tropical edges"],
    plumageCues: ["Needle-thin nectar bill", "Iridescent gorget", "Compact hovering wings"],
  },
  {
    pattern: /\b(KINGFISHER|KOOKABURRA|WOODPECKER|FLICKER|SAPSUCKER|NUTHATCH)\b/i,
    familyGroup: "Alcedinidae / Picidae · Perching Specialists",
    habitatTags: ["Wooded streams", "Mature timber", "Forest clearings"],
    plumageCues: ["Dagger or chisel bill", "Bold facial striping", "Compact posture"],
  },
  {
    pattern: /\b(CROW|RAVEN|JAY|MAGPIE|JACKDAW|ROOK|CHOUGH|NUTCRACKER|DRONGO|MYNA|STARLING|GRACKLE|BLACKBIRD)\b/i,
    familyGroup: "Corvidae / Sturnidae · Corvids & Allies",
    habitatTags: ["Woodlands", "Urban parks", "Farmland & cliffs"],
    plumageCues: ["Stout omnivorous bill", "Glossy or boldly patterned wings"],
  },
  {
    pattern: /\b(WARBLER|FINCH|SPARROW|ROBIN|THRUSH|SWALLOW|WREN|ORIOLE|TANAGER|CARDINAL|GROSBEAK|BUNTING|BLUEBIRD|TIT|CHICKADEE|LARK|PIPIT|WAGTAIL|SHRIKE|VIREO|FLYCATCHER|CHAT|REDSTART|BULBUL|WEAVER|WAXWING|GOLDCREST|KINGLET|CUCKOO|DOVE|PIGEON)\b/i,
    familyGroup: "Passeriformes · Songbirds & Perching Birds",
    habitatTags: ["Hedgerows & gardens", "Deciduous woods", "Shrublands"],
    plumageCues: ["Perching posture", "Wing bars & eye-ring", "Conical or slender bill"],
  },
];

/**
 * Derive lightweight field-guide taxonomy/habitat/plumage display tags from a species label.
 * Clearly marked as client-side ornithological display context (EfficientNet-B2 outputs species
 * probabilities only).
 */
export function inferSpeciesProfile(rawLabel) {
  const cleanRaw = String(rawLabel ?? "").trim();
  const displayName = prettySpeciesName(cleanRaw);
  for (const rule of TAXONOMY_RULES) {
    if (rule.pattern.test(cleanRaw)) {
      return {
        rawLabel: cleanRaw,
        displayName,
        familyGroup: rule.familyGroup,
        habitatTags: rule.habitatTags.slice(),
        plumageCues: rule.plumageCues.slice(),
        isHeuristicContext: true,
      };
    }
  }
  return {
    rawLabel: cleanRaw,
    displayName,
    familyGroup: "Aves · 525-species taxonomy",
    habitatTags: ["Natural habitat varies by region"],
    plumageCues: ["Bill shape", "Head pattern", "Wing plumage"],
    isHeuristicContext: true,
  };
}

/**
 * Clamp a crop rectangle { x, y, w, h } strictly inside [0, imgW] x [0, imgH] with a safe minimum
 * edge length so tiny drags or out-of-frame boxes never yield 0x0 crops or NaN coordinates.
 */
export function clampCropRect(rect, imgW, imgH, { minSize = 16 } = {}) {
  const W = Math.max(0, Math.round(Number(imgW) || 0));
  const H = Math.max(0, Math.round(Number(imgH) || 0));
  if (W <= 0 || H <= 0) {
    return { x: 0, y: 0, w: 0, h: 0, areaPct: 0, wasClamped: true };
  }

  const minW = Math.min(W, Math.max(1, Math.round(Number(minSize) || 16)));
  const minH = Math.min(H, Math.max(1, Math.round(Number(minSize) || 16)));

  let rawX = Number(rect?.x);
  let rawY = Number(rect?.y);
  let rawW = Number(rect?.w);
  let rawH = Number(rect?.h);

  if (!Number.isFinite(rawX)) rawX = 0;
  if (!Number.isFinite(rawY)) rawY = 0;
  if (!Number.isFinite(rawW)) rawW = W;
  if (!Number.isFinite(rawH)) rawH = H;

  if (rawW < 0) {
    rawX += rawW;
    rawW = -rawW;
  }
  if (rawH < 0) {
    rawY += rawH;
    rawH = -rawH;
  }

  const reqX = rawX;
  const reqY = rawY;
  const reqW = rawW;
  const reqH = rawH;

  let w = Math.max(minW, Math.min(W, Math.round(rawW)));
  let h = Math.max(minH, Math.min(H, Math.round(rawH)));
  let x = Math.round(rawX);
  let y = Math.round(rawY);

  if (x < 0) x = 0;
  if (y < 0) y = 0;
  if (x + w > W) x = Math.max(0, W - w);
  if (y + h > H) y = Math.max(0, H - h);

  const wasClamped = x !== Math.round(reqX) || y !== Math.round(reqY) || w !== Math.round(reqW) || h !== Math.round(reqH);
  const areaPct = ((w * h) / (W * H)) * 100;

  return { x, y, w, h, areaPct, wasClamped };
}

/** Convert a normalized [0..1] crop preset into clamped pixel coordinates for (imgW, imgH). */
export function normalizedCropToPixels(normRect, imgW, imgH, opts = {}) {
  const W = Math.max(0, Number(imgW) || 0);
  const H = Math.max(0, Number(imgH) || 0);
  const nx = Math.max(0, Math.min(1, Number(normRect?.x) || 0));
  const ny = Math.max(0, Math.min(1, Number(normRect?.y) || 0));
  const nw = Math.max(0, Math.min(1, Number(normRect?.w) || 1));
  const nh = Math.max(0, Math.min(1, Number(normRect?.h) || 1));
  return clampCropRect({ x: nx * W, y: ny * H, w: nw * W, h: nh * H }, W, H, opts);
}

/**
 * Convert an RF-DETR Nano pixel bounding box { xmin, ymin, xmax, ymax } into a padded, clamped
 * crop rectangle { x, y, w, h, areaPct, wasClamped } ready for Stage 2 bird species cropping.
 */
export function bboxToCropRect(box, imgW, imgH, { paddingRatio = 0.08, minSize = 24 } = {}) {
  const W = Math.max(0, Math.round(Number(imgW) || 0));
  const H = Math.max(0, Math.round(Number(imgH) || 0));
  if (W <= 0 || H <= 0 || !box || typeof box !== "object") {
    return { x: 0, y: 0, w: 0, h: 0, areaPct: 0, wasClamped: true };
  }

  const rawX1 = Number.isFinite(Number(box.xmin)) ? Number(box.xmin) : 0;
  const rawY1 = Number.isFinite(Number(box.ymin)) ? Number(box.ymin) : 0;
  const rawX2 = Number.isFinite(Number(box.xmax)) ? Number(box.xmax) : 0;
  const rawY2 = Number.isFinite(Number(box.ymax)) ? Number(box.ymax) : 0;

  const loX = Math.max(0, Math.min(W, Math.min(rawX1, rawX2)));
  const hiX = Math.max(0, Math.min(W, Math.max(rawX1, rawX2)));
  const loY = Math.max(0, Math.min(H, Math.min(rawY1, rawY2)));
  const hiY = Math.max(0, Math.min(H, Math.max(rawY1, rawY2)));

  const bw = hiX - loX;
  const bh = hiY - loY;
  const pad = Number.isFinite(Number(paddingRatio)) ? Math.max(0, Math.min(0.4, Number(paddingRatio))) : 0.08;
  const padX = bw * pad;
  const padY = bh * pad;

  const x1 = Math.max(0, loX - padX);
  const y1 = Math.max(0, loY - padY);
  const x2 = Math.min(W, hiX + padX);
  const y2 = Math.min(H, hiY + padY);

  const clamped = clampCropRect({ x: x1, y: y1, w: x2 - x1, h: y2 - y1 }, W, H, { minSize });
  const outOfBoundsInput = rawX1 < 0 || rawY1 < 0 || rawX2 > W || rawY2 > H;
  return {
    ...clamped,
    wasClamped: clamped.wasClamped || outOfBoundsInput,
  };
}

/**
 * Filter RF-DETR Nano detections by confidence threshold and optional bird-only filter.
 * Assigns stable IDs ("bird-1", "bird-2", …) sorted descending by detector score.
 */
export function filterBirdDetections(
  detections,
  { threshold = DEFAULT_BIRD_THRESHOLD, birdOnly = true, width = null, height = null } = {},
) {
  if (!Array.isArray(detections) || detections.length === 0) return [];
  const thr = Number.isFinite(Number(threshold)) ? Math.max(0, Math.min(1, Number(threshold))) : DEFAULT_BIRD_THRESHOLD;
  const hasDims = Number(width) > 0 && Number(height) > 0;
  const W = hasDims ? Number(width) : 0;
  const H = hasDims ? Number(height) : 0;

  const kept = [];
  for (const d of detections) {
    if (!d || typeof d !== "object" || !d.box) continue;
    const score = Number(d.score);
    if (!Number.isFinite(score) || score < thr) continue;
    const label = String(d.label ?? "unknown").trim() || "unknown";
    if (birdOnly && label.toLowerCase() !== "bird") continue;

    const rawX1 = Number.isFinite(Number(d.box.xmin)) ? Number(d.box.xmin) : 0;
    const rawY1 = Number.isFinite(Number(d.box.ymin)) ? Number(d.box.ymin) : 0;
    const rawX2 = Number.isFinite(Number(d.box.xmax)) ? Number(d.box.xmax) : 0;
    const rawY2 = Number.isFinite(Number(d.box.ymax)) ? Number(d.box.ymax) : 0;

    const xmin = hasDims ? Math.max(0, Math.min(W, Math.min(rawX1, rawX2))) : Math.min(rawX1, rawX2);
    const xmax = hasDims ? Math.max(xmin, Math.min(W, Math.max(rawX1, rawX2))) : Math.max(rawX1, rawX2);
    const ymin = hasDims ? Math.max(0, Math.min(H, Math.min(rawY1, rawY2))) : Math.min(rawY1, rawY2);
    const ymax = hasDims ? Math.max(ymin, Math.min(H, Math.max(rawY1, rawY2))) : Math.max(rawY1, rawY2);

    kept.push({
      label,
      score,
      box: { xmin, ymin, xmax, ymax },
      width: Math.max(0, xmax - xmin),
      height: Math.max(0, ymax - ymin),
      area: Math.max(0, xmax - xmin) * Math.max(0, ymax - ymin),
    });
  }

  kept.sort((a, b) => b.score - a.score || b.area - a.area || a.label.localeCompare(b.label));
  return kept.map((det, idx) => ({
    id: `${birdOnly ? "bird" : "det"}-${idx + 1}`,
    index: idx,
    ...det,
  }));
}

/**
 * Compare a full-frame species prediction against a cropped-region prediction (used by both
 * Wild occlusion lab and Multi-model detector-cropped species identification).
 */
export function compareFullVsCrop(fullLabels, cropLabels) {
  const fullNorm = normalizePredictions(fullLabels, { topK: MAX_TOP_K });
  const cropNorm = normalizePredictions(cropLabels, { topK: MAX_TOP_K });
  const fullTop = fullNorm[0] || null;
  const cropTop = cropNorm[0] || null;

  if (!fullTop || !cropTop) {
    return {
      sameSpecies: false,
      fullTop,
      cropTop,
      top1DeltaPp: 0,
      fullTargetInCropScore: null,
      verdict: "incomplete",
      summary: "Run both full-frame and cropped classification to compare.",
    };
  }

  const sameSpecies = fullTop.label === cropTop.label;
  const top1DeltaPp = (cropTop.score - fullTop.score) * 100;
  const matchInCrop = cropNorm.find((e) => e.label === fullTop.label);
  const fullTargetInCropScore = matchInCrop ? matchInCrop.score : null;

  let verdict = "maintained";
  let summary = "";
  if (!sameSpecies) {
    verdict = "shifted";
    summary = `Species shifted from ${fullTop.displayName} (${(fullTop.score * 100).toFixed(1)}%) to ${cropTop.displayName} (${(cropTop.score * 100).toFixed(1)}%).`;
  } else if (top1DeltaPp >= 2.0) {
    verdict = "strengthened";
    summary = `Crop strengthened ${cropTop.displayName} by +${top1DeltaPp.toFixed(1)} pp (${(fullTop.score * 100).toFixed(1)}% → ${(cropTop.score * 100).toFixed(1)}%).`;
  } else if (top1DeltaPp <= -5.0) {
    verdict = "weakened";
    summary = `Same species (${cropTop.displayName}), but confidence dropped ${top1DeltaPp.toFixed(1)} pp (${(fullTop.score * 100).toFixed(1)}% → ${(cropTop.score * 100).toFixed(1)}%).`;
  } else {
    verdict = "maintained";
    summary = `Crop maintained ${cropTop.displayName} (${(cropTop.score * 100).toFixed(1)}%, Δ ${top1DeltaPp >= 0 ? "+" : ""}${top1DeltaPp.toFixed(1)} pp).`;
  }

  return {
    sameSpecies,
    fullTop,
    cropTop,
    top1DeltaPp,
    fullTargetInCropScore,
    verdict,
    summary,
  };
}

/**
 * Compute biodiversity checklist summary metrics over a batch of classified bird sightings.
 */
export function summarizeChecklist(sightings, { confidenceFloor = DEFAULT_CONFIDENCE_FLOOR } = {}) {
  const list = Array.isArray(sightings) ? sightings : [];
  const floor = Number.isFinite(Number(confidenceFloor)) ? Math.max(0, Math.min(1, Number(confidenceFloor))) : DEFAULT_CONFIDENCE_FLOOR;
  const speciesMap = new Map();
  const verdictBreakdown = { confident: 0, lookalike: 0, uncertain: 0 };

  let classifiedCount = 0;
  let acceptedCount = 0;
  let flaggedCount = 0;
  let scoreSum = 0;

  for (const s of list) {
    if (!s || !Array.isArray(s.labels) || s.labels.length === 0) continue;
    classifiedCount += 1;
    const metrics = computeConfidenceMetrics(s.labels);
    const verdict = classifyAmbiguityVerdict(s.labels);
    if (verdictBreakdown[verdict.code] != null) verdictBreakdown[verdict.code] += 1;
    const top = metrics.top1;
    scoreSum += top.score;

    if (top.score >= floor) {
      acceptedCount += 1;
      const cur = speciesMap.get(top.label) || {
        label: top.label,
        displayName: top.displayName,
        count: 0,
        maxScore: 0,
        familyGroup: inferSpeciesProfile(top.label).familyGroup,
      };
      cur.count += 1;
      if (top.score > cur.maxScore) cur.maxScore = top.score;
      speciesMap.set(top.label, cur);
    } else {
      flaggedCount += 1;
    }
  }

  const speciesCounts = [...speciesMap.values()].sort(
    (a, b) => b.count - a.count || b.maxScore - a.maxScore || a.displayName.localeCompare(b.displayName),
  );

  return {
    totalPhotos: list.length,
    classifiedCount,
    acceptedCount,
    flaggedCount,
    uniqueSpeciesCount: speciesCounts.length,
    speciesCounts,
    meanTop1Confidence: classifiedCount > 0 ? scoreSum / classifiedCount : 0,
    verdictBreakdown,
    confidenceFloor: floor,
  };
}

/**
 * Escape a single RFC 4180 CSV cell AND neutralize spreadsheet formula injection
 * (cells starting with =, +, -, @, tab, CR, or LF — optionally preceded by spaces/tabs).
 */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Export classified field sightings into formula-safe RFC 4180 CSV with snapshot-aligned metadata.
 */
export function formatSightingsCsv(sightings, { confidenceFloor = DEFAULT_CONFIDENCE_FLOOR } = {}) {
  const floor = Number.isFinite(Number(confidenceFloor)) ? Math.max(0, Math.min(1, Number(confidenceFloor))) : DEFAULT_CONFIDENCE_FLOOR;
  const rows = [
    "sighting_id,file_name,width,height,top1_species,top1_confidence,top2_species,top2_confidence,margin,entropy_bits,verdict,meets_floor,confidence_floor,family_group,inference_ms,captured_at",
  ];

  const list = Array.isArray(sightings) ? sightings : [];
  list.forEach((s, idx) => {
    if (!s || !Array.isArray(s.labels) || s.labels.length === 0) return;
    const metrics = computeConfidenceMetrics(s.labels);
    const verdict = classifyAmbiguityVerdict(s.labels);
    const profile = inferSpeciesProfile(metrics.top1.label);
    const meetsFloor = metrics.top1.score >= floor;
    rows.push(
      [
        escapeCsvCell(s.id || `sighting-${idx + 1}`),
        escapeCsvCell(s.fileName || s.name || `photo-${idx + 1}.jpg`),
        escapeCsvCell(Math.round(Number(s.width) || 0)),
        escapeCsvCell(Math.round(Number(s.height) || 0)),
        escapeCsvCell(metrics.top1.displayName),
        escapeCsvCell(metrics.top1.score.toFixed(4)),
        escapeCsvCell(metrics.top2 ? metrics.top2.displayName : ""),
        escapeCsvCell(metrics.top2 ? metrics.top2.score.toFixed(4) : ""),
        escapeCsvCell(metrics.margin.toFixed(4)),
        escapeCsvCell(metrics.entropyBits.toFixed(3)),
        escapeCsvCell(verdict.label),
        escapeCsvCell(meetsFloor ? "true" : "false"),
        escapeCsvCell(floor.toFixed(2)),
        escapeCsvCell(profile.familyGroup),
        escapeCsvCell(Math.round(Number(s.ms) || 0)),
        escapeCsvCell(s.capturedAt || ""),
      ].join(","),
    );
  });

  return rows.join("\n");
}

/**
 * Export classified sightings as a Darwin-Core-inspired field checklist JSON document.
 */
export function formatDarwinCoreJson(sightings, meta = {}) {
  const floor = Number.isFinite(Number(meta.confidenceFloor))
    ? Math.max(0, Math.min(1, Number(meta.confidenceFloor)))
    : DEFAULT_CONFIDENCE_FLOOR;
  const list = Array.isArray(sightings) ? sightings : [];
  const summary = summarizeChecklist(list, { confidenceFloor: floor });

  const occurrences = [];
  list.forEach((s, idx) => {
    if (!s || !Array.isArray(s.labels) || s.labels.length === 0) return;
    const norm = normalizePredictions(s.labels, { topK: 5 });
    const metrics = computeConfidenceMetrics(norm);
    const verdict = classifyAmbiguityVerdict(norm);
    const profile = inferSpeciesProfile(metrics.top1.label);
    occurrences.push({
      occurrenceID: String(s.id || `obs-${idx + 1}`),
      basisOfRecord: "MachineObservation",
      vernacularName: metrics.top1.displayName,
      rawDatasetLabel: metrics.top1.label,
      identificationConfidence: Number(metrics.top1.score.toFixed(4)),
      runnerUpVernacularName: metrics.top2 ? metrics.top2.displayName : null,
      runnerUpConfidence: metrics.top2 ? Number(metrics.top2.score.toFixed(4)) : null,
      top2Margin: Number(metrics.margin.toFixed(4)),
      entropyBits: Number(metrics.entropyBits.toFixed(3)),
      ambiguityVerdict: verdict.label,
      meetsConfidenceFloor: metrics.top1.score >= floor,
      identificationRemarks: verdict.reason,
      familyGroupHint: profile.familyGroup,
      habitatHints: profile.habitatTags,
      mediaFileName: String(s.fileName || s.name || `photo-${idx + 1}.jpg`),
      mediaDimensions: {
        width: Math.round(Number(s.width) || 0),
        height: Math.round(Number(s.height) || 0),
      },
      inferenceMs: Math.round(Number(s.ms) || 0),
      eventDate: s.capturedAt || meta.generatedAt || new Date().toISOString(),
      topK: norm.map((e) => ({
        rank: e.rank,
        vernacularName: e.displayName,
        rawLabel: e.label,
        score: Number(e.score.toFixed(4)),
      })),
    });
  });

  return JSON.stringify(
    {
      schema: "darwin-core-bird-checklist-v1",
      generatedAt: meta.generatedAt || new Date().toISOString(),
      model: {
        id: MODEL_ID,
        architecture: ARCHITECTURE,
        task: TASK,
        classes: CLASS_COUNT,
        device: DEVICE,
        dtype: DTYPE,
        license: LICENSE,
      },
      snapshotMeta: {
        confidenceFloor: Number(floor.toFixed(2)),
        totalPhotosInRoll: summary.totalPhotos,
        classifiedPhotos: summary.classifiedCount,
        acceptedSightings: summary.acceptedCount,
        flaggedBelowFloor: summary.flaggedCount,
        uniqueSpeciesAccepted: summary.uniqueSpeciesCount,
      },
      speciesTally: summary.speciesCounts.map((sp) => ({
        vernacularName: sp.displayName,
        rawLabel: sp.label,
        count: sp.count,
        peakConfidence: Number(sp.maxScore.toFixed(4)),
        familyGroupHint: sp.familyGroup,
      })),
      occurrences,
    },
    null,
    2,
  );
}

/**
 * Export Multi-model Two-Stage Wildlife Pipeline results (RF-DETR Nano -> Bird Species Classifier)
 * into formula-safe RFC 4180 CSV aligned to an immutable pipeline run snapshot.
 */
export function formatPipelineCsv(snapshot) {
  const rows = [
    "scene_name,stage_row,detector_label,detector_score,crop_x,crop_y,crop_w,crop_h,crop_area_pct,species_top1,species_confidence,margin,verdict,delta_vs_full_pp,stage1_ms,stage2_ms",
  ];
  if (!snapshot || typeof snapshot !== "object") return rows.join("\n");

  const scene = snapshot.sceneName || "scene.jpg";
  const s1Ms = Math.round(Number(snapshot.stage1Ms) || 0);

  if (snapshot.fullFrame && Array.isArray(snapshot.fullFrame.labels) && snapshot.fullFrame.labels.length) {
    const m = computeConfidenceMetrics(snapshot.fullFrame.labels);
    const v = classifyAmbiguityVerdict(snapshot.fullFrame.labels);
    rows.push(
      [
        escapeCsvCell(scene),
        escapeCsvCell("full-frame-baseline"),
        escapeCsvCell("un-gated"),
        escapeCsvCell(""),
        escapeCsvCell(0),
        escapeCsvCell(0),
        escapeCsvCell(Math.round(Number(snapshot.width) || 0)),
        escapeCsvCell(Math.round(Number(snapshot.height) || 0)),
        escapeCsvCell("100.00"),
        escapeCsvCell(m.top1.displayName),
        escapeCsvCell(m.top1.score.toFixed(4)),
        escapeCsvCell(m.margin.toFixed(4)),
        escapeCsvCell(v.label),
        escapeCsvCell("0.00"),
        escapeCsvCell(s1Ms),
        escapeCsvCell(Math.round(Number(snapshot.fullFrame.ms) || 0)),
      ].join(","),
    );
  }

  for (const item of Array.isArray(snapshot.birdCrops) ? snapshot.birdCrops : []) {
    const labels = Array.isArray(item.labels) ? item.labels : [];
    const m = computeConfidenceMetrics(labels);
    const v = classifyAmbiguityVerdict(labels);
    const cmp = snapshot.fullFrame?.labels ? compareFullVsCrop(snapshot.fullFrame.labels, labels) : null;
    rows.push(
      [
        escapeCsvCell(scene),
        escapeCsvCell(item.id || "bird-crop"),
        escapeCsvCell(item.detectorLabel || "bird"),
        escapeCsvCell((Number(item.detectorScore) || 0).toFixed(4)),
        escapeCsvCell(Math.round(Number(item.cropRect?.x) || 0)),
        escapeCsvCell(Math.round(Number(item.cropRect?.y) || 0)),
        escapeCsvCell(Math.round(Number(item.cropRect?.w) || 0)),
        escapeCsvCell(Math.round(Number(item.cropRect?.h) || 0)),
        escapeCsvCell((Number(item.cropRect?.areaPct) || 0).toFixed(2)),
        escapeCsvCell(m.top1 ? m.top1.displayName : ""),
        escapeCsvCell(m.top1 ? m.top1.score.toFixed(4) : ""),
        escapeCsvCell(m.top1 ? m.margin.toFixed(4) : ""),
        escapeCsvCell(v.label),
        escapeCsvCell(cmp && cmp.verdict !== "incomplete" ? cmp.top1DeltaPp.toFixed(2) : ""),
        escapeCsvCell(s1Ms),
        escapeCsvCell(Math.round(Number(item.ms) || 0)),
      ].join(","),
    );
  }

  return rows.join("\n");
}

/** Export immutable Multi-model pipeline run snapshot as formatted JSON. */
export function formatPipelineJson(snapshot) {
  return JSON.stringify(
    {
      schema: "wildlife-two-stage-pipeline-v1",
      stage1Model: {
        id: DETECTOR_MODEL_ID,
        upstream: DETECTOR_UPSTREAM,
        task: DETECTOR_TASK,
        device: DETECTOR_DEVICE,
        dtype: DETECTOR_DTYPE,
        license: DETECTOR_LICENSE,
      },
      stage2Model: {
        id: MODEL_ID,
        architecture: ARCHITECTURE,
        task: TASK,
        classes: CLASS_COUNT,
        device: DEVICE,
        dtype: DTYPE,
        license: LICENSE,
      },
      snapshot: snapshot || null,
    },
    null,
    2,
  );
}

/**
 * Compute Intersection-over-Union (IoU) in [0, 1] between two pixel boxes { xmin, ymin, xmax, ymax }.
 */
export function computeBoxIou(a, b) {
  const boxA = a?.box ? a.box : a;
  const boxB = b?.box ? b.box : b;
  if (!boxA || !boxB) return 0;

  const ax1 = Math.min(Number(boxA.xmin) || 0, Number(boxA.xmax) || 0);
  const ax2 = Math.max(Number(boxA.xmin) || 0, Number(boxA.xmax) || 0);
  const ay1 = Math.min(Number(boxA.ymin) || 0, Number(boxA.ymax) || 0);
  const ay2 = Math.max(Number(boxA.ymin) || 0, Number(boxA.ymax) || 0);

  const bx1 = Math.min(Number(boxB.xmin) || 0, Number(boxB.xmax) || 0);
  const bx2 = Math.max(Number(boxB.xmin) || 0, Number(boxB.xmax) || 0);
  const by1 = Math.min(Number(boxB.ymin) || 0, Number(boxB.ymax) || 0);
  const by2 = Math.max(Number(boxB.ymin) || 0, Number(boxB.ymax) || 0);

  const interW = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
  const interH = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
  const interArea = interW * interH;
  if (interArea <= 0) return 0;

  const areaA = (ax2 - ax1) * (ay2 - ay1);
  const areaB = (bx2 - bx1) * (by2 - by1);
  const unionArea = areaA + areaB - interArea;
  return unionArea > 0 ? interArea / unionArea : 0;
}

/**
 * Greedy same-class Non-Maximum Suppression (NMS) for DETR detectors (which omit built-in NMS)
 * so overlapping duplicate bird queries on the same subject collapse cleanly before Stage 2 cropping.
 */
export function dedupeOverlappingBoxes(detections, { iouThreshold = 0.5 } = {}) {
  if (!Array.isArray(detections) || detections.length <= 1) {
    return Array.isArray(detections) ? detections.slice() : [];
  }
  const thr = Number.isFinite(Number(iouThreshold)) ? Math.max(0.05, Math.min(1, Number(iouThreshold))) : 0.5;
  const sorted = detections
    .slice()
    .sort((a, b) => (Number(b?.score) || 0) - (Number(a?.score) || 0));

  const kept = [];
  for (const cand of sorted) {
    const candLbl = String(cand?.label ?? "").trim().toLowerCase();
    const overlaps = kept.some((k) => {
      const kLbl = String(k?.label ?? "").trim().toLowerCase();
      return kLbl === candLbl && computeBoxIou(k.box, cand.box) >= thr;
    });
    if (!overlaps) kept.push(cand);
  }
  return kept.map((det, idx) => ({
    ...det,
    id: `${String(det.label || "det").toLowerCase() === "bird" ? "bird" : "det"}-${idx + 1}`,
    index: idx,
  }));
}

