// Pure testable helpers for the QuickDraw sketch-recognition use-case ladder
// (basics, practical, wild, multi-model). Zero DOM/worker dependencies.

/**
 * Multi-stroke procedural doodle presets in normalized [0..1] coordinates.
 * Every `label` matches an exact class from VinayHajare/quickdraw-mobilevit-small-onnx (345 classes).
 */
export const PRESET_SKETCHES = {
  ladder: {
    id: "ladder",
    label: "ladder",
    title: "Ladder",
    emoji: "🪜",
    role: "object",
    strokes: [
      { name: "Left rail", pts: [[0.32, 0.1], [0.32, 0.9]] },
      { name: "Right rail", pts: [[0.68, 0.1], [0.68, 0.9]] },
      { name: "Rung 1", pts: [[0.32, 0.24], [0.68, 0.24]] },
      { name: "Rung 2", pts: [[0.32, 0.42], [0.68, 0.42]] },
      { name: "Rung 3", pts: [[0.32, 0.6], [0.68, 0.6]] },
      { name: "Rung 4", pts: [[0.32, 0.78], [0.68, 0.78]] },
    ],
  },
  house: {
    id: "house",
    label: "house",
    title: "House",
    emoji: "🏠",
    role: "setting",
    strokes: [
      {
        name: "Walls",
        pts: [
          [0.22, 0.46],
          [0.22, 0.86],
          [0.78, 0.86],
          [0.78, 0.46],
        ],
      },
      {
        name: "Roof",
        pts: [
          [0.14, 0.48],
          [0.5, 0.14],
          [0.86, 0.48],
          [0.14, 0.48],
        ],
      },
      {
        name: "Door",
        pts: [
          [0.42, 0.86],
          [0.42, 0.62],
          [0.58, 0.62],
          [0.58, 0.86],
        ],
      },
      {
        name: "Window",
        pts: [
          [0.64, 0.56],
          [0.73, 0.56],
          [0.73, 0.66],
          [0.64, 0.66],
          [0.64, 0.56],
        ],
      },
    ],
  },
  envelope: {
    id: "envelope",
    label: "envelope",
    title: "Envelope",
    emoji: "✉️",
    role: "object",
    strokes: [
      {
        name: "Rectangle body",
        pts: [
          [0.14, 0.26],
          [0.86, 0.26],
          [0.86, 0.74],
          [0.14, 0.74],
          [0.14, 0.26],
        ],
      },
      {
        name: "Top flap",
        pts: [
          [0.14, 0.26],
          [0.5, 0.56],
          [0.86, 0.26],
        ],
      },
    ],
  },
  sun: {
    id: "sun",
    label: "sun",
    title: "Sun",
    emoji: "☀️",
    role: "setting",
    strokes: [
      {
        name: "Sun disc",
        pts: Array.from({ length: 25 }, (_, i) => {
          const a = (i / 24) * Math.PI * 2;
          return [0.5 + Math.cos(a) * 0.19, 0.5 + Math.sin(a) * 0.19];
        }),
      },
      ...Array.from({ length: 8 }, (_, k) => {
        const a = (k / 8) * Math.PI * 2;
        return {
          name: `Ray ${k + 1}`,
          pts: [
            [0.5 + Math.cos(a) * 0.25, 0.5 + Math.sin(a) * 0.25],
            [0.5 + Math.cos(a) * 0.4, 0.5 + Math.sin(a) * 0.4],
          ],
        };
      }),
    ],
  },
  fish: {
    id: "fish",
    label: "fish",
    title: "Fish",
    emoji: "🐟",
    role: "hero",
    strokes: [
      {
        name: "Upper body + tail",
        pts: [
          [0.18, 0.5],
          [0.34, 0.3],
          [0.56, 0.32],
          [0.72, 0.5],
          [0.86, 0.34],
          [0.86, 0.66],
          [0.72, 0.5],
        ],
      },
      {
        name: "Lower belly",
        pts: [
          [0.18, 0.5],
          [0.34, 0.7],
          [0.56, 0.68],
          [0.72, 0.5],
        ],
      },
      {
        name: "Eye",
        pts: [
          [0.3, 0.44],
          [0.32, 0.46],
        ],
      },
    ],
  },
  umbrella: {
    id: "umbrella",
    label: "umbrella",
    title: "Umbrella",
    emoji: "☂️",
    role: "object",
    strokes: [
      {
        name: "Canopy dome",
        pts: Array.from({ length: 17 }, (_, i) => {
          const a = Math.PI + (i / 16) * Math.PI;
          return [0.5 + Math.cos(a) * 0.36, 0.5 + Math.sin(a) * 0.3];
        }),
      },
      {
        name: "Canopy base",
        pts: [
          [0.14, 0.5],
          [0.86, 0.5],
        ],
      },
      {
        name: "Handle + J-hook",
        pts: [
          [0.5, 0.2],
          [0.5, 0.8],
          [0.52, 0.86],
          [0.58, 0.88],
          [0.63, 0.84],
          [0.64, 0.78],
        ],
      },
    ],
  },
  sailboat: {
    id: "sailboat",
    label: "sailboat",
    title: "Sailboat",
    emoji: "⛵",
    role: "setting",
    strokes: [
      {
        name: "Hull",
        pts: [
          [0.16, 0.68],
          [0.84, 0.68],
          [0.74, 0.84],
          [0.26, 0.84],
          [0.16, 0.68],
        ],
      },
      {
        name: "Mast",
        pts: [
          [0.48, 0.68],
          [0.48, 0.16],
        ],
      },
      {
        name: "Main sail",
        pts: [
          [0.48, 0.18],
          [0.78, 0.6],
          [0.48, 0.6],
        ],
      },
      {
        name: "Front jib",
        pts: [
          [0.48, 0.28],
          [0.24, 0.6],
          [0.48, 0.6],
        ],
      },
    ],
  },
  clock: {
    id: "clock",
    label: "clock",
    title: "Clock",
    emoji: "🕒",
    role: "object",
    strokes: [
      {
        name: "Clock face",
        pts: Array.from({ length: 25 }, (_, i) => {
          const a = (i / 24) * Math.PI * 2;
          return [0.5 + Math.cos(a) * 0.36, 0.5 + Math.sin(a) * 0.36];
        }),
      },
      {
        name: "Hands (3:00)",
        pts: [
          [0.5, 0.24],
          [0.5, 0.5],
          [0.72, 0.5],
        ],
      },
      { name: "12 tick", pts: [[0.5, 0.16], [0.5, 0.21]] },
      { name: "6 tick", pts: [[0.5, 0.79], [0.5, 0.84]] },
      { name: "9 tick", pts: [[0.16, 0.5], [0.21, 0.5]] },
    ],
  },
  cat: {
    id: "cat",
    label: "cat",
    title: "Cat",
    emoji: "🐱",
    role: "hero",
    strokes: [
      {
        name: "Face",
        pts: Array.from({ length: 25 }, (_, i) => {
          const a = (i / 24) * Math.PI * 2;
          return [0.5 + Math.cos(a) * 0.28, 0.56 + Math.sin(a) * 0.26];
        }),
      },
      {
        name: "Left ear",
        pts: [
          [0.26, 0.42],
          [0.24, 0.18],
          [0.42, 0.32],
        ],
      },
      {
        name: "Right ear",
        pts: [
          [0.58, 0.32],
          [0.76, 0.18],
          [0.74, 0.42],
        ],
      },
      { name: "Left eye", pts: [[0.4, 0.5], [0.41, 0.52]] },
      { name: "Right eye", pts: [[0.59, 0.5], [0.6, 0.52]] },
      { name: "Left whiskers", pts: [[0.14, 0.58], [0.34, 0.6]] },
      { name: "Left whiskers 2", pts: [[0.16, 0.66], [0.34, 0.64]] },
      { name: "Right whiskers", pts: [[0.66, 0.6], [0.86, 0.58]] },
      { name: "Right whiskers 2", pts: [[0.66, 0.64], [0.84, 0.66]] },
    ],
  },
  crown: {
    id: "crown",
    label: "crown",
    title: "Crown",
    emoji: "👑",
    role: "object",
    strokes: [
      {
        name: "Crown outline",
        pts: [
          [0.18, 0.74],
          [0.14, 0.3],
          [0.35, 0.52],
          [0.5, 0.22],
          [0.65, 0.52],
          [0.86, 0.3],
          [0.82, 0.74],
          [0.18, 0.74],
        ],
      },
    ],
  },
  square: {
    id: "square",
    label: "square",
    title: "Square",
    emoji: "⬜",
    role: "object",
    strokes: [
      {
        name: "Top & right sides",
        pts: [
          [0.2, 0.2],
          [0.8, 0.2],
          [0.8, 0.8],
        ],
      },
      {
        name: "Bottom & left sides",
        pts: [
          [0.8, 0.8],
          [0.2, 0.8],
          [0.2, 0.2],
        ],
      },
    ],
  },
  triangle: {
    id: "triangle",
    label: "triangle",
    title: "Triangle",
    emoji: "🔺",
    role: "object",
    strokes: [
      {
        name: "Left & right slopes",
        pts: [
          [0.16, 0.8],
          [0.5, 0.18],
          [0.84, 0.8],
        ],
      },
      {
        name: "Base",
        pts: [
          [0.84, 0.8],
          [0.16, 0.8],
        ],
      },
    ],
  },
  eyeglasses: {
    id: "eyeglasses",
    label: "eyeglasses",
    title: "Eyeglasses",
    emoji: "👓",
    role: "object",
    strokes: [
      {
        name: "Left lens",
        pts: Array.from({ length: 25 }, (_, i) => {
          const a = (i / 24) * Math.PI * 2;
          return [0.3 + Math.cos(a) * 0.16, 0.55 + Math.sin(a) * 0.16];
        }),
      },
      {
        name: "Right lens",
        pts: Array.from({ length: 25 }, (_, i) => {
          const a = (i / 24) * Math.PI * 2;
          return [0.7 + Math.cos(a) * 0.16, 0.55 + Math.sin(a) * 0.16];
        }),
      },
      {
        name: "Nose bridge",
        pts: [
          [0.46, 0.55],
          [0.54, 0.55],
        ],
      },
      { name: "Left arm", pts: [[0.14, 0.52], [0.22, 0.3]] },
      { name: "Right arm", pts: [[0.86, 0.52], [0.78, 0.3]] },
    ],
  },
  bowtie: {
    id: "bowtie",
    label: "bowtie",
    title: "Bowtie",
    emoji: "🎀",
    role: "object",
    strokes: [
      {
        name: "Left wing",
        pts: [
          [0.16, 0.28],
          [0.5, 0.5],
          [0.16, 0.72],
          [0.16, 0.28],
        ],
      },
      {
        name: "Right wing",
        pts: [
          [0.84, 0.28],
          [0.5, 0.5],
          [0.84, 0.72],
          [0.84, 0.28],
        ],
      },
      {
        name: "Center knot",
        pts: Array.from({ length: 17 }, (_, i) => {
          const a = (i / 16) * Math.PI * 2;
          return [0.5 + Math.cos(a) * 0.06, 0.5 + Math.sin(a) * 0.06];
        }),
      },
    ],
  },
};

/**
 * Curated emoji + minimal 24x24 currentColor SVG inner markup for common QuickDraw classes.
 * Every SVG uses clean geometric paths/shapes safe for direct copy into HTML/React/Figma.
 */
export const QUICKDRAW_ICONS = {
  airplane: { emoji: "✈️", svg: `<path d="M2 16l20-5-20-5 4 5-4 5z"/><path d="M6 11h7"/>` },
  "alarm clock": { emoji: "⏰", svg: `<circle cx="12" cy="13" r="7"/><path d="M12 9v4l2.5 1.5M5 4L3 6M19 4l2 2"/>` },
  anchor: { emoji: "⚓", svg: `<circle cx="12" cy="5" r="2"/><path d="M12 7v14M5 13a7 7 0 0 0 14 0M8 10h8"/>` },
  apple: { emoji: "🍎", svg: `<path d="M12 7c-3.5-2-7 1-7 5.5C5 17 8 20 10.5 20c.8 0 1.2-.4 1.5-.4s.7.4 1.5.4C16 20 19 17 19 12.5 19 8 15.5 5 12 7z"/><path d="M12 7c0-2 1.2-3.5 3-4"/>` },
  axe: { emoji: "🪓", svg: `<path d="M14 4l6 6-4 4-6-6z"/><path d="M12 10L4 20"/>` },
  backpack: { emoji: "🎒", svg: `<rect x="5" y="7" width="14" height="13" rx="3"/><path d="M9 7V5a3 3 0 0 1 6 0v2M8 14h8"/>` },
  banana: { emoji: "🍌", svg: `<path d="M4 17c5 2 13-1 15-10 0 6-3 13-12 13-1.5 0-2.5-.8-3-3z"/>` },
  baseball: { emoji: "⚾", svg: `<circle cx="12" cy="12" r="9"/><path d="M7.5 5.5c2 2.5 2 10.5 0 13M16.5 5.5c-2 2.5-2 10.5 0 13"/>` },
  basketball: { emoji: "🏀", svg: `<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3v18M6 6c3 3 3 9 0 12M18 6c-3 3-3 9 0 12"/>` },
  bat: { emoji: "🦇", svg: `<path d="M2 12c3-4 6-3 8 0l2-2 2 2c2-3 5-4 8 0-3 1-5 3-6 5-1.5-1-2.5-1-4 0-1.5-1-2.5-1-4 0-1-2-3-4-6-5z"/>` },
  bear: { emoji: "🐻", svg: `<circle cx="7" cy="7" r="2.5"/><circle cx="17" cy="7" r="2.5"/><circle cx="12" cy="13" r="6.5"/><circle cx="10" cy="12" r=".8"/><circle cx="14" cy="12" r=".8"/><path d="M10.5 15.5h3"/>` },
  bed: { emoji: "🛏️", svg: `<path d="M3 18V8m0 5h18v5M7 13v-2a2 2 0 0 1 2-2h3v4"/>` },
  bee: { emoji: "🐝", svg: `<ellipse cx="12" cy="14" rx="6" ry="4.5"/><path d="M9 10.5v7M12 9.5v9M15 10.5v7M9 9.5C7 6 11 5 12 8c1-3 5-2 3 1.5"/>` },
  bicycle: { emoji: "🚲", svg: `<circle cx="6.5" cy="16.5" r="3.5"/><circle cx="17.5" cy="16.5" r="3.5"/><path d="M6.5 16.5L10 9h5l2.5 7.5M10 9l-2-2M14 9h3"/>` },
  bird: { emoji: "🐦", svg: `<path d="M4 16c4 0 7-4 10-8 2-2 5-1 5 1 0 5-4 9-10 9H4z"/><path d="M19 9l2-1M10 18v3"/>` },
  "birthday cake": { emoji: "🎂", svg: `<rect x="4" y="11" width="16" height="9" rx="2"/><path d="M4 15h16M8 11V8M12 11V8M16 11V8M8 6v.5M12 6v.5M16 6v.5"/>` },
  book: { emoji: "📖", svg: `<path d="M4 5h6a2 2 0 0 1 2 2v12a2 2 0 0 0-2-2H4V5zM20 5h-6a2 2 0 0 0-2 2v12a2 2 0 0 1 2-2h6V5z"/>` },
  bowtie: { emoji: "🎀", svg: `<path d="M3 7l9 5-9 5V7zM21 7l-9 5 9 5V7z"/><circle cx="12" cy="12" r="2"/>` },
  bread: { emoji: "🍞", svg: `<path d="M5 10a4 4 0 0 1 3-6h8a4 4 0 0 1 3 6v9H5v-9z"/>` },
  bridge: { emoji: "🌉", svg: `<path d="M2 15h20M4 15a8 8 0 0 1 16 0M7 15V9M17 15V9M2 18h20"/>` },
  broom: { emoji: "🧹", svg: `<path d="M16 3L9 13M5 18l4-5 5 3-3 5-6-3z"/>` },
  bucket: { emoji: "🪣", svg: `<path d="M5 9h14l-1.5 11h-11L5 9zM8 9a4 4 0 0 1 8 0"/>` },
  bus: { emoji: "🚌", svg: `<rect x="3" y="6" width="18" height="11" rx="2"/><path d="M3 12h18"/><circle cx="7" cy="18" r="1.5"/><circle cx="17" cy="18" r="1.5"/>` },
  butterfly: { emoji: "🦋", svg: `<path d="M12 6v12M12 10C9 5 3 6 4 11c.5 2 3 2.5 5 2-2 .8-3 3.5-1 5 2 1.5 4-1 4-4M12 10c3-5 9-4 8 1-.5 2-3 2.5-5 2 2 .8 3 3.5 1 5-2 1.5-4-1-4-4"/>` },
  cactus: { emoji: "🌵", svg: `<path d="M12 4v17M12 12H8a2 2 0 0 1-2-2V8M12 15h4a2 2 0 0 0 2-2v-3M8 21h8"/>` },
  cake: { emoji: "🍰", svg: `<path d="M4 12l15-5v12H4v-7zM4 15h15"/>` },
  calculator: { emoji: "🧮", svg: `<rect x="5" y="3" width="14" height="18" rx="2"/><rect x="8" y="6" width="8" height="3"/><path d="M8 13h2M14 13h2M8 17h2M14 17h2"/>` },
  calendar: { emoji: "📅", svg: `<rect x="4" y="5" width="16" height="15" rx="2"/><path d="M4 10h16M8 3v4M16 3v4"/>` },
  camera: { emoji: "📷", svg: `<rect x="3" y="7" width="18" height="13" rx="2"/><path d="M8 7l1.5-2h5L16 7"/><circle cx="12" cy="13.5" r="3.5"/>` },
  campfire: { emoji: "🔥", svg: `<path d="M12 4c2 3 5 5 5 9a5 5 0 0 1-10 0c0-3 2-5 3-7 0 2 1.5 3 2 3 0-2 0-4 0-5zM5 20l14-2M5 18l14 2"/>` },
  candle: { emoji: "🕯️", svg: `<rect x="9" y="10" width="6" height="11" rx="1"/><path d="M12 4c1.5 1.8 2 3.2 0 5-2-1.8-1.5-3.2 0-5z"/>` },
  car: { emoji: "🚗", svg: `<path d="M4 15l2-5h12l2 5v3H4v-3z"/><circle cx="7.5" cy="18" r="1.8"/><circle cx="16.5" cy="18" r="1.8"/>` },
  carrot: { emoji: "🥕", svg: `<path d="M17 7L7 20l-2-2L13 5l4 2zM15 5c1-2 3-2 4-2M17 7c2 0 3 1 3 2"/>` },
  castle: { emoji: "🏰", svg: `<path d="M4 20V8h3v3h3V6h4v5h3V8h3v12H4zM10 20v-4a2 2 0 0 1 4 0v4"/>` },
  cat: { emoji: "🐱", svg: `<path d="M5 10L4 4l5 3h6l5-3-1 6a7 7 0 1 1-14 0z"/><circle cx="9.5" cy="12.5" r=".9"/><circle cx="14.5" cy="12.5" r=".9"/><path d="M10.5 15.5l1.5 1 1.5-1"/>` },
  "cell phone": { emoji: "📱", svg: `<rect x="7" y="3" width="10" height="18" rx="2"/><path d="M11 18h2"/>` },
  chair: { emoji: "🪑", svg: `<path d="M7 4v16M7 12h10v8M17 12V12"/>` },
  church: { emoji: "⛪", svg: `<path d="M5 20v-8l7-5 7 5v8H5zM12 2v5M10 4.5h4M10 20v-4h4v4"/>` },
  circle: { emoji: "⭕", svg: `<circle cx="12" cy="12" r="8"/>` },
  clock: { emoji: "🕒", svg: `<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>` },
  cloud: { emoji: "☁️", svg: `<path d="M6.5 18h11a4 4 0 0 0 .5-8 5.5 5.5 0 0 0-10.7-1.2A3.5 3.5 0 0 0 6.5 18z"/>` },
  "coffee cup": { emoji: "☕", svg: `<path d="M5 8h11v6a5 5 0 0 1-5 5h-1a5 5 0 0 1-5-5V8zM16 9h2a2.5 2.5 0 0 1 0 5h-2M7 4v2M11 4v2"/>` },
  compass: { emoji: "🧭", svg: `<circle cx="12" cy="12" r="9"/><polygon points="15.5 8.5 13.5 13.5 8.5 15.5 10.5 10.5"/>` },
  computer: { emoji: "💻", svg: `<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/>` },
  cookie: { emoji: "🍪", svg: `<circle cx="12" cy="12" r="8.5"/><circle cx="9" cy="10" r=".8"/><circle cx="14.5" cy="9.5" r=".8"/><circle cx="11" cy="14.5" r=".8"/><circle cx="15" cy="14" r=".8"/>` },
  crown: { emoji: "👑", svg: `<path d="M3 18L5 7l4.5 5L12 5l2.5 7L19 7l2 11H3z"/>` },
  cup: { emoji: "🥤", svg: `<path d="M6 7h12l-1.5 13h-9L6 7zM12 7l2-4"/>` },
  diamond: { emoji: "💎", svg: `<polygon points="12 3 21 12 12 21 3 12"/>` },
  dog: { emoji: "🐶", svg: `<path d="M5 10c-2-1-2-4 0-5l3 2h8l3-2c2 1 2 4 0 5v3a7 7 0 0 1-14 0v-3z"/><circle cx="9.5" cy="12" r=".8"/><circle cx="14.5" cy="12" r=".8"/><path d="M10.5 15.5h3"/>` },
  dolphin: { emoji: "🐬", svg: `<path d="M4 15c3-6 9-9 15-6-2 2-3 4-3 6-4-1-8 0-12 0zM19 9l2-1"/>` },
  donut: { emoji: "🍩", svg: `<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="3"/>` },
  door: { emoji: "🚪", svg: `<rect x="6" y="3" width="12" height="18" rx="1"/><circle cx="15" cy="12" r=".9"/>` },
  dragon: { emoji: "🐉", svg: `<path d="M4 17c2-5 6-6 9-9 2-2 5-3 7-1-1 3-3 4-5 5 2 1 2 4 0 6-3 2-8 1-11-1z"/>` },
  duck: { emoji: "🦆", svg: `<path d="M5 15c0-2 2-3 5-3h2V9a2.5 2.5 0 1 1 5 0h2l-2 2v4a5 5 0 0 1-5 5H9a4 4 0 0 1-4-5z"/>` },
  elephant: { emoji: "🐘", svg: `<path d="M5 18v-7a6 6 0 0 1 12 0v4c0 2 1 3 2 3M5 14h3v4M12 14v4"/>` },
  envelope: { emoji: "✉️", svg: `<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 7l9 6 9-6"/>` },
  eye: { emoji: "👁️", svg: `<path d="M2 12s4-6 10-6 10 6 10 6-4 6-10 6-10-6-10-6z"/><circle cx="12" cy="12" r="3"/>` },
  eyeglasses: { emoji: "👓", svg: `<circle cx="7" cy="13" r="3.5"/><circle cx="17" cy="13" r="3.5"/><path d="M10.5 13h3M3.5 12L5 7M20.5 12L19 7"/>` },
  face: { emoji: "😀", svg: `<circle cx="12" cy="12" r="9"/><circle cx="9" cy="10" r=".9"/><circle cx="15" cy="10" r=".9"/><path d="M8.5 14.5a4 4 0 0 0 7 0"/>` },
  feather: { emoji: "🪶", svg: `<path d="M20 4C13 4 7 10 4 20c5-1 11-4 14-9s2-7 2-7zM4 20L15 9"/>` },
  fish: { emoji: "🐟", svg: `<path d="M3 12c3-4 8-5 12-1l5-4v10l-5-4c-4 4-9 3-12-1z"/><circle cx="8" cy="11.5" r=".8"/>` },
  flashlight: { emoji: "🔦", svg: `<path d="M5 15l9-9 4 4-9 9H5v-4zM16 4l4 4"/>` },
  flower: { emoji: "🌸", svg: `<circle cx="12" cy="12" r="2.5"/><circle cx="12" cy="6.5" r="2.5"/><circle cx="17" cy="10" r="2.5"/><circle cx="15" cy="16" r="2.5"/><circle cx="9" cy="16" r="2.5"/><circle cx="7" cy="10" r="2.5"/>` },
  "flying saucer": { emoji: "🛸", svg: `<ellipse cx="12" cy="13" rx="9" ry="3.5"/><path d="M8 11a4 4 0 0 1 8 0M7 16l-1 3M12 16.5V20M17 16l1 3"/>` },
  fork: { emoji: "🍴", svg: `<path d="M8 3v7a3 3 0 0 0 6 0V3M11 3v18"/>` },
  frog: { emoji: "🐸", svg: `<circle cx="8" cy="8" r="2"/><circle cx="16" cy="8" r="2"/><ellipse cx="12" cy="14" rx="7" ry="5"/><path d="M9 15.5a4 4 0 0 0 6 0"/>` },
  guitar: { emoji: "🎸", svg: `<path d="M15 4l5 5-2 2-2-2-4 4a4.5 4.5 0 1 1-5-5l4-4 2-2 2 2z"/>` },
  hamburger: { emoji: "🍔", svg: `<path d="M4 11a8 6 0 0 1 16 0H4zM4 14h16M5 17h14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2z"/>` },
  hammer: { emoji: "🔨", svg: `<path d="M14 4l6 6-3 3-6-6zM12 10L4 19"/>` },
  hand: { emoji: "✋", svg: `<path d="M7 12V6a1 1 0 0 1 2 0v5V4a1 1 0 0 1 2 0v7V5a1 1 0 0 1 2 0v6V7a1 1 0 0 1 2 0v8a5 5 0 0 1-10 0v-3z"/>` },
  hat: { emoji: "🎩", svg: `<path d="M3 17h18M6 17l1-10h10l1 10"/>` },
  headphones: { emoji: "🎧", svg: `<path d="M4 15v-3a8 8 0 0 1 16 0v3"/><rect x="3" y="14" width="3.5" height="6" rx="1.5"/><rect x="17.5" y="14" width="3.5" height="6" rx="1.5"/>` },
  helicopter: { emoji: "🚁", svg: `<path d="M4 6h16M12 6v4M5 13h10a4 4 0 0 1 4 4H9a4 4 0 0 1-4-4zM5 13l-3-2"/>` },
  hexagon: { emoji: "⬡", svg: `<polygon points="12 3 20 7.5 20 16.5 12 21 4 16.5 4 7.5"/>` },
  "hot air balloon": { emoji: "🎈", svg: `<path d="M12 3a7 7 0 0 0-5 12l2 3h6l2-3a7 7 0 0 0-5-12zM9.5 18h5v3h-5z"/>` },
  hourglass: { emoji: "⏳", svg: `<path d="M6 3h12M6 21h12M7 3v3l5 6 5-6V3M7 21v-3l5-6 5 6v3"/>` },
  house: { emoji: "🏠", svg: `<path d="M3 11l9-7 9 7M5 10v10h14V10M10 20v-6h4v6"/>` },
  "ice cream": { emoji: "🍦", svg: `<path d="M7 11a5 5 0 0 1 10 0H7zM8 11l4 10 4-10"/>` },
  key: { emoji: "🔑", svg: `<circle cx="8" cy="12" r="4"/><path d="M12 12h9M17 12v3M20 12v2"/>` },
  keyboard: { emoji: "⌨️", svg: `<rect x="2" y="6" width="20" height="12" rx="2"/><path d="M6 10h2M10 10h2M14 10h2M6 14h12"/>` },
  knife: { emoji: "🔪", svg: `<path d="M4 20l13-13c2 2 2 5 0 7l-6 6H4z"/>` },
  ladder: { emoji: "🪜", svg: `<path d="M8 3v18M16 3v18M8 7h8M8 11h8M8 15h8M8 19h8"/>` },
  laptop: { emoji: "💻", svg: `<rect x="4" y="5" width="16" height="11" rx="1.5"/><path d="M2 18h20"/>` },
  leaf: { emoji: "🍃", svg: `<path d="M5 19C5 10 11 5 20 5c0 9-5 14-15 14zM5 19l9-9"/>` },
  "light bulb": { emoji: "💡", svg: `<path d="M9 18h6M10 21h4M8 14a6 6 0 1 1 8 0c-1 1-1.5 2-1.5 4h-5c0-2-.5-3-1.5-4z"/>` },
  lighthouse: { emoji: "🗼", svg: `<path d="M9 21l1.5-12h3L15 21M9 9h6l-1-4h-4l-1 4zM7 21h10"/>` },
  lightning: { emoji: "⚡", svg: `<polygon points="13 2 4 14 11 14 10 22 20 10 13 10"/>` },
  line: { emoji: "➖", svg: `<path d="M4 12h16"/>` },
  lollipop: { emoji: "🍭", svg: `<circle cx="12" cy="9" r="5"/><path d="M12 14v7"/>` },
  mailbox: { emoji: "📫", svg: `<path d="M4 15v-4a4 4 0 0 1 4-4h8a4 4 0 0 1 4 4v4H4zM12 15v6M16 7V4h3"/>` },
  megaphone: { emoji: "📣", svg: `<path d="M4 11v4h4l9 4V7l-9 4H4zM8 15l1.5 5"/>` },
  microphone: { emoji: "🎤", svg: `<rect x="9" y="3" width="6" height="10" rx="3"/><path d="M6 11a6 6 0 0 0 12 0M12 17v4M9 21h6"/>` },
  moon: { emoji: "🌙", svg: `<path d="M19 14.5A7.5 7.5 0 0 1 9.5 5a7.5 7.5 0 1 0 9.5 9.5z"/>` },
  mountain: { emoji: "⛰️", svg: `<path d="M2 19L9 6l5 8 3-4 5 9H2z"/>` },
  mug: { emoji: "☕", svg: `<rect x="5" y="7" width="11" height="12" rx="2"/><path d="M16 9h2.5a2 2 0 0 1 0 4H16"/>` },
  mushroom: { emoji: "🍄", svg: `<path d="M4 13a8 7 0 0 1 16 0H4zM9 13v6a2 2 0 0 0 2 2h2a2 2 0 0 0 2-2v-6"/>` },
  octagon: { emoji: "🛑", svg: `<polygon points="8 3 16 3 21 8 21 16 16 21 8 21 3 16 3 8"/>` },
  octopus: { emoji: "🐙", svg: `<circle cx="12" cy="9" r="5"/><path d="M7 14c-2 2-2 5-3 6M10 14c0 3-1 5-1 7M14 14c0 3 1 5 1 7M17 14c2 2 2 5 3 6"/>` },
  owl: { emoji: "🦉", svg: `<path d="M6 9a6 6 0 0 1 12 0v6a6 6 0 0 1-12 0V9z"/><circle cx="9.5" cy="10" r="1.5"/><circle cx="14.5" cy="10" r="1.5"/><path d="M11 13l1 1.5 1-1.5"/>` },
  "palm tree": { emoji: "🌴", svg: `<path d="M12 21V9M12 9C9 5 5 6 4 9M12 9c3-4 7-3 8 0M12 9c-2-3-5-5-7-4M12 9c2-3 5-5 7-4"/>` },
  "paper clip": { emoji: "📎", svg: `<path d="M16 6v10a4 4 0 0 1-8 0V7a2.5 2.5 0 0 1 5 0v8a1 1 0 0 1-2 0V8"/>` },
  pencil: { emoji: "✏️", svg: `<path d="M4 20l4-1 11-11-3-3L5 16l-1 4zM14 7l3 3"/>` },
  penguin: { emoji: "🐧", svg: `<ellipse cx="12" cy="13" rx="6" ry="8"/><circle cx="10" cy="9" r=".8"/><circle cx="14" cy="9" r=".8"/><path d="M11 11l1 1.5 1-1.5"/>` },
  piano: { emoji: "🎹", svg: `<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M8 5v8M12 5v8M16 5v8M8 13v6M12 13v6M16 13v6"/>` },
  pizza: { emoji: "🍕", svg: `<polygon points="12 3 20 19 4 19"/><circle cx="12" cy="13" r="1"/><circle cx="9.5" cy="16.5" r="1"/><circle cx="14.5" cy="16.5" r="1"/>` },
  rabbit: { emoji: "🐰", svg: `<path d="M9 10L8 3c2 0 3 3 3 6M15 10l1-7c-2 0-3 3-3 6"/><circle cx="12" cy="15" r="5.5"/>` },
  radio: { emoji: "📻", svg: `<rect x="3" y="8" width="18" height="12" rx="2"/><path d="M6 8l10-4"/><circle cx="9" cy="14" r="2.5"/><path d="M14 12h4M14 16h4"/>` },
  rain: { emoji: "🌧️", svg: `<path d="M6 13h12a3.5 3.5 0 0 0 0-7 5 5 0 0 0-9.7-1A3.5 3.5 0 0 0 6 13zM8 17l-1 3M12 17l-1 3M16 17l-1 3"/>` },
  rainbow: { emoji: "🌈", svg: `<path d="M3 18a9 9 0 0 1 18 0M6.5 18a5.5 5.5 0 0 1 11 0M10 18a2 2 0 0 1 4 0"/>` },
  sailboat: { emoji: "⛵", svg: `<path d="M3 17h18l-2.5 3.5h-13L3 17zM11 17V4l8 10h-8M11 7L5 14h6"/>` },
  scissors: { emoji: "✂️", svg: `<circle cx="7" cy="17" r="2.5"/><circle cx="17" cy="17" r="2.5"/><path d="M8.5 15L17 4M15.5 15L7 4"/>` },
  shark: { emoji: "🦈", svg: `<path d="M3 15c3-5 8-6 10-10l1 5c3 0 6 2 7 5-5 1-11 2-18 0z"/>` },
  shoe: { emoji: "👟", svg: `<path d="M4 16v-5l4-2 3 4h7a2 2 0 0 1 2 2v2H4z"/>` },
  skateboard: { emoji: "🛹", svg: `<path d="M3 13h18"/><circle cx="7" cy="17" r="1.5"/><circle cx="17" cy="17" r="1.5"/>` },
  skull: { emoji: "💀", svg: `<path d="M6 12a6 6 0 1 1 12 0c0 2.5-1.2 4-2 4.5V19H8v-2.5C7.2 16 6 14.5 6 12z"/><circle cx="9.5" cy="12" r="1.2"/><circle cx="14.5" cy="12" r="1.2"/>` },
  "smiley face": { emoji: "🙂", svg: `<circle cx="12" cy="12" r="9"/><circle cx="9" cy="10" r=".9"/><circle cx="15" cy="10" r=".9"/><path d="M8.5 14.5a4 4 0 0 0 7 0"/>` },
  snail: { emoji: "🐌", svg: `<circle cx="11" cy="14" r="5"/><path d="M11 14a2 2 0 1 0-2-2M5 19h14l2-3M18 14l1-4M20 14l1-3"/>` },
  snake: { emoji: "🐍", svg: `<path d="M4 17c0-3 3-3 5-3s4-1 4-4-2-4-4-4 3-3 7-3 4 3 4 5"/>` },
  snowflake: { emoji: "❄️", svg: `<path d="M12 3v18M4.2 7.5l15.6 9M19.8 7.5l-15.6 9"/>` },
  snowman: { emoji: "⛄", svg: `<circle cx="12" cy="7.5" r="3.2"/><circle cx="12" cy="15.5" r="5"/><path d="M4 13l3 1M20 13l-3 1"/>` },
  "soccer ball": { emoji: "⚽", svg: `<circle cx="12" cy="12" r="9"/><polygon points="12 8 15.5 10.5 14 14.5 10 14.5 8.5 10.5"/>` },
  spider: { emoji: "🕷️", svg: `<circle cx="12" cy="12" r="3.5"/><path d="M8.5 10L4 7M8.5 12H3M8.5 14L4 17M15.5 10L20 7M15.5 12h5.5M15.5 14L20 17"/>` },
  square: { emoji: "⬜", svg: `<rect x="4" y="4" width="16" height="16" rx="1.5"/>` },
  stairs: { emoji: "🪜", svg: `<path d="M4 20h16V4h-4v4h-4v4H8v4H4z"/>` },
  star: { emoji: "⭐", svg: `<polygon points="12 2.5 14.9 8.6 21.5 9.5 16.7 14.1 17.9 20.8 12 17.6 6.1 20.8 7.3 14.1 2.5 9.5 9.1 8.6"/>` },
  "stop sign": { emoji: "🛑", svg: `<polygon points="8 3 16 3 21 8 21 16 16 21 8 21 3 16 3 8"/><path d="M8 12h8"/>` },
  strawberry: { emoji: "🍓", svg: `<path d="M12 20c-4-2-7-7-6-11 1-3 4-3 6-2 2-1 5-1 6 2 1 4-2 9-6 11zM9 6l3-2 3 2"/>` },
  submarine: { emoji: "🚤", svg: `<rect x="4" y="11" width="16" height="7" rx="3.5"/><path d="M11 11V7h3v4M12 7V4h2"/>` },
  suitcase: { emoji: "🧳", svg: `<rect x="4" y="8" width="16" height="12" rx="2"/><path d="M9 8V5h6v3M9 8v12M15 8v12"/>` },
  sun: { emoji: "☀️", svg: `<circle cx="12" cy="12" r="4.5"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M19.1 4.9L17 7M7 17l-2.1 2.1"/>` },
  sword: { emoji: "⚔️", svg: `<path d="M19 5L8 16M6 14l4 4M5 19l2-2"/>` },
  "t-shirt": { emoji: "👕", svg: `<path d="M8 4h8l4 4-3 3-1-1v10H8V10l-1 1-3-3 4-4z"/>` },
  table: { emoji: "🪑", svg: `<path d="M3 9h18M6 9v10M18 9v10"/>` },
  teapot: { emoji: "🫖", svg: `<path d="M6 12a6 6 0 0 1 12 0v3a5 5 0 0 1-5 5h-2a5 5 0 0 1-5-5v-3zM18 12h2a2 2 0 0 1 0 4h-2M6 13l-3-2M10 6h4"/>` },
  telephone: { emoji: "☎️", svg: `<path d="M5 10c2-3 12-3 14 0l2 3-4 1-1-2H8l-1 2-4-1 2-3zM6 15h12v5H6z"/>` },
  television: { emoji: "📺", svg: `<rect x="3" y="7" width="18" height="13" rx="2"/><path d="M8 3l4 4 4-4"/>` },
  tent: { emoji: "⛺", svg: `<path d="M3 19L12 5l9 14H3zM12 19v-6"/>` },
  "The Eiffel Tower": { emoji: "🗼", svg: `<path d="M12 3l-2 9-4 9M12 3l2 9 4 9M8 14h8M9.5 10h5M9 21a3 3 0 0 1 6 0"/>` },
  tooth: { emoji: "🦷", svg: `<path d="M7 5c2-1 4 0 5 1 1-1 3-2 5-1 2 1 2 5 1 8l-2 7-2-5h-4l-2 5-2-7c-1-3-1-7 1-8z"/>` },
  tornado: { emoji: "🌪️", svg: `<path d="M4 6h16M6 10h12M8 14h8M10 18h4"/>` },
  "traffic light": { emoji: "🚦", svg: `<rect x="8" y="3" width="8" height="18" rx="3"/><circle cx="12" cy="7.5" r="1.4"/><circle cx="12" cy="12" r="1.4"/><circle cx="12" cy="16.5" r="1.4"/>` },
  train: { emoji: "🚂", svg: `<rect x="5" y="5" width="14" height="12" rx="2"/><path d="M5 12h14M8 20l2-3M16 20l-2-3"/>` },
  tree: { emoji: "🌳", svg: `<path d="M12 21v-7M7 14a5 5 0 1 1 2-9.5A5.5 5.5 0 0 1 17 14H7z"/>` },
  triangle: { emoji: "🔺", svg: `<polygon points="12 4 21 19 3 19"/>` },
  truck: { emoji: "🚚", svg: `<path d="M3 8h11v9H3V8zM14 11h4l3 3v3h-7v-6z"/><circle cx="7.5" cy="18" r="1.7"/><circle cx="17.5" cy="18" r="1.7"/>` },
  umbrella: { emoji: "☂️", svg: `<path d="M3 12a9 8 0 0 1 18 0H3zM12 4v14a2 2 0 0 0 4 0"/>` },
  vase: { emoji: "🏺", svg: `<path d="M9 4h6l-1 4c3 2 4 6 2 10l-1 2H9l-1-2c-2-4-1-8 2-10L9 4z"/>` },
  watermelon: { emoji: "🍉", svg: `<path d="M3 13a9 9 0 0 0 18 0H3z"/><circle cx="9.5" cy="15.5" r=".7"/><circle cx="12" cy="16.5" r=".7"/><circle cx="14.5" cy="15.5" r=".7"/>` },
  whale: { emoji: "🐳", svg: `<path d="M3 14c0-4 4-7 10-7s8 3 8 7c0 3-3 5-8 5H7a4 4 0 0 1-4-5zM13 7V4M13 4c-1-1-2-1-3 0M13 4c1-1 2-1 3 0"/>` },
  wheel: { emoji: "🛞", svg: `<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="2"/><path d="M12 3.5V10M12 14v6.5M3.5 12H10M14 12h6.5"/>` },
  windmill: { emoji: "🌬️", svg: `<path d="M9 21l3-11 3 11M12 10L6 4M12 10l6-6M12 10l-6 6M12 10l6 6"/>` },
  "wine glass": { emoji: "🍷", svg: `<path d="M7 4h10v4a5 5 0 0 1-10 0V4zM12 13v7M8 20h8"/>` },
  wristwatch: { emoji: "⌚", svg: `<rect x="7" y="7" width="10" height="10" rx="2"/><path d="M9 7V3h6v4M9 17v4h6v-4M12 10v2.5l1.5 1"/>` },
  zigzag: { emoji: "〰️", svg: `<path d="M3 15l4-6 4 6 4-6 6 6"/>` },
};

/**
 * Resolve any of the 345 QuickDraw labels to a structured icon descriptor with
 * Unicode emoji, safe standalone SVG string, and display title.
 */
export function lookupQuickDrawIcon(label) {
  const key = String(label || "").trim();
  const entry = QUICKDRAW_ICONS[key];
  const safeTitle = key.replace(/[<>&"']/g, "");
  const inner = entry
    ? entry.svg
    : `<rect x="4" y="4" width="16" height="16" rx="3"/><path d="M8 15l3-4 2.5 2.5L16 10"/>`;
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" role="img" aria-label="${safeTitle}">${inner}</svg>`;
  return {
    label: key,
    emoji: entry ? entry.emoji : "✏️",
    curated: Boolean(entry),
    svg,
    svgInner: inner,
  };
}

/**
 * Curated drawable prompts for the 20-second Speed-Sketch Arena (all verified in QuickDraw 345).
 */
export const SPEED_PROMPTS = [
  "ladder",
  "sun",
  "clock",
  "cat",
  "umbrella",
  "envelope",
  "house",
  "sailboat",
  "fish",
  "crown",
  "square",
  "triangle",
  "eyeglasses",
  "bowtie",
  "circle",
  "star",
  "tree",
  "bicycle",
];

/** Pick `count` distinct challenge prompts using optional `rng` (defaults to Math.random). */
export function pickChallengeRounds(count = 6, rng = Math.random) {
  const pool = [...SPEED_PROMPTS];
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  return pool.slice(0, Math.min(count, pool.length));
}

/**
 * Check whether MobileViT's Top-K guesses satisfy the target prompt in Speed-Sketch Arena.
 * `strictTop1 = true` requires rank 1; `false` (casual mode) accepts Top 3.
 */
export function evaluateSpeedGuess(top, target, { strictTop1 = false, minProb = 0.08 } = {}) {
  const cleanTarget = String(target || "").trim().toLowerCase();
  const list = Array.isArray(top) ? top : [];
  const rankIdx = list.findIndex((item) => String(item.label || "").toLowerCase() === cleanTarget);
  const rank = rankIdx >= 0 ? rankIdx + 1 : null;
  const match = rankIdx >= 0 ? list[rankIdx] : null;
  const maxRank = strictTop1 ? 1 : 3;
  const matched = Boolean(match && rank <= maxRank && match.prob >= minProb);
  return {
    matched,
    rank,
    prob: match ? match.prob : 0,
    topGuess: list[0]?.label || "",
    topProb: list[0]?.prob || 0,
  };
}

/** Compute Shannon entropy (in bits) of a top-K probability slice (plus residual tail mass). */
export function computeEntropyBits(top) {
  const list = Array.isArray(top) ? top : [];
  let sum = 0;
  let h = 0;
  for (const item of list) {
    const p = Number(item.prob) || 0;
    if (p > 0) {
      sum += p;
      h -= p * Math.log2(p);
    }
  }
  const rest = Math.max(0, 1 - sum);
  if (rest > 1e-6) {
    h -= rest * Math.log2(rest);
  }
  return Math.round(h * 100) / 100;
}

/** Render a normalized preset sketch onto a 2D canvas context (optionally up to `maxStrokes`). */
export function drawPresetStrokes(ctx, width, height, preset, maxStrokes = Infinity, lineWidth = 12) {
  if (!preset || !Array.isArray(preset.strokes)) return 0;
  ctx.strokeStyle = "#eaf6f2";
  ctx.lineWidth = lineWidth;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const count = Math.min(preset.strokes.length, maxStrokes);
  for (let s = 0; s < count; s++) {
    const pts = preset.strokes[s].pts;
    if (!pts || pts.length < 2) continue;
    ctx.beginPath();
    ctx.moveTo(pts[0][0] * width, pts[0][1] * height);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i][0] * width, pts[i][1] * height);
    }
    ctx.stroke();
  }
  return count;
}

/** Add an indefinite article ("a" / "an") cleanly for TinyStories openings. */
export function withArticle(label) {
  const clean = String(label || "thing").trim();
  if (!clean) return "a friend";
  if (/^the\s+/i.test(clean)) return clean;
  const article = /^[aeiou]/i.test(clean) ? "an" : "a";
  return `${article} ${clean}`;
}

/**
 * Build a TinyStories-friendly story opener from 3 recognized QuickDraw doodles
 * [hero, object, setting] so llama2.c-stories15M generates a coherent story.
 */
export function buildDoodleStoryOpener(labels, tone = "adventure") {
  const [rawHero, rawObj, rawSetting] = (labels || []).map((l) => String(l || "").trim());
  const hero = rawHero || "cat";
  const obj = rawObj || "star";
  const setting = rawSetting || "house";
  const aHero = withArticle(hero);
  const aObj = withArticle(obj);
  const aSetting = withArticle(setting);

  if (tone === "bedtime") {
    return `Once upon a time, a gentle little ${hero} carried ${aObj} all the way back to ${aSetting}. Inside, `;
  }
  if (tone === "silly") {
    return `One sunny morning, ${aHero} laughed when ${aObj} bounced right onto ${aSetting}. Suddenly, `;
  }
  return `Once upon a time, there was ${aHero} who found a magic ${obj} right next to ${aSetting}. Together they `;
}
