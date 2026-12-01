// Curated Global Coordinate Gallery (180 verified world anchors), Zero-Network Vector World
// Coastlines, and Rights-Cleared Bundled Outdoor Scenes for Photo Geo-Detective.
//
// Zero external map tile requests, zero DOM dependencies, pure ESM so Node tests and browser UI
// share exact cartographic projections and gallery coordinates.

export const MAP_WIDTH = 1000;
export const MAP_HEIGHT = 500;

/** Project geographic [lat, lon] degrees into equirectangular SVG coordinates [x, y]. */
export function projectLatLon(lat, lon, width = MAP_WIDTH, height = MAP_HEIGHT) {
  const clampedLat = Math.max(-85, Math.min(85, Number(lat) || 0));
  const wrappedLon = ((((Number(lon) || 0) + 180) % 360) + 360) % 360 - 180;
  return {
    x: ((wrappedLon + 180) / 360) * width,
    y: ((90 - clampedLat) / 180) * height,
  };
}

/** Inverse equirectangular projection from SVG [x, y] to geographic { lat, lon }. */
export function unprojectXY(x, y, width = MAP_WIDTH, height = MAP_HEIGHT) {
  const cx = Math.max(0, Math.min(width, Number(x) || 0));
  const cy = Math.max(0, Math.min(height, Number(y) || 0));
  return {
    lat: Number((90 - (cy / height) * 180).toFixed(4)),
    lon: Number(((cx / width) * 360 - 180).toFixed(4)),
  };
}

/** Convert an array of [lon, lat] vertices into a closed SVG path string. */
export function ringToSvgPath(ring, width = MAP_WIDTH, height = MAP_HEIGHT) {
  if (!Array.isArray(ring) || ring.length < 3) return "";
  const parts = [];
  for (let i = 0; i < ring.length; i++) {
    const [lon, lat] = ring[i];
    const { x, y } = projectLatLon(lat, lon, width, height);
    parts.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`);
  }
  parts.push("Z");
  return parts.join(" ");
}

/**
 * Hand-verified simplified vector landmass coastlines in [lon, lat] degrees.
 * Zero external map tiles, zero network fetches, sharp at global and zoomed radar views.
 */
export const WORLD_LANDMASSES = Object.freeze([
  {
    id: "north-america",
    label: "North America",
    ring: [
      [-166, 60], [-165, 65], [-156, 71], [-141, 70], [-130, 70], [-115, 68],
      [-95, 69], [-82, 64], [-79, 53], [-64, 59], [-55, 52], [-60, 46],
      [-67, 45], [-70, 42], [-74, 40.5], [-76, 35], [-81, 31], [-80, 25],
      [-82, 25], [-83, 29], [-90, 29], [-97, 26], [-97, 21], [-90, 21],
      [-87, 21], [-88, 16], [-83, 15], [-83, 10], [-78, 8], [-80, 7.5],
      [-85, 10], [-92, 15], [-105, 19], [-109, 24], [-112, 31], [-115, 29],
      [-110, 23], [-115, 28], [-117, 32.5], [-121, 35], [-124, 40], [-124.5, 48],
      [-130, 54], [-138, 59], [-150, 61], [-156, 57], [-162, 55],
    ],
  },
  {
    id: "greenland",
    label: "Greenland",
    ring: [
      [-44, 60], [-52, 64], [-55, 72], [-68, 77], [-58, 82], [-30, 83],
      [-18, 79], [-22, 70], [-36, 65],
    ],
  },
  {
    id: "cuba-caribbean",
    label: "Cuba",
    ring: [[-85, 22], [-79, 23], [-74, 20.5], [-76, 19.8], [-82, 21.5]],
  },
  {
    id: "south-america",
    label: "South America",
    ring: [
      [-78, 9], [-72, 12], [-62, 10], [-52, 5], [-49, 0], [-40, -3],
      [-35, -6], [-38, -14], [-41, -22], [-48, -26], [-53, -34], [-58, -38],
      [-65, -42], [-67, -50], [-68, -55], [-73, -53], [-75, -46], [-72, -37],
      [-71, -24], [-70, -18], [-77, -12], [-81, -5], [-80, 1], [-78, 5],
    ],
  },
  {
    id: "iceland",
    label: "Iceland",
    ring: [[-24, 64], [-22, 66.2], [-14, 66], [-14, 64], [-20, 63.4]],
  },
  {
    id: "uk-ireland",
    label: "Great Britain",
    ring: [[-5.5, 50], [-5, 55], [-6, 58.5], [-2, 58.5], [1.7, 52.5], [1, 51], [-3, 50.3]],
  },
  {
    id: "ireland",
    label: "Ireland",
    ring: [[-10, 51.6], [-9.5, 54.4], [-6, 55.2], [-6, 52.2]],
  },
  {
    id: "eurasia",
    label: "Europe & Asia",
    ring: [
      [-9.3, 38.7], [-9, 43], [-2, 43.3], [-4.5, 48.2], [2, 51], [6, 53.5],
      [9, 55], [10.5, 57.5], [8, 58], [5, 61], [12, 66], [20, 70], [30, 70],
      [42, 67], [58, 70], [72, 73], [104, 77], [135, 72], [170, 69], [178, 65],
      [162, 60], [156, 52], [141, 53], [135, 44], [129, 39], [126, 35],
      [129, 35], [126, 38], [121, 39], [118, 39], [122, 37], [121, 31],
      [120, 26], [114, 22], [108, 21], [109, 12], [105, 9], [100, 13],
      [103.8, 1.3], [100, 5], [98, 16], [90, 22], [85, 20], [80, 13],
      [77.5, 8], [73, 18], [68, 23], [62, 25], [56, 26], [50, 29],
      [51, 25], [59, 22], [53, 16], [44, 13], [40, 20], [35, 29],
      [35, 36], [27, 37], [26, 40], [24, 37.5], [20, 39], [16, 44],
      [13, 45.5], [15, 40], [18, 40], [16, 38], [12.5, 41.5], [9, 44],
      [5, 43], [3, 42], [-1, 37], [-5.5, 36], [-9, 37],
    ],
  },
  {
    id: "africa",
    label: "Africa",
    ring: [
      [-6, 35.8], [3, 36.8], [10, 37], [12, 33], [20, 32], [25, 31.5],
      [32.5, 31.2], [35, 25], [39, 18], [43, 12], [51, 11.5], [49, 6],
      [41, -2], [40, -11], [35, -19], [33, -26], [28, -33], [18.4, -34.2],
      [15, -26], [12, -16], [12, -6], [9, 4], [2, 6], [-8, 5],
      [-15, 11], [-17.4, 14.7], [-16, 21], [-13, 28], [-9.5, 31],
    ],
  },
  {
    id: "madagascar",
    label: "Madagascar",
    ring: [[44, -25], [44, -18], [49, -12], [50, -16], [47, -25]],
  },
  {
    id: "sri-lanka",
    label: "Sri Lanka",
    ring: [[80, 9.6], [81.8, 7.2], [80.6, 6], [79.7, 7.5]],
  },
  {
    id: "japan",
    label: "Japan",
    ring: [
      [130, 31.5], [131, 34], [136, 35], [140, 35.5], [141.5, 41],
      [145, 43.5], [141, 45], [140, 41], [137, 37], [133, 35.5], [129.5, 33],
    ],
  },
  {
    id: "taiwan",
    label: "Taiwan",
    ring: [[120.2, 22], [121.6, 25.2], [122, 24], [120.9, 21.9]],
  },
  {
    id: "philippines",
    label: "Philippines",
    ring: [[120, 18.5], [122.5, 18], [126, 8], [122, 6.5], [120, 14]],
  },
  {
    id: "sumatra",
    label: "Sumatra",
    ring: [[95.5, 5.5], [99, 3], [105.5, -5.8], [103.5, -5.5], [97, 2]],
  },
  {
    id: "java",
    label: "Java",
    ring: [[105.5, -6.2], [114.4, -7.8], [114, -8.7], [106, -7]],
  },
  {
    id: "borneo",
    label: "Borneo",
    ring: [[109.5, 1.5], [116.5, 6.8], [118.5, 4.5], [116, -3.5], [111, -3]],
  },
  {
    id: "new-guinea",
    label: "New Guinea",
    ring: [[131, -1.5], [141, -2.5], [150, -10], [146, -9.5], [138, -7], [132, -3.5]],
  },
  {
    id: "australia",
    label: "Australia",
    ring: [
      [114, -22], [122, -17], [131, -12], [136, -12.5], [142.5, -11], [146, -18],
      [153.5, -27], [151.2, -34], [147, -38.5], [140, -38], [136, -34.5],
      [129, -31.8], [122, -34], [115, -34], [113.5, -26],
    ],
  },
  {
    id: "tasmania",
    label: "Tasmania",
    ring: [[145, -41], [148.2, -41.2], [147.2, -43.5], [145.5, -43]],
  },
  {
    id: "new-zealand-north",
    label: "New Zealand (North)",
    ring: [[173, -34.5], [178.5, -37.7], [175.5, -41.3], [174, -39]],
  },
  {
    id: "new-zealand-south",
    label: "New Zealand (South)",
    ring: [[173, -41], [174, -41.8], [168.5, -46.5], [166.5, -45.8], [170.5, -42.5]],
  },
]);

/**
 * 180 curated global cities, natural landmarks, and biome anchors encoded live by
 * Xenova/geoclip-large-patch14 location_model_int8.onnx inside the Web Worker.
 */
export const GEO_GALLERY = Object.freeze([
  // ── North America (42) ───────────────────────────────────────────────────────
  { id: "yosemite", name: "Yosemite Valley", region: "California", country: "USA", continent: "North America", lat: 37.7456, lon: -119.5936, biome: "Sierra Granite Valley" },
  { id: "nyc-lic", name: "New York City (Long Island City)", region: "New York", country: "USA", continent: "North America", lat: 40.7447, lon: -73.9485, biome: "Coastal Metropolis" },
  { id: "manhattan", name: "Manhattan / Midtown NYC", region: "New York", country: "USA", continent: "North America", lat: 40.758, lon: -73.9855, biome: "Urban Skyline" },
  { id: "san-francisco", name: "San Francisco", region: "California", country: "USA", continent: "North America", lat: 37.7749, lon: -122.4194, biome: "Pacific Bay City" },
  { id: "lake-tahoe", name: "Lake Tahoe", region: "California / Nevada", country: "USA", continent: "North America", lat: 39.0968, lon: -120.0324, biome: "Alpine Lake" },
  { id: "los-angeles", name: "Los Angeles", region: "California", country: "USA", continent: "North America", lat: 34.0522, lon: -118.2437, biome: "Mediterranean Metro" },
  { id: "san-diego", name: "San Diego", region: "California", country: "USA", continent: "North America", lat: 32.7157, lon: -117.1611, biome: "Coastal Southern California" },
  { id: "grand-canyon", name: "Grand Canyon", region: "Arizona", country: "USA", continent: "North America", lat: 36.1069, lon: -112.1129, biome: "Arid Red-Rock Gorge" },
  { id: "monument-valley", name: "Monument Valley", region: "Utah / Arizona", country: "USA", continent: "North America", lat: 36.998, lon: -110.0985, biome: "Colorado Plateau Desert" },
  { id: "yellowstone", name: "Yellowstone National Park", region: "Wyoming", country: "USA", continent: "North America", lat: 44.428, lon: -110.5885, biome: "Geothermal Conifer Basin" },
  { id: "glacier-np", name: "Glacier National Park", region: "Montana", country: "USA", continent: "North America", lat: 48.7596, lon: -113.787, biome: "Northern Rockies" },
  { id: "seattle", name: "Seattle", region: "Washington", country: "USA", continent: "North America", lat: 47.6062, lon: -122.3321, biome: "Pacific Northwest" },
  { id: "mt-rainier", name: "Mount Rainier", region: "Washington", country: "USA", continent: "North America", lat: 46.8523, lon: -121.7603, biome: "Cascade Volcano" },
  { id: "portland-or", name: "Portland", region: "Oregon", country: "USA", continent: "North America", lat: 45.5152, lon: -122.6784, biome: "Temperate Rainforest City" },
  { id: "denver", name: "Denver", region: "Colorado", country: "USA", continent: "North America", lat: 39.7392, lon: -104.9903, biome: "High Plains / Rockies" },
  { id: "las-vegas", name: "Las Vegas", region: "Nevada", country: "USA", continent: "North America", lat: 36.1699, lon: -115.1398, biome: "Mojave Desert Metro" },
  { id: "austin", name: "Austin", region: "Texas", country: "USA", continent: "North America", lat: 30.2672, lon: -97.7431, biome: "Texas Hill Country" },
  { id: "new-orleans", name: "New Orleans", region: "Louisiana", country: "USA", continent: "North America", lat: 29.9511, lon: -90.0715, biome: "Mississippi Delta" },
  { id: "miami", name: "Miami", region: "Florida", country: "USA", continent: "North America", lat: 25.7617, lon: -80.1918, biome: "Subtropical Coast" },
  { id: "atlanta", name: "Atlanta", region: "Georgia", country: "USA", continent: "North America", lat: 33.749, lon: -84.388, biome: "Piedmont Forest Metro" },
  { id: "washington-dc", name: "Washington, D.C.", region: "District of Columbia", country: "USA", continent: "North America", lat: 38.9072, lon: -77.0369, biome: "Mid-Atlantic Capital" },
  { id: "philadelphia", name: "Philadelphia", region: "Pennsylvania", country: "USA", continent: "North America", lat: 39.9526, lon: -75.1652, biome: "Northeast Historic City" },
  { id: "boston", name: "Boston", region: "Massachusetts", country: "USA", continent: "North America", lat: 42.3601, lon: -71.0589, biome: "New England Harbor" },
  { id: "chicago", name: "Chicago", region: "Illinois", country: "USA", continent: "North America", lat: 41.8781, lon: -87.6298, biome: "Great Lakes Skyline" },
  { id: "minneapolis", name: "Minneapolis", region: "Minnesota", country: "USA", continent: "North America", lat: 44.9778, lon: -93.265, biome: "Upper Midwest Lakes" },
  { id: "anchorage", name: "Anchorage", region: "Alaska", country: "USA", continent: "North America", lat: 61.2181, lon: -149.9003, biome: "Subarctic Coast" },
  { id: "honolulu", name: "Honolulu / Oahu", region: "Hawaii", country: "USA", continent: "North America", lat: 21.3069, lon: -157.8583, biome: "Tropical Pacific Island" },
  { id: "banff-moraine", name: "Banff / Moraine Lake", region: "Alberta", country: "Canada", continent: "North America", lat: 51.3217, lon: -116.186, biome: "Canadian Rockies Glacial Lake" },
  { id: "vancouver", name: "Vancouver", region: "British Columbia", country: "Canada", continent: "North America", lat: 49.2827, lon: -123.1207, biome: "Pacific Mountain Harbor" },
  { id: "toronto", name: "Toronto", region: "Ontario", country: "Canada", continent: "North America", lat: 43.6532, lon: -79.3832, biome: "Great Lakes Metropolis" },
  { id: "montreal", name: "Montreal", region: "Quebec", country: "Canada", continent: "North America", lat: 45.5017, lon: -73.5673, biome: "St. Lawrence River City" },
  { id: "quebec-city", name: "Quebec City", region: "Quebec", country: "Canada", continent: "North America", lat: 46.8139, lon: -71.208, biome: "Historic Fortified River Town" },
  { id: "calgary", name: "Calgary", region: "Alberta", country: "Canada", continent: "North America", lat: 51.0447, lon: -114.0719, biome: "Foothills Prairie" },
  { id: "halifax", name: "Halifax", region: "Nova Scotia", country: "Canada", continent: "North America", lat: 44.6488, lon: -63.5752, biome: "North Atlantic Coast" },
  { id: "mexico-city", name: "Mexico City", region: "CDMX", country: "Mexico", continent: "North America", lat: 19.4326, lon: -99.1332, biome: "High-Altitude Basin Metro" },
  { id: "oaxaca", name: "Oaxaca", region: "Oaxaca", country: "Mexico", continent: "North America", lat: 17.0732, lon: -96.7266, biome: "Sierra Madre Colonial Valley" },
  { id: "cancun", name: "Cancun / Riviera Maya", region: "Quintana Roo", country: "Mexico", continent: "North America", lat: 21.1619, lon: -86.8515, biome: "Caribbean Limestone Coast" },
  { id: "guadalajara", name: "Guadalajara", region: "Jalisco", country: "Mexico", continent: "North America", lat: 20.6597, lon: -103.3496, biome: "Western Mexican Highlands" },
  { id: "havana", name: "Havana", region: "La Habana", country: "Cuba", continent: "North America", lat: 23.1136, lon: -82.3666, biome: "Caribbean Colonial Harbor" },
  { id: "san-jose-cr", name: "San Jose / Arenal", region: "Central Valley", country: "Costa Rica", continent: "North America", lat: 9.9281, lon: -84.0907, biome: "Tropical Cloud Forest" },
  { id: "panama-city", name: "Panama City", region: "Panama", country: "Panama", continent: "North America", lat: 8.9824, lon: -79.5199, biome: "Isthmus Tropical Skyline" },
  { id: "nuuk", name: "Nuuk", region: "Sermersooq", country: "Greenland", continent: "North America", lat: 64.1814, lon: -51.6941, biome: "Arctic Fjord Coast" },

  // ── South America (18) ───────────────────────────────────────────────────────
  { id: "rio", name: "Rio de Janeiro", region: "Rio de Janeiro", country: "Brazil", continent: "South America", lat: -22.9068, lon: -43.1729, biome: "Granite Bay Tropical Coast" },
  { id: "sao-paulo", name: "Sao Paulo", region: "Sao Paulo", country: "Brazil", continent: "South America", lat: -23.5505, lon: -46.6333, biome: "Dense High-Rise Plateau" },
  { id: "salvador", name: "Salvador da Bahia", region: "Bahia", country: "Brazil", continent: "South America", lat: -12.9714, lon: -38.5014, biome: "Atlantic Colonial Coast" },
  { id: "manaus", name: "Manaus / Amazon Basin", region: "Amazonas", country: "Brazil", continent: "South America", lat: -3.119, lon: -60.0217, biome: "Equatorial Rainforest River" },
  { id: "iguazu", name: "Iguazu Falls", region: "Parana / Misiones", country: "Brazil / Argentina", continent: "South America", lat: -25.6953, lon: -54.4367, biome: "Subtropical Basalt Cataract" },
  { id: "buenos-aires", name: "Buenos Aires", region: "CABA", country: "Argentina", continent: "South America", lat: -34.6037, lon: -58.3816, biome: "Rio de la Plata Metropolis" },
  { id: "bariloche", name: "Bariloche / Patagonia", region: "Rio Negro", country: "Argentina", continent: "South America", lat: -41.1335, lon: -71.3103, biome: "Andean Glacial Lakes" },
  { id: "ushuaia", name: "Ushuaia / Tierra del Fuego", region: "Tierra del Fuego", country: "Argentina", continent: "South America", lat: -54.8019, lon: -68.303, biome: "Subpolar Fuegian Channel" },
  { id: "santiago", name: "Santiago", region: "Metropolitan", country: "Chile", continent: "South America", lat: -33.4489, lon: -70.6693, biome: "Andean Foothill Valley" },
  { id: "atacama", name: "San Pedro de Atacama", region: "Antofagasta", country: "Chile", continent: "South America", lat: -22.9087, lon: -68.1997, biome: "High-Altitude Salt Desert" },
  { id: "torres-del-paine", name: "Torres del Paine", region: "Magallanes", country: "Chile", continent: "South America", lat: -50.9423, lon: -73.4068, biome: "Patagonian Granite Towers" },
  { id: "lima", name: "Lima", region: "Lima", country: "Peru", continent: "South America", lat: -12.0464, lon: -77.0428, biome: "Pacific Coastal Desert" },
  { id: "cusco", name: "Cusco / Machu Picchu", region: "Cusco", country: "Peru", continent: "South America", lat: -13.1631, lon: -72.545, biome: "Andean Cloud Peaks" },
  { id: "la-paz", name: "La Paz / Uyuni", region: "Altiplano", country: "Bolivia", continent: "South America", lat: -16.4897, lon: -68.1193, biome: "High Andean Canyon" },
  { id: "quito", name: "Quito", region: "Pichincha", country: "Ecuador", continent: "South America", lat: -0.1807, lon: -78.4678, biome: "Equatorial Volcanic Valley" },
  { id: "bogota", name: "Bogota", region: "Cundinamarca", country: "Colombia", continent: "South America", lat: 4.711, lon: -74.0721, biome: "Andean Savanna" },
  { id: "cartagena", name: "Cartagena", region: "Bolivar", country: "Colombia", continent: "South America", lat: 10.391, lon: -75.4794, biome: "Caribbean Walled Port" },
  { id: "montevideo", name: "Montevideo", region: "Montevideo", country: "Uruguay", continent: "South America", lat: -34.9011, lon: -56.1645, biome: "South Atlantic Estuary" },

  // ── Europe (48) ──────────────────────────────────────────────────────────────
  { id: "evora", name: "Evora", region: "Alentejo", country: "Portugal", continent: "Europe", lat: 38.5714, lon: -7.9135, biome: "Alentejo Whitewashed Town" },
  { id: "lisbon", name: "Lisbon", region: "Lisboa", country: "Portugal", continent: "Europe", lat: 38.7223, lon: -9.1393, biome: "Atlantic Tile-Roof Hills" },
  { id: "porto", name: "Porto", region: "Norte", country: "Portugal", continent: "Europe", lat: 41.1579, lon: -8.6291, biome: "Douro River Terraces" },
  { id: "faro", name: "Faro / Algarve", region: "Algarve", country: "Portugal", continent: "Europe", lat: 37.0194, lon: -7.9322, biome: "Southern Iberian Coast" },
  { id: "seville", name: "Seville", region: "Andalusia", country: "Spain", continent: "Europe", lat: 37.3891, lon: -5.9845, biome: "Andalusian Courtyard City" },
  { id: "madrid", name: "Madrid", region: "Community of Madrid", country: "Spain", continent: "Europe", lat: 40.4168, lon: -3.7038, biome: "Iberian Central Plateau" },
  { id: "barcelona", name: "Barcelona", region: "Catalonia", country: "Spain", continent: "Europe", lat: 41.3874, lon: 2.1686, biome: "Mediterranean Grid Metropolis" },
  { id: "granada", name: "Granada", region: "Andalusia", country: "Spain", continent: "Europe", lat: 37.1773, lon: -3.5986, biome: "Sierra Nevada Foothills" },
  { id: "paris", name: "Paris", region: "Ile-de-France", country: "France", continent: "Europe", lat: 48.8566, lon: 2.3522, biome: "Haussmann Limestone Capital" },
  { id: "nice", name: "Nice / Cote d'Azur", region: "Provence", country: "France", continent: "Europe", lat: 43.7102, lon: 7.262, biome: "French Riviera" },
  { id: "lyon", name: "Lyon", region: "Auvergne-Rhone-Alpes", country: "France", continent: "Europe", lat: 45.764, lon: 4.8357, biome: "Rhone-Saone Confluence" },
  { id: "chamonix", name: "Chamonix / Mont Blanc", region: "Haute-Savoie", country: "France", continent: "Europe", lat: 45.9237, lon: 6.8694, biome: "High Western Alps" },
  { id: "london", name: "London", region: "Greater London", country: "United Kingdom", continent: "Europe", lat: 51.5074, lon: -0.1278, biome: "Thames Metropolis" },
  { id: "edinburgh", name: "Edinburgh", region: "Scotland", country: "United Kingdom", continent: "Europe", lat: 55.9533, lon: -3.1883, biome: "Scottish Stone Crags" },
  { id: "scottish-highlands", name: "Isle of Skye / Highlands", region: "Scotland", country: "United Kingdom", continent: "Europe", lat: 57.2736, lon: -6.2155, biome: "North Atlantic Moorland" },
  { id: "dublin", name: "Dublin", region: "Leinster", country: "Ireland", continent: "Europe", lat: 53.3498, lon: -6.2603, biome: "Irish Sea Georgian Port" },
  { id: "reykjavik", name: "Reykjavik", region: "Capital Region", country: "Iceland", continent: "Europe", lat: 64.1466, lon: -21.9426, biome: "Subarctic Volcanic Coast" },
  { id: "amsterdam", name: "Amsterdam", region: "North Holland", country: "Netherlands", continent: "Europe", lat: 52.3676, lon: 4.9041, biome: "Brick Canal Ring" },
  { id: "brussels", name: "Brussels", region: "Brussels", country: "Belgium", continent: "Europe", lat: 50.8503, lon: 4.3517, biome: "Low Countries Capital" },
  { id: "mainz", name: "Mainz / Rhine Valley", region: "Rhineland-Palatinate", country: "Germany", continent: "Europe", lat: 50.0012, lon: 8.2763, biome: "Rhine River Valley" },
  { id: "berlin", name: "Berlin", region: "Berlin", country: "Germany", continent: "Europe", lat: 52.52, lon: 13.405, biome: "North European Plain City" },
  { id: "munich", name: "Munich", region: "Bavaria", country: "Germany", continent: "Europe", lat: 48.1351, lon: 11.582, biome: "Bavarian Alpine Foreland" },
  { id: "hamburg", name: "Hamburg", region: "Hamburg", country: "Germany", continent: "Europe", lat: 53.5511, lon: 9.9937, biome: "Elbe Brick Warehouse Port" },
  { id: "zurich", name: "Zurich", region: "Zurich", country: "Switzerland", continent: "Europe", lat: 47.3769, lon: 8.5417, biome: "Swiss Plateau Lake City" },
  { id: "lauterbrunnen", name: "Lauterbrunnen / Bernese Alps", region: "Bern", country: "Switzerland", continent: "Europe", lat: 46.5935, lon: 7.9091, biome: "Glacial Alpine Valley" },
  { id: "vienna", name: "Vienna", region: "Vienna", country: "Austria", continent: "Europe", lat: 48.2082, lon: 16.3738, biome: "Danube Imperial Capital" },
  { id: "innsbruck", name: "Innsbruck / Tyrol", region: "Tyrol", country: "Austria", continent: "Europe", lat: 47.2692, lon: 11.4041, biome: "Eastern Alpine Valley" },
  { id: "prague", name: "Prague", region: "Bohemia", country: "Czechia", continent: "Europe", lat: 50.0755, lon: 14.4378, biome: "Vltava Baroque Spires" },
  { id: "warsaw", name: "Warsaw", region: "Masovia", country: "Poland", continent: "Europe", lat: 52.2297, lon: 21.0122, biome: "Vistula Central Plain" },
  { id: "krakow", name: "Krakow", region: "Lesser Poland", country: "Poland", continent: "Europe", lat: 50.0647, lon: 19.945, biome: "Historic Market Square" },
  { id: "budapest", name: "Budapest", region: "Central Hungary", country: "Hungary", continent: "Europe", lat: 47.4979, lon: 19.0402, biome: "Danube Twin-Bank Capital" },
  { id: "rome", name: "Rome", region: "Lazio", country: "Italy", continent: "Europe", lat: 41.9028, lon: 12.4964, biome: "Travertine Classical Capital" },
  { id: "venice", name: "Venice", region: "Veneto", country: "Italy", continent: "Europe", lat: 45.4408, lon: 12.3155, biome: "Adriatic Lagoon Canals" },
  { id: "florence", name: "Florence", region: "Tuscany", country: "Italy", continent: "Europe", lat: 43.7696, lon: 11.2558, biome: "Tuscan Terracotta Hills" },
  { id: "milan", name: "Milan", region: "Lombardy", country: "Italy", continent: "Europe", lat: 45.4642, lon: 9.19, biome: "Po Valley Metropolis" },
  { id: "naples", name: "Naples / Amalfi", region: "Campania", country: "Italy", continent: "Europe", lat: 40.8518, lon: 14.2681, biome: "Tyrrhenian Volcanic Coast" },
  { id: "dolomites", name: "Dolomites / Cortina", region: "South Tyrol", country: "Italy", continent: "Europe", lat: 46.5405, lon: 12.1357, biome: "Limestone Spire Alps" },
  { id: "athens", name: "Athens", region: "Attica", country: "Greece", continent: "Europe", lat: 37.9838, lon: 23.7275, biome: "Aegean Limestone Basin" },
  { id: "santorini", name: "Santorini / Cyclades", region: "South Aegean", country: "Greece", continent: "Europe", lat: 36.3932, lon: 25.4615, biome: "Aegean Whitewashed Caldera" },
  { id: "dubrovnik", name: "Dubrovnik", region: "Dalmatia", country: "Croatia", continent: "Europe", lat: 42.6507, lon: 18.0944, biome: "Adriatic Limestone Coast" },
  { id: "istanbul", name: "Istanbul", region: "Marmara", country: "Turkey", continent: "Europe", lat: 41.0082, lon: 28.9784, biome: "Bosphorus Strait Metropolis" },
  { id: "copenhagen", name: "Copenhagen", region: "Capital Region", country: "Denmark", continent: "Europe", lat: 55.6761, lon: 12.5683, biome: "Baltic Strait Harbor" },
  { id: "stockholm", name: "Stockholm", region: "Stockholm", country: "Sweden", continent: "Europe", lat: 59.3293, lon: 18.0686, biome: "Nordic Granite Archipelago" },
  { id: "oslo", name: "Oslo", region: "Eastern Norway", country: "Norway", continent: "Europe", lat: 59.9139, lon: 10.7522, biome: "Scandinavian Fjord Capital" },
  { id: "tromso", name: "Tromso / Lofoten", region: "Northern Norway", country: "Norway", continent: "Europe", lat: 69.6492, lon: 18.9553, biome: "Arctic Fjord Peaks" },
  { id: "helsinki", name: "Helsinki", region: "Uusimaa", country: "Finland", continent: "Europe", lat: 60.1699, lon: 24.9384, biome: "Gulf of Finland Coast" },
  { id: "bucharest", name: "Bucharest", region: "Muntenia", country: "Romania", continent: "Europe", lat: 44.4268, lon: 26.1025, biome: "Lower Danube Plain" },
  { id: "kyiv", name: "Kyiv", region: "Kyiv", country: "Ukraine", continent: "Europe", lat: 50.4501, lon: 30.5234, biome: "Dnieper River Hills" },

  // ── Africa (20) ──────────────────────────────────────────────────────────────
  { id: "cairo", name: "Cairo / Giza", region: "Cairo", country: "Egypt", continent: "Africa", lat: 30.0444, lon: 31.2357, biome: "Nile Delta Arid Metropolis" },
  { id: "marrakech", name: "Marrakech", region: "Marrakech-Safi", country: "Morocco", continent: "Africa", lat: 31.6295, lon: -7.9811, biome: "Atlas Foothill Ochre Medina" },
  { id: "casablanca", name: "Casablanca", region: "Casablanca-Settat", country: "Morocco", continent: "Africa", lat: 33.5731, lon: -7.5898, biome: "North Atlantic Maghreb Port" },
  { id: "tunis", name: "Tunis", region: "Tunis", country: "Tunisia", continent: "Africa", lat: 36.8065, lon: 10.1815, biome: "Mediterranean North Africa" },
  { id: "algiers", name: "Algiers", region: "Algiers", country: "Algeria", continent: "Africa", lat: 36.7538, lon: 3.0588, biome: "Whitewashed Coastal Hills" },
  { id: "dakar", name: "Dakar", region: "Dakar", country: "Senegal", continent: "Africa", lat: 14.7167, lon: -17.4677, biome: "West African Atlantic Peninsula" },
  { id: "accra", name: "Accra", region: "Greater Accra", country: "Ghana", continent: "Africa", lat: 5.6037, lon: -0.187, biome: "Gulf of Guinea Coast" },
  { id: "lagos", name: "Lagos", region: "Lagos", country: "Nigeria", continent: "Africa", lat: 6.5244, lon: 3.3792, biome: "Coastal Lagoon Megacity" },
  { id: "addis-ababa", name: "Addis Ababa", region: "Addis Ababa", country: "Ethiopia", continent: "Africa", lat: 9.03, lon: 38.74, biome: "Ethiopian Highland Plateau" },
  { id: "nairobi", name: "Nairobi", region: "Nairobi", country: "Kenya", continent: "Africa", lat: -1.2921, lon: 36.8219, biome: "East African Savanna Highland" },
  { id: "serengeti", name: "Serengeti / Kilimanjaro", region: "Arusha", country: "Tanzania", continent: "Africa", lat: -2.3333, lon: 34.8333, biome: "Acacia Savanna Plains" },
  { id: "zanzibar", name: "Zanzibar / Stone Town", region: "Zanzibar", country: "Tanzania", continent: "Africa", lat: -6.1659, lon: 39.2026, biome: "Swahili Coral Coast" },
  { id: "kampala", name: "Kampala", region: "Central", country: "Uganda", continent: "Africa", lat: 0.3476, lon: 32.5825, biome: "Lake Victoria Hills" },
  { id: "kigali", name: "Kigali", region: "Kigali", country: "Rwanda", continent: "Africa", lat: -1.9441, lon: 30.0619, biome: "Albertine Rift Terraced Hills" },
  { id: "victoria-falls", name: "Victoria Falls", region: "Matabeleland", country: "Zimbabwe / Zambia", continent: "Africa", lat: -17.9243, lon: 25.8572, biome: "Zambezi Gorge Cataract" },
  { id: "windhoek", name: "Sossusvlei / Namib", region: "Hardap", country: "Namibia", continent: "Africa", lat: -24.7274, lon: 15.3424, biome: "Red Coastal Sand Dunes" },
  { id: "johannesburg", name: "Johannesburg", region: "Gauteng", country: "South Africa", continent: "Africa", lat: -26.2041, lon: 28.0473, biome: "Highveld Plateau Metro" },
  { id: "cape-town", name: "Cape Town", region: "Western Cape", country: "South Africa", continent: "Africa", lat: -33.9249, lon: 18.4241, biome: "Table Mountain Cape Coast" },
  { id: "antananarivo", name: "Antananarivo", region: "Analamanga", country: "Madagascar", continent: "Africa", lat: -18.8792, lon: 47.5079, biome: "Central Highland Terraces" },
  { id: "luxor", name: "Luxor / Upper Nile", region: "Luxor", country: "Egypt", continent: "Africa", lat: 25.6872, lon: 32.6396, biome: "Arid Nile Valley" },

  // ── Asia & Middle East (40) ──────────────────────────────────────────────────
  { id: "pahalgam", name: "Pahalgam Valley (Kashmir)", region: "Jammu & Kashmir", country: "India", continent: "Asia", lat: 34.0161, lon: 75.315, biome: "Western Himalayan Spruce Valley" },
  { id: "srinagar", name: "Srinagar / Dal Lake", region: "Jammu & Kashmir", country: "India", continent: "Asia", lat: 34.0837, lon: 74.7973, biome: "Kashmir Vale" },
  { id: "leh-ladakh", name: "Leh / Ladakh", region: "Ladakh", country: "India", continent: "Asia", lat: 34.1526, lon: 77.5771, biome: "Trans-Himalayan High Desert" },
  { id: "shimla", name: "Shimla / Himachal", region: "Himachal Pradesh", country: "India", continent: "Asia", lat: 31.1048, lon: 77.1734, biome: "Cedar Mountain Ridge" },
  { id: "new-delhi", name: "New Delhi", region: "Delhi", country: "India", continent: "Asia", lat: 28.6139, lon: 77.209, biome: "Indo-Gangetic Capital" },
  { id: "jaipur", name: "Jaipur", region: "Rajasthan", country: "India", continent: "Asia", lat: 26.9124, lon: 75.7873, biome: "Arid Sandstone Palace City" },
  { id: "mumbai", name: "Mumbai", region: "Maharashtra", country: "India", continent: "Asia", lat: 19.076, lon: 72.8777, biome: "Arabian Sea Megacity" },
  { id: "bengaluru", name: "Bengaluru", region: "Karnataka", country: "India", continent: "Asia", lat: 12.9716, lon: 77.5946, biome: "Deccan Plateau Garden City" },
  { id: "kerala", name: "Kochi / Kerala Backwaters", region: "Kerala", country: "India", continent: "Asia", lat: 9.9312, lon: 76.2673, biome: "Malabar Tropical Palms" },
  { id: "kathmandu", name: "Kathmandu / Himalayas", region: "Bagmati", country: "Nepal", continent: "Asia", lat: 27.7172, lon: 85.324, biome: "Central Himalayan Valley" },
  { id: "hunza", name: "Hunza Valley / Karakoram", region: "Gilgit-Baltistan", country: "Pakistan", continent: "Asia", lat: 36.3167, lon: 74.65, biome: "Karakoram Glacial Gorge" },
  { id: "colombo", name: "Colombo / Kandy", region: "Western", country: "Sri Lanka", continent: "Asia", lat: 6.9271, lon: 79.8612, biome: "Indian Ocean Tropical Coast" },
  { id: "dubai", name: "Dubai", region: "Dubai", country: "UAE", continent: "Asia", lat: 25.2048, lon: 55.2708, biome: "Persian Gulf Glass Skyline" },
  { id: "petra", name: "Petra / Wadi Rum", region: "Ma'an", country: "Jordan", continent: "Asia", lat: 30.3285, lon: 35.4444, biome: "Rose Sandstone Desert" },
  { id: "tel-aviv", name: "Tel Aviv / Jerusalem", region: "Coastal Plain", country: "Israel", continent: "Asia", lat: 32.0853, lon: 34.7818, biome: "Levant Mediterranean Coast" },
  { id: "cappadocia", name: "Cappadocia", region: "Central Anatolia", country: "Turkey", continent: "Asia", lat: 38.6431, lon: 34.8289, biome: "Volcanic Tuff Valleys" },
  { id: "tbilisi", name: "Tbilisi / Caucasus", region: "Tbilisi", country: "Georgia", continent: "Asia", lat: 41.7151, lon: 44.8271, biome: "South Caucasus Gorge" },
  { id: "almaty", name: "Almaty / Tian Shan", region: "Almaty", country: "Kazakhstan", continent: "Asia", lat: 43.222, lon: 76.8512, biome: "Central Asian Alpine Steppe" },
  { id: "samarkand", name: "Samarkand", region: "Samarkand", country: "Uzbekistan", continent: "Asia", lat: 39.6542, lon: 66.9597, biome: "Silk Road Tile Oasis" },
  { id: "beijing", name: "Beijing", region: "Beijing", country: "China", continent: "Asia", lat: 39.9042, lon: 116.4074, biome: "North China Plain Capital" },
  { id: "shanghai", name: "Shanghai", region: "Shanghai", country: "China", continent: "Asia", lat: 31.2304, lon: 121.4737, biome: "Yangtze Riverfront Skyline" },
  { id: "chengdu", name: "Chengdu / Sichuan", region: "Sichuan", country: "China", continent: "Asia", lat: 30.5728, lon: 104.0668, biome: "Sichuan Basin Foothills" },
  { id: "guilin", name: "Guilin / Yangshuo", region: "Guangxi", country: "China", continent: "Asia", lat: 25.274, lon: 110.2993, biome: "Subtropical Karst Peaks" },
  { id: "hong-kong", name: "Hong Kong", region: "Hong Kong SAR", country: "China", continent: "Asia", lat: 22.3193, lon: 114.1694, biome: "Victoria Harbour Dense Towers" },
  { id: "taipei", name: "Taipei", region: "Northern Taiwan", country: "Taiwan", continent: "Asia", lat: 25.033, lon: 121.5654, biome: "Subtropical Mountain Basin" },
  { id: "tokyo", name: "Tokyo", region: "Kanto", country: "Japan", continent: "Asia", lat: 35.6762, lon: 139.6503, biome: "Neon Urban Megalopolis" },
  { id: "kyoto", name: "Kyoto", region: "Kansai", country: "Japan", continent: "Asia", lat: 35.0116, lon: 135.7681, biome: "Cedar Temple Basin" },
  { id: "osaka", name: "Osaka", region: "Kansai", country: "Japan", continent: "Asia", lat: 34.6937, lon: 135.5023, biome: "Canal Commercial Metropolis" },
  { id: "sapporo", name: "Sapporo / Hokkaido", region: "Hokkaido", country: "Japan", continent: "Asia", lat: 43.0618, lon: 141.3545, biome: "Snowy Northern Island" },
  { id: "mt-fuji", name: "Mount Fuji / Hakone", region: "Yamanashi", country: "Japan", continent: "Asia", lat: 35.3606, lon: 138.7274, biome: "Volcanic Lake Cone" },
  { id: "seoul", name: "Seoul", region: "Seoul", country: "South Korea", continent: "Asia", lat: 37.5665, lon: 126.978, biome: "Han River Mountain Metro" },
  { id: "busan", name: "Busan", region: "Yeongnam", country: "South Korea", continent: "Asia", lat: 35.1796, lon: 129.0756, biome: "Korean Strait Coastal Towers" },
  { id: "bangkok", name: "Bangkok", region: "Central", country: "Thailand", continent: "Asia", lat: 13.7563, lon: 100.5018, biome: "Chao Phraya Tropical Metro" },
  { id: "chiang-mai", name: "Chiang Mai", region: "Northern", country: "Thailand", continent: "Asia", lat: 18.7883, lon: 98.9853, biome: "Mekong Highland Temples" },
  { id: "hanoi", name: "Hanoi / Ha Long Bay", region: "Red River Delta", country: "Vietnam", continent: "Asia", lat: 21.0278, lon: 105.8342, biome: "Tropical Limestone Delta" },
  { id: "ho-chi-minh", name: "Ho Chi Minh City", region: "Southeast", country: "Vietnam", continent: "Asia", lat: 10.8231, lon: 106.6297, biome: "Mekong River Metropolis" },
  { id: "singapore", name: "Singapore", region: "Central", country: "Singapore", continent: "Asia", lat: 1.3521, lon: 103.8198, biome: "Equatorial Garden Skyline" },
  { id: "kuala-lumpur", name: "Kuala Lumpur", region: "Federal Territory", country: "Malaysia", continent: "Asia", lat: 3.139, lon: 101.6869, biome: "Malay Peninsula Towers" },
  { id: "bali", name: "Ubud / Bali", region: "Bali", country: "Indonesia", continent: "Asia", lat: -8.5069, lon: 115.2625, biome: "Volcanic Rice Terraces" },
  { id: "manila", name: "Manila", region: "Metro Manila", country: "Philippines", continent: "Asia", lat: 14.5995, lon: 120.9842, biome: "Luzon Bay Metropolis" },

  // ── Oceania (12) ─────────────────────────────────────────────────────────────
  { id: "sydney", name: "Sydney", region: "New South Wales", country: "Australia", continent: "Oceania", lat: -33.8688, lon: 151.2093, biome: "Sandstone Harbour Metropolis" },
  { id: "melbourne", name: "Melbourne", region: "Victoria", country: "Australia", continent: "Oceania", lat: -37.8136, lon: 144.9631, biome: "Port Phillip Bay City" },
  { id: "brisbane", name: "Brisbane / Gold Coast", region: "Queensland", country: "Australia", continent: "Oceania", lat: -27.4698, lon: 153.0251, biome: "Subtropical Coral Coast" },
  { id: "cairns", name: "Cairns / Great Barrier Reef", region: "Queensland", country: "Australia", continent: "Oceania", lat: -16.9186, lon: 145.7781, biome: "Tropical Reef Coast" },
  { id: "uluru", name: "Uluru / Red Centre", region: "Northern Territory", country: "Australia", continent: "Oceania", lat: -25.3444, lon: 131.0369, biome: "Outback Sandstone Monolith" },
  { id: "perth", name: "Perth", region: "Western Australia", country: "Australia", continent: "Oceania", lat: -31.9505, lon: 115.8605, biome: "Indian Ocean Swan River" },
  { id: "hobart", name: "Hobart / Tasmania", region: "Tasmania", country: "Australia", continent: "Oceania", lat: -42.8821, lon: 147.3272, biome: "Temperate Southern Island" },
  { id: "auckland", name: "Auckland", region: "North Island", country: "New Zealand", continent: "Oceania", lat: -36.8485, lon: 174.7633, biome: "Volcanic Twin-Harbour City" },
  { id: "wellington", name: "Wellington", region: "North Island", country: "New Zealand", continent: "Oceania", lat: -41.2865, lon: 174.7762, biome: "Cook Strait Hills" },
  { id: "queenstown", name: "Queenstown / Fiordland", region: "South Island", country: "New Zealand", continent: "Oceania", lat: -45.0312, lon: 168.6626, biome: "Southern Alps Glacial Lake" },
  { id: "suva", name: "Nadi / Fiji Islands", region: "Viti Levu", country: "Fiji", continent: "Oceania", lat: -17.7765, lon: 177.4356, biome: "South Pacific Lagoon" },
  { id: "tahiti", name: "Tahiti / Moorea", region: "Society Islands", country: "French Polynesia", continent: "Oceania", lat: -17.5516, lon: -149.5585, biome: "Volcanic Coral Atoll" },
]);

/**
 * 5 rights-cleared outdoor scenes from media/manifest.json (zero identifiable people; 4 strictly
 * depictsPeople=false, 1 architectural alley depictsIdentifiablePerson=false).
 */
export const SCENE_PRESETS = Object.freeze([
  {
    id: "yosemite",
    label: "Yosemite Valley",
    tag: "High Leak · Granite",
    src: "../../media/assets/obj-river.webp",
    fallbackSrc: "../../media/assets/obj-river.jpg",
    assetId: "obj-river",
    truth: { name: "Yosemite Valley, California, USA", lat: 37.7456, lon: -119.5936 },
    clueSummary: "Granite monoliths (El Capitan), Sierra conifers, and Merced River reflection.",
    depictsPeople: false,
    license: "CC-BY-SA-3.0",
    attribution: "King of Hearts — Valley View Yosemite August 2013 002.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Valley_View_Yosemite_August_2013_002.jpg",
  },
  {
    id: "kashmir",
    label: "Kashmir Valley",
    tag: "High Leak · Alpine",
    src: "../../media/assets/mountain-landscape.webp",
    fallbackSrc: "../../media/assets/mountain-landscape.jpg",
    assetId: "mountain-landscape",
    truth: { name: "Pahalgam Valley, Kashmir, India", lat: 34.0161, lon: 75.315 },
    clueSummary: "Western Himalayan snow peaks, steep deodar spruce slopes, and braided glacier river.",
    depictsPeople: false,
    license: "CC-BY-SA-3.0",
    attribution: "KennyOMG — Pahalgam Valley.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3APahalgam_Valley.jpg",
  },
  {
    id: "nyc-night",
    label: "NYC Skyline",
    tag: "Signage + Bridges",
    src: "../../media/assets/night-city.webp",
    fallbackSrc: "../../media/assets/night-city.jpg",
    assetId: "night-city",
    truth: { name: "Long Island City, Queens, New York City, USA", lat: 40.7447, lon: -73.9485 },
    clueSummary: "Gantry Plaza 'LONG ISLAND' pier sign, Queensboro cantilever bridge, and East River towers.",
    depictsPeople: false,
    license: "CC-BY-SA-3.0",
    attribution: "King of Hearts — Long Island City New York May 2015 panorama 3.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3ALong_Island_City_New_York_May_2015_panorama_3.jpg",
  },
  {
    id: "evora-alley",
    label: "Evora Alley",
    tag: "High Leak · Iberia",
    src: "../../media/assets/city-street.webp",
    fallbackSrc: "../../media/assets/city-street.jpg",
    assetId: "city-street",
    truth: { name: "Evora, Alentejo, Portugal", lat: 38.5714, lon: -7.9135 },
    clueSummary: "Alentejo lime-whitewashed facades, ochre doorway trim, granite arches, and basalt cobbles.",
    depictsPeople: false,
    license: "CC-BY-2.0",
    attribution: "Ken & Nyetta — Evora Street Scene - Apr 2011.jpg — via Wikimedia Commons — CC BY 2.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AEvora_Street_Scene_-_Apr_2011.jpg",
  },
  {
    id: "snowy-bike",
    label: "Snowy Bike",
    tag: "Low-Signal Control",
    src: "../../media/assets/bicycle-object.webp",
    fallbackSrc: "../../media/assets/bicycle-object.jpg",
    assetId: "bicycle-object",
    truth: { name: "Port of Mainz, Germany", lat: 50.0012, lon: 8.2763 },
    clueSummary: "Close-up limestone wall and snow with minimal skyline clues — tests false-positive restraint.",
    depictsPeople: false,
    license: "Public-Domain",
    attribution: "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
  },
]);

export function getScenePreset(id) {
  return SCENE_PRESETS.find((p) => p.id === id) || SCENE_PRESETS[0];
}
