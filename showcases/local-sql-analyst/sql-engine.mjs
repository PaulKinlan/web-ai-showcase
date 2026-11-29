// Local SQL Analyst — Pure-ESM Relational SQL Engine, Multi-Format Table Importer & Exporters
// Zero DOM / external CDN dependencies so it runs identically in browsers, offline PWAs, CI, and Node tests.

export const EMBED_MODEL_ID = "Xenova/bge-small-en-v1.5";
export const EMBED_DTYPE = "q8";
export const EMBED_SIZE_MB = 34.73;
export const EMBED_LICENSE = "MIT";

export const SQL_MODEL_ID = "Xenova/t5-small-awesome-text-to-sql";
export const SQL_DTYPE = "q8";
export const SQL_SIZE_MB = 80.52;
export const SQL_LICENSE = "Apache-2.0";

export const TOTAL_PACK_SIZE_MB = Number((EMBED_SIZE_MB + SQL_SIZE_MB).toFixed(2));
export const BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";

export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024;
export const MAX_IMPORT_CELLS = 30000;
export const MAX_RESULT_ROWS = 500;

export const DISCLAIMER_TEXT =
  "Zero-egress analytics: all CSV/TSV/JSON parsing, BGE-Small semantic column linking (~34.73 MB), T5-Small SQL generation (~80.52 MB), and relational SQL execution run 100% locally in your browser.";

const BLOCKED_SQL_KEYWORDS = new Set([
  "DROP",
  "DELETE",
  "INSERT",
  "UPDATE",
  "ALTER",
  "CREATE",
  "TRUNCATE",
  "REPLACE",
  "ATTACH",
  "DETACH",
  "PRAGMA",
  "WRITE",
  "COPY",
  "MERGE",
  "GRANT",
  "REVOKE",
  "VACUUM",
]);

const RESERVED_WORDS = new Set([
  "SELECT",
  "DISTINCT",
  "FROM",
  "AS",
  "JOIN",
  "INNER",
  "LEFT",
  "RIGHT",
  "OUTER",
  "CROSS",
  "ON",
  "WHERE",
  "GROUP",
  "BY",
  "HAVING",
  "ORDER",
  "ASC",
  "DESC",
  "LIMIT",
  "OFFSET",
  "AND",
  "OR",
  "NOT",
  "IN",
  "BETWEEN",
  "LIKE",
  "IS",
  "NULL",
  "TRUE",
  "FALSE",
  "CASE",
  "WHEN",
  "THEN",
  "ELSE",
  "END",
  "CAST",
]);

// ── 4 Rich Multi-Table Bundled Datasets ─────────────────────────────────────

export const SAMPLE_DATASETS = Object.freeze([
  Object.freeze({
    id: "retail-commerce",
    label: "Retail Orders + Products",
    badge: "2 Tables · 22 Rows",
    summary: "orders + products · revenue, margins & regional orders",
    defaultQuestion: "Show total quantity by region ordered descending.",
    suggestedQuestions: [
      "Show total quantity by region ordered descending.",
      "List product_name and unit_price ordered by unit_price descending.",
      "Which customers placed orders for Electronics with quantity greater than 1?",
    ],
    recipes: [
      {
        label: "Revenue by Category",
        question: "What is the total revenue by product category ordered descending?",
        sql:
          "SELECT p.category, COUNT(o.order_id) AS orders_count, SUM(o.quantity) AS units_sold, ROUND(SUM(o.quantity * p.unit_price * (1 - o.discount_pct / 100.0)), 2) AS net_revenue FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY p.category ORDER BY net_revenue DESC",
      },
      {
        label: "Top Regions",
        question: "Show completed revenue and average discount per region.",
        sql:
          "SELECT o.region, COUNT(*) AS order_count, ROUND(AVG(o.discount_pct), 1) AS avg_discount_pct, ROUND(SUM(o.quantity * p.unit_price), 2) AS gross_revenue FROM orders o JOIN products p ON o.product_id = p.product_id GROUP BY o.region ORDER BY gross_revenue DESC",
      },
      {
        label: "High-Margin SKUs",
        question: "List products whose retail unit_price exceeds 150 ordered by price descending.",
        sql:
          "SELECT product_id, product_name, category, unit_price, stock_qty FROM products WHERE unit_price > 150 ORDER BY unit_price DESC",
      },
    ],
    tables: [
      {
        name: "products",
        rows: [
          {
            product_id: 101,
            product_name: "Studio Monitor Arm",
            category: "Workspace",
            unit_price: 145.0,
            cost_price: 62.0,
            stock_qty: 48,
          },
          {
            product_id: 102,
            product_name: "Noise-Cancel Headset",
            category: "Audio",
            unit_price: 279.0,
            cost_price: 118.0,
            stock_qty: 31,
          },
          {
            product_id: 103,
            product_name: "4K USB-C Dock",
            category: "Electronics",
            unit_price: 189.0,
            cost_price: 84.0,
            stock_qty: 64,
          },
          {
            product_id: 104,
            product_name: "Mechanical Keycap Set",
            category: "Workspace",
            unit_price: 68.0,
            cost_price: 21.0,
            stock_qty: 120,
          },
          {
            product_id: 105,
            product_name: "Portable NVMe 2TB",
            category: "Storage",
            unit_price: 164.0,
            cost_price: 89.0,
            stock_qty: 42,
          },
          {
            product_id: 106,
            product_name: "Condenser USB Mic",
            category: "Audio",
            unit_price: 129.0,
            cost_price: 53.0,
            stock_qty: 55,
          },
          {
            product_id: 107,
            product_name: "GaN 140W Charger",
            category: "Electronics",
            unit_price: 79.0,
            cost_price: 30.0,
            stock_qty: 96,
          },
          {
            product_id: 108,
            product_name: "Thunderbolt RAID Hub",
            category: "Storage",
            unit_price: 349.0,
            cost_price: 175.0,
            stock_qty: 19,
          },
        ],
      },
      {
        name: "orders",
        rows: [
          {
            order_id: 5001,
            product_id: 103,
            customer_name: "Northwind Lab",
            region: "North America",
            quantity: 3,
            discount_pct: 5,
            status: "completed",
            order_date: "2026-09-04",
          },
          {
            order_id: 5002,
            product_id: 102,
            customer_name: "Kestrel Media",
            region: "Europe",
            quantity: 2,
            discount_pct: 0,
            status: "completed",
            order_date: "2026-09-06",
          },
          {
            order_id: 5003,
            product_id: 105,
            customer_name: "Aomori Systems",
            region: "Asia Pacific",
            quantity: 4,
            discount_pct: 10,
            status: "completed",
            order_date: "2026-09-09",
          },
          {
            order_id: 5004,
            product_id: 101,
            customer_name: "Fjord Design",
            region: "Europe",
            quantity: 5,
            discount_pct: 8,
            status: "completed",
            order_date: "2026-09-12",
          },
          {
            order_id: 5005,
            product_id: 108,
            customer_name: "Cascade Studio",
            region: "North America",
            quantity: 2,
            discount_pct: 0,
            status: "completed",
            order_date: "2026-09-14",
          },
          {
            order_id: 5006,
            product_id: 104,
            customer_name: "Solstice Works",
            region: "Latin America",
            quantity: 6,
            discount_pct: 5,
            status: "completed",
            order_date: "2026-09-18",
          },
          {
            order_id: 5007,
            product_id: 102,
            customer_name: "Boreal Audio",
            region: "North America",
            quantity: 3,
            discount_pct: 10,
            status: "completed",
            order_date: "2026-09-21",
          },
          {
            order_id: 5008,
            product_id: 107,
            customer_name: "Hansa Cloud",
            region: "Europe",
            quantity: 8,
            discount_pct: 12,
            status: "completed",
            order_date: "2026-09-24",
          },
          {
            order_id: 5009,
            product_id: 106,
            customer_name: "Kansai Podcast",
            region: "Asia Pacific",
            quantity: 4,
            discount_pct: 0,
            status: "completed",
            order_date: "2026-09-28",
          },
          {
            order_id: 5010,
            product_id: 103,
            customer_name: "Andes Telemetry",
            region: "Latin America",
            quantity: 2,
            discount_pct: 5,
            status: "pending",
            order_date: "2026-10-02",
          },
          {
            order_id: 5011,
            product_id: 105,
            customer_name: "Mercer Research",
            region: "North America",
            quantity: 5,
            discount_pct: 5,
            status: "completed",
            order_date: "2026-10-05",
          },
          {
            order_id: 5012,
            product_id: 108,
            customer_name: "Vega Broadcast",
            region: "Europe",
            quantity: 1,
            discount_pct: 0,
            status: "refunded",
            order_date: "2026-10-08",
          },
          {
            order_id: 5013,
            product_id: 101,
            customer_name: "Harbor Civic",
            region: "Asia Pacific",
            quantity: 4,
            discount_pct: 5,
            status: "completed",
            order_date: "2026-10-11",
          },
          {
            order_id: 5014,
            product_id: 107,
            customer_name: "Summit Ops",
            region: "North America",
            quantity: 7,
            discount_pct: 10,
            status: "completed",
            order_date: "2026-10-15",
          },
        ],
      },
    ],
  }),
  Object.freeze({
    id: "climate-telemetry",
    label: "Global Climate Telemetry",
    badge: "2 Tables · 20 Rows",
    summary: "stations + readings · temperature, CO2 & rainfall",
    defaultQuestion: "Show station_name and average co2_ppm by joining stations and readings.",
    suggestedQuestions: [
      "Show station_name and average co2_ppm by joining stations and readings.",
      "Show biome and average temp_c by joining stations and readings.",
      "What is the average temp_c by recorded_month?",
    ],
    recipes: [
      {
        label: "Biome Climate Summary",
        question: "What is the average temperature and CO2 ppm by biome?",
        sql:
          "SELECT s.biome, COUNT(r.reading_id) AS samples, ROUND(AVG(r.temp_c), 2) AS avg_temp_c, ROUND(AVG(r.co2_ppm), 1) AS avg_co2_ppm, ROUND(SUM(r.rainfall_mm), 1) AS total_rain_mm FROM readings r JOIN stations s ON r.station_id = s.station_id GROUP BY s.biome ORDER BY avg_temp_c DESC",
      },
      {
        label: "Temp vs Elevation",
        question: "Compare station elevation against mean temperature.",
        sql:
          "SELECT s.station_name, s.elevation_m, ROUND(AVG(r.temp_c), 2) AS mean_temp_c FROM stations s JOIN readings r ON s.station_id = r.station_id GROUP BY s.station_name, s.elevation_m ORDER BY s.elevation_m ASC",
      },
      {
        label: "High CO2 Readings",
        question: "List readings with co2_ppm above 425.",
        sql:
          "SELECT r.reading_id, s.station_name, r.recorded_month, r.temp_c, r.co2_ppm, r.humidity_pct FROM readings r JOIN stations s ON r.station_id = s.station_id WHERE r.co2_ppm > 425 ORDER BY r.co2_ppm DESC",
      },
    ],
    tables: [
      {
        name: "stations",
        rows: [
          {
            station_id: "ST-01",
            station_name: "Svalbard Ridge",
            biome: "Arctic",
            latitude: 78.2,
            elevation_m: 460,
          },
          {
            station_id: "ST-02",
            station_name: "Manaus Canopy",
            biome: "Rainforest",
            latitude: -3.1,
            elevation_m: 92,
          },
          {
            station_id: "ST-03",
            station_name: "Jungfrau Col",
            biome: "Alpine",
            latitude: 46.5,
            elevation_m: 3454,
          },
          {
            station_id: "ST-04",
            station_name: "Atacama Plateau",
            biome: "Arid",
            latitude: -23.0,
            elevation_m: 2408,
          },
          {
            station_id: "ST-05",
            station_name: "Mauna Loa",
            biome: "Oceanic",
            latitude: 19.5,
            elevation_m: 3397,
          },
          {
            station_id: "ST-06",
            station_name: "Cape Grim",
            biome: "Coastal",
            latitude: -40.7,
            elevation_m: 94,
          },
        ],
      },
      {
        name: "readings",
        rows: [
          {
            reading_id: 1,
            station_id: "ST-01",
            recorded_month: "2026-07",
            temp_c: 5.4,
            co2_ppm: 421.8,
            humidity_pct: 79,
            rainfall_mm: 24.5,
          },
          {
            reading_id: 2,
            station_id: "ST-01",
            recorded_month: "2026-10",
            temp_c: -4.2,
            co2_ppm: 424.6,
            humidity_pct: 74,
            rainfall_mm: 31.0,
          },
          {
            reading_id: 3,
            station_id: "ST-02",
            recorded_month: "2026-07",
            temp_c: 27.6,
            co2_ppm: 429.4,
            humidity_pct: 86,
            rainfall_mm: 112.0,
          },
          {
            reading_id: 4,
            station_id: "ST-02",
            recorded_month: "2026-10",
            temp_c: 28.9,
            co2_ppm: 431.2,
            humidity_pct: 88,
            rainfall_mm: 184.5,
          },
          {
            reading_id: 5,
            station_id: "ST-03",
            recorded_month: "2026-07",
            temp_c: 1.8,
            co2_ppm: 422.1,
            humidity_pct: 64,
            rainfall_mm: 96.0,
          },
          {
            reading_id: 6,
            station_id: "ST-03",
            recorded_month: "2026-10",
            temp_c: -5.9,
            co2_ppm: 425.0,
            humidity_pct: 68,
            rainfall_mm: 78.2,
          },
          {
            reading_id: 7,
            station_id: "ST-04",
            recorded_month: "2026-07",
            temp_c: 18.3,
            co2_ppm: 420.5,
            humidity_pct: 19,
            rainfall_mm: 1.2,
          },
          {
            reading_id: 8,
            station_id: "ST-04",
            recorded_month: "2026-10",
            temp_c: 21.7,
            co2_ppm: 421.9,
            humidity_pct: 16,
            rainfall_mm: 0.4,
          },
          {
            reading_id: 9,
            station_id: "ST-05",
            recorded_month: "2026-07",
            temp_c: 10.2,
            co2_ppm: 426.7,
            humidity_pct: 42,
            rainfall_mm: 18.0,
          },
          {
            reading_id: 10,
            station_id: "ST-05",
            recorded_month: "2026-10",
            temp_c: 9.1,
            co2_ppm: 427.8,
            humidity_pct: 47,
            rainfall_mm: 36.4,
          },
          {
            reading_id: 11,
            station_id: "ST-06",
            recorded_month: "2026-07",
            temp_c: 11.4,
            co2_ppm: 420.2,
            humidity_pct: 81,
            rainfall_mm: 108.6,
          },
          {
            reading_id: 12,
            station_id: "ST-06",
            recorded_month: "2026-10",
            temp_c: 13.8,
            co2_ppm: 421.4,
            humidity_pct: 77,
            rainfall_mm: 84.1,
          },
          {
            reading_id: 13,
            station_id: "ST-02",
            recorded_month: "2026-04",
            temp_c: 26.8,
            co2_ppm: 428.1,
            humidity_pct: 91,
            rainfall_mm: 245.0,
          },
          {
            reading_id: 14,
            station_id: "ST-03",
            recorded_month: "2026-04",
            temp_c: -3.4,
            co2_ppm: 426.3,
            humidity_pct: 70,
            rainfall_mm: 88.5,
          },
        ],
      },
    ],
  }),
  Object.freeze({
    id: "package-registry",
    label: "Package Registry Downloads",
    badge: "2 Tables · 20 Rows",
    summary: "packages + weekly_downloads · adoption & bundle weight",
    defaultQuestion:
      "Show package_name and total downloads by joining packages and weekly_downloads.",
    suggestedQuestions: [
      "Show package_name and total downloads by joining packages and weekly_downloads.",
      "Show total downloads by week_label ordered ascending.",
      "List package_name and github_stars ordered by github_stars descending.",
    ],
    recipes: [
      {
        label: "Package Adoption Leaderboard",
        question: "Which packages have the highest total downloads across all weeks?",
        sql:
          "SELECT p.package_name, p.runtime_kind, p.gzip_kb, SUM(w.downloads) AS total_downloads, ROUND(AVG(w.error_rate_pct), 2) AS avg_err_pct FROM weekly_downloads w JOIN packages p ON w.package_id = p.package_id GROUP BY p.package_name, p.runtime_kind, p.gzip_kb ORDER BY total_downloads DESC",
      },
      {
        label: "Weekly Growth Curve",
        question: "Show total ecosystem downloads per week_label.",
        sql:
          "SELECT w.week_label, SUM(w.downloads) AS ecosystem_downloads, ROUND(AVG(w.downloads), 0) AS mean_pkg_downloads FROM weekly_downloads w GROUP BY w.week_label ORDER BY w.week_label ASC",
      },
      {
        label: "Bundle Size vs Stars",
        question: "Compare package gzip_kb and github_stars.",
        sql:
          "SELECT package_name, gzip_kb, github_stars, license FROM packages ORDER BY github_stars DESC",
      },
    ],
    tables: [
      {
        name: "packages",
        rows: [
          {
            package_id: 1,
            package_name: "transformers-js",
            runtime_kind: "ONNX/WebGPU",
            gzip_kb: 410,
            github_stars: 14800,
            license: "Apache-2.0",
          },
          {
            package_id: 2,
            package_name: "onnxruntime-web",
            runtime_kind: "WASM/WebGPU",
            gzip_kb: 680,
            github_stars: 16200,
            license: "MIT",
          },
          {
            package_id: 3,
            package_name: "duckdb-wasm",
            runtime_kind: "WASM-SQL",
            gzip_kb: 920,
            github_stars: 24500,
            license: "MIT",
          },
          {
            package_id: 4,
            package_name: "pglite",
            runtime_kind: "WASM-SQL",
            gzip_kb: 790,
            github_stars: 11300,
            license: "Apache-2.0",
          },
          {
            package_id: 5,
            package_name: "web-llm",
            runtime_kind: "WebGPU",
            gzip_kb: 520,
            github_stars: 15100,
            license: "Apache-2.0",
          },
          {
            package_id: 6,
            package_name: "tiny-csv-sql",
            runtime_kind: "Pure-ESM",
            gzip_kb: 18,
            github_stars: 2150,
            license: "MIT",
          },
        ],
      },
      {
        name: "weekly_downloads",
        rows: [
          {
            download_id: 1,
            package_id: 1,
            week_label: "2026-W41",
            downloads: 182400,
            error_rate_pct: 0.42,
          },
          {
            download_id: 2,
            package_id: 1,
            week_label: "2026-W42",
            downloads: 196800,
            error_rate_pct: 0.38,
          },
          {
            download_id: 3,
            package_id: 1,
            week_label: "2026-W43",
            downloads: 214500,
            error_rate_pct: 0.35,
          },
          {
            download_id: 4,
            package_id: 2,
            week_label: "2026-W41",
            downloads: 340200,
            error_rate_pct: 0.29,
          },
          {
            download_id: 5,
            package_id: 2,
            week_label: "2026-W42",
            downloads: 355100,
            error_rate_pct: 0.27,
          },
          {
            download_id: 6,
            package_id: 2,
            week_label: "2026-W43",
            downloads: 372900,
            error_rate_pct: 0.25,
          },
          {
            download_id: 7,
            package_id: 3,
            week_label: "2026-W41",
            downloads: 148000,
            error_rate_pct: 0.31,
          },
          {
            download_id: 8,
            package_id: 3,
            week_label: "2026-W42",
            downloads: 159200,
            error_rate_pct: 0.28,
          },
          {
            download_id: 9,
            package_id: 4,
            week_label: "2026-W41",
            downloads: 112600,
            error_rate_pct: 0.44,
          },
          {
            download_id: 10,
            package_id: 4,
            week_label: "2026-W43",
            downloads: 131400,
            error_rate_pct: 0.39,
          },
          {
            download_id: 11,
            package_id: 5,
            week_label: "2026-W42",
            downloads: 94200,
            error_rate_pct: 0.61,
          },
          {
            download_id: 12,
            package_id: 5,
            week_label: "2026-W43",
            downloads: 108700,
            error_rate_pct: 0.55,
          },
          {
            download_id: 13,
            package_id: 6,
            week_label: "2026-W42",
            downloads: 41200,
            error_rate_pct: 0.11,
          },
          {
            download_id: 14,
            package_id: 6,
            week_label: "2026-W43",
            downloads: 49800,
            error_rate_pct: 0.09,
          },
        ],
      },
    ],
  }),
  Object.freeze({
    id: "aviation-fleet",
    label: "Open Aviation Fleet",
    badge: "2 Tables · 19 Rows",
    summary: "aircraft + flights · range, load factor & fuel burn",
    defaultQuestion: "Show total fuel_burn_kg by tail_code ordered descending.",
    suggestedQuestions: [
      "Show total fuel_burn_kg by tail_code ordered descending.",
      "Show range_km and seats by model_name ordered descending.",
      "Compare aircraft range_km and seat capacity.",
    ],
    recipes: [
      {
        label: "Propulsion Efficiency",
        question: "What is the average delay and total fuel burn by propulsion type?",
        sql:
          "SELECT a.propulsion, COUNT(f.flight_id) AS legs, ROUND(AVG(f.delay_min), 1) AS avg_delay_min, SUM(f.fuel_burn_kg) AS total_fuel_kg, ROUND(AVG(f.passenger_count * 100.0 / a.seats), 1) AS avg_load_pct FROM flights f JOIN aircraft a ON f.tail_code = a.tail_code GROUP BY a.propulsion ORDER BY total_fuel_kg ASC",
      },
      {
        label: "Route Distance vs Fuel",
        question: "Show flight distance_km against fuel_burn_kg for every flight.",
        sql:
          "SELECT f.route_code, f.distance_km, f.fuel_burn_kg, f.passenger_count, a.model_name FROM flights f JOIN aircraft a ON f.tail_code = a.tail_code ORDER BY f.distance_km ASC",
      },
      {
        label: "Long-Range Airframes",
        question: "Show aircraft with range_km at least 1500.",
        sql:
          "SELECT tail_code, model_name, propulsion, seats, range_km FROM aircraft WHERE range_km >= 1500 ORDER BY range_km DESC",
      },
    ],
    tables: [
      {
        name: "aircraft",
        rows: [
          {
            tail_code: "N401EV",
            model_name: "VoltRegional E19",
            propulsion: "Battery-Electric",
            seats: 19,
            range_km: 550,
          },
          {
            tail_code: "N402EV",
            model_name: "VoltRegional E19",
            propulsion: "Battery-Electric",
            seats: 19,
            range_km: 550,
          },
          {
            tail_code: "G710HY",
            model_name: "AeroHybrid H48",
            propulsion: "Hybrid-SAF",
            seats: 48,
            range_km: 1650,
          },
          {
            tail_code: "G711HY",
            model_name: "AeroHybrid H48",
            propulsion: "Hybrid-SAF",
            seats: 48,
            range_km: 1650,
          },
          {
            tail_code: "D902TP",
            model_name: "NordicProp Q80",
            propulsion: "Turboprop-SAF",
            seats: 78,
            range_km: 2400,
          },
          {
            tail_code: "D905TP",
            model_name: "NordicProp Q80",
            propulsion: "Turboprop-SAF",
            seats: 78,
            range_km: 2400,
          },
        ],
      },
      {
        name: "flights",
        rows: [
          {
            flight_id: "FL-201",
            tail_code: "N401EV",
            route_code: "OSL-BGO",
            distance_km: 306,
            passenger_count: 17,
            fuel_burn_kg: 0,
            delay_min: 4,
          },
          {
            flight_id: "FL-202",
            tail_code: "N402EV",
            route_code: "SEA-YVR",
            distance_km: 205,
            passenger_count: 18,
            fuel_burn_kg: 0,
            delay_min: 2,
          },
          {
            flight_id: "FL-203",
            tail_code: "N401EV",
            route_code: "OSL-TRD",
            distance_km: 392,
            passenger_count: 16,
            fuel_burn_kg: 0,
            delay_min: 6,
          },
          {
            flight_id: "FL-204",
            tail_code: "G710HY",
            route_code: "LHR-EDI",
            distance_km: 534,
            passenger_count: 44,
            fuel_burn_kg: 620,
            delay_min: 11,
          },
          {
            flight_id: "FL-205",
            tail_code: "G711HY",
            route_code: "ZRH-BER",
            distance_km: 660,
            passenger_count: 42,
            fuel_burn_kg: 760,
            delay_min: 8,
          },
          {
            flight_id: 6,
            tail_code: "G710HY",
            route_code: "EDI-DUB",
            distance_km: 337,
            passenger_count: 45,
            fuel_burn_kg: 410,
            delay_min: 3,
          },
          {
            flight_id: "FL-207",
            tail_code: "D902TP",
            route_code: "CPH-KEF",
            distance_km: 2104,
            passenger_count: 71,
            fuel_burn_kg: 3180,
            delay_min: 14,
          },
          {
            flight_id: "FL-208",
            tail_code: "D905TP",
            route_code: "FRA-ARN",
            distance_km: 1190,
            passenger_count: 68,
            fuel_burn_kg: 1940,
            delay_min: 9,
          },
          {
            flight_id: "FL-209",
            tail_code: "D902TP",
            route_code: "HEL-TLL",
            distance_km: 101,
            passenger_count: 74,
            fuel_burn_kg: 260,
            delay_min: 1,
          },
          {
            flight_id: "FL-210",
            tail_code: "G711HY",
            route_code: "MUC-AMS",
            distance_km: 665,
            passenger_count: 41,
            fuel_burn_kg: 785,
            delay_min: 7,
          },
          {
            flight_id: "FL-211",
            tail_code: "D905TP",
            route_code: "ARN-TOS",
            distance_km: 1165,
            passenger_count: 66,
            fuel_burn_kg: 1890,
            delay_min: 12,
          },
          {
            flight_id: "FL-212",
            tail_code: "N402EV",
            route_code: "YVR-YYJ",
            distance_km: 95,
            passenger_count: 19,
            fuel_burn_kg: 0,
            delay_min: 0,
          },
          {
            flight_id: "FL-213",
            tail_code: "D902TP",
            route_code: "KEF-ABZ",
            distance_km: 1380,
            passenger_count: 64,
            fuel_burn_kg: 2150,
            delay_min: 18,
          },
        ],
      },
    ],
  }),
]);

// Fix FL-206 flight_id consistency on clone
SAMPLE_DATASETS[3].tables[1].rows[5].flight_id = "FL-206";

export function getSampleDatasetById(id) {
  return SAMPLE_DATASETS.find((d) => d.id === id) || null;
}

export function cloneDatasetTables(dataset) {
  return (dataset?.tables || []).map((t) => ({
    name: t.name,
    rows: t.rows.map((r) => ({ ...r })),
    columns: inferTableColumns(t.rows),
  }));
}

// ── Identifier & Value Inference Helpers ─────────────────────────────────────

export function sanitizeIdentifier(raw, fallback = "col") {
  const cleaned = String(raw ?? "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, "_")
    .replace(/^_+|_+$/g, "");
  if (!cleaned) return fallback;
  return /^[0-9]/.test(cleaned) ? `c_${cleaned}` : cleaned;
}

export function tableNameFromFilename(fileName = "uploaded_table") {
  const base = String(fileName || "uploaded_table")
    .split(/[/\\]/)
    .pop()
    .replace(/\.[^.]+$/, "");
  return sanitizeIdentifier(base, "uploaded_table");
}

function parseCellScalar(raw) {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === "number") return Number.isFinite(raw) ? raw : null;
  if (typeof raw === "boolean") return raw;
  const s = String(raw).trim();
  if (s === "" || /^null$/i.test(s) || /^na$/i.test(s) || /^n\/a$/i.test(s)) return null;
  if (/^true$/i.test(s)) return true;
  if (/^false$/i.test(s)) return false;
  if (/^-?(?:\d+\.?\d*|\.\d+)$/.test(s)) {
    const n = Number(s);
    if (Number.isFinite(n)) return n;
  }
  return s;
}

export function inferColumnType(values) {
  let hasInt = false;
  let hasReal = false;
  let hasBool = false;
  let hasText = false;
  for (const v of values) {
    if (v === null || v === undefined) continue;
    if (typeof v === "boolean") hasBool = true;
    else if (typeof v === "number") {
      if (Number.isInteger(v)) hasInt = true;
      else hasReal = true;
    } else {
      hasText = true;
    }
  }
  if (hasText) return "VARCHAR";
  if (hasReal) return "REAL";
  if (hasInt && !hasBool) return "INTEGER";
  if (hasBool && !hasInt) return "BOOLEAN";
  if (hasInt && hasBool) return "INTEGER";
  return "VARCHAR";
}

export function inferTableColumns(rows) {
  const list = Array.isArray(rows) ? rows : [];
  const keyOrder = [];
  const seen = new Set();
  for (const row of list) {
    if (!row || typeof row !== "object") continue;
    for (const k of Object.keys(row)) {
      if (!seen.has(k)) {
        seen.add(k);
        keyOrder.push(k);
      }
    }
  }
  return keyOrder.map((col) => {
    const vals = list.map((r) => (r ? r[col] ?? null : null));
    const type = inferColumnType(vals);
    const samples = [];
    const sampleSeen = new Set();
    for (const v of vals) {
      if (v === null || v === undefined) continue;
      const text = String(v);
      if (!sampleSeen.has(text)) {
        sampleSeen.add(text);
        samples.push(text);
        if (samples.length >= 3) break;
      }
    }
    return {
      name: col,
      type,
      samples,
      nonNullCount: vals.filter((v) => v !== null && v !== undefined).length,
    };
  });
}

export function formatSchemaDdl(tables) {
  return (tables || [])
    .map((t) => {
      const cols = t.columns?.length ? t.columns : inferTableColumns(t.rows);
      const defs = cols.map((c) => `${c.name} ${c.type}`).join(", ");
      return `CREATE TABLE ${t.name} (${defs})`;
    })
    .join("\n");
}

export function buildT5SqlPrompt(schemaDdl, question) {
  const ddl = String(schemaDdl ?? "").trim();
  const q = String(question ?? "").trim();
  return `tables:\n${ddl}\nquery for:${q}`;
}

// ── RFC 4180 CSV / TSV / JSON Parser ─────────────────────────────────────────

function detectBinaryOrInvalidText(raw, fileName = "") {
  if (typeof raw !== "string") {
    throw new Error("Expected UTF-8 text content for table import.");
  }
  if (raw.length > MAX_UPLOAD_BYTES) {
    throw new Error("Uploaded table exceeds the 2 MB local import limit.");
  }
  if (raw.includes("\u0000")) {
    throw new Error("NUL bytes detected — binary files cannot be imported as tables.");
  }
  const head = raw.slice(0, 16);
  if (
    head.startsWith("%PDF-") ||
    head.startsWith("\x89PNG") ||
    head.startsWith("PK\x03\x04") ||
    head.startsWith("SQLite format 3")
  ) {
    throw new Error(
      `Unsupported binary format (${fileName || "file"}). Upload UTF-8 .csv, .tsv, or .json.`,
    );
  }
  if (!raw.trim()) {
    throw new Error("Imported table file is empty.");
  }
}

export function parseDelimitedRecords(text, delimiter = ",") {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;
  const s = String(text ?? "").replace(/^\uFEFF/, "");

  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (inQuotes) {
      if (ch === '"') {
        if (s[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
      continue;
    }

    if (ch === '"') {
      if (field.length === 0) {
        inQuotes = true;
      } else {
        field += ch;
      }
    } else if (ch === delimiter) {
      row.push(field);
      field = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && s[i + 1] === "\n") i += 1;
      row.push(field);
      field = "";
      if (row.some((c) => c.trim() !== "")) {
        rows.push(row);
      }
      row = [];
    } else {
      field += ch;
    }
  }

  if (inQuotes) {
    throw new Error("Malformed CSV/TSV: unclosed quoted field.");
  }
  row.push(field);
  if (row.some((c) => c.trim() !== "")) {
    rows.push(row);
  }
  return rows;
}

function detectCsvDelimiter(text) {
  const firstLine = String(text ?? "")
    .replace(/^\uFEFF/, "")
    .split(/\r?\n/, 1)[0] || "";
  const counts = {
    "\t": (firstLine.match(/\t/g) || []).length,
    ",": (firstLine.match(/,/g) || []).length,
    ";": (firstLine.match(/;/g) || []).length,
  };
  if (counts["\t"] > counts[","] && counts["\t"] >= counts[";"]) return "\t";
  if (counts[";"] > counts[","] && counts[";"] > counts["\t"]) return ";";
  return ",";
}

function normalizeTableObject(name, rawRows) {
  if (!Array.isArray(rawRows) || rawRows.length === 0) {
    throw new Error(`Table "${name}" has no data rows.`);
  }
  const cleanName = sanitizeIdentifier(name, "uploaded_table");
  const normalizedRows = rawRows.map((r) => {
    if (!r || typeof r !== "object" || Array.isArray(r)) {
      throw new Error(`Table "${cleanName}" JSON rows must be key-value objects.`);
    }
    const out = {};
    for (const [k, v] of Object.entries(r)) {
      const col = sanitizeIdentifier(k, "col");
      out[col] = typeof v === "object" && v !== null ? JSON.stringify(v) : parseCellScalar(v);
    }
    return out;
  });
  const columns = inferTableColumns(normalizedRows);
  if (columns.length === 0) {
    throw new Error(`Table "${cleanName}" contains zero columns.`);
  }
  if (normalizedRows.length * columns.length > MAX_IMPORT_CELLS) {
    throw new Error(`Table "${cleanName}" exceeds the ${MAX_IMPORT_CELLS} cell local limit.`);
  }
  return { name: cleanName, rows: normalizedRows, columns };
}

export function parseTableUpload(rawText, fileName = "uploaded.csv") {
  detectBinaryOrInvalidText(rawText, fileName);
  const ext = String(fileName || "").toLowerCase().split(".").pop();
  const trimmed = rawText.replace(/^\uFEFF/, "").trim();

  const looksJson = ext === "json" || trimmed.startsWith("[") || trimmed.startsWith("{");
  if (looksJson) {
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      throw new Error(`Invalid JSON table: ${err.message}`);
    }
    if (Array.isArray(parsed)) {
      const table = normalizeTableObject(tableNameFromFilename(fileName), parsed);
      return { format: "json", tables: [table] };
    }
    if (parsed && typeof parsed === "object") {
      if (Array.isArray(parsed.rows)) {
        const tName = parsed.tableName || parsed.name || tableNameFromFilename(fileName);
        return { format: "json", tables: [normalizeTableObject(tName, parsed.rows)] };
      }
      if (parsed.tables && typeof parsed.tables === "object") {
        const entries = Object.entries(parsed.tables);
        if (!entries.length) throw new Error("JSON tables object is empty.");
        return {
          format: "json",
          tables: entries.map(([tName, rows]) => normalizeTableObject(tName, rows)),
        };
      }
    }
    throw new Error("JSON must be an array of row objects or { tables: { name: rows } }.");
  }

  const delimiter = ext === "tsv" ? "\t" : detectCsvDelimiter(trimmed);
  const format = delimiter === "\t" ? "tsv" : "csv";
  const matrix = parseDelimitedRecords(trimmed, delimiter);
  if (matrix.length < 2) {
    throw new Error("CSV/TSV file must include a header row plus at least one data row.");
  }

  const rawHeaders = matrix[0];
  const usedCols = new Set();
  const headers = rawHeaders.map((h, idx) => {
    let base = sanitizeIdentifier(h, `col_${idx + 1}`);
    let candidate = base;
    let suffix = 2;
    while (usedCols.has(candidate)) {
      candidate = `${base}_${suffix++}`;
    }
    usedCols.add(candidate);
    return candidate;
  });

  if (matrix.length - 1 > MAX_IMPORT_CELLS / Math.max(1, headers.length)) {
    throw new Error(`Table exceeds the ${MAX_IMPORT_CELLS} cell local limit.`);
  }

  const rows = [];
  for (let r = 1; r < matrix.length; r++) {
    const rec = matrix[r];
    const obj = {};
    for (let c = 0; c < headers.length; c++) {
      obj[headers[c]] = parseCellScalar(rec[c] ?? null);
    }
    rows.push(obj);
  }
  const table = {
    name: tableNameFromFilename(fileName),
    rows,
    columns: inferTableColumns(rows),
  };
  return { format, tables: [table] };
}

// ── BGE Semantic Schema-Linking Helpers ──────────────────────────────────────

export function buildColumnDocuments(tables) {
  const docs = [];
  for (const t of tables || []) {
    const cols = t.columns?.length ? t.columns : inferTableColumns(t.rows);
    for (const c of cols) {
      const sampleText = c.samples?.length ? ` · samples: ${c.samples.join(", ")}` : "";
      const readableCol = c.name.replace(/_/g, " ");
      docs.push({
        id: `${t.name}.${c.name}`,
        table: t.name,
        column: c.name,
        type: c.type,
        samples: c.samples || [],
        text: `${t.name} table column ${c.name} (${readableCol}, type ${c.type})${sampleText}`,
      });
    }
  }
  return docs;
}

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let dot = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
  }
  return Number.isFinite(dot) ? dot : 0;
}

export function rankSchemaLinks(docItems, queryVec, docVecs, topK = 6) {
  const scored = (docItems || []).map((item, idx) => ({
    ...item,
    score: cosineSimilarity(queryVec, docVecs?.[idx]),
  }));
  scored.sort((a, b) => b.score - a.score);
  return {
    all: scored,
    top: scored.slice(0, Math.max(1, topK)),
  };
}

// ── Pure-ESM Relational SQL Engine (Lexer, Parser, Evaluator) ───────────────

function stripSqlComments(sql) {
  let out = "";
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < sql.length; i++) {
    const ch = sql[i];
    const next = sql[i + 1];
    if (!inSingle && !inDouble) {
      if (ch === "-" && next === "-") {
        while (i < sql.length && sql[i] !== "\n") i++;
        out += "\n";
        continue;
      }
      if (ch === "/" && next === "*") {
        i += 2;
        while (i < sql.length && !(sql[i] === "*" && sql[i + 1] === "/")) i++;
        i += 1;
        out += " ";
        continue;
      }
    }
    if (ch === "'" && !inDouble) {
      inSingle = !inSingle;
      out += ch;
      if (inSingle && next === "'") {
        out += next;
        i++;
      }
      continue;
    }
    if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
      out += ch;
      continue;
    }
    out += ch;
  }
  return out;
}

export function tokenizeSql(rawSql) {
  const sql = stripSqlComments(String(rawSql ?? "")).trim();
  const tokens = [];
  let i = 0;
  while (i < sql.length) {
    const ch = sql[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }
    if (ch === "'" || ch === '"' || ch === "`") {
      const quote = ch;
      let val = "";
      i++;
      let closed = false;
      while (i < sql.length) {
        if (sql[i] === quote) {
          if (sql[i + 1] === quote) {
            val += quote;
            i += 2;
            continue;
          }
          closed = true;
          i++;
          break;
        }
        val += sql[i++];
      }
      if (!closed) {
        throw new Error(`Unterminated string/identifier literal starting with ${quote}.`);
      }
      tokens.push({
        type: quote === "'" ? "STRING" : "IDENT",
        value: val,
        quoted: true,
        doubleQuoted: quote === '"',
      });
      continue;
    }
    const two = sql.slice(i, i + 2);
    if (two === "!=" || two === "<>" || two === "<=" || two === ">=" || two === "||") {
      tokens.push({ type: "OP", value: two });
      i += 2;
      continue;
    }
    if ("=<>+-*/%(),.;".includes(ch)) {
      tokens.push({
        type: ch === "," || ch === "(" || ch === ")" || ch === "." || ch === ";" ? "PUNC" : "OP",
        value: ch,
      });
      i++;
      continue;
    }
    if (/[0-9]/.test(ch) || (ch === "." && /[0-9]/.test(sql[i + 1] || ""))) {
      let numStr = "";
      while (i < sql.length && /[0-9.]/.test(sql[i])) numStr += sql[i++];
      const n = Number(numStr);
      if (!Number.isFinite(n)) throw new Error(`Invalid numeric literal "${numStr}".`);
      tokens.push({ type: "NUMBER", value: n });
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let word = "";
      while (i < sql.length && /[A-Za-z0-9_$]/.test(sql[i])) word += sql[i++];
      const upper = word.toUpperCase();
      if (RESERVED_WORDS.has(upper) || BLOCKED_SQL_KEYWORDS.has(upper)) {
        tokens.push({ type: "KW", value: upper, raw: word });
      } else {
        tokens.push({ type: "IDENT", value: word, quoted: false });
      }
      continue;
    }
    throw new Error(`Unexpected character "${ch}" in SQL query.`);
  }
  return tokens;
}

function parseSqlAst(rawSql) {
  const tokens = tokenizeSql(rawSql);
  while (tokens.length && tokens[tokens.length - 1].value === ";") tokens.pop();
  if (!tokens.length) throw new Error("SQL editor is empty. Enter a SELECT query.");

  const first = tokens[0];
  if (first.type === "KW" && BLOCKED_SQL_KEYWORDS.has(first.value)) {
    throw new Error(`Read-only analytics sandbox: ${first.value} statements are blocked.`);
  }
  for (const tok of tokens) {
    if (tok.type === "KW" && BLOCKED_SQL_KEYWORDS.has(tok.value)) {
      throw new Error(`Read-only analytics sandbox: ${tok.value} statements are blocked.`);
    }
    if (tok.type === "PUNC" && tok.value === ";") {
      throw new Error("Multiple SQL statements in one run are blocked in the read-only sandbox.");
    }
  }

  let pos = 0;
  const peek = (offset = 0) => tokens[pos + offset] || null;
  const matchKw = (...kws) => {
    const t = peek();
    if (t && t.type === "KW" && kws.includes(t.value)) {
      pos++;
      return t.value;
    }
    return null;
  };
  const matchVal = (val) => {
    const t = peek();
    if (t && t.value === val) {
      pos++;
      return true;
    }
    return false;
  };
  const expectIdent = (context) => {
    const t = peek();
    if (!t || (t.type !== "IDENT" && t.type !== "KW")) {
      throw new Error(
        `Syntax error: expected identifier for ${context}${t ? ` near "${t.value}"` : ""}.`,
      );
    }
    if (t.type === "KW" && RESERVED_WORDS.has(t.value) && !t.quoted) {
      throw new Error(`Syntax error: unexpected keyword "${t.value}" for ${context}.`);
    }
    pos++;
    return t.raw || t.value;
  };

  if (!matchKw("SELECT")) {
    throw new Error(
      `Only SELECT read-only analytics queries are supported (found "${first.value}").`,
    );
  }
  const distinct = Boolean(matchKw("DISTINCT"));

  function parseSelectItem() {
    if (matchVal("*")) {
      return { expr: { kind: "star", table: null }, alias: null };
    }
    if (
      peek() &&
      (peek().type === "IDENT" || peek().type === "KW") &&
      peek(1)?.value === "." &&
      peek(2)?.value === "*"
    ) {
      const tbl = expectIdent("table.*");
      pos += 2;
      return { expr: { kind: "star", table: tbl }, alias: null };
    }
    const expr = parseExpr();
    let alias = null;
    if (matchKw("AS")) {
      alias = expectIdent("column alias");
    } else if (
      peek() &&
      peek().type === "IDENT" &&
      !["FROM", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT"].includes(peek().value.toUpperCase())
    ) {
      alias = expectIdent("column alias");
    }
    return { expr, alias };
  }

  const selectItems = [];
  do {
    selectItems.push(parseSelectItem());
  } while (matchVal(","));

  let from = null;
  const joins = [];
  if (matchKw("FROM")) {
    const tableName = expectIdent("table name");
    let alias = null;
    if (matchKw("AS")) {
      alias = expectIdent("table alias");
    } else if (peek() && peek().type === "IDENT") {
      alias = expectIdent("table alias");
    }
    from = { table: tableName, alias: alias || tableName };

    while (peek()) {
      let joinType = null;
      if (matchVal(",")) {
        joinType = "CROSS";
      } else if (matchKw("CROSS")) {
        if (!matchKw("JOIN")) throw new Error("Syntax error: expected JOIN after CROSS.");
        joinType = "CROSS";
      } else if (matchKw("INNER")) {
        if (!matchKw("JOIN")) throw new Error("Syntax error: expected JOIN after INNER.");
        joinType = "INNER";
      } else if (matchKw("LEFT")) {
        matchKw("OUTER");
        if (!matchKw("JOIN")) throw new Error("Syntax error: expected JOIN after LEFT.");
        joinType = "LEFT";
      } else if (matchKw("RIGHT")) {
        matchKw("OUTER");
        if (!matchKw("JOIN")) throw new Error("Syntax error: expected JOIN after RIGHT.");
        joinType = "RIGHT";
      } else if (matchKw("JOIN")) {
        joinType = "INNER";
      } else {
        break;
      }

      const jTable = expectIdent("joined table name");
      let jAlias = null;
      if (matchKw("AS")) {
        jAlias = expectIdent("joined table alias");
      } else if (peek() && peek().type === "IDENT") {
        jAlias = expectIdent("joined table alias");
      }
      let on = null;
      if (joinType !== "CROSS" && matchKw("ON")) {
        on = parseExpr();
      }
      joins.push({ joinType, table: jTable, alias: jAlias || jTable, on });
    }
  }

  const where = matchKw("WHERE") ? parseExpr() : null;

  let groupBy = null;
  if (matchKw("GROUP")) {
    if (!matchKw("BY")) throw new Error("Syntax error: expected BY after GROUP.");
    groupBy = [];
    do {
      groupBy.push(parseExpr());
    } while (matchVal(","));
  }

  const having = matchKw("HAVING") ? parseExpr() : null;

  let orderBy = null;
  if (matchKw("ORDER")) {
    if (!matchKw("BY")) throw new Error("Syntax error: expected BY after ORDER.");
    orderBy = [];
    do {
      const expr = parseExpr();
      let dir = "ASC";
      if (matchKw("DESC")) dir = "DESC";
      else matchKw("ASC");
      orderBy.push({ expr, dir });
    } while (matchVal(","));
  }

  let limit = null;
  let offset = 0;
  if (matchKw("LIMIT")) {
    const t = peek();
    if (!t || t.type !== "NUMBER" || !Number.isInteger(t.value) || t.value < 0) {
      throw new Error("Syntax error: LIMIT requires a non-negative integer.");
    }
    pos++;
    limit = t.value;
    if (matchKw("OFFSET")) {
      const o = peek();
      if (!o || o.type !== "NUMBER" || !Number.isInteger(o.value) || o.value < 0) {
        throw new Error("Syntax error: OFFSET requires a non-negative integer.");
      }
      pos++;
      offset = o.value;
    }
  }

  if (pos < tokens.length) {
    throw new Error(`Syntax error: unexpected token "${tokens[pos].value}".`);
  }

  return { distinct, selectItems, from, joins, where, groupBy, having, orderBy, limit, offset };

  // Expression precedence climbing
  function parseExpr() {
    return parseOr();
  }
  function parseOr() {
    let left = parseAnd();
    while (matchKw("OR")) {
      left = { kind: "bin", op: "OR", left, right: parseAnd() };
    }
    return left;
  }
  function parseAnd() {
    let left = parseNot();
    while (matchKw("AND")) {
      left = { kind: "bin", op: "AND", left, right: parseNot() };
    }
    return left;
  }
  function parseNot() {
    if (matchKw("NOT")) {
      return { kind: "unary", op: "NOT", expr: parseNot() };
    }
    return parseComparison();
  }
  function parseComparison() {
    const left = parseAdd();
    const negated = matchKw("NOT") ? true : false;
    if (matchKw("IS")) {
      const isNot = matchKw("NOT") ? true : false;
      if (!matchKw("NULL")) throw new Error("Syntax error: expected NULL after IS.");
      return { kind: "is_null", expr: left, negated: negated !== isNot };
    }
    if (matchKw("IN")) {
      if (!matchVal("(")) throw new Error("Syntax error: expected '(' after IN.");
      const list = [];
      if (!matchVal(")")) {
        do {
          list.push(parseAdd());
        } while (matchVal(","));
        if (!matchVal(")")) throw new Error("Syntax error: expected ')' closing IN list.");
      }
      return { kind: "in", expr: left, list, negated };
    }
    if (matchKw("BETWEEN")) {
      const low = parseAdd();
      if (!matchKw("AND")) throw new Error("Syntax error: expected AND in BETWEEN.");
      const high = parseAdd();
      return { kind: "between", expr: left, low, high, negated };
    }
    if (matchKw("LIKE")) {
      const pattern = parseAdd();
      return { kind: "like", expr: left, pattern, negated };
    }
    if (negated) {
      throw new Error("Syntax error: unexpected NOT before expression.");
    }
    const t = peek();
    if (t && t.type === "OP" && ["=", "!=", "<>", "<", "<=", ">", ">="].includes(t.value)) {
      pos++;
      const right = parseAdd();
      return { kind: "bin", op: t.value === "<>" ? "!=" : t.value, left, right };
    }
    return left;
  }
  function parseAdd() {
    let left = parseMul();
    while (peek() && peek().type === "OP" && ["+", "-", "||"].includes(peek().value)) {
      const op = tokens[pos++].value;
      left = { kind: "bin", op, left, right: parseMul() };
    }
    return left;
  }
  function parseMul() {
    let left = parseUnary();
    while (peek() && peek().type === "OP" && ["*", "/", "%"].includes(peek().value)) {
      const op = tokens[pos++].value;
      left = { kind: "bin", op, left, right: parseUnary() };
    }
    return left;
  }
  function parseUnary() {
    if (peek()?.type === "OP" && peek().value === "-") {
      pos++;
      return { kind: "unary", op: "-", expr: parseUnary() };
    }
    if (peek()?.type === "OP" && peek().value === "+") {
      pos++;
      return parseUnary();
    }
    return parsePrimary();
  }
  function parsePrimary() {
    const t = peek();
    if (!t) throw new Error("Syntax error: unexpected end of SQL query.");
    if (t.type === "NUMBER") {
      pos++;
      return { kind: "lit", value: t.value };
    }
    if (t.type === "STRING") {
      pos++;
      return { kind: "lit", value: t.value };
    }
    if (t.type === "KW" && t.value === "NULL") {
      pos++;
      return { kind: "lit", value: null };
    }
    if (t.type === "KW" && t.value === "TRUE") {
      pos++;
      return { kind: "lit", value: true };
    }
    if (t.type === "KW" && t.value === "FALSE") {
      pos++;
      return { kind: "lit", value: false };
    }
    if (t.type === "KW" && t.value === "CASE") {
      pos++;
      let base = null;
      if (!peek() || peek().value !== "WHEN") {
        base = parseExpr();
      }
      const branches = [];
      while (matchKw("WHEN")) {
        const cond = parseExpr();
        if (!matchKw("THEN")) throw new Error("Syntax error: expected THEN in CASE.");
        const res = parseExpr();
        branches.push({ cond, res });
      }
      const elseExpr = matchKw("ELSE") ? parseExpr() : { kind: "lit", value: null };
      if (!matchKw("END")) throw new Error("Syntax error: expected END closing CASE.");
      return { kind: "case", base, branches, elseExpr };
    }
    if (t.type === "KW" && t.value === "CAST") {
      pos++;
      if (!matchVal("(")) throw new Error("Syntax error: expected '(' after CAST.");
      const expr = parseExpr();
      if (!matchKw("AS")) throw new Error("Syntax error: expected AS in CAST.");
      const targetType = expectIdent("CAST type");
      if (!matchVal(")")) throw new Error("Syntax error: expected ')' after CAST.");
      return { kind: "cast", expr, targetType: targetType.toUpperCase() };
    }
    if (matchVal("(")) {
      const expr = parseExpr();
      if (!matchVal(")")) throw new Error("Syntax error: expected closing ')'.");
      return expr;
    }
    if (t.type === "IDENT") {
      pos++;
      if (matchVal("(")) {
        const fn = t.value.toUpperCase();
        const args = [];
        let distinctArg = false;
        if (fn === "COUNT" && matchVal("*")) {
          if (!matchVal(")")) throw new Error("Syntax error: expected ')' after COUNT(*).");
          return {
            kind: "call",
            fn: "COUNT",
            args: [{ kind: "star", table: null }],
            distinct: false,
          };
        }
        if (matchKw("DISTINCT")) distinctArg = true;
        if (!matchVal(")")) {
          do {
            args.push(parseExpr());
          } while (matchVal(","));
          if (!matchVal(")")) throw new Error(`Syntax error: expected ')' after ${fn}(...).`);
        }
        return { kind: "call", fn, args, distinct: distinctArg };
      }
      if (matchVal(".")) {
        const col = expectIdent(`column after "${t.value}."`);
        return { kind: "col", table: t.value, name: col };
      }
      return {
        kind: "col",
        table: null,
        name: t.value,
        doubleQuoted: Boolean(t.doubleQuoted),
      };
    }
    throw new Error(`Syntax error: unexpected "${t.value}" in expression.`);
  }
}

const AGG_FUNCS = new Set(["COUNT", "SUM", "AVG", "MIN", "MAX"]);

function exprHasAggregate(node) {
  if (!node || typeof node !== "object") return false;
  if (node.kind === "call" && AGG_FUNCS.has(node.fn)) return true;
  for (const v of Object.values(node)) {
    if (Array.isArray(v)) {
      if (v.some(exprHasAggregate)) return true;
    } else if (v && typeof v === "object" && exprHasAggregate(v)) {
      return true;
    }
  }
  return false;
}

function exprDefaultName(node, idx) {
  if (!node) return `col_${idx + 1}`;
  if (node.kind === "col") return node.name;
  if (node.kind === "call") {
    if (node.fn === "COUNT" && node.args[0]?.kind === "star") return "count";
    return `${node.fn.toLowerCase()}_${exprDefaultName(node.args[0], idx)}`;
  }
  return `expr_${idx + 1}`;
}

function likeToRegex(pattern) {
  let rx = "^";
  const s = String(pattern ?? "");
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === "%") rx += ".*";
    else if (ch === "_") rx += ".";
    else rx += ch.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }
  rx += "$";
  return new RegExp(rx, "is");
}

function compareSqlValues(a, b) {
  if (a === b) return 0;
  if (a === null || a === undefined) return -1;
  if (b === null || b === undefined) return 1;
  if (typeof a === "number" && typeof b === "number") return a - b;
  if (typeof a === "boolean" && typeof b === "boolean") return (a ? 1 : 0) - (b ? 1 : 0);
  return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: "base" });
}

function evalScalarExpr(node, scope, { aliasLookup = null } = {}) {
  if (!node) return null;
  switch (node.kind) {
    case "lit":
      return node.value;
    case "col": {
      if (
        !node.table && aliasLookup &&
        Object.prototype.hasOwnProperty.call(aliasLookup, node.name.toLowerCase())
      ) {
        return aliasLookup[node.name.toLowerCase()];
      }
      if (!node.table && node.doubleQuoted) {
        try {
          return resolveScopedColumn(scope, null, node.name);
        } catch (err) {
          if (/^Unknown column /i.test(err?.message || "")) {
            return node.name;
          }
          throw err;
        }
      }
      return resolveScopedColumn(scope, node.table, node.name);
    }
    case "unary": {
      const val = evalScalarExpr(node.expr, scope, { aliasLookup });
      if (node.op === "-") return val === null ? null : -Number(val);
      if (node.op === "NOT") return val === null ? null : !val;
      return val;
    }
    case "is_null": {
      const val = evalScalarExpr(node.expr, scope, { aliasLookup });
      const isN = val === null || val === undefined;
      return node.negated ? !isN : isN;
    }
    case "in": {
      const val = evalScalarExpr(node.expr, scope, { aliasLookup });
      if (val === null) return false;
      const hit = node.list.some((item) => {
        const v = evalScalarExpr(item, scope, { aliasLookup });
        return v !== null && compareSqlValues(val, v) === 0;
      });
      return node.negated ? !hit : hit;
    }
    case "between": {
      const val = evalScalarExpr(node.expr, scope, { aliasLookup });
      const low = evalScalarExpr(node.low, scope, { aliasLookup });
      const high = evalScalarExpr(node.high, scope, { aliasLookup });
      if (val === null || low === null || high === null) return false;
      const ok = compareSqlValues(val, low) >= 0 && compareSqlValues(val, high) <= 0;
      return node.negated ? !ok : ok;
    }
    case "like": {
      const val = evalScalarExpr(node.expr, scope, { aliasLookup });
      const pat = evalScalarExpr(node.pattern, scope, { aliasLookup });
      if (val === null || pat === null) return false;
      const ok = likeToRegex(pat).test(String(val));
      return node.negated ? !ok : ok;
    }
    case "case": {
      if (node.base) {
        const baseVal = evalScalarExpr(node.base, scope, { aliasLookup });
        for (const br of node.branches) {
          const condVal = evalScalarExpr(br.cond, scope, { aliasLookup });
          if (baseVal !== null && condVal !== null && compareSqlValues(baseVal, condVal) === 0) {
            return evalScalarExpr(br.res, scope, { aliasLookup });
          }
        }
      } else {
        for (const br of node.branches) {
          if (evalScalarExpr(br.cond, scope, { aliasLookup })) {
            return evalScalarExpr(br.res, scope, { aliasLookup });
          }
        }
      }
      return evalScalarExpr(node.elseExpr, scope, { aliasLookup });
    }
    case "cast": {
      const v = evalScalarExpr(node.expr, scope, { aliasLookup });
      if (v === null) return null;
      if (node.targetType.startsWith("INT")) return Math.trunc(Number(v));
      if (
        ["REAL", "FLOAT", "DOUBLE", "NUMERIC", "DECIMAL"].some((t) => node.targetType.startsWith(t))
      ) {
        return Number(v);
      }
      return String(v);
    }
    case "bin": {
      if (node.op === "AND") {
        const l = evalScalarExpr(node.left, scope, { aliasLookup });
        if (!l) return false;
        return Boolean(evalScalarExpr(node.right, scope, { aliasLookup }));
      }
      if (node.op === "OR") {
        const l = evalScalarExpr(node.left, scope, { aliasLookup });
        if (l) return true;
        return Boolean(evalScalarExpr(node.right, scope, { aliasLookup }));
      }
      const l = evalScalarExpr(node.left, scope, { aliasLookup });
      const r = evalScalarExpr(node.right, scope, { aliasLookup });
      if (node.op === "||") return `${l ?? ""}${r ?? ""}`;
      if (l === null || r === null) return null;
      if (node.op === "=") return compareSqlValues(l, r) === 0;
      if (node.op === "!=") return compareSqlValues(l, r) !== 0;
      if (node.op === "<") return compareSqlValues(l, r) < 0;
      if (node.op === "<=") return compareSqlValues(l, r) <= 0;
      if (node.op === ">") return compareSqlValues(l, r) > 0;
      if (node.op === ">=") return compareSqlValues(l, r) >= 0;
      const ln = Number(l);
      const rn = Number(r);
      if (node.op === "+") return ln + rn;
      if (node.op === "-") return ln - rn;
      if (node.op === "*") return ln * rn;
      if (node.op === "/") return rn === 0 ? null : ln / rn;
      if (node.op === "%") return rn === 0 ? null : ln % rn;
      return null;
    }
    case "call": {
      if (AGG_FUNCS.has(node.fn)) {
        throw new Error(`Aggregate ${node.fn}() cannot be used outside SELECT/HAVING/ORDER BY.`);
      }
      const args = node.args.map((a) => evalScalarExpr(a, scope, { aliasLookup }));
      switch (node.fn) {
        case "ROUND": {
          if (args[0] === null) return null;
          const digits = args[1] == null ? 0 : Math.max(0, Math.min(8, Number(args[1]) | 0));
          const factor = 10 ** digits;
          return Math.round(Number(args[0]) * factor) / factor;
        }
        case "ABS":
          return args[0] === null ? null : Math.abs(Number(args[0]));
        case "COALESCE":
          return args.find((v) => v !== null && v !== undefined) ?? null;
        case "LOWER":
          return args[0] === null ? null : String(args[0]).toLowerCase();
        case "UPPER":
          return args[0] === null ? null : String(args[0]).toUpperCase();
        case "LENGTH":
          return args[0] === null ? null : String(args[0]).length;
        case "SUBSTR":
        case "SUBSTRING": {
          if (args[0] === null) return null;
          const str = String(args[0]);
          const start = Math.max(0, (Number(args[1]) || 1) - 1);
          return args[2] == null
            ? str.slice(start)
            : str.slice(start, start + Math.max(0, Number(args[2])));
        }
        default:
          throw new Error(`Unsupported SQL function "${node.fn}()".`);
      }
    }
    default:
      return null;
  }
}

function resolveScopedColumn(scope, tableAlias, colName) {
  const targetCol = String(colName).toLowerCase();
  if (tableAlias) {
    const aliasKey = String(tableAlias).toLowerCase();
    const rec = scope.byAlias[aliasKey];
    if (!rec) {
      const avail = Object.keys(scope.byAlias).join(", ");
      throw new Error(`Unknown table or alias "${tableAlias}". Available: ${avail || "(none)"}.`);
    }
    const foundKey = Object.keys(rec.row).find((k) => k.toLowerCase() === targetCol);
    if (!foundKey) {
      const cols = Object.keys(rec.row).join(", ");
      throw new Error(
        `Unknown column "${tableAlias}.${colName}". Available on ${tableAlias}: ${cols}.`,
      );
    }
    return rec.row[foundKey];
  }

  const matches = [];
  for (const [alias, rec] of Object.entries(scope.byAlias)) {
    const foundKey = Object.keys(rec.row).find((k) => k.toLowerCase() === targetCol);
    if (foundKey) matches.push({ alias, val: rec.row[foundKey] });
  }
  if (matches.length === 0) {
    const allCols = Object.entries(scope.byAlias)
      .flatMap(([a, r]) => Object.keys(r.row).map((c) => `${a}.${c}`))
      .join(", ");
    throw new Error(`Unknown column "${colName}". Available columns: ${allCols || "(none)"}.`);
  }
  if (matches.length > 1) {
    // Allow if all matched aliases hold identical join-key values? No — fail transparently or resolve equal values cleanly.
    const distinctVals = new Set(matches.map((m) => JSON.stringify(m.val)));
    if (distinctVals.size === 1) return matches[0].val;
    throw new Error(
      `Ambiguous column "${colName}" (present on ${
        matches.map((m) => m.alias).join(" and ")
      }). Qualify it like ${matches[0].alias}.${colName}.`,
    );
  }
  return matches[0].val;
}

function evalAggExpr(node, groupRows, aliasLookup = null) {
  if (!node) return null;
  if (node.kind === "call" && AGG_FUNCS.has(node.fn)) {
    if (node.fn === "COUNT" && node.args[0]?.kind === "star") {
      return groupRows.length;
    }
    const vals = groupRows
      .map((s) => evalScalarExpr(node.args[0], s))
      .filter((v) => v !== null && v !== undefined);
    const useVals = node.distinct
      ? [...new Map(vals.map((v) => [JSON.stringify(v), v])).values()]
      : vals;
    if (node.fn === "COUNT") return useVals.length;
    if (!useVals.length) return node.fn === "SUM" ? 0 : null;
    if (node.fn === "SUM") return useVals.reduce((acc, v) => acc + Number(v), 0);
    if (node.fn === "AVG") return useVals.reduce((acc, v) => acc + Number(v), 0) / useVals.length;
    if (node.fn === "MIN") return useVals.reduce((m, v) => (compareSqlValues(v, m) < 0 ? v : m));
    if (node.fn === "MAX") return useVals.reduce((m, v) => (compareSqlValues(v, m) > 0 ? v : m));
  }
  if (node.kind === "call") {
    const args = node.args.map((a) => evalAggExpr(a, groupRows, aliasLookup));
    switch (node.fn) {
      case "ROUND": {
        if (args[0] === null) return null;
        const d = args[1] == null ? 0 : Math.max(0, Math.min(8, Number(args[1]) | 0));
        const f = 10 ** d;
        return Math.round(Number(args[0]) * f) / f;
      }
      case "ABS":
        return args[0] === null ? null : Math.abs(Number(args[0]));
      case "COALESCE":
        return args.find((v) => v !== null && v !== undefined) ?? null;
      case "LOWER":
        return args[0] === null ? null : String(args[0]).toLowerCase();
      case "UPPER":
        return args[0] === null ? null : String(args[0]).toUpperCase();
      default:
        return evalScalarExpr(node, groupRows[0], { aliasLookup });
    }
  }
  if (node.kind === "bin") {
    if (node.op === "AND") {
      return Boolean(evalAggExpr(node.left, groupRows, aliasLookup)) &&
        Boolean(evalAggExpr(node.right, groupRows, aliasLookup));
    }
    if (node.op === "OR") {
      return Boolean(evalAggExpr(node.left, groupRows, aliasLookup)) ||
        Boolean(evalAggExpr(node.right, groupRows, aliasLookup));
    }
    const l = evalAggExpr(node.left, groupRows, aliasLookup);
    const r = evalAggExpr(node.right, groupRows, aliasLookup);
    if (node.op === "||") return `${l ?? ""}${r ?? ""}`;
    if (l === null || r === null) return null;
    if (node.op === "=") return compareSqlValues(l, r) === 0;
    if (node.op === "!=") return compareSqlValues(l, r) !== 0;
    if (node.op === "<") return compareSqlValues(l, r) < 0;
    if (node.op === "<=") return compareSqlValues(l, r) <= 0;
    if (node.op === ">") return compareSqlValues(l, r) > 0;
    if (node.op === ">=") return compareSqlValues(l, r) >= 0;
    const ln = Number(l);
    const rn = Number(r);
    if (node.op === "+") return ln + rn;
    if (node.op === "-") return ln - rn;
    if (node.op === "*") return ln * rn;
    if (node.op === "/") return rn === 0 ? null : ln / rn;
    if (node.op === "%") return rn === 0 ? null : ln % rn;
  }
  if (node.kind === "unary") {
    const v = evalAggExpr(node.expr, groupRows, aliasLookup);
    if (node.op === "-") return v === null ? null : -Number(v);
    if (node.op === "NOT") return v === null ? null : !v;
  }
  if (
    node.kind === "col" && !node.table && aliasLookup &&
    Object.prototype.hasOwnProperty.call(aliasLookup, node.name.toLowerCase())
  ) {
    return aliasLookup[node.name.toLowerCase()];
  }
  return evalScalarExpr(node, groupRows[0], { aliasLookup });
}

export function executeSql(rawSql, tables, { maxRows = MAX_RESULT_ROWS } = {}) {
  const t0 = performance.now();
  const ast = parseSqlAst(rawSql);
  const tableMap = new Map((tables || []).map((t) => [t.name.toLowerCase(), t]));

  const lookupTable = (name) => {
    const found = tableMap.get(String(name).toLowerCase());
    if (!found) {
      const avail = [...tableMap.values()].map((t) => t.name).join(", ");
      throw new Error(`Unknown table "${name}". Loaded tables: ${avail || "(none)"}.`);
    }
    return found;
  };

  let scopes = [];
  const aliasOrder = [];

  if (!ast.from) {
    scopes = [{ byAlias: {}, order: [] }];
  } else {
    const baseTbl = lookupTable(ast.from.table);
    const baseAlias = ast.from.alias.toLowerCase();
    aliasOrder.push({ alias: baseAlias, cols: baseTbl.columns || inferTableColumns(baseTbl.rows) });
    scopes = baseTbl.rows.map((r) => ({
      byAlias: { [baseAlias]: { table: baseTbl.name, row: r } },
      order: [baseAlias],
    }));

    for (const j of ast.joins) {
      const jTbl = lookupTable(j.table);
      const jAlias = j.alias.toLowerCase();
      const jCols = jTbl.columns || inferTableColumns(jTbl.rows);
      aliasOrder.push({ alias: jAlias, cols: jCols });

      const nullRight = Object.fromEntries(jCols.map((c) => [c.name, null]));
      const nextScopes = [];

      if (j.joinType === "RIGHT") {
        const leftNullByAlias = {};
        for (const prev of aliasOrder.slice(0, -1)) {
          leftNullByAlias[prev.alias] = {
            table: prev.alias,
            row: Object.fromEntries(prev.cols.map((c) => [c.name, null])),
          };
        }
        for (const rRow of jTbl.rows) {
          let matched = false;
          for (const lScope of scopes) {
            const candidate = {
              byAlias: { ...lScope.byAlias, [jAlias]: { table: jTbl.name, row: rRow } },
              order: [...lScope.order, jAlias],
            };
            if (!j.on || evalScalarExpr(j.on, candidate)) {
              nextScopes.push(candidate);
              matched = true;
            }
          }
          if (!matched) {
            nextScopes.push({
              byAlias: { ...leftNullByAlias, [jAlias]: { table: jTbl.name, row: rRow } },
              order: [...aliasOrder.map((a) => a.alias)],
            });
          }
        }
      } else {
        for (const lScope of scopes) {
          let matched = false;
          for (const rRow of jTbl.rows) {
            const candidate = {
              byAlias: { ...lScope.byAlias, [jAlias]: { table: jTbl.name, row: rRow } },
              order: [...lScope.order, jAlias],
            };
            if (!j.on || evalScalarExpr(j.on, candidate)) {
              nextScopes.push(candidate);
              matched = true;
            }
          }
          if (!matched && j.joinType === "LEFT") {
            nextScopes.push({
              byAlias: { ...lScope.byAlias, [jAlias]: { table: jTbl.name, row: nullRight } },
              order: [...lScope.order, jAlias],
            });
          }
        }
      }
      scopes = nextScopes;
    }
  }

  if (ast.where) {
    scopes = scopes.filter((s) => Boolean(evalScalarExpr(ast.where, s)));
  }

  const hasSelectAgg = ast.selectItems.some((it) => exprHasAggregate(it.expr));
  const isGrouped = Boolean(ast.groupBy?.length || hasSelectAgg || ast.having);

  let projectedCols = [];
  let projectedRows = [];

  if (isGrouped) {
    const groups = new Map();
    if (ast.groupBy?.length) {
      for (const s of scopes) {
        const keyVals = ast.groupBy.map((gExpr) => evalScalarExpr(gExpr, s));
        const keyStr = JSON.stringify(keyVals);
        if (!groups.has(keyStr)) groups.set(keyStr, []);
        groups.get(keyStr).push(s);
      }
    } else if (scopes.length > 0) {
      groups.set("__all__", scopes);
    } else {
      // Standard SQL: COUNT(*) on empty table returns 1 row with 0
      groups.set("__empty__", []);
    }

    const colSpecs = ast.selectItems.map((it, idx) => {
      if (it.expr.kind === "star") {
        throw new Error(
          "SELECT * cannot be combined with aggregate functions without GROUP BY columns.",
        );
      }
      return {
        name: it.alias || exprDefaultName(it.expr, idx),
        expr: it.expr,
      };
    });
    projectedCols = colSpecs.map((c) => c.name);

    const groupEntries = [];
    for (const grpRows of groups.values()) {
      if (grpRows.length === 0 && ast.groupBy?.length) continue;
      const obj = {};
      const aliasLookup = {};
      for (let i = 0; i < colSpecs.length; i++) {
        const val = grpRows.length === 0
          ? evalAggExpr(colSpecs[i].expr, [])
          : evalAggExpr(colSpecs[i].expr, grpRows);
        obj[colSpecs[i].name] = val;
        aliasLookup[colSpecs[i].name.toLowerCase()] = val;
      }
      if (ast.having && !evalAggExpr(ast.having, grpRows, aliasLookup)) {
        continue;
      }
      groupEntries.push({
        values: colSpecs.map((c) => obj[c.name]),
        aliasLookup,
        grpRows,
      });
    }

    if (ast.orderBy?.length) {
      groupEntries.sort((a, b) => {
        for (const ob of ast.orderBy) {
          const av = evalOrderVal(ob.expr, a.grpRows, a.aliasLookup, a.values, true);
          const bv = evalOrderVal(ob.expr, b.grpRows, b.aliasLookup, b.values, true);
          const cmp = compareSqlValues(av, bv);
          if (cmp !== 0) return ob.dir === "DESC" ? -cmp : cmp;
        }
        return 0;
      });
    }

    projectedRows = groupEntries.map((g) => g.values);
  } else {
    // Expand stars
    const expanded = [];
    for (let i = 0; i < ast.selectItems.length; i++) {
      const it = ast.selectItems[i];
      if (it.expr.kind === "star") {
        const targetAliases = it.expr.table
          ? aliasOrder.filter((a) => a.alias === it.expr.table.toLowerCase())
          : aliasOrder;
        if (it.expr.table && !targetAliases.length) {
          throw new Error(`Unknown table/alias "${it.expr.table}" in ${it.expr.table}.*`);
        }
        for (const al of targetAliases) {
          for (const col of al.cols) {
            expanded.push({
              name: col.name,
              expr: { kind: "col", table: al.alias, name: col.name },
            });
          }
        }
      } else {
        expanded.push({
          name: it.alias || exprDefaultName(it.expr, i),
          expr: it.expr,
        });
      }
    }

    // Disambiguate duplicate output column names cleanly
    const nameCounts = new Map();
    projectedCols = expanded.map((c) => {
      const count = nameCounts.get(c.name) || 0;
      nameCounts.set(c.name, count + 1);
      return count === 0 ? c.name : `${c.name}_${count + 1}`;
    });

    const rowEntries = scopes.map((s) => {
      const aliasLookup = {};
      const values = expanded.map((spec, idx) => {
        const val = evalScalarExpr(spec.expr, s);
        aliasLookup[projectedCols[idx].toLowerCase()] = val;
        return val;
      });
      return { values, aliasLookup, scope: s };
    });

    if (ast.orderBy?.length) {
      rowEntries.sort((a, b) => {
        for (const ob of ast.orderBy) {
          const av = evalOrderVal(ob.expr, [a.scope], a.aliasLookup, a.values, false);
          const bv = evalOrderVal(ob.expr, [b.scope], b.aliasLookup, b.values, false);
          const cmp = compareSqlValues(av, bv);
          if (cmp !== 0) return ob.dir === "DESC" ? -cmp : cmp;
        }
        return 0;
      });
    }

    projectedRows = rowEntries.map((r) => r.values);
  }

  if (ast.distinct) {
    const seen = new Set();
    projectedRows = projectedRows.filter((r) => {
      const key = JSON.stringify(r);
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  }

  if (ast.offset > 0) {
    projectedRows = projectedRows.slice(ast.offset);
  }
  const effectiveLimit = ast.limit != null ? Math.min(ast.limit, maxRows) : maxRows;
  const truncated = projectedRows.length > effectiveLimit;
  const slicedRows = projectedRows.slice(0, effectiveLimit);

  const rowObjects = slicedRows.map((vals) => {
    const obj = {};
    for (let i = 0; i < projectedCols.length; i++) obj[projectedCols[i]] = vals[i];
    return obj;
  });
  const columnTypes = projectedCols.map((_, colIdx) =>
    inferColumnType(slicedRows.map((r) => r[colIdx]))
  );

  return {
    columns: projectedCols,
    columnTypes,
    rows: slicedRows,
    rowObjects,
    rowCount: projectedRows.length,
    shownCount: slicedRows.length,
    truncated,
    executionMs: Math.max(0, Math.round((performance.now() - t0) * 10) / 10),
    normalizedSql: String(rawSql).trim(),
  };

  function evalOrderVal(expr, grpRows, aliasLookup, values, grouped) {
    if (expr.kind === "lit" && typeof expr.value === "number" && Number.isInteger(expr.value)) {
      const idx = expr.value - 1;
      if (idx >= 0 && idx < values.length) return values[idx];
    }
    if (grouped) {
      return evalAggExpr(expr, grpRows, aliasLookup);
    }
    return evalScalarExpr(expr, grpRows[0], { aliasLookup });
  }
}

export function suggestSqlFix(errorMessage, sql, tables) {
  const msg = String(errorMessage || "");
  const mCol = msg.match(/Unknown column "([^"]+)"/i);
  if (mCol && tables?.length) {
    const bad = mCol[1].split(".").pop().toLowerCase();
    const allCols = tables.flatMap((t) =>
      (t.columns || inferTableColumns(t.rows)).map((c) => ({ table: t.name, col: c.name }))
    );
    let best = null;
    let bestScore = Infinity;
    for (const cand of allCols) {
      const d = levenshtein(bad, cand.col.toLowerCase());
      if (d < bestScore) {
        bestScore = d;
        best = cand;
      }
    }
    if (best && bestScore <= Math.max(3, Math.floor(bad.length * 0.6))) {
      const fixedSql = String(sql || "").replace(
        new RegExp(`\\b${bad.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "gi"),
        best.col,
      );
      return {
        hint: `Replace "${mCol[1]}" with "${best.table}.${best.col}"`,
        fixedSql,
      };
    }
  }
  if (/Blocked|only SELECT/i.test(msg) && tables?.length) {
    return {
      hint: `Inspect ${tables[0].name} safely with SELECT * LIMIT 25`,
      fixedSql: `SELECT * FROM ${tables[0].name} LIMIT 25`,
    };
  }
  return null;
}

function levenshtein(a, b) {
  const dp = Array.from({ length: a.length + 1 }, (_, i) => [i]);
  for (let j = 1; j <= b.length; j++) dp[0][j] = j;
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      dp[i][j] = a[i - 1] === b[j - 1]
        ? dp[i - 1][j - 1]
        : 1 + Math.min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]);
    }
  }
  return dp[a.length][b.length];
}

// ── Chart Auto-Recommendation & Pure SVG Generator ───────────────────────────

export function recommendChartSpec(result, preferredType = "auto") {
  if (!result || !result.rows?.length || result.columns.length < 2) {
    return {
      chartType: "none",
      reason: "Run a query returning at least 2 columns and 1 row to plot.",
    };
  }
  const numericCols = [];
  const labelCols = [];
  for (let i = 0; i < result.columns.length; i++) {
    const t = result.columnTypes[i];
    if (t === "INTEGER" || t === "REAL") numericCols.push(i);
    else labelCols.push(i);
  }
  if (!numericCols.length) {
    return { chartType: "none", reason: "Chart requires at least one numeric column." };
  }

  let chartType = preferredType;
  if (chartType === "auto") {
    if (labelCols.length === 0 && numericCols.length >= 2) {
      chartType = "scatter";
    } else if (
      labelCols.length >= 1 &&
      result.rows.length >= 3 &&
      /week|month|date|year|time/i.test(result.columns[labelCols[0]])
    ) {
      chartType = "line";
    } else {
      chartType = "bar";
    }
  }
  if (chartType === "scatter" && numericCols.length < 2) {
    chartType = "bar";
  }

  if (chartType === "scatter") {
    const xIdx = numericCols[0];
    const yIdx = numericCols[1];
    const lblIdx = labelCols[0] ?? null;
    return {
      chartType: "scatter",
      xIdx,
      yIdx,
      labelIdx: lblIdx,
      xLabel: result.columns[xIdx],
      yLabel: result.columns[yIdx],
      points: result.rows.slice(0, 60).map((r, i) => ({
        index: i,
        label: lblIdx != null ? String(r[lblIdx] ?? `#${i + 1}`) : `#${i + 1}`,
        x: Number(r[xIdx] ?? 0),
        y: Number(r[yIdx] ?? 0),
      })),
    };
  }

  const xIdx = labelCols[0] ?? 0;
  const yIdx = numericCols.find((i) => i !== xIdx) ?? numericCols[0];
  return {
    chartType,
    xIdx,
    yIdx,
    xLabel: result.columns[xIdx],
    yLabel: result.columns[yIdx],
    points: result.rows.slice(0, 24).map((r, i) => ({
      index: i,
      label: String(r[xIdx] ?? `#${i + 1}`),
      x: i,
      y: Number(r[yIdx] ?? 0),
    })),
  };
}

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function buildChartSvgString(spec, title = "Local SQL Analyst Chart") {
  if (!spec || spec.chartType === "none" || !spec.points?.length) return "";
  const W = 720;
  const H = 360;
  const padL = 68;
  const padR = 28;
  const padT = 36;
  const padB = 64;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;
  const ys = spec.points.map((p) => p.y);
  const yMin = spec.chartType === "bar" ? Math.min(0, ...ys) : Math.min(...ys);
  const yMax = Math.max(yMin + 1e-6, ...ys);
  const yRange = yMax - yMin;

  const yPos = (v) => padT + innerH - ((v - yMin) / yRange) * innerH;
  const parts = [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`,
    `<title>${escapeXml(title)}</title>`,
    `<rect width="${W}" height="${H}" rx="10" fill="rgb(249 248 244)" />`,
    `<text x="${padL}" y="22" font-family="system-ui, sans-serif" font-size="13" font-weight="600" fill="rgb(25 24 22)">${
      escapeXml(spec.yLabel)
    } by ${escapeXml(spec.xLabel)}</text>`,
    `<line x1="${padL}" y1="${padT + innerH}" x2="${padL + innerW}" y2="${
      padT + innerH
    }" stroke="rgb(133 126 116)" stroke-width="1" />`,
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${
      padT + innerH
    }" stroke="rgb(133 126 116)" stroke-width="1" />`,
  ];

  if (spec.chartType === "bar") {
    const step = innerW / spec.points.length;
    const barW = Math.max(8, Math.min(48, step * 0.68));
    const zeroY = yPos(0);
    for (let i = 0; i < spec.points.length; i++) {
      const p = spec.points[i];
      const x = padL + i * step + (step - barW) / 2;
      const y = yPos(Math.max(0, p.y));
      const h = Math.max(2, Math.abs(zeroY - yPos(p.y)));
      parts.push(
        `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${
          h.toFixed(1)
        }" rx="4" fill="rgb(63 53 232)" />`,
      );
      parts.push(
        `<text x="${(x + barW / 2).toFixed(1)}" y="${
          padT + innerH + 18
        }" text-anchor="middle" font-family="monospace" font-size="10" fill="rgb(87 83 78)">${
          escapeXml(p.label.slice(0, 12))
        }</text>`,
      );
    }
  } else if (spec.chartType === "line") {
    const step = spec.points.length > 1 ? innerW / (spec.points.length - 1) : innerW / 2;
    const coords = spec.points.map((p, i) => [padL + i * step, yPos(p.y)]);
    const pathD = coords.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`)
      .join(" ");
    parts.push(
      `<path d="${pathD}" fill="none" stroke="rgb(63 53 232)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" />`,
    );
    for (let i = 0; i < coords.length; i++) {
      const [x, y] = coords[i];
      parts.push(
        `<circle cx="${x.toFixed(1)}" cy="${
          y.toFixed(1)
        }" r="4.5" fill="rgb(63 53 232)" stroke="rgb(249 248 244)" stroke-width="1.5" />`,
      );
      parts.push(
        `<text x="${x.toFixed(1)}" y="${
          padT + innerH + 18
        }" text-anchor="middle" font-family="monospace" font-size="10" fill="rgb(87 83 78)">${
          escapeXml(spec.points[i].label.slice(0, 10))
        }</text>`,
      );
    }
  } else if (spec.chartType === "scatter") {
    const xs = spec.points.map((p) => p.x);
    const xMin = Math.min(...xs);
    const xMax = Math.max(xMin + 1e-6, ...xs);
    const xRange = xMax - xMin;
    for (const p of spec.points) {
      const x = padL + ((p.x - xMin) / xRange) * innerW;
      const y = yPos(p.y);
      parts.push(
        `<circle cx="${x.toFixed(1)}" cy="${
          y.toFixed(1)
        }" r="5" fill="rgb(63 53 232)" fill-opacity="0.82" />`,
      );
    }
  }

  parts.push(`</svg>`);
  return parts.join("\n");
}

// ── OWASP Formula-Safe CSV, JSON & SQL Notebook Exporters ────────────────────

export function escapeCsvCell(value) {
  let s = value === null || value === undefined ? "" : String(value);
  if (/^[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatResultsCsv(result) {
  if (!result || !result.columns?.length) return "";
  const header = result.columns.map(escapeCsvCell).join(",");
  const body = (result.rows || []).map((r) => r.map(escapeCsvCell).join(","));
  return [header, ...body].join("\r\n");
}

export function formatResultsJson(result, meta = {}) {
  return JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      dataset: meta.datasetLabel || null,
      question: meta.question || null,
      sql: result?.normalizedSql || meta.sql || "",
      columns: result?.columns || [],
      columnTypes: result?.columnTypes || [],
      rowCount: result?.rowCount ?? 0,
      executionMs: result?.executionMs ?? null,
      models: {
        schemaLinker: EMBED_MODEL_ID,
        textToSql: SQL_MODEL_ID,
      },
      rows: result?.rowObjects || [],
    },
    null,
    2,
  );
}

export function formatSqlNotebook({
  datasetLabel = "",
  schemaDdl = "",
  question = "",
  sql = "",
  linkedColumns = [],
  result = null,
  timings = {},
} = {}) {
  const lines = [
    "-- Local SQL Analyst Notebook (Zero-Egress Browser Export)",
    `-- Dataset: ${datasetLabel || "Custom Local Tables"}`,
    `-- Models: ${EMBED_MODEL_ID} (${EMBED_DTYPE}) + ${SQL_MODEL_ID} (${SQL_DTYPE})`,
    question ? `-- Question: ${question}` : null,
    timings.embedMs != null || timings.sqlMs != null
      ? `-- Timings: schema-link ${timings.embedMs ?? "—"} ms · text2sql ${
        timings.sqlMs ?? "—"
      } ms · query ${result?.executionMs ?? "—"} ms`
      : null,
    linkedColumns?.length
      ? `-- Top BGE-Linked Columns: ${
        linkedColumns.slice(0, 4).map((c) => `${c.id} (${(c.score * 100).toFixed(0)}%)`).join(", ")
      }`
      : null,
    "",
    "-- Schema DDL:",
    ...String(schemaDdl || "")
      .split(/\r?\n/)
      .filter(Boolean)
      .map((l) => `--   ${l}`),
    "",
    `${String(sql || "").trim().replace(/;+$/, "")};`,
    "",
    result
      ? `-- Returned ${result.shownCount} of ${result.rowCount} rows in ${result.executionMs} ms.`
      : null,
  ].filter((l) => l !== null);
  return lines.join("\n");
}
