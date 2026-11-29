// Unit, SQL engine, RFC 4180 CSV/TSV/JSON, BGE schema linking, SVG chart, OWASP CSV,
// FIFO worker lifecycle, OPFS store, wirePasteText, WebMCP, and static/design-system contract tests
// for /showcases/local-sql-analyst/ (Local SQL Analyst).

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  BGE_QUERY_PREFIX,
  buildChartSvgString,
  buildColumnDocuments,
  buildT5SqlPrompt,
  cloneDatasetTables,
  DISCLAIMER_TEXT,
  EMBED_MODEL_ID,
  EMBED_SIZE_MB,
  escapeCsvCell,
  executeSql,
  formatResultsCsv,
  formatResultsJson,
  formatSchemaDdl,
  formatSqlNotebook,
  getSampleDatasetById,
  parseTableUpload,
  rankSchemaLinks,
  recommendChartSpec,
  SAMPLE_DATASETS,
  SQL_MODEL_ID,
  SQL_SIZE_MB,
  suggestSqlFix,
  TOTAL_PACK_SIZE_MB,
} from "../showcases/local-sql-analyst/sql-engine.mjs";
import {
  isDisposedError,
  OpfsTableStore,
  registerSqlAnalystWebMcpTools,
  StageWorkerClient,
  wirePasteText,
  WORKER_URLS,
} from "../showcases/local-sql-analyst/app.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/local-sql-analyst");
const read = (p) => readFileSync(join(ROOT, p), "utf8");

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(data) {
      for (const fn of [...(listeners.get("message") || [])]) fn({ data });
    },
    fail(message) {
      for (const fn of [...(listeners.get("error") || [])]) fn({ message });
    },
  };
}

// ── 1. Bundled Datasets, Schema Inference & Prompts ──────────────────────────

test("4 bundled multi-table datasets, schema DDL, and T5 prompt shape", () => {
  assert.equal(SAMPLE_DATASETS.length, 4);
  assert.equal(EMBED_MODEL_ID, "Xenova/bge-small-en-v1.5");
  assert.equal(SQL_MODEL_ID, "Xenova/t5-small-awesome-text-to-sql");
  assert.equal(TOTAL_PACK_SIZE_MB, 115.25);
  assert.ok(EMBED_SIZE_MB + SQL_SIZE_MB < 150);
  assert.match(DISCLAIMER_TEXT, /Zero-egress/i);
  assert.equal(getSampleDatasetById("nonexistent"), null);

  for (const ds of SAMPLE_DATASETS) {
    const tables = cloneDatasetTables(ds);
    assert.equal(tables.length, 2, `${ds.id} should be multi-table`);
    const ddl = formatSchemaDdl(tables);
    assert.match(ddl, /^CREATE TABLE /m);
    const prompt = buildT5SqlPrompt(ddl, ds.defaultQuestion);
    assert.ok(prompt.startsWith("tables:\nCREATE TABLE "));
    assert.ok(prompt.includes(`\nquery for:${ds.defaultQuestion}`));

    for (const rec of ds.recipes) {
      const res = executeSql(rec.sql, tables);
      assert.ok(res.rows.length > 0, `${ds.id} recipe "${rec.label}" should return rows`);
    }
  }
});

// ── 2. Pure-ESM Relational SQL Engine & Read-Only Sandbox ────────────────────

test("relational SQL engine handles JOINs, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT, and sandbox blocks", () => {
  const ds = getSampleDatasetById("retail-commerce");
  const tables = cloneDatasetTables(ds);

  // JOIN + WHERE + GROUP BY + HAVING + ORDER BY + LIMIT
  const res = executeSql(
    `SELECT p.category AS cat, COUNT(o.order_id) AS cnt, ROUND(SUM(o.quantity * p.unit_price), 2) AS gross
     FROM orders o
     INNER JOIN products p ON o.product_id = p.product_id
     WHERE o.status = 'completed' AND o.region IN ('North America', 'Europe')
     GROUP BY p.category
     HAVING COUNT(o.order_id) >= 2
     ORDER BY gross DESC
     LIMIT 3`,
    tables,
  );
  assert.deepEqual(res.columns, ["cat", "cnt", "gross"]);
  assert.ok(res.rows.length >= 2 && res.rows.length <= 3);
  assert.ok(res.rows[0][2] >= res.rows[1][2]);

  // LIKE, BETWEEN, IS NOT NULL, CASE, DISTINCT
  const likeRes = executeSql(
    `SELECT DISTINCT customer_name,
       CASE WHEN quantity >= 5 THEN 'bulk' ELSE 'std' END AS tier
     FROM orders
     WHERE customer_name LIKE '%Lab%' OR quantity BETWEEN 6 AND 8 AND region IS NOT NULL
     ORDER BY customer_name ASC`,
    tables,
  );
  assert.ok(likeRes.rows.some((r) => r[0] === "Northwind Lab" && r[1] === "std"));
  assert.ok(likeRes.rows.some((r) => r[0] === "Hansa Cloud" && r[1] === "bulk"));

  // LEFT JOIN preserving unmatched rows
  const leftRes = executeSql(
    `SELECT p.product_name, o.order_id
     FROM products p
     LEFT JOIN orders o ON p.product_id = o.product_id AND o.status = 'refunded'
     ORDER BY p.product_id ASC`,
    tables,
  );
  assert.equal(leftRes.rows.length, 8);
  assert.ok(leftRes.rows.some((r) => r[1] === null));

  // SQLite-compatible double-quoted string literal fallback when not a column name
  const dqRes = executeSql(
    'SELECT product_name FROM products WHERE category = "Audio" ORDER BY unit_price DESC',
    tables,
  );
  assert.deepEqual(dqRes.rows, [["Noise-Cancel Headset"], ["Condenser USB Mic"]]);

  // Read-only sandbox blocks mutating/DDL keywords & multi-statements
  for (
    const badSql of [
      "DROP TABLE orders",
      "DELETE FROM orders WHERE 1=1",
      "INSERT INTO orders VALUES (1)",
      "UPDATE products SET unit_price = 0",
      "ALTER TABLE products ADD COLUMN x INT",
      "PRAGMA table_info(orders)",
      "SELECT * FROM orders; DROP TABLE products",
    ]
  ) {
    assert.throws(
      () => executeSql(badSql, tables),
      /Read-only analytics sandbox|Multiple SQL statements/,
    );
  }

  // Error message & Quick SQL Fix suggestion
  assert.throws(
    () => executeSql("SELECT qunatity FROM orders", tables),
    /Unknown column "qunatity"/,
  );
  const fix = suggestSqlFix(
    'Unknown column "qunatity". Available columns: orders.quantity',
    "SELECT qunatity FROM orders",
    tables,
  );
  assert.ok(fix);
  assert.match(fix.fixedSql, /\bquantity\b/);
});

// ── 3. RFC 4180 CSV / TSV / JSON Parsing ─────────────────────────────────────

test("parseTableUpload handles RFC 4180 CSV, TSV, JSON multi-table, and rejects binary/empty", () => {
  const csv = [
    'item_id,title,"price, usd",active',
    '1,"Sensor, ""Pro""",129.5,true',
    '2,"Cable\nClip",14.0,false',
  ].join("\r\n");
  const parsedCsv = parseTableUpload(csv, "inventory-list.csv");
  assert.equal(parsedCsv.format, "csv");
  assert.equal(parsedCsv.tables[0].name, "inventory_list");
  assert.equal(parsedCsv.tables[0].rows.length, 2);
  assert.equal(parsedCsv.tables[0].rows[0].title, 'Sensor, "Pro"');
  assert.equal(parsedCsv.tables[0].rows[0].price_usd, 129.5);
  assert.equal(parsedCsv.tables[0].rows[0].active, true);
  assert.equal(parsedCsv.tables[0].rows[1].title, "Cable\nClip");

  const tsv = "city\tpop_k\nTokyo\t13960\nOslo\t709";
  const parsedTsv = parseTableUpload(tsv, "cities.tsv");
  assert.equal(parsedTsv.format, "tsv");
  assert.equal(parsedTsv.tables[0].rows[1].city, "Oslo");
  assert.equal(parsedTsv.tables[0].rows[1].pop_k, 709);

  const jsonMulti = JSON.stringify({
    tables: {
      teams: [{ team_id: 1, name: "Core" }],
      members: [{ member_id: 9, team_id: 1, role: "Eng" }],
    },
  });
  const parsedJson = parseTableUpload(jsonMulti, "org.json");
  assert.equal(parsedJson.format, "json");
  assert.equal(parsedJson.tables.length, 2);

  assert.throws(() => parseTableUpload("", "empty.csv"), /empty/i);
  assert.throws(() => parseTableUpload("a\u0000b", "bad.csv"), /NUL bytes/);
  assert.throws(() => parseTableUpload("%PDF-1.7", "bad.pdf"), /Unsupported binary/);
  assert.throws(() => parseTableUpload('a,b\n"unclosed,2', "bad.csv"), /unclosed quoted/);
});

// ── 4. BGE Schema Linking, Chart Spec, SVG & OWASP-Safe Exports ──────────────

test("schema linking, chart recommendation, SVG string, and OWASP formula-safe exports", () => {
  const tables = cloneDatasetTables(getSampleDatasetById("climate-telemetry"));
  const docs = buildColumnDocuments(tables);
  assert.ok(docs.some((d) => d.id === "readings.co2_ppm"));
  assert.ok(BGE_QUERY_PREFIX.startsWith("Represent this sentence"));

  const qVec = [1, 0, 0];
  const dVecs = docs.map((d) => (d.column === "co2_ppm" ? [0.98, 0.1, 0] : [0.1, 0.9, 0]));
  const ranked = rankSchemaLinks(docs, qVec, dVecs, 3);
  assert.equal(ranked.top[0].column, "co2_ppm");

  const res = executeSql(
    "SELECT s.biome, ROUND(AVG(r.temp_c), 2) AS avg_temp FROM readings r JOIN stations s ON r.station_id = s.station_id GROUP BY s.biome ORDER BY avg_temp DESC",
    tables,
  );
  const spec = recommendChartSpec(res, "auto");
  assert.equal(spec.chartType, "bar");
  const svg = buildChartSvgString(spec, "Avg Temp by Biome");
  assert.match(svg, /^<svg /);
  assert.match(svg, /<rect /);

  // OWASP CSV neutralization
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-2*3"), "'-2*3");
  assert.equal(escapeCsvCell("@SUM(A1)"), "'@SUM(A1)");
  const csvOut = formatResultsCsv({
    columns: ["note", "val"],
    rows: [["=HYPERLINK()", 42]],
  });
  assert.match(csvOut, /'=HYPERLINK\(\),42/);

  const jsonOut = JSON.parse(
    formatResultsJson(res, { datasetLabel: "Climate", question: "Avg temp" }),
  );
  assert.equal(jsonOut.models.schemaLinker, EMBED_MODEL_ID);
  assert.equal(jsonOut.models.textToSql, SQL_MODEL_ID);

  const nb = formatSqlNotebook({
    datasetLabel: "Climate",
    schemaDdl: formatSchemaDdl(tables),
    question: "Avg temp",
    sql: "SELECT 1",
    linkedColumns: ranked.top,
    result: res,
    timings: { embedMs: 14, sqlMs: 80 },
  });
  assert.match(nb, /-- Local SQL Analyst Notebook/);
  assert.match(nb, /SELECT 1;/);
});

// ── 5. StageWorkerClient FIFO, Streaming & Dispose Lifecycle ─────────────────

test("StageWorkerClient handles coalesced load, streaming, FIFO queue, and epoch dispose", async () => {
  const workers = [];
  const client = new StageWorkerClient({
    label: "Test SQL",
    workerUrl: WORKER_URLS.sql,
    workerFactory: () => {
      const w = createFakeWorker();
      workers.push(w);
      return w;
    },
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.length, 1);
  assert.equal(workers[0].posted[0].type, "load");

  workers[0].emit({ type: "ready", device: "wasm", dtype: "q8" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.device, "wasm");

  const streamed = [];
  const req = client.request(
    "generate",
    { input: "tables:\nCREATE TABLE t (a INT)\nquery for:all" },
    { onStream: (txt) => streamed.push(txt) },
  );
  const sent = workers[0].posted[1];
  assert.equal(sent.type, "generate");
  workers[0].emit({ type: "stream", id: sent.id, text: "SELECT" });
  workers[0].emit({ type: "stream", id: sent.id, text: "SELECT * FROM t" });
  workers[0].emit({ type: "result", id: sent.id, output: "SELECT * FROM t" });

  const out = await req;
  assert.equal(out.output, "SELECT * FROM t");
  assert.deepEqual(streamed, ["SELECT", "SELECT * FROM t"]);

  const pendingReq = client.request("generate", { input: "x" });
  client.dispose("Released");
  await assert.rejects(pendingReq, (err) => isDisposedError(err));
  assert.equal(workers[0].terminated, true);
});

// ── 6. OPFS Store, WirePaste & WebMCP ────────────────────────────────────────

test("OpfsTableStore, wirePasteText, and registerSqlAnalystWebMcpTools work cleanly", async () => {
  const unsupported = new OpfsTableStore(null);
  assert.equal(unsupported.isSupported(), false);
  assert.equal(await unsupported.loadTables(), null);

  let savedPayload = null;
  let removed = false;
  const mockStorage = {
    async getDirectory() {
      return {
        async getDirectoryHandle() {
          return {
            async getFileHandle() {
              return {
                async createWritable() {
                  return {
                    async write(str) {
                      savedPayload = str;
                    },
                    async close() {},
                  };
                },
                async getFile() {
                  return {
                    async text() {
                      return savedPayload;
                    },
                  };
                },
              };
            },
            async removeEntry() {
              removed = true;
              savedPayload = null;
            },
          };
        },
      };
    },
  };
  const store = new OpfsTableStore(mockStorage);
  assert.equal(store.isSupported(), true);
  assert.equal(await store.saveTables([{ name: "t", rows: [{ a: 1 }] }]), true);
  const loaded = await store.loadTables();
  assert.equal(loaded.tables[0].name, "t");
  assert.equal(loaded.tables[0].columns[0].type, "INTEGER");
  assert.equal(await store.clear(), true);
  assert.equal(removed, true);

  // wirePasteText ignores defaultPrevented and active inputs
  const listeners = {};
  const fakeTarget = {
    addEventListener(type, fn) {
      listeners[type] = fn;
    },
    removeEventListener(type) {
      delete listeners[type];
    },
  };
  let pasted = null;
  const cleanupPaste = wirePasteText({
    target: fakeTarget,
    doc: { activeElement: { tagName: "BODY" } },
    onText: (t) => {
      pasted = t;
    },
  });
  listeners.paste({
    defaultPrevented: true,
    clipboardData: { getData: () => "ignored" },
    preventDefault() {},
  });
  assert.equal(pasted, null);
  listeners.paste({
    defaultPrevented: false,
    clipboardData: { getData: () => "a,b\n1,2" },
    preventDefault() {},
  });
  assert.equal(pasted, "a,b\n1,2");
  cleanupPaste();

  // WebMCP registration + AbortController teardown
  const regMap = new Map();
  const mockMc = {
    registerTool(def, opts) {
      regMap.set(def.name, def);
      opts.signal.addEventListener("abort", () => regMap.delete(def.name), { once: true });
    },
  };
  const webMcp = registerSqlAnalystWebMcpTools(
    {
      describeSchema: () => ({ tables: [] }),
      runSql: (sql) => ({ sql }),
      askSql: async (question) => ({ question }),
    },
    { doc: { modelContext: mockMc }, nav: {} },
  );
  assert.deepEqual(webMcp.registered, ["describe_schema", "run_sql", "ask_sql"]);
  assert.equal(regMap.size, 3);
  webMcp.cleanup();
  assert.equal(regMap.size, 0);
});

// ── 7. Static Hygiene, Worker Contracts, Show-Code & Conformance Gates ───────

test("static hygiene: zero innerHTML, zero raw hex, [hidden] rule, worker epoch guards, balanced show-code, and valid conformance", () => {
  const files = [
    "showcases/local-sql-analyst/index.html",
    "showcases/local-sql-analyst/app.js",
    "showcases/local-sql-analyst/sql-engine.mjs",
    "showcases/local-sql-analyst/worker-embed.js",
    "showcases/local-sql-analyst/worker-sql.js",
  ];
  for (const f of files) {
    const src = read(f);
    assert.equal(src.includes("innerHTML"), false, `${f} must not use innerHTML`);
  }

  const css = read("showcases/local-sql-analyst/styles.css");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);
  assert.equal(
    /#[0-9a-fA-F]{3,8}\b/.test(css),
    false,
    "styles.css must have zero raw hex literals",
  );
  assert.equal(/var\(--(?:ok|err)\b/.test(css), false, "styles.css must not use --ok or --err");

  for (
    const wFile of [
      "showcases/local-sql-analyst/worker-embed.js",
      "showcases/local-sql-analyst/worker-sql.js",
    ]
  ) {
    const wSrc = read(wFile);
    assert.match(wSrc, /reqDisposeEpoch/);
    assert.match(wSrc, /disposeEpoch\s*\+=\s*1;\s*loadEpoch\s*\+=\s*1;/);
    assert.match(wSrc, /pipe\??\.dispose\?\./);
    assert.match(wSrc, /model\?\.dispose\?\./);
    assert.match(wSrc, /err\.cancelledByEpoch\s*=\s*true/);
    assert.match(wSrc, /err\.isDisposed\s*=\s*true/);
  }
  const embedSrc = read("showcases/local-sql-analyst/worker-embed.js");
  assert.match(embedSrc, /pooling:\s*"cls"/);
  assert.match(embedSrc, /normalize:\s*true/);

  const html = read("showcases/local-sql-analyst/index.html");
  assert.match(html, /id="top-nav"/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /sql\.webai\.show/);
  assert.match(html, /data-model-pack/);
  assert.match(html, /class="loaders-strip stage-cards"/);
  assert.doesNotMatch(html, /class="studio-pills"/, "must not clutter .studio-bar with pill badges");
  assert.ok(
    html.indexOf('class="studio-workspace"') < html.indexOf("<div data-model-pack></div>"),
    "studio-workspace must sit above Engine & Local Models pack bar",
  );
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf('class="loaders-strip stage-cards"'),
    "Pack Bar must sit above .loaders-strip.stage-cards",
  );
  assert.match(read("showcases/local-sql-analyst/app.js"), /tuckIndividual:\s*true/);
  assert.doesNotMatch(css, /\.file-btn\s*\{[^}]*dashed/s, ".file-btn must use solid border, not dashed");
  assert.match(html, /Xenova\/bge-small-en-v1\.5/);
  assert.match(html, /Xenova\/t5-small-awesome-text-to-sql/);

  // Verify every <details class="show-code" data-src="..." data-lines="..."> is vm.Script balanced
  const showCodeMatches = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
  assert.ok(showCodeMatches.length >= 6);
  for (const [, relSrc, startStr, endStr] of showCodeMatches) {
    const targetPath = join(DIR, relSrc);
    assert.ok(existsSync(targetPath), `Missing show-code target ${relSrc}`);
    const lines = readFileSync(targetPath, "utf8").split("\n");
    const snippet = lines.slice(Number(startStr) - 1, Number(endStr)).join("\n");
    new vm.Script(snippet.replace(/^export\s+/gm, ""));
  }

  const manifest = JSON.parse(read("showcases/local-sql-analyst/manifest.webmanifest"));
  assert.ok(manifest.file_handlers?.length >= 1);
  assert.ok(existsSync(join(DIR, "icon.svg")));

  const suite = JSON.parse(read("showcases/local-sql-analyst/conformance.json"));
  const critique = JSON.parse(read("showcases/local-sql-analyst/_questions.json"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(validateCritique(critique), []);
});
