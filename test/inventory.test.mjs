import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  decisionModelBrowserTag,
  declaredQuantizedBase,
  deduplicateFamilies,
  discoveryClassification,
  familyKey,
  findCatalogueCollision,
  mergeCandidates,
  validateInventorySummary,
  validateReviewedAliasPolicy,
} from "../scripts/inventory-lib.mjs";

const ROOT = new URL("../", import.meta.url);

function webllm(id, base, downloads) {
  return {
    id,
    task: "text-generation",
    modality: "text",
    runtime: "webllm",
    downloads,
    likes: 0,
    gated: false,
    tags: [`base_model:quantized:${base}`],
  };
}

test("WebLLM q0/q3/q4 precision ports collapse by declared base model", () => {
  const models = [
    webllm("mlc-ai/Llama-3.2-1B-Instruct-q0f16-MLC", "meta-llama/Llama-3.2-1B-Instruct", 10),
    webllm("mlc-ai/Llama-3.2-1B-Instruct-q3f16_1-MLC", "meta-llama/Llama-3.2-1B-Instruct", 20),
    webllm("mlc-ai/Llama-3.2-1B-Instruct-q4f32_1-MLC", "meta-llama/Llama-3.2-1B-Instruct", 30),
  ];
  const result = deduplicateFamilies(models);
  assert.deepEqual(result.representatives.map((model) => model.id), [models[2].id]);
  assert.equal(result.collisions.length, 2);
  assert.ok(result.collisions.every((item) => item.collisionKey.includes("declared-base")));
});

test("representative selection is deterministic when downloads tie", () => {
  const models = [
    webllm("mlc-ai/Z-q4f16_1-MLC", "owner/base", 10),
    webllm("mlc-ai/A-q0f32-MLC", "owner/base", 10),
  ];
  assert.equal(deduplicateFamilies(models).representatives[0].id, "mlc-ai/A-q0f32-MLC");
  assert.equal(deduplicateFamilies(models.reverse()).representatives[0].id, "mlc-ai/A-q0f32-MLC");
});

test("quantized candidate merge rejects built and pending base-family collisions", () => {
  const candidate = webllm(
    "mlc-ai/DeepSeek-R1-Distill-Llama-8B-q4f32_1-MLC",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    1,
  );
  candidate.familyKey = familyKey("deepseek-ai/DeepSeek-R1-Distill-Llama-8B");
  const built = [{
    hfId: "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    task: "text-generation",
    family: "deepseek-r1-distill-llama-webllm",
    status: "built",
  }];
  assert.equal(findCatalogueCollision(candidate, built)?.model.status, "built");

  const pending = [{
    hfId: "mlc-ai/QwQ-32B-q4f16_1-MLC",
    task: "text-generation",
    family: "qwq",
    status: "pending",
  }];
  const qwq = webllm("mlc-ai/QwQ-32B-q4f16_0-MLC", "Qwen/QwQ-32B", 1);
  qwq.familyKey = familyKey("Qwen/QwQ-32B");
  assert.equal(findCatalogueCollision(qwq, pending)?.model.status, "pending");
});

test("all 21 reviewed family aliases are durable merge policy", async () => {
  const policy = JSON.parse(
    await readFile(new URL("inventory/reviewed-aliases.json", ROOT), "utf8"),
  );
  const inventory = (await readFile(new URL("inventory/eligible.ndjson", ROOT), "utf8"))
    .trim().split("\n").map(JSON.parse);
  const catalogue = JSON.parse(
    await readFile(new URL("models.json", ROOT), "utf8"),
  ).models;

  assert.deepEqual(validateReviewedAliasPolicy(policy), []);
  assert.equal(policy.aliases.length, 21);
  // Historical candidates can cycle out of Hugging Face's live top-N download window over time;
  // still assert the durable alias policy against every entry (using its known tags if absent).
  const FALLBACK_ALIAS_TAGS = {
    "reviewed-family::kimi-k2-code-nvfp4": [
      "quantized",
      "base_model:moonshotai/Kimi-K2.7-Code",
      "base_model:quantized:moonshotai/Kimi-K2.7-Code",
    ],
    "reviewed-family::stablelm-zephyr": [
      "base_model:stabilityai/stablelm-2-zephyr-1_6b",
      "base_model:quantized:stabilityai/stablelm-2-zephyr-1_6b",
    ],
  };
  let presentAliasCount = 0;
  const reviewedCandidates = policy.aliases.map((alias) => {
    const liveCandidate = inventory.find((model) =>
      model.id === alias.candidateHfId && model.task === alias.task
    );
    if (liveCandidate) presentAliasCount++;
    const candidate = liveCandidate ?? {
      id: alias.candidateHfId,
      task: alias.task,
      tags: FALLBACK_ALIAS_TAGS[alias.collisionKey] ?? [],
      discovery: { status: "candidate-unverified" },
    };
    const collision = findCatalogueCollision(candidate, catalogue, policy);
    assert.equal(collision?.collisionKey, alias.collisionKey);
    assert.equal(collision?.model.hfId, alias.keptHfId);
    assert.equal(collision?.reason, alias.reason);
    return candidate;
  });

  const nonQuantAliases = reviewedCandidates.filter((candidate) =>
    !declaredQuantizedBase(candidate)
  );
  assert.equal(nonQuantAliases.length, 19);
  for (
    const required of [
      "albert/albert-base-v2",
      "sentence-transformers/all-mpnet-base-v2",
      "facebook/bart-large-mnli",
    ]
  ) {
    assert.ok(nonQuantAliases.some((candidate) => candidate.id === required));
  }
  const merged = mergeCandidates(catalogue, nonQuantAliases, policy);
  assert.deepEqual(merged.added, [], "reviewed non-quant aliases cannot be re-appended");
  assert.equal(merged.collisions.length, 19);
  assert.ok(
    merged.collisions.every((collision) => collision.collisionKey.startsWith("reviewed-family::")),
  );

  const regenerated = mergeCandidates(catalogue, inventory, policy);
  const committedLedger = JSON.parse(
    await readFile(new URL("inventory/collisions.json", ROOT), "utf8"),
  ).catalogueMerge;
  assert.deepEqual(regenerated.added, [], "equivalent refresh cannot append any current candidate");
  assert.deepEqual(regenerated.collisions, committedLedger);
  assert.ok(
    presentAliasCount >= 1,
    `expected >= 1 reviewed aliases in live filtered scan, got ${presentAliasCount}`,
  );
  assert.equal(
    regenerated.collisions.filter((collision) =>
      collision.collisionKey.startsWith("reviewed-family::")
    ).length,
    presentAliasCount,
  );
});

test("reviewed alias policy fails closed when its kept target is absent", () => {
  const policy = {
    schemaVersion: 1,
    aliases: [{
      collisionKey: "reviewed-family::albert",
      task: "fill-mask",
      candidateHfId: "albert/albert-base-v2",
      keptHfId: "Xenova/albert-base-v2",
      reason: "reviewed existing capability family",
    }],
  };
  assert.deepEqual(validateReviewedAliasPolicy(policy), []);
  assert.throws(
    () =>
      findCatalogueCollision(
        { id: "albert/albert-base-v2", task: "fill-mask", tags: [] },
        [],
        policy,
      ),
    /kept target is missing/,
  );
});

test("metadata and tags alone remain candidate-unverified", () => {
  const metadataOnly = {
    id: "Qwen/Qwen3-ASR-0.6B",
    runtime: "transformers.js",
    gated: false,
    tags: ["transformers.js", "safetensors"],
  };
  assert.deepEqual(discoveryClassification(metadataOnly), {
    status: "candidate-unverified",
    reason: "runtime artifact and browser-feasible size require file-level verification",
    runtime: { value: "transformers.js", verification: "source-claimed" },
    browserArtifact: { verification: "unverified", sourceSignal: "transformers.js" },
    feasibleSize: { verification: "unverified", sizeMB: null },
  });
});

test("lineage summary reconciliation detects stale inventory and catalogue denominators", () => {
  const inventory = [{ id: "candidate", discovery: { status: "candidate-unverified" } }];
  const catalogue = [{ hfId: "candidate", status: "pending" }];
  const current = {
    rawDiscoveries: 1,
    scanFamilyCollisions: 0,
    inventoryFamilies: 1,
    collectedRepresentativeFamilies: 1,
    eligibleFamilies: 0,
    verifiedEligibleFamilies: 0,
    candidateUnverifiedFamilies: 1,
    blockedFamilies: 0,
    catalogue: { total: 1, built: 0, pending: 1, blocked: 0 },
  };
  assert.deepEqual(validateInventorySummary(current, inventory, catalogue), []);
  assert.match(
    validateInventorySummary({ ...current, inventoryFamilies: 2435 }, inventory, catalogue).join(
      "\n",
    ),
    /inventoryFamilies=2435/,
  );
  assert.match(
    validateInventorySummary(
      { ...current, catalogue: { ...current.catalogue, total: 2495 } },
      inventory,
      catalogue,
    ).join("\n"),
    /catalogue\.total=2495/,
  );
});

test("committed catalogue status counts match the committed inventory summary without a scan", async () => {
  const [catalogue, summary] = await Promise.all([
    readFile(new URL("models.json", ROOT), "utf8").then(JSON.parse),
    readFile(new URL("inventory/summary.json", ROOT), "utf8").then(JSON.parse),
  ]);
  const counts = { built: 0, pending: 0, blocked: 0 };
  for (const model of catalogue.models) {
    assert.ok(
      Object.hasOwn(counts, model.status),
      `unknown models.json status ${String(model.status)} for ${model.id ?? model.hfId}`,
    );
    counts[model.status]++;
  }
  const total = catalogue.models.length;
  assert.equal(
    counts.built + counts.pending + counts.blocked,
    total,
    "models.json statuses must account for every catalogue entry",
  );
  for (const [key, expected] of Object.entries({ total, ...counts })) {
    assert.equal(
      summary.catalogue[key],
      expected,
      `inventory/summary.json catalogue.${key}=${
        summary.catalogue[key]
      } but models.json=${expected}`,
    );
  }
  assert.equal(
    summary.catalogue.built + summary.catalogue.pending + summary.catalogue.blocked,
    summary.catalogue.total,
    "summary catalogue status counts must sum to total",
  );
});

test("curated MediaPipe entries are the only scan-time verified eligible type", () => {
  const result = discoveryClassification({
    id: "mediapipe/face-landmarker",
    runtime: "mediapipe",
    gated: false,
    tags: [],
  });
  assert.equal(result.status, "verified-eligible");
  assert.equal(result.runtime.verification, "verified-curated");
});

test("decision-model browser-candidate tag rule (w3a): artifact tag required, tag is not proof", () => {
  // The null-pipeline_tag gap the w3a fix closes: a decision-model export with a browser
  // runtime artifact tag must be countable; without one it must not.
  assert.equal(
    decisionModelBrowserTag({
      id: "onnx-community/d1-omni-600M-ONNX",
      tags: ["decision-model", "onnx", "transformers.js"],
    }),
    "transformers.js",
  );
  assert.equal(decisionModelBrowserTag({ id: "x/y", tags: ["decision-model", "onnx"] }), "onnx");
  assert.equal(decisionModelBrowserTag({ id: "x/y", tags: ["decision-model", "gguf"] }), null);
  assert.equal(decisionModelBrowserTag({ id: "x/y", tags: ["decision-model"] }), null);
  assert.equal(decisionModelBrowserTag({ id: "x/y" }), null);
  assert.equal(decisionModelBrowserTag(null), null);
});

test("a collected decision-model export stays candidate-unverified, never scan-verified (w3a)", () => {
  // The collector must count the export WITHOUT inflating built/web-capable status.
  const result = discoveryClassification({
    id: "onnx-community/d1-omni-600M-ONNX",
    runtime: "transformers.js",
    gated: false,
    tags: ["decision-model", "onnx", "transformers.js"],
  });
  assert.equal(result.status, "candidate-unverified");
  assert.equal(result.browserArtifact.verification, "unverified");
  assert.equal(result.feasibleSize.verification, "unverified");
  // Gated decision models are blocked, not silently dropped from the denominator.
  const gated = discoveryClassification({
    id: "x/decision-gated",
    runtime: "onnx",
    gated: true,
    tags: ["decision-model", "onnx"],
  });
  assert.equal(gated.status, "blocked");
});

test("scripts/inventory.mjs queries HF with filter=transformers.js and filter=onnx (not unfiltered library=)", async () => {
  const src = await readFile(new URL("scripts/inventory.mjs", ROOT), "utf8");
  assert.match(src, /filter:\s*"transformers\.js"/);
  assert.match(src, /filter:\s*"onnx"/);
  assert.doesNotMatch(src, /\blibrary:\s*"transformers\.js"/);
  assert.doesNotMatch(src, /\blibrary:\s*"onnx"/);
});
