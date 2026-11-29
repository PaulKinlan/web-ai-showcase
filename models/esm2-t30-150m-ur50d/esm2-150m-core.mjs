// Pure bioinformatics, ESM-2 150M tokenization/artifact metadata, DMS matrix, scaling-law,
// and OWASP formula-safe export helpers for models/esm2-t30-150m-ur50d/.
// Zero browser/DOM/Worker dependencies so Node unit tests and browser ES modules share identical math.

export const UPSTREAM_MODEL_ID = "facebook/esm2_t30_150M_UR50D";
export const ONNX_MODEL_ID = "Xenova/esm2_t30_150M_UR50D";
export const MODEL_LICENSE = "mit";
export const MODEL_LICENSE_LABEL = "MIT";
export const MODEL_TASK = "fill-mask";
export const MODEL_ARCH = "EsmForMaskedLM";
export const MODEL_TYPE = "esm";
export const WASM_DTYPE = "q8";

// Verified ?blobs=true byte counts for Xenova/esm2_t30_150M_UR50D (WASM q8 path)
export const ONNX_SIZE_BYTES = 151_633_416;
export const TOKENIZER_SIZE_BYTES = 7_818;
export const TOKENIZER_CONFIG_SIZE_BYTES = 135;
export const CONFIG_SIZE_BYTES = 741;
export const SPECIAL_TOKENS_MAP_SIZE_BYTES = 125;
export const TOTAL_SIZE_BYTES = ONNX_SIZE_BYTES +
  TOKENIZER_SIZE_BYTES +
  TOKENIZER_CONFIG_SIZE_BYTES +
  CONFIG_SIZE_BYTES +
  SPECIAL_TOKENS_MAP_SIZE_BYTES; // 151,642,235 B
export const WASM_SIZE_MB = 151.64;

// Exact config.json & tokenizer.json architectural parameters
export const NUM_LAYERS = 30;
export const NUM_HEADS = 20;
export const HIDDEN_SIZE = 640;
export const INTERMEDIATE_SIZE = 2560;
export const TOTAL_PARAMS_M = 150;
export const VOCAB_SIZE = 33;
export const MAX_POSITION_EMBEDDINGS = 1026; // <cls> + up to 1024 residues + <eos>
export const MAX_RESIDUE_TOKENS = MAX_POSITION_EMBEDDINGS - 2; // 1024
export const CLS_TOKEN = "<cls>";
export const CLS_TOKEN_ID = 0;
export const PAD_TOKEN = "<pad>";
export const PAD_TOKEN_ID = 1;
export const EOS_TOKEN = "<eos>";
export const EOS_TOKEN_ID = 2;
export const UNK_TOKEN = "<unk>";
export const UNK_TOKEN_ID = 3;
export const MASK_TOKEN = "<mask>";
export const MASK_TOKEN_ID = 32;

// Multi-model Stage 1 (reusing ../esm-protein/worker.js) + Stage 2 (this 150M worker)
export const STAGE1_UPSTREAM_ID = "facebook/esm2_t6_8M_UR50D";
export const STAGE1_MODEL_ID = "Xenova/esm2_t6_8M_UR50D";
export const STAGE1_LICENSE = "MIT";
export const STAGE1_DTYPE = "q8";
export const STAGE1_ONNX_BYTES = 8_061_966;
export const STAGE1_SIZE_MB = 8.06;
export const COMBINED_SIZE_MB = 159.7;

export const AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY";
export const AMINO_LIST = Object.freeze(AMINO_ACIDS.split(""));
export const MAX_AA_ENTROPY = Math.log2(AMINO_LIST.length); // log2(20) ≈ 4.321928 bits
export const MAX_VOCAB_ENTROPY = Math.log2(VOCAB_SIZE); // log2(33) ≈ 5.044394 bits

// Exact 33-token ESM-2 vocabulary in token-ID order from tokenizer.json
export const ESM_VOCAB = Object.freeze([
  "<cls>",
  "<pad>",
  "<eos>",
  "<unk>",
  "L",
  "A",
  "G",
  "V",
  "S",
  "E",
  "R",
  "T",
  "I",
  "D",
  "P",
  "K",
  "Q",
  "N",
  "F",
  "Y",
  "M",
  "H",
  "W",
  "C",
  "X",
  "B",
  "U",
  "Z",
  "O",
  ".",
  "-",
  "<null_1>",
  "<mask>",
]);

export const ESM_SPECIAL_TOKENS = new Set([
  "<cls>",
  "<pad>",
  "<eos>",
  "<unk>",
  "<null_1>",
  "<mask>",
]);
export const ESM_NON_CANONICAL_TOKENS = new Set(["X", "B", "U", "Z", "O", ".", "-"]);

export const AA_GROUPS = Object.freeze([
  { id: "hydrophobic", label: "Hydrophobic", short: "Hydro", members: ["A", "V", "I", "L", "M"] },
  { id: "aromatic", label: "Aromatic", short: "Arom", members: ["F", "W", "Y"] },
  { id: "polar", label: "Polar uncharged", short: "Polar", members: ["S", "T", "N", "Q", "C"] },
  { id: "positive", label: "Positive (basic)", short: "Basic", members: ["K", "R", "H"] },
  { id: "negative", label: "Negative (acidic)", short: "Acidic", members: ["D", "E"] },
  { id: "special", label: "Special (Gly / Pro)", short: "Spec", members: ["G", "P"] },
]);

export const AMINO_BY_GROUP = Object.freeze(AA_GROUPS.flatMap((g) => g.members));

export const AA_META = Object.freeze({
  A: Object.freeze({
    code: "A",
    code3: "Ala",
    name: "Alanine",
    group: "hydrophobic",
    hydropathy: 1.8,
    mw: 89.09,
    charge: 0,
  }),
  C: Object.freeze({
    code: "C",
    code3: "Cys",
    name: "Cysteine",
    group: "polar",
    hydropathy: 2.5,
    mw: 121.16,
    charge: 0,
  }),
  D: Object.freeze({
    code: "D",
    code3: "Asp",
    name: "Aspartate",
    group: "negative",
    hydropathy: -3.5,
    mw: 133.10,
    charge: -1,
  }),
  E: Object.freeze({
    code: "E",
    code3: "Glu",
    name: "Glutamate",
    group: "negative",
    hydropathy: -3.5,
    mw: 147.13,
    charge: -1,
  }),
  F: Object.freeze({
    code: "F",
    code3: "Phe",
    name: "Phenylalanine",
    group: "aromatic",
    hydropathy: 2.8,
    mw: 165.19,
    charge: 0,
  }),
  G: Object.freeze({
    code: "G",
    code3: "Gly",
    name: "Glycine",
    group: "special",
    hydropathy: -0.4,
    mw: 75.07,
    charge: 0,
  }),
  H: Object.freeze({
    code: "H",
    code3: "His",
    name: "Histidine",
    group: "positive",
    hydropathy: -3.2,
    mw: 155.16,
    charge: 0.1,
  }),
  I: Object.freeze({
    code: "I",
    code3: "Ile",
    name: "Isoleucine",
    group: "hydrophobic",
    hydropathy: 4.5,
    mw: 131.17,
    charge: 0,
  }),
  K: Object.freeze({
    code: "K",
    code3: "Lys",
    name: "Lysine",
    group: "positive",
    hydropathy: -3.9,
    mw: 146.19,
    charge: 1,
  }),
  L: Object.freeze({
    code: "L",
    code3: "Leu",
    name: "Leucine",
    group: "hydrophobic",
    hydropathy: 3.8,
    mw: 131.17,
    charge: 0,
  }),
  M: Object.freeze({
    code: "M",
    code3: "Met",
    name: "Methionine",
    group: "hydrophobic",
    hydropathy: 1.9,
    mw: 149.21,
    charge: 0,
  }),
  N: Object.freeze({
    code: "N",
    code3: "Asn",
    name: "Asparagine",
    group: "polar",
    hydropathy: -3.5,
    mw: 132.12,
    charge: 0,
  }),
  P: Object.freeze({
    code: "P",
    code3: "Pro",
    name: "Proline",
    group: "special",
    hydropathy: -1.6,
    mw: 115.13,
    charge: 0,
  }),
  Q: Object.freeze({
    code: "Q",
    code3: "Gln",
    name: "Glutamine",
    group: "polar",
    hydropathy: -3.5,
    mw: 146.15,
    charge: 0,
  }),
  R: Object.freeze({
    code: "R",
    code3: "Arg",
    name: "Arginine",
    group: "positive",
    hydropathy: -4.5,
    mw: 174.20,
    charge: 1,
  }),
  S: Object.freeze({
    code: "S",
    code3: "Ser",
    name: "Serine",
    group: "polar",
    hydropathy: -0.8,
    mw: 105.09,
    charge: 0,
  }),
  T: Object.freeze({
    code: "T",
    code3: "Thr",
    name: "Threonine",
    group: "polar",
    hydropathy: -0.7,
    mw: 119.12,
    charge: 0,
  }),
  V: Object.freeze({
    code: "V",
    code3: "Val",
    name: "Valine",
    group: "hydrophobic",
    hydropathy: 4.2,
    mw: 117.15,
    charge: 0,
  }),
  W: Object.freeze({
    code: "W",
    code3: "Trp",
    name: "Tryptophan",
    group: "aromatic",
    hydropathy: -0.9,
    mw: 204.23,
    charge: 0,
  }),
  Y: Object.freeze({
    code: "Y",
    code3: "Tyr",
    name: "Tyrosine",
    group: "aromatic",
    hydropathy: -1.3,
    mw: 181.19,
    charge: 0,
  }),
});

const WATER_MW_DA = 18.01528;

// Verified architectural scaling table from Xenova/esm2_* config.json files
export const ESM2_SCALING_TIERS = Object.freeze([
  Object.freeze({
    id: "esm2-8m",
    name: "ESM-2 t6 8M",
    hfId: "facebook/esm2_t6_8M_UR50D",
    onnxId: "Xenova/esm2_t6_8M_UR50D",
    layers: 6,
    heads: 20,
    hiddenSize: 320,
    intermediateSize: 1280,
    paramsM: 8,
    wasmQ8SizeMB: 8.06,
    maxPos: 1026,
    vocabSize: 33,
  }),
  Object.freeze({
    id: "esm2-35m",
    name: "ESM-2 t12 35M",
    hfId: "facebook/esm2_t12_35M_UR50D",
    onnxId: "Xenova/esm2_t12_35M_UR50D",
    layers: 12,
    heads: 20,
    hiddenSize: 480,
    intermediateSize: 1920,
    paramsM: 35,
    wasmQ8SizeMB: 35,
    maxPos: 1026,
    vocabSize: 33,
  }),
  Object.freeze({
    id: "esm2-150m",
    name: "ESM-2 t30 150M",
    hfId: UPSTREAM_MODEL_ID,
    onnxId: ONNX_MODEL_ID,
    layers: NUM_LAYERS,
    heads: NUM_HEADS,
    hiddenSize: HIDDEN_SIZE,
    intermediateSize: INTERMEDIATE_SIZE,
    paramsM: TOTAL_PARAMS_M,
    wasmQ8SizeMB: WASM_SIZE_MB,
    maxPos: MAX_POSITION_EMBEDDINGS,
    vocabSize: VOCAB_SIZE,
  }),
]);

export const ARCHITECTURE_STAGES = Object.freeze([
  Object.freeze({
    label: "33-Token Protein Tokenizer",
    detail:
      "WhitespaceSplit + single-residue vocab: <cls>(0), <pad>(1), <eos>(2), <unk>(3), 20 AAs, X/B/U/Z/O/./-, <mask>(32).",
  }),
  Object.freeze({
    label: "30-Layer Rotary Encoder",
    detail:
      "EsmForMaskedLM: 30 transformer layers, 20 attention heads, 640 hidden dim, 2560 FFN, 1026 max positions.",
  }),
  Object.freeze({
    label: "Masked-Marginal Logits",
    detail:
      "Extract [1, L, 33] logits at <mask> (32), compute 20-AA softmax, full-vocab Shannon entropy, and ΔLLR = ln P(mut) - ln P(wt).",
  }),
  Object.freeze({
    label: "Off-Main-Thread WASM q8",
    detail:
      "151.64 MB quantized ONNX executed sequentially in a dedicated Web Worker via FIFO opQueue + disposeEpoch.",
  }),
]);

// Canonical protein presets grounded in UniProt & the HF model card widget example
export const OVERVIEW_PRESETS = Object.freeze([
  Object.freeze({
    id: "hf-widget",
    label: "HF Card · Ubiquitin (D21)",
    uniprot: "P0CG48",
    note: "Exact facebook/esm2_t30_150M_UR50D model-card widget example with <mask> at Asp21 (D).",
    seq: "MQIFVKTLTGKTITLEVEPS<mask>TIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    truthAA: "D",
  }),
  Object.freeze({
    id: "hbb-e6v",
    label: "Hemoglobin β (E6)",
    uniprot: "P68871",
    note:
      "Mature human β-globin N-terminus (1–50) masking Glu6 (E), site of the classic sickle-cell E6V variant.",
    seq: "VHLTP<mask>EKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST",
    truthAA: "E",
  }),
  Object.freeze({
    id: "insulin-c7",
    label: "Insulin B-chain (C7 Disulfide)",
    uniprot: "P01308",
    note:
      "Human insulin B-chain masking Cys7 (C), which forms an essential inter-chain disulfide bridge to the A-chain.",
    seq: "FVNQHL<mask>GSHLVEALYLVCGERGFFYTPKT",
    truthAA: "C",
  }),
  Object.freeze({
    id: "gfp-syg",
    label: "GFP Chromophore (Y16 / Tyr66)",
    uniprot: "P42212",
    note:
      "Aequorea victoria GFP loop surrounding the SYG chromophore triad, masking central Tyr66 (Y).",
    seq: "GKLPVPWPTLVTTFS<mask>GVQCFSRYPDHMKQHDFFKSAMPE",
    truthAA: "Y",
  }),
  Object.freeze({
    id: "lysozyme-e35",
    label: "Lysozyme Catalytic Glu35",
    uniprot: "P00698",
    note:
      "Hen egg-white lysozyme active-site helix (residues 21–60), masking general acid/base catalyst Glu35 (E).",
    seq: "GYRGYSLGNWVCAAKF<mask>SNFNTQATNRNTDGSTDYGILQINSR",
    truthAA: "E",
  }),
  Object.freeze({
    id: "bpti-c14",
    label: "BPTI Disulfide Loop (C14)",
    uniprot: "P00974",
    note:
      "Bovine pancreatic trypsin inhibitor (1–38), masking C14 at the protease-binding canonical loop.",
    seq: "RPDFCLEPPYTGPC<mask>ARIIRYFYNAKAGLCQTFVYGG",
    truthAA: "K",
  }),
]);

export const BASICS_ACTIVE_SITES = Object.freeze([
  Object.freeze({
    id: "ubi-k48",
    label: "Ubiquitin · K48 Link vs Q49 Surface",
    seq: "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    sites: Object.freeze([
      { pos: 47, role: "Conserved K48 (polyubiquitin linkage)", kind: "active" },
      { pos: 74, role: "Conserved G75 (C-terminal tail)", kind: "active" },
      { pos: 48, role: "Surface Q49 (flanking loop)", kind: "flexible" },
      { pos: 18, role: "Surface P19 (turn flank)", kind: "flexible" },
    ]),
  }),
  Object.freeze({
    id: "ins-disulfide",
    label: "Insulin B · C7 & C19 Disulfides vs Surface",
    seq: "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
    sites: Object.freeze([
      { pos: 6, role: "Conserved C7 (inter-chain S-S)", kind: "active" },
      { pos: 18, role: "Conserved C19 (inter-chain S-S)", kind: "active" },
      { pos: 0, role: "N-terminal F1 (flexible end)", kind: "flexible" },
      { pos: 29, role: "C-terminal T30 (flexible end)", kind: "flexible" },
    ]),
  }),
  Object.freeze({
    id: "lyso-dyad",
    label: "Lysozyme · E35 & D52 Dyad vs Flanking",
    seq:
      "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
    sites: Object.freeze([
      { pos: 34, role: "Catalytic E35 (proton donor)", kind: "active" },
      { pos: 51, role: "Catalytic D52 (nucleophile stabilizer)", kind: "active" },
      { pos: 29, role: "C30 (buried disulfide)", kind: "active" },
      { pos: 44, role: "Surface R45 (solvent-exposed)", kind: "flexible" },
    ]),
  }),
]);

export const PRACTICAL_FASTA_PRESETS = Object.freeze({
  hbbE6V: Object.freeze({
    id: "hbbE6V",
    label: "Hemoglobin β (E6V Window)",
    format: "fasta",
    defaultStart: 0,
    defaultLength: 16,
    featuredMut: Object.freeze({ pos: 5, mut: "V", label: "E6V (Sickle-cell HbS)" }),
    content:
      ">sp|P68871|HBB_HUMAN Hemoglobin subunit beta (1-50)\nVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST",
  }),
  insulinB: Object.freeze({
    id: "insulinB",
    label: "Insulin B-chain (Disulfide)",
    format: "fasta",
    defaultStart: 2,
    defaultLength: 18,
    featuredMut: Object.freeze({ pos: 6, mut: "S", label: "C7S (Disulfide bond loss)" }),
    content: ">sp|P01308|INS_HUMAN Insulin B-chain (mature 1-30)\nFVNQHLCGSHLVEALYLVCGERGFFYTPKT",
  }),
  multiCsv: Object.freeze({
    id: "multiCsv",
    label: "Multi-Target Variant CSV (Ragged)",
    format: "csv",
    defaultStart: 0,
    defaultLength: 14,
    featuredMut: Object.freeze({ pos: 5, mut: "V", label: "E6V" }),
    content: [
      "target_id,gene,protein_sequence,clinical_note",
      'HBB_Nterm,HBB,VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST,"Position 6 E->V sickle-cell"',
      "INS_B,INS,FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
      "UBB_Nterm,UBB,MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQ,Conserved K6 & G10",
    ].join("\n"),
  }),
  gfpLoop: Object.freeze({
    id: "gfpLoop",
    label: "GFP Chromophore (SYG)",
    format: "fasta",
    defaultStart: 8,
    defaultLength: 16,
    featuredMut: Object.freeze({ pos: 15, mut: "A", label: "Y16A (Tyr66 ablation)" }),
    content:
      ">sp|P42212|GFP_AEQVI Chromophore loop (51-90)\nGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPE",
  }),
});

export const WILD_PROBE_GROUPS = Object.freeze([
  Object.freeze({
    id: "disulfide",
    title: "1. Cysteine Disulfide-Bond Conservation",
    description:
      "Inter- and intra-chain disulfide cysteines anchor tertiary folds; 150M penalizes C→S/C→A sharply.",
    probes: Object.freeze([
      Object.freeze({
        id: "ins-c7",
        label: "Insulin B C7 (Inter-chain S-S)",
        seq: "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
        pos: 6,
        mutAA: "S",
        expectedFeature: "Cysteine recovery & sharp C7S penalty",
      }),
      Object.freeze({
        id: "lyso-c30",
        label: "Lysozyme C30 (Core Disulfide)",
        seq:
          "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
        pos: 29,
        mutAA: "A",
        expectedFeature: "Buried C30–C115 disulfide bridge",
      }),
    ]),
  }),
  Object.freeze({
    id: "turns",
    title: "2. Glycine / Proline Backbone Turns",
    description:
      "Tight β-hairpins and collagen/helix kinks rely on Gly φ/ψ flexibility and Pro cis/trans rigidity.",
    probes: Object.freeze([
      Object.freeze({
        id: "ubi-g47",
        label: "Ubiquitin G47 (Tight β-turn)",
        seq: "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        pos: 46,
        mutAA: "W",
        expectedFeature: "Steric G47 turn conservation",
      }),
      Object.freeze({
        id: "hbb-p5",
        label: "Hemoglobin β P5 (Proline N-cap)",
        seq: "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST",
        pos: 4,
        mutAA: "G",
        expectedFeature: "Rigid Proline kink before Glu6",
      }),
    ]),
  }),
  Object.freeze({
    id: "noncanonical",
    title: "3. Non-Canonical Residues (U/O/X) & <unk> ID 3",
    description:
      "Vocabulary tokens U (Selenocysteine, ID 26) and X (ID 24) vs out-of-vocab symbols (*, J) mapped to <unk> (ID 3).",
    probes: Object.freeze([
      Object.freeze({
        id: "seleno-u",
        label: "GPX1 Selenocysteine U context",
        seq:
          "MCARLAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLUUGTTVRDYTQMNELQRRLGPRGLVVLGFPCNQFGHQENAKNEEILNSLKYVRPGGGFEPNFMLFEKCEVNGAGAHPLFAFLREALPAPSDDATALMTDPKLITWSPVCRNDVAWNFEKFLVGPDGVPLRRYSRRFQTIDIEPDIEALLSQGPSCA",
        pos: 46,
        mutAA: "C",
        expectedFeature: "Native U (ID 26) selenocysteine motif",
      }),
      Object.freeze({
        id: "unk-stop",
        label: "Out-of-vocab Stop/J → <unk> (ID 3)",
        seq: "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        rawTokenTest: "MQIFVKTLTG * KTIT J LEVEPS<mask>TIENVKAKIQ",
        pos: 20,
        mutAA: "A",
        expectedFeature: "Spaces around * and J emit <unk> (ID 3)",
      }),
    ]),
  }),
  Object.freeze({
    id: "truncation",
    title: "4. Context Truncation Sensitivity (max_position_embeddings: 1026)",
    description:
      "ESM-2 caps at 1026 tokens (<cls> + 1024 residues + <eos>). Sequences >1024 aa truncate trailing residues unless windowed.",
    probes: Object.freeze([
      Object.freeze({
        id: "near-limit",
        label: "Near-limit 1020-aa repeat (mask intact)",
        seq: `${"MQIFVKTLTGKTITLEVEPS".repeat(50)}DTIENVKAKIQ`,
        pos: 1005,
        mutAA: "A",
        expectedFeature: "1013 tokens ≤ 1026 (mask preserved)",
      }),
      Object.freeze({
        id: "over-limit",
        label: "Over-limit 1060-aa chain (mask past 1024)",
        seq: `${"MQIFVKTLTGKTITLEVEPS".repeat(52)}DTIENVKAKIQDKEGIPPDQ`,
        pos: 1035,
        mutAA: "A",
        expectedFeature: "1062 tokens > 1026 (clips past 1024 unless windowed)",
      }),
    ]),
  }),
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  Object.freeze({
    id: "hbb-e6v",
    label: "Hemoglobin β · E6V (Sickle-cell)",
    seq: "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST",
    pos: 5,
    mutAA: "V",
    note:
      "Compare 6-layer 8M vs 30-layer 150M on Glu6→Val (HbS): watch deeper context sharpen log-odds & calibration.",
  }),
  Object.freeze({
    id: "ins-c7s",
    label: "Insulin B · C7S (Disulfide loss)",
    seq: "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
    pos: 6,
    mutAA: "S",
    note:
      "Inter-chain disulfide Cys7→Ser: compare 8M vs 150M confidence in rescuing the conserved cysteine.",
  }),
  Object.freeze({
    id: "gfp-y16a",
    label: "GFP · Y16A (Chromophore Tyr66)",
    seq: "GKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPE",
    pos: 15,
    mutAA: "A",
    note: "SYG chromophore triad central Tyr→Ala: compare probability mass across aromatic F/Y/W.",
  }),
  Object.freeze({
    id: "ubi-k6p",
    label: "Ubiquitin · K6P (β-strand Proline)",
    seq: "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQ",
    pos: 5,
    mutAA: "P",
    note:
      "β1-strand Lys6→Proline breaker: measure 8M→150M Spearman rank correlation & KL divergence.",
  }),
  Object.freeze({
    id: "lyso-e35q",
    label: "Lysozyme · E35Q (Catalytic Acid)",
    seq: "GYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSR",
    pos: 16,
    mutAA: "Q",
    note:
      "Active-site Glu35→Gln isosteric charge ablation: 30-layer 150M sees long-range active-site context.",
  }),
]);

// ── Sequence, FASTA & RFC 4180 CSV Parsers ──────────────────────────────────

export function countMaskTokens(text) {
  const matches = String(text ?? "").match(/<mask>/gi);
  return matches ? matches.length : 0;
}

export function cleanSeq(raw) {
  return String(raw ?? "").toUpperCase().replace(/[^ACDEFGHIKLMNPQRSTVWY]/g, "");
}

/**
 * Parse a protein sequence or FASTA block, optionally preserving non-canonical tokens
 * (X, B, U, Z, O, ., -) and explicit <mask> position, and computing truncation at 1024 residues.
 */
export function parseProteinInput(
  raw,
  { maxResidues = MAX_RESIDUE_TOKENS, allowNonCanonical = false, maskPos = null } = {},
) {
  const text = String(raw ?? "");
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  let header = "";
  const bodyLines = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    if (trimmed.startsWith(">")) {
      if (!header) header = trimmed.slice(1).trim();
      continue;
    }
    bodyLines.push(trimmed);
  }

  const joined = bodyLines.join("");
  const maskMatch = /<mask>/i.exec(joined);
  const maskCount = countMaskTokens(joined);
  let hasExplicitMask = false;
  let explicitMaskPos = null;
  let cleaned = "";
  let droppedCount = 0;
  let nonCanonicalCount = 0;

  const isAllowed = (ch) => {
    if (AA_META[ch]) return true;
    if (allowNonCanonical && ESM_NON_CANONICAL_TOKENS.has(ch)) {
      nonCanonicalCount += 1;
      return true;
    }
    return false;
  };

  const cleanChunk = (chunk) => {
    const upper = chunk.replace(/\s+/g, "").toUpperCase();
    let out = "";
    for (let i = 0; i < upper.length; i++) {
      const ch = upper[i];
      if (isAllowed(ch)) out += ch;
      else droppedCount += 1;
    }
    return out;
  };

  if (maskMatch) {
    hasExplicitMask = true;
    const before = cleanChunk(joined.slice(0, maskMatch.index));
    const afterRaw = joined.slice(maskMatch.index + maskMatch[0].length).replace(/<mask>/gi, "");
    const after = cleanChunk(afterRaw);
    explicitMaskPos = before.length;
    cleaned = before + after;
  } else {
    cleaned = cleanChunk(joined);
  }

  const limit = Math.max(
    1,
    Number.isFinite(maxResidues) ? Math.floor(maxResidues) : MAX_RESIDUE_TOKENS,
  );
  const fullLength = cleaned.length;
  const truncated = fullLength > limit;
  const sequence = truncated ? cleaned.slice(0, limit) : cleaned;
  const maskDroppedByTruncation = hasExplicitMask && explicitMaskPos >= limit;

  let resolvedMaskPos = null;
  if (hasExplicitMask && !maskDroppedByTruncation && sequence.length > 0) {
    resolvedMaskPos = Math.min(explicitMaskPos, sequence.length - 1);
  } else if (!hasExplicitMask && sequence.length > 0 && Number.isFinite(maskPos)) {
    resolvedMaskPos = Math.max(0, Math.min(sequence.length - 1, Math.floor(maskPos)));
  }

  return {
    header,
    sequence,
    length: sequence.length,
    fullLength,
    maskPos: resolvedMaskPos,
    hasExplicitMask,
    maskCount,
    maskDroppedByTruncation,
    nonCanonicalCount,
    droppedCount,
    truncated,
  };
}

export function buildMaskedSequenceString(seq, pos, { insertMask = false } = {}) {
  const s = String(seq ?? "");
  if (!s && !insertMask) return "";
  const idx = Math.max(0, Math.min(insertMask ? s.length : s.length - 1, Math.floor(pos || 0)));
  if (insertMask) {
    return `${s.slice(0, idx)}${MASK_TOKEN}${s.slice(idx)}`;
  }
  return `${s.slice(0, idx)}${MASK_TOKEN}${s.slice(idx + 1)}`;
}

export function parseFastaRecords(raw, { maxRecords = 24, maxResidues = MAX_RESIDUE_TOKENS } = {}) {
  const lines = String(raw ?? "").replace(/\r\n?/g, "\n").split("\n");
  const records = [];
  let curHeader = "";
  let curSeq = [];

  const flush = () => {
    const joined = curSeq.join("");
    if (!joined) return;
    const parsed = parseProteinInput(joined, { maxResidues });
    if (parsed.sequence.length > 0) {
      records.push({
        id: curHeader
          ? curHeader.split(/[\s|]+/).filter(Boolean)[0] || `seq-${records.length + 1}`
          : `seq-${records.length + 1}`,
        header: curHeader || `Sequence ${records.length + 1}`,
        sequence: parsed.sequence,
        length: parsed.length,
        truncated: parsed.truncated,
        droppedCount: parsed.droppedCount,
      });
    }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    if (trimmed.startsWith(">")) {
      flush();
      if (records.length >= maxRecords) break;
      curHeader = trimmed.slice(1).trim();
      curSeq = [];
    } else {
      curSeq.push(trimmed);
    }
  }
  if (records.length < maxRecords) flush();
  return records;
}

/** RFC 4180 CSV parser supporting quoted fields, embedded commas/quotes/newlines, and ragged rows. */
export function parseCsvRows(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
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
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((cell) => String(cell).trim() !== ""));
}

export function normalizeCsvRow(row, width) {
  const out = new Array(width);
  for (let i = 0; i < width; i++) {
    out[i] = String(row?.[i] ?? "").trim();
  }
  return out;
}

const SEQ_COL_HINT_RE = /(?:seq|sequence|protein|peptide|fasta|aa)/i;
const ID_COL_HINT_RE = /^(?:id|target_id|protein_id|entry|gene|name)$/i;

export function inspectCsvTable(rawCsv) {
  const rawRows = parseCsvRows(rawCsv);
  if (rawRows.length < 2) {
    throw new Error("CSV must include a header row and at least one sequence row.");
  }
  let width = 0;
  for (const r of rawRows) {
    if (r.length > width) width = r.length;
  }
  const rawHeaders = normalizeCsvRow(rawRows[0], width);
  const headers = rawHeaders.map((h, idx) => h || `col_${idx + 1}`);
  const dataRows = rawRows.slice(1).map((r) => normalizeCsvRow(r, width));

  let bestIdx = 0;
  let bestScore = -Infinity;
  let idIdx = -1;

  for (let c = 0; c < width; c++) {
    const h = headers[c];
    if (idIdx < 0 && ID_COL_HINT_RE.test(h)) idIdx = c;
    let aaRateSum = 0;
    let totalLen = 0;
    for (const r of dataRows) {
      const val = String(r[c] ?? "").replace(/\s+/g, "").toUpperCase();
      if (!val) continue;
      let aaCount = 0;
      for (let k = 0; k < val.length; k++) {
        if (AA_META[val[k]]) aaCount += 1;
      }
      aaRateSum += aaCount / val.length;
      totalLen += val.length;
    }
    const hintBonus = SEQ_COL_HINT_RE.test(h) ? 50 : 0;
    const avgLen = totalLen / Math.max(1, dataRows.length);
    const avgAaRate = aaRateSum / Math.max(1, dataRows.length);
    const score = hintBonus + avgAaRate * 30 + Math.min(avgLen, 100) * 0.4;
    if (score > bestScore) {
      bestScore = score;
      bestIdx = c;
    }
  }

  return {
    headers,
    rows: dataRows,
    suggestedColIndex: bestIdx,
    idColIndex: idIdx,
  };
}

export function parseBatchScanInput(
  rawText,
  format = "fasta",
  { seqColIndex = null, maxRecords = 24, maxResidues = MAX_RESIDUE_TOKENS } = {},
) {
  const src = String(rawText ?? "").trim();
  if (!src) {
    throw new Error("Sequence input is empty.");
  }

  if (format === "csv") {
    const table = inspectCsvTable(src);
    const colIdx = seqColIndex != null && seqColIndex >= 0 && seqColIndex < table.headers.length
      ? seqColIndex
      : table.suggestedColIndex;
    const items = [];
    for (let i = 0; i < table.rows.length && items.length < maxRecords; i++) {
      const r = table.rows[i];
      const parsed = parseProteinInput(r[colIdx], { maxResidues });
      if (!parsed.sequence) continue;
      const id = table.idColIndex >= 0 && r[table.idColIndex]
        ? r[table.idColIndex]
        : `row-${i + 1}`;
      items.push({
        id,
        header: id,
        sequence: parsed.sequence,
        length: parsed.length,
        truncated: parsed.truncated,
        droppedCount: parsed.droppedCount,
      });
    }
    if (!items.length) {
      throw new Error(
        `CSV column "${table.headers[colIdx]}" contained no valid amino-acid sequences.`,
      );
    }
    return { format: "csv", items, selectedColName: table.headers[colIdx] };
  }

  if (format === "json") {
    let parsedJson;
    try {
      parsedJson = JSON.parse(src);
    } catch (err) {
      throw new Error(`Invalid JSON: ${err?.message ?? err}`);
    }
    const arr = Array.isArray(parsedJson)
      ? parsedJson
      : Array.isArray(parsedJson?.sequences)
      ? parsedJson.sequences
      : Array.isArray(parsedJson?.items)
      ? parsedJson.items
      : null;
    if (!arr) {
      throw new Error("JSON must be an array of sequence strings or { id, sequence } objects.");
    }
    const items = [];
    for (let i = 0; i < arr.length && items.length < maxRecords; i++) {
      const entry = arr[i];
      const rawSeq = typeof entry === "string"
        ? entry
        : String(entry?.sequence ?? entry?.seq ?? entry?.protein_sequence ?? "");
      const parsed = parseProteinInput(rawSeq, { maxResidues });
      if (!parsed.sequence) continue;
      const id = typeof entry === "object" && entry !== null
        ? String(entry.id ?? entry.name ?? entry.header ?? `seq-${i + 1}`)
        : `seq-${i + 1}`;
      items.push({
        id,
        header: id,
        sequence: parsed.sequence,
        length: parsed.length,
        truncated: parsed.truncated,
        droppedCount: parsed.droppedCount,
      });
    }
    if (!items.length) {
      throw new Error("JSON array contained no valid amino-acid sequences.");
    }
    return { format: "json", items };
  }

  const items = parseFastaRecords(src, { maxRecords, maxResidues });
  if (!items.length) {
    throw new Error(
      "No valid canonical amino acids (ACDEFGHIKLMNPQRSTVWY) found in FASTA/sequence input.",
    );
  }
  return { format: "fasta", items };
}

// ── Statistical, Log-Odds & Tokenization Diagnostics ────────────────────────

function extractProbVector(input) {
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    return Array.from(input, Number);
  }
  if (input && typeof input === "object") {
    return AMINO_LIST.map((aa) => Number(input[aa] ?? 0));
  }
  return [];
}

export function computeLlr(mutLogProb, wtLogProb) {
  if (!Number.isFinite(mutLogProb) || !Number.isFinite(wtLogProb)) return 0;
  return mutLogProb - wtLogProb;
}

export function computeLlrFromProbs(mutProb, wtProb, eps = 1e-12) {
  const m = Number.isFinite(mutProb) ? Math.max(mutProb, eps) : eps;
  const w = Number.isFinite(wtProb) ? Math.max(wtProb, eps) : eps;
  return computeLlr(Math.log(m), Math.log(w));
}

export function computeEntropy(probs) {
  const vals = extractProbVector(probs);
  if (!vals.length) return 0;
  let sum = 0;
  for (let i = 0; i < vals.length; i++) {
    const v = vals[i];
    if (Number.isFinite(v) && v > 0) sum += v;
  }
  if (sum <= 0) return 0;
  let h = 0;
  for (let i = 0; i < vals.length; i++) {
    const v = vals[i];
    if (Number.isFinite(v) && v > 0) {
      const p = v / sum;
      h -= p * Math.log2(p);
    }
  }
  return Math.max(0, h);
}

export function computeConservationIndex(probs) {
  const h = computeEntropy(probs);
  return Math.max(0, Math.min(1, 1 - h / MAX_AA_ENTROPY));
}

export function computeKlDivergence(pInput, qInput, { unit = "bits", eps = 1e-12 } = {}) {
  const pRaw = extractProbVector(pInput);
  const qRaw = extractProbVector(qInput);
  const n = Math.min(pRaw.length, qRaw.length);
  if (n === 0) return 0;

  let pSum = 0;
  let qSum = 0;
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(pRaw[i]) && pRaw[i] > 0) pSum += pRaw[i];
    if (Number.isFinite(qRaw[i]) && qRaw[i] > 0) qSum += qRaw[i];
  }
  if (pSum <= 0 || qSum <= 0) return 0;

  const logFn = unit === "nats" ? Math.log : Math.log2;
  let kl = 0;
  for (let i = 0; i < n; i++) {
    const pi = Number.isFinite(pRaw[i]) && pRaw[i] > 0 ? pRaw[i] / pSum : 0;
    if (pi <= 0) continue;
    const qi = Number.isFinite(qRaw[i]) && qRaw[i] > 0 ? qRaw[i] / qSum : 0;
    const denom = Math.max(qi, eps);
    kl += pi * logFn(pi / denom);
  }
  return Math.max(0, kl);
}

export function computePearson(xInput, yInput) {
  const xs = extractProbVector(xInput);
  const ys = extractProbVector(yInput);
  const n = Math.min(xs.length, ys.length);
  if (n < 2) return 0;

  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(xs[i]) || !Number.isFinite(ys[i])) return 0;
    mx += xs[i];
    my += ys[i];
  }
  mx /= n;
  my /= n;

  let num = 0;
  let dx2 = 0;
  let dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const denom = Math.sqrt(dx2 * dy2);
  if (denom <= 0) return 0;
  return Math.max(-1, Math.min(1, num / denom));
}

function averageRanks(values) {
  const indexed = values.map((v, idx) => ({ v, idx }));
  indexed.sort((a, b) => a.v - b.v);
  const ranks = new Array(values.length);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j++;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[indexed[k].idx] = avgRank;
    i = j + 1;
  }
  return ranks;
}

export function computeSpearman(xInput, yInput) {
  const xs = extractProbVector(xInput);
  const ys = extractProbVector(yInput);
  const n = Math.min(xs.length, ys.length);
  if (n < 2) return 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(xs[i]) || !Number.isFinite(ys[i])) return 0;
  }
  const rx = averageRanks(xs.slice(0, n));
  const ry = averageRanks(ys.slice(0, n));
  return computePearson(rx, ry);
}

export function classifyVariantEffect(llr, isWildType = false) {
  if (isWildType) {
    return { tier: "wild-type", label: "Wild-type reference", tone: "neutral" };
  }
  if (!Number.isFinite(llr)) {
    return { tier: "ambiguous", label: "Indeterminate", tone: "warn" };
  }
  if (llr >= 0) {
    return { tier: "favorable", label: "Favorable / Benign-leaning", tone: "good" };
  }
  if (llr >= -2.0) {
    return { tier: "tolerated", label: "Likely tolerated", tone: "neutral" };
  }
  if (llr >= -5.0) {
    return { tier: "ambiguous", label: "Moderate / Uncertain impact", tone: "warn" };
  }
  return { tier: "damaging", label: "Likely damaging (strong constraint)", tone: "bad" };
}

export function buildEsmTokenChips(rawTokens = []) {
  return (Array.isArray(rawTokens) ? rawTokens : []).map((t, index) => {
    const id = Number(t?.id ?? -1);
    const piece = String(t?.piece ?? ESM_VOCAB[id] ?? "<unk>");
    const isMask = id === MASK_TOKEN_ID || piece === MASK_TOKEN;
    const isUnknown = id === UNK_TOKEN_ID || piece === UNK_TOKEN;
    const isSpecial = !isMask && !isUnknown &&
      (id <= 2 || id === 31 || ESM_SPECIAL_TOKENS.has(piece));
    const isNonCanonical = ESM_NON_CANONICAL_TOKENS.has(piece);
    const isCanonicalAA = Boolean(AA_META[piece]);
    return {
      index,
      id,
      piece,
      isMask,
      isUnknown,
      isSpecial,
      isNonCanonical,
      isCanonicalAA,
    };
  });
}

export function computeEsmTokenDiagnostics(chips = []) {
  const list = Array.isArray(chips) ? chips : [];
  let specialCount = 0;
  let maskCount = 0;
  let unkCount = 0;
  let nonCanonicalCount = 0;
  let canonicalCount = 0;
  for (const c of list) {
    if (c.isMask) maskCount += 1;
    else if (c.isUnknown) unkCount += 1;
    else if (c.isSpecial) specialCount += 1;
    else if (c.isNonCanonical) nonCanonicalCount += 1;
    else if (c.isCanonicalAA) canonicalCount += 1;
  }
  return {
    tokenCount: list.length,
    specialCount,
    maskCount,
    unkCount,
    nonCanonicalCount,
    canonicalCount,
    exceedsContext: list.length > MAX_POSITION_EMBEDDINGS,
  };
}

export function computeDistributionMetrics(logitsSlice, vocabSize = VOCAB_SIZE) {
  const arr = Array.from(logitsSlice || [], Number);
  let nanCount = 0;
  let maxAll = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) {
      nanCount += 1;
    } else if (arr[i] > maxAll) {
      maxAll = arr[i];
    }
  }
  let fullEntropyBits = 0;
  if (Number.isFinite(maxAll) && arr.length > 0) {
    let sumExpAll = 0;
    for (let i = 0; i < arr.length; i++) {
      if (Number.isFinite(arr[i])) sumExpAll += Math.exp(arr[i] - maxAll);
    }
    if (sumExpAll > 0) {
      for (let i = 0; i < arr.length; i++) {
        if (!Number.isFinite(arr[i])) continue;
        const p = Math.exp(arr[i] - maxAll) / sumExpAll;
        if (p > 0) fullEntropyBits -= p * Math.log2(p);
      }
    }
  } else {
    fullEntropyBits = Number.NaN;
  }

  return {
    vocabChecked: Math.min(arr.length, vocabSize),
    nanCount,
    fullEntropyBits,
  };
}

export function computeSequenceProfile(rawSeq) {
  const { sequence } = parseProteinInput(rawSeq, { maxResidues: 10000 });
  const length = sequence.length;
  const groupCounts = {
    hydrophobic: 0,
    aromatic: 0,
    polar: 0,
    positive: 0,
    negative: 0,
    special: 0,
  };
  if (length === 0) {
    return { length: 0, mwDa: 0, mwKda: 0, netCharge: 0, gravy: 0, groupCounts };
  }
  let mwSum = 0;
  let chargeSum = 0;
  let hydroSum = 0;
  for (let i = 0; i < length; i++) {
    const meta = AA_META[sequence[i]];
    mwSum += meta.mw;
    chargeSum += meta.charge;
    hydroSum += meta.hydropathy;
    groupCounts[meta.group] += 1;
  }
  const mwDa = Math.max(0, mwSum - (length - 1) * WATER_MW_DA);
  return {
    length,
    mwDa: Number(mwDa.toFixed(2)),
    mwKda: Number((mwDa / 1000).toFixed(3)),
    netCharge: Number(chargeSum.toFixed(2)),
    gravy: Number((hydroSum / length).toFixed(3)),
    groupCounts,
  };
}

export function buildDmsMatrix(sequence, rows, aaOrder = AMINO_BY_GROUP) {
  let minLlr = Infinity;
  let maxLlr = -Infinity;
  let sumLlr = 0;
  let variantCount = 0;
  let nanCount = 0;
  let mostDamaging = null;
  let mostConserved = null;
  let mostVariable = null;

  const builtRows = (rows || []).map((row) => {
    const wt = row.wt || sequence[row.pos];
    const wtProb = Number(row.probs?.[wt] ?? 0);
    const wtLog = Number.isFinite(row.logProbs?.[wt])
      ? row.logProbs[wt]
      : Math.log(Math.max(wtProb, 1e-12));
    const entropy = computeEntropy(row.probs);
    const conservation = computeConservationIndex(row.probs);
    nanCount += Number(row.nanCount ?? 0);
    let rowMin = Infinity;
    let rowMax = -Infinity;
    let rowSum = 0;

    const cells = aaOrder.map((aa) => {
      const prob = Number(row.probs?.[aa] ?? 0);
      const isWt = aa === wt;
      const mutLog = Number.isFinite(row.logProbs?.[aa])
        ? row.logProbs[aa]
        : Math.log(Math.max(prob, 1e-12));
      const llr = isWt ? 0 : computeLlr(mutLog, wtLog);
      const effect = classifyVariantEffect(llr, isWt);

      if (!Number.isFinite(prob) || !Number.isFinite(llr)) nanCount += 1;

      if (!isWt) {
        if (llr < minLlr) minLlr = llr;
        if (llr > maxLlr) maxLlr = llr;
        if (llr < rowMin) rowMin = llr;
        if (llr > rowMax) rowMax = llr;
        rowSum += llr;
        sumLlr += llr;
        variantCount += 1;
        if (!mostDamaging || llr < mostDamaging.llr) {
          mostDamaging = {
            pos: row.pos,
            pos1: row.pos + 1,
            wt,
            mut: aa,
            variant: `${wt}${row.pos + 1}${aa}`,
            llr,
          };
        }
      }

      return {
        aa,
        prob,
        llr,
        isWt,
        tier: effect.tier,
        tierLabel: effect.label,
        tone: effect.tone,
      };
    });

    const summaryRow = {
      pos: row.pos,
      pos1: row.pos + 1,
      wt,
      wtProb,
      entropy,
      conservation,
      minLlr: Number.isFinite(rowMin) ? rowMin : 0,
      maxLlr: Number.isFinite(rowMax) ? rowMax : 0,
      meanLlr: rowSum / Math.max(1, aaOrder.length - 1),
      cells,
    };

    if (!mostConserved || entropy < mostConserved.entropy) {
      mostConserved = { pos: row.pos, pos1: row.pos + 1, wt, entropy, wtProb, conservation };
    }
    if (!mostVariable || entropy > mostVariable.entropy) {
      mostVariable = { pos: row.pos, pos1: row.pos + 1, wt, entropy, wtProb, conservation };
    }
    return summaryRow;
  });

  return {
    sequence,
    aaOrder: [...aaOrder],
    start: builtRows.length ? builtRows[0].pos : 0,
    length: builtRows.length,
    rows: builtRows,
    summary: {
      variantCount,
      nanCount,
      minLlr: Number.isFinite(minLlr) ? minLlr : 0,
      maxLlr: Number.isFinite(maxLlr) ? maxLlr : 0,
      meanLlr: variantCount > 0 ? sumLlr / variantCount : 0,
      mostDamaging,
      mostConserved,
      mostVariable,
    },
  };
}

/**
 * Compare Stage 1 (8M 6-layer) vs Stage 2 (150M 30-layer) 20-AA predictions and mutation LLR calibration.
 */
export function computeCapacityComparison({ seq, pos, mutAA, s1, s2 }) {
  const wt = seq?.[pos] || s2?.truth || s1?.truth || "A";
  const mut = AA_META[mutAA] ? mutAA : AMINO_LIST.find((a) => a !== wt) || "V";

  const p8 = s1?.probs || {};
  const lp8 = s1?.logProbs || {};
  const p150 = s2?.probs || {};
  const lp150 = s2?.logProbs || {};

  const wtProb8 = Number(p8[wt] ?? 0);
  const wtProb150 = Number(p150[wt] ?? 0);
  const mutProb8 = Number(p8[mut] ?? 0);
  const mutProb150 = Number(p150[mut] ?? 0);

  const llr8 = mut === wt
    ? 0
    : Number.isFinite(lp8[mut]) && Number.isFinite(lp8[wt])
    ? computeLlr(lp8[mut], lp8[wt])
    : computeLlrFromProbs(mutProb8, wtProb8);
  const llr150 = mut === wt
    ? 0
    : Number.isFinite(lp150[mut]) && Number.isFinite(lp150[wt])
    ? computeLlr(lp150[mut], lp150[wt])
    : computeLlrFromProbs(mutProb150, wtProb150);

  const entropy8 = computeEntropy(p8);
  const entropy150 = computeEntropy(p150);
  const klBits = computeKlDivergence(p150, p8, { unit: "bits" });
  const spearman = computeSpearman(p8, p150);
  const pearson = computePearson(p8, p150);

  let top1_8 = AMINO_LIST[0];
  let top1Prob_8 = -1;
  let top1_150 = AMINO_LIST[0];
  let top1Prob_150 = -1;
  let nanCount = Number(s1?.nanCount ?? 0) + Number(s2?.nanCount ?? 0);

  const rows = AMINO_LIST.map((aa) => {
    const prob8 = Number(p8[aa] ?? 0);
    const prob150 = Number(p150[aa] ?? 0);
    if (!Number.isFinite(prob8) || !Number.isFinite(prob150)) nanCount += 1;
    if (prob8 > top1Prob_8) {
      top1Prob_8 = prob8;
      top1_8 = aa;
    }
    if (prob150 > top1Prob_150) {
      top1Prob_150 = prob150;
      top1_150 = aa;
    }
    const rowLlr8 = aa === wt
      ? 0
      : Number.isFinite(lp8[aa]) && Number.isFinite(lp8[wt])
      ? computeLlr(lp8[aa], lp8[wt])
      : computeLlrFromProbs(prob8, wtProb8);
    const rowLlr150 = aa === wt
      ? 0
      : Number.isFinite(lp150[aa]) && Number.isFinite(lp150[wt])
      ? computeLlr(lp150[aa], lp150[wt])
      : computeLlrFromProbs(prob150, wtProb150);

    return {
      aa,
      isWt: aa === wt,
      isMut: aa === mut,
      prob8,
      prob150,
      probDelta: prob150 - prob8,
      llr8: rowLlr8,
      llr150: rowLlr150,
      llrDelta: rowLlr150 - rowLlr8,
    };
  });

  rows.sort((a, b) => b.prob150 - a.prob150);

  return {
    wt,
    mut,
    pos1: pos + 1,
    variant: `${wt}${pos + 1}${mut}`,
    wtProb8,
    wtProb150,
    wtProbDelta: wtProb150 - wtProb8,
    mutProb8,
    mutProb150,
    llr8,
    llr150,
    llrDelta: llr150 - llr8,
    entropy8,
    entropy150,
    entropyDelta: entropy150 - entropy8,
    klBits,
    spearman,
    pearson,
    top1_8,
    top1Prob_8,
    top1_150,
    top1Prob_150,
    top1Agree: top1_8 === top1_150,
    tier8: classifyVariantEffect(llr8, mut === wt),
    tier150: classifyVariantEffect(llr150, mut === wt),
    nanCount,
    rows,
  };
}

// ── OWASP Formula-Safe CSV, Markdown & JSON Exports ─────────────────────────

const FORMULA_TRIGGER_RE = /^[\t\r\n ]*[=+\-@\t\r]/;

export function csvCell(value) {
  const raw = String(value ?? "");
  const safe = FORMULA_TRIGGER_RE.test(raw) ? `'${raw}` : raw;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function formatExportCsv(rows = [], columns = []) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map((c) => csvCell(c)).join(",")];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => csvCell(row?.[c] ?? "")).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(payload, null, 2) + "\n";
}

function mdEscape(s) {
  return String(s ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
}

export function formatBatchMarkdownReport(matrix, meta = {}) {
  const bt = "`";
  const summary = matrix?.summary || {};
  const lines = [
    "# ESM-2 150M Deep Mutational Scanning (DMS) Variant Effect Report",
    "",
    `- **Upstream model:** ${bt}${UPSTREAM_MODEL_ID}${bt} (${MODEL_LICENSE_LABEL})`,
    `- **ONNX artifact:** ${bt}${ONNX_MODEL_ID}${bt} (${WASM_DTYPE}, ~${WASM_SIZE_MB} MB WASM)`,
    `- **Sequence header:** ${mdEscape(meta.header || "Custom sequence")} (${
      matrix?.length ?? 0
    } scanned positions, ${summary.variantCount ?? 0} variants)`,
    `- **LLR range:** [${Number(summary.minLlr ?? 0).toFixed(3)}, ${
      Number(summary.maxLlr ?? 0).toFixed(3)
    }] · **Most damaging:** ${
      summary.mostDamaging
        ? `${summary.mostDamaging.variant} (${summary.mostDamaging.llr.toFixed(3)})`
        : "–"
    } · **NaN count:** ${summary.nanCount ?? 0}`,
    "",
    "| Pos | WT | P(WT) | Entropy (bits) | Conservation | Mean LLR | Min LLR Variant |",
    "| ---: | :---: | ---: | ---: | ---: | ---: | :--- |",
  ];
  for (const r of matrix?.rows || []) {
    const worst = [...r.cells].filter((c) => !c.isWt).sort((a, b) => a.llr - b.llr)[0];
    lines.push(
      `| ${r.pos1} | ${bt}${r.wt}${bt} | ${(r.wtProb * 100).toFixed(1)}% | ${
        r.entropy.toFixed(3)
      } | ${(r.conservation * 100).toFixed(0)}% | ${r.meanLlr.toFixed(3)} | ${
        worst ? `${r.wt}${r.pos1}${worst.aa} (${worst.llr.toFixed(3)})` : "–"
      } |`,
    );
  }
  return lines.join("\n") + "\n";
}
