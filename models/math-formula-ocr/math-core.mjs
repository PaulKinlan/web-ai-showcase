// Pure, DOM-free core utilities for the Math-formula OCR 4-rung use-case ladder.
// Zero eval() / zero Function() — uses an explicit lexer + recursive-descent parser for safe
// LaTeX expression evaluation and 2D curve sampling.

export const SAMPLE_EQUATIONS = [
  {
    id: "quadratic",
    label: "Quadratic formula",
    src: "../sample-quadratic.png",
    hintLatex: "x = \\frac{-b \\pm \\sqrt{b^{2} - 4ac}}{2a}",
    topic: "Algebra",
  },
  {
    id: "pythagoras",
    label: "Pythagorean theorem",
    src: "../sample-pythagoras.png",
    hintLatex: "a^{2} + b^{2} = c^{2}",
    topic: "Geometry",
  },
  {
    id: "integral",
    label: "Definite integral",
    src: "../sample-integral.png",
    hintLatex: "\\int_{0}^{1} x^{2} \\, dx = \\frac{1}{3}",
    topic: "Calculus",
  },
  {
    id: "gauss",
    label: "Gauss sum",
    src: "../sample-gauss.png",
    hintLatex: "\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}",
    topic: "Series",
  },
];

// Normalized [x, y, w, h] crop boxes on the procedural multi-equation study sheet (880 x 640).
export const STUDY_SHEET_REGIONS = [
  {
    id: "quadratic",
    title: "Quadratic Formula",
    section: "1. Roots of ax² + bx + c = 0",
    sampleSrc: "../sample-quadratic.png",
    crop: { x: 0.04, y: 0.16, w: 0.44, h: 0.34 },
  },
  {
    id: "pythagoras",
    title: "Pythagorean Theorem",
    section: "2. Right Triangle Hypotenuse",
    sampleSrc: "../sample-pythagoras.png",
    crop: { x: 0.52, y: 0.16, w: 0.44, h: 0.34 },
  },
  {
    id: "integral",
    title: "Definite Integral of x²",
    section: "3. Area Under a Parabola",
    sampleSrc: "../sample-integral.png",
    crop: { x: 0.04, y: 0.56, w: 0.44, h: 0.36 },
  },
  {
    id: "gauss",
    title: "Arithmetic Series Sum",
    section: "4. Sum of First n Integers",
    sampleSrc: "../sample-gauss.png",
    crop: { x: 0.52, y: 0.56, w: 0.44, h: 0.36 },
  },
];

// Procedural Canvas 2D equation presets for the Wild rung (Equation Image -> Live 2D Plotter).
export const PLOT_PRESETS = [
  {
    id: "parabola",
    label: "y = x² − 2",
    latex: "y = x^{2} - 2",
    xMin: -5,
    xMax: 5,
    renderKind: "parabola",
  },
  {
    id: "sine",
    label: "y = sin(x)",
    latex: "y = \\sin(x)",
    xMin: -6.5,
    xMax: 6.5,
    renderKind: "sine",
  },
  {
    id: "fraction-parabola",
    label: "y = x²/4 − 1",
    latex: "y = \\frac{x^{2}}{4} - 1",
    xMin: -6,
    xMax: 6,
    renderKind: "fraction-parabola",
  },
  {
    id: "cosine-drift",
    label: "y = cos(x) + 0.5x",
    latex: "y = \\cos(x) + 0.5x",
    xMin: -6.5,
    xMax: 6.5,
    renderKind: "cosine-drift",
  },
  {
    id: "sqrt",
    label: "y = √(x + 4)",
    latex: "y = \\sqrt{x + 4}",
    xMin: -5,
    xMax: 8,
    renderKind: "sqrt",
  },
  {
    id: "bell",
    label: "y = 1 / (1 + x²)",
    latex: "y = \\frac{1}{1 + x^{2}}",
    xMin: -5,
    xMax: 5,
    renderKind: "lorentzian",
  },
];

const GREEK_COMMANDS = new Set([
  "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
  "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi",
  "varpi", "rho", "varrho", "sigma", "varsigma", "tau", "upsilon", "phi",
  "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda",
  "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
]);

const KNOWN_FUNCTIONS = new Set([
  "sin", "cos", "tan", "cot", "sec", "csc",
  "arcsin", "arccos", "arctan",
  "sinh", "cosh", "tanh",
  "ln", "log", "exp", "abs",
]);

/** Strip display/inline math delimiters emitted by Xenova/texify ($$...$$, \[...\], $...$, \(...\)). */
export function cleanLatexBody(raw) {
  let t = String(raw ?? "").trim();
  // Repeatedly strip outer paired delimiters if nested.
  let prev = null;
  while (t !== prev) {
    prev = t;
    t = t.replace(/^\$\$([\s\S]*?)\$\$$/, "$1").trim();
    t = t.replace(/^\\\[([\s\S]*?)\\\]$/, "$1").trim();
    t = t.replace(/^\$([\s\S]*?)\$$/, "$1").trim();
    t = t.replace(/^\\\(([\s\S]*?)\\\)$/, "$1").trim();
  }
  return t;
}

/**
 * Inspect a LaTeX expression and return cleaned body, structural badges, variables,
 * plottability flag, and human-readable summary.
 */
export function parseLatexMetadata(latex) {
  const raw = String(latex ?? "").trim();
  const body = cleanLatexBody(raw);

  const countMatches = (re) => (body.match(re) || []).length;

  const fractions = countMatches(/\\(?:d|t|c)?frac(?![A-Za-z])/g);
  const integrals = countMatches(/\\(?:i{1,3}nt|oint)(?![A-Za-z])/g);
  const summations = countMatches(/\\(?:sum|prod)(?![A-Za-z])/g);
  const roots = countMatches(/\\sqrt(?![A-Za-z])/g);
  const functions = countMatches(
    /\\(?:sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|sinh|cosh|tanh|ln|log|exp|lim)(?![A-Za-z])/g,
  );
  const powers = countMatches(/\^/g);
  const subscripts = countMatches(/_/g);
  const relations = countMatches(/(?:=|\\(?:pm|mp|le|leq|ge|geq|neq|approx|equiv)(?![A-Za-z]))/g);

  const greekMatches = [];
  for (const m of body.matchAll(/\\([A-Za-z]+)/g)) {
    if (GREEK_COMMANDS.has(m[1])) greekMatches.push(m[1]);
  }
  const uniqueGreek = [...new Set(greekMatches)];

  const badges = [];
  if (fractions > 0) badges.push({ id: "fraction", label: "Fraction", symbol: "a/b", count: fractions });
  if (integrals > 0) badges.push({ id: "integral", label: "Integral", symbol: "∫", count: integrals });
  if (summations > 0) badges.push({ id: "summation", label: "Summation", symbol: "∑", count: summations });
  if (roots > 0) badges.push({ id: "root", label: "Root", symbol: "√", count: roots });
  if (uniqueGreek.length > 0) {
    badges.push({
      id: "greek",
      label: `Greek (${uniqueGreek.slice(0, 3).join(", ")})`,
      symbol: "π",
      count: greekMatches.length,
    });
  }
  if (functions > 0) badges.push({ id: "function", label: "Trig / Log", symbol: "f(x)", count: functions });
  if (powers > 0) badges.push({ id: "power", label: "Power", symbol: "xⁿ", count: powers });
  if (subscripts > 0) badges.push({ id: "subscript", label: "Subscript", symbol: "xᵢ", count: subscripts });
  if (relations > 0) badges.push({ id: "relation", label: "Relation", symbol: "=", count: relations });

  // Extract single-letter Latin math variables outside LaTeX command names and differential dx / d x.
  const withoutCommands = body
    .replace(/\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{[^}]*\}/g, " ")
    .replace(/\\[A-Za-z]+/g, " ")
    .replace(integrals > 0 ? /\bd\s*([a-zA-Z])\b/g : /\bd([a-zA-Z])\b/g, "$1");
  const varSet = new Set();
  for (const m of withoutCommands.matchAll(/[A-Za-z]+/g)) {
    const word = m[0];
    if (KNOWN_FUNCTIONS.has(word.toLowerCase()) || word.toLowerCase() === "pi") continue;
    for (const ch of word) {
      varSet.add(ch);
    }
  }
  const variables = [...varSet];

  // Probe a small spread of x values to check whether the expression is safely plottable as y = f(x).
  let isPlottable = false;
  if (body.length > 0 && integrals === 0 && summations === 0) {
    for (const probeX of [-2, -0.5, 0.5, 1.5, 3]) {
      if (Number.isFinite(safeEvalLatexExpression(body, probeX))) {
        isPlottable = true;
        break;
      }
    }
  }

  const badgeNames = badges.map((b) => b.label.toLowerCase());
  const summaryParts = [];
  if (badgeNames.length > 0) summaryParts.push(badgeNames.join(", "));
  if (variables.length > 0) summaryParts.push(`variables: ${variables.join(", ")}`);
  const summary = summaryParts.length > 0 ? summaryParts.join(" · ") : "plain expression";

  return {
    raw,
    body,
    badges,
    greek: uniqueGreek,
    variables,
    counts: {
      fractions,
      integrals,
      summations,
      roots,
      greek: greekMatches.length,
      functions,
      powers,
      subscripts,
      relations,
    },
    isPlottable,
    summary,
  };
}

/**
 * Compile multiple recognized equations into a clean Markdown (.md) or LaTeX (.tex) document.
 * items: Array<{ title?: string, latex: string, note?: string }>
 * format: "md" | "tex"
 */
export function buildNoteExport(items, format = "md") {
  const list = Array.isArray(items)
    ? items
      .map((item, idx) => ({
        title: String(item?.title ?? "").trim() || `Equation ${idx + 1}`,
        latex: cleanLatexBody(item?.latex ?? ""),
        note: String(item?.note ?? "").trim(),
      }))
      .filter((item) => item.latex.length > 0)
    : [];

  const fmt = String(format || "md").toLowerCase();
  if (fmt === "tex" || fmt === "latex") {
    const lines = [
      "\\documentclass{article}",
      "\\usepackage{amsmath,amssymb}",
      "\\begin{document}",
      "\\section*{Recognised Equation Notes}",
      "",
    ];
    if (list.length === 0) {
      lines.push("% No equations added yet.");
    } else {
      for (const item of list) {
        const safeTitle = item.title.replace(/([%#$&_{}])/g, "\\$1");
        lines.push(`\\subsection*{${safeTitle}}`);
        if (item.note) {
          lines.push(item.note.replace(/([%#$&_{}])/g, "\\$1"));
          lines.push("");
        }
        lines.push("\\begin{equation}");
        lines.push(`  ${item.latex}`);
        lines.push("\\end{equation}");
        lines.push("");
      }
    }
    lines.push("\\end{document}");
    return lines.join("\n");
  }

  // Default: Markdown with $$...$$ display math blocks.
  const lines = ["# Recognised Equation Notes", ""];
  if (list.length === 0) {
    lines.push("_No equations recognised yet._");
  } else {
    list.forEach((item, idx) => {
      lines.push(`## ${idx + 1}. ${item.title}`);
      lines.push("");
      if (item.note) {
        lines.push(item.note);
        lines.push("");
      }
      lines.push("$$");
      lines.push(item.latex);
      lines.push("$$");
      lines.push("");
    });
  }
  return lines.join("\n").trimEnd() + "\n";
}

// ---------------------------------------------------------------------------
// Safe recursive-descent LaTeX arithmetic & algebra evaluator (NO eval / Function)
// ---------------------------------------------------------------------------

const MAX_TOKENS = 512;
const MAX_DEPTH = 64;

function stripBalancedWrapper(str, cmdName) {
  const needle = `\\${cmdName}`;
  let out = str;
  let guard = 0;
  while (out.includes(needle) && guard++ < 40) {
    const idx = out.indexOf(needle);
    let i = idx + needle.length;
    while (i < out.length && /\s/.test(out[i])) i++;
    if (out[i] !== "{") break;
    let depth = 1;
    let j = i + 1;
    while (j < out.length && depth > 0) {
      if (out[j] === "{") depth++;
      else if (out[j] === "}") depth--;
      j++;
    }
    if (depth !== 0) break;
    const inner = out.slice(i + 1, j - 1);
    out = out.slice(0, idx) + " " + inner + " " + out.slice(j);
  }
  return out;
}

/** Normalize LaTeX presentation noise and extract the RHS of `y = f(x)` / `f(x) = ...`. */
export function extractPlottableRHS(latex) {
  let s = cleanLatexBody(latex);
  if (!s) return "";

  // Strip presentation macros that do not alter numeric evaluation.
  for (const wrapper of ["mathrm", "mathbf", "mathit", "text", "operatorname", "mathcal", "boldsymbol"]) {
    s = stripBalancedWrapper(s, wrapper);
  }

  s = s
    .replace(/\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle)(?![A-Za-z])/g, " ")
    .replace(/\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|big|Big|bigg|Bigg)(?![A-Za-z])/g, " ")
    .replace(/\\(?:limits|nolimits|quad|qquad)(?![A-Za-z])/g, " ")
    .replace(/\\[,;:!\s]/g, " ")
    .replace(/\\(?:cdot|times|ast)(?![A-Za-z])/g, " * ")
    .replace(/\\div(?![A-Za-z])/g, " / ")
    .replace(/\\(?:lvert|rvert|vert)(?![A-Za-z])/g, "|")
    .replace(/[−–—]/g, "-")
    .replace(/[×·⋅]/g, "*")
    .replace(/÷/g, "/")
    .replace(/π/g, "\\pi ")
    .replace(/²/g, "^{2}")
    .replace(/³/g, "^{3}")
    .replace(/[,;]+\s*$/, "")
    .replace(/(?<=[^\d])\.\s*$/, "");

  // Expand bare single-character \frac shorthand like \frac12 -> \frac{1}{2}.
  s = s.replace(/\\(?:d|t|c)?frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])/g, "\\frac{$1}{$2}");
  // Also handle \frac{num}2 or \frac1{den}.
  s = s.replace(/\\(?:d|t|c)?frac\s*([0-9a-zA-Z])\s*\{/g, "\\frac{$1}{");

  // Handle equations containing '=' (e.g. y = x^2 - 2, f(x) = \sin(x), x^2 - 1 = y).
  if (s.includes("=")) {
    const parts = s.split("=").map((p) => p.trim());
    if (parts.length !== 2 || !parts[0] || !parts[1]) return "";
    const [lhs, rhs] = parts;
    const isDependentTarget = (side) =>
      /^(?:y|[fgh]\s*\(\s*x\s*\))$/i.test(side.replace(/\s+/g, ""));
    if (isDependentTarget(lhs)) {
      s = rhs;
    } else if (isDependentTarget(rhs)) {
      s = lhs;
    } else {
      // Non-y=f(x) equality such as a^2 + b^2 = c^2 or integral identity: keep both or fail honestly.
      // Check if one side is purely a constant/single target? No — reject non-function identities cleanly
      // unless LHS is a single output variable like `z`? Actually only `y` or `f(x)`/`g(x)`/`h(x)` is y=f(x).
      // Wait: if someone writes `f(x) = ...` it's already matched above. If `x^2 + y^2 = 1` or `a^2+b^2=c^2`,
      // returning "" prevents pretending an implicit relation is an explicit y = f(x).
      return "";
    }
  }

  return s.trim();
}

function tokenizeLatex(src) {
  const tokens = [];
  let i = 0;
  const n = src.length;

  while (i < n) {
    if (tokens.length > MAX_TOKENS) return null;
    const ch = src[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }

    // Number literal (integer or decimal).
    if ((ch >= "0" && ch <= "9") || (ch === "." && i + 1 < n && src[i + 1] >= "0" && src[i + 1] <= "9")) {
      let j = i;
      let seenDot = false;
      while (j < n) {
        const c = src[j];
        if (c >= "0" && c <= "9") j++;
        else if (c === "." && !seenDot) {
          seenDot = true;
          j++;
        } else break;
      }
      const val = Number(src.slice(i, j));
      if (!Number.isFinite(val)) return null;
      tokens.push({ type: "NUM", value: val });
      i = j;
      continue;
    }

    // LaTeX command starting with backslash.
    if (ch === "\\") {
      let j = i + 1;
      while (j < n && /[a-zA-Z]/.test(src[j])) j++;
      if (j === i + 1) return null;
      const cmd = src.slice(i + 1, j);
      if (cmd === "frac" || cmd === "dfrac" || cmd === "tfrac" || cmd === "cfrac") {
        tokens.push({ type: "CMD", value: "frac" });
      } else if (cmd === "sqrt") {
        tokens.push({ type: "CMD", value: "sqrt" });
      } else if (cmd === "pi") {
        tokens.push({ type: "CONST", value: "pi" });
      } else if (KNOWN_FUNCTIONS.has(cmd)) {
        tokens.push({ type: "FN", value: cmd });
      } else {
        // Unsupported LaTeX command (e.g. \int, \sum, \pm, \alpha) -> not directly numerically evaluable.
        return null;
      }
      i = j;
      continue;
    }

    // Bare ASCII words / variables.
    if (/[a-zA-Z]/.test(ch)) {
      let j = i;
      while (j < n && /[a-zA-Z]/.test(src[j])) j++;
      const word = src.slice(i, j);
      const lower = word.toLowerCase();
      if (KNOWN_FUNCTIONS.has(lower)) {
        tokens.push({ type: "FN", value: lower });
      } else if (lower === "sqrt") {
        tokens.push({ type: "CMD", value: "sqrt" });
      } else if (lower === "pi") {
        tokens.push({ type: "CONST", value: "pi" });
      } else {
        // Check common OCR space drop like "sinx", "cosx", "tanx", "lnx", "expx".
        let matchedPrefix = false;
        for (const fn of ["arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "sqrt", "sin", "cos", "tan", "cot", "sec", "csc", "exp", "log", "abs", "ln"]) {
          if (lower.startsWith(fn) && word.length > fn.length) {
            const rest = word.slice(fn.length);
            if (/^[xe]+$/i.test(rest)) {
              tokens.push({ type: fn === "sqrt" ? "CMD" : "FN", value: fn });
              for (const c of rest) {
                if (c === "e") tokens.push({ type: "CONST", value: "e" });
                else tokens.push({ type: "IDENT", value: c.toLowerCase() });
              }
              matchedPrefix = true;
              break;
            }
          }
        }
        if (!matchedPrefix) {
          // Split into individual single-letter identifiers/constants (e.g. "ex" -> e * x, "ac" -> a * c).
          for (const c of word) {
            if (c === "e") tokens.push({ type: "CONST", value: "e" });
            else if (c === "x" || c === "X") tokens.push({ type: "IDENT", value: "x" });
            else tokens.push({ type: "IDENT", value: c });
          }
        }
      }
      i = j;
      continue;
    }

    if (ch === "+" || ch === "-" || ch === "*" || ch === "/" || ch === "^") {
      tokens.push({ type: "OP", value: ch });
      i++;
      continue;
    }
    if (ch === "(") { tokens.push({ type: "LPAREN" }); i++; continue; }
    if (ch === ")") { tokens.push({ type: "RPAREN" }); i++; continue; }
    if (ch === "{") { tokens.push({ type: "LBRACE" }); i++; continue; }
    if (ch === "}") { tokens.push({ type: "RBRACE" }); i++; continue; }
    if (ch === "[") { tokens.push({ type: "LBRACK" }); i++; continue; }
    if (ch === "]") { tokens.push({ type: "RBRACK" }); i++; continue; }
    if (ch === "|") { tokens.push({ type: "BAR" }); i++; continue; }

    // Unrecognized symbol -> fail safely.
    return null;
  }

  return tokens;
}

function applyMathFn(name, v) {
  if (!Number.isFinite(v)) return NaN;
  switch (name) {
    case "sin": return Math.sin(v);
    case "cos": return Math.cos(v);
    case "tan": return Math.tan(v);
    case "cot": {
      const t = Math.tan(v);
      return t === 0 ? NaN : 1 / t;
    }
    case "sec": {
      const c = Math.cos(v);
      return Math.abs(c) < 1e-12 ? NaN : 1 / c;
    }
    case "csc": {
      const s = Math.sin(v);
      return Math.abs(s) < 1e-12 ? NaN : 1 / s;
    }
    case "arcsin": return Math.asin(v);
    case "arccos": return Math.acos(v);
    case "arctan": return Math.atan(v);
    case "sinh": return Math.sinh(v);
    case "cosh": return Math.cosh(v);
    case "tanh": return Math.tanh(v);
    case "ln": return v > 0 ? Math.log(v) : NaN;
    case "log": return v > 0 ? Math.log10(v) : NaN;
    case "exp": return Math.exp(v);
    case "abs": return Math.abs(v);
    default: return NaN;
  }
}

/**
 * Parse and validate a LaTeX expression without evaluating yet, or evaluate at xVal.
 * Returns { ok, value, rhs, error }.
 */
export function evaluateLatexDetailed(latex, xVal = 0) {
  if (typeof xVal !== "number" || !Number.isFinite(xVal)) {
    return { ok: false, value: NaN, rhs: "", error: "x must be a finite number" };
  }
  const rhs = extractPlottableRHS(latex);
  if (!rhs) {
    return {
      ok: false,
      value: NaN,
      rhs: "",
      error: "Expression is empty or not an explicit y = f(x) function.",
    };
  }
  const tokens = tokenizeLatex(rhs);
  if (!tokens || tokens.length === 0) {
    return {
      ok: false,
      value: NaN,
      rhs,
      error: "Contains symbols or LaTeX commands outside the supported real-function grammar.",
    };
  }

  // Check for free variables other than x before parsing so error messages are crystal clear.
  const freeVars = [...new Set(tokens.filter((t) => t.type === "IDENT" && t.value !== "x").map((t) => t.value))];
  if (freeVars.length > 0) {
    return {
      ok: false,
      value: NaN,
      rhs,
      error: `Contains free variable(s) other than x (${freeVars.join(", ")}) — cannot plot as y = f(x).`,
    };
  }

  let pos = 0;
  let depth = 0;
  let inAbs = 0;
  let parseError = null;

  const peek = () => tokens[pos] || null;
  const consume = () => tokens[pos++] || null;

  function fail(msg) {
    if (!parseError) parseError = msg;
    return NaN;
  }

  function enter() {
    depth++;
    if (depth > MAX_DEPTH) {
      fail("Expression nesting too deep.");
      return false;
    }
    return true;
  }
  function leave() {
    depth--;
  }

  function canStartImplicitFactor(tok) {
    if (!tok) return false;
    if (
      tok.type === "NUM" ||
      tok.type === "IDENT" ||
      tok.type === "CONST" ||
      tok.type === "FN" ||
      tok.type === "CMD" ||
      tok.type === "LPAREN" ||
      tok.type === "LBRACE"
    ) {
      return true;
    }
    // Opening '|' starts an abs factor only if we're not currently waiting to close an abs bar.
    if (tok.type === "BAR" && inAbs === 0) return true;
    return false;
  }

  function parseExpr() {
    if (!enter()) return NaN;
    let left = parseTerm();
    while (!parseError) {
      const tok = peek();
      if (tok && tok.type === "OP" && (tok.value === "+" || tok.value === "-")) {
        consume();
        const right = parseTerm();
        left = tok.value === "+" ? left + right : left - right;
      } else {
        break;
      }
    }
    leave();
    return left;
  }

  function parseTerm() {
    if (!enter()) return NaN;
    let left = parseUnary();
    while (!parseError) {
      const tok = peek();
      if (tok && tok.type === "OP" && (tok.value === "*" || tok.value === "/")) {
        consume();
        const right = parseUnary();
        if (tok.value === "*") {
          left = left * right;
        } else {
          left = right === 0 ? NaN : left / right;
        }
      } else if (canStartImplicitFactor(tok)) {
        const right = parsePower();
        left = left * right;
      } else {
        break;
      }
    }
    leave();
    return left;
  }

  function parseUnary() {
    if (!enter()) return NaN;
    const tok = peek();
    if (tok && tok.type === "OP" && tok.value === "+") {
      consume();
      const v = parseUnary();
      leave();
      return v;
    }
    if (tok && tok.type === "OP" && tok.value === "-") {
      consume();
      const v = -parseUnary();
      leave();
      return v;
    }
    const v = parsePower();
    leave();
    return v;
  }

  function parseExponent() {
    if (!enter()) return NaN;
    const tok = peek();
    let v;
    if (tok && tok.type === "LBRACE") {
      consume();
      v = parseExpr();
      if (peek()?.type !== "RBRACE") {
        leave();
        return fail("Expected closing '}' in exponent.");
      }
      consume();
    } else {
      v = parseUnary();
    }
    leave();
    return v;
  }

  function parsePower() {
    if (!enter()) return NaN;
    let base = parsePrimary();
    const tok = peek();
    if (!parseError && tok && tok.type === "OP" && tok.value === "^") {
      consume();
      const exp = parseExponent();
      base = Math.pow(base, exp);
    }
    leave();
    return base;
  }

  function parseLatexArg() {
    if (!enter()) return NaN;
    const tok = peek();
    if (!tok) {
      leave();
      return fail("Unexpected end of expression inside LaTeX command argument.");
    }
    let v;
    if (tok.type === "LBRACE") {
      consume();
      v = parseExpr();
      if (peek()?.type !== "RBRACE") {
        leave();
        return fail("Expected closing '}' for LaTeX command argument.");
      }
      consume();
    } else if (tok.type === "LPAREN") {
      consume();
      v = parseExpr();
      if (peek()?.type !== "RPAREN") {
        leave();
        return fail("Expected closing ')' for argument.");
      }
      consume();
    } else {
      v = parsePrimary();
    }
    leave();
    return v;
  }

  // Bare function argument without explicit parens, e.g. \sin x, \sin 2x, \sin \pi x, \sin x^2.
  function parseFunctionBareArg() {
    if (!enter()) return NaN;
    let val = parseUnary();
    while (!parseError && canStartImplicitFactor(peek())) {
      const next = peek();
      // Do not greedily swallow another function call like `\sin x \cos x`? Wait:
      // `\sin x \cos x` should mean `sin(x) * cos(x)`, NOT `sin(x * cos(x))`!
      if (next.type === "FN" || next.type === "LPAREN") break;
      val = val * parsePower();
    }
    leave();
    return val;
  }

  function parseFunctionCall(fnName) {
    if (!enter()) return NaN;
    let pow = null;
    if (peek()?.type === "OP" && peek().value === "^") {
      consume();
      pow = parseExponent();
    }
    let arg;
    const tok = peek();
    if (!tok) {
      leave();
      return fail(`Missing argument for ${fnName}.`);
    }
    if (tok.type === "LPAREN") {
      consume();
      arg = parseExpr();
      if (peek()?.type !== "RPAREN") {
        leave();
        return fail(`Expected ')' after ${fnName}(...).`);
      }
      consume();
    } else if (tok.type === "LBRACE") {
      consume();
      arg = parseExpr();
      if (peek()?.type !== "RBRACE") {
        leave();
        return fail(`Expected '}' after ${fnName}{...}.`);
      }
      consume();
    } else {
      arg = parseFunctionBareArg();
    }
    let out = applyMathFn(fnName, arg);
    if (pow !== null) {
      out = Math.pow(out, pow);
    }
    leave();
    return out;
  }

  function parsePrimary() {
    if (!enter()) return NaN;
    const tok = peek();
    if (!tok) {
      leave();
      return fail("Unexpected end of expression.");
    }

    if (tok.type === "NUM") {
      consume();
      leave();
      return tok.value;
    }
    if (tok.type === "CONST") {
      consume();
      leave();
      return tok.value === "pi" ? Math.PI : Math.E;
    }
    if (tok.type === "IDENT") {
      consume();
      leave();
      return tok.value === "x" ? xVal : fail(`Unknown variable '${tok.value}'.`);
    }
    if (tok.type === "FN") {
      consume();
      const v = parseFunctionCall(tok.value);
      leave();
      return v;
    }
    if (tok.type === "CMD") {
      consume();
      if (tok.value === "frac") {
        const num = parseLatexArg();
        const den = parseLatexArg();
        leave();
        return den === 0 ? NaN : num / den;
      }
      if (tok.value === "sqrt") {
        let degree = 2;
        if (peek()?.type === "LBRACK") {
          consume();
          degree = parseExpr();
          if (peek()?.type !== "RBRACK") {
            leave();
            return fail("Expected ']' in \\sqrt[n]{...}.");
          }
          consume();
        }
        const inner = parseLatexArg();
        leave();
        if (!Number.isFinite(degree) || degree === 0 || !Number.isFinite(inner)) return NaN;
        if (degree === 2) return inner < 0 ? NaN : Math.sqrt(inner);
        if (inner < 0 && Number.isInteger(degree) && Math.abs(degree) % 2 === 1) {
          return -Math.pow(-inner, 1 / degree);
        }
        return inner < 0 ? NaN : Math.pow(inner, 1 / degree);
      }
      leave();
      return fail(`Unsupported command \\${tok.value}.`);
    }
    if (tok.type === "LPAREN") {
      consume();
      const v = parseExpr();
      if (peek()?.type !== "RPAREN") {
        leave();
        return fail("Expected closing ')'.");
      }
      consume();
      leave();
      return v;
    }
    if (tok.type === "LBRACE") {
      consume();
      const v = parseExpr();
      if (peek()?.type !== "RBRACE") {
        leave();
        return fail("Expected closing '}'.");
      }
      consume();
      leave();
      return v;
    }
    if (tok.type === "BAR") {
      consume();
      inAbs++;
      const v = parseExpr();
      inAbs--;
      if (peek()?.type !== "BAR") {
        leave();
        return fail("Expected closing '|'.");
      }
      consume();
      leave();
      return Math.abs(v);
    }

    leave();
    return fail(`Unexpected token '${tok.value || tok.type}'.`);
  }

  const value = parseExpr();
  if (!parseError && pos < tokens.length) {
    fail("Unexpected trailing tokens in expression.");
  }

  if (parseError) {
    return { ok: false, value: NaN, rhs, error: parseError };
  }
  const finite = Number.isFinite(value);
  return { ok: true, value: finite ? value : NaN, rhs, error: null };
}

/**
 * Safely evaluate a LaTeX expression y = f(x) at xVal using a pure recursive-descent parser.
 * Returns a finite number or NaN if invalid / outside domain. Never uses eval() or Function().
 */
export function safeEvalLatexExpression(latex, xVal = 0) {
  const res = evaluateLatexDetailed(latex, xVal);
  return res.ok && Number.isFinite(res.value) ? res.value : NaN;
}

/**
 * Sample finite [x, y] curve segments across [xMin, xMax] for 2D Canvas plotting.
 * Splits segments across NaN domain gaps and vertical asymptotes so no spurious jump lines are drawn.
 * Returns Array<Array<[number, number]>>.
 */
export function sampleCurvePoints(latex, xMin = -6, xMax = 6, steps = 240) {
  const lo = Number(xMin);
  const hi = Number(xMax);
  const count = Math.max(2, Math.min(2000, Math.floor(Number(steps) || 240)));
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) return [];

  const Y_CLAMP = 1e4;
  const rawSamples = [];
  for (let i = 0; i <= count; i++) {
    const x = lo + ((hi - lo) * i) / count;
    const y = safeEvalLatexExpression(latex, x);
    if (Number.isFinite(y) && Math.abs(y) <= Y_CLAMP) {
      rawSamples.push([x, y]);
    } else {
      rawSamples.push(null);
    }
  }

  // Estimate a robust vertical scale so asymptote sign-flips (like 1/x or tan(x)) split cleanly.
  const finiteYs = rawSamples.filter(Boolean).map((p) => p[1]).sort((a, b) => a - b);
  if (finiteYs.length === 0) return [];
  const p10 = finiteYs[Math.floor(finiteYs.length * 0.1)];
  const p90 = finiteYs[Math.floor(finiteYs.length * 0.9)];
  const spread = Math.max(10, (p90 - p10) * 4);

  const segments = [];
  let current = [];
  let prev = null;

  for (const pt of rawSamples) {
    if (!pt) {
      if (current.length > 0) {
        segments.push(current);
        current = [];
      }
      prev = null;
      continue;
    }
    if (prev && Math.abs(pt[1] - prev[1]) > spread && Math.sign(pt[1]) !== Math.sign(prev[1])) {
      // Asymptote jump across x-axis.
      if (current.length > 0) {
        segments.push(current);
        current = [];
      }
    }
    current.push(pt);
    prev = pt;
  }
  if (current.length > 0) segments.push(current);

  return segments;
}

/**
 * Build the Stage 2 prompt for the Multi-model Equation-to-Plain-English Math Tutor.
 * Designed for HuggingFaceTB/SmolLM2-135M-Instruct (ChatML messages + readable promptText).
 */
export function buildExplainPrompt(latex, options = {}) {
  const meta = parseLatexMetadata(latex);
  const body = meta.body || String(latex ?? "").trim();
  const level = options.level || "plain";

  const styleMap = {
    plain: "Explain in clear, plain English in 3 to 4 short sentences.",
    student: "Explain for a high-school student in 3 to 5 clear sentences, naming each variable.",
    intuitive: "Explain the core intuition in plain everyday language without jargon, in 3 to 4 sentences.",
    variables: "List what each variable or symbol represents, then summarize what the equation computes in 1 to 2 sentences.",
  };
  const styleLine = styleMap[level] || styleMap.plain;

  const system =
    "You are a helpful, concise math tutor. " +
    styleLine +
    " Name the formula if it is a famous theorem or identity, explain what the variables mean, and state what it computes. Stay concise and accurate.";

  const hintParts = [];
  if (meta.badges.length > 0) {
    hintParts.push(`Detected structures: ${meta.badges.map((b) => b.label).join(", ")}.`);
  }
  if (meta.variables.length > 0) {
    hintParts.push(`Symbols/variables: ${meta.variables.join(", ")}.`);
  }

  const user =
    `Explain this mathematical equation in plain English:\n` +
    `LaTeX: ${body}\n` +
    (hintParts.length > 0 ? `${hintParts.join(" ")}\n` : "") +
    `Explanation:`;

  const messages = [
    { role: "system", content: system },
    { role: "user", content: user },
  ];

  const promptText = `System: ${system}\n\nUser: ${user}`;

  return { system, user, messages, promptText, metadata: meta };
}
