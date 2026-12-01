// Neural RL Policy Sandbox — Canonical Gym Hopper-v3 6-DOF Articulated Physics,
// Decision Transformer Sequence Buffer, and OWASP-Safe Trajectory Exporters.
//
// Model constants grounded directly in:
//   - onnx-community/decision-transformer-gym-hopper-expert (rev 338299d6ed3f8f03ce0608696f268d607817169c)
//   - edbeeching/decision-transformer-gym-hopper-expert README normalization vectors
//   - Farama Gymnasium hopper.xml / hopper_v4.py geometry and reward equations

export const MODEL_ID = "onnx-community/decision-transformer-gym-hopper-expert";
export const MODEL_REVISION = "338299d6ed3f8f03ce0608696f268d607817169c";
export const MODEL_DTYPE = "fp32";
export const MODEL_ONNX_BYTES = 4598259;
export const MODEL_CONFIG_BYTES = 940;
export const MODEL_TOTAL_BYTES = MODEL_ONNX_BYTES + MODEL_CONFIG_BYTES; // 4,599,199 B
export const MODEL_SIZE_MB = 4.6; // decimal MB (10^6 bytes)

export const STATE_DIM = 11;
export const ACT_DIM = 3;
export const CONTEXT_K = 20;
export const MAX_EP_LEN = 1000;
export const RTG_SCALE = 1000.0;

// Exact D4RL Hopper-v3 expert normalization constants from edbeeching/decision-transformer-gym-hopper-expert
export const STATE_MEAN = Object.freeze([
  1.3490015,
  -0.11208222,
  -0.5506444,
  -0.13188992,
  -0.00378754,
  2.6071432,
  0.02322114,
  -0.01626922,
  -0.06840388,
  -0.05183131,
  0.04272673,
]);

export const STATE_STD = Object.freeze([
  0.15980862,
  0.0446214,
  0.14307782,
  0.17629202,
  0.5912333,
  0.5899924,
  1.5405099,
  0.8152689,
  2.0173461,
  2.4107876,
  5.8440027,
]);

export const JOINT_LIMITS = Object.freeze({
  thigh: Object.freeze([-150 * Math.PI / 180, 0]),
  leg: Object.freeze([-150 * Math.PI / 180, 0]),
  foot: Object.freeze([-45 * Math.PI / 180, 45 * Math.PI / 180]),
});

export const HOPPER_GEOM = Object.freeze({
  torsoHalfLen: 0.2,
  torsoRadius: 0.05,
  thighLen: 0.45,
  thighRadius: 0.05,
  legLen: 0.5,
  legRadius: 0.04,
  footHeelX: -0.13,
  footToeX: 0.26,
  footComX: 0.065,
  footRadius: 0.06,
  gear: 200.0,
  armature: 1.0,
  jointDamping: 1.0,
  dtSub: 0.002,
  frameSkip: 4,
  dtStep: 0.008,
  healthyMinZ: 0.7,
  healthyMaxAngle: 0.2,
  ctrlCostWeight: 1e-3,
  baseGravity: 9.81,
  baseFootFriction: 2.0,
  baseBodyFriction: 0.9,
});

// Capsule masses & planar inertias (density = 1000 kg/m^3, matching MuJoCo inertiafromgeom="true")
const MASSES = Object.freeze([3.665, 4.058, 2.781, 5.316]);
const INERTIAS = Object.freeze([0.053, 0.073, 0.060, 0.080]);

export const POLICY_PRESETS = Object.freeze([
  Object.freeze({
    id: "expert",
    label: "Expert Sprint",
    rtg: 3600,
    wind: 0,
    gravity: 1.0,
    friction: 1.0,
    description: "Canonical D4RL Hopper-v3 expert return target (RTG 3,600) on standard Earth gravity.",
  }),
  Object.freeze({
    id: "cruise",
    label: "Balanced Cruise",
    rtg: 1800,
    wind: 0,
    gravity: 1.0,
    friction: 1.0,
    description: "Mid-range return conditioning (RTG 1,800) with moderate joint actuation.",
  }),
  Object.freeze({
    id: "low",
    label: "Cautious Low-RTG",
    rtg: 600,
    wind: 0,
    gravity: 1.0,
    friction: 1.0,
    description: "Low return target (RTG 600) demonstrating slower, conservative joint torques.",
  }),
  Object.freeze({
    id: "headwind",
    label: "Headwind Test",
    rtg: 3600,
    wind: -14,
    gravity: 1.0,
    friction: 1.0,
    description: "Expert policy fighting a steady -14 N opposing headwind gust on the torso.",
  }),
  Object.freeze({
    id: "lunar",
    label: "Low-G Bounds",
    rtg: 3600,
    wind: 0,
    gravity: 0.65,
    friction: 1.0,
    description: "Reduced 0.65x gravity showcasing longer ballistic flight arcs and landing recovery.",
  }),
  Object.freeze({
    id: "slick",
    label: "Slick Floor",
    rtg: 3600,
    wind: 0,
    gravity: 1.0,
    friction: 0.45,
    description: "Low 0.45x floor friction exposing toe slip during push-off.",
  }),
]);

export function getPolicyPreset(id) {
  return POLICY_PRESETS.find((p) => p.id === id) || POLICY_PRESETS[0];
}

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Deterministic PRNG (Mulberry32) for reproducible initial pose jitter. */
export function createSeededRng(seed = 42) {
  let a = (Number(seed) >>> 0) ^ 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Normalize an 11-D raw Hopper observation with exact D4RL expert mean/std. */
export function normalizeState(rawState, out = new Float32Array(STATE_DIM)) {
  for (let i = 0; i < STATE_DIM; i++) {
    out[i] = (rawState[i] - STATE_MEAN[i]) / STATE_STD[i];
  }
  return out;
}

/** Rotate local (lx, lz) by angle phi around +y (clockwise in +x right, +z up). */
function rotY(phi, lx, lz) {
  const c = Math.cos(phi);
  const s = Math.sin(phi);
  return [lx * c + lz * s, -lx * s + lz * c];
}

/**
 * Compute exact forward kinematics for all Hopper joints, link CoMs, and contact endpoints
 * given generalized coordinates q = [x, z, q_torso, q_thigh, q_leg, q_foot].
 */
export function computeHopperKinematics(q) {
  const [x, z, q2, q3, q4, q5] = q;
  const phi0 = q2;
  const phi1 = q2 - q3;
  const phi2 = phi1 - q4;
  const phi3 = phi2 - q5;

  const vTorsoTop = rotY(phi0, 0, HOPPER_GEOM.torsoHalfLen);
  const vHip = rotY(phi0, 0, -HOPPER_GEOM.torsoHalfLen);
  const vThighCom = rotY(phi1, 0, -HOPPER_GEOM.thighLen * 0.5);
  const vThighFull = rotY(phi1, 0, -HOPPER_GEOM.thighLen);
  const vLegCom = rotY(phi2, 0, -HOPPER_GEOM.legLen * 0.5);
  const vLegFull = rotY(phi2, 0, -HOPPER_GEOM.legLen);
  const vFootCom = rotY(phi3, HOPPER_GEOM.footComX, 0);
  const vFootHeel = rotY(phi3, HOPPER_GEOM.footHeelX, 0);
  const vFootToe = rotY(phi3, HOPPER_GEOM.footToeX, 0);

  const torsoCom = [x, z];
  const torsoTop = [x + vTorsoTop[0], z + vTorsoTop[1]];
  const hip = [x + vHip[0], z + vHip[1]];
  const thighCom = [hip[0] + vThighCom[0], hip[1] + vThighCom[1]];
  const knee = [hip[0] + vThighFull[0], hip[1] + vThighFull[1]];
  const legCom = [knee[0] + vLegCom[0], knee[1] + vLegCom[1]];
  const ankle = [knee[0] + vLegFull[0], knee[1] + vLegFull[1]];
  const footCom = [ankle[0] + vFootCom[0], ankle[1] + vFootCom[1]];
  const heel = [ankle[0] + vFootHeel[0], ankle[1] + vFootHeel[1]];
  const toe = [ankle[0] + vFootToe[0], ankle[1] + vFootToe[1]];

  return {
    phi: [phi0, phi1, phi2, phi3],
    vectors: {
      vTorsoTop,
      vHip,
      vThighCom,
      vThighFull,
      vLegCom,
      vLegFull,
      vFootCom,
      vFootHeel,
      vFootToe,
    },
    points: {
      torsoCom,
      torsoTop,
      hip,
      thighCom,
      knee,
      legCom,
      ankle,
      footCom,
      heel,
      toe,
    },
  };
}

/**
 * Solve symmetric positive-definite / well-conditioned 6x6 linear system M * x = b
 * via Gaussian elimination with partial pivoting (zero heap churn).
 */
function solve6x6(M, b, out) {
  const A = new Float64Array(42); // 6 rows x 7 cols
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) A[r * 7 + c] = M[r * 6 + c];
    A[r * 7 + 6] = b[r];
  }
  for (let col = 0; col < 6; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(A[col * 7 + col]);
    for (let r = col + 1; r < 6; r++) {
      const v = Math.abs(A[r * 7 + col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      for (let c = col; c < 7; c++) {
        const tmp = A[col * 7 + c];
        A[col * 7 + c] = A[pivotRow * 7 + c];
        A[pivotRow * 7 + c] = tmp;
      }
    }
    const diag = Math.abs(A[col * 7 + col]) < 1e-10 ? 1e-10 : A[col * 7 + col];
    for (let r = col + 1; r < 6; r++) {
      const factor = A[r * 7 + col] / diag;
      if (factor === 0) continue;
      for (let c = col + 1; c < 7; c++) {
        A[r * 7 + c] -= factor * A[col * 7 + c];
      }
    }
  }
  for (let r = 5; r >= 0; r--) {
    let sum = A[r * 7 + 6];
    for (let c = r + 1; c < 6; c++) sum -= A[r * 7 + c] * out[c];
    const diag = Math.abs(A[r * 7 + r]) < 1e-10 ? 1e-10 : A[r * 7 + r];
    out[r] = sum / diag;
  }
  return out;
}

/**
 * Compute exact 2x6 positional Jacobian rows (Jx, Jz) and centripetal drift (axDrift, azDrift)
 * for a point defined by a chain of body-frame vectors `segs = [[bodyIdx, vec], ...]`.
 */
function pointJacobianAndDrift(segs, phiDot) {
  const Jx = [1, 0, 0, 0, 0, 0];
  const Jz = [0, 1, 0, 0, 0, 0];
  let driftX = 0;
  let driftZ = 0;
  for (let i = 0; i < segs.length; i++) {
    const bodyIdx = segs[i][0];
    const vx = segs[i][1][0];
    const vz = segs[i][1][1];
    const dxdPhi = vz;
    const dzdPhi = -vx;
    // phi_b = q2 - sum_{j=3..b+2} q_j
    Jx[2] += dxdPhi;
    Jz[2] += dzdPhi;
    for (let j = 3; j <= bodyIdx + 2; j++) {
      Jx[j] -= dxdPhi;
      Jz[j] -= dzdPhi;
    }
    const w2 = phiDot[bodyIdx] * phiDot[bodyIdx];
    driftX -= vx * w2;
    driftZ -= vz * w2;
  }
  return { Jx, Jz, driftX, driftZ };
}

/**
 * Exact 6-DOF Articulated Planar Hopper Physics Engine.
 * Integrates M(q) q̈ + C(q, q̇) + G(q) = τ_act + τ_damp + τ_limit + J_c^T F_contact + F_wind.
 */
export class HopperPhysics {
  constructor(options = {}) {
    this.seed = options.seed ?? 42;
    this.windForce = options.windForce ?? 0; // N horizontal aerodynamic load on torso
    this.gravityScale = options.gravityScale ?? 1.0; // multiplier on 9.81 m/s^2
    this.frictionScale = options.frictionScale ?? 1.0; // multiplier on floor friction
    this.q = new Float64Array(6);
    this.qdot = new Float64Array(6);
    this.stepCount = 0;
    this.totalReward = 0;
    this.lastReward = 0;
    this.lastVx = 0;
    this.lastFootContact = { heelForce: 0, toeForce: 0, grounded: false };
    this.lastPerturbPulse = 0;
    this.healthy = true;
    this.tumbled = false;
    this.reset(this.seed);
  }

  reset(seed = this.seed) {
    this.seed = seed;
    const rng = createSeededRng(seed);
    const jitter = () => (rng() * 2 - 1) * 5e-3;
    this.q.set([
      jitter(),
      1.25 + jitter(),
      jitter(),
      jitter(),
      jitter(),
      jitter(),
    ]);
    this.qdot.set([
      jitter(),
      jitter(),
      jitter(),
      jitter(),
      jitter(),
      jitter(),
    ]);
    this.stepCount = 0;
    this.totalReward = 0;
    this.lastReward = 0;
    this.lastVx = 0;
    this.lastFootContact = { heelForce: 0, toeForce: 0, grounded: false };
    this.lastPerturbPulse = 0;
    this.healthy = true;
    this.tumbled = false;
    return this.getObservation();
  }

  setEnvironment({ windForce, gravityScale, frictionScale } = {}) {
    if (Number.isFinite(windForce)) this.windForce = clamp(windForce, -30, 30);
    if (Number.isFinite(gravityScale)) this.gravityScale = clamp(gravityScale, 0.4, 1.8);
    if (Number.isFinite(frictionScale)) this.frictionScale = clamp(frictionScale, 0.2, 2.2);
  }

  /** Apply an immediate lateral + pitch impulse mid-stride (1-Click Perturb Push). */
  applyPerturbPush(deltaVx = -1.8, deltaOmegaTorso = 0.85) {
    this.qdot[0] = clamp(this.qdot[0] + deltaVx, -10, 10);
    this.qdot[2] = clamp(this.qdot[2] + deltaOmegaTorso, -10, 10);
    this.lastPerturbPulse = 1.0;
  }

  /** Canonical 11-D Hopper-v3 observation vector (qpos[1..5] + clipped qvel[0..5]). */
  getObservation() {
    return new Float32Array([
      this.q[1],
      this.q[2],
      this.q[3],
      this.q[4],
      this.q[5],
      clamp(this.qdot[0], -10, 10),
      clamp(this.qdot[1], -10, 10),
      clamp(this.qdot[2], -10, 10),
      clamp(this.qdot[3], -10, 10),
      clamp(this.qdot[4], -10, 10),
      clamp(this.qdot[5], -10, 10),
    ]);
  }

  isHealthy() {
    const z = this.q[1];
    const angle = this.q[2];
    if (z <= HOPPER_GEOM.healthyMinZ) return false;
    if (Math.abs(angle) >= HOPPER_GEOM.healthyMaxAngle) return false;
    for (let i = 2; i < 6; i++) {
      if (!Number.isFinite(this.q[i]) || Math.abs(this.q[i]) > 100) return false;
    }
    return true;
  }

  /** Compute generalized acceleration q̈ = M(q)^-1 Q(q, q̇, a) for one physics evaluation. */
  _computeAcceleration(q, qdot, action, contactOut) {
    const kin = computeHopperKinematics(q);
    const { vTorsoTop, vHip, vThighCom, vThighFull, vLegCom, vLegFull, vFootCom, vFootHeel, vFootToe } =
      kin.vectors;
    const phiDot = [
      qdot[2],
      qdot[2] - qdot[3],
      qdot[2] - qdot[3] - qdot[4],
      qdot[2] - qdot[3] - qdot[4] - qdot[5],
    ];

    const M = new Float64Array(36);
    const Q = new Float64Array(6);

    // Joint armature from hopper.xml: armature="1" on thigh, leg, foot
    M[3 * 6 + 3] = HOPPER_GEOM.armature;
    M[4 * 6 + 4] = HOPPER_GEOM.armature;
    M[5 * 6 + 5] = HOPPER_GEOM.armature;

    const g = HOPPER_GEOM.baseGravity * this.gravityScale;

    const bodyChains = [
      [], // torso CoM
      [[0, vHip], [1, vThighCom]], // thigh CoM
      [[0, vHip], [1, vThighFull], [2, vLegCom]], // leg CoM
      [[0, vHip], [1, vThighFull], [2, vLegFull], [3, vFootCom]], // foot CoM
    ];

    for (let b = 0; b < 4; b++) {
      const m = MASSES[b];
      const I = INERTIAS[b];
      const { Jx, Jz, driftX, driftZ } = pointJacobianAndDrift(bodyChains[b], phiDot);

      // Rotational Jacobian row for phi_b
      const Jr = [0, 0, 1, 0, 0, 0];
      for (let j = 3; j <= b + 2; j++) Jr[j] = -1;

      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 6; c++) {
          M[r * 6 + c] += m * (Jx[r] * Jx[c] + Jz[r] * Jz[c]) + I * Jr[r] * Jr[c];
        }
        // Gravity + inertial centripetal terms
        Q[r] += Jz[r] * (-m * g) - m * (Jx[r] * driftX + Jz[r] * driftZ);
      }
    }

    // Wind force on torso CoM (+x horizontal)
    Q[0] += this.windForce;

    // 3-DOF Actuator torques + joint damping + soft-stiff joint limits
    const limits = [JOINT_LIMITS.thigh, JOINT_LIMITS.leg, JOINT_LIMITS.foot];
    const kLimit = 950.0;
    const cLimit = 35.0;
    for (let i = 0; i < 3; i++) {
      const idx = 3 + i;
      const act = clamp(Number(action[i]) || 0, -1, 1);
      Q[idx] += HOPPER_GEOM.gear * act - HOPPER_GEOM.jointDamping * qdot[idx];
      const [lo, hi] = limits[i];
      if (q[idx] < lo) {
        Q[idx] += kLimit * (lo - q[idx]) - cLimit * qdot[idx];
      } else if (q[idx] > hi) {
        Q[idx] += kLimit * (hi - q[idx]) - cLimit * qdot[idx];
      }
    }

    // Ground contacts (z = 0 plane) with MuJoCo-equivalent spring-damper + Coulomb friction
    const contacts = [
      {
        name: "heel",
        pt: kin.points.heel,
        radius: HOPPER_GEOM.footRadius,
        mu: HOPPER_GEOM.baseFootFriction * this.frictionScale,
        segs: [[0, vHip], [1, vThighFull], [2, vLegFull], [3, vFootHeel]],
      },
      {
        name: "toe",
        pt: kin.points.toe,
        radius: HOPPER_GEOM.footRadius,
        mu: HOPPER_GEOM.baseFootFriction * this.frictionScale,
        segs: [[0, vHip], [1, vThighFull], [2, vLegFull], [3, vFootToe]],
      },
      {
        name: "knee",
        pt: kin.points.knee,
        radius: HOPPER_GEOM.thighRadius,
        mu: HOPPER_GEOM.baseBodyFriction * this.frictionScale,
        segs: [[0, vHip], [1, vThighFull]],
      },
      {
        name: "hip",
        pt: kin.points.hip,
        radius: HOPPER_GEOM.torsoRadius,
        mu: HOPPER_GEOM.baseBodyFriction * this.frictionScale,
        segs: [[0, vHip]],
      },
      {
        name: "torsoTop",
        pt: kin.points.torsoTop,
        radius: HOPPER_GEOM.torsoRadius,
        mu: HOPPER_GEOM.baseBodyFriction * this.frictionScale,
        segs: [[0, vTorsoTop]],
      },
    ];

    const kNormal = 15500.0;
    const cNormal = 400.0;
    const cTangent = 720.0;
    let heelForce = 0;
    let toeForce = 0;

    for (let i = 0; i < contacts.length; i++) {
      const c = contacts[i];
      const pen = c.radius - c.pt[1];
      if (pen <= 0) continue;
      const { Jx, Jz } = pointJacobianAndDrift(c.segs, phiDot);
      let vx = 0;
      let vz = 0;
      for (let j = 0; j < 6; j++) {
        vx += Jx[j] * qdot[j];
        vz += Jz[j] * qdot[j];
      }
      const fn = Math.max(0, kNormal * pen - cNormal * vz);
      const ft = clamp(-cTangent * vx, -c.mu * fn, c.mu * fn);
      for (let j = 0; j < 6; j++) {
        Q[j] += Jx[j] * ft + Jz[j] * fn;
      }
      if (c.name === "heel") heelForce = fn;
      if (c.name === "toe") toeForce = fn;
    }

    if (contactOut) {
      contactOut.heelForce = heelForce;
      contactOut.toeForce = toeForce;
      contactOut.grounded = heelForce > 1 || toeForce > 1;
    }

    const qddot = new Float64Array(6);
    return solve6x6(M, Q, qddot);
  }

  /** Step one control interval (4 x 2ms = 8ms, matching Gym Hopper-v3 frame_skip=4). */
  step(action) {
    const a0 = clamp(Number(action[0]) || 0, -1, 1);
    const a1 = clamp(Number(action[1]) || 0, -1, 1);
    const a2 = clamp(Number(action[2]) || 0, -1, 1);
    const clampedAct = [a0, a1, a2];

    const xBefore = this.q[0];
    const dt = HOPPER_GEOM.dtSub;
    const contact = { heelForce: 0, toeForce: 0, grounded: false };
    const qMid = new Float64Array(6);
    const qdotMid = new Float64Array(6);

    for (let sub = 0; sub < HOPPER_GEOM.frameSkip; sub++) {
      // Midpoint RK2 integration for crisp stability at stiff floor contact
      const acc1 = this._computeAcceleration(this.q, this.qdot, clampedAct, null);
      for (let i = 0; i < 6; i++) {
        qMid[i] = this.q[i] + 0.5 * dt * this.qdot[i];
        qdotMid[i] = clamp(this.qdot[i] + 0.5 * dt * acc1[i], -25, 25);
      }
      const acc2 = this._computeAcceleration(qMid, qdotMid, clampedAct, contact);
      for (let i = 0; i < 6; i++) {
        this.q[i] += dt * qdotMid[i];
        this.qdot[i] = clamp(this.qdot[i] + dt * acc2[i], -25, 25);
      }
      // Hard safety clamp on torso floor penetration
      if (this.q[1] < 0.08) {
        this.q[1] = 0.08;
        if (this.qdot[1] < 0) this.qdot[1] = 0;
      }
    }

    const xAfter = this.q[0];
    const xVelocity = (xAfter - xBefore) / HOPPER_GEOM.dtStep;
    const ctrlCost = HOPPER_GEOM.ctrlCostWeight * (a0 * a0 + a1 * a1 + a2 * a2);
    const healthyNow = this.isHealthy();
    const healthyReward = healthyNow ? 1.0 : 0.0;
    const reward = xVelocity + healthyReward - ctrlCost;

    this.stepCount += 1;
    this.totalReward += reward;
    this.lastReward = reward;
    this.lastVx = xVelocity;
    this.lastFootContact = contact;
    this.healthy = healthyNow;
    this.tumbled = this.q[1] < 0.42 || Math.abs(this.q[2]) > 1.15;
    this.lastPerturbPulse = Math.max(0, this.lastPerturbPulse - 0.08);

    return {
      observation: this.getObservation(),
      reward,
      xPosition: xAfter,
      xVelocity,
      zHeight: this.q[1],
      torsoAngle: this.q[2],
      healthy: healthyNow,
      tumbled: this.tumbled,
      contact,
      stepCount: this.stepCount,
      totalReward: this.totalReward,
    };
  }

  getKinematics() {
    return computeHopperKinematics(this.q);
  }
}

/**
 * Causal K=20 Sequence Context Buffer for DecisionTransformerModel.
 * Produces exact left-padded [1, K, 11], [1, K, 3], [1, K, 1], [1, K] tensors
 * matching onnx-community/decision-transformer-gym-hopper-expert.
 */
export class TrajectoryBuffer {
  constructor(targetReturn = 3600, maxLength = CONTEXT_K) {
    this.maxLength = maxLength;
    this.targetReturn = targetReturn;
    this.reset(targetReturn);
  }

  reset(targetReturn = this.targetReturn) {
    this.targetReturn = Number(targetReturn) || 0;
    this.currentRtg = this.targetReturn;
    this.states = [];
    this.actions = [];
    this.rtgs = [];
    this.timesteps = [];
    this.rewards = [];
  }

  /** Update desired Target RTG dynamically mid-episode by shifting remaining RTG by the delta. */
  setTargetReturn(newTarget) {
    const next = clamp(Number(newTarget) || 0, 0, 6000);
    const delta = next - this.targetReturn;
    this.targetReturn = next;
    this.currentRtg = this.currentRtg + delta;
    if (this.rtgs.length > 0) {
      this.rtgs[this.rtgs.length - 1] = this.currentRtg;
    }
  }

  /** Push the current raw 11-D state prior to querying the Decision Transformer for its next action. */
  pushState(rawState, timestep) {
    const norm = normalizeState(rawState);
    this.states.push(norm);
    this.actions.push(new Float32Array(ACT_DIM)); // placeholder 0 action for current step
    this.rtgs.push(this.currentRtg);
    this.timesteps.push(clamp(Math.floor(timestep), 0, MAX_EP_LEN - 1));
    this.rewards.push(0);

    if (this.states.length > this.maxLength) {
      this.states.shift();
      this.actions.shift();
      this.rtgs.shift();
      this.timesteps.shift();
      this.rewards.shift();
    }
  }

  /** Commit the executed action and received step reward for the most recent slot. */
  commitActionAndReward(action, reward) {
    const lastIdx = this.actions.length - 1;
    if (lastIdx < 0) return;
    this.actions[lastIdx] = Float32Array.from([
      clamp(Number(action[0]) || 0, -1, 1),
      clamp(Number(action[1]) || 0, -1, 1),
      clamp(Number(action[2]) || 0, -1, 1),
    ]);
    this.rewards[lastIdx] = Number(reward) || 0;
    this.currentRtg -= this.rewards[lastIdx];
  }

  /** Build left-padded typed arrays for Decision Transformer ONNX/Transformers.js inference. */
  buildTensors() {
    const K = this.maxLength;
    const len = this.states.length;
    const pad = K - len;
    const states = new Float32Array(K * STATE_DIM);
    const actions = new Float32Array(K * ACT_DIM);
    const returnsToGo = new Float32Array(K);
    const timesteps = new BigInt64Array(K);
    const attentionMask = new Float32Array(K);

    for (let i = 0; i < len; i++) {
      const dst = pad + i;
      states.set(this.states[i], dst * STATE_DIM);
      actions.set(this.actions[i], dst * ACT_DIM);
      returnsToGo[dst] = this.rtgs[i] / RTG_SCALE;
      timesteps[dst] = BigInt(this.timesteps[i]);
      attentionMask[dst] = 1.0;
    }

    return {
      seqLen: K,
      activeLength: len,
      states,
      actions,
      returnsToGo,
      timesteps,
      attentionMask,
    };
  }
}

// ── Telemetry Summaries & OWASP-Safe Exports (CSV, SVG, JSON) ────────────────

/** Neutralize spreadsheet formula triggers (=, +, -, @, \t, \r) per OWASP CSV Injection guidance. */
export function sanitizeCsvCell(value) {
  const str = String(value ?? "");
  const trimmed = str.replace(/\r?\n/g, " ");
  const safe = /^[=+\-@\t\r]/.test(trimmed) ? `'${trimmed}` : trimmed;
  if (/[",]/.test(safe)) return `"${safe.replace(/"/g, '""')}"`;
  return safe;
}

export function sanitizeTextField(value) {
  const str = String(value ?? "").replace(/\r?\n/g, " ");
  return /^[=+\-@\t\r]/.test(str) ? `'${str}` : str;
}

/** Build an OWASP-safe CSV trajectory table from recorded episode frames. */
export function buildTrajectoryCsv(frames, meta = {}) {
  const header = [
    "step",
    "time_s",
    "policy_label",
    "target_rtg",
    "remaining_rtg",
    "x_m",
    "z_m",
    "torso_rad",
    "vx_mps",
    "vz_mps",
    "torque_thigh",
    "torque_leg",
    "torque_foot",
    "step_reward",
    "total_reward",
    "healthy",
    "infer_ms",
  ];
  const lines = [header.join(",")];
  const policyLabel = sanitizeCsvCell(meta.policyLabel || "Primary Policy");
  for (const f of frames || []) {
    lines.push(
      [
        Number(f.step ?? 0),
        (Number(f.step ?? 0) * HOPPER_GEOM.dtStep).toFixed(3),
        policyLabel,
        Number(f.targetRtg ?? meta.targetRtg ?? 0).toFixed(1),
        Number(f.remainingRtg ?? 0).toFixed(2),
        Number(f.x ?? 0).toFixed(4),
        Number(f.z ?? 0).toFixed(4),
        Number(f.torsoAngle ?? 0).toFixed(4),
        Number(f.vx ?? 0).toFixed(4),
        Number(f.vz ?? 0).toFixed(4),
        Number(f.torques?.[0] ?? 0).toFixed(5),
        Number(f.torques?.[1] ?? 0).toFixed(5),
        Number(f.torques?.[2] ?? 0).toFixed(5),
        Number(f.reward ?? 0).toFixed(4),
        Number(f.totalReward ?? 0).toFixed(3),
        f.healthy ? "true" : "false",
        Number(f.inferMs ?? 0).toFixed(2),
      ].join(","),
    );
  }
  return `${lines.join("\n")}\n`;
}

/** Compute concise summary statistics across an episode's recorded frames. */
export function computeEpisodeMetrics(frames) {
  if (!Array.isArray(frames) || frames.length === 0) {
    return {
      steps: 0,
      totalReward: 0,
      maxDistanceM: 0,
      meanVx: 0,
      peakVx: 0,
      meanHeightM: 1.25,
      healthyRatio: 1,
      meanInferMs: 0,
      nanCount: 0,
    };
  }
  let sumVx = 0;
  let peakVx = -Infinity;
  let sumZ = 0;
  let healthyCount = 0;
  let sumInfer = 0;
  let nanCount = 0;
  for (const f of frames) {
    const vx = Number(f.vx ?? 0);
    const z = Number(f.z ?? 0);
    const ms = Number(f.inferMs ?? 0);
    if (!Number.isFinite(vx) || !Number.isFinite(z)) nanCount += 1;
    sumVx += vx;
    if (vx > peakVx) peakVx = vx;
    sumZ += z;
    if (f.healthy) healthyCount += 1;
    sumInfer += ms;
  }
  const last = frames[frames.length - 1];
  return {
    steps: frames.length,
    totalReward: Number((last.totalReward ?? 0).toFixed(2)),
    maxDistanceM: Number((last.x ?? 0).toFixed(3)),
    meanVx: Number((sumVx / frames.length).toFixed(3)),
    peakVx: Number((peakVx === -Infinity ? 0 : peakVx).toFixed(3)),
    meanHeightM: Number((sumZ / frames.length).toFixed(3)),
    healthyRatio: Number((healthyCount / frames.length).toFixed(3)),
    meanInferMs: Number((sumInfer / frames.length).toFixed(2)),
    nanCount,
  };
}

/**
 * Generate a standalone, accessible SVG telemetry plot of Total Episodic Reward,
 * Forward Velocity (vx), and Height Stability (z) using modern rgb() colors (zero raw hex).
 */
export function buildTelemetrySvg(primaryFrames, { compareFrames = null, title = "Neural RL Policy Telemetry" } = {}) {
  const W = 760;
  const H = 340;
  const padL = 56;
  const padR = 24;
  const padT = 42;
  const padB = 42;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const frames = Array.isArray(primaryFrames) ? primaryFrames : [];
  const cmp = Array.isArray(compareFrames) && compareFrames.length > 0 ? compareFrames : null;
  const maxSteps = Math.max(2, frames.length, cmp ? cmp.length : 0);

  const rewardVals = [
    ...frames.map((f) => Number(f.totalReward ?? 0)),
    ...(cmp ? cmp.map((f) => Number(f.totalReward ?? 0)) : []),
  ];
  const minR = Math.min(0, ...rewardVals);
  const maxR = Math.max(10, ...rewardVals);

  const vxVals = frames.map((f) => Number(f.vx ?? 0));
  const minVx = Math.min(-1, ...vxVals);
  const maxVx = Math.max(3.5, ...vxVals);

  const mapX = (idx) => padL + (idx / Math.max(1, maxSteps - 1)) * plotW;
  const mapY = (val, lo, hi) => padT + plotH - ((val - lo) / Math.max(1e-6, hi - lo)) * plotH;

  const polylinePts = (list, getter, lo, hi) =>
    list.map((f, i) => `${mapX(i).toFixed(1)},${mapY(getter(f), lo, hi).toFixed(1)}`).join(" ");

  const safeTitle = String(title).replace(/[<>&"]/g, "");
  const rewardPath = frames.length > 1 ? polylinePts(frames, (f) => Number(f.totalReward ?? 0), minR, maxR) : "";
  const vxPath = frames.length > 1 ? polylinePts(frames, (f) => Number(f.vx ?? 0), minVx, maxVx) : "";
  const zPath = frames.length > 1 ? polylinePts(frames, (f) => Number(f.z ?? 1.25), 0.3, 2.0) : "";
  const cmpPath = cmp && cmp.length > 1 ? polylinePts(cmp, (f) => Number(f.totalReward ?? 0), minR, maxR) : "";

  const stats = computeEpisodeMetrics(frames);

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${safeTitle}">`,
    `  <title>${safeTitle}</title>`,
    `  <rect width="${W}" height="${H}" rx="12" fill="rgb(249 248 244)" stroke="rgb(226 221 211)" />`,
    `  <text x="${padL}" y="26" font-family="Georgia, serif" font-size="16" fill="rgb(25 24 22)">${safeTitle} (${stats.steps} steps · Return ${stats.totalReward.toFixed(1)})</text>`,
    `  <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="rgb(255 255 255)" stroke="rgb(226 221 211)" />`,
    `  <line x1="${padL}" y1="${mapY(0.7, 0.3, 2.0).toFixed(1)}" x2="${W - padR}" y2="${mapY(0.7, 0.3, 2.0).toFixed(1)}" stroke="rgb(180 35 24)" stroke-opacity="0.35" stroke-width="1" />`,
    rewardPath
      ? `  <polyline fill="none" stroke="rgb(63 53 232)" stroke-width="2.5" points="${rewardPath}" />`
      : "",
    cmpPath
      ? `  <polyline fill="none" stroke="rgb(138 90 0)" stroke-width="2" points="${cmpPath}" />`
      : "",
    vxPath
      ? `  <polyline fill="none" stroke="rgb(21 108 50)" stroke-width="1.8" points="${vxPath}" />`
      : "",
    zPath
      ? `  <polyline fill="none" stroke="rgb(180 35 24)" stroke-width="1.5" stroke-opacity="0.75" points="${zPath}" />`
      : "",
    `  <text x="${padL}" y="${H - 14}" font-family="ui-monospace, monospace" font-size="11" fill="rgb(87 83 78)">Indigo: Episodic Reward (${minR.toFixed(0)}..${maxR.toFixed(0)}) · Green: Velocity vx (${stats.meanVx.toFixed(2)} m/s avg) · Red: Height z (${stats.meanHeightM.toFixed(2)} m avg)${cmpPath ? " · Amber: Low-RTG Compare" : ""}</text>`,
    `</svg>`,
  ]
    .filter(Boolean)
    .join("\n");
}

/** Build structured JSON telemetry export with OWASP-safe metadata fields. */
export function buildTelemetryJson({
  presetId,
  targetRtg,
  compareActive,
  compareLowRtg = 600,
  environment = {},
  frames = [],
  compareFrames = [],
  diagnostics = {},
} = {}) {
  return JSON.stringify(
    {
      schema: "webai.rl-arcade-telemetry.v1",
      exportedAt: new Date().toISOString(),
      model: {
        id: MODEL_ID,
        revision: MODEL_REVISION,
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        contextK: CONTEXT_K,
        stateDim: STATE_DIM,
        actDim: ACT_DIM,
        rtgScale: RTG_SCALE,
        runtime: "Transformers.js 3.7.5 CPU WASM",
        licenseNote: "MIT upstream Decision Transformer (kzl/decision-transformer) / Apache-2.0 HF Transformers",
      },
      presetId: sanitizeTextField(presetId || "expert"),
      targetRtg: Number(targetRtg ?? 3600),
      compareActive: Boolean(compareActive),
      compareLowRtg: Number(compareLowRtg),
      environment: {
        windForceN: Number(environment.windForce ?? 0),
        gravityScale: Number(environment.gravityScale ?? 1.0),
        frictionScale: Number(environment.frictionScale ?? 1.0),
      },
      summary: computeEpisodeMetrics(frames),
      compareSummary: compareActive ? computeEpisodeMetrics(compareFrames) : null,
      diagnostics: {
        device: sanitizeTextField(diagnostics.device || "wasm"),
        loadMs: Number(diagnostics.loadMs ?? 0),
        lastInferMs: Number(diagnostics.lastInferMs ?? 0),
        nanCount: Number(diagnostics.nanCount ?? 0),
        perturbCount: Number(diagnostics.perturbCount ?? 0),
      },
      frames,
      compareFrames: compareActive ? compareFrames : undefined,
    },
    null,
    2,
  );
}
