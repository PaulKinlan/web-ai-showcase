// First-party zero-person procedural Canvas inspection plates for /showcases/omni-desk/.
// Pure deterministic 2D Canvas drawings using rgb()/rgba() palette strings (zero raw hex literals,
// zero external photos, zero people) so the default starter and 1080x720 thumbnail are 100% first-party.

export const PLATE_WIDTH = 840;
export const PLATE_HEIGHT = 540;

function drawRoundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/**
 * Render a crisp first-party zero-person Field Station Inspection Board onto a 2D Canvas.
 * Contains high-contrast labeled gauges, quarterly bar chart, and optical solar telemetry module
 * that Gemma 4 E2B's vision encoder can inspect accurately.
 */
export function renderProceduralPlate(ctx, plateId = "station-board", width = PLATE_WIDTH, height = PLATE_HEIGHT) {
  ctx.save();
  ctx.clearRect(0, 0, width, height);

  if (plateId === "circuit-diagram") {
    renderOpticalSensorPlate(ctx, width, height);
    ctx.restore();
    return;
  }

  // Default: "station-board" — Alpine Solar & Weather Field Station Telemetry Board
  ctx.fillStyle = "rgb(246 244 238)";
  ctx.fillRect(0, 0, width, height);

  // Subtle architectural grid
  ctx.strokeStyle = "rgba(25, 24, 22, 0.06)";
  ctx.lineWidth = 1;
  for (let gx = 40; gx < width; gx += 40) {
    ctx.beginPath();
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, height);
    ctx.stroke();
  }
  for (let gy = 40; gy < height; gy += 40) {
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(width, gy);
    ctx.stroke();
  }

  // Header band
  drawRoundedRect(ctx, 28, 24, width - 56, 74, 12);
  ctx.fillStyle = "rgb(27 32 48)";
  ctx.fill();

  ctx.fillStyle = "rgb(249 248 244)";
  ctx.font = "700 26px system-ui, -apple-system, sans-serif";
  ctx.fillText("ALPINE SOLAR STATION B-07", 50, 62);
  ctx.fillStyle = "rgb(186 202 232)";
  ctx.font = "500 15px ui-monospace, Menlo, monospace";
  ctx.fillText("FIELD INSPECTION PLATE · ELEV 2,410 M · ZERO-PERSON TELEMETRY", 50, 84);

  // Status pill on right of header
  drawRoundedRect(ctx, width - 224, 42, 174, 38, 8);
  ctx.fillStyle = "rgb(21 108 50)";
  ctx.fill();
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.font = "700 15px ui-monospace, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("STATUS: NOMINAL", width - 137, 66);
  ctx.textAlign = "left";

  // Top 3 KPI metric cards
  const metrics = [
    { label: "BATTERY CHARGE", value: "94%", sub: "48.6 V LiFePO4", accent: "rgb(21 108 50)" },
    { label: "SOLAR OUTPUT", value: "3.8 kW", sub: "ARRAY ANGLE 38°", accent: "rgb(63 53 232)" },
    { label: "PANEL TEMP", value: "18.4°C", sub: "ALERT LIMIT 45°C", accent: "rgb(180 83 9)" },
  ];
  const cardW = (width - 56 - 28) / 3;
  metrics.forEach((m, idx) => {
    const cx = 28 + idx * (cardW + 14);
    drawRoundedRect(ctx, cx, 116, cardW, 116, 10);
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.fill();
    ctx.strokeStyle = "rgb(212 206 196)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = m.accent;
    ctx.fillRect(cx + 16, 132, 46, 5);

    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = "600 13px ui-monospace, Menlo, monospace";
    ctx.fillText(m.label, cx + 16, 158);

    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = "700 34px system-ui, -apple-system, sans-serif";
    ctx.fillText(m.value, cx + 16, 198);

    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = "500 13px ui-monospace, Menlo, monospace";
    ctx.fillText(m.sub, cx + 16, 220);
  });

  // Bottom Left: Hourly Output Bar Chart
  drawRoundedRect(ctx, 28, 250, 476, 262, 10);
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fill();
  ctx.strokeStyle = "rgb(212 206 196)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = "700 17px system-ui, -apple-system, sans-serif";
  ctx.fillText("Hourly Solar Yield (kW)", 48, 282);
  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = "500 13px ui-monospace, Menlo, monospace";
  ctx.fillText("PEAK AT 13:00 (4.2 kW)", 306, 282);

  const bars = [
    { hr: "09h", kw: 1.8 },
    { hr: "10h", kw: 2.6 },
    { hr: "11h", kw: 3.4 },
    { hr: "12h", kw: 3.9 },
    { hr: "13h", kw: 4.2, peak: true },
    { hr: "14h", kw: 3.8 },
    { hr: "15h", kw: 2.9 },
  ];
  const chartBaseY = 468;
  const chartMaxH = 152;
  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(48, chartBaseY);
  ctx.lineTo(482, chartBaseY);
  ctx.stroke();

  bars.forEach((b, i) => {
    const bw = 42;
    const gap = 18;
    const bx = 58 + i * (bw + gap);
    const bh = Math.round((b.kw / 4.5) * chartMaxH);
    const by = chartBaseY - bh;

    drawRoundedRect(ctx, bx, by, bw, bh, 5);
    ctx.fillStyle = b.peak ? "rgb(63 53 232)" : "rgb(112 130 218)";
    ctx.fill();

    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = "700 13px ui-monospace, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillText(b.kw.toFixed(1), bx + bw / 2, by - 7);

    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = "600 13px ui-monospace, Menlo, monospace";
    ctx.fillText(b.hr, bx + bw / 2, chartBaseY + 22);
  });
  ctx.textAlign = "left";

  // Bottom Right: Maintenance Checklist & Wind Anemometer Schematic
  drawRoundedRect(ctx, 520, 250, width - 548, 262, 10);
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fill();
  ctx.strokeStyle = "rgb(212 206 196)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = "700 17px system-ui, -apple-system, sans-serif";
  ctx.fillText("Subsystem Check", 540, 282);

  const checks = [
    { name: "Inverter Bus A", state: "OK", color: "rgb(21 108 50)" },
    { name: "Anemometer 14 kt", state: "OK", color: "rgb(21 108 50)" },
    { name: "Relay Fuse F4", state: "CHECK", color: "rgb(180 83 9)" },
    { name: "Satellite Uplink", state: "OK", color: "rgb(21 108 50)" },
  ];
  checks.forEach((c, idx) => {
    const ry = 304 + idx * 46;
    drawRoundedRect(ctx, 540, ry, width - 588, 36, 6);
    ctx.fillStyle = "rgb(246 244 238)";
    ctx.fill();

    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = "600 14px system-ui, -apple-system, sans-serif";
    ctx.fillText(c.name, 554, ry + 23);

    drawRoundedRect(ctx, width - 122, ry + 6, 62, 24, 5);
    ctx.fillStyle = c.color;
    ctx.fill();
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.font = "700 12px ui-monospace, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillText(c.state, width - 91, ry + 22);
    ctx.textAlign = "left";
  });

  ctx.restore();
}

function renderOpticalSensorPlate(ctx, width, height) {
  ctx.fillStyle = "rgb(249 248 244)";
  ctx.fillRect(0, 0, width, height);

  drawRoundedRect(ctx, 28, 28, width - 56, height - 56, 12);
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fill();
  ctx.strokeStyle = "rgb(198 192 182)";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = "700 24px system-ui, -apple-system, sans-serif";
  ctx.fillText("SIGNAL PIPELINE SCHEMATIC · NODE REV 4", 54, 76);

  const nodes = [
    { x: 64, y: 170, w: 170, h: 120, title: "VISION ENC", sub: "FP16 · 187 MB", fill: "rgb(63 53 232)" },
    { x: 64, y: 330, w: 170, h: 120, title: "AUDIO ENC", sub: "Q2F16 · 92 MB", fill: "rgb(21 108 50)" },
    { x: 334, y: 245, w: 185, h: 130, title: "TOKEN FUSION", sub: "280 IMG + 750 AUD", fill: "rgb(27 32 48)" },
    { x: 604, y: 245, w: 172, h: 130, title: "GEMMA 4 DEC", sub: "Q2F16 · WEBGPU", fill: "rgb(180 83 9)" },
  ];

  ctx.strokeStyle = "rgb(87 83 78)";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(234, 230); ctx.lineTo(334, 290);
  ctx.moveTo(234, 390); ctx.lineTo(334, 330);
  ctx.moveTo(519, 310); ctx.lineTo(604, 310);
  ctx.stroke();

  for (const n of nodes) {
    drawRoundedRect(ctx, n.x, n.y, n.w, n.h, 10);
    ctx.fillStyle = n.fill;
    ctx.fill();
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.font = "700 18px ui-monospace, Menlo, monospace";
    ctx.fillText(n.title, n.x + 18, n.y + 52);
    ctx.font = "500 14px ui-monospace, Menlo, monospace";
    ctx.fillText(n.sub, n.x + 18, n.y + 84);
  }
}
