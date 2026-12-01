// First-party zero-person procedural Canvas 2D dashcam & street-front scene generator.
// Every pixel is synthesized locally in-browser with rgb()/rgba() colors (zero raw hex,
// zero external assets, depictsPeople: false, depictsIdentifiablePerson: false).

/** Helper to draw a realistic 3/4 rear or straight-rear shaded sedan with crisp license plate. */
function drawRearSedan(ctx, { x, y, w, h, bodyTop, bodyBottom, plateText, plateBg, plateBar }) {
  ctx.save();
  // Ground contact shadow
  ctx.fillStyle = "rgba(15, 20, 28, 0.52)";
  ctx.beginPath();
  ctx.ellipse(x + w * 0.5, y + h * 0.95, w * 0.53, h * 0.1, 0, 0, Math.PI * 2);
  ctx.fill();

  // Rear tires with dark tread
  const tireW = w * 0.165;
  const tireH = h * 0.34;
  ctx.fillStyle = "rgb(18, 21, 27)";
  ctx.beginPath();
  ctx.roundRect(x + w * 0.05, y + h * 0.64, tireW, tireH, 7);
  ctx.roundRect(x + w * 0.785, y + h * 0.64, tireW, tireH, 7);
  ctx.fill();

  // Side mirrors
  ctx.fillStyle = bodyBottom;
  ctx.beginPath();
  ctx.roundRect(x + w * 0.04, y + h * 0.31, w * 0.09, h * 0.08, 4);
  ctx.roundRect(x + w * 0.87, y + h * 0.31, w * 0.09, h * 0.08, 4);
  ctx.fill();

  // Upper cabin greenhouse
  const cabGrad = ctx.createLinearGradient(x, y, x, y + h * 0.48);
  cabGrad.addColorStop(0, bodyTop);
  cabGrad.addColorStop(1, bodyBottom);
  ctx.fillStyle = cabGrad;
  ctx.beginPath();
  ctx.moveTo(x + w * 0.11, y + h * 0.43);
  ctx.lineTo(x + w * 0.21, y + h * 0.05);
  ctx.quadraticCurveTo(x + w * 0.5, y - h * 0.01, x + w * 0.79, y + h * 0.05);
  ctx.lineTo(x + w * 0.89, y + h * 0.43);
  ctx.closePath();
  ctx.fill();

  // Rear windshield with sky reflection band
  const glassGrad = ctx.createLinearGradient(x, y + h * 0.08, x, y + h * 0.39);
  glassGrad.addColorStop(0, "rgb(52, 74, 98)");
  glassGrad.addColorStop(0.45, "rgb(120, 152, 184)");
  glassGrad.addColorStop(1, "rgb(34, 48, 66)");
  ctx.fillStyle = glassGrad;
  ctx.beginPath();
  ctx.moveTo(x + w * 0.16, y + h * 0.38);
  ctx.lineTo(x + w * 0.24, y + h * 0.11);
  ctx.lineTo(x + w * 0.76, y + h * 0.11);
  ctx.lineTo(x + w * 0.84, y + h * 0.38);
  ctx.closePath();
  ctx.fill();
  // Diagonal glass reflection highlight
  ctx.fillStyle = "rgba(235, 245, 255, 0.22)";
  ctx.beginPath();
  ctx.moveTo(x + w * 0.28, y + h * 0.12);
  ctx.lineTo(x + w * 0.43, y + h * 0.12);
  ctx.lineTo(x + w * 0.33, y + h * 0.37);
  ctx.lineTo(x + w * 0.2, y + h * 0.37);
  ctx.closePath();
  ctx.fill();

  // Main trunk / lower body with metallic vertical shading
  const bodyGrad = ctx.createLinearGradient(x, y + h * 0.38, x, y + h * 0.88);
  bodyGrad.addColorStop(0, bodyTop);
  bodyGrad.addColorStop(0.55, bodyBottom);
  bodyGrad.addColorStop(1, "rgb(28, 35, 48)");
  ctx.fillStyle = bodyGrad;
  ctx.beginPath();
  ctx.roundRect(x, y + h * 0.39, w, h * 0.47, [14, 14, 10, 10]);
  ctx.fill();

  // Trunk seam line & specular ridge
  ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x + w * 0.08, y + h * 0.42);
  ctx.lineTo(x + w * 0.92, y + h * 0.42);
  ctx.stroke();

  // Bumper valance & exhaust tips
  ctx.fillStyle = "rgb(31, 37, 46)";
  ctx.beginPath();
  ctx.roundRect(x + w * 0.02, y + h * 0.74, w * 0.96, h * 0.13, 6);
  ctx.fill();
  ctx.fillStyle = "rgb(148, 163, 184)";
  ctx.beginPath();
  ctx.arc(x + w * 0.18, y + h * 0.82, 5.5, 0, Math.PI * 2);
  ctx.arc(x + w * 0.82, y + h * 0.82, 5.5, 0, Math.PI * 2);
  ctx.fill();

  // Tail light clusters (red brake + amber turn + white reverse)
  const drawLamp = (lx) => {
    ctx.fillStyle = "rgb(185, 24, 24)";
    ctx.beginPath();
    ctx.roundRect(lx, y + h * 0.46, w * 0.19, h * 0.13, 5);
    ctx.fill();
    ctx.fillStyle = "rgb(248, 113, 113)";
    ctx.fillRect(lx + 4, y + h * 0.48, w * 0.12, h * 0.045);
    ctx.fillStyle = "rgb(251, 191, 36)";
    ctx.fillRect(lx + w * 0.125, y + h * 0.525, w * 0.05, h * 0.045);
  };
  drawLamp(x + w * 0.035);
  drawLamp(x + w * 0.775);

  // Recessed license plate pocket + crisp high-contrast license plate
  const pw = w * 0.42;
  const ph = h * 0.2;
  const px = x + (w - pw) * 0.5;
  const py = y + h * 0.51;
  ctx.fillStyle = "rgba(15, 23, 42, 0.35)";
  ctx.fillRect(px - 4, py - 3, pw + 8, ph + 6);
  ctx.fillStyle = plateBg || "rgb(248, 250, 252)";
  ctx.fillRect(px, py, pw, ph);
  ctx.strokeStyle = "rgb(30, 41, 59)";
  ctx.lineWidth = 2;
  ctx.strokeRect(px, py, pw, ph);
  if (plateBar) {
    ctx.fillStyle = plateBar;
    ctx.fillRect(px + 2, py + 2, pw - 4, Math.max(5, ph * 0.2));
  }
  ctx.fillStyle = "rgb(15, 23, 42)";
  ctx.font = `bold ${Math.round(ph * 0.58)}px "SF Mono", Menlo, monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(plateText, px + pw * 0.5, py + ph * (plateBar ? 0.62 : 0.53));
  ctx.restore();
}

/** Helper to draw a shaded commercial delivery van (rear 3/4 view) with plate + fleet text. */
function drawDeliveryVan(ctx, { x, y, w, h, plateText, fleetText }) {
  ctx.save();
  ctx.fillStyle = "rgba(15, 20, 28, 0.48)";
  ctx.beginPath();
  ctx.ellipse(x + w * 0.5, y + h * 0.96, w * 0.52, h * 0.08, 0, 0, Math.PI * 2);
  ctx.fill();

  // Tires
  ctx.fillStyle = "rgb(20, 24, 30)";
  ctx.beginPath();
  ctx.roundRect(x + w * 0.06, y + h * 0.74, w * 0.16, h * 0.24, 6);
  ctx.roundRect(x + w * 0.78, y + h * 0.74, w * 0.16, h * 0.24, 6);
  ctx.fill();

  // High-roof cargo box body
  const grad = ctx.createLinearGradient(x, y, x + w, y + h);
  grad.addColorStop(0, "rgb(244, 246, 249)");
  grad.addColorStop(0.7, "rgb(218, 224, 232)");
  grad.addColorStop(1, "rgb(188, 197, 209)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h * 0.84, [14, 14, 8, 8]);
  ctx.fill();
  ctx.strokeStyle = "rgb(138, 148, 162)";
  ctx.lineWidth = 2;
  ctx.stroke();

  // Split rear cargo doors seam
  ctx.strokeStyle = "rgb(120, 130, 145)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x + w * 0.5, y + h * 0.06);
  ctx.lineTo(x + w * 0.5, y + h * 0.76);
  ctx.stroke();

  // Rear twin windows
  ctx.fillStyle = "rgb(58, 72, 90)";
  ctx.beginPath();
  ctx.roundRect(x + w * 0.09, y + h * 0.1, w * 0.36, h * 0.24, 6);
  ctx.roundRect(x + w * 0.55, y + h * 0.1, w * 0.36, h * 0.24, 6);
  ctx.fill();

  // Fleet branding banner
  if (fleetText) {
    ctx.fillStyle = "rgb(30, 58, 138)";
    ctx.fillRect(x + w * 0.08, y + h * 0.39, w * 0.84, h * 0.14);
    ctx.fillStyle = "rgb(248, 250, 252)";
    ctx.font = `bold ${Math.round(h * 0.095)}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(fleetText, x + w * 0.5, y + h * 0.462);
  }

  // Tall vertical brake lamps
  ctx.fillStyle = "rgb(200, 30, 30)";
  ctx.fillRect(x + w * 0.03, y + h * 0.49, w * 0.085, h * 0.24);
  ctx.fillRect(x + w * 0.885, y + h * 0.49, w * 0.085, h * 0.24);

  // Dark step bumper
  ctx.fillStyle = "rgb(40, 46, 56)";
  ctx.fillRect(x - 2, y + h * 0.76, w + 4, h * 0.11);

  // Yellow UK/EU style rear plate
  const pw = w * 0.46;
  const ph = h * 0.155;
  const px = x + (w - pw) * 0.5;
  const py = y + h * 0.58;
  ctx.fillStyle = "rgb(253, 224, 71)";
  ctx.fillRect(px, py, pw, ph);
  ctx.strokeStyle = "rgb(30, 41, 59)";
  ctx.lineWidth = 2;
  ctx.strokeRect(px, py, pw, ph);
  ctx.fillStyle = "rgb(15, 23, 42)";
  ctx.font = `bold ${Math.round(ph * 0.6)}px "SF Mono", Menlo, monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(plateText, px + pw * 0.5, py + ph * 0.54);
  ctx.restore();
}

/** Draw an octagonal red STOP sign on a steel post. */
function drawStopSign(ctx, cx, cy, r, poleBottomY) {
  ctx.save();
  ctx.fillStyle = "rgb(108, 114, 124)";
  ctx.fillRect(cx - 4.5, cy + r * 0.85, 9, Math.max(20, poleBottomY - (cy + r * 0.85)));
  ctx.beginPath();
  for (let i = 0; i < 8; i++) {
    const a = Math.PI / 8 + i * (Math.PI / 4);
    const px = cx + Math.cos(a) * r;
    const py = cy + Math.sin(a) * r;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fillStyle = "rgb(198, 28, 28)";
  ctx.fill();
  ctx.strokeStyle = "rgb(248, 250, 252)";
  ctx.lineWidth = 3.5;
  ctx.stroke();
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.font = `bold ${Math.round(r * 0.52)}px sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("STOP", cx, cy + 1);
  ctx.restore();
}

/** Draw an overhead 3-aspect traffic signal head. */
function drawTrafficLight(ctx, x, y, w, h) {
  ctx.save();
  ctx.fillStyle = "rgb(75, 82, 92)";
  ctx.fillRect(x - 50, y + 10, w + 100, 8);
  ctx.fillStyle = "rgb(28, 32, 38)";
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 8);
  ctx.fill();
  ctx.strokeStyle = "rgb(234, 179, 8)";
  ctx.lineWidth = 2.5;
  ctx.stroke();
  const r = w * 0.27;
  const cx = x + w * 0.5;
  const colors = ["rgb(239, 68, 68)", "rgb(113, 86, 22)", "rgb(34, 197, 94)"];
  for (let i = 0; i < 3; i++) {
    ctx.fillStyle = colors[i];
    ctx.beginPath();
    ctx.arc(cx, y + h * (0.21 + i * 0.29), r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

/** Draw a crisp stylized QR-style parcel notice poster (zero people). */
function drawQrNoticePoster(ctx, x, y, w, h, caption) {
  ctx.save();
  ctx.fillStyle = "rgb(249, 248, 244)";
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = "rgb(45, 52, 64)";
  ctx.lineWidth = 2;
  ctx.strokeRect(x, y, w, h);
  const qrSize = Math.min(w - 18, h * 0.56);
  const qx = x + (w - qrSize) * 0.5;
  const qy = y + 8;
  const cells = 9;
  const cell = qrSize / cells;
  ctx.fillStyle = "rgb(20, 24, 30)";
  for (let r = 0; r < cells; r++) {
    for (let c = 0; c < cells; c++) {
      const finder =
        (r < 3 && c < 3) || (r < 3 && c >= cells - 3) || (r >= cells - 3 && c < 3);
      const pseudo = ((r * 7 + c * 13 + r * c) % 3) === 0;
      if (finder || pseudo) {
        ctx.fillRect(qx + c * cell, qy + r * cell, Math.ceil(cell - 0.5), Math.ceil(cell - 0.5));
      }
    }
  }
  ctx.fillStyle = "rgb(18, 22, 28)";
  ctx.font = "bold 14px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(caption, x + w * 0.5, y + h - 16);
  ctx.restore();
}

/** Draw a commuter bicycle parked against a curb rail (zero people). */
function drawParkedBicycle(ctx, x, y, scale) {
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(scale, scale);
  const wheelR = 32;
  const drawWheel = (cx, cy) => {
    ctx.strokeStyle = "rgb(24, 28, 36)";
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.arc(cx, cy, wheelR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = "rgb(148, 163, 184)";
    ctx.lineWidth = 1.4;
    for (let a = 0; a < Math.PI; a += Math.PI / 6) {
      ctx.beginPath();
      ctx.moveTo(cx - Math.cos(a) * (wheelR - 3), cy - Math.sin(a) * (wheelR - 3));
      ctx.lineTo(cx + Math.cos(a) * (wheelR - 3), cy + Math.sin(a) * (wheelR - 3));
      ctx.stroke();
    }
  };
  drawWheel(36, 70);
  drawWheel(138, 70);
  // Frame
  ctx.strokeStyle = "rgb(22, 118, 186)";
  ctx.lineWidth = 4.5;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(36, 70);
  ctx.lineTo(78, 70);
  ctx.lineTo(116, 30);
  ctx.lineTo(64, 30);
  ctx.closePath();
  ctx.moveTo(64, 30);
  ctx.lineTo(78, 70);
  ctx.moveTo(138, 70);
  ctx.lineTo(114, 18);
  ctx.lineTo(128, 14);
  ctx.stroke();
  // Saddle
  ctx.fillStyle = "rgb(24, 28, 34)";
  ctx.fillRect(52, 20, 22, 6);
  ctx.restore();
}

/**
 * Render one of the 3 zero-person procedural dashcam / curbside Canvas plates onto a 960x600 canvas.
 */
export function renderProceduralStreetScene(canvas, sceneId) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (sceneId === "delivery-curb") {
    // Daylight residential curbside delivery drop-off
    const sky = ctx.createLinearGradient(0, 0, 0, H * 0.45);
    sky.addColorStop(0, "rgb(112, 162, 214)");
    sky.addColorStop(1, "rgb(214, 232, 246)");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, W, H * 0.45);

    // Townhouse facade + brick porch
    ctx.fillStyle = "rgb(218, 204, 184)";
    ctx.fillRect(0, 90, 420, 265);
    ctx.fillStyle = "rgb(176, 134, 114)";
    ctx.fillRect(420, 115, 540, 240);

    // Front door & windows
    ctx.fillStyle = "rgb(56, 74, 96)";
    ctx.fillRect(54, 138, 92, 165);
    ctx.fillStyle = "rgb(225, 234, 244)";
    ctx.fillRect(70, 152, 60, 56);
    ctx.fillStyle = "rgb(74, 92, 110)";
    ctx.fillRect(265, 132, 92, 92);

    // Crisp house number plaque "742"
    ctx.fillStyle = "rgb(250, 249, 245)";
    ctx.fillRect(166, 156, 86, 46);
    ctx.strokeStyle = "rgb(24, 28, 34)";
    ctx.lineWidth = 3;
    ctx.strokeRect(166, 156, 86, 46);
    ctx.fillStyle = "rgb(18, 22, 28)";
    ctx.font = "bold 32px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("742", 209, 180);

    // Mailbox plaque "APT 3B"
    ctx.fillStyle = "rgb(66, 72, 82)";
    ctx.fillRect(280, 260, 108, 42);
    ctx.fillStyle = "rgb(248, 250, 252)";
    ctx.font = "bold 20px sans-serif";
    ctx.fillText("APT 3B", 334, 282);

    // QR parcel locker poster on brick wall
    drawQrNoticePoster(ctx, 444, 152, 108, 128, "PARCEL 9B");

    // Sidewalk & asphalt road
    ctx.fillStyle = "rgb(184, 182, 174)";
    ctx.fillRect(0, 340, W, 42);
    ctx.fillStyle = "rgb(68, 72, 80)";
    ctx.fillRect(0, 382, W, 218);

    // Delivery van with fleet sign + rear plate
    drawDeliveryVan(ctx, {
      x: 562,
      y: 236,
      w: 276,
      h: 266,
      plateText: "DLV 804",
      fleetText: "EXPRESS 24",
    });

    // Parked hatchback left side
    drawRearSedan(ctx, {
      x: 112,
      y: 356,
      w: 316,
      h: 196,
      bodyTop: "rgb(154, 52, 46)",
      bodyBottom: "rgb(106, 30, 28)",
      plateText: "CA 9M42",
      plateBg: "rgb(248, 250, 252)",
      plateBar: "rgb(29, 78, 216)",
    });

    // Dashcam HUD timestamp stamp (bottom-left)
    ctx.fillStyle = "rgba(14, 18, 24, 0.72)";
    ctx.fillRect(16, H - 36, 232, 24);
    ctx.fillStyle = "rgb(241, 245, 249)";
    ctx.font = 'bold 13px "SF Mono", Menlo, monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("CURB CAM 02 · ZERO-PERSON", 26, H - 24);
    return;
  }

  if (sceneId === "downtown-parking") {
    // Late afternoon downtown curb parking bay
    const sky = ctx.createLinearGradient(0, 0, 0, H * 0.44);
    sky.addColorStop(0, "rgb(82, 114, 158)");
    sky.addColorStop(1, "rgb(228, 206, 178)");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, W, H * 0.44);

    // Storefront buildings
    ctx.fillStyle = "rgb(156, 150, 140)";
    ctx.fillRect(0, 95, 340, 245);
    ctx.fillStyle = "rgb(188, 176, 160)";
    ctx.fillRect(340, 82, 340, 258);
    ctx.fillStyle = "rgb(140, 146, 154)";
    ctx.fillRect(680, 108, 280, 232);

    // Storefront address banner "105 ELM ST"
    ctx.fillStyle = "rgb(28, 36, 48)";
    ctx.fillRect(374, 128, 216, 48);
    ctx.fillStyle = "rgb(248, 250, 252)";
    ctx.font = "bold 26px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("105 ELM ST", 482, 153);

    // Parking sign "ZONE 4B"
    ctx.fillStyle = "rgb(98, 104, 112)";
    ctx.fillRect(120, 180, 9, 170);
    ctx.fillStyle = "rgb(29, 78, 216)";
    ctx.fillRect(46, 134, 156, 52);
    ctx.strokeStyle = "rgb(248, 250, 252)";
    ctx.lineWidth = 3;
    ctx.strokeRect(50, 138, 148, 44);
    ctx.fillStyle = "rgb(255, 255, 255)";
    ctx.font = "bold 24px sans-serif";
    ctx.fillText("ZONE 4B", 124, 161);

    // Sidewalk & asphalt
    ctx.fillStyle = "rgb(178, 174, 166)";
    ctx.fillRect(0, 332, W, 36);
    ctx.fillStyle = "rgb(62, 66, 74)";
    ctx.fillRect(0, 368, W, 232);

    // Painted curb bays
    ctx.strokeStyle = "rgb(236, 240, 245)";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(460, 376);
    ctx.lineTo(440, 588);
    ctx.stroke();

    // Parked bicycle on curb
    drawParkedBicycle(ctx, 738, 258, 1.05);

    // Compact red car left
    drawRearSedan(ctx, {
      x: 92,
      y: 344,
      w: 312,
      h: 204,
      bodyTop: "rgb(194, 42, 42)",
      bodyBottom: "rgb(130, 24, 24)",
      plateText: "NY 582X",
      plateBg: "rgb(254, 240, 138)",
      plateBar: "rgb(30, 58, 138)",
    });

    // Dark slate sedan right
    drawRearSedan(ctx, {
      x: 504,
      y: 356,
      w: 326,
      h: 202,
      bodyTop: "rgb(71, 85, 105)",
      bodyBottom: "rgb(38, 48, 62)",
      plateText: "B 4412K",
      plateBg: "rgb(248, 250, 252)",
      plateBar: "rgb(29, 78, 216)",
    });
    return;
  }

  // Default: "dashcam-commute" — crisp multi-vehicle dashcam avenue with plates, street sign, house #, STOP sign & traffic light
  const sky = ctx.createLinearGradient(0, 0, 0, H * 0.5);
  sky.addColorStop(0, "rgb(82, 134, 198)");
  sky.addColorStop(1, "rgb(202, 224, 244)");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, W, H * 0.5);

  // Soft sunlit clouds
  ctx.fillStyle = "rgba(255, 255, 255, 0.55)";
  ctx.beginPath();
  ctx.ellipse(240, 62, 110, 22, 0, 0, Math.PI * 2);
  ctx.ellipse(650, 74, 135, 24, 0, 0, Math.PI * 2);
  ctx.fill();

  // Urban buildings flanking the avenue
  ctx.fillStyle = "rgb(204, 194, 174)";
  ctx.fillRect(0, 118, 226, 214);
  ctx.fillStyle = "rgb(164, 170, 162)";
  ctx.fillRect(226, 148, 152, 184);
  ctx.fillStyle = "rgb(188, 162, 138)";
  ctx.fillRect(722, 104, 238, 228);

  // Building windows
  ctx.fillStyle = "rgb(74, 92, 112)";
  for (let wx = 20; wx < 196; wx += 52) {
    ctx.fillRect(wx, 188, 34, 46);
    ctx.fillRect(wx, 252, 34, 46);
  }
  ctx.fillRect(746, 128, 36, 46);
  ctx.fillRect(888, 128, 36, 46);

  // Overhead 3-aspect traffic signal
  drawTrafficLight(ctx, 458, 72, 46, 118);

  // Green street name sign "OAK AVE"
  ctx.fillStyle = "rgb(98, 104, 112)";
  ctx.fillRect(102, 166, 9, 176);
  ctx.fillStyle = "rgb(21, 108, 56)";
  ctx.fillRect(22, 122, 176, 46);
  ctx.strokeStyle = "rgb(248, 250, 252)";
  ctx.lineWidth = 2.8;
  ctx.strokeRect(26, 126, 168, 38);
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.font = "bold 24px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("OAK AVE", 110, 146);

  // Crisp building house number plaque "418"
  ctx.fillStyle = "rgb(250, 249, 244)";
  ctx.fillRect(764, 184, 104, 48);
  ctx.strokeStyle = "rgb(28, 32, 38)";
  ctx.lineWidth = 3;
  ctx.strokeRect(764, 184, 104, 48);
  ctx.fillStyle = "rgb(18, 22, 28)";
  ctx.font = "bold 34px sans-serif";
  ctx.fillText("418", 816, 209);

  // Octagonal red STOP sign on curb
  drawStopSign(ctx, 886, 254, 44, 362);

  // Sidewalk curb & asphalt perspective roadway
  ctx.fillStyle = "rgb(154, 158, 164)";
  ctx.fillRect(0, 324, W, 14);
  const roadGrad = ctx.createLinearGradient(0, 336, 0, H);
  roadGrad.addColorStop(0, "rgb(82, 87, 96)");
  roadGrad.addColorStop(1, "rgb(48, 52, 58)");
  ctx.fillStyle = roadGrad;
  ctx.fillRect(0, 336, W, H - 336);

  // Perspective yellow centerline & dashed white lane divider
  ctx.fillStyle = "rgb(234, 179, 8)";
  ctx.beginPath();
  ctx.moveTo(475, 338);
  ctx.lineTo(485, 338);
  ctx.lineTo(462, H);
  ctx.lineTo(442, H);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "rgba(241, 245, 249, 0.72)";
  ctx.beginPath();
  ctx.moveTo(192, 338);
  ctx.lineTo(198, 338);
  ctx.lineTo(74, H);
  ctx.lineTo(58, H);
  ctx.closePath();
  ctx.fill();

  // Vehicle 1: Navy blue rear sedan in foreground left lane with crisp US-style plate "7TRK492"
  drawRearSedan(ctx, {
    x: 136,
    y: 332,
    w: 332,
    h: 222,
    bodyTop: "rgb(56, 94, 148)",
    bodyBottom: "rgb(34, 58, 98)",
    plateText: "7TRK492",
    plateBg: "rgb(248, 250, 252)",
    plateBar: "rgb(29, 78, 216)",
  });

  // Vehicle 2: Commercial delivery van right lane with UK/EU plate "LDN 64K"
  drawDeliveryVan(ctx, {
    x: 544,
    y: 256,
    w: 258,
    h: 258,
    plateText: "LDN 64K",
    fleetText: "METRO VAN",
  });

  // Dashcam telemetry overlay strip (subtle bottom corner, non-intrusive)
  ctx.fillStyle = "rgba(15, 20, 28, 0.72)";
  ctx.fillRect(16, H - 36, 256, 24);
  ctx.fillStyle = "rgb(241, 245, 249)";
  ctx.font = 'bold 13px "SF Mono", Menlo, monospace';
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText("DASHCAM 1080P · 38 MPH · LOCAL", 26, H - 24);
}
