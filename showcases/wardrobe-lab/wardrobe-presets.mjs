// Wardrobe & Outfit Stylist — Zero-Person Starter Outfit Presets & Headless Atelier Form Renderer
//
// Zero identifiable people or faces in any starter preset:
//   - 3 first-party procedural headless linen tailor-form outfits (zero face/skin, rich garment shading)
//   - 2 rights-cleared garment photographs reused directly from ../../media/assets/
// Zero raw hex literals (uses rgb(...) exclusively).

export const OUTFIT_PRESETS = [
  {
    id: "atelier-blazer",
    label: "Atelier Blazer",
    tag: "6-zone form",
    kind: "procedural",
    width: 560,
    height: 700,
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    license: "First-party procedural canvas",
    attribution: "First-party headless tailor-form studio look (zero identifiable people)",
    sourceUrl: null,
    suggestedZone: "upper",
  },
  {
    id: "gallery-skirt",
    label: "Gallery Skirt",
    tag: "Coat + skirt",
    kind: "procedural",
    width: 560,
    height: 700,
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    license: "First-party procedural canvas",
    attribution: "First-party headless dress-form knit & pleated skirt ensemble (zero identifiable people)",
    sourceUrl: null,
    suggestedZone: "skirt",
  },
  {
    id: "minimal-dress",
    label: "Atelier Dress",
    tag: "Midi + tote",
    kind: "procedural",
    width: 560,
    height: 700,
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    license: "First-party procedural canvas",
    attribution: "First-party headless linen form draped A-line midi dress (zero identifiable people)",
    sourceUrl: null,
    suggestedZone: "dress",
  },
  {
    id: "fashion-shirt",
    label: "Graphic Tee",
    tag: "Real photo",
    kind: "asset",
    src: "../../media/assets/fashion-shirt.webp",
    fallbackSrc: "../../media/assets/fashion-shirt.jpg",
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    license: "CC-BY-4.0",
    attribution:
      "Seven Tigers Clothing / Auckland Museum — T-shirt, netball (AM 2017.66.37-6) — via Wikimedia Commons — CC BY 4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:T-shirt,_netball_(AM_2017.66.37-6).jpg",
    suggestedZone: "upper",
  },
  {
    id: "fashion-sneaker",
    label: "Heritage Boots",
    tag: "Real photo",
    kind: "asset",
    src: "../../media/assets/fashion-sneaker.webp",
    fallbackSrc: "../../media/assets/fashion-sneaker.jpg",
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    license: "CC0-1.0",
    attribution:
      "Daderot — Keds Champion sneaker, woman's, 1916 — via Wikimedia Commons — CC0 1.0",
    sourceUrl:
      "https://commons.wikimedia.org/wiki/File:Keds_Champion_sneaker,_woman%27s,_1916_-_Bata_Shoe_Museum_-_DSC00729.JPG",
    suggestedZone: "shoes",
  },
];

export function getOutfitPreset(id) {
  return OUTFIT_PRESETS.find((p) => p.id === id) || OUTFIT_PRESETS[0];
}

// ── Procedural Fabric Shading & Headless Tailor-Form Compositor ──────────────

function drawStudioBackdrop(ctx, w, h) {
  const bg = ctx.createLinearGradient(0, 0, 0, h);
  bg.addColorStop(0, "rgb(245 241 233)");
  bg.addColorStop(0.76, "rgb(235 229 217)");
  bg.addColorStop(1, "rgb(220 212 198)");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Subtle architectural studio baseboard line
  ctx.fillStyle = "rgb(206 198 184)";
  ctx.fillRect(0, Math.round(h * 0.78), w, 2);

  // Soft floor shadow under headless tailor form
  ctx.fillStyle = "rgba(38, 33, 27, 0.14)";
  ctx.beginPath();
  ctx.ellipse(w * 0.5, h * 0.945, w * 0.27, 17, 0, 0, Math.PI * 2);
  ctx.fill();
}

function drawMannequinNeckAndFinial(ctx, cx) {
  // Turned walnut neck finial (explicitly headless — zero face/skin)
  const wood = ctx.createLinearGradient(cx - 18, 52, cx + 18, 86);
  wood.addColorStop(0, "rgb(154 114 78)");
  wood.addColorStop(0.5, "rgb(116 80 50)");
  wood.addColorStop(1, "rgb(82 54 32)");
  ctx.fillStyle = wood;
  ctx.fillRect(cx - 10, 62, 20, 26);
  ctx.beginPath();
  ctx.ellipse(cx, 62, 16, 10, 0, 0, Math.PI * 2);
  ctx.fill();

  // Raw canvas linen tailor collar stub
  const linen = ctx.createLinearGradient(cx - 20, 84, cx + 20, 120);
  linen.addColorStop(0, "rgb(225 212 192)");
  linen.addColorStop(0.5, "rgb(208 193 170)");
  linen.addColorStop(1, "rgb(188 172 148)");
  ctx.fillStyle = linen;
  ctx.fillRect(cx - 16, 84, 32, 34);
}

function drawKnitHat(ctx, cx, baseRGB, shadowRGB, rimRGB) {
  const g = ctx.createLinearGradient(cx - 56, 20, cx + 56, 68);
  g.addColorStop(0, baseRGB);
  g.addColorStop(0.6, shadowRGB);
  g.addColorStop(1, rimRGB);
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.ellipse(cx, 44, 52, 28, 0, Math.PI, 0);
  ctx.lineTo(cx + 52, 64);
  ctx.lineTo(cx - 52, 64);
  ctx.closePath();
  ctx.fill();

  // Ribbed cuff texture
  ctx.fillStyle = rimRGB;
  ctx.beginPath();
  ctx.roundRect(cx - 55, 52, 110, 18, 7);
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
  ctx.lineWidth = 2;
  for (let x = cx - 44; x <= cx + 44; x += 11) {
    ctx.beginPath();
    ctx.moveTo(x, 54);
    ctx.lineTo(x, 68);
    ctx.stroke();
  }
}

function drawShoes(ctx, cx, y, topRgb, darkRgb) {
  for (const dir of [-1, 1]) {
    const sx = dir < 0 ? cx - 92 : cx + 14;
    const g = ctx.createLinearGradient(sx, y, sx + 78, y + 40);
    g.addColorStop(0, topRgb);
    g.addColorStop(1, darkRgb);
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.roundRect(sx, y, 78, 38, 12);
    ctx.fill();
    // Sole rim & lacing highlight
    ctx.fillStyle = "rgba(255, 255, 255, 0.16)";
    ctx.fillRect(sx + 18, y + 8, 42, 4);
    ctx.fillStyle = "rgba(18, 14, 10, 0.42)";
    ctx.fillRect(sx + 4, y + 32, 70, 6);
  }
}

function drawLeatherBag(ctx, x, y, w, h, strapStartX, strapStartY, bodyRgb, shadeRgb) {
  ctx.strokeStyle = shadeRgb;
  ctx.lineWidth = 7;
  ctx.beginPath();
  ctx.moveTo(strapStartX, strapStartY);
  ctx.quadraticCurveTo(x + w * 0.2, y - 50, x + w * 0.42, y + 6);
  ctx.stroke();

  const g = ctx.createLinearGradient(x, y, x + w, y + h);
  g.addColorStop(0, bodyRgb);
  g.addColorStop(1, shadeRgb);
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 12);
  ctx.fill();

  // Flap fold + brass clasp
  ctx.fillStyle = "rgba(0, 0, 0, 0.16)";
  ctx.beginPath();
  ctx.roundRect(x + 4, y + 18, w - 8, 16, 4);
  ctx.fill();
  ctx.fillStyle = "rgb(208 174 96)";
  ctx.fillRect(x + w / 2 - 9, y + 26, 18, 12);
}

function drawWeaveLines(ctx, x0, y0, w, h, step = 10, alpha = 0.06) {
  ctx.save();
  ctx.strokeStyle = `rgba(255, 255, 255, ${alpha})`;
  ctx.lineWidth = 1;
  for (let x = x0; x < x0 + w; x += step) {
    ctx.beginPath();
    ctx.moveTo(x, y0);
    ctx.lineTo(x, y0 + h);
    ctx.stroke();
  }
  ctx.restore();
}

export function renderProceduralOutfit(ctx, presetId, w = 560, h = 700) {
  const cx = Math.round(w / 2);
  drawStudioBackdrop(ctx, w, h);
  drawMannequinNeckAndFinial(ctx, cx);

  if (presetId === "gallery-skirt") {
    // 1. Burgundy wool hat
    drawKnitHat(ctx, cx, "rgb(142 58 68)", "rgb(112 42 52)", "rgb(92 32 40)");

    // 2. Cropped camel sweater / jacket (Upper-clothes)
    const topGrad = ctx.createLinearGradient(cx - 120, 118, cx + 120, 340);
    topGrad.addColorStop(0, "rgb(198 152 104)");
    topGrad.addColorStop(0.45, "rgb(178 130 84)");
    topGrad.addColorStop(1, "rgb(142 98 58)");
    ctx.fillStyle = topGrad;
    ctx.beginPath();
    ctx.moveTo(cx - 66, 118);
    ctx.lineTo(cx + 66, 118);
    ctx.lineTo(cx + 124, 156);
    ctx.lineTo(cx + 148, 336);
    ctx.lineTo(cx + 98, 344);
    ctx.lineTo(cx + 76, 224);
    ctx.lineTo(cx + 72, 344);
    ctx.lineTo(cx - 72, 344);
    ctx.lineTo(cx - 76, 224);
    ctx.lineTo(cx - 98, 344);
    ctx.lineTo(cx - 148, 336);
    ctx.lineTo(cx - 124, 156);
    ctx.closePath();
    ctx.fill();

    // Ribbed knit highlights & collar
    ctx.save();
    ctx.clip();
    drawWeaveLines(ctx, cx - 150, 118, 300, 230, 12, 0.08);
    ctx.restore();
    ctx.fillStyle = "rgb(146 102 62)";
    ctx.fillRect(cx - 72, 326, 144, 18);
    ctx.fillStyle = "rgb(236 229 218)";
    ctx.beginPath();
    ctx.moveTo(cx - 24, 118);
    ctx.lineTo(cx, 168);
    ctx.lineTo(cx + 24, 118);
    ctx.closePath();
    ctx.fill();

    // 3. Leather belt
    ctx.fillStyle = "rgb(74 48 32)";
    ctx.fillRect(cx - 72, 342, 144, 18);
    ctx.fillStyle = "rgb(212 178 102)";
    ctx.fillRect(cx - 12, 344, 24, 14);

    // 4. Pleated indigo midi skirt (Skirt)
    const skirtGrad = ctx.createLinearGradient(cx - 125, 360, cx + 125, 590);
    skirtGrad.addColorStop(0, "rgb(66 84 134)");
    skirtGrad.addColorStop(0.5, "rgb(48 64 110)");
    skirtGrad.addColorStop(1, "rgb(34 46 84)");
    ctx.fillStyle = skirtGrad;
    ctx.beginPath();
    ctx.moveTo(cx - 72, 360);
    ctx.lineTo(cx + 72, 360);
    ctx.lineTo(cx + 126, 594);
    ctx.lineTo(cx - 126, 594);
    ctx.closePath();
    ctx.fill();

    // Soft knife pleats
    for (let i = -4; i <= 4; i++) {
      ctx.strokeStyle = i % 2 === 0 ? "rgba(255, 255, 255, 0.14)" : "rgba(10, 14, 28, 0.24)";
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(cx + i * 15, 364);
      ctx.lineTo(cx + i * 26, 592);
      ctx.stroke();
    }

    // 5. Boots + Structured Sage Bag
    drawShoes(ctx, cx, 608, "rgb(64 46 38)", "rgb(38 26 22)");
    drawLeatherBag(ctx, cx + 96, 364, 84, 96, cx + 44, 124, "rgb(98 124 96)", "rgb(66 88 66)");
    return;
  }

  if (presetId === "minimal-dress") {
    // 1. Woven Atelier Hat
    drawKnitHat(ctx, cx, "rgb(196 172 134)", "rgb(168 144 106)", "rgb(122 96 66)");

    // 2. Draped Terracotta A-Line Midi Dress (Dress)
    const dressGrad = ctx.createLinearGradient(cx - 115, 120, cx + 115, 596);
    dressGrad.addColorStop(0, "rgb(192 98 68)");
    dressGrad.addColorStop(0.45, "rgb(168 78 52)");
    dressGrad.addColorStop(1, "rgb(128 56 36)");
    ctx.fillStyle = dressGrad;
    ctx.beginPath();
    ctx.moveTo(cx - 56, 120);
    ctx.lineTo(cx + 56, 120);
    ctx.lineTo(cx + 88, 168);
    ctx.lineTo(cx + 76, 316);
    ctx.lineTo(cx + 124, 596);
    ctx.lineTo(cx - 124, 596);
    ctx.lineTo(cx - 76, 316);
    ctx.lineTo(cx - 88, 168);
    ctx.closePath();
    ctx.fill();

    // Soft draped vertical folds
    for (let i = -3; i <= 3; i++) {
      ctx.strokeStyle = i % 2 === 0 ? "rgba(255, 240, 228, 0.14)" : "rgba(48, 18, 12, 0.22)";
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.moveTo(cx + i * 16, 190);
      ctx.quadraticCurveTo(cx + i * 20, 380, cx + i * 30, 590);
      ctx.stroke();
    }

    // Sweetheart / V neckline shadow
    ctx.fillStyle = "rgb(214 198 176)";
    ctx.beginPath();
    ctx.moveTo(cx - 26, 120);
    ctx.lineTo(cx, 174);
    ctx.lineTo(cx + 26, 120);
    ctx.closePath();
    ctx.fill();

    // Waist belt
    ctx.fillStyle = "rgb(66 44 30)";
    ctx.fillRect(cx - 78, 310, 156, 18);
    ctx.fillStyle = "rgb(214 182 108)";
    ctx.fillRect(cx - 11, 312, 22, 14);

    // Shoes + Charcoal Leather Tote
    drawShoes(ctx, cx, 608, "rgb(78 54 40)", "rgb(46 32 24)");
    drawLeatherBag(ctx, cx + 96, 356, 86, 102, cx + 44, 126, "rgb(74 78 88)", "rgb(46 50 58)");
    return;
  }

  // Default: "atelier-blazer" — Structured Navy Blazer + Olive Chinos + Knit Hat + Scarf + Belt + Tote + Boots
  // 1. Knit Hat
  drawKnitHat(ctx, cx, "rgb(72 94 124)", "rgb(52 70 96)", "rgb(38 54 76)");

  // 2. Tailored Navy Blazer (Upper-clothes)
  const blazerGrad = ctx.createLinearGradient(cx - 135, 118, cx + 135, 378);
  blazerGrad.addColorStop(0, "rgb(62 90 144)");
  blazerGrad.addColorStop(0.5, "rgb(44 68 114)");
  blazerGrad.addColorStop(1, "rgb(30 48 84)");
  ctx.fillStyle = blazerGrad;
  ctx.beginPath();
  ctx.moveTo(cx - 70, 118);
  ctx.lineTo(cx + 70, 118);
  ctx.lineTo(cx + 124, 156);
  ctx.lineTo(cx + 152, 344);
  ctx.lineTo(cx + 100, 352);
  ctx.lineTo(cx + 78, 224);
  ctx.lineTo(cx + 72, 376);
  ctx.lineTo(cx - 72, 376);
  ctx.lineTo(cx - 78, 224);
  ctx.lineTo(cx - 100, 352);
  ctx.lineTo(cx - 152, 344);
  ctx.lineTo(cx - 124, 156);
  ctx.closePath();
  ctx.fill();

  // Herringbone subtle fabric texture clipped to blazer
  ctx.save();
  ctx.clip();
  drawWeaveLines(ctx, cx - 156, 118, 312, 260, 10, 0.065);
  ctx.restore();

  // Tailored notched lapels, ivory oxford shirt V, pocket welt & horn buttons
  ctx.fillStyle = "rgb(30 48 84)";
  ctx.beginPath();
  ctx.moveTo(cx - 38, 118);
  ctx.lineTo(cx, 232);
  ctx.lineTo(cx + 38, 118);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "rgb(240 235 224)";
  ctx.beginPath();
  ctx.moveTo(cx - 24, 118);
  ctx.lineTo(cx, 206);
  ctx.lineTo(cx + 24, 118);
  ctx.closePath();
  ctx.fill();

  // Blazer buttons & welt pockets
  ctx.fillStyle = "rgb(24 34 56)";
  ctx.beginPath();
  ctx.arc(cx + 4, 264, 5, 0, Math.PI * 2);
  ctx.arc(cx + 4, 304, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
  ctx.lineWidth = 2;
  ctx.strokeRect(cx - 56, 306, 36, 8);
  ctx.strokeRect(cx + 22, 306, 36, 8);

  // 3. Draped Russet Cashmere Scarf (Scarf)
  const scarfGrad = ctx.createLinearGradient(cx - 46, 108, cx + 48, 234);
  scarfGrad.addColorStop(0, "rgb(196 84 64)");
  scarfGrad.addColorStop(1, "rgb(154 56 40)");
  ctx.fillStyle = scarfGrad;
  ctx.beginPath();
  ctx.roundRect(cx - 44, 106, 88, 34, 15);
  ctx.fill();
  ctx.fillRect(cx + 12, 130, 28, 104);
  ctx.strokeStyle = "rgba(255, 240, 230, 0.2)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx + 18, 224);
  ctx.lineTo(cx + 18, 238);
  ctx.moveTo(cx + 26, 224);
  ctx.lineTo(cx + 26, 238);
  ctx.moveTo(cx + 34, 224);
  ctx.lineTo(cx + 34, 238);
  ctx.stroke();

  // 4. Saddle Leather Belt (Belt)
  ctx.fillStyle = "rgb(98 62 36)";
  ctx.fillRect(cx - 70, 368, 140, 18);
  ctx.fillStyle = "rgb(212 178 96)";
  ctx.fillRect(cx - 12, 370, 24, 14);

  // 5. Tailored Olive Chinos (Pants)
  const pantsGrad = ctx.createLinearGradient(cx - 80, 386, cx + 80, 608);
  pantsGrad.addColorStop(0, "rgb(106 118 78)");
  pantsGrad.addColorStop(0.5, "rgb(88 99 64)");
  pantsGrad.addColorStop(1, "rgb(68 78 48)");
  ctx.fillStyle = pantsGrad;
  ctx.beginPath();
  ctx.moveTo(cx - 70, 386);
  ctx.lineTo(cx + 70, 386);
  ctx.lineTo(cx + 78, 606);
  ctx.lineTo(cx + 16, 606);
  ctx.lineTo(cx + 3, 474);
  ctx.lineTo(cx - 3, 474);
  ctx.lineTo(cx - 16, 606);
  ctx.lineTo(cx - 78, 606);
  ctx.closePath();
  ctx.fill();

  // Pressed trouser crease highlights
  ctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(cx - 42, 404);
  ctx.lineTo(cx - 48, 598);
  ctx.moveTo(cx + 42, 404);
  ctx.lineTo(cx + 48, 598);
  ctx.stroke();

  // 6. Espresso Lace-Up Boots (Left-shoe / Right-shoe)
  drawShoes(ctx, cx, 606, "rgb(82 56 40)", "rgb(46 30 20)");

  // 7. Cognac Leather Crossbody Tote (Bag)
  drawLeatherBag(ctx, cx + 96, 368, 84, 98, cx + 42, 126, "rgb(156 98 54)", "rgb(112 66 34)");
}
