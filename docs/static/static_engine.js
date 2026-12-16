/**
 * Static Browser Inference Engine for GitHub Pages
 * Runs the exact trained PyTorch MNIST_CNN and MathCNN weights in pure JS
 * and intercepts /api/* fetch & EventSource calls seamlessly.
 */
(function () {
  const MNIST_MEAN = 0.1307;
  const MNIST_STD = 0.3081;
  const MATH_CLASSES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "+", "-", "×", "÷", "(", ")"];
  const CLASS_TO_IDX = Object.fromEntries(MATH_CLASSES.map((c, i) => [c, i]));
  const BINARY_OPS = new Set(["+", "-", "×", "÷"]);

  const nativeFetch = window.fetch.bind(window);
  const NativeEventSource = window.EventSource;

  let readyPromise = null;
  let staticData = null;
  let mnistW = null;
  let mathW = null;
  let lastDrawn28 = null;

  function loadAllAssets() {
    if (readyPromise) return readyPromise;
    readyPromise = (async () => {
      const [dataRes, mnistBufRes, mathBufRes] = await Promise.all([
        nativeFetch("assets/static_data.json"),
        nativeFetch("assets/mnist_weights.bin"),
        nativeFetch("assets/math_weights.bin"),
      ]);
      staticData = await dataRes.json();
      const mnistBuf = await mnistBufRes.arrayBuffer();
      const mathBuf = await mathBufRes.arrayBuffer();
      mnistW = unpackWeights(mnistBuf, staticData.mnist_manifest);
      mathW = unpackWeights(mathBuf, staticData.math_manifest);
      return staticData;
    })();
    return readyPromise;
  }

  function unpackWeights(buffer, manifest) {
    const out = {};
    for (const [name, meta] of Object.entries(manifest)) {
      out[name] = new Float32Array(buffer, meta.offset, meta.length);
    }
    return out;
  }

  // ==================== NEURAL NETWORK OPS (Float32) ====================
  function conv2d3x3Pad1ReLU(input, inC, H, W, weight, bias, outC) {
    const out = new Float32Array(outC * H * W);
    const HW = H * W;
    for (let oc = 0; oc < outC; oc++) {
      const b = bias[oc];
      const outBase = oc * HW;
      const wOcBase = oc * inC * 9;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          let sum = b;
          for (let ic = 0; ic < inC; ic++) {
            const inBase = ic * HW;
            const wBase = wOcBase + ic * 9;
            for (let ky = -1; ky <= 1; ky++) {
              const iy = y + ky;
              if (iy < 0 || iy >= H) continue;
              const rowOff = inBase + iy * W;
              const wRow = wBase + (ky + 1) * 3;
              if (x > 0) sum += input[rowOff + x - 1] * weight[wRow];
              sum += input[rowOff + x] * weight[wRow + 1];
              if (x + 1 < W) sum += input[rowOff + x + 1] * weight[wRow + 2];
            }
          }
          out[outBase + y * W + x] = sum > 0 ? sum : 0;
        }
      }
    }
    return out;
  }

  function maxPool2x2(input, C, H, W) {
    const oH = H >> 1;
    const oW = W >> 1;
    const out = new Float32Array(C * oH * oW);
    const inHW = H * W;
    const outHW = oH * oW;
    for (let c = 0; c < C; c++) {
      const inBase = c * inHW;
      const outBase = c * outHW;
      for (let y = 0; y < oH; y++) {
        const y0 = y * 2;
        const r0 = inBase + y0 * W;
        const r1 = r0 + W;
        for (let x = 0; x < oW; x++) {
          const x0 = x * 2;
          let m = input[r0 + x0];
          const v1 = input[r0 + x0 + 1];
          const v2 = input[r1 + x0];
          const v3 = input[r1 + x0 + 1];
          if (v1 > m) m = v1;
          if (v2 > m) m = v2;
          if (v3 > m) m = v3;
          out[outBase + y * oW + x] = m;
        }
      }
    }
    return out;
  }

  function linear(input, inF, weight, bias, outF, applyRelu) {
    const out = new Float32Array(outF);
    for (let o = 0; o < outF; o++) {
      let sum = bias[o];
      const wOff = o * inF;
      for (let i = 0; i < inF; i++) {
        sum += input[i] * weight[wOff + i];
      }
      out[o] = applyRelu ? (sum > 0 ? sum : 0) : sum;
    }
    return out;
  }

  function softmax(logits) {
    let maxV = -Infinity;
    for (let i = 0; i < logits.length; i++) if (logits[i] > maxV) maxV = logits[i];
    const exps = new Float64Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(logits[i] - maxV);
      exps[i] = e;
      sum += e;
    }
    for (let i = 0; i < logits.length; i++) exps[i] /= sum;
    return exps;
  }

  function arr28ToNormalizedTensor(arr28) {
    const t = new Float32Array(28 * 28);
    for (let i = 0; i < 784; i++) {
      t[i] = (arr28[i] / 255.0 - MNIST_MEAN) / MNIST_STD;
    }
    return t;
  }

  function runMnistCNN(arr28) {
    const x = arr28ToNormalizedTensor(arr28);
    const c1 = conv2d3x3Pad1ReLU(x, 1, 28, 28, mnistW.conv1_w, mnistW.conv1_b, 32);
    const f1 = maxPool2x2(c1, 32, 28, 28); // 32 x 14 x 14
    const c2 = conv2d3x3Pad1ReLU(f1, 32, 14, 14, mnistW.conv2_w, mnistW.conv2_b, 64);
    const f2 = maxPool2x2(c2, 64, 14, 14); // 64 x 7 x 7
    const h1 = linear(f2, 64 * 7 * 7, mnistW.fc1_w, mnistW.fc1_b, 128, true);
    const logits = linear(h1, 128, mnistW.fc2_w, mnistW.fc2_b, 10, false);
    return { logits, probs: softmax(logits), f1, f2 };
  }

  function runMathCNN(arr28) {
    const x = arr28ToNormalizedTensor(arr28);
    let h = conv2d3x3Pad1ReLU(x, 1, 28, 28, mathW.c1a_w, mathW.c1a_b, 32);
    h = conv2d3x3Pad1ReLU(h, 32, 28, 28, mathW.c1b_w, mathW.c1b_b, 32);
    h = maxPool2x2(h, 32, 28, 28); // 32 x 14 x 14
    h = conv2d3x3Pad1ReLU(h, 32, 14, 14, mathW.c2a_w, mathW.c2a_b, 64);
    h = conv2d3x3Pad1ReLU(h, 64, 14, 14, mathW.c2b_w, mathW.c2b_b, 64);
    h = maxPool2x2(h, 64, 14, 14); // 64 x 7 x 7
    h = linear(h, 64 * 7 * 7, mathW.fc1_w, mathW.fc1_b, 192, true);
    const logits = linear(h, 192, mathW.fc2_w, mathW.fc2_b, 16, false);
    return softmax(logits);
  }

  // ==================== IMAGE PREPROCESSING ====================
  function decodeDataUrlToBw(dataUrl, threshold = 18) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const w = img.width;
        const h = img.height;
        const cvs = document.createElement("canvas");
        cvs.width = w;
        cvs.height = h;
        const ctx = cvs.getContext("2d");
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0);
        const rgba = ctx.getImageData(0, 0, w, h).data;
        const bw = new Uint8Array(w * h);
        for (let i = 0, p = 0; i < bw.length; i++, p += 4) {
          const dr = 255 - rgba[p];
          const dg = 255 - rgba[p + 1];
          const db = 255 - rgba[p + 2];
          const val = Math.min(255, Math.sqrt(dr * dr + dg * dg + db * db) * 1.45);
          bw[i] = val < threshold ? 0 : Math.round(val);
        }
        resolve({ bw, w, h });
      };
      img.onerror = reject;
      img.src = dataUrl;
    });
  }

  function grayToDataUrl(gray, w, h) {
    const cvs = document.createElement("canvas");
    cvs.width = w;
    cvs.height = h;
    const ctx = cvs.getContext("2d");
    const imgData = ctx.createImageData(w, h);
    const d = imgData.data;
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
      const v = gray[i];
      d[p] = v;
      d[p + 1] = v;
      d[p + 2] = v;
      d[p + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
    return cvs.toDataURL("image/png");
  }

  function normalizeCropTo28x28(cropGray, cw, ch) {
    let minX = cw, maxX = -1, minY = ch, maxY = -1;
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        if (cropGray[y * cw + x] > 18) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX < minX) return new Uint8Array(784);

    const bwW = maxX - minX + 1;
    const bwH = maxY - minY + 1;
    const srcCvs = document.createElement("canvas");
    srcCvs.width = bwW;
    srcCvs.height = bwH;
    const sctx = srcCvs.getContext("2d");
    const sData = sctx.createImageData(bwW, bwH);
    for (let y = 0; y < bwH; y++) {
      for (let x = 0; x < bwW; x++) {
        const v = cropGray[(minY + y) * cw + (minX + x)];
        const p = (y * bwW + x) * 4;
        sData.data[p] = v;
        sData.data[p + 1] = v;
        sData.data[p + 2] = v;
        sData.data[p + 3] = 255;
      }
    }
    sctx.putImageData(sData, 0, 0);

    const scale = 20.0 / Math.max(bwW, bwH);
    const nw = Math.max(1, Math.round(bwW * scale));
    const nh = Math.max(1, Math.round(bwH * scale));

    const dstCvs = document.createElement("canvas");
    dstCvs.width = 28;
    dstCvs.height = 28;
    const dctx = dstCvs.getContext("2d");
    dctx.fillStyle = "#000000";
    dctx.fillRect(0, 0, 28, 28);
    dctx.imageSmoothingEnabled = true;
    dctx.imageSmoothingQuality = "high";
    dctx.drawImage(srcCvs, Math.floor((28 - nw) / 2), Math.floor((28 - nh) / 2), nw, nh);

    const dRgba = dctx.getImageData(0, 0, 28, 28).data;
    const arr = new Float32Array(784);
    let mass = 0, sumX = 0, sumY = 0;
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const v = dRgba[(y * 28 + x) * 4];
        arr[y * 28 + x] = v;
        mass += v;
        sumX += x * v;
        sumY += y * v;
      }
    }

    let shifted = arr;
    if (mass > 0) {
      const dx = Math.round(13.5 - sumX / mass);
      const dy = Math.round(13.5 - sumY / mass);
      shifted = new Float32Array(784);
      for (let y = 0; y < 28; y++) {
        const ny = y + dy;
        if (ny < 0 || ny >= 28) continue;
        for (let x = 0; x < 28; x++) {
          const nx = x + dx;
          if (nx < 0 || nx >= 28) continue;
          shifted[ny * 28 + nx] = arr[y * 28 + x];
        }
      }
    }

    let maxV = 0;
    for (let i = 0; i < 784; i++) if (shifted[i] > maxV) maxV = shifted[i];
    const out = new Uint8Array(784);
    if (maxV > 0) {
      const f = 255.0 / maxV;
      for (let i = 0; i < 784; i++) out[i] = Math.min(255, Math.round(shifted[i] * f));
    }
    return out;
  }

  function featureMapToDataUrl(fmap, offset, size) {
    let fmin = Infinity, fmax = -Infinity;
    const len = size * size;
    for (let i = 0; i < len; i++) {
      const v = fmap[offset + i];
      if (v < fmin) fmin = v;
      if (v > fmax) fmax = v;
    }
    const span = fmax - fmin;
    const cvs = document.createElement("canvas");
    cvs.width = size;
    cvs.height = size;
    const ctx = cvs.getContext("2d");
    const imgData = ctx.createImageData(size, size);
    const d = imgData.data;
    for (let i = 0, p = 0; i < len; i++, p += 4) {
      const norm = span > 1e-6 ? (fmap[offset + i] - fmin) / span : 0;
      const r = Math.max(0, Math.min(1, norm * 1.6 - 0.55)) * 255;
      const g = Math.max(0, Math.min(1, norm * 1.35 - 0.1)) * 255;
      const b = norm > 0.02 ? Math.max(0, Math.min(1, 0.18 + (1.0 - Math.abs(norm - 0.45) * 1.8) * 0.82)) * 255 : 0;
      d[p] = Math.round(r);
      d[p + 1] = Math.round(g);
      d[p + 2] = Math.round(b);
      d[p + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
    return cvs.toDataURL("image/png");
  }

  // ==================== FORMULA SEGMENTATION & SAFE SOLVER ====================
  function findCharacterComponents(bw, w, h) {
    const labels = new Int32Array(w * h);
    const rawComps = [];
    let compId = 0;
    const qx = new Int32Array(w * h);
    const qy = new Int32Array(w * h);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (bw[idx] <= 24 || labels[idx] !== 0) continue;
        compId++;
        let head = 0, tail = 0;
        qx[tail] = x;
        qy[tail] = y;
        tail++;
        labels[idx] = compId;
        let minX = x, maxX = x, minY = y, maxY = y, area = 0;

        while (head < tail) {
          const cx = qx[head], cy = qy[head];
          head++;
          area++;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy;
            if (ny < 0 || ny >= h) continue;
            const row = ny * w;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = cx + dx;
              if (nx < 0 || nx >= w) continue;
              const nIdx = row + nx;
              if (bw[nIdx] > 24 && labels[nIdx] === 0) {
                labels[nIdx] = compId;
                qx[tail] = nx;
                qy[tail] = ny;
                tail++;
              }
            }
          }
        }
        if (area >= 8) {
          rawComps.push({ ids: [compId], x0: minX, y0: minY, x1: maxX, y1: maxY, area, numParts: 1 });
        }
      }
    }

    if (!rawComps.length) return [];

    let comps = rawComps;
    let merged = true;
    while (merged) {
      merged = false;
      comps.sort((a, b) => a.x0 - b.x0);
      const next = [];
      const used = new Array(comps.length).fill(false);

      for (let i = 0; i < comps.length; i++) {
        if (used[i]) continue;
        const a = { ...comps[i], ids: [...comps[i].ids] };
        used[i] = true;

        for (let j = i + 1; j < comps.length; j++) {
          if (used[j]) continue;
          const b = comps[j];
          const aw = a.x1 - a.x0 + 1, ah = a.y1 - a.y0 + 1;
          const bwC = b.x1 - b.x0 + 1, bh = b.y1 - b.y0 + 1;
          const overlapX = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
          const overlapRatio = overlapX / Math.max(1, Math.min(aw, bwC));
          const cxA = (a.x0 + a.x1) / 2, cxB = (b.x0 + b.x1) / 2;
          const vGap = Math.max(0, Math.max(a.y0, b.y0) - Math.min(a.y1, b.y1));
          const maxH = Math.max(ah, bh);
          const aSmall = Math.max(aw, ah) <= 30;
          const bSmall = Math.max(bwC, bh) <= 30;
          const dotAligned =
            (bSmall && cxB >= a.x0 - 6 && cxB <= a.x1 + 6 && vGap <= Math.max(45, maxH * 2.2)) ||
            (aSmall && cxA >= b.x0 - 6 && cxA <= b.x1 + 6 && vGap <= Math.max(45, maxH * 2.2));
          const bothTall = ah >= 38 && bh >= 38;
          const strongOverlap = overlapRatio >= (bothTall ? 0.58 : 0.42) && vGap <= Math.max(35, maxH * 1.6);

          if (dotAligned || strongOverlap) {
            a.x0 = Math.min(a.x0, b.x0);
            a.y0 = Math.min(a.y0, b.y0);
            a.x1 = Math.max(a.x1, b.x1);
            a.y1 = Math.max(a.y1, b.y1);
            a.area += b.area;
            a.numParts += b.numParts;
            a.ids.push(...b.ids);
            used[j] = true;
            merged = true;
          }
        }
        next.push(a);
      }
      comps = next;
    }

    const segments = [];
    for (const c of comps) {
      if (c.area < 18) continue;
      const cw = c.x1 - c.x0 + 1;
      const ch = c.y1 - c.y0 + 1;
      const idSet = new Set(c.ids);
      const crop = new Uint8Array(cw * ch);
      for (let y = 0; y < ch; y++) {
        for (let x = 0; x < cw; x++) {
          const gIdx = (c.y0 + y) * w + (c.x0 + x);
          if (idSet.has(labels[gIdx])) crop[y * cw + x] = bw[gIdx];
        }
      }

      // Hafifçe değen geniş iki karakteri dikey projeksiyon vadisinden böl
      if (c.numParts === 1 && ch >= 32 && cw / ch >= 1.65) {
        const colProf = new Float32Array(cw);
        for (let y = 0; y < ch; y++) {
          for (let x = 0; x < cw; x++) if (crop[y * cw + x] > 0) colProf[x]++;
        }
        const margin = Math.max(6, Math.floor(cw * 0.22));
        if (cw - 2 * margin >= 4) {
          let splitX = margin, minV = Infinity;
          for (let x = margin; x < cw - margin; x++) {
            if (colProf[x] < minV) { minV = colProf[x]; splitX = x; }
          }
          let lPeak = 0, rPeak = 0;
          for (let x = 0; x < splitX; x++) if (colProf[x] > lPeak) lPeak = colProf[x];
          for (let x = splitX + 1; x < cw; x++) if (colProf[x] > rPeak) rPeak = colProf[x];
          if (Math.min(lPeak, rPeak) > 0 && minV <= 0.22 * Math.min(lPeak, rPeak)) {
            const parts = [];
            for (const [sx0, sx1] of [[0, splitX], [splitX + 1, cw]]) {
              const pw = sx1 - sx0;
              if (pw <= 0) continue;
              const sub = new Uint8Array(pw * ch);
              let cnt = 0;
              for (let y = 0; y < ch; y++) {
                for (let x = 0; x < pw; x++) {
                  const v = crop[y * cw + sx0 + x];
                  sub[y * pw + x] = v;
                  if (v > 0) cnt++;
                }
              }
              if (cnt >= 20) {
                parts.push({
                  bbox: [c.x0 + sx0, c.y0, c.x0 + sx1 - 1, c.y1],
                  crop: sub,
                  cw: pw,
                  ch,
                  numParts: 1,
                });
              }
            }
            if (parts.length >= 2) {
              segments.push(...parts);
              continue;
            }
          }
        }
      }

      segments.push({ bbox: [c.x0, c.y0, c.x1, c.y1], crop, cw, ch, numParts: c.numParts });
    }

    segments.sort((a, b) => (a.bbox[0] + a.bbox[2]) / 2 - (b.bbox[0] + b.bbox[2]) / 2);
    return segments;
  }

  function applyGeometricPriors(probs, seg) {
    const p = Float64Array.from(probs);
    const aspect = seg.cw / Math.max(1, seg.ch);
    if (aspect >= 2.25 && seg.numParts === 1) {
      p[CLASS_TO_IDX["-"]] *= 3.5;
      for (const c of ["1", "(", ")", "0", "8"]) p[CLASS_TO_IDX[c]] *= 0.25;
    }
    if (aspect <= 0.36 && seg.numParts === 1) {
      for (const c of ["-", "+", "×", "÷", "0", "8"]) p[CLASS_TO_IDX[c]] *= 0.25;
    }
    if (seg.numParts >= 3) p[CLASS_TO_IDX["÷"]] *= 3.0;
    let s = 0;
    for (let i = 0; i < p.length; i++) s += p[i];
    if (s > 0) for (let i = 0; i < p.length; i++) p[i] /= s;
    return p;
  }

  // Güvenli recursive-descent matematik ayrıştırıcı (eval kullanmaz)
  function safeEvalMath(exprDisplay) {
    if (!exprDisplay || !exprDisplay.trim()) return [null, "İfade boş."];
    const raw = exprDisplay.replace(/×/g, "*").replace(/÷/g, "/").replace(/\s+/g, "");
    let fixed = "";
    for (let i = 0; i < raw.length; i++) {
      const ch = raw[i];
      if (i > 0) {
        const prev = raw[i - 1];
        if ((/\d/.test(prev) || prev === ")") && ch === "(") fixed += "*";
        else if (prev === ")" && /\d/.test(ch)) fixed += "*";
      }
      fixed += ch;
    }

    // Tokenize
    const toks = [];
    let i = 0;
    while (i < fixed.length) {
      const ch = fixed[i];
      if (/\d/.test(ch)) {
        let num = "";
        while (i < fixed.length && /[\d.]/.test(fixed[i])) num += fixed[i++];
        toks.push({ type: "num", val: Number(num) });
      } else if ("+-*/()".includes(ch)) {
        toks.push({ type: ch });
        i++;
      } else {
        return [null, "Desteklenmeyen ifade."];
      }
    }

    let pos = 0;
    function parseExpr() {
      let left = parseTerm();
      while (pos < toks.length && (toks[pos].type === "+" || toks[pos].type === "-")) {
        const op = toks[pos++].type;
        const right = parseTerm();
        left = op === "+" ? left + right : left - right;
      }
      return left;
    }
    function parseTerm() {
      let left = parseUnary();
      while (pos < toks.length && (toks[pos].type === "*" || toks[pos].type === "/")) {
        const op = toks[pos++].type;
        const right = parseUnary();
        if (op === "/") {
          if (Math.abs(right) < 1e-12) throw new Error("ZERO_DIV");
          left = left / right;
        } else {
          left = left * right;
        }
      }
      return left;
    }
    function parseUnary() {
      if (pos < toks.length && toks[pos].type === "+") { pos++; return parseUnary(); }
      if (pos < toks.length && toks[pos].type === "-") { pos++; return -parseUnary(); }
      return parsePrimary();
    }
    function parsePrimary() {
      if (pos >= toks.length) throw new Error("SYNTAX");
      const t = toks[pos];
      if (t.type === "num") { pos++; return t.val; }
      if (t.type === "(") {
        pos++;
        const v = parseExpr();
        if (pos >= toks.length || toks[pos].type !== ")") throw new Error("SYNTAX");
        pos++;
        return v;
      }
      throw new Error("SYNTAX");
    }

    try {
      const val = parseExpr();
      if (pos !== toks.length || !Number.isFinite(val)) throw new Error("SYNTAX");
      if (Math.abs(val - Math.round(val)) < 1e-9) return [String(Math.round(val)), null];
      return [val.toFixed(4).replace(/0+$/, "").replace(/\.$/, ""), null];
    } catch (e) {
      if (e.message === "ZERO_DIV") return [null, "Sıfıra bölme tanımsızdır."];
      return [null, "Formül sözdizimi eksik veya geçersiz (ör. operatör sonrası sayı ekleyin)."];
    }
  }

  function formatExpression(tokens) {
    return tokens.map((t) => (BINARY_OPS.has(t) ? ` ${t} ` : t)).join("").trim();
  }

  function argmax(arr) {
    let best = 0;
    for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
    return best;
  }

  function decodeBestFormula(probsList) {
    const n = probsList.length;
    const rawIds = probsList.map((p) => argmax(p));
    const rawTokens = rawIds.map((i) => MATH_CLASSES[i]);
    if (!n || safeEvalMath(rawTokens.join(""))[0] !== null) return rawIds;

    const lastId = rawIds[n - 1];
    if ((BINARY_OPS.has(MATH_CLASSES[lastId]) || MATH_CLASSES[lastId] === "(") && probsList[n - 1][lastId] >= 0.72) {
      return rawIds;
    }

    let beams = [{ score: 0, seq: [] }];
    for (let pos = 0; pos < n; pos++) {
      const p = probsList[pos];
      const order = Array.from({ length: p.length }, (_, i) => i).sort((a, b) => p[b] - p[a]).slice(0, 3);
      const next = [];
      for (const b of beams) {
        for (const idx of order) {
          const prob = p[idx];
          if (idx !== rawIds[pos] && prob < 0.08) continue;
          next.push({ score: b.score + Math.log(Math.max(prob, 1e-6)), seq: [...b.seq, idx] });
        }
      }
      next.sort((a, b) => b.score - a.score);
      beams = next.slice(0, 24);
    }

    const rawScore = rawIds.reduce((acc, id, i) => acc + Math.log(Math.max(probsList[i][id], 1e-6)), 0);
    for (const b of beams) {
      const toks = b.seq.map((id) => MATH_CLASSES[id]);
      if (safeEvalMath(toks.join(""))[0] !== null) {
        if (rawScore - b.score <= 2.6) return b.seq;
        break;
      }
    }
    return rawIds;
  }

  // ==================== API ROUTE HANDLERS ====================
  function jsonResponse(obj, status = 200) {
    return new Response(JSON.stringify(obj), {
      status,
      headers: { "Content-Type": "application/json" },
    });
  }

  async function handleApi(urlStr, options = {}) {
    await loadAllAssets();
    const u = new URL(urlStr, window.location.href);
    const path = u.pathname;

    if (path.endsWith("/api/status")) {
      return jsonResponse({
        device: staticData.device,
        is_trained: true,
        history: staticData.history,
      });
    }

    if (path.endsWith("/api/dataset/distribution")) {
      return jsonResponse({
        mean: MNIST_MEAN,
        std: MNIST_STD,
        distribution: staticData.class_distribution,
      });
    }

    if (path.endsWith("/api/dataset/random")) {
      const count = Math.max(1, Math.min(24, Number(u.searchParams.get("count") || 12)));
      const pool = [...staticData.mnist_samples];
      for (let i = pool.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [pool[i], pool[j]] = [pool[j], pool[i]];
      }
      return jsonResponse({
        train_size: 60000,
        test_size: 10000,
        image_shape: "28x28",
        num_classes: 10,
        samples: pool.slice(0, count),
      });
    }

    if (path.endsWith("/api/compare-mlp")) {
      return jsonResponse(staticData.mlp_comparison);
    }

    if (path.endsWith("/api/overfit-demo")) {
      return jsonResponse(staticData.overfit_demo);
    }

    if (path.endsWith("/api/evaluate")) {
      return jsonResponse(staticData.eval_cache);
    }

    if (path.endsWith("/api/predict")) {
      const body = JSON.parse(options.body || "{}");
      const { bw, w, h } = await decodeDataUrlToBw(body.image, 18);
      let minX = w, maxX = -1, minY = h, maxY = -1;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          if (bw[y * w + x] > 20) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      if (maxX < minX) {
        return jsonResponse({ empty: true, message: "Kanvas boş görünüyor. Lütfen bir rakam çizin." });
      }
      const arr28 = normalizeCropTo28x28(bw, w, h);
      lastDrawn28 = Uint8Array.from(arr28);
      const { probs } = runMnistCNN(arr28);
      const probsPct = Array.from(probs, (p) => Math.round(p * 10000) / 100);
      const pred = argmax(probs);
      return jsonResponse({
        empty: false,
        original_size: [w, h],
        bbox: { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 },
        grayscale_image: grayToDataUrl(bw, w, h),
        centered_image: grayToDataUrl(arr28, 28, 28),
        prediction: pred,
        confidence: probsPct[pred],
        probabilities: probsPct,
      });
    }

    if (path.endsWith("/api/features")) {
      const source = u.searchParams.get("source") || "last";
      let arr28 = null;
      let sourceLabel = "Canlı Kanvas Çizimi";
      let trueLabel = null;
      if (source === "last" && lastDrawn28) {
        arr28 = lastDrawn28;
      } else {
        const sample = staticData.mnist_samples[Math.floor(Math.random() * staticData.mnist_samples.length)];
        arr28 = Uint8Array.from(sample.pixels.flat());
        trueLabel = sample.label;
        sourceLabel = `MNIST Test Örneği #${sample.index} (Gerçek: ${sample.label})`;
      }

      const { probs, f1, f2 } = runMnistCNN(arr28);
      const pred = argmax(probs);
      const conf = Math.round(probs[pred] * 10000) / 100;

      let f1GlobalMax = 1e-6;
      for (let i = 0; i < f1.length; i++) if (f1[i] > f1GlobalMax) f1GlobalMax = f1[i];
      let f2GlobalMax = 1e-6;
      for (let i = 0; i < f2.length; i++) if (f2[i] > f2GlobalMax) f2GlobalMax = f2[i];

      const conv1Maps = [];
      const conv1Meta = [];
      for (let i = 0; i < 32; i++) {
        const off = i * 196;
        conv1Maps.push(featureMapToDataUrl(f1, off, 14));
        let m = 0;
        for (let k = 0; k < 196; k++) if (f1[off + k] > m) m = f1[off + k];
        conv1Meta.push({ ...staticData.conv1_meta[i], activation: Math.round((m / f1GlobalMax) * 1000) / 10 });
      }

      const conv2Maps = [];
      const conv2Meta = [];
      for (let i = 0; i < 64; i++) {
        const off = i * 49;
        conv2Maps.push(featureMapToDataUrl(f2, off, 7));
        let m = 0;
        for (let k = 0; k < 49; k++) if (f2[off + k] > m) m = f2[off + k];
        conv2Meta.push({ ...staticData.conv2_meta[i], activation: Math.round((m / f2GlobalMax) * 1000) / 10 });
      }

      return jsonResponse({
        source_label: sourceLabel,
        true_label: trueLabel,
        input_image: grayToDataUrl(arr28, 28, 28),
        prediction: pred,
        confidence: conf,
        conv1_count: 32,
        conv1_shape: "14×14",
        conv1_maps: conv1Maps,
        conv1_meta: conv1Meta,
        conv2_count: 64,
        conv2_shape: "7×7",
        conv2_maps: conv2Maps,
        conv2_meta: conv2Meta,
      });
    }

    if (path.endsWith("/api/math/status")) {
      return jsonResponse({
        is_trained: true,
        classes: staticData.math_classes,
        history: staticData.math_history,
        samples: staticData.math_samples,
      });
    }

    if (path.endsWith("/api/math/solve")) {
      const body = JSON.parse(options.body || "{}");
      const { bw, w, h } = await decodeDataUrlToBw(body.image, 18);
      const segs = findCharacterComponents(bw, w, h);
      if (!segs.length) {
        return jsonResponse({ empty: true, message: "Kanvas boş. Örnek: 12 + 5 yazın." });
      }

      const crops28 = segs.map((s) => normalizeCropTo28x28(s.crop, s.cw, s.ch));
      const calibrated = crops28.map((c28, i) => applyGeometricPriors(runMathCNN(c28), segs[i]));
      const chosenIds = decodeBestFormula(calibrated);

      const segments = [];
      const tokens = [];
      for (let i = 0; i < segs.length; i++) {
        const p = calibrated[i];
        const clsId = chosenIds[i];
        const sym = MATH_CLASSES[clsId];
        tokens.push(sym);
        const top3 = Array.from({ length: p.length }, (_, k) => k)
          .sort((a, b) => p[b] - p[a])
          .slice(0, 3)
          .map((k) => ({ symbol: MATH_CLASSES[k], confidence: Math.round(p[k] * 1000) / 10 }));
        const [x0, y0, x1, y1] = segs[i].bbox;
        segments.push({
          symbol: sym,
          confidence: Math.round(p[clsId] * 1000) / 10,
          alternatives: top3,
          image: grayToDataUrl(crops28[i], 28, 28),
          bbox: { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 },
        });
      }

      const [result, errorMsg] = safeEvalMath(tokens.join(""));
      return jsonResponse({
        empty: false,
        segments,
        expression: formatExpression(tokens),
        result,
        error_msg: errorMsg,
      });
    }

    if (path.endsWith("/api/math/eval")) {
      const body = JSON.parse(options.body || "{}");
      const tokens = (body.tokens || []).map(String).filter((t) => MATH_CLASSES.includes(t));
      if (!tokens.length) return jsonResponse({ expression: "-", result: null, error_msg: "İfade boş." });
      const [result, errorMsg] = safeEvalMath(tokens.join(""));
      return jsonResponse({ expression: formatExpression(tokens), result, error_msg: errorMsg });
    }

    return nativeFetch(urlStr, options);
  }

  // Intercept window.fetch for /api/*
  window.fetch = function (input, options) {
    const urlStr = typeof input === "string" ? input : input.url;
    if (urlStr.startsWith("/api/") || urlStr.includes("/api/")) {
      return handleApi(urlStr, options);
    }
    return nativeFetch(input, options);
  };

  // Intercept EventSource for static replay of saved training history
  window.EventSource = function (url) {
    if (!String(url).includes("/api/")) {
      return new NativeEventSource(url);
    }
    const fake = { onmessage: null, onerror: null, _closed: false, close() { this._closed = true; } };
    loadAllAssets().then(() => {
      const isMath = String(url).includes("/api/math/train");
      const hist = isMath ? staticData.math_history : staticData.history;
      const emit = (payload) => {
        if (!fake._closed && typeof fake.onmessage === "function") {
          fake.onmessage({ data: JSON.stringify(payload) });
        }
      };

      if (isMath) {
        emit({ type: "status", message: "Statik mod: önceden eğitilmiş 16 sınıflı model geçmişi oynatılıyor..." });
      } else {
        emit({ type: "start", epochs: hist.length, device: "WEB (Önceden Eğitilmiş)" });
      }

      hist.forEach((rec, idx) => {
        setTimeout(() => {
          emit({ type: "epoch_end", ...rec, epochs: hist.length });
          if (idx === hist.length - 1) {
            setTimeout(() => {
              emit({
                type: "done",
                history: hist,
                best_test_acc: Math.max(...hist.map((h) => h.test_acc)),
              });
            }, 250);
          }
        }, (idx + 1) * 380);
      });
    });
    return fake;
  };
})();
