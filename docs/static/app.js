// ==================== GLOBAL DURUM ====================
let currentStep = 1;
const totalSteps = 6;
let isModelTrained = false;
let isMathTrained = false;
let trainingHistory = [];
let eventSource = null;
let mathEventSource = null;
let evalLoaded = false;

// Formül Kanvası Durumu
let mathDrawing = false;
let mathHasDrawn = false;
let mathColor = "#111827";
let mathBrushSize = 10;
let mathSolveTimer = null;

// Kanvas & Test Hattı Durumu
let isDrawing = false;
let hasDrawn = false;
let brushColor = "#111827";
let brushSize = 22;
let lastPrediction = null;
let currentPipeStage = 1;
let originalCanvasSnapshot = null;

// Canlı Tahmin Kuyruğu
let livePredictInFlight = false;
let livePredictPending = false;
let livePredictTimer = null;
let lastLivePredictAt = 0;
const LIVE_PREDICT_INTERVAL_MS = 180;

// ==================== BAŞLANGIÇ ====================
document.addEventListener("DOMContentLoaded", () => {
  initNavigation();
  initDatasetStep();
  initTrainingStep();
  initEvaluationStep();
  initCanvasStep();
  initFeaturesStep();
  initMathStep();
  initQrShareModal();
  renderEmptyProbBars();
  fetchStatus();
  fetchMathStatus();
  loadRandomSamples();
  loadClassDistribution();
});

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    document.getElementById("deviceBadge").textContent = `Cihaz: ${data.device}`;
    isModelTrained = data.is_trained;
    trainingHistory = data.history || [];
    updateModelBadge();
    if (isModelTrained) {
      const btnTrain = document.getElementById("btnStartTrain");
      if (btnTrain) btnTrain.textContent = "Tekrar Eğit";
    }
    if (trainingHistory.length > 0) {
      renderTrainingHistory(trainingHistory);
      const last = trainingHistory[trainingHistory.length - 1];
      const best = Math.max(...trainingHistory.map((h) => h.test_acc));
      document.getElementById("trainStatusText").textContent =
        `Kaydedilmiş model yüklü (${trainingHistory.length} Epoch — En iyi test doğruluğu: %${best.toFixed(2)})`;
      document.getElementById("trainPercent").textContent = "100%";
      document.getElementById("trainProgressBar").style.width = "100%";
      updateMetricCards(last.epoch, trainingHistory.length, last.train_acc, last.test_acc, last.test_loss);
      runMlpComparison(false);
    }
  } catch (err) {
    showToast("Sunucu durumu alınamadı.");
  }
}

function updateModelBadge() {
  const badge = document.getElementById("modelBadge");
  const warn = document.getElementById("testWarningBadge");
  if (isModelTrained) {
    badge.textContent = "Model Hazır";
    badge.className = "badge badge-ok";
    if (warn) warn.classList.add("hidden");
  } else {
    badge.textContent = "Model Eğitilmedi";
    badge.className = "badge badge-warn";
    if (warn) warn.classList.remove("hidden");
  }
}

// ==================== SUNUM ADIM GEZİNTİSİ ====================
function initNavigation() {
  document.querySelectorAll(".step-btn").forEach((btn) => {
    btn.addEventListener("click", () => goToStep(Number(btn.dataset.step)));
  });

  document.getElementById("btnPrevStep").addEventListener("click", () => {
    if (currentStep > 1) goToStep(currentStep - 1);
  });

  document.getElementById("btnNextStep").addEventListener("click", () => {
    if (currentStep < totalSteps) goToStep(currentStep + 1);
  });

  document.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (e.key === "ArrowRight" && currentStep < totalSteps) goToStep(currentStep + 1);
    if (e.key === "ArrowLeft" && currentStep > 1) goToStep(currentStep - 1);
  });
}

function goToStep(step) {
  currentStep = step;
  document.querySelectorAll(".step-section").forEach((sec) => sec.classList.remove("active"));
  document.getElementById(`step-${step}`).classList.add("active");

  document.querySelectorAll(".step-btn").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.step) === step);
  });

  document.getElementById("btnPrevStep").disabled = step === 1;
  document.getElementById("btnNextStep").disabled = step === totalSteps;
  document.getElementById("slideCounter").textContent = `Adım ${step} / ${totalSteps}`;
  window.scrollTo({ top: 0, behavior: "smooth" });

  // Adım 3 veya 5'e geçildiğinde model hazırsa otomatik yükle
  if (step === 3 && isModelTrained && !evalLoaded) {
    loadEvaluation();
  }
  if (step === 5 && isModelTrained) {
    loadFeatureMaps("last");
  }
}

// ==================== ADIM 1: VERİ SETİ & NORMALİZASYON ====================
function initDatasetStep() {
  const sampleCountSelect = document.getElementById("sampleCount");
  const codeCount = document.getElementById("codeSampleCount");

  sampleCountSelect.addEventListener("change", () => {
    codeCount.textContent = sampleCountSelect.value;
    loadRandomSamples();
  });

  document.getElementById("btnRandomSamples").addEventListener("click", loadRandomSamples);
  document.getElementById("btnRunDatasetCode").addEventListener("click", loadRandomSamples);
}

async function loadClassDistribution() {
  const container = document.getElementById("classDistChart");
  try {
    const res = await fetch("/api/dataset/distribution");
    const data = await res.json();
    const maxCount = Math.max(...data.distribution.map((d) => d.count));

    container.innerHTML = data.distribution
      .map((d) => {
        const hPct = Math.round((d.count / maxCount) * 76);
        return `
          <div class="dist-col" title="Rakam ${d.digit}: ${d.count} adet (%${d.percent})">
            <span class="dist-count">${(d.count / 1000).toFixed(1)}k</span>
            <div class="dist-bar" style="height: ${hPct}px"></div>
            <span class="dist-digit">${d.digit}</span>
          </div>
        `;
      })
      .join("");
  } catch (err) {
    container.innerHTML = `<div class="chart-empty">Dağılım yüklenemedi.</div>`;
  }
}

async function loadRandomSamples() {
  const count = document.getElementById("sampleCount").value;
  const grid = document.getElementById("datasetGrid");
  grid.innerHTML = `<div class="loading-box">MNIST veri setinden ${count} rastgele örnek çekiliyor...</div>`;

  try {
    const res = await fetch(`/api/dataset/random?count=${count}`);
    const data = await res.json();
    grid.innerHTML = "";

    data.samples.forEach((sample, i) => {
      const card = document.createElement("div");
      card.className = "digit-card";
      card.innerHTML = `
        <img src="${sample.image}" alt="MNIST rakam ${sample.label}" />
        <div class="digit-meta">
          <span class="digit-label">Etiket: ${sample.label}</span>
          <span class="digit-idx">#${sample.index}</span>
        </div>
      `;
      card.addEventListener("click", () => {
        document.querySelectorAll(".digit-card").forEach((c) => c.classList.remove("selected"));
        card.classList.add("selected");
        showPixelInspector(sample);
      });
      grid.appendChild(card);

      if (i === 0) {
        card.classList.add("selected");
        showPixelInspector(sample);
      }
    });
  } catch (err) {
    grid.innerHTML = `<div class="loading-box">Veri seti yüklenirken hata oluştu.</div>`;
  }
}

function showPixelInspector(sample) {
  const inspector = document.getElementById("pixelInspector");
  inspector.classList.remove("hidden");
  document.getElementById("inspectorImg").src = sample.image;
  document.getElementById("inspectorTitle").textContent = `Gerçek Etiket: ${sample.label}`;
  document.getElementById("inspectorIndex").textContent = `İndeks #${sample.index}`;

  const flat = sample.pixels.flat();
  const nonZero = flat.filter((v) => v > 0).length;
  const meanRaw = flat.reduce((a, b) => a + b, 0) / flat.length;
  const maxRaw = Math.max(...flat);

  const scaledMean = meanRaw / 255.0;
  const normMin = (0.0 - 0.1307) / 0.3081;
  const normMax = (maxRaw / 255.0 - 0.1307) / 0.3081;

  document.getElementById("inspectorStats").innerHTML = `
    <span>Boyut: 28×28</span>
    <span>Dolu Piksel: ${nonZero}/784</span>
    <span>Ham Ort: ${meanRaw.toFixed(1)}</span>
  `;

  document.getElementById("normPreview").innerHTML = `
    <span class="norm-chip">Ham: [0 .. ${maxRaw}]</span>
    <span class="norm-chip">ToTensor: [0.00 .. ${(maxRaw / 255).toFixed(2)}]</span>
    <span class="norm-chip">Normalize: [${normMin.toFixed(2)} .. +${normMax.toFixed(2)}]</span>
  `;
}

// ==================== ADIM 2: MODEL EĞİTİMİ & MLP KIYASLAMA ====================
function initTrainingStep() {
  document.querySelectorAll(".code-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".code-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      const target = tab.dataset.codetab;
      ["cnn", "loop", "mlp"].forEach((id) => {
        document.getElementById(`code-${id}`).classList.toggle("hidden", target !== id);
      });
    });
  });

  document.getElementById("btnStartTrain").addEventListener("click", startTraining);
  document.getElementById("btnCompareMlp").addEventListener("click", () => runMlpComparison(true));
  const btnOverfit = document.getElementById("btnToggleOverfit");
  if (btnOverfit) {
    btnOverfit.addEventListener("click", toggleOverfitDemo);
  }
}

function startTraining() {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }

  const epochs = document.getElementById("epochSelect").value;
  const batchSize = document.getElementById("batchSelect").value;
  const btn = document.getElementById("btnStartTrain");

  btn.disabled = true;
  btn.textContent = "Eğitiliyor...";
  evalLoaded = false;
  trainingHistory = [];
  renderTrainingHistory([]);
  document.getElementById("trainProgressBar").style.width = "2%";
  document.getElementById("trainPercent").textContent = "0%";
  document.getElementById("trainStatusText").textContent = "Eğitim başlatılıyor...";

  const url = `/api/train/stream?epochs=${epochs}&batch_size=${batchSize}&lr=0.001`;
  eventSource = new EventSource(url);

  eventSource.onmessage = (event) => {
    const msg = JSON.parse(event.data);

    if (msg.type === "start") {
      document.getElementById("trainStatusText").textContent =
        `Model ${msg.device.toUpperCase()} üzerinde ${msg.epochs} Epoch için eğitiliyor...`;
    } else if (msg.type === "batch") {
      const overallPct = (((msg.epoch - 1) + msg.batch / msg.total_batches) / msg.epochs) * 100;
      document.getElementById("trainProgressBar").style.width = `${overallPct.toFixed(1)}%`;
      document.getElementById("trainPercent").textContent = `${overallPct.toFixed(0)}%`;
      document.getElementById("trainStatusText").textContent =
        `Epoch ${msg.epoch}/${msg.epochs} — Batch ${msg.batch}/${msg.total_batches} (Anlık Eğitim Doğruluğu: %${msg.train_acc.toFixed(2)})`;
      document.getElementById("metricEpoch").textContent = `${msg.epoch} / ${msg.epochs}`;
      document.getElementById("metricTrainAcc").textContent = `%${msg.train_acc.toFixed(2)}`;
    } else if (msg.type === "epoch_end") {
      trainingHistory.push(msg);
      renderTrainingHistory(trainingHistory);
      updateMetricCards(msg.epoch, Number(epochs), msg.train_acc, msg.test_acc, msg.test_loss);
    } else if (msg.type === "done") {
      eventSource.close();
      eventSource = null;
      isModelTrained = true;
      updateModelBadge();
      btn.disabled = false;
      btn.textContent = "Tekrar Eğit";
      document.getElementById("trainProgressBar").style.width = "100%";
      document.getElementById("trainPercent").textContent = "100%";
      document.getElementById("trainStatusText").textContent =
        `Eğitim tamamlandı! En yüksek test doğruluğu: %${msg.best_test_acc.toFixed(2)}`;
      showToast(`Model eğitimi tamamlandı (%${msg.best_test_acc.toFixed(2)} doğruluk)`);
    } else if (msg.type === "error") {
      eventSource.close();
      eventSource = null;
      btn.disabled = false;
      btn.textContent = "Eğitimi Başlat";
      showToast(`Hata: ${msg.message}`);
    }
  };

  eventSource.onerror = () => {
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    btn.disabled = false;
    btn.textContent = "Eğitimi Başlat";
    showToast("Eğitim bağlantısı kesildi.");
  };
}

async function runMlpComparison(force = false) {
  const btn = document.getElementById("btnCompareMlp");
  const box = document.getElementById("mlpCompareResult");
  btn.disabled = true;
  btn.textContent = "Hesaplanıyor...";
  box.innerHTML = `<div class="chart-empty">Klasik MLP (2 Epoch) eğitilip CNN ile karşılaştırılıyor...</div>`;

  try {
    const res = await fetch(`/api/compare-mlp${force ? "?force=1" : ""}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Hata");

    const cnnAccText = data.cnn.test_acc != null ? `%${data.cnn.test_acc.toFixed(2)}` : "Eğitim bekleniyor";
    const cnnLossText = data.cnn.test_loss != null ? data.cnn.test_loss.toFixed(4) : "-";

    box.innerHTML = `
      <div class="compare-grid">
        <div class="compare-col">
          <h5>${data.mlp.name} <span class="badge badge-muted">Klasik</span></h5>
          <div class="compare-kv"><span>Mimari</span><strong>${data.mlp.architecture}</strong></div>
          <div class="compare-kv"><span>Parametre</span><strong>${data.mlp.params.toLocaleString("tr-TR")}</strong></div>
          <div class="compare-kv"><span>Test Doğruluğu</span><strong class="text-amber">%${data.mlp.test_acc.toFixed(2)}</strong></div>
          <div class="compare-kv"><span>Test Kaybı</span><strong>${data.mlp.test_loss.toFixed(4)}</strong></div>
          <div class="compare-kv"><span>2B Konum Algısı</span><strong>Yok</strong></div>
        </div>
        <div class="compare-col winner">
          <h5>${data.cnn.name} <span class="badge badge-ok">Önerilen</span></h5>
          <div class="compare-kv"><span>Mimari</span><strong>Conv32 → Conv64 → FC</strong></div>
          <div class="compare-kv"><span>Parametre</span><strong>${data.cnn.params.toLocaleString("tr-TR")}</strong></div>
          <div class="compare-kv"><span>Test Doğruluğu</span><strong class="text-emerald">${cnnAccText}</strong></div>
          <div class="compare-kv"><span>Test Kaybı</span><strong>${cnnLossText}</strong></div>
          <div class="compare-kv"><span>2B Konum Algısı</span><strong class="text-cyan">Yüksek (Filtreler)</strong></div>
        </div>
      </div>
    `;
  } catch (err) {
    box.innerHTML = `<div class="chart-empty">Karşılaştırma başarısız: ${err.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "MLP ile Karşılaştır";
  }
}

let overfitLoaded = false;
let overfitVisible = false;

async function toggleOverfitDemo() {
  const body = document.getElementById("overfitDemoBody");
  const btn = document.getElementById("btnToggleOverfit");
  overfitVisible = !overfitVisible;

  if (!overfitVisible) {
    body.classList.add("hidden");
    btn.textContent = "50 Epoch Grafiğini Göster";
    return;
  }

  body.classList.remove("hidden");
  btn.textContent = "Grafiği Gizle";

  if (!overfitLoaded) {
    body.innerHTML = `<div class="chart-empty">50 Epoch aşırı öğrenme verisi yükleniyor...</div>`;
    try {
      const res = await fetch("/api/overfit-demo");
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Hata");
      overfitLoaded = true;
      renderOverfitDemo(data);
    } catch (err) {
      body.innerHTML = `<div class="chart-empty">Deney verisi alınamadı: ${err.message}</div>`;
    }
  }
}

function renderOverfitDemo(data) {
  const body = document.getElementById("overfitDemoBody");
  const hist = data.history || [];
  if (!hist.length) return;

  const lossIncreasePct =
    data.best_test_loss > 0
      ? (((data.final_test_loss - data.best_test_loss) / data.best_test_loss) * 100).toFixed(0)
      : "0";
  const accGap = (data.final_train_acc - data.final_test_acc).toFixed(2);

  body.innerHTML = `
    <div class="overfit-summary">
      <div class="overfit-pill">
        <span>En İyi Test Kaybı</span>
        <strong class="text-emerald">${data.best_test_loss.toFixed(4)} (Epoch ${data.best_loss_epoch})</strong>
      </div>
      <div class="overfit-pill">
        <span>50. Epoch Test Kaybı</span>
        <strong class="text-rose">${data.final_test_loss.toFixed(4)} (+%${lossIncreasePct} artış)</strong>
      </div>
      <div class="overfit-pill">
        <span>50. Epoch Eğitim / Test</span>
        <strong class="text-amber">%${data.final_train_acc.toFixed(2)} / %${data.final_test_acc.toFixed(2)}</strong>
      </div>
      <div class="overfit-pill">
        <span>Ezberleme Farkı (Gap)</span>
        <strong class="text-cyan">%${accGap}</strong>
      </div>
    </div>

    <div class="overfit-charts-grid">
      <div class="overfit-chart-card">
        <div class="chart-header">
          <h4>Kayıp (Loss) — 1..${data.epochs} Epoch</h4>
          <div class="chart-legend">
            <span><i class="leg-dot leg-cyan"></i> Eğitim Kaybı</span>
            <span><i class="leg-dot leg-rose"></i> Test Kaybı</span>
          </div>
        </div>
        <div id="overfitLossChart" class="overfit-svg-box"></div>
      </div>

      <div class="overfit-chart-card">
        <div class="chart-header">
          <h4>Doğruluk (%) — 1..${data.epochs} Epoch</h4>
          <div class="chart-legend">
            <span><i class="leg-dot leg-cyan"></i> Eğitim</span>
            <span><i class="leg-dot leg-emerald"></i> Test</span>
          </div>
        </div>
        <div id="overfitAccChart" class="overfit-svg-box"></div>
      </div>
    </div>

    <div class="overfit-note">
      <strong>Yorum:</strong> Dropout olmadan ${data.epochs} tur eğitilen model (${data.train_samples.toLocaleString("tr-TR")} eğitim / ${data.test_samples.toLocaleString("tr-TR")} test görüntüsü), <strong>Epoch ${data.best_loss_epoch}</strong> sonrasında veriyi ezberlemeye başlar: eğitim kaybı sıfıra inerken <strong>test kaybı yükselir</strong>. Sonraki adımlar (3–5) bu modeli <u>kullanmaz</u>; kayıtlı sağlıklı CNN ile devam eder.
    </div>
  `;

  drawOverfitSvg(
    "overfitLossChart",
    hist,
    "train_loss",
    "test_loss",
    "#22d3ee",
    "#f43f5e",
    data.best_loss_epoch,
    false
  );
  drawOverfitSvg(
    "overfitAccChart",
    hist,
    "train_acc",
    "test_acc",
    "#22d3ee",
    "#10b981",
    data.best_loss_epoch,
    true
  );
}

function drawOverfitSvg(containerId, hist, keyA, keyB, colorA, colorB, bestEpoch, isAcc) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const W = 380;
  const H = 165;
  const padL = 38;
  const padR = 12;
  const padT = 14;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const vals = hist.flatMap((h) => [h[keyA], h[keyB]]);
  const minVal = isAcc ? Math.max(0, Math.floor(Math.min(...vals) / 5) * 5 - 2) : 0;
  const maxVal = isAcc ? 100 : Math.max(0.2, Math.max(...vals) * 1.1);
  const span = Math.max(1e-6, maxVal - minVal);

  const xOf = (idx) => padL + (idx / Math.max(1, hist.length - 1)) * plotW;
  const yOf = (val) => padT + plotH - ((val - minVal) / span) * plotH;

  const ptsA = hist.map((h, i) => `${xOf(i).toFixed(1)},${yOf(h[keyA]).toFixed(1)}`).join(" ");
  const ptsB = hist.map((h, i) => `${xOf(i).toFixed(1)},${yOf(h[keyB]).toFixed(1)}`).join(" ");

  const bestIdx = Math.max(0, bestEpoch - 1);
  const bestX = xOf(bestIdx);

  const ticks = [0, 0.5, 1].map((t) => {
    const v = minVal + span * t;
    const y = yOf(v);
    const lbl = isAcc ? `${v.toFixed(0)}%` : v.toFixed(2);
    return `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="3 3" />
      <text x="${padL - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="9" font-family="JetBrains Mono">${lbl}</text>
    `;
  }).join("");

  const xTicks = [1, 10, 20, 30, 40, hist.length]
    .filter((ep, idx, arr) => ep <= hist.length && arr.indexOf(ep) === idx)
    .map((ep) => {
      const x = xOf(ep - 1);
      return `<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="#94a3b8" font-size="9" font-family="JetBrains Mono">${ep}</text>`;
    }).join("");

  el.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
      ${ticks}
      <line x1="${bestX.toFixed(1)}" y1="${padT}" x2="${bestX.toFixed(1)}" y2="${padT + plotH}" stroke="#fbbf24" stroke-width="1.2" stroke-dasharray="4 3" />
      <text x="${Math.min(W - 55, bestX + 4).toFixed(1)}" y="${padT + 10}" fill="#fbbf24" font-size="8.5" font-family="JetBrains Mono">En iyi: E${bestEpoch}</text>
      <polyline fill="none" stroke="${colorA}" stroke-width="2" points="${ptsA}" />
      <polyline fill="none" stroke="${colorB}" stroke-width="2.2" points="${ptsB}" />
      ${xTicks}
    </svg>
  `;
}

function updateMetricCards(epoch, total, trainAcc, testAcc, testLoss) {
  document.getElementById("metricEpoch").textContent = `${epoch} / ${total}`;
  document.getElementById("metricTrainAcc").textContent = `%${trainAcc.toFixed(2)}`;
  document.getElementById("metricTestAcc").textContent = `%${testAcc.toFixed(2)}`;
  document.getElementById("metricTestLoss").textContent = testLoss.toFixed(4);
}

function renderTrainingHistory(history) {
  const tbody = document.getElementById("epochTableBody");
  if (!history || history.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-row">Henüz tamamlanmış epoch yok.</td></tr>`;
    document.getElementById("accuracyChart").innerHTML =
      `<div class="chart-empty">Eğitim başladığında her epoch sonucu burada çizilecek.</div>`;
    return;
  }

  tbody.innerHTML = history
    .map(
      (h) => `
      <tr>
        <td>#${h.epoch}</td>
        <td>${h.train_loss.toFixed(4)}</td>
        <td class="text-cyan">%${h.train_acc.toFixed(2)}</td>
        <td>${h.test_loss.toFixed(4)}</td>
        <td class="text-emerald"><strong>%${h.test_acc.toFixed(2)}</strong></td>
        <td>${h.duration} sn</td>
      </tr>
    `
    )
    .join("");

  drawAccuracyChart(history);
}

function drawAccuracyChart(history) {
  const container = document.getElementById("accuracyChart");
  const w = 580;
  const h = 185;
  const padL = 46;
  const padR = 20;
  const padT = 18;
  const padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const allVals = history.flatMap((d) => [d.train_acc, d.test_acc]);
  const minVal = Math.max(0, Math.floor((Math.min(...allVals) - 2) / 2) * 2);
  const maxVal = 100;
  const range = Math.max(2, maxVal - minVal);

  const xPos = (idx) => {
    if (history.length === 1) return padL + plotW / 2;
    return padL + (idx / (history.length - 1)) * plotW;
  };
  const yPos = (val) => padT + ((maxVal - val) / range) * plotH;

  const gridLines = [0, 0.25, 0.5, 0.75, 1]
    .map((t) => {
      const val = maxVal - t * range;
      const y = padT + t * plotH;
      return `
        <line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="rgba(148,163,184,0.16)" stroke-dasharray="3,3" />
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="10" font-family="JetBrains Mono">%${val.toFixed(0)}</text>
      `;
    })
    .join("");

  const trainPoints = history.map((d, i) => `${xPos(i)},${yPos(d.train_acc)}`).join(" ");
  const testPoints = history.map((d, i) => `${xPos(i)},${yPos(d.test_acc)}`).join(" ");

  const dots = history
    .map((d, i) => {
      const x = xPos(i);
      const yt = yPos(d.train_acc);
      const yv = yPos(d.test_acc);
      return `
        <circle cx="${x}" cy="${yt}" r="4.5" fill="#22d3ee" />
        <circle cx="${x}" cy="${yv}" r="5" fill="#10b981" stroke="#090d16" stroke-width="1.5" />
        <text x="${x}" y="${yv - 10}" text-anchor="middle" fill="#6ee7b7" font-size="10" font-weight="700" font-family="JetBrains Mono">%${d.test_acc.toFixed(1)}</text>
        <text x="${x}" y="${h - 8}" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="JetBrains Mono">E${d.epoch}</text>
      `;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="100%">
      ${gridLines}
      ${history.length > 1 ? `<polyline fill="none" stroke="#22d3ee" stroke-width="2.5" points="${trainPoints}" />` : ""}
      ${history.length > 1 ? `<polyline fill="none" stroke="#10b981" stroke-width="3" points="${testPoints}" />` : ""}
      ${dots}
    </svg>
  `;
}

// ==================== ADIM 3: MODEL DEĞERLENDİRME ====================
function initEvaluationStep() {
  document.getElementById("btnRunEval").addEventListener("click", loadEvaluation);
}

async function loadEvaluation() {
  if (!isModelTrained) {
    showToast("Önce 2. adımda modeli eğitin.");
    return;
  }

  const btn = document.getElementById("btnRunEval");
  const cmWrap = document.getElementById("confusionMatrixWrap");
  btn.disabled = true;
  btn.textContent = "Değerlendiriliyor...";
  cmWrap.innerHTML = `<div class="loading-box">10.000 test görüntüsü üzerinde Confusion Matrix hesaplanıyor...</div>`;

  try {
    const res = await fetch("/api/evaluate");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Hata");

    evalLoaded = true;
    const badge = document.getElementById("evalSummaryBadge");
    badge.textContent = `Doğruluk: %${data.overall_acc.toFixed(2)} (${data.errors} hata / 10.000)`;
    badge.className = "badge badge-ok";

    renderConfusionMatrix(data.confusion_matrix);
    renderPerClassTable(data.per_class);
    renderMisclassified(data.misclassified, data.top_confusions);
  } catch (err) {
    cmWrap.innerHTML = `<div class="loading-box">Değerlendirme hatası: ${err.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "10.000 Test Verisinde Değerlendir";
  }
}

function renderConfusionMatrix(cm) {
  const wrap = document.getElementById("confusionMatrixWrap");
  const hoverBar = document.getElementById("cmHoverInfo");
  const maxDiag = Math.max(...cm.map((row, i) => row[i]), 1);
  const maxOff = Math.max(
    ...cm.flatMap((row, r) => row.filter((_, c) => r !== c)),
    1
  );

  let html = `<table class="cm-table"><thead><tr><th>G \\ T</th>`;
  for (let c = 0; c < 10; c++) html += `<th>${c}</th>`;
  html += `</tr></thead><tbody>`;

  for (let r = 0; r < 10; r++) {
    html += `<tr><th>${r}</th>`;
    for (let c = 0; c < 10; c++) {
      const val = cm[r][c];
      let bg = "rgba(15, 23, 42, 0.7)";
      let color = "#64748b";
      if (r === c) {
        const alpha = 0.22 + (val / maxDiag) * 0.65;
        bg = `rgba(16, 185, 129, ${alpha.toFixed(2)})`;
        color = "#ffffff";
      } else if (val > 0) {
        const alpha = 0.2 + (val / maxOff) * 0.65;
        bg = `rgba(239, 68, 68, ${alpha.toFixed(2)})`;
        color = "#fee2e2";
      }
      html += `<td class="cm-cell" data-r="${r}" data-c="${c}" data-v="${val}" style="background:${bg};color:${color}">${val}</td>`;
    }
    html += `</tr>`;
  }
  html += `</tbody></table>`;
  wrap.innerHTML = html;

  wrap.querySelectorAll(".cm-cell").forEach((cell) => {
    cell.addEventListener("mouseenter", () => {
      const r = cell.dataset.r;
      const c = cell.dataset.c;
      const v = cell.dataset.v;
      hoverBar.textContent =
        r === c
          ? `Doğru Tahmin — Gerçek: ${r}, Tahmin: ${c} → ${v} örnek doğru bilindi.`
          : `Hatalı Tahmin — Gerçek: ${r} iken model ${c} tahmin etti → ${v} örnek.`;
    });
  });
}

function renderPerClassTable(perClass) {
  const tbody = document.getElementById("perClassTableBody");
  tbody.innerHTML = perClass
    .map(
      (c) => `
      <tr>
        <td><strong>${c.digit}</strong></td>
        <td>%${c.precision.toFixed(2)}</td>
        <td>%${c.recall.toFixed(2)}</td>
        <td class="text-emerald"><strong>%${c.f1.toFixed(2)}</strong></td>
        <td class="${c.errors > 20 ? "text-amber" : ""}">${c.errors}</td>
      </tr>
    `
    )
    .join("");
}

function renderMisclassified(list, topConfusions) {
  const grid = document.getElementById("misclassifiedGrid");
  const topText = document.getElementById("topConfusionsText");

  if (topConfusions && topConfusions.length > 0) {
    topText.textContent =
      "En sık karışanlar: " +
      topConfusions.slice(0, 3).map((x) => `${x.true_label}→${x.pred_label} (${x.count})`).join(", ");
  }

  if (!list || list.length === 0) {
    grid.innerHTML = `<div class="chart-empty">Hatalı tahmin bulunamadı!</div>`;
    return;
  }

  grid.innerHTML = list
    .map(
      (item) => `
      <div class="err-card">
        <img src="${item.image}" alt="Hatalı örnek #${item.index}" />
        <div class="err-tags">
          <span class="tag-true">G:${item.true_label}</span>
          <span class="tag-pred">T:${item.pred_label}</span>
        </div>
        <span class="err-conf">Güven: %${item.confidence.toFixed(1)}</span>
      </div>
    `
    )
    .join("");
}

// ==================== ADIM 4: KANVAS, CANLI TAHMİN & STRES TESTİ ====================
function initCanvasStep() {
  const canvas = document.getElementById("drawCanvas");
  const ctx = canvas.getContext("2d");

  resetCanvasSurface();

  const getCoords = (e) => {
    const rect = canvas.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    return {
      x: ((clientX - rect.left) / rect.width) * canvas.width,
      y: ((clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const startDraw = (e) => {
    e.preventDefault();
    isDrawing = true;
    hasDrawn = true;
    lastPrediction = null;
    currentPipeStage = 1;
    updateStepCounter();
    document.getElementById("canvasHint").classList.add("hidden");
    const { x, y } = getCoords(e);
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = brushColor;
    ctx.lineWidth = brushSize;
    ctx.lineTo(x + 0.1, y + 0.1);
    ctx.stroke();
    scheduleLivePredict(false);
  };

  const draw = (e) => {
    if (!isDrawing) return;
    e.preventDefault();
    const { x, y } = getCoords(e);
    ctx.lineTo(x, y);
    ctx.stroke();
    scheduleLivePredict(false);
  };

  const endDraw = () => {
    if (!isDrawing) return;
    isDrawing = false;
    ctx.closePath();
    originalCanvasSnapshot = ctx.getImageData(0, 0, canvas.width, canvas.height);
    scheduleLivePredict(true);
  };

  canvas.addEventListener("mousedown", startDraw);
  canvas.addEventListener("mousemove", draw);
  window.addEventListener("mouseup", endDraw);

  canvas.addEventListener("touchstart", startDraw, { passive: false });
  canvas.addEventListener("touchmove", draw, { passive: false });
  window.addEventListener("touchend", endDraw);

  // Renk Paleti
  document.querySelectorAll(".swatch").forEach((sw) => {
    sw.addEventListener("click", () => {
      document.querySelectorAll(".swatch").forEach((s) => s.classList.remove("active"));
      sw.classList.add("active");
      brushColor = sw.dataset.color;
    });
  });

  // Fırça Kalınlığı
  const brushSlider = document.getElementById("brushSize");
  brushSlider.addEventListener("input", () => {
    brushSize = Number(brushSlider.value);
    document.getElementById("brushVal").textContent = brushSize;
  });

  // Temizle
  document.getElementById("btnClearCanvas").addEventListener("click", () => {
    resetCanvasSurface();
    resetPipelinePreviews();
  });

  // Stres Testi Butonları
  document.getElementById("btnRotateLeft").addEventListener("click", () => rotateCanvas(-15));
  document.getElementById("btnRotateRight").addEventListener("click", () => rotateCanvas(15));
  document.getElementById("btnAddNoise").addEventListener("click", addCanvasNoise);
  document.getElementById("btnRestoreDraw").addEventListener("click", restoreOriginalDrawing);

  // Alt sekme tıklamaları
  document.querySelectorAll(".pipe-tab").forEach((tab) => {
    tab.addEventListener("click", () => setPipeStage(Number(tab.dataset.pipe)));
  });

  // Adım Adım İlerlet
  document.getElementById("btnStepPipeline").addEventListener("click", async () => {
    if (!hasDrawn) {
      showToast("Önce kanvasa bir rakam çizin.");
      return;
    }
    if (!lastPrediction) {
      const ok = await runPredictionRequest();
      if (!ok) return;
      revealStage(1);
      currentPipeStage = 2;
      updateStepCounter();
    } else if (currentPipeStage === 2) {
      revealStage(2);
      currentPipeStage = 3;
      updateStepCounter();
    } else {
      revealStage(3);
      currentPipeStage = 1;
      updateStepCounter();
    }
  });

  // Tümünü Çalıştır
  document.getElementById("btnPredictAll").addEventListener("click", async () => {
    if (!hasDrawn) {
      showToast("Önce kanvasa bir rakam çizin.");
      return;
    }
    const ok = await runPredictionRequest();
    if (!ok) return;
    updateStageData(1);
    updateStageData(2);
    updateStageData(3);
    setPipeStage(3);
    currentPipeStage = 1;
    updateStepCounter();
  });
}

function rotateCanvas(degrees) {
  if (!hasDrawn) {
    showToast("Önce kanvasa bir rakam çizin.");
    return;
  }
  const canvas = document.getElementById("drawCanvas");
  const ctx = canvas.getContext("2d");
  const off = document.createElement("canvas");
  off.width = canvas.width;
  off.height = canvas.height;
  off.getContext("2d").drawImage(canvas, 0, 0);

  ctx.save();
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.translate(canvas.width / 2, canvas.height / 2);
  ctx.rotate((degrees * Math.PI) / 180);
  ctx.drawImage(off, -canvas.width / 2, -canvas.height / 2);
  ctx.restore();
  scheduleLivePredict(true);
}

function addCanvasNoise() {
  if (!hasDrawn) {
    showToast("Önce kanvasa bir rakam çizin.");
    return;
  }
  const canvas = document.getElementById("drawCanvas");
  const ctx = canvas.getContext("2d");
  for (let i = 0; i < 90; i++) {
    const x = Math.random() * canvas.width;
    const y = Math.random() * canvas.height;
    const r = 2 + Math.random() * 5;
    ctx.fillStyle = Math.random() > 0.35 ? "#1e293b" : "#94a3b8";
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
  scheduleLivePredict(true);
}

function restoreOriginalDrawing() {
  if (!originalCanvasSnapshot) {
    showToast("Geri yüklenecek çizim yok.");
    return;
  }
  const canvas = document.getElementById("drawCanvas");
  canvas.getContext("2d").putImageData(originalCanvasSnapshot, 0, 0);
  scheduleLivePredict(true);
}

function resetCanvasSurface() {
  const canvas = document.getElementById("drawCanvas");
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  hasDrawn = false;
  lastPrediction = null;
  originalCanvasSnapshot = null;
  currentPipeStage = 1;
  updateStepCounter();
  document.getElementById("canvasHint").classList.remove("hidden");
}

function resetPipelinePreviews() {
  clearTimeout(livePredictTimer);
  livePredictPending = false;

  document.getElementById("liveDigit").textContent = "-";
  document.getElementById("liveConf").textContent = "%0.00";

  document.getElementById("previewGrayscale").classList.add("hidden");
  document.getElementById("emptyGrayscale").classList.remove("hidden");
  document.getElementById("metaGrayscale").textContent = "RGB → Tek Kanal (0–255)";

  document.getElementById("previewCentered").classList.add("hidden");
  document.getElementById("emptyCentered").classList.remove("hidden");
  document.getElementById("metaCentered").textContent = "Hedef: 28 × 28 piksel";

  document.getElementById("predDigit").textContent = "-";
  document.getElementById("predConfidence").textContent = "%0.00";
  document.getElementById("predDescription").textContent =
    "Çizim yaparken siyah-beyaz dönüşüm, 28×28 ortalama ve 0–9 olasılıkları aynı anda güncellenir.";
  renderEmptyProbBars();
  [1, 2, 3].forEach((n) => {
    const card = document.getElementById(`pipe-card-${n}`);
    if (card) card.classList.remove("highlighted");
  });
}

function scheduleLivePredict(immediate = false) {
  const toggle = document.getElementById("livePredictToggle");
  if (!toggle || !toggle.checked || !isModelTrained || !hasDrawn) return;

  if (livePredictInFlight) {
    livePredictPending = true;
    return;
  }

  const now = Date.now();
  const elapsed = now - lastLivePredictAt;
  clearTimeout(livePredictTimer);

  if (immediate || elapsed >= LIVE_PREDICT_INTERVAL_MS) {
    executeLivePredict();
  } else {
    livePredictTimer = setTimeout(executeLivePredict, LIVE_PREDICT_INTERVAL_MS - elapsed);
  }
}

async function executeLivePredict() {
  if (!hasDrawn || !isModelTrained) return;
  livePredictInFlight = true;
  livePredictPending = false;
  lastLivePredictAt = Date.now();

  const ok = await runPredictionRequest(true);
  livePredictInFlight = false;

  if (ok && lastPrediction && hasDrawn) {
    updateStageData(1);
    updateStageData(2);
    updateStageData(3);
  }

  if (livePredictPending && hasDrawn) {
    scheduleLivePredict(false);
  }
}

function setPipeStage(stageNum) {
  document.querySelectorAll(".pipe-tab").forEach((t) => {
    t.classList.toggle("active", Number(t.dataset.pipe) === stageNum);
  });
  document.querySelectorAll(".pipe-stage").forEach((s) => s.classList.remove("active"));
  const stageEl = document.getElementById(`pipe-stage-${stageNum}`);
  if (stageEl) stageEl.classList.add("active");

  [1, 2, 3].forEach((n) => {
    const card = document.getElementById(`pipe-card-${n}`);
    if (card) card.classList.toggle("highlighted", n === stageNum);
  });
}

function updateStepCounter() {
  document.getElementById("pipelineStepCounter").textContent = `${currentPipeStage}/3`;
}

async function runPredictionRequest(silent = false) {
  if (!isModelTrained) {
    if (!silent) showToast("Model henüz eğitilmedi! Önce 2. adımda modeli eğitin.");
    return false;
  }
  const canvas = document.getElementById("drawCanvas");
  const dataUrl = canvas.toDataURL("image/png");

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl }),
    });
    const data = await res.json();
    if (!res.ok) {
      if (!silent) showToast(data.error || "Tahmin yapılamadı.");
      return false;
    }
    if (data.empty) {
      if (!silent) showToast(data.message);
      return false;
    }
    lastPrediction = data;
    return true;
  } catch (err) {
    if (!silent) showToast("Sunucuya bağlanılamadı.");
    return false;
  }
}

function updateStageData(stageNum) {
  if (!lastPrediction) return;

  if (stageNum === 1) {
    const img = document.getElementById("previewGrayscale");
    img.src = lastPrediction.grayscale_image;
    img.classList.remove("hidden");
    document.getElementById("emptyGrayscale").classList.add("hidden");
    const [w, h] = lastPrediction.original_size;
    document.getElementById("metaGrayscale").textContent = `${w}×${h} RGB → Siyah-Beyaz`;
  } else if (stageNum === 2) {
    const img = document.getElementById("previewCentered");
    img.src = lastPrediction.centered_image;
    img.classList.remove("hidden");
    document.getElementById("emptyCentered").classList.add("hidden");
    const b = lastPrediction.bbox;
    document.getElementById("metaCentered").textContent =
      `Kırpılan: ${b.w}×${b.h} → 28×28 Ortalanmış`;
  } else if (stageNum === 3) {
    document.getElementById("liveDigit").textContent = lastPrediction.prediction;
    document.getElementById("liveConf").textContent = `%${lastPrediction.confidence.toFixed(2)}`;
    document.getElementById("predDigit").textContent = lastPrediction.prediction;
    document.getElementById("predConfidence").textContent = `%${lastPrediction.confidence.toFixed(2)}`;
    document.getElementById("predDescription").textContent =
      `CNN modeli çizilen şeklin %${lastPrediction.confidence.toFixed(2)} ihtimalle "${lastPrediction.prediction}" rakamı olduğunu tahmin etti.`;
    renderProbBars(lastPrediction.probabilities, lastPrediction.prediction);
  }
}

function revealStage(stageNum) {
  updateStageData(stageNum);
  setPipeStage(stageNum);
}

function renderEmptyProbBars() {
  renderProbBars(new Array(10).fill(0), -1);
}

function renderProbBars(probs, topDigit) {
  const container = document.getElementById("probBars");
  container.innerHTML = probs
    .map((p, digit) => {
      const isTop = digit === topDigit;
      return `
        <div class="prob-row ${isTop ? "top" : ""}">
          <span class="prob-digit">${digit}</span>
          <div class="prob-track">
            <div class="prob-fill" style="width: ${Math.max(0, Math.min(100, p))}%"></div>
          </div>
          <span class="prob-val">%${p.toFixed(2)}</span>
        </div>
      `;
    })
    .join("");
}

// ==================== ADIM 5: CNN NE GÖRÜYOR? (FEATURE MAPS) ====================
function initFeaturesStep() {
  document.getElementById("btnFeatLast").addEventListener("click", () => loadFeatureMaps("last"));
  document.getElementById("btnFeatRandom").addEventListener("click", () => loadFeatureMaps("random"));
}

async function loadFeatureMaps(source = "last") {
  if (!isModelTrained) {
    showToast("Önce 2. adımda modeli eğitin.");
    return;
  }

  const c1 = document.getElementById("conv1Grid");
  const c2 = document.getElementById("conv2Grid");
  c1.innerHTML = `<div class="loading-box">Conv1 özellikleri çıkarılıyor...</div>`;
  c2.innerHTML = `<div class="loading-box">Conv2 özellikleri çıkarılıyor...</div>`;

  try {
    const res = await fetch(`/api/features?source=${source}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Hata");

    document.getElementById("featSourceTitle").textContent = `Kaynak: ${data.source_label}`;
    document.getElementById("featPredBadge").textContent =
      `Tahmin: ${data.prediction} (%${data.confidence.toFixed(2)})`;

    const inputImg = document.getElementById("featInputImg");
    inputImg.src = data.input_image;
    inputImg.classList.remove("hidden");
    document.getElementById("featInputPlaceholder").classList.add("hidden");

    c1.innerHTML = data.conv1_maps
      .map(
        (src, i) => `
        <div class="feat-tile" data-layer="conv1" data-idx="${i}">
          <img src="${src}" alt="Conv1 filtre ${i + 1}" />
          <span>#${i + 1}</span>
        </div>
      `
      )
      .join("");

    c2.innerHTML = data.conv2_maps
      .slice(0, 32)
      .map(
        (src, i) => `
        <div class="feat-tile" data-layer="conv2" data-idx="${i}">
          <img src="${src}" alt="Conv2 filtre ${i + 1}" />
          <span>#${i + 1}</span>
        </div>
      `
      )
      .join("");

    bindFilterHoverTooltips(data.conv1_meta || [], data.conv2_meta || []);
  } catch (err) {
    c1.innerHTML = `<div class="chart-empty">Özellik haritaları alınamadı: ${err.message}</div>`;
    c2.innerHTML = "";
  }
}

function bindFilterHoverTooltips(conv1Meta, conv2Meta) {
  const tip = document.getElementById("filterTooltip");
  if (!tip) return;

  const positionTip = (e) => {
    const pad = 16;
    const tipRect = tip.getBoundingClientRect();
    let x = e.clientX + pad;
    let y = e.clientY + pad;
    if (x + tipRect.width > window.innerWidth - 10) {
      x = e.clientX - tipRect.width - pad;
    }
    if (y + tipRect.height > window.innerHeight - 10) {
      y = e.clientY - tipRect.height - pad;
    }
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${Math.max(8, y)}px`;
  };

  const showForTile = (tile, e) => {
    const layer = tile.dataset.layer;
    const idx = Number(tile.dataset.idx);
    const meta = layer === "conv1" ? conv1Meta[idx] : conv2Meta[idx];
    if (!meta) return;

    const matrixHtml = meta.weights
      ? `<div class="ft-matrix">${meta.weights
          .flat()
          .map((v) => `<span class="${v >= 0 ? "w-pos" : "w-neg"}">${v > 0 ? "+" : ""}${v.toFixed(2)}</span>`)
          .join("")}</div>`
      : "";

    tip.innerHTML = `
      <div class="ft-head">
        <strong>${layer === "conv1" ? "Conv1 (3×3)" : "Conv2 (5×5 Etkin)"} · Filtre #${meta.index}</strong>
        <span class="ft-act">Tepki: %${meta.activation.toFixed(0)}</span>
      </div>
      <div class="ft-pattern">${meta.pattern}</div>
      <div class="ft-body">
        <div class="ft-kernel-wrap">
          <img src="${meta.kernel_image}" alt="Filtre deseni" />
          <span class="ft-legend">Sarı: Arar · Kırmızı: Bastırır</span>
        </div>
        <div class="ft-info">
          <p>${meta.description}</p>
          ${matrixHtml}
        </div>
      </div>
    `;
    tip.classList.remove("hidden");
    if (e && e.clientX) positionTip(e);
  };

  document.querySelectorAll("#step-5 .feat-tile").forEach((tile) => {
    tile.addEventListener("mouseenter", (e) => showForTile(tile, e));
    tile.addEventListener("mousemove", positionTip);
    tile.addEventListener("mouseleave", () => {
      tip.classList.add("hidden");
    });
    // Mobil dokunmatik cihazlar için tıklayarak filtre desenini aç/kapat
    tile.addEventListener("click", (e) => {
      e.stopPropagation();
      const key = `${tile.dataset.layer}-${tile.dataset.idx}`;
      if (!tip.classList.contains("hidden") && tip.dataset.activeKey === key) {
        tip.classList.add("hidden");
        tip.dataset.activeKey = "";
      } else {
        tip.dataset.activeKey = key;
        showForTile(tile, e);
      }
    });
  });

  if (!window._filterTipDocBound) {
    window._filterTipDocBound = true;
    document.addEventListener("click", () => {
      const t = document.getElementById("filterTooltip");
      if (t) {
        t.classList.add("hidden");
        t.dataset.activeKey = "";
      }
    });
  }
}

// ==================== ADIM 6: MATEMATİK FORMÜL ÇÖZÜCÜ ====================
async function fetchMathStatus() {
  try {
    const res = await fetch("/api/math/status");
    const data = await res.json();
    isMathTrained = data.is_trained;
    updateMathBadge(data.history);
    if (isMathTrained) {
      const btn = document.getElementById("btnTrainMath");
      if (btn) btn.textContent = "Tekrar Eğit";
      const prog = document.getElementById("mathTrainProgress");
      if (prog && data.history && data.history.length > 0) {
        const best = Math.max(...data.history.map((h) => h.test_acc)).toFixed(2);
        prog.textContent = `Kaydedilmiş model hazır (${data.history.length} Epoch — %${best})`;
      }
    }

    const grid = document.getElementById("mathSymbolSamples");
    if (grid && data.samples) {
      grid.innerHTML = data.samples
        .map(
          (s) => `
          <div class="sym-sample">
            <img src="${s.image}" alt="Sembol ${s.symbol}" />
            <span>${s.symbol}</span>
          </div>
        `
        )
        .join("");
    }
  } catch (err) {
    // sessiz geç
  }
}

function updateMathBadge(history) {
  const badge = document.getElementById("mathModelBadge");
  if (!badge) return;
  if (isMathTrained) {
    const best =
      history && history.length > 0
        ? Math.max(...history.map((h) => h.test_acc)).toFixed(2)
        : null;
    badge.textContent = best
      ? `Matematik Modeli Hazır (%${best})`
      : "Matematik Modeli Hazır";
    badge.className = "badge badge-ok";
  } else {
    badge.textContent = "Matematik Modeli Eğitilmedi";
    badge.className = "badge badge-warn";
  }
}

function initMathStep() {
  const canvas = document.getElementById("mathCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  resetMathCanvas();

  const getCoords = (e) => {
    const rect = canvas.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    return {
      x: ((clientX - rect.left) / rect.width) * canvas.width,
      y: ((clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const startDraw = (e) => {
    e.preventDefault();
    if (!window._mathUndoStack) window._mathUndoStack = [];
    window._mathUndoStack.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    if (window._mathUndoStack.length > 30) window._mathUndoStack.shift();
    mathDrawing = true;
    mathHasDrawn = true;
    clearTimeout(mathSolveTimer);
    document.getElementById("mathCanvasHint").classList.add("hidden");
    const { x, y } = getCoords(e);
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const isEraser = Boolean(window._mathEraserMode);
    ctx.strokeStyle = isEraser ? "#ffffff" : mathColor;
    ctx.lineWidth = isEraser ? Math.max(mathBrushSize * 2.4, 24) : mathBrushSize;
    ctx.lineTo(x + 0.1, y + 0.1);
    ctx.stroke();
  };

  const draw = (e) => {
    if (!mathDrawing) return;
    e.preventDefault();
    const { x, y } = getCoords(e);
    ctx.lineTo(x, y);
    ctx.stroke();
  };

  const endDraw = () => {
    if (!mathDrawing) return;
    mathDrawing = false;
    ctx.closePath();
    const liveToggle = document.getElementById("mathLiveToggle");
    if (liveToggle && liveToggle.checked && isMathTrained) {
      clearTimeout(mathSolveTimer);
      mathSolveTimer = setTimeout(() => solveMathFormula(true), 280);
    }
  };

  canvas.addEventListener("mousedown", startDraw);
  canvas.addEventListener("mousemove", draw);
  window.addEventListener("mouseup", endDraw);

  canvas.addEventListener("touchstart", startDraw, { passive: false });
  canvas.addEventListener("touchmove", draw, { passive: false });
  window.addEventListener("touchend", endDraw);

  document.querySelectorAll("#mathColorPalette .swatch").forEach((sw) => {
    sw.addEventListener("click", () => {
      document.querySelectorAll("#mathColorPalette .swatch").forEach((s) => s.classList.remove("active"));
      sw.classList.add("active");
      mathColor = sw.dataset.color;
      setMathEraserMode(false);
    });
  });

  document.getElementById("btnEraserMath").addEventListener("click", () => {
    setMathEraserMode(!window._mathEraserMode);
  });

  const slider = document.getElementById("mathBrushSize");
  slider.addEventListener("input", () => {
    mathBrushSize = Number(slider.value);
    document.getElementById("mathBrushVal").textContent = mathBrushSize;
  });

  document.getElementById("btnUndoMath").addEventListener("click", undoMathStroke);
  document.getElementById("btnClearMath").addEventListener("click", resetMathCanvas);
  document.getElementById("btnSolveMath").addEventListener("click", () => solveMathFormula(false));
  document.getElementById("btnTrainMath").addEventListener("click", startMathTraining);
}

function setMathEraserMode(enabled) {
  window._mathEraserMode = Boolean(enabled);
  const btn = document.getElementById("btnEraserMath");
  const canvas = document.getElementById("mathCanvas");
  if (btn) {
    btn.classList.toggle("active", window._mathEraserMode);
    btn.textContent = window._mathEraserMode ? "Silgi (Açık)" : "Silgi";
  }
  if (canvas) {
    canvas.classList.toggle("eraser-mode", window._mathEraserMode);
  }
}

function undoMathStroke() {
  const stack = window._mathUndoStack;
  if (!stack || stack.length === 0) {
    showToast("Geri alınacak çizim yok.");
    return;
  }
  const canvas = document.getElementById("mathCanvas");
  const ctx = canvas.getContext("2d");
  const prev = stack.pop();
  ctx.putImageData(prev, 0, 0);
  if (stack.length === 0) {
    resetMathCanvas();
  } else if (isMathTrained) {
    solveMathFormula(true);
  }
}

function resetMathCanvas() {
  const canvas = document.getElementById("mathCanvas");
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  window._mathUndoStack = [];
  window._mathSegments = [];
  setMathEraserMode(false);
  mathHasDrawn = false;
  clearTimeout(mathSolveTimer);
  document.getElementById("mathCanvasHint").classList.remove("hidden");
  document.getElementById("mathExprDisplay").textContent = "-";
  document.getElementById("mathResultDisplay").textContent = "-";
  document.getElementById("mathErrorNote").classList.add("hidden");
  document.getElementById("mathSegCount").textContent = "0 karakter";
  document.getElementById("mathSegmentsGrid").innerHTML =
    `<div class="chart-empty">Bir işlem yazdığınızda her rakam ve operatör ayrı ayrı bölünüp burada gösterilir.</div>`;
}

function startMathTraining() {
  if (mathEventSource) {
    mathEventSource.close();
    mathEventSource = null;
  }
  const btn = document.getElementById("btnTrainMath");
  const prog = document.getElementById("mathTrainProgress");
  btn.disabled = true;
  btn.textContent = "Eğitiliyor...";
  prog.textContent = "Veri seti hazırlanıyor...";

  mathEventSource = new EventSource("/api/math/train/stream?epochs=6");
  mathEventSource.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "status") {
      prog.textContent = msg.message;
    } else if (msg.type === "epoch_end") {
      prog.textContent = `Epoch ${msg.epoch}/${msg.epochs} — Doğruluk: %${msg.test_acc.toFixed(2)}`;
    } else if (msg.type === "done") {
      mathEventSource.close();
      mathEventSource = null;
      isMathTrained = true;
      updateMathBadge(msg.history);
      btn.disabled = false;
      btn.textContent = "Tekrar Eğit";
      prog.textContent = `Tamamlandı! En iyi doğruluk: %${msg.best_test_acc.toFixed(2)}`;
      showToast(`16 sınıflı matematik modeli hazır (%${msg.best_test_acc.toFixed(2)})`);
    } else if (msg.type === "error") {
      mathEventSource.close();
      mathEventSource = null;
      btn.disabled = false;
      btn.textContent = "16 Sınıflı Modeli Eğit";
      showToast(`Hata: ${msg.message}`);
    }
  };
  mathEventSource.onerror = () => {
    if (mathEventSource) {
      mathEventSource.close();
      mathEventSource = null;
    }
    btn.disabled = false;
    btn.textContent = "16 Sınıflı Modeli Eğit";
  };
}

async function solveMathFormula(silent = false) {
  if (!mathHasDrawn) {
    if (!silent) showToast("Önce kanvasa bir matematik işlemi yazın.");
    return;
  }
  if (!isMathTrained) {
    if (!silent) showToast("Önce sağ üstten 16 sınıflı matematik modelini eğitin.");
    return;
  }

  const canvas = document.getElementById("mathCanvas");
  const dataUrl = canvas.toDataURL("image/png");

  try {
    const res = await fetch("/api/math/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl }),
    });
    const data = await res.json();
    if (!res.ok) {
      if (!silent) showToast(data.error || "Formül çözülemedi.");
      return;
    }
    if (data.empty) {
      document.getElementById("mathExprDisplay").textContent = "-";
      document.getElementById("mathResultDisplay").textContent = "-";
      document.getElementById("mathErrorNote").classList.add("hidden");
      document.getElementById("mathSegCount").textContent = "0 karakter";
      window._mathSegments = [];
      document.getElementById("mathSegmentsGrid").innerHTML =
        `<div class="chart-empty">Bir işlem yazdığınızda her rakam ve operatör ayrı ayrı bölünüp burada gösterilir.</div>`;
      if (!silent) showToast(data.message);
      return;
    }

    document.getElementById("mathExprDisplay").textContent = data.expression || "-";
    document.getElementById("mathResultDisplay").textContent =
      data.result !== null ? data.result : "?";

    const errNote = document.getElementById("mathErrorNote");
    if (data.error_msg) {
      errNote.textContent = data.error_msg;
      errNote.classList.remove("hidden");
    } else {
      errNote.classList.add("hidden");
    }

    document.getElementById("mathSegCount").textContent = `${data.segments.length} karakter · Tıklayarak düzeltebilirsiniz`;
    window._mathSegments = data.segments;
    renderMathSegments();
  } catch (err) {
    if (!silent) showToast("Sunucu bağlantı hatası.");
  }
}

const ALL_MATH_SYMBOLS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "+", "-", "×", "÷", "(", ")"];

function renderMathSegments() {
  const segments = window._mathSegments || [];
  const grid = document.getElementById("mathSegmentsGrid");
  grid.innerHTML = segments
    .map((seg, idx) => {
      const isOp = !/^\d$/.test(seg.symbol);
      const altSyms = (seg.alternatives || []).map((a) => a.symbol);
      const ordered = [...new Set([seg.symbol, ...altSyms, ...ALL_MATH_SYMBOLS])];
      const optionsHtml = ordered
        .map((sym) => {
          const alt = (seg.alternatives || []).find((a) => a.symbol === sym);
          const label = alt ? `${sym} (%${alt.confidence.toFixed(0)})` : sym;
          return `<option value="${sym}" ${sym === seg.symbol ? "selected" : ""}>${label}</option>`;
        })
        .join("");
      return `
        <div class="seg-card ${isOp ? "is-op" : ""}">
          <img src="${seg.image}" alt="Karakter ${seg.symbol}" />
          <select class="seg-select" data-seg-idx="${idx}" aria-label="Karakter ${idx + 1} düzelt">
            ${optionsHtml}
          </select>
          <span class="seg-conf">%${seg.confidence.toFixed(1)}</span>
        </div>
      `;
    })
    .join("");

  grid.querySelectorAll(".seg-select").forEach((sel) => {
    sel.addEventListener("change", async (e) => {
      const idx = Number(e.target.dataset.segIdx);
      const newSym = e.target.value;
      if (!window._mathSegments || !window._mathSegments[idx]) return;
      window._mathSegments[idx].symbol = newSym;
      const alt = (window._mathSegments[idx].alternatives || []).find((a) => a.symbol === newSym);
      if (alt) window._mathSegments[idx].confidence = alt.confidence;
      renderMathSegments();
      await reevaluateMathTokens();
    });
  });
}

async function reevaluateMathTokens() {
  const tokens = (window._mathSegments || []).map((s) => s.symbol);
  try {
    const res = await fetch("/api/math/eval", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tokens }),
    });
    const data = await res.json();
    document.getElementById("mathExprDisplay").textContent = data.expression || "-";
    document.getElementById("mathResultDisplay").textContent =
      data.result !== null ? data.result : "?";
    const errNote = document.getElementById("mathErrorNote");
    if (data.error_msg) {
      errNote.textContent = data.error_msg;
      errNote.classList.remove("hidden");
    } else {
      errNote.classList.add("hidden");
    }
  } catch (err) {
    showToast("Yeniden hesaplama başarısız.");
  }
}

// ==================== TOAST ====================
let toastTimer = null;
function showToast(message) {
  const el = document.getElementById("toast");
  el.textContent = message;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 3200);
}

// ==================== QR PAYLAŞIM MODALI ====================
const LIVE_PUBLIC_URL = "https://glowhoo20.github.io/mnist-cnn/docs/";

function getQrShareUrl() {
  if (window.location.hostname.endsWith("github.io")) {
    return window.location.origin + window.location.pathname;
  }
  return LIVE_PUBLIC_URL;
}

function initQrShareModal() {
  const modal = document.getElementById("qrModal");
  const btnOpen = document.getElementById("btnOpenQr");
  const btnClose = document.getElementById("btnCloseQr");
  const backdrop = document.getElementById("qrModalBackdrop");
  const btnCopy = document.getElementById("btnCopyQrUrl");
  if (!modal || !btnOpen) return;

  const openModal = () => {
    const shareUrl = getQrShareUrl();
    const img = document.getElementById("qrCodeImg");
    const urlText = document.getElementById("qrUrlText");
    if (urlText) urlText.textContent = shareUrl;
    if (img) {
      img.src = `https://api.qrserver.com/v1/create-qr-code/?size=360x360&margin=12&ecc=M&data=${encodeURIComponent(shareUrl)}`;
    }
    modal.classList.remove("hidden");
  };

  const closeModal = () => {
    modal.classList.add("hidden");
  };

  btnOpen.addEventListener("click", openModal);
  if (btnClose) btnClose.addEventListener("click", closeModal);
  if (backdrop) backdrop.addEventListener("click", closeModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !modal.classList.contains("hidden")) {
      closeModal();
    }
  });

  if (btnCopy) {
    btnCopy.addEventListener("click", async () => {
      const shareUrl = getQrShareUrl();
      try {
        await navigator.clipboard.writeText(shareUrl);
        showToast("Link kopyalandı!");
      } catch {
        showToast(shareUrl);
      }
    });
  }
}
