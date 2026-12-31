// LensSwap — Private On-Device Multi-Reference Batch Face Swap Controller

import { FaceSwapEngine, ATLAS_SIZE } from './swap-engine.js';
import { createZipBlob } from './zip.js';

const engine = new FaceSwapEngine();

const state = {
  sources: [],       // { id, enabled, data (from engine.analyzeSource) }
  queue: [],         // { id, file, url, name, status, error, resultUrl, resultBlob, swappedCount, detections, selectedFaceIndices, usedWeights, sourceSnapshot }
  isRunning: false,
  cancelRequested: false,
  modalItemId: null,
  nextId: 1,
};

// --- DOM Helpers ---
const $ = (sel) => document.querySelector(sel);

const els = {
  modelStatus: $('#model-status'),
  modelStatusText: $('#model-status-text'),
  btnLoadDemo: $('#btn-load-demo'),

  sourceDropzone: $('#source-dropzone'),
  sourceInput: $('#source-input'),
  sourceCount: $('#source-count'),
  sourceList: $('#source-list'),
  fusionSummary: $('#fusion-summary'),
  fusedAtlasCanvas: $('#fused-atlas-canvas'),
  fusionActiveCount: $('#fusion-active-count'),
  fusionAvgQuality: $('#fusion-avg-quality'),
  angleRadarWrap: $('#angle-radar-wrap'),
  angleRadarCanvas: $('#angle-radar-canvas'),
  angleRadarTip: $('#angle-radar-tip'),
  legendMirrored: $('#legend-mirrored'),

  toggleTuning: $('#toggle-tuning'),
  tuningBody: $('#tuning-body'),

  ctrlFusion: $('#ctrl-fusion'),
  ctrlStrength: $('#ctrl-strength'),
  ctrlColor: $('#ctrl-color'),
  ctrlLighting: $('#ctrl-lighting'),
  ctrlFeather: $('#ctrl-feather'),
  ctrlDetail: $('#ctrl-detail'),
  ctrlMirrorAngles: $('#ctrl-mirror-angles'),
  ctrlPreserveMouth: $('#ctrl-preserve-mouth'),
  ctrlPreserveEyes: $('#ctrl-preserve-eyes'),
  ctrlFaceMode: $('#ctrl-face-mode'),
  ctrlMaxRes: $('#ctrl-max-res'),
  ctrlFormat: $('#ctrl-format'),
  ctrlQuality: $('#ctrl-quality'),

  valFusion: $('#val-fusion'),
  valStrength: $('#val-strength'),
  valColor: $('#val-color'),
  valLighting: $('#val-lighting'),
  valFeather: $('#val-feather'),
  valDetail: $('#val-detail'),

  btnClearQueue: $('#btn-clear-queue'),
  btnAddTargetsTop: $('#btn-add-targets-top'),
  targetDropzone: $('#target-dropzone'),
  targetInput: $('#target-input'),
  targetGrid: $('#target-grid'),

  progressWrap: $('#batch-progress-wrap'),
  progressLabel: $('#batch-progress-label'),
  progressPct: $('#batch-progress-pct'),
  progressBar: $('#batch-progress-bar'),

  queueSummary: $('#queue-summary'),
  btnCancelBatch: $('#btn-cancel-batch'),
  btnRetryFailed: $('#btn-retry-failed'),
  btnShareAll: $('#btn-share-all'),
  btnDownloadZip: $('#btn-download-zip'),
  btnRunBatch: $('#btn-run-batch'),

  compareModal: $('#compare-modal'),
  compareBackdrop: $('#compare-backdrop'),
  compareTitle: $('#compare-title'),
  compareSubtitle: $('#compare-subtitle'),
  compareViewer: $('#compare-viewer'),
  compareBefore: $('#compare-before'),
  compareAfter: $('#compare-after'),
  compareWeights: $('#compare-weights'),
  compareFacePicker: $('#compare-face-picker'),
  btnPrevItem: $('#btn-prev-item'),
  btnNextItem: $('#btn-next-item'),
  btnCloseModal: $('#btn-close-modal'),
  btnReswapOne: $('#btn-reswap-one'),
  btnShareOne: $('#btn-share-one'),
  btnDownloadOne: $('#btn-download-one'),

  toastRegion: $('#toast-region'),
};

// --- Utilities ---
function getSettings() {
  return {
    fusionBalance: Number(els.ctrlFusion.value) / 100,
    blendStrength: Number(els.ctrlStrength.value) / 100,
    colorMatch: Number(els.ctrlColor.value) / 100,
    lightingWrap: Number(els.ctrlLighting.value) / 100,
    edgeFeather: Number(els.ctrlFeather.value) / 100,
    detailBoost: Number(els.ctrlDetail.value) / 100,
    mirrorMissingAngles: els.ctrlMirrorAngles.checked,
    preserveMouth: els.ctrlPreserveMouth.checked,
    preserveEyes: els.ctrlPreserveEyes.checked,
    faceMode: els.ctrlFaceMode.value,
    maxRes: Number(els.ctrlMaxRes.value),
    format: els.ctrlFormat.value,
    quality: Number(els.ctrlQuality.value),
  };
}

function activeSources() {
  return state.sources.filter((s) => s.enabled);
}

function setModelStatus(mode, text) {
  els.modelStatus.classList.remove('is-loading', 'is-ready', 'is-error');
  if (mode) els.modelStatus.classList.add(`is-${mode}`);
  els.modelStatusText.textContent = text;
}

function toast(message, type = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${type === 'error' ? 'is-error' : type === 'success' ? 'is-success' : ''}`;
  el.textContent = message;
  els.toastRegion.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transition = 'opacity 0.25s ease';
    setTimeout(() => el.remove(), 260);
  }, 3600);
}

function formatExt(mime) {
  if (mime === 'image/png') return 'png';
  if (mime === 'image/webp') return 'webp';
  return 'jpg';
}

function outputFilename(origName, mime) {
  const base = origName.replace(/\.[^.]+$/, '') || 'photo';
  return `${base}_swapped.${formatExt(mime)}`;
}

function canShareFiles(files) {
  if (!navigator.canShare || !navigator.share) return false;
  try {
    return navigator.canShare({ files });
  } catch (_e) {
    return false;
  }
}

function canvasToBlob(canvas, mime, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error('Failed to encode output image'))),
      mime,
      mime === 'image/png' ? undefined : quality
    );
  });
}

function nextFrame() {
  return new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
}

// --- Initialization ---
function init() {
  bindSliders();
  bindDropzone(els.sourceDropzone, els.sourceInput, handleSourceFiles);
  bindDropzone(els.targetDropzone, els.targetInput, handleTargetFiles);

  els.btnAddTargetsTop.addEventListener('click', () => els.targetInput.click());
  els.btnClearQueue.addEventListener('click', clearQueue);
  els.btnRunBatch.addEventListener('click', runBatch);
  els.btnCancelBatch.addEventListener('click', () => {
    state.cancelRequested = true;
    els.btnCancelBatch.disabled = true;
    toast('Stopping after current image…');
  });
  els.btnRetryFailed.addEventListener('click', retryFailed);
  els.btnDownloadZip.addEventListener('click', downloadAllZip);
  els.btnShareAll.addEventListener('click', shareAllDone);
  els.btnLoadDemo.addEventListener('click', loadDemoSet);
  els.ctrlMirrorAngles.addEventListener('change', () => {
    const active = activeSources().map((s) => s.data);
    if (active.length) updateCoverageUI(active);
  });

  // Collapsible tuning on mobile
  if (window.innerWidth <= 960) {
    els.toggleTuning.setAttribute('aria-expanded', 'false');
    els.tuningBody.classList.add('is-collapsed');
  }
  els.toggleTuning.addEventListener('click', () => {
    const expanded = els.toggleTuning.getAttribute('aria-expanded') === 'true';
    els.toggleTuning.setAttribute('aria-expanded', String(!expanded));
    els.tuningBody.classList.toggle('is-collapsed', expanded);
  });

  // Modal bindings
  els.btnCloseModal.addEventListener('click', closeCompareModal);
  els.compareBackdrop.addEventListener('click', closeCompareModal);
  els.btnPrevItem.addEventListener('click', () => navigateModal(-1));
  els.btnNextItem.addEventListener('click', () => navigateModal(1));
  els.btnReswapOne.addEventListener('click', reswapModalItem);
  els.btnDownloadOne.addEventListener('click', downloadModalItem);
  els.btnShareOne.addEventListener('click', shareModalItem);
  bindCompareSlider();

  window.addEventListener('keydown', (e) => {
    if (els.compareModal.classList.contains('hidden')) return;
    if (e.key === 'Escape') closeCompareModal();
    if (e.key === 'ArrowLeft') navigateModal(-1);
    if (e.key === 'ArrowRight') navigateModal(1);
  });

  // Register PWA Service Worker (gracefully ignored if not HTTPS/localhost)
  if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1')) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }

  renderAll();
}

function bindSliders() {
  const pairs = [
    [els.ctrlFusion, els.valFusion],
    [els.ctrlStrength, els.valStrength],
    [els.ctrlColor, els.valColor],
    [els.ctrlLighting, els.valLighting],
    [els.ctrlFeather, els.valFeather],
    [els.ctrlDetail, els.valDetail],
  ];
  for (const [input, readout] of pairs) {
    const update = () => {
      readout.textContent = `${input.value}%`;
    };
    input.addEventListener('input', update);
    update();
  }
}

function bindDropzone(zone, input, onFiles) {
  zone.addEventListener('click', (e) => {
    if (e.target === input) return;
    input.click();
  });
  zone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      input.click();
    }
  });
  input.addEventListener('change', () => {
    if (input.files && input.files.length) {
      onFiles(Array.from(input.files));
      input.value = '';
    }
  });

  ['dragenter', 'dragover'].forEach((evt) => {
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.add('is-dragover');
    });
  });
  ['dragleave', 'drop'].forEach((evt) => {
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.remove('is-dragover');
    });
  });
  zone.addEventListener('drop', (e) => {
    const files = Array.from(e.dataTransfer?.files || []).filter((f) => f.type.startsWith('image/'));
    if (files.length) onFiles(files);
  });
}

// --- Model Boot Helper ---
async function ensureModelLoaded() {
  try {
    setModelStatus('loading', 'Loading model…');
    await engine.ensureReady((msg) => setModelStatus('loading', msg));
    setModelStatus('ready', `Ready (${engine.delegate})`);
  } catch (err) {
    setModelStatus('error', 'Model failed');
    throw err;
  }
}

// --- Source Reference Bank ---
async function handleSourceFiles(files) {
  const imageFiles = files.filter((f) => !f.type || f.type.startsWith('image/'));
  if (!imageFiles.length) return;

  try {
    await ensureModelLoaded();
  } catch (err) {
    toast(`Could not load face detection model: ${err.message}`, 'error');
    return;
  }

  let added = 0;
  for (const file of imageFiles) {
    try {
      const data = await engine.analyzeSource(file, file.name);
      state.sources.push({
        id: state.nextId++,
        enabled: true,
        data,
      });
      added++;
    } catch (err) {
      toast(err.message || `No face found in ${file.name}`, 'error');
    }
  }

  if (added > 0) {
    rebuildAtlasesAndPreview();
    toast(
      added === 1
        ? 'Added 1 reference face'
        : `Added ${added} reference faces — identity atlas updated`,
      'success'
    );
  }
  renderAll();
}

function rebuildAtlasesAndPreview() {
  const active = activeSources().map((s) => s.data);
  engine.rebuildSourceAtlases(active);

  if (!active.length) {
    els.fusionSummary.classList.add('hidden');
    els.angleRadarWrap.classList.add('hidden');
    return;
  }

  els.fusionSummary.classList.remove('hidden');
  els.angleRadarWrap.classList.remove('hidden');

  const fused = engine.buildFusedAtlas(active, null, 1.0, false);
  if (fused) {
    const pctx = els.fusedAtlasCanvas.getContext('2d');
    pctx.clearRect(0, 0, els.fusedAtlasCanvas.width, els.fusedAtlasCanvas.height);
    pctx.fillStyle = '#0d0e10';
    pctx.fillRect(0, 0, els.fusedAtlasCanvas.width, els.fusedAtlasCanvas.height);
    pctx.drawImage(
      fused.canvas,
      0, 0, ATLAS_SIZE, ATLAS_SIZE,
      0, 0, els.fusedAtlasCanvas.width, els.fusedAtlasCanvas.height
    );
  }

  const avgQ = Math.round(active.reduce((sum, s) => sum + s.quality.overall, 0) / active.length);
  els.fusionActiveCount.textContent = `${active.length}`;
  els.fusionAvgQuality.textContent = `${avgQ} / 100`;

  updateCoverageUI(active);
}

function updateCoverageUI(active) {
  const mirrorOn = els.ctrlMirrorAngles.checked;
  const realCovered = new Set();
  const mirrorCovered = new Set();

  for (const s of active) {
    if (s.pose.yaw <= -10) {
      realCovered.add('left');
      if (mirrorOn) mirrorCovered.add('right');
    }
    if (s.pose.yaw >= 10) {
      realCovered.add('right');
      if (mirrorOn) mirrorCovered.add('left');
    }
    if (Math.abs(s.pose.yaw) < 12) realCovered.add('front');
    if (Math.abs(s.pose.pitch) >= 10) realCovered.add('tilt');
  }

  els.fusionSummary.querySelectorAll('.pose-chip').forEach((chip) => {
    const key = chip.dataset.pose;
    const isReal = realCovered.has(key);
    const isMirror = !isReal && mirrorCovered.has(key);
    chip.classList.toggle('is-covered', isReal);
    chip.classList.toggle('is-mirrored', isMirror);
  });

  els.legendMirrored.style.opacity = mirrorOn ? '1' : '0.35';
  renderAngleRadar(active, mirrorOn);

  const missing = [];
  if (!realCovered.has('front')) missing.push('front');
  if (!realCovered.has('left') && !mirrorCovered.has('left')) missing.push('left turn');
  if (!realCovered.has('right') && !mirrorCovered.has('right')) missing.push('right turn');
  if (!realCovered.has('tilt')) missing.push('slight up/down');

  if (missing.length === 0) {
    els.angleRadarTip.textContent = 'Great angle coverage — pose matching is ready for any photo.';
  } else {
    els.angleRadarTip.textContent = `Tip: Add ${missing.slice(0, 2).join(' or ')} shot(s) for even better angle accuracy.`;
  }
}

function renderAngleRadar(active, mirrorOn) {
  const canvas = els.angleRadarCanvas;
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  const cx = w * 0.5;
  const cy = h * 0.52;
  const maxYaw = 45;
  const maxPitch = 32;
  const plotW = w * 0.43;
  const plotH = h * 0.36;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#0d0e10';
  ctx.fillRect(0, 0, w, h);

  // Subtle elliptical angle rings (15° and 30°)
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.lineWidth = 1;
  for (const frac of [0.38, 0.76, 1.0]) {
    ctx.beginPath();
    ctx.ellipse(cx, cy, plotW * frac, plotH * frac, 0, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Crosshairs
  ctx.beginPath();
  ctx.moveTo(cx - plotW - 6, cy);
  ctx.lineTo(cx + plotW + 6, cy);
  ctx.moveTo(cx, cy - plotH - 6);
  ctx.lineTo(cx, cy + plotH + 6);
  ctx.stroke();

  // Subtle directional labels
  ctx.fillStyle = '#6e727b';
  ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.fillText('UP', cx, 13);
  ctx.fillText('DOWN', cx, h - 6);
  ctx.textAlign = 'left';
  ctx.fillText('L', 8, cy + 3);
  ctx.textAlign = 'right';
  ctx.fillText('R', w - 8, cy + 3);

  const toXY = (yaw, pitch) => ({
    x: cx + (Math.max(-maxYaw, Math.min(maxYaw, yaw)) / maxYaw) * plotW,
    y: cy + (Math.max(-maxPitch, Math.min(maxPitch, pitch)) / maxPitch) * plotH,
  });

  // Soft heat halo around covered real angles + virtual mirrored angles
  for (const s of active) {
    const p = toXY(s.pose.yaw, s.pose.pitch);
    const grad = ctx.createRadialGradient(p.x, p.y, 2, p.x, p.y, 34);
    grad.addColorStop(0, 'rgba(223, 177, 112, 0.28)');
    grad.addColorStop(1, 'rgba(223, 177, 112, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 34, 0, Math.PI * 2);
    ctx.fill();

    if (mirrorOn && Math.abs(s.pose.yaw) >= 11) {
      const mp = toXY(-s.pose.yaw, s.pose.pitch);
      const mgrad = ctx.createRadialGradient(mp.x, mp.y, 2, mp.x, mp.y, 26);
      mgrad.addColorStop(0, 'rgba(223, 177, 112, 0.14)');
      mgrad.addColorStop(1, 'rgba(223, 177, 112, 0)');
      ctx.fillStyle = mgrad;
      ctx.beginPath();
      ctx.arc(mp.x, mp.y, 26, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Draw dashed mirrored dots first
  if (mirrorOn) {
    ctx.save();
    ctx.setLineDash([3, 2]);
    ctx.strokeStyle = 'rgba(223, 177, 112, 0.78)';
    ctx.lineWidth = 1.5;
    for (const s of active) {
      if (Math.abs(s.pose.yaw) < 11) continue;
      const mp = toXY(-s.pose.yaw, s.pose.pitch);
      ctx.beginPath();
      ctx.arc(mp.x, mp.y, 5, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Draw solid real photo dots on top
  for (const s of active) {
    const p = toXY(s.pose.yaw, s.pose.pitch);
    ctx.fillStyle = '#dfb170';
    ctx.beginPath();
    ctx.arc(p.x, p.y, 5.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#101113';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

function toggleSource(id) {
  const item = state.sources.find((s) => s.id === id);
  if (!item) return;
  item.enabled = !item.enabled;
  rebuildAtlasesAndPreview();
  renderAll();
}

function removeSource(id) {
  state.sources = state.sources.filter((s) => s.id !== id);
  rebuildAtlasesAndPreview();
  renderAll();
}

// --- Batch Target Queue ---
function handleTargetFiles(files) {
  const imageFiles = files.filter((f) => !f.type || f.type.startsWith('image/'));
  if (!imageFiles.length) return;

  for (const file of imageFiles) {
    state.queue.push({
      id: state.nextId++,
      file,
      url: URL.createObjectURL(file),
      name: file.name || `photo-${state.nextId}.jpg`,
      status: 'queued',
      error: null,
      resultUrl: null,
      resultBlob: null,
      swappedCount: 0,
      detections: null,
      selectedFaceIndices: null,
      usedWeights: [],
      sourceSnapshot: [],
    });
  }
  renderAll();
}

function removeQueueItem(id) {
  const idx = state.queue.findIndex((i) => i.id === id);
  if (idx === -1) return;
  const item = state.queue[idx];
  if (item.url) URL.revokeObjectURL(item.url);
  if (item.resultUrl) URL.revokeObjectURL(item.resultUrl);
  state.queue.splice(idx, 1);
  if (state.modalItemId === id) closeCompareModal();
  renderAll();
}

function clearQueue() {
  if (state.isRunning) return;
  for (const item of state.queue) {
    if (item.url) URL.revokeObjectURL(item.url);
    if (item.resultUrl) URL.revokeObjectURL(item.resultUrl);
  }
  state.queue = [];
  els.progressWrap.classList.add('hidden');
  renderAll();
}

// --- Batch Processing ---
async function runBatch() {
  const active = activeSources();
  if (!active.length) {
    toast('Add at least one source reference face first.', 'error');
    return;
  }
  const toProcess = state.queue.filter((item) => item.status === 'queued' || item.status === 'done' || item.status === 'error');
  // If some are still queued, prioritize only queued unless all are already done
  const queuedOnly = state.queue.filter((item) => item.status === 'queued');
  const jobs = queuedOnly.length > 0 ? queuedOnly : toProcess;
  if (!jobs.length) return;

  try {
    await ensureModelLoaded();
  } catch (err) {
    toast(`Could not load face detection model: ${err.message}`, 'error');
    return;
  }

  state.isRunning = true;
  state.cancelRequested = false;
  els.btnCancelBatch.disabled = false;
  els.progressWrap.classList.remove('hidden');
  renderActionState();

  const settings = getSettings();
  const activeData = active.map((s) => s.data);
  const sourceSnap = active.map((s) => ({ id: s.id, name: s.data.filename, poseLabel: s.data.poseLabel }));

  let completed = 0;
  let succeeded = 0;
  let failed = 0;

  for (const item of jobs) {
    if (state.cancelRequested) break;

    item.status = 'processing';
    item.error = null;
    updateProgress(completed, jobs.length, `Processing ${item.name}…`);
    renderQueue();
    await nextFrame();

    try {
      await processSingleItem(item, activeData, sourceSnap, settings);
      succeeded++;
    } catch (err) {
      item.status = 'error';
      item.error = err.message || 'Processing failed';
      failed++;
    }

    completed++;
    updateProgress(completed, jobs.length, completed === jobs.length ? 'Batch complete' : `Processed ${completed} of ${jobs.length}`);
    renderQueue();
    renderActionState();
    await nextFrame();
  }

  state.isRunning = false;
  state.cancelRequested = false;
  renderAll();

  if (succeeded > 0 && failed === 0) {
    toast(`Converted ${succeeded} ${succeeded === 1 ? 'photo' : 'photos'} locally.`, 'success');
  } else if (succeeded > 0 && failed > 0) {
    toast(`Converted ${succeeded}, ${failed} skipped or had no face.`, 'info');
  } else if (failed > 0) {
    toast(`Could not detect faces in ${failed} ${failed === 1 ? 'photo' : 'photos'}.`, 'error');
  }
}

async function processSingleItem(item, activeData, sourceSnap, settings) {
  const targetCanvas = await engine.loadImageCanvas(item.file, settings.maxRes);
  const detections = await engine.detectFaces(targetCanvas);
  if (!detections.length) {
    throw new Error('No face detected');
  }

  const swapRes = engine.swapOnTarget(
    targetCanvas,
    detections,
    activeData,
    settings,
    item.selectedFaceIndices
  );

  const blob = await canvasToBlob(swapRes.canvas, settings.format, settings.quality);
  if (item.resultUrl) URL.revokeObjectURL(item.resultUrl);

  item.resultBlob = blob;
  item.resultUrl = URL.createObjectURL(blob);
  item.swappedCount = swapRes.swappedCount;
  item.detections = detections;
  item.usedWeights = swapRes.usedWeights || [];
  item.contributors = swapRes.contributors || [];
  item.targetPoseLabel = swapRes.targetPoseLabel || 'Front';
  item.sourceSnapshot = sourceSnap;
  item.outputMime = settings.format;
  item.status = 'done';
  item.error = null;
}

async function retryFailed() {
  for (const item of state.queue) {
    if (item.status === 'error') {
      item.status = 'queued';
      item.error = null;
    }
  }
  await runBatch();
}

function updateProgress(done, total, label) {
  const pct = total > 0 ? Math.round((done / total) * 100) : 0;
  els.progressLabel.textContent = label;
  els.progressPct.textContent = `${pct}%`;
  els.progressBar.style.width = `${pct}%`;
}

// --- Exports (ZIP + Single + iOS Share Sheet) ---
function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

async function downloadAllZip() {
  const done = state.queue.filter((i) => i.status === 'done' && i.resultBlob);
  if (!done.length) return;

  els.btnDownloadZip.disabled = true;
  try {
    const usedNames = new Map();
    const entries = done.map((item) => {
      let name = outputFilename(item.name, item.outputMime || 'image/jpeg');
      const count = usedNames.get(name) || 0;
      usedNames.set(name, count + 1);
      if (count > 0) {
        const dot = name.lastIndexOf('.');
        name = `${name.slice(0, dot)}_${count + 1}${name.slice(dot)}`;
      }
      return { name, blob: item.resultBlob };
    });

    const zipBlob = await createZipBlob(entries);
    const stamp = new Date().toISOString().slice(0, 10);
    triggerDownload(zipBlob, `lensswap-batch-${stamp}.zip`);
    toast(`Downloaded ZIP (${done.length} photos).`, 'success');
  } catch (err) {
    toast(`ZIP export failed: ${err.message}`, 'error');
  } finally {
    els.btnDownloadZip.disabled = false;
  }
}

async function shareAllDone() {
  const done = state.queue.filter((i) => i.status === 'done' && i.resultBlob);
  if (!done.length) return;
  const files = done.map((item) => {
    const mime = item.outputMime || 'image/jpeg';
    return new File([item.resultBlob], outputFilename(item.name, mime), { type: mime });
  });
  try {
    await navigator.share({ files, title: 'LensSwap Results' });
  } catch (err) {
    if (err.name !== 'AbortError') {
      toast('Share sheet unavailable — use Download ZIP instead.', 'info');
    }
  }
}

// --- Demo Set Loader ---
async function loadDemoSet() {
  els.btnLoadDemo.disabled = true;
  els.btnLoadDemo.textContent = 'Loading…';

  try {
    await ensureModelLoaded();

    // Load 3 distinct angles (front + slight turn + 3/4 left profile)
    const srcSpecs = [
      { url: './samples/source-front.jpg', name: 'ref-front.jpg' },
      { url: './samples/source-angle.jpg', name: 'ref-slight-turn.jpg' },
      { url: './samples/source-left.jpg', name: 'ref-left-30.jpg' },
    ];
    for (const s of srcSpecs) {
      const res = await fetch(s.url);
      const blob = await res.blob();
      const file = new File([blob], s.name, { type: 'image/jpeg' });
      const data = await engine.analyzeSource(file, s.name);
      state.sources.push({ id: state.nextId++, enabled: true, data });
    }
    rebuildAtlasesAndPreview();

    // Load 3 varied target lighting scenes into batch queue
    const tgtSpecs = [
      { url: './samples/target-cafe.jpg', name: 'cafe-window-light.jpg' },
      { url: './samples/target-outdoor.jpg', name: 'park-golden-hour.jpg' },
      { url: './samples/target-studio.jpg', name: 'studio-angle.jpg' },
    ];
    const tgtFiles = [];
    for (const t of tgtSpecs) {
      const res = await fetch(t.url);
      const blob = await res.blob();
      tgtFiles.push(new File([blob], t.name, { type: 'image/jpeg' }));
    }
    handleTargetFiles(tgtFiles);
    toast('Demo loaded: 3 source angles + 3 target scenes. Tap Convert Batch!', 'success');
  } catch (err) {
    toast(`Could not load demo images: ${err.message}`, 'error');
  } finally {
    els.btnLoadDemo.disabled = false;
    els.btnLoadDemo.textContent = 'Load Demo';
  }
}

// --- Before / After Compare Modal ---
function openCompareModal(id) {
  const item = state.queue.find((i) => i.id === id);
  if (!item || item.status !== 'done' || !item.resultUrl) return;
  state.modalItemId = id;

  els.compareTitle.textContent = item.name;
  const poseText = item.targetPoseLabel ? `Target: ${item.targetPoseLabel} · ` : '';
  els.compareSubtitle.textContent = `${poseText}${item.swappedCount} face${item.swappedCount === 1 ? '' : 's'} swapped · Drag slider to compare`;
  els.compareBefore.src = item.url;
  els.compareAfter.src = item.resultUrl;
  els.compareViewer.style.setProperty('--split', '50%');

  // Show multi-reference blend contribution weights (including any mirrored fill)
  els.compareWeights.innerHTML = '';
  if (item.contributors && item.contributors.length) {
    const label = document.createElement('span');
    label.textContent = 'Angles blended:';
    els.compareWeights.appendChild(label);
    item.contributors.forEach((c) => {
      const chip = document.createElement('span');
      chip.className = `weight-chip${c.mirrored ? ' is-mirrored' : ''}`;
      chip.textContent = `${c.label}${c.mirrored ? ' (mirror)' : ''} ${Math.round(c.weight * 100)}%`;
      els.compareWeights.appendChild(chip);
    });
  }

  // Multi-face selector chips if target photo contains 2+ faces
  if (item.detections && item.detections.length > 1) {
    els.compareFacePicker.classList.remove('hidden');
    els.compareFacePicker.innerHTML = '<span>Swap face:</span>';
    const currentSel = item.selectedFaceIndices || (els.ctrlFaceMode.value === 'all'
      ? item.detections.map((_, idx) => idx)
      : [0]);

    item.detections.forEach((det, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `face-chip ${currentSel.includes(idx) ? 'is-selected' : ''}`;
      btn.textContent = `Face ${idx + 1} (${det.poseLabel})`;
      btn.addEventListener('click', () => {
        const set = new Set(item.selectedFaceIndices || currentSel);
        if (set.has(idx) && set.size > 1) {
          set.delete(idx);
        } else {
          set.add(idx);
        }
        item.selectedFaceIndices = Array.from(set).sort((a, b) => a - b);
        openCompareModal(id);
      });
      els.compareFacePicker.appendChild(btn);
    });
  } else {
    els.compareFacePicker.classList.add('hidden');
  }

  // Show share button when supported
  const mime = item.outputMime || 'image/jpeg';
  const testFile = new File([item.resultBlob], outputFilename(item.name, mime), { type: mime });
  els.btnShareOne.classList.toggle('hidden', !canShareFiles([testFile]));

  // Prev/Next nav enabled state
  const doneList = state.queue.filter((i) => i.status === 'done');
  const pos = doneList.findIndex((i) => i.id === id);
  els.btnPrevItem.disabled = pos <= 0;
  els.btnNextItem.disabled = pos >= doneList.length - 1;

  els.compareModal.classList.remove('hidden');
  document.body.style.overflow = 'hidden';
}

function closeCompareModal() {
  state.modalItemId = null;
  els.compareModal.classList.add('hidden');
  document.body.style.overflow = '';
}

function navigateModal(dir) {
  const doneList = state.queue.filter((i) => i.status === 'done');
  const pos = doneList.findIndex((i) => i.id === state.modalItemId);
  const next = doneList[pos + dir];
  if (next) openCompareModal(next.id);
}

async function reswapModalItem() {
  const item = state.queue.find((i) => i.id === state.modalItemId);
  const active = activeSources();
  if (!item || !active.length) {
    toast('Make sure at least one source reference is enabled.', 'error');
    return;
  }
  els.btnReswapOne.disabled = true;
  els.btnReswapOne.textContent = 'Updating…';
  try {
    const activeData = active.map((s) => s.data);
    const sourceSnap = active.map((s) => ({ id: s.id, name: s.data.filename, poseLabel: s.data.poseLabel }));
    await processSingleItem(item, activeData, sourceSnap, getSettings());
    renderQueue();
    openCompareModal(item.id);
    toast('Updated with current settings.', 'success');
  } catch (err) {
    toast(err.message || 'Could not re-swap image', 'error');
  } finally {
    els.btnReswapOne.disabled = false;
    els.btnReswapOne.textContent = 'Re-swap with current settings';
  }
}

function downloadModalItem() {
  const item = state.queue.find((i) => i.id === state.modalItemId);
  if (!item || !item.resultBlob) return;
  triggerDownload(item.resultBlob, outputFilename(item.name, item.outputMime || 'image/jpeg'));
}

async function shareModalItem() {
  const item = state.queue.find((i) => i.id === state.modalItemId);
  if (!item || !item.resultBlob) return;
  const mime = item.outputMime || 'image/jpeg';
  const file = new File([item.resultBlob], outputFilename(item.name, mime), { type: mime });
  try {
    await navigator.share({ files: [file], title: item.name });
  } catch (err) {
    if (err.name !== 'AbortError') toast('Share canceled or unavailable.', 'info');
  }
}

function bindCompareSlider() {
  let dragging = false;
  const updateSplit = (clientX) => {
    const rect = els.compareViewer.getBoundingClientRect();
    if (!rect.width) return;
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    els.compareViewer.style.setProperty('--split', `${pct.toFixed(2)}%`);
  };

  els.compareViewer.addEventListener('pointerdown', (e) => {
    dragging = true;
    els.compareViewer.setPointerCapture(e.pointerId);
    updateSplit(e.clientX);
  });
  els.compareViewer.addEventListener('pointermove', (e) => {
    if (dragging) updateSplit(e.clientX);
  });
  const stop = () => { dragging = false; };
  els.compareViewer.addEventListener('pointerup', stop);
  els.compareViewer.addEventListener('pointercancel', stop);
}

// --- Rendering ---
function renderAll() {
  renderSources();
  renderQueue();
  renderActionState();
}

function renderSources() {
  const count = state.sources.length;
  const activeCount = activeSources().length;
  els.sourceCount.textContent = count === activeCount
    ? `${count} ref${count === 1 ? '' : 's'}`
    : `${activeCount}/${count} on`;

  els.sourceList.innerHTML = '';
  for (const s of state.sources) {
    const card = document.createElement('div');
    card.className = `source-card ${s.enabled ? 'is-active' : 'is-disabled'}`;

    const q = s.data.quality.overall;
    const qualClass = q >= 75 ? '' : q >= 50 ? 'is-mid' : 'is-low';

    card.innerHTML = `
      <div class="source-thumb-wrap">
        <img src="${s.data.thumbUrl}" alt="${escapeHtml(s.data.filename)}" />
        <button class="source-toggle-btn" type="button" title="${s.enabled ? 'Disable reference' : 'Enable reference'}" aria-label="${s.enabled ? 'Exclude reference' : 'Include reference'}">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12" /></svg>
        </button>
        <button class="source-remove-btn" type="button" title="Remove reference" aria-label="Remove reference">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12" /></svg>
        </button>
      </div>
      <div class="source-meta">
        <span class="source-pose" title="${escapeHtml(s.data.filename)}">${escapeHtml(s.data.poseLabel)}</span>
        <span class="source-qual ${qualClass}" title="Sharpness ${s.data.quality.sharpness} · Exposure ${s.data.quality.exposure}">${q}</span>
      </div>
    `;

    card.querySelector('.source-toggle-btn').addEventListener('click', () => toggleSource(s.id));
    card.querySelector('.source-remove-btn').addEventListener('click', () => removeSource(s.id));
    els.sourceList.appendChild(card);
  }
}

function renderQueue() {
  els.targetDropzone.classList.toggle('is-compact', state.queue.length > 0);
  els.targetGrid.innerHTML = '';

  for (const item of state.queue) {
    const card = document.createElement('div');
    card.className = `target-card is-${item.status}`;

    const badgeText =
      item.status === 'queued' ? 'Queued' :
      item.status === 'processing' ? 'Swapping…' :
      item.status === 'done' ? `Done · ${item.swappedCount}` :
      'No face';

    const imgSrc = item.status === 'done' && item.resultUrl ? item.resultUrl : item.url;

    card.innerHTML = `
      <div class="target-media">
        <img src="${imgSrc}" alt="${escapeHtml(item.name)}" loading="lazy" />
        <span class="target-status-pill">${badgeText}</span>
        <button class="target-remove-btn" type="button" title="Remove from batch" aria-label="Remove ${escapeHtml(item.name)}">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12" /></svg>
        </button>
        ${item.status === 'done' ? '<div class="target-compare-hint">Tap to compare</div>' : ''}
      </div>
      <div class="target-foot">
        <span class="target-name" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</span>
        <div class="target-card-actions">
          ${item.status === 'done' ? `
            <button class="mini-btn btn-dl" type="button" title="Download image" aria-label="Download ${escapeHtml(item.name)}">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" /><polyline points="7 10 12 15 17 10" /><line x1="12" y1="15" x2="12" y2="3" /></svg>
            </button>
          ` : ''}
        </div>
      </div>
      ${item.status === 'error' && item.error ? `<div class="target-sub-error">${escapeHtml(item.error)}</div>` : ''}
    `;

    card.querySelector('.target-remove-btn').addEventListener('click', (e) => {
      e.stopPropagation();
      removeQueueItem(item.id);
    });

    if (item.status === 'done') {
      card.querySelector('.target-media').addEventListener('click', () => openCompareModal(item.id));
      card.querySelector('.btn-dl').addEventListener('click', (e) => {
        e.stopPropagation();
        triggerDownload(item.resultBlob, outputFilename(item.name, item.outputMime || 'image/jpeg'));
      });
    }

    els.targetGrid.appendChild(card);
  }
}

function renderActionState() {
  const total = state.queue.length;
  const queued = state.queue.filter((i) => i.status === 'queued').length;
  const done = state.queue.filter((i) => i.status === 'done').length;
  const failed = state.queue.filter((i) => i.status === 'error').length;
  const hasSource = activeSources().length > 0;

  els.btnClearQueue.disabled = total === 0 || state.isRunning;

  if (total === 0) {
    els.queueSummary.textContent = '0 targets queued';
  } else {
    const parts = [];
    if (queued > 0) parts.push(`${queued} queued`);
    if (done > 0) parts.push(`${done} done`);
    if (failed > 0) parts.push(`${failed} failed`);
    els.queueSummary.textContent = parts.join(' · ');
  }

  els.btnRunBatch.disabled = state.isRunning || !hasSource || total === 0;
  els.btnRunBatch.textContent = state.isRunning
    ? 'Converting…'
    : (queued === 0 && done > 0 ? 'Re-convert All' : `Convert Batch${queued > 0 ? ` (${queued})` : ''}`);

  els.btnCancelBatch.classList.toggle('hidden', !state.isRunning);
  els.btnRetryFailed.classList.toggle('hidden', state.isRunning || failed === 0);
  els.btnDownloadZip.classList.toggle('hidden', state.isRunning || done === 0);

  if (!state.isRunning && done > 0) {
    const firstDone = state.queue.find((i) => i.status === 'done' && i.resultBlob);
    const mime = firstDone?.outputMime || 'image/jpeg';
    const probe = firstDone ? new File([firstDone.resultBlob], 'test.jpg', { type: mime }) : null;
    els.btnShareAll.classList.toggle('hidden', !(probe && canShareFiles([probe])));
  } else {
    els.btnShareAll.classList.add('hidden');
  }
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[c]));
}

init();
