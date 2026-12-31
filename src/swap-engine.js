// On-device multi-reference, pose-aware, lighting-matched face swap engine.
// Runs 100% locally in the browser using MediaPipe Face Landmarker + Canvas2D.

import {
  FACE_OVAL,
  LEFT_EYE,
  RIGHT_EYE,
  LEFT_BROW,
  RIGHT_BROW,
  LIPS_OUTER,
  LIPS_INNER,
  alignLandmarksToCanonical,
  buildFaceTriangulation,
  computeCanonicalAtlasLandmarks,
  estimateHeadPose,
  getMouthOpenRatio,
  landmarksToPixels,
  scalePolygon,
  scoreSourceFace,
  classifyPoseBucket,
  formatPoseLabel,
} from './geometry.js';

const MEDIAPIPE_VERSION = '1.5.0';
const WASM_CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
const MODULE_CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/vision_bundle.mjs`;
const MODEL_CDN = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

export const ATLAS_SIZE = 512;

export class FaceSwapEngine {
  constructor() {
    this.landmarker = null;
    this.delegate = null;
    this.loadingPromise = null;
    this.atlasLandmarks = null;
    this.triangles = null;
  }

  /**
   * Lazy-load MediaPipe FaceLandmarker (GPU with automatic CPU fallback).
   */
  async ensureReady(onStatus = () => {}) {
    if (this.landmarker) return this.landmarker;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      onStatus('Loading on-device face model…');
      const vision = await import(/* @vite-ignore */ MODULE_CDN);
      const { FilesetResolver, FaceLandmarker } = vision;
      const fileset = await FilesetResolver.forVisionTasks(WASM_CDN);

      // Try GPU first for speed; seamlessly fall back to CPU (older iOS/headless browsers)
      const optionsBase = {
        baseOptions: {
          modelAssetPath: MODEL_CDN,
        },
        runningMode: 'IMAGE',
        numFaces: 6,
        minFaceDetectionConfidence: 0.45,
        minFacePresenceConfidence: 0.45,
        outputFacialTransformationMatrixes: true,
        outputFaceBlendshapes: false,
      };

      try {
        this.landmarker = await FaceLandmarker.createFromOptions(fileset, {
          ...optionsBase,
          baseOptions: { ...optionsBase.baseOptions, delegate: 'GPU' },
        });
        this.delegate = 'GPU';
      } catch (_gpuErr) {
        onStatus('Initializing CPU fallback…');
        this.landmarker = await FaceLandmarker.createFromOptions(fileset, {
          ...optionsBase,
          baseOptions: { ...optionsBase.baseOptions, delegate: 'CPU' },
        });
        this.delegate = 'CPU';
      }

      onStatus('Model ready (on-device)');
      return this.landmarker;
    })();

    try {
      return await this.loadingPromise;
    } catch (err) {
      this.loadingPromise = null;
      throw err;
    }
  }

  /**
   * Decode a File/Blob or URL into an oriented HTMLCanvasElement capped to maxDim.
   */
  async loadImageCanvas(input, maxDim = 1600) {
    let bitmapOrImg;
    let objectUrl = null;
    try {
      if (typeof input === 'string') {
        const res = await fetch(input);
        const blob = await res.blob();
        bitmapOrImg = await this._decodeBlob(blob);
      } else {
        bitmapOrImg = await this._decodeBlob(input);
      }
      const natW = bitmapOrImg.width || bitmapOrImg.naturalWidth;
      const natH = bitmapOrImg.height || bitmapOrImg.naturalHeight;
      const scale = maxDim > 0 ? Math.min(1, maxDim / Math.max(natW, natH)) : 1;
      const w = Math.max(1, Math.round(natW * scale));
      const h = Math.max(1, Math.round(natH * scale));

      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(bitmapOrImg, 0, 0, w, h);

      if (bitmapOrImg.close) bitmapOrImg.close();
      return canvas;
    } finally {
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    }
  }

  async _decodeBlob(blob) {
    if (typeof createImageBitmap === 'function') {
      try {
        return await createImageBitmap(blob, { imageOrientation: 'from-image' });
      } catch (_e) {
        // Safari fallback
      }
    }
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = (err) => {
        URL.revokeObjectURL(url);
        reject(new Error('Could not decode image (unsupported format?)'));
      };
      img.src = url;
    });
  }

  /**
   * Detect all faces in a canvas and return enriched detections.
   */
  async detectFaces(canvas) {
    const landmarker = await this.ensureReady();
    const res = landmarker.detect(canvas);
    const faces = res.faceLandmarks || [];
    const matrices = res.facialTransformationMatrixes || [];

    const detections = faces.map((rawLm, idx) => {
      const pixelLandmarks = landmarksToPixels(rawLm, canvas.width, canvas.height);
      const matrixData = matrices[idx]?.data || null;
      const pose = estimateHeadPose(rawLm, matrixData);
      const quality = scoreSourceFace(canvas, pixelLandmarks, pose);
      return {
        index: idx,
        rawLandmarks: rawLm,
        pixelLandmarks,
        pose,
        poseBucket: classifyPoseBucket(pose),
        poseLabel: formatPoseLabel(pose),
        quality,
        area: quality.faceWidth * quality.faceHeight,
      };
    });

    // Largest face first for predictable default selection
    detections.sort((a, b) => b.area - a.area);
    return detections;
  }

  /**
   * Analyze a source reference photo and store its canonical landmarks & metadata.
   */
  async analyzeSource(input, filename = 'source.jpg') {
    const canvas = await this.loadImageCanvas(input, 1280);
    const detections = await this.detectFaces(canvas);
    if (!detections.length) {
      throw new Error(`No face found in "${filename}"`);
    }
    const primary = detections[0];
    const canonicalLandmarks = alignLandmarksToCanonical(primary.pixelLandmarks, ATLAS_SIZE);

    // Create a crisp face thumbnail data URL for the reference bank UI
    const thumbUrl = this._makeFaceThumb(canvas, primary.quality.bbox, 180);

    return {
      canvas,
      filename,
      width: canvas.width,
      height: canvas.height,
      pixelLandmarks: primary.pixelLandmarks,
      canonicalLandmarks,
      pose: primary.pose,
      poseBucket: primary.poseBucket,
      poseLabel: primary.poseLabel,
      quality: primary.quality,
      thumbUrl,
      // Filled whenever rebuildSourceAtlases() runs
      atlasCanvas: null,
      atlasData: null,
      visibilityWeight: null,
      normalizedStats: null,
    };
  }

  _makeFaceThumb(canvas, bbox, size = 180) {
    const pad = Math.max(bbox.width, bbox.height) * 0.28;
    const side = Math.max(bbox.width, bbox.height) + pad * 2;
    const cx = bbox.x + bbox.width * 0.5;
    const cy = bbox.y + bbox.height * 0.46;

    const thumb = document.createElement('canvas');
    thumb.width = size;
    thumb.height = size;
    const ctx = thumb.getContext('2d');
    ctx.fillStyle = '#181a1e';
    ctx.fillRect(0, 0, size, size);
    ctx.drawImage(canvas, cx - side * 0.5, cy - side * 0.5, side, side, 0, 0, size, size);
    return thumb.toDataURL('image/jpeg', 0.85);
  }

  /**
   * Recompute shared canonical atlas layout, triangulation, and per-source warped UV atlases.
   * Called whenever active source images change.
   */
  rebuildSourceAtlases(activeSources) {
    if (!activeSources.length) {
      this.atlasLandmarks = null;
      this.triangles = null;
      return;
    }

    this.atlasLandmarks = computeCanonicalAtlasLandmarks(activeSources, ATLAS_SIZE);
    this.triangles = buildFaceTriangulation(this.atlasLandmarks);

    // Precompute canonical oval mask once
    const canonicalMask = this._buildPolygonMask(
      ATLAS_SIZE,
      ATLAS_SIZE,
      FACE_OVAL.map((i) => this.atlasLandmarks[i]),
      0
    );

    const groupStats = [];

    for (const src of activeSources) {
      const atlasCanvas = document.createElement('canvas');
      atlasCanvas.width = ATLAS_SIZE;
      atlasCanvas.height = ATLAS_SIZE;
      const actx = atlasCanvas.getContext('2d', { willReadFrequently: true });
      actx.clearRect(0, 0, ATLAS_SIZE, ATLAS_SIZE);

      // Warp every triangle from source photo into shared canonical atlas coordinates
      for (const [i0, i1, i2] of this.triangles) {
        drawWarpedTriangle(
          actx,
          src.canvas,
          src.pixelLandmarks[i0], src.pixelLandmarks[i1], src.pixelLandmarks[i2],
          this.atlasLandmarks[i0], this.atlasLandmarks[i1], this.atlasLandmarks[i2],
          0.65
        );
      }

      const atlasData = actx.getImageData(0, 0, ATLAS_SIZE, ATLAS_SIZE);
      const visibility = this._computePoseVisibilityMap(ATLAS_SIZE, src.pose);
      const stats = computeSkinYCbCrStats(atlasData.data, canonicalMask, ATLAS_SIZE, this.atlasLandmarks);

      src.atlasCanvas = atlasCanvas;
      src.atlasData = atlasData;
      src.visibilityX = visibility.visX;
      src.visibilityY = visibility.visY;
      src.rawStats = stats;
      groupStats.push(stats);
    }

    // Compute quality-weighted reference color stats so fusing mixed-lighting photos stays natural
    if (groupStats.length > 1) {
      const totalW = activeSources.reduce((s, x) => s + x.quality.overall, 0) || 1;
      const meanStats = {
        meanY: 0, meanCb: 0, meanCr: 0,
        stdY: 0, stdCb: 0, stdCr: 0,
      };
      for (let i = 0; i < activeSources.length; i++) {
        const w = activeSources[i].quality.overall / totalW;
        for (const k of Object.keys(meanStats)) {
          meanStats[k] += groupStats[i][k] * w;
        }
      }
      // Pre-harmonize each source atlas softly toward the group mean so fusion never muddies tones
      for (const src of activeSources) {
        src.harmonizedData = harmonizeAtlasColors(src.atlasData, src.rawStats, meanStats, 0.72);
      }
    } else {
      activeSources[0].harmonizedData = activeSources[0].atlasData;
    }

    // Precompute horizontally-mirrored virtual atlases for distinctly angled photos (|yaw| >= 11°)
    // so missing opposite-side angles stay crisp instead of stretching foreshortened cheeks.
    for (const src of activeSources) {
      if (Math.abs(src.pose.yaw) >= 11) {
        src.mirroredData = mirrorAtlasImageData(src.harmonizedData, ATLAS_SIZE);
        const mirroredVis = this._computePoseVisibilityMap(ATLAS_SIZE, {
          yaw: -src.pose.yaw,
          pitch: src.pose.pitch,
        });
        src.mirroredVisibilityX = mirroredVis.visX;
        src.mirroredPose = { yaw: -src.pose.yaw, pitch: src.pose.pitch, roll: -src.pose.roll };
      } else {
        src.mirroredData = null;
        src.mirroredVisibilityX = null;
        src.mirroredPose = null;
      }
    }
  }

  /**
   * Build 2D visibility weights (horizontal for yaw, vertical for pitch occlusion).
   * - Positive yaw (nose turned right): left cheek (-u) faces camera clearly.
   * - Positive pitch (head tilted down): forehead (-v) faces camera more clearly.
   * - Negative pitch (head tilted up): chin/jaw (+v) faces camera more clearly.
   */
  _computePoseVisibilityMap(size, pose) {
    const visX = new Float32Array(size);
    const visY = new Float32Array(size);

    const yawRad = Math.max(-0.95, Math.min(0.95, (pose.yaw * Math.PI) / 180));
    const yawBias = Math.sin(yawRad) * 0.62;

    const pitchRad = Math.max(-0.75, Math.min(0.75, (pose.pitch * Math.PI) / 180));
    const pitchBias = Math.sin(pitchRad) * 0.42;

    for (let i = 0; i < size; i++) {
      const coord = (i / (size - 1)) * 2 - 1; // -1 .. +1
      visX[i] = Math.max(0.16, Math.min(1.0, 1.0 - yawBias * coord * 1.15));
      // coord = -1 forehead (top), +1 chin (bottom)
      visY[i] = Math.max(0.32, Math.min(1.0, 1.0 - pitchBias * coord * 0.95));
    }
    return { visX, visY };
  }

  /**
   * Fuse multiple source UV atlases (plus optional mirrored side-angles) into one tailored identity texture.
   * targetPose = null creates the global overview atlas for UI inspection.
   * fusionBalance: 0 = strict pose match, 1 = equal quality-weighted blend across all photos.
   */
  buildFusedAtlas(activeSources, targetPose = null, fusionBalance = 0.62, mirrorMissingAngles = true) {
    if (!activeSources.length || !this.atlasLandmarks) return null;

    // Build list of candidate views (real sources + optional virtual mirrored opposite angles)
    const candidates = [];
    const sigma = 9 + fusionBalance * 46;

    activeSources.forEach((src, srcIdx) => {
      const qualW = Math.pow(Math.max(0.15, src.quality.overall / 100), 1.3);
      let weight = qualW;
      if (targetPose && activeSources.length > 0) {
        const dYaw = src.pose.yaw - targetPose.yaw;
        const dPitch = src.pose.pitch - targetPose.pitch;
        const poseDist = Math.hypot(dYaw, dPitch * 1.15);
        const poseW = Math.exp(-(poseDist * poseDist) / (2 * sigma * sigma));
        weight = qualW * (activeSources.length === 1 ? 1.0 : (0.06 + 0.94 * poseW));
      }
      candidates.push({
        srcIdx,
        data: src.harmonizedData.data,
        visX: src.visibilityX,
        visY: src.visibilityY,
        weight,
        poseLabel: src.poseLabel,
        mirrored: false,
      });

      // Add virtual mirrored opposite view when target turns away from the real reference
      if (mirrorMissingAngles && targetPose && src.mirroredData && Math.abs(targetPose.yaw) >= 8) {
        const realOpposite = Math.sign(src.pose.yaw) !== Math.sign(targetPose.yaw);
        if (realOpposite) {
          // Check whether user already uploaded a real photo close to this opposite angle
          const hasCloserReal = activeSources.some((other) => {
            if (Math.sign(other.pose.yaw) !== Math.sign(targetPose.yaw)) return false;
            return Math.abs(other.pose.yaw - targetPose.yaw) < 14;
          });
          const mirrorPenalty = hasCloserReal ? 0.16 : 0.68;
          const dYaw = src.mirroredPose.yaw - targetPose.yaw;
          const dPitch = src.mirroredPose.pitch - targetPose.pitch;
          const poseDist = Math.hypot(dYaw, dPitch * 1.15);
          const poseW = Math.exp(-(poseDist * poseDist) / (2 * sigma * sigma));
          candidates.push({
            srcIdx,
            data: src.mirroredData.data,
            visX: src.mirroredVisibilityX,
            visY: src.visibilityY,
            weight: qualW * mirrorPenalty * (0.05 + 0.95 * poseW),
            poseLabel: formatPoseLabel(src.mirroredPose),
            mirrored: true,
          });
        }
      }
    });

    const outCanvas = document.createElement('canvas');
    outCanvas.width = ATLAS_SIZE;
    outCanvas.height = ATLAS_SIZE;
    const octx = outCanvas.getContext('2d', { willReadFrequently: true });
    const outImg = octx.createImageData(ATLAS_SIZE, ATLAS_SIZE);
    const out = outImg.data;

    const nCand = candidates.length;
    if (nCand === 1) {
      out.set(candidates[0].data);
      octx.putImageData(outImg, 0, 0);
      return {
        canvas: outCanvas,
        weights: [1],
        contributors: [{
          srcIdx: 0,
          label: candidates[0].poseLabel,
          weight: 1,
          mirrored: false,
        }],
      };
    }

    const totalPix = ATLAS_SIZE * ATLAS_SIZE;
    for (let i = 0; i < totalPix; i++) {
      const o = i * 4;
      const x = i % ATLAS_SIZE;
      const y = (i / ATLAS_SIZE) | 0;
      let sumR = 0, sumG = 0, sumB = 0, sumA = 0, sumW = 0;
      let maxA = 0;

      for (let c = 0; c < nCand; c++) {
        const cand = candidates[c];
        const a = cand.data[o + 3];
        if (a < 8) continue;
        if (a > maxA) maxA = a;
        const w = cand.weight * cand.visX[x] * cand.visY[y] * (a / 255);
        sumR += cand.data[o] * w;
        sumG += cand.data[o + 1] * w;
        sumB += cand.data[o + 2] * w;
        sumA += a * w;
        sumW += w;
      }

      if (sumW > 1e-5) {
        out[o] = sumR / sumW;
        out[o + 1] = sumG / sumW;
        out[o + 2] = sumB / sumW;
        out[o + 3] = Math.min(255, Math.max(maxA * 0.85, sumA / sumW));
      }
    }

    octx.putImageData(outImg, 0, 0);

    const wSum = candidates.reduce((s, c) => s + c.weight, 0) || 1;
    const contributors = candidates
      .map((c) => ({
        srcIdx: c.srcIdx,
        label: c.poseLabel,
        weight: c.weight / wSum,
        mirrored: c.mirrored,
      }))
      .sort((a, b) => b.weight - a.weight)
      .filter((c) => c.weight >= 0.03);

    // Per-original-source weights array for backwards compatibility
    const weights = activeSources.map((_, idx) =>
      candidates
        .filter((c) => c.srcIdx === idx && !c.mirrored)
        .reduce((s, c) => s + c.weight / wSum, 0)
    );

    return {
      canvas: outCanvas,
      weights,
      contributors,
    };
  }

  /**
   * Perform face swap on a target canvas using active source references.
   */
  swapOnTarget(targetCanvas, targetDetections, activeSources, settings, selectedFaceIndices = null) {
    const {
      blendStrength = 0.94,
      colorMatch = 0.82,
      lightingWrap = 0.60,
      edgeFeather = 0.55,
      fusionBalance = 0.62,
      mirrorMissingAngles = true,
      preserveMouth = true,
      preserveEyes = false,
      detailBoost = 0.22,
      faceMode = 'largest',
    } = settings;

    const w = targetCanvas.width;
    const h = targetCanvas.height;

    const outCanvas = document.createElement('canvas');
    outCanvas.width = w;
    outCanvas.height = h;
    const outCtx = outCanvas.getContext('2d', { willReadFrequently: true });
    outCtx.drawImage(targetCanvas, 0, 0);

    let targetsToSwap;
    if (selectedFaceIndices && selectedFaceIndices.length) {
      targetsToSwap = targetDetections.filter((_, idx) => selectedFaceIndices.includes(idx));
    } else if (faceMode === 'all') {
      targetsToSwap = targetDetections;
    } else {
      targetsToSwap = targetDetections.slice(0, 1);
    }

    const usedWeights = [];
    const usedContributors = [];
    const targetPoseLabels = [];

    for (const target of targetsToSwap) {
      const fused = this.buildFusedAtlas(
        activeSources,
        target.pose,
        fusionBalance,
        mirrorMissingAngles
      );
      if (!fused) continue;
      usedWeights.push(fused.weights);
      usedContributors.push(fused.contributors);
      targetPoseLabels.push(target.poseLabel);

      this._compositeSingleFace(outCtx, targetCanvas, target, fused.canvas, {
        blendStrength,
        colorMatch,
        lightingWrap,
        edgeFeather,
        preserveMouth,
        preserveEyes,
        detailBoost,
      });
    }

    return {
      canvas: outCanvas,
      swappedCount: targetsToSwap.length,
      usedWeights: usedWeights[0] || [],
      contributors: usedContributors[0] || [],
      targetPoseLabel: targetPoseLabels[0] || 'Front',
    };
  }

  _compositeSingleFace(outCtx, targetCanvas, target, fusedAtlasCanvas, opts) {
    const w = targetCanvas.width;
    const h = targetCanvas.height;
    const tLm = target.pixelLandmarks;
    const aLm = this.atlasLandmarks;

    // Work strictly inside a padded ROI around the target face for blazing speed & low RAM on iPhone
    const faceSize = Math.max(target.quality.faceWidth, target.quality.faceHeight);
    const pad = Math.ceil(faceSize * 0.28);
    const roiX = Math.max(0, Math.floor(target.quality.bbox.x - pad));
    const roiY = Math.max(0, Math.floor(target.quality.bbox.y - pad));
    const roiW = Math.max(1, Math.min(w - roiX, Math.ceil(target.quality.bbox.width + pad * 2)));
    const roiH = Math.max(1, Math.min(h - roiY, Math.ceil(target.quality.bbox.height + pad * 2)));

    // Local shifted target landmarks
    const localLm = tLm.map((p) => ({ x: p.x - roiX, y: p.y - roiY }));

    // 1. Warp fused UV atlas onto target face geometry inside ROI
    const warpCanvas = document.createElement('canvas');
    warpCanvas.width = roiW;
    warpCanvas.height = roiH;
    const wctx = warpCanvas.getContext('2d', { willReadFrequently: true });
    wctx.imageSmoothingEnabled = true;
    wctx.imageSmoothingQuality = 'high';

    for (const [i0, i1, i2] of this.triangles) {
      drawWarpedTriangle(
        wctx,
        fusedAtlasCanvas,
        aLm[i0], aLm[i1], aLm[i2],
        localLm[i0], localLm[i1], localLm[i2],
        0.7
      );
    }

    // 2. Build tight inset feathered face mask + optional eye/mouth cutouts
    const insetOval = scalePolygon(FACE_OVAL.map((i) => localLm[i]), 0.965, 0.965);
    const featherPx = Math.max(3, Math.round(faceSize * (0.018 + opts.edgeFeather * 0.062)));

    const rawMaskCanvas = document.createElement('canvas');
    rawMaskCanvas.width = roiW;
    rawMaskCanvas.height = roiH;
    const rmCtx = rawMaskCanvas.getContext('2d', { willReadFrequently: true });
    rmCtx.fillStyle = '#000';
    rmCtx.fillRect(0, 0, roiW, roiH);
    rmCtx.fillStyle = '#fff';
    traceSmoothPolygon(rmCtx, insetOval);
    rmCtx.fill();

    // Softly blur face oval mask for seamless jawline/forehead edge blending
    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = roiW;
    maskCanvas.height = roiH;
    const mCtx = maskCanvas.getContext('2d', { willReadFrequently: true });
    mCtx.fillStyle = '#000';
    mCtx.fillRect(0, 0, roiW, roiH);
    mCtx.filter = `blur(${featherPx}px)`;
    mCtx.drawImage(rawMaskCanvas, 0, 0);
    mCtx.filter = 'none';

    // Clip blurred mask softly to the original outer oval so swapped color never bleeds onto background/hair
    const hardClipCanvas = document.createElement('canvas');
    hardClipCanvas.width = roiW;
    hardClipCanvas.height = roiH;
    const hcCtx = hardClipCanvas.getContext('2d');
    hcCtx.drawImage(maskCanvas, 0, 0);
    hcCtx.globalCompositeOperation = 'destination-in';
    hcCtx.fillStyle = '#fff';
    traceSmoothPolygon(hcCtx, scalePolygon(FACE_OVAL.map((i) => localLm[i]), 1.005, 1.005));
    hcCtx.fill();

    // Optional inner mouth preservation when target is smiling/open mouth
    const mouthOpen = getMouthOpenRatio(tLm);
    if (opts.preserveMouth && mouthOpen > 0.075) {
      const holeBlur = Math.max(2, Math.round(faceSize * 0.018));
      hcCtx.save();
      hcCtx.globalCompositeOperation = 'destination-out';
      hcCtx.filter = `blur(${holeBlur}px)`;
      hcCtx.fillStyle = '#fff';
      traceSmoothPolygon(hcCtx, scalePolygon(LIPS_INNER.map((i) => localLm[i]), 1.08, 1.12));
      hcCtx.fill();
      hcCtx.restore();
    }

    // Optional eye preservation for natural gaze / glasses glare
    if (opts.preserveEyes) {
      const eyeBlur = Math.max(2, Math.round(faceSize * 0.016));
      hcCtx.save();
      hcCtx.globalCompositeOperation = 'destination-out';
      hcCtx.filter = `blur(${eyeBlur}px)`;
      hcCtx.fillStyle = '#fff';
      traceSmoothPolygon(hcCtx, scalePolygon(LEFT_EYE.map((i) => localLm[i]), 1.06, 1.15));
      hcCtx.fill();
      traceSmoothPolygon(hcCtx, scalePolygon(RIGHT_EYE.map((i) => localLm[i]), 1.06, 1.15));
      hcCtx.fill();
      hcCtx.restore();
    }

    // 3. Extract ROI pixel buffers for color transfer + directional lighting wrap
    const tgtRoiCanvas = document.createElement('canvas');
    tgtRoiCanvas.width = roiW;
    tgtRoiCanvas.height = roiH;
    const tRoiCtx = tgtRoiCanvas.getContext('2d', { willReadFrequently: true });
    tRoiCtx.drawImage(targetCanvas, roiX, roiY, roiW, roiH, 0, 0, roiW, roiH);

    const tgtImgData = tRoiCtx.getImageData(0, 0, roiW, roiH);
    const srcImgData = wctx.getImageData(0, 0, roiW, roiH);
    const maskImgData = hcCtx.getImageData(0, 0, roiW, roiH);

    // Core skin mask (excludes dark eyebrows/eyes/lips from skewing skin color transfer)
    const skinMask = this._buildSkinStatMask(roiW, roiH, localLm);

    // Skin-tone YCbCr color transfer
    if (opts.colorMatch > 0.01) {
      const srcStats = computeSkinYCbCrStatsFromMask(srcImgData.data, skinMask);
      const tgtStats = computeSkinYCbCrStatsFromMask(tgtImgData.data, skinMask);
      applyColorTransfer(srcImgData.data, srcStats, tgtStats, opts.colorMatch);
    }

    // Low-frequency directional lighting wrap (window light, side shadows, sunset gradient)
    if (opts.lightingWrap > 0.01) {
      const lowBlur = Math.max(8, Math.round(faceSize * 0.14));
      const tLow = this._getBlurredLuminance(tgtRoiCanvas, lowBlur);
      const sLow = this._getBlurredLuminanceFromImageData(srcImgData, roiW, roiH, lowBlur);
      applyLightingWrap(srcImgData.data, sLow, tLow, opts.lightingWrap);
    }

    // Optional crispness / micro-contrast boost
    if (opts.detailBoost > 0.01) {
      applyUnsharpMask(srcImgData.data, roiW, roiH, opts.detailBoost * 0.9);
    }

    // 4. Final alpha composite onto target canvas inside ROI
    const sd = srcImgData.data;
    const td = tgtImgData.data;
    const md = maskImgData.data;
    const strength = Math.max(0, Math.min(1, opts.blendStrength));

    for (let i = 0; i < sd.length; i += 4) {
      const sa = sd[i + 3] / 255;
      if (sa < 0.02) continue;
      // Mask alpha is stored in luminance/red channel
      const ma = (md[i] / 255) * sa * strength;
      if (ma < 0.004) continue;
      const inv = 1 - ma;
      td[i] = sd[i] * ma + td[i] * inv;
      td[i + 1] = sd[i + 1] * ma + td[i + 1] * inv;
      td[i + 2] = sd[i + 2] * ma + td[i + 2] * inv;
    }

    outCtx.putImageData(tgtImgData, roiX, roiY);
  }

  _buildPolygonMask(w, h, polygon, blurPx = 0) {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, w, h);
    if (blurPx > 0) ctx.filter = `blur(${blurPx}px)`;
    ctx.fillStyle = '#fff';
    traceSmoothPolygon(ctx, polygon);
    ctx.fill();
    ctx.filter = 'none';
    const d = ctx.getImageData(0, 0, w, h).data;
    const out = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) out[i] = d[i * 4];
    return out;
  }

  _buildSkinStatMask(w, h, localLm) {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = '#fff';
    traceSmoothPolygon(ctx, scalePolygon(FACE_OVAL.map((i) => localLm[i]), 0.88, 0.88));
    ctx.fill();

    // Exclude eyes, brows & outer lips from skin color statistics
    ctx.fillStyle = '#000';
    for (const group of [LEFT_EYE, RIGHT_EYE, LEFT_BROW, RIGHT_BROW, LIPS_OUTER]) {
      traceSmoothPolygon(ctx, scalePolygon(group.map((i) => localLm[i]), 1.15, 1.15));
      ctx.fill();
    }
    const d = ctx.getImageData(0, 0, w, h).data;
    const out = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) out[i] = d[i * 4];
    return out;
  }

  _getBlurredLuminance(srcCanvas, blurPx) {
    const w = srcCanvas.width;
    const h = srcCanvas.height;
    // Downsample for fast, smooth Gaussian-like blur on mobile Safari
    const scale = Math.max(0.2, Math.min(0.5, 64 / Math.max(w, h)));
    const sw = Math.max(8, Math.round(w * scale));
    const sh = Math.max(8, Math.round(h * scale));

    const small = document.createElement('canvas');
    small.width = sw;
    small.height = sh;
    const sctx = small.getContext('2d');
    sctx.filter = `blur(${Math.max(1, blurPx * scale)}px)`;
    sctx.drawImage(srcCanvas, 0, 0, sw, sh);
    sctx.filter = 'none';

    const back = document.createElement('canvas');
    back.width = w;
    back.height = h;
    const bctx = back.getContext('2d', { willReadFrequently: true });
    bctx.drawImage(small, 0, 0, w, h);
    const d = bctx.getImageData(0, 0, w, h).data;

    const lum = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      lum[i] = 0.299 * d[o] + 0.587 * d[o + 1] + 0.114 * d[o + 2];
    }
    return lum;
  }

  _getBlurredLuminanceFromImageData(imgData, w, h, blurPx) {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    c.getContext('2d').putImageData(imgData, 0, 0);
    return this._getBlurredLuminance(c, blurPx);
  }
}

// --- Pure Canvas2D & Color Math Helpers ---

function traceSmoothPolygon(ctx, pts) {
  if (!pts.length) return;
  ctx.beginPath();
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length; i++) {
    ctx.lineTo(pts[i].x, pts[i].y);
  }
  ctx.closePath();
}

/**
 * Draw a single textured affine-warped triangle with slight centroid expansion
 * to eliminate hairline antialiasing seams between adjacent mesh triangles.
 */
function drawWarpedTriangle(ctx, img, s0, s1, s2, d0, d1, d2, expandPx = 0.65) {
  const denom = (s0.x * (s1.y - s2.y) + s1.x * (s2.y - s0.y) + s2.x * (s0.y - s1.y));
  if (Math.abs(denom) < 1e-3) return;

  // Expand destination triangle slightly away from its centroid
  let cd0 = d0, cd1 = d1, cd2 = d2;
  if (expandPx > 0) {
    const cx = (d0.x + d1.x + d2.x) / 3;
    const cy = (d0.y + d1.y + d2.y) / 3;
    const grow = (p) => {
      const dx = p.x - cx, dy = p.y - cy;
      const len = Math.hypot(dx, dy);
      if (len < 1e-4) return p;
      const f = (len + expandPx) / len;
      return { x: cx + dx * f, y: cy + dy * f };
    };
    cd0 = grow(d0);
    cd1 = grow(d1);
    cd2 = grow(d2);
  }

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(cd0.x, cd0.y);
  ctx.lineTo(cd1.x, cd1.y);
  ctx.lineTo(cd2.x, cd2.y);
  ctx.closePath();
  ctx.clip();

  const a = (d0.x * (s1.y - s2.y) + d1.x * (s2.y - s0.y) + d2.x * (s0.y - s1.y)) / denom;
  const b = (d0.y * (s1.y - s2.y) + d1.y * (s2.y - s0.y) + d2.y * (s0.y - s1.y)) / denom;
  const c = (d0.x * (s2.x - s1.x) + d1.x * (s0.x - s2.x) + d2.x * (s1.x - s0.x)) / denom;
  const d = (d0.y * (s2.x - s1.x) + d1.y * (s0.x - s2.x) + d2.y * (s1.x - s0.x)) / denom;
  const e = (d0.x * (s1.x * s2.y - s2.x * s1.y) + d1.x * (s2.x * s0.y - s0.x * s2.y) + d2.x * (s0.x * s1.y - s1.x * s0.y)) / denom;
  const f = (d0.y * (s1.x * s2.y - s2.x * s1.y) + d1.y * (s2.x * s0.y - s0.x * s2.y) + d2.y * (s0.x * s1.y - s1.x * s0.y)) / denom;

  ctx.transform(a, b, c, d, e, f);
  ctx.drawImage(img, 0, 0);
  ctx.restore();
}

function rgbToYCbCr(r, g, b) {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
  const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  return [y, cb, cr];
}

function yCbCrToRgb(y, cb, cr) {
  const r = y + 1.402 * (cr - 128);
  const g = y - 0.344136 * (cb - 128) - 0.714136 * (cr - 128);
  const b = y + 1.772 * (cb - 128);
  return [
    r < 0 ? 0 : r > 255 ? 255 : r,
    g < 0 ? 0 : g > 255 ? 255 : g,
    b < 0 ? 0 : b > 255 ? 255 : b,
  ];
}

function computeSkinYCbCrStats(rgba, canonicalMask, size, lm) {
  // Quick skin-safe mask excluding eyes/brows/lips in atlas space
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, size, size);
  ctx.fillStyle = '#fff';
  traceSmoothPolygon(ctx, scalePolygon(FACE_OVAL.map((i) => lm[i]), 0.88, 0.88));
  ctx.fill();
  ctx.fillStyle = '#000';
  for (const group of [LEFT_EYE, RIGHT_EYE, LEFT_BROW, RIGHT_BROW, LIPS_OUTER]) {
    traceSmoothPolygon(ctx, scalePolygon(group.map((i) => lm[i]), 1.15, 1.15));
    ctx.fill();
  }
  const md = ctx.getImageData(0, 0, size, size).data;
  const mask = new Uint8Array(size * size);
  for (let i = 0; i < size * size; i++) {
    mask[i] = Math.min(canonicalMask[i], md[i * 4]);
  }
  return computeSkinYCbCrStatsFromMask(rgba, mask);
}

function computeSkinYCbCrStatsFromMask(rgba, mask) {
  let n = 0;
  let sy = 0, scb = 0, scr = 0;
  let sy2 = 0, scb2 = 0, scr2 = 0;

  for (let i = 0; i < mask.length; i++) {
    if (mask[i] < 128) continue;
    const o = i * 4;
    if (rgba[o + 3] < 200) continue;
    const [y, cb, cr] = rgbToYCbCr(rgba[o], rgba[o + 1], rgba[o + 2]);
    sy += y; scb += cb; scr += cr;
    sy2 += y * y; scb2 += cb * cb; scr2 += cr * cr;
    n++;
  }
  if (n < 20) {
    return { meanY: 128, meanCb: 120, meanCr: 145, stdY: 28, stdCb: 8, stdCr: 8 };
  }
  const meanY = sy / n, meanCb = scb / n, meanCr = scr / n;
  return {
    meanY,
    meanCb,
    meanCr,
    stdY: Math.max(6, Math.sqrt(Math.max(0, sy2 / n - meanY * meanY))),
    stdCb: Math.max(3, Math.sqrt(Math.max(0, scb2 / n - meanCb * meanCb))),
    stdCr: Math.max(3, Math.sqrt(Math.max(0, scr2 / n - meanCr * meanCr))),
  };
}

function harmonizeAtlasColors(srcImageData, srcStats, targetStats, amount = 0.7) {
  const out = new ImageData(new Uint8ClampedArray(srcImageData.data), srcImageData.width, srcImageData.height);
  applyColorTransfer(out.data, srcStats, targetStats, amount);
  return out;
}

function applyColorTransfer(rgba, srcStats, tgtStats, amount) {
  const rY = Math.max(0.7, Math.min(1.42, tgtStats.stdY / srcStats.stdY));
  const rCb = Math.max(0.65, Math.min(1.45, tgtStats.stdCb / srcStats.stdCb));
  const rCr = Math.max(0.65, Math.min(1.45, tgtStats.stdCr / srcStats.stdCr));

  // Blend slightly stronger on skin hue (Cb/Cr) than contrast so source identity stays crisp
  const aY = amount * 0.85;
  const aC = amount;

  for (let i = 0; i < rgba.length; i += 4) {
    if (rgba[i + 3] < 8) continue;
    const [y, cb, cr] = rgbToYCbCr(rgba[i], rgba[i + 1], rgba[i + 2]);
    const ny = (y - srcStats.meanY) * rY + tgtStats.meanY;
    const ncb = (cb - srcStats.meanCb) * rCb + tgtStats.meanCb;
    const ncr = (cr - srcStats.meanCr) * rCr + tgtStats.meanCr;

    const fy = y + (ny - y) * aY;
    const fcb = cb + (ncb - cb) * aC;
    const fcr = cr + (ncr - cr) * aC;

    const [r, g, b] = yCbCrToRgb(fy, fcb, fcr);
    rgba[i] = r;
    rgba[i + 1] = g;
    rgba[i + 2] = b;
  }
}

function applyLightingWrap(rgba, srcLow, tgtLow, amount) {
  const n = srcLow.length;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    if (rgba[o + 3] < 8) continue;
    const s = Math.max(24, srcLow[i]);
    const t = Math.max(18, tgtLow[i]);
    const ratio = Math.max(0.64, Math.min(1.52, t / s));
    const gain = 1 + (ratio - 1) * amount;
    rgba[o] = Math.min(255, rgba[o] * gain);
    rgba[o + 1] = Math.min(255, rgba[o + 1] * gain);
    rgba[o + 2] = Math.min(255, rgba[o + 2] * gain);
  }
}

function applyUnsharpMask(rgba, w, h, amount) {
  const copy = new Uint8ClampedArray(rgba);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = (y * w + x) * 4;
      if (copy[idx + 3] < 120) continue;
      for (let c = 0; c < 3; c++) {
        const blur = (
          copy[idx + c] * 4 +
          copy[idx - 4 + c] + copy[idx + 4 + c] +
          copy[idx - w * 4 + c] + copy[idx + w * 4 + c]
        ) * 0.125;
        const val = copy[idx + c] + (copy[idx + c] - blur) * amount;
        rgba[idx + c] = val < 0 ? 0 : val > 255 ? 255 : val;
      }
    }
  }
}

/**
 * Horizontally mirror an already-canonical centered UV atlas to synthesize
 * the opposite side-angle view when the user hasn't uploaded that angle yet.
 */
function mirrorAtlasImageData(imageData, size) {
  const src = imageData.data;
  const out = new ImageData(size, size);
  const dst = out.data;

  for (let y = 0; y < size; y++) {
    const rowOff = y * size * 4;
    for (let x = 0; x < size; x++) {
      const mx = size - 1 - x;
      const so = rowOff + mx * 4;
      const doff = rowOff + x * 4;
      dst[doff] = src[so];
      dst[doff + 1] = src[so + 1];
      dst[doff + 2] = src[so + 2];
      dst[doff + 3] = src[so + 3];
    }
  }
  return out;
}

