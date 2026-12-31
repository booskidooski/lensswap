// Facial geometry, canonical alignment, Delaunay triangulation, pose & quality scoring.

// MediaPipe Face Landmarker standard 468/478 contour indices
export const FACE_OVAL = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];

// Slightly inset face ring (excludes harsh edge ears/hairline background spill)
export const INNER_OVAL = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];

export const LEFT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7];
export const RIGHT_EYE = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382];

export const LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
export const RIGHT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276];

export const LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
export const LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191];

// Well-spaced symmetric anchor landmarks for smooth, crisp piecewise affine warping
// (avoids overcrowded micro-triangles that tear on expression differences).
export const MESH_INDICES = Array.from(new Set([
  // Face oval contour
  ...FACE_OVAL,
  // Brows
  ...LEFT_BROW,
  ...RIGHT_BROW,
  // Eyes
  ...LEFT_EYE,
  ...RIGHT_EYE,
  // Nose bridge, tip, nostrils & wings
  168, 6, 197, 195, 5, 4, 1, 19, 94, 2,
  98, 97, 326, 327, 48, 115, 220, 45, 275, 440, 344, 278,
  129, 49, 209, 198, 217, 174, 196, 122, 193,
  358, 279, 429, 420, 437, 399, 419, 351, 417,
  // Outer lips & inner lips
  ...LIPS_OUTER,
  ...LIPS_INNER,
  // Forehead interior
  151, 9, 8, 108, 337, 104, 333, 69, 299, 71, 301,
  // Cheeks, temples, nasolabial & under-eye support
  50, 280, 101, 330, 118, 347, 119, 348, 120, 349, 121, 350,
  116, 345, 117, 346, 123, 352, 147, 376, 187, 411,
  205, 425, 206, 426, 207, 427, 216, 436, 203, 423,
  36, 266, 142, 371, 92, 322, 165, 391, 167, 393, 164,
  // Chin, lower cheeks & jaw support
  199, 175, 171, 396, 200, 421, 201, 418, 406, 182, 18,
  210, 430, 211, 431, 212, 432, 214, 434, 135, 364, 169, 394,
  138, 367, 192, 416, 170, 395, 204, 424, 140, 369,
]));

export function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Ray-casting point-in-polygon check.
 */
export function pointInPolygon(px, py, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x, yi = polygon[i].y;
    const xj = polygon[j].x, yj = polygon[j].y;
    const intersect = ((yi > py) !== (yj > py)) &&
      (px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

/**
 * Compute polygon centroid.
 */
export function getPolygonCentroid(points) {
  let sx = 0, sy = 0;
  for (const p of points) {
    sx += p.x;
    sy += p.y;
  }
  return { x: sx / points.length, y: sy / points.length };
}

/**
 * Scale a polygon outward/inward relative to its centroid.
 */
export function scalePolygon(points, factorX, factorY = factorX) {
  const c = getPolygonCentroid(points);
  return points.map((p) => ({
    x: c.x + (p.x - c.x) * factorX,
    y: c.y + (p.y - c.y) * factorY,
  }));
}

/**
 * Convert normalized MediaPipe landmarks to pixel coordinates.
 */
export function landmarksToPixels(landmarks, width, height) {
  return landmarks.map((lm) => ({
    x: lm.x * width,
    y: lm.y * height,
    z: (lm.z || 0) * width,
  }));
}

/**
 * Estimate head pose (yaw, pitch, roll in degrees) from MediaPipe's 4x4 transformation matrix.
 * Falls back cleanly to landmark geometry if matrix is unavailable.
 */
export function estimateHeadPose(landmarks, matrixData = null) {
  if (matrixData && matrixData.length >= 16) {
    // Column-major 4x4 matrix from MediaPipe FaceLandmarker
    const m00 = matrixData[0], m01 = matrixData[4], m02 = matrixData[8];
    const m10 = matrixData[1], m11 = matrixData[5], m12 = matrixData[9];
    const m20 = matrixData[2], m21 = matrixData[6], m22 = matrixData[10];

    const sy = Math.hypot(m00, m10);
    let pitch, yaw, roll;
    if (sy > 1e-6) {
      pitch = Math.atan2(m21, m22);
      yaw = Math.atan2(-m20, sy);
      roll = Math.atan2(m10, m00);
    } else {
      pitch = Math.atan2(-m12, m11);
      yaw = Math.atan2(-m20, sy);
      roll = 0;
    }
    const rad2deg = 180 / Math.PI;
    return {
      yaw: +(yaw * rad2deg).toFixed(1),
      pitch: +(pitch * rad2deg).toFixed(1),
      roll: +(roll * rad2deg).toFixed(1),
    };
  }

  // Geometric fallback from eyes, nose tip & cheeks
  const leftEye = landmarks[33];
  const rightEye = landmarks[263];
  const nose = landmarks[1];
  const forehead = landmarks[10];
  const chin = landmarks[152];
  const eyeMidX = (leftEye.x + rightEye.x) * 0.5;
  const eyeMidY = (leftEye.y + rightEye.y) * 0.5;
  const eyeSpan = Math.max(1e-5, Math.hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y));
  const faceHeight = Math.max(1e-5, Math.hypot(chin.x - forehead.x, chin.y - forehead.y));

  const yaw = ((nose.x - eyeMidX) / eyeSpan) * 90;
  const pitch = (((nose.y - eyeMidY) / faceHeight) - 0.30) * 110;
  const roll = Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x) * (180 / Math.PI);

  return {
    yaw: +Math.max(-65, Math.min(65, yaw)).toFixed(1),
    pitch: +Math.max(-45, Math.min(45, pitch)).toFixed(1),
    roll: +roll.toFixed(1),
  };
}

/**
 * Human-readable pose bucket & label for coverage UI.
 */
export function classifyPoseBucket(pose) {
  if (pose.yaw <= -11) return 'left';
  if (pose.yaw >= 11) return 'right';
  if (pose.pitch <= -12) return 'up';
  if (pose.pitch >= 12) return 'down';
  return 'front';
}

export function formatPoseLabel(pose) {
  const ay = Math.abs(pose.yaw);
  const ap = Math.abs(pose.pitch);
  if (ay < 10 && ap < 10) return 'Front';
  const parts = [];
  if (ay >= 10) parts.push(`${pose.yaw > 0 ? 'Right' : 'Left'} ${Math.round(ay)}°`);
  if (ap >= 11) parts.push(`${pose.pitch > 0 ? 'Down' : 'Up'} ${Math.round(ap)}°`);
  return parts.join(' · ') || 'Front';
}

/**
 * Align a set of pixel landmarks into canonical UV atlas space (size x size)
 * using eye-line roll correction + similarity scaling, keeping face centered.
 */
export function alignLandmarksToCanonical(pixelLandmarks, atlasSize = 512) {
  const leftEyeCenter = getPolygonCentroid([
    pixelLandmarks[33], pixelLandmarks[133], pixelLandmarks[159], pixelLandmarks[145],
  ]);
  const rightEyeCenter = getPolygonCentroid([
    pixelLandmarks[362], pixelLandmarks[263], pixelLandmarks[386], pixelLandmarks[374],
  ]);
  const noseBase = pixelLandmarks[168];
  const chin = pixelLandmarks[152];
  const forehead = pixelLandmarks[10];

  const eyeMidX = (leftEyeCenter.x + rightEyeCenter.x) * 0.5;
  const eyeMidY = (leftEyeCenter.y + rightEyeCenter.y) * 0.5;
  const dx = rightEyeCenter.x - leftEyeCenter.x;
  const dy = rightEyeCenter.y - leftEyeCenter.y;
  const eyeDist = Math.max(1e-4, Math.hypot(dx, dy));
  const angle = Math.atan2(dy, dx);

  // Use vertical face height as complementary scale for angled faces
  const faceHeight = Math.max(1e-4, Math.hypot(chin.x - forehead.x, chin.y - forehead.y));
  const targetFaceHeight = atlasSize * 0.72;
  const targetEyeDist = atlasSize * 0.34;
  // Blend both scales so side profiles don't blow up horizontally
  const scale = Math.min(targetEyeDist / eyeDist, (targetFaceHeight / faceHeight) * 1.12);

  // Rotate around eyeMid to make eye-line horizontal, then anchor at canonical position
  const cosA = Math.cos(-angle);
  const sinA = Math.sin(-angle);
  const targetMidX = atlasSize * 0.5;
  const targetMidY = atlasSize * 0.41;

  // Small vertical center adjustment using nose bridge
  const refCenterY = eyeMidY * 0.78 + noseBase.y * 0.22;

  return pixelLandmarks.map((pt) => {
    const rx = pt.x - eyeMidX;
    const ry = pt.y - refCenterY;
    return {
      x: targetMidX + (rx * cosA - ry * sinA) * scale,
      y: targetMidY + (rx * sinA + ry * cosA) * scale,
    };
  });
}

/**
 * Build a weighted canonical landmark layout across active sources (stabilizes UV atlas geometry).
 */
export function computeCanonicalAtlasLandmarks(sources, atlasSize = 512) {
  if (!sources.length) return null;
  const count = sources[0].canonicalLandmarks.length;
  const out = new Array(count);

  // Strongly prefer frontal high-quality images for the base UV layout so features stay symmetric
  let totalW = 0;
  const weights = sources.map((s) => {
    const frontFactor = Math.exp(-(s.pose.yaw * s.pose.yaw) / (2 * 18 * 18));
    const w = Math.max(0.05, (s.quality.overall / 100) * (0.25 + 0.75 * frontFactor));
    totalW += w;
    return w;
  });

  for (let i = 0; i < count; i++) {
    let sx = 0, sy = 0;
    for (let k = 0; k < sources.length; k++) {
      sx += sources[k].canonicalLandmarks[i].x * weights[k];
      sy += sources[k].canonicalLandmarks[i].y * weights[k];
    }
    out[i] = { x: sx / totalW, y: sy / totalW };
  }

  // Symmetrize softly around center vertical axis so left/right cheeks have balanced UV area
  const midX = atlasSize * 0.5;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const idx of FACE_OVAL) {
    if (out[idx].x < minX) minX = out[idx].x;
    if (out[idx].x > maxX) maxX = out[idx].x;
    if (out[idx].y < minY) minY = out[idx].y;
    if (out[idx].y > maxY) maxY = out[idx].y;
  }
  const shiftX = midX - (minX + maxX) * 0.5;
  const shiftY = atlasSize * 0.51 - (minY + maxY) * 0.5;
  const boxScale = Math.min(
    (atlasSize * 0.78) / Math.max(1, maxX - minX),
    (atlasSize * 0.84) / Math.max(1, maxY - minY),
  );

  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  return out.map((p) => ({
    x: cx + shiftX + (p.x - cx) * boxScale,
    y: cy + shiftY + (p.y - cy) * boxScale,
  }));
}

/**
 * Bowyer-Watson Delaunay triangulation returning tuples of landmark indices [i0, i1, i2].
 * Filtered strictly to non-degenerate triangles inside the face oval polygon.
 */
export function buildFaceTriangulation(canonicalLandmarks, subsetIndices = MESH_INDICES) {
  const pts = subsetIndices.map((lmIdx) => ({
    lmIdx,
    x: canonicalLandmarks[lmIdx].x,
    y: canonicalLandmarks[lmIdx].y,
  }));

  // Build bounding super-triangle
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of pts) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  const dx = maxX - minX;
  const dy = maxY - minY;
  const dmax = Math.max(dx, dy) * 2.5;
  const midX = (minX + maxX) * 0.5;
  const midY = (minY + maxY) * 0.5;

  const s0 = { x: midX - 2 * dmax, y: midY - dmax, super: true };
  const s1 = { x: midX, y: midY + 2 * dmax, super: true };
  const s2 = { x: midX + 2 * dmax, y: midY - dmax, super: true };

  const all = [...pts, s0, s1, s2];
  const n = pts.length;
  let triangles = [[n, n + 1, n + 2]];

  function inCircumcircle(p, a, b, c) {
    const ax = a.x - p.x, ay = a.y - p.y;
    const bx = b.x - p.x, by = b.y - p.y;
    const cx = c.x - p.x, cy = c.y - p.y;
    const det =
      (ax * ax + ay * ay) * (bx * cy - cx * by) -
      (bx * bx + by * by) * (ax * cy - cx * ay) +
      (cx * cx + cy * cy) * (ax * by - bx * ay);
    const orient = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    return orient > 0 ? det > 0 : det < 0;
  }

  for (let i = 0; i < n; i++) {
    const p = all[i];
    const bad = [];
    const good = [];

    for (const tri of triangles) {
      if (inCircumcircle(p, all[tri[0]], all[tri[1]], all[tri[2]])) {
        bad.push(tri);
      } else {
        good.push(tri);
      }
    }

    // Collect boundary edges of polygonal hole
    const edgeCount = new Map();
    const addEdge = (u, v) => {
      const a = Math.min(u, v);
      const b = Math.max(u, v);
      const key = `${a}_${b}`;
      edgeCount.set(key, (edgeCount.get(key) || 0) + 1);
    };

    for (const [a, b, c] of bad) {
      addEdge(a, b);
      addEdge(b, c);
      addEdge(c, a);
    }

    for (const [key, count] of edgeCount.entries()) {
      if (count === 1) {
        const [u, v] = key.split('_').map(Number);
        good.push([u, v, i]);
      }
    }
    triangles = good;
  }

  const ovalPoly = FACE_OVAL.map((idx) => canonicalLandmarks[idx]);
  const result = [];

  for (const [a, b, c] of triangles) {
    if (a >= n || b >= n || c >= n) continue;
    const pa = all[a], pb = all[b], pc = all[c];
    const area2 = Math.abs((pb.x - pa.x) * (pc.y - pa.y) - (pc.x - pa.x) * (pb.y - pa.y));
    if (area2 < 8) continue; // skip slivers

    const centX = (pa.x + pb.x + pc.x) / 3;
    const centY = (pa.y + pb.y + pc.y) / 3;
    if (!pointInPolygon(centX, centY, ovalPoly)) continue;

    result.push([pa.lmIdx, pb.lmIdx, pc.lmIdx]);
  }

  return result;
}

/**
 * Evaluate source reference photo quality (sharpness, resolution, eye openness, exposure, pose).
 */
export function scoreSourceFace(imageCanvas, pixelLandmarks, pose) {
  const oval = FACE_OVAL.map((i) => pixelLandmarks[i]);
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of oval) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  const x0 = Math.max(0, Math.floor(minX));
  const y0 = Math.max(0, Math.floor(minY));
  const w = Math.max(1, Math.min(imageCanvas.width - x0, Math.ceil(maxX - minX)));
  const h = Math.max(1, Math.min(imageCanvas.height - y0, Math.ceil(maxY - minY)));

  // 1. Resolution score (320px+ face width = full credit)
  const faceSize = Math.min(w, h);
  const resScore = Math.max(0, Math.min(1, (faceSize - 60) / 260));

  // 2. Sharpness (Laplacian variance on a downsampled 96x96 face crop) + Exposure
  const probe = document.createElement('canvas');
  const ps = 96;
  probe.width = ps;
  probe.height = ps;
  const pctx = probe.getContext('2d', { willReadFrequently: true });
  pctx.drawImage(imageCanvas, x0, y0, w, h, 0, 0, ps, ps);
  const { data } = pctx.getImageData(0, 0, ps, ps);

  const lum = new Float32Array(ps * ps);
  let sumL = 0, clipped = 0;
  for (let i = 0; i < ps * ps; i++) {
    const o = i * 4;
    const l = 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
    lum[i] = l;
    sumL += l;
    if (l < 14 || l > 246) clipped++;
  }
  const meanL = sumL / (ps * ps);
  let lapSum = 0, lapSq = 0, lapN = 0;
  for (let y = 1; y < ps - 1; y++) {
    for (let x = 1; x < ps - 1; x++) {
      const idx = y * ps + x;
      const lap = -4 * lum[idx] + lum[idx - 1] + lum[idx + 1] + lum[idx - ps] + lum[idx + ps];
      lapSum += lap;
      lapSq += lap * lap;
      lapN++;
    }
  }
  const lapMean = lapSum / lapN;
  const lapVar = Math.max(0, lapSq / lapN - lapMean * lapMean);
  const sharpScore = Math.max(0, Math.min(1, (Math.sqrt(lapVar) - 4) / 22));

  const exposureBalance = 1 - Math.min(1, Math.abs(meanL - 132) / 95);
  const clipPenalty = Math.min(0.4, (clipped / (ps * ps)) * 2.0);
  const expScore = Math.max(0, Math.min(1, exposureBalance - clipPenalty));

  // 3. Eye openness (Eye Aspect Ratio)
  const leftEAR = dist2D(pixelLandmarks[159], pixelLandmarks[145]) /
    Math.max(1e-4, dist2D(pixelLandmarks[33], pixelLandmarks[133]));
  const rightEAR = dist2D(pixelLandmarks[386], pixelLandmarks[374]) /
    Math.max(1e-4, dist2D(pixelLandmarks[362], pixelLandmarks[263]));
  const avgEAR = (leftEAR + rightEAR) * 0.5;
  const eyesScore = Math.max(0, Math.min(1, (avgEAR - 0.14) / 0.18));

  // 4. Mild pose bonus (moderate angles still score very well for coverage!)
  const poseAbs = Math.hypot(pose.yaw, pose.pitch);
  const poseScore = Math.max(0.35, 1 - poseAbs / 78);

  const overall = Math.round(
    (resScore * 0.25 + sharpScore * 0.30 + expScore * 0.20 + eyesScore * 0.10 + poseScore * 0.15) * 100
  );

  return {
    overall: Math.max(10, Math.min(100, overall)),
    resolution: Math.round(resScore * 100),
    sharpness: Math.round(sharpScore * 100),
    exposure: Math.round(expScore * 100),
    eyesOpen: Math.round(eyesScore * 100),
    faceWidth: w,
    faceHeight: h,
    bbox: { x: x0, y: y0, width: w, height: h },
  };
}

/**
 * Measure target mouth openness ratio (used for automatic inner-mouth preservation).
 */
export function getMouthOpenRatio(pixelLandmarks) {
  const mouthH = dist2D(pixelLandmarks[13], pixelLandmarks[14]);
  const mouthW = Math.max(1e-4, dist2D(pixelLandmarks[78], pixelLandmarks[308]));
  return mouthH / mouthW;
}
