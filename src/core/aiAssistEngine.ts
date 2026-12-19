import * as THREE from 'three';
import { createMultiMaterialShader } from './multiMaterialShader';
import { buildViewportGeometry, getTriangleCount } from './meshUtils';
import { EditableMeshData, ToolheadSlot } from '../types/studio';

export type AiAssistViewName = 'Left' | 'Right' | 'Front' | 'Back' | 'Top';

export const AI_ASSIST_VIEWS: readonly AiAssistViewName[] = [
  'Left',
  'Right',
  'Front',
  'Back',
  'Top',
];

export const AI_ASSIST_DEFAULT_VIEWS: AiAssistViewName[] = [
  'Left',
  'Right',
  'Front',
  'Back',
  'Top',
];

export const AI_ASSIST_RESOLUTION = 1024;

export interface AiAssistPaletteColor {
  id: string;
  partName: string;
  hex: string;
}

export type AiAssistPromptStyle = 'Realistic' | 'Cartoon' | 'Bold' | 'Pastel' | 'Anime';

export const AI_ASSIST_PROMPT_STYLES: readonly AiAssistPromptStyle[] = [
  'Realistic',
  'Cartoon',
  'Bold',
  'Pastel',
  'Anime',
];

export const AI_ASSIST_STYLE_INSTRUCTIONS: Record<AiAssistPromptStyle, string> = {
  Realistic:
    'Use natural colours that match how this subject looks in real life. Muted, believable tones, no invented colours.',
  Cartoon:
    'Use bright, friendly cartoon colours. Simple cheerful tones, clearly different from each other, no gradients.',
  Bold:
    'Use strong, highly saturated, high-contrast colours. Every colour must be clearly different from the others.',
  Pastel:
    'Use soft, light pastel colours with low saturation and high brightness. Every colour must still be clearly different from the others.',
  Anime:
    'Use an anime cel-shaded palette: flat saturated hues, crisp hard edges, no gradients, no airbrushing, no soft shading.',
};

export const AI_ASSIST_DEFAULT_PALETTE: readonly AiAssistPaletteColor[] = [];

export interface AiAssistCapturedView {
  view: AiAssistViewName;
  fileName: string;
  pngBlob: Blob;
  previewUrl: string;
  idBuffer: Uint32Array;
  depthBuffer: Float32Array;
  cameraMatrix: Float32Array;
  cameraWorldMatrix: Float32Array;
  projectionMatrix: Float32Array;
  resolution: { width: number; height: number };
}

export interface AiAssistCoverageResult {
  visibleTriangles: number;
  totalTriangles: number;
  percent: number;
  coveredSilhouettePixels: number;
  totalSilhouettePixels: number;
  silhouettePercent: number;
  isLowCoverage: boolean;
}

export const AI_ASSIST_PROMPT_TEMPLATE = `You will recolour a 3D model that is printed in a single flat colour. This is a colour texture pass, not a redraw.

This model will be 3D printed with four filaments. Choose colours that survive printing: solid, clearly separated hues that stay distinct when printed, with no gradients, no soft transitions and no fine texture. Anything that depends on smooth shading will not print.

I am uploading 5 images: Left, Right, Front, Back, Top. They are five views of the exact same painted 3D model at the same scale and lighting, rendered orthographically at 1024x1024, so every part, colour, and painted detail must match consistently across all five views.

Return 5 separate images, in the same order as the inputs, each square, at least 1024x1024, at the highest resolution you can produce.

{{COLOUR_LINE}}
Use at most four colours in total, and use the exact same colour values in all five images. The model is printed with four filaments, so any fifth colour cannot be printed and will be lost. Do not introduce black for outlines, eyes, eyebrows, or fold lines unless black is one of your four chosen colours.

Rules:
1. Recolour the surface only. Do not redraw, restyle, smooth, simplify or re-proportion. Every silhouette edge, every limb, every strand of hair stays exactly where it is.
2. Replace all shading with flat, even colour. The recoloured image must contain no shadow, no cast shadow, no ambient occlusion, no highlight, no specular reflection and no gradient. Every part is one solid colour, filled evenly from edge to edge. The app re-lights the model after import, so any shading left in the image would be printed into the model as a wrong colour.
3. No new gradients, texture, noise, outlines, annotations, a soft shadow under the model or vignette.
4. The background must be a flat mid-grey, exactly RGB 128 128 128, uniform across the whole frame, with no gradient, no vignette, no shadow and no texture. Keep the silhouette pixel-identical to the input image.
5. Where a part is ambiguous, follow the original image, not your own interpretation.
6. Do not change the camera, framing, crop, scale or aspect ratio, and do not add or remove geometry.
7. Keep every feature identical across all five views: eyes, eyebrows, mouth, logos, and markings must have the exact same colour, style, and placement in every view where they are visible, and must not be invented in one view if absent in another. Never draw ink outlines, ear lines, muscle lines, or cloth-fold lines.

After the images, write a short table: part name and the final colour you used, one row per colour.`;

/**
 * Normalizes a hex string for display/prompt output (#RRGGBB).
 */
export function normalizePaletteHex(raw: string): string {
  const clean = raw.trim().replace(/^#/, '');
  if (/^[0-9a-fA-F]{6}$/.test(clean)) {
    return `#${clean.toUpperCase()}`;
  }
  if (/^[0-9a-fA-F]{3}$/.test(clean)) {
    const expanded = clean
      .split('')
      .map((ch) => ch + ch)
      .join('');
    return `#${expanded.toUpperCase()}`;
  }
  return raw.trim().toUpperCase() || '#FFFFFF';
}

/**
 * Returns the Gemini colour-pass prompt populated with either the user's Add Colour hexes (max 4)
 * or the selected Style instruction.
 */
export function buildAiAssistPrompt(
  _selectedViews: readonly AiAssistViewName[],
  palette: readonly AiAssistPaletteColor[],
  style: AiAssistPromptStyle = 'Realistic'
): string {
  const addedHexes = palette
    .filter((row) => row.hex.trim().length > 0)
    .slice(0, 4)
    .map((row) => normalizePaletteHex(row.hex));

  const colourLine =
    addedHexes.length > 0
      ? `Use only these colours: ${addedHexes.join(', ')}. Assign each part of the subject to the colour that fits it best. Do not use any other colour and do not blend between them.`
      : AI_ASSIST_STYLE_INSTRUCTIONS[style] ?? AI_ASSIST_STYLE_INSTRUCTIONS.Realistic;

  return AI_ASSIST_PROMPT_TEMPLATE.replace('{{COLOUR_LINE}}', colourLine);
}

/**
 * Produces deterministic download file names (`modelname_view_1024.png`).
 */
export function sanitizeAiAssistModelName(modelName: string): string {
  const cleaned = modelName
    .trim()
    .toLowerCase()
    .replace(/\.[^.]+$/, '')
    .replace(/[^a-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return cleaned.length > 0 ? cleaned : 'model';
}

export function getAiAssistFileName(
  modelName: string,
  view: AiAssistViewName
): string {
  return `${sanitizeAiAssistModelName(modelName)}_${view.toLowerCase()}_${AI_ASSIST_RESOLUTION}.png`;
}

export function getAiAssistPreviewFileName(
  modelName: string,
  view: AiAssistViewName
): string {
  return `${sanitizeAiAssistModelName(modelName)}_${view.toLowerCase()}_preview.png`;
}

/**
 * Unions triangle IDs across all captured ID buffers, counting triangles with >= minPixelsPerTriangle visible pixels,
 * plus covered silhouette pixels over total silhouette pixels.
 */
export function computeAiAssistCoverage(
  capturedViews: Iterable<Pick<AiAssistCapturedView, 'idBuffer'>>,
  totalTriangles: number,
  minPixelsPerTriangle: number = 1
): AiAssistCoverageResult {
  if (totalTriangles <= 0) {
    return {
      visibleTriangles: 0,
      totalTriangles: 0,
      percent: 0,
      coveredSilhouettePixels: 0,
      totalSilhouettePixels: 0,
      silhouettePercent: 0,
      isLowCoverage: true,
    };
  }

  const triPixelCounts = new Uint32Array(totalTriangles);
  let totalSilhouettePixels = 0;

  for (const view of capturedViews) {
    const buf = view.idBuffer;
    for (let i = 0; i < buf.length; i++) {
      const id = buf[i];
      if (id > 0) {
        totalSilhouettePixels++;
        if (id <= totalTriangles) {
          triPixelCounts[id - 1]++;
        }
      }
    }
  }

  let visibleTriangles = 0;
  let coveredSilhouettePixels = 0;
  for (let t = 0; t < totalTriangles; t++) {
    const px = triPixelCounts[t];
    if (px >= minPixelsPerTriangle) {
      visibleTriangles++;
      coveredSilhouettePixels += px;
    }
  }

  const percent = (visibleTriangles / totalTriangles) * 100;
  const silhouettePercent =
    totalSilhouettePixels > 0
      ? (coveredSilhouettePixels / totalSilhouettePixels) * 100
      : 0;

  return {
    visibleTriangles,
    totalTriangles,
    percent,
    coveredSilhouettePixels,
    totalSilhouettePixels,
    silhouettePercent,
    isLowCoverage: percent < 80,
  };
}

export interface AiAssistBoundsInfo {
  center: [number, number, number];
  size: [number, number, number];
  maxSpan: number;
  halfExtent: number;
  distance: number;
}

/**
 * Computes unified bounding-box framing parameters with 8% padding shared identically across all views.
 */
export function computeAiAssistFramingBounds(
  mesh: EditableMeshData,
  hiddenMask?: Uint8Array | null
): AiAssistBoundsInfo {
  const pos = mesh.positions;
  const triCount = getTriangleCount(mesh);
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let t = 0; t < triCount; t++) {
    if (hiddenMask && hiddenMask[t] === 1) continue;
    const o = t * 9;
    for (let v = 0; v < 9; v += 3) {
      const x = pos[o + v];
      const y = pos[o + v + 1];
      const z = pos[o + v + 2];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
  }

  if (!Number.isFinite(minX)) {
    return {
      center: [0, 0, 0],
      size: [10, 10, 10],
      maxSpan: 10,
      halfExtent: 5.4,
      distance: 50,
    };
  }

  const dx = Math.max(0.001, maxX - minX);
  const dy = Math.max(0.001, maxY - minY);
  const dz = Math.max(0.001, maxZ - minZ);
  const maxSpan = Math.max(dx, dy, dz, 1);
  // Fit bounding box with 8% padding, identical distance & framing for every view
  const halfExtent = maxSpan * 0.5 * 1.08;
  const distance = Math.max(maxSpan * 2.5, 50);

  return {
    center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5],
    size: [dx, dy, dz],
    maxSpan,
    halfExtent,
    distance,
  };
}

/**
 * Creates the orthographic Z-up view camera matching Left, Right, Front, Back, or Top framing.
 */
export function computeAiAssistViewCamera(
  mesh: EditableMeshData,
  view: AiAssistViewName,
  hiddenMask?: Uint8Array | null
): THREE.OrthographicCamera {
  const { center, maxSpan, halfExtent, distance } = computeAiAssistFramingBounds(
    mesh,
    hiddenMask
  );
  const [cx, cy, cz] = center;
  const near = Math.max(0.1, distance - maxSpan * 2);
  const far = distance + maxSpan * 2;
  const cam = new THREE.OrthographicCamera(
    -halfExtent,
    halfExtent,
    halfExtent,
    -halfExtent,
    near,
    far
  );

  switch (view) {
    case 'Left':
      cam.up.set(0, 0, 1);
      cam.position.set(cx - distance, cy, cz);
      break;
    case 'Right':
      cam.up.set(0, 0, 1);
      cam.position.set(cx + distance, cy, cz);
      break;
    case 'Front':
      cam.up.set(0, 0, 1);
      cam.position.set(cx, cy - distance, cz);
      break;
    case 'Back':
      cam.up.set(0, 0, 1);
      cam.position.set(cx, cy + distance, cz);
      break;
    case 'Top':
      cam.up.set(0, 1, 0);
      cam.position.set(cx, cy, cz + distance);
      break;
  }

  cam.lookAt(cx, cy, cz);
  cam.updateMatrixWorld(true);
  cam.updateProjectionMatrix();
  return cam;
}

const idVertexShader = /* glsl */ `
  attribute vec3 aTriIdRgb;
  attribute float aModelDim;
  varying vec3 vTriIdRgb;
  varying float vModelDim;

  void main() {
    vTriIdRgb = aTriIdRgb;
    vModelDim = aModelDim;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const idFragmentShader = /* glsl */ `
  varying vec3 vTriIdRgb;
  varying float vModelDim;

  void main() {
    if (vModelDim > 1.5) discard;
    gl_FragColor = vec4(vTriIdRgb, 1.0);
  }
`;

const depthVertexShader = /* glsl */ `
  attribute float aModelDim;
  varying float vModelDim;

  void main() {
    vModelDim = aModelDim;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const depthFragmentShader = /* glsl */ `
  varying float vModelDim;

  void main() {
    if (vModelDim > 1.5) discard;
    float d = clamp(gl_FragCoord.z, 0.0, 0.99999994);
    float v = d * 16777216.0;
    float r = floor(v / 65536.0);
    float rem = v - r * 65536.0;
    float g = floor(rem / 256.0);
    float b = floor(rem - g * 256.0);
    gl_FragColor = vec4(r / 255.0, g / 255.0, b / 255.0, 1.0);
  }
`;

function canvasToPngBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) {
        resolve(blob);
      } else {
        reject(new Error('Failed to encode 1024x1024 PNG render.'));
      }
    }, 'image/png');
  });
}

/**
 * Renders clean offscreen 1024x1024 framebuffers (Color PNG, 32-bit Triangle ID buffer,
 * and 24-bit normalized Depth buffer) for each requested view without touching the live canvas or DOM.
 */
export function createAiAssistIdRenderTarget(
  size: number = AI_ASSIST_RESOLUTION
): THREE.WebGLRenderTarget {
  return new THREE.WebGLRenderTarget(size, size, {
    type: THREE.UnsignedByteType,
    colorSpace: THREE.NoColorSpace,
    depthBuffer: true,
    stencilBuffer: false,
    samples: 0,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
  });
}

export function clearAiAssistIdRenderTarget(
  renderer: THREE.WebGLRenderer,
  target: THREE.WebGLRenderTarget
): void {
  const prevTarget = renderer.getRenderTarget();
  const prevClearColor = new THREE.Color();
  renderer.getClearColor(prevClearColor);
  const prevClearAlpha = renderer.getClearAlpha();
  renderer.setRenderTarget(target);
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, true, true);
  renderer.setRenderTarget(prevTarget);
  renderer.setClearColor(prevClearColor, prevClearAlpha);
}

export async function captureAiAssistViewsOffscreen(
  renderer: THREE.WebGLRenderer,
  mesh: EditableMeshData,
  toolheads: ToolheadSlot[],
  views: readonly AiAssistViewName[],
  modelName: string,
  hiddenMask?: Uint8Array | null,
  sharedIdRT?: THREE.WebGLRenderTarget | null
): Promise<Partial<Record<AiAssistViewName, AiAssistCapturedView>>> {
  const size = AI_ASSIST_RESOLUTION;
  const triCount = getTriangleCount(mesh);
  if (triCount === 0 || views.length === 0) {
    return {};
  }

  const geo = buildViewportGeometry(mesh);
  const idRgbAttr = new Float32Array(triCount * 9);
  const dimAttr = geo.getAttribute('aModelDim') as THREE.BufferAttribute;
  const dimArr = dimAttr.array as Float32Array;

  for (let t = 0; t < triCount; t++) {
    if (hiddenMask && hiddenMask[t] === 1) {
      dimArr[t * 3] = 2.0;
      dimArr[t * 3 + 1] = 2.0;
      dimArr[t * 3 + 2] = 2.0;
      continue;
    }
    const id = t + 1;
    const r = (id & 255) / 255;
    const g = ((id >> 8) & 255) / 255;
    const b = ((id >> 16) & 255) / 255;
    const o = t * 9;
    idRgbAttr[o] = r;
    idRgbAttr[o + 1] = g;
    idRgbAttr[o + 2] = b;
    idRgbAttr[o + 3] = r;
    idRgbAttr[o + 4] = g;
    idRgbAttr[o + 5] = b;
    idRgbAttr[o + 6] = r;
    idRgbAttr[o + 7] = g;
    idRgbAttr[o + 8] = b;
  }
  dimAttr.needsUpdate = true;
  geo.setAttribute('aTriIdRgb', new THREE.BufferAttribute(idRgbAttr, 3));

  const colorMat = createMultiMaterialShader(toolheads);
  colorMat.uniforms.uShowOverhang.value = 0;
  colorMat.uniforms.uShowZContours.value = 0;
  colorMat.uniforms.uBrushActive.value = 0;
  colorMat.uniforms.uUseCustomTriColor.value = 0;
  // Always capture in clean neutral clay/white so dark T0-T3 filament colours never crush shading detail
  colorMat.uniforms.uForceRaw.value = 1;
  // Disable all non-(N·L) shader terms during capture so delighting matches mathematically
  colorMat.uniforms.uSpecularStrength.value = 0;
  colorMat.uniforms.uAoStrength.value = 0;

  const idMat = new THREE.ShaderMaterial({
    vertexShader: idVertexShader,
    fragmentShader: idFragmentShader,
    side: THREE.DoubleSide,
    blending: THREE.NoBlending,
    depthTest: true,
    depthWrite: true,
  });

  const depthMat = new THREE.ShaderMaterial({
    vertexShader: depthVertexShader,
    fragmentShader: depthFragmentShader,
    side: THREE.DoubleSide,
    blending: THREE.NoBlending,
    depthTest: true,
    depthWrite: true,
  });

  const colorMesh = new THREE.Mesh(geo, colorMat);
  colorMesh.frustumCulled = false;
  const colorScene = new THREE.Scene();
  colorScene.background = new THREE.Color('#F0F0F0');
  colorScene.add(colorMesh);

  const idMesh = new THREE.Mesh(geo, idMat);
  idMesh.frustumCulled = false;
  const idScene = new THREE.Scene();
  idScene.add(idMesh);

  const depthMesh = new THREE.Mesh(geo, depthMat);
  depthMesh.frustumCulled = false;
  const depthScene = new THREE.Scene();
  depthScene.add(depthMesh);

  const colorRT = new THREE.WebGLRenderTarget(size, size, {
    type: THREE.UnsignedByteType,
    colorSpace: THREE.SRGBColorSpace,
    depthBuffer: true,
    stencilBuffer: false,
    samples: 0,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
  });

  const ownsIdRT = !sharedIdRT;
  const idRT = sharedIdRT ?? createAiAssistIdRenderTarget(size);

  const depthRT = new THREE.WebGLRenderTarget(size, size, {
    type: THREE.UnsignedByteType,
    colorSpace: THREE.NoColorSpace,
    depthBuffer: true,
    stencilBuffer: false,
    samples: 0,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
  });

  const rawColor = new Uint8Array(size * size * 4);
  const rawId = new Uint8Array(size * size * 4);
  const rawDepth = new Uint8Array(size * size * 4);

  const pngCanvas = document.createElement('canvas');
  pngCanvas.width = size;
  pngCanvas.height = size;
  const pngCtx = pngCanvas.getContext('2d');
  if (!pngCtx) {
    throw new Error('Could not acquire 2D canvas context for PNG encoding.');
  }
  const imgData = pngCtx.createImageData(size, size);

  const prevTarget = renderer.getRenderTarget();
  const prevClearColor = new THREE.Color();
  renderer.getClearColor(prevClearColor);
  const prevClearAlpha = renderer.getClearAlpha();
  const prevAutoClear = renderer.autoClear;
  const prevShadowMapEnabled = renderer.shadowMap.enabled;
  renderer.shadowMap.enabled = false;

  const out: Partial<Record<AiAssistViewName, AiAssistCapturedView>> = {};

  try {
    const orderedViews = AI_ASSIST_VIEWS.filter((v) => views.includes(v));
    for (const viewName of orderedViews) {
      const cam = computeAiAssistViewCamera(mesh, viewName, hiddenMask);

      // 1) Color Render Pass (#F0F0F0 flat background, existing shader lighting)
      renderer.autoClear = true;
      renderer.setRenderTarget(colorRT);
      renderer.clear(true, true, false);
      renderer.render(colorScene, cam);
      renderer.readRenderTargetPixels(colorRT, 0, 0, size, size, rawColor);

      // 2) Triangle ID Buffer Pass (exact 1:1 rasterized pixel -> 1-based Uint32 triangle ID)
      renderer.setRenderTarget(idRT);
      renderer.setClearColor(0x000000, 0);
      renderer.clear(true, true, false);
      renderer.render(idScene, cam);
      renderer.readRenderTargetPixels(idRT, 0, 0, size, size, rawId);

      // 3) Depth Buffer Pass (24-bit packed gl_FragCoord.z -> Float32 normalized [0..1])
      renderer.setRenderTarget(depthRT);
      renderer.setClearColor(0xffffff, 0);
      renderer.clear(true, true, false);
      renderer.render(depthScene, cam);
      renderer.readRenderTargetPixels(depthRT, 0, 0, size, size, rawDepth);

      // Flip Y once from WebGL bottom-up coordinates to top-down pixel order (0,0 top-left)
      const idBuffer = new Uint32Array(size * size);
      const depthBuffer = new Float32Array(size * size);
      const dstImg = imgData.data;

      for (let y = 0; y < size; y++) {
        const srcRowOffset = (size - 1 - y) * size * 4;
        const dstPixelOffset = y * size;
        const dstRgbaOffset = dstPixelOffset * 4;

        for (let x = 0; x < size; x++) {
          const s = srcRowOffset + x * 4;
          const d = dstRgbaOffset + x * 4;

          dstImg[d] = rawColor[s];
          dstImg[d + 1] = rawColor[s + 1];
          dstImg[d + 2] = rawColor[s + 2];
          dstImg[d + 3] = 255;

          const p = dstPixelOffset + x;
          idBuffer[p] =
            rawId[s + 3] === 0
              ? 0
              : ((rawId[s] | (rawId[s + 1] << 8) | (rawId[s + 2] << 16)) >>> 0);

          depthBuffer[p] =
            rawDepth[s + 3] === 0
              ? 1.0
              : (rawDepth[s] * 65536 + rawDepth[s + 1] * 256 + rawDepth[s + 2]) / 16777216;
        }
      }

      pngCtx.putImageData(imgData, 0, 0);
      const pngBlob = await canvasToPngBlob(pngCanvas);
      const previewUrl = URL.createObjectURL(pngBlob);

      const viewProj = new THREE.Matrix4().multiplyMatrices(
        cam.projectionMatrix,
        cam.matrixWorldInverse
      );

      out[viewName] = {
        view: viewName,
        fileName: getAiAssistFileName(modelName, viewName),
        pngBlob,
        previewUrl,
        idBuffer,
        depthBuffer,
        cameraMatrix: new Float32Array(viewProj.elements),
        cameraWorldMatrix: new Float32Array(cam.matrixWorld.elements),
        projectionMatrix: new Float32Array(cam.projectionMatrix.elements),
        resolution: { width: size, height: size },
      };
    }
  } finally {
    renderer.setRenderTarget(prevTarget);
    renderer.setClearColor(prevClearColor, prevClearAlpha);
    renderer.autoClear = prevAutoClear;
    renderer.shadowMap.enabled = prevShadowMapEnabled;
    colorRT.dispose();
    if (ownsIdRT) idRT.dispose();
    depthRT.dispose();
    colorMat.dispose();
    idMat.dispose();
    depthMat.dispose();
    geo.dispose();
    pngCanvas.width = 0;
    pngCanvas.height = 0;
  }

  return out;
}
