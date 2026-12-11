import * as THREE from 'three';
import { ToolheadSlot } from '../types/studio';

const vertexShader = /* glsl */ `
  attribute float aToolhead;
  attribute float aOverhang;
  attribute float aPreview;
  attribute float aBorder;
  attribute float aModelDim;
  attribute vec3 aCustomTriColor;
  attribute float aClusterHighlight;

  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying float vToolhead;
  varying float vOverhang;
  varying float vPreview;
  varying float vBorder;
  varying float vModelDim;
  varying vec3 vCustomTriColor;
  varying float vClusterHighlight;

  void main() {
    vec4 worldPosition = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPosition.xyz;
    vNormal = normalize(mat3(modelMatrix) * normal);
    vToolhead = aToolhead;
    vOverhang = aOverhang;
    vPreview = aPreview;
    vBorder = aBorder;
    vModelDim = aModelDim;
    vCustomTriColor = aCustomTriColor;
    vClusterHighlight = aClusterHighlight;
    gl_Position = projectionMatrix * viewMatrix * worldPosition;
  }
`;

const fragmentShader = /* glsl */ `
  uniform vec3 uPalette[4];
  uniform float uShowOverhang;
  uniform float uShowZContours;
  uniform vec3 uBrushPos;
  uniform float uBrushRadius;
  uniform float uBrushActive;
  uniform vec3 uBrushColor;
  uniform float uTime;
  uniform float uUseCustomTriColor;
  uniform float uForceRaw;
  uniform float uLivePreviewSlot;
  uniform float uSpecularStrength;
  uniform float uAoStrength;

  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying float vToolhead;
  varying float vOverhang;
  varying float vPreview;
  varying float vBorder;
  varying float vModelDim;
  varying vec3 vCustomTriColor;
  varying float vClusterHighlight;

  void main() {
    if (vModelDim > 1.5) discard;

    int idx = int(clamp(floor(vToolhead + 0.5), 0.0, 3.0));
    vec3 baseColor = uPalette[0];
    if (idx == 1) baseColor = uPalette[1];
    else if (idx == 2) baseColor = uPalette[2];
    else if (idx == 3) baseColor = uPalette[3];

    if (uUseCustomTriColor > 0.5) {
      baseColor = vCustomTriColor;
    }

    if (uLivePreviewSlot >= -0.5) {
      int previewIdx = int(clamp(floor(uLivePreviewSlot + 0.5), 0.0, 3.0));
      if (idx == previewIdx) {
        if (previewIdx == 0) baseColor = uPalette[0];
        else if (previewIdx == 1) baseColor = uPalette[1];
        else if (previewIdx == 2) baseColor = uPalette[2];
        else baseColor = uPalette[3];
      }
    }

    if (uForceRaw > 0.5) {
      baseColor = vec3(0.910, 0.918, 0.941);
    }

    // Live hover preview: blend toward active toolhead color before lighting
    if (vPreview > 0.5) {
      float pulse = 0.55 + 0.18 * sin(uTime * 6.0);
      baseColor = mix(baseColor, uBrushColor, pulse);
    }

    vec3 N = normalize(vNormal);
    vec3 V = normalize(cameraPosition - vWorldPos);

    // Three-point CAD studio lighting in Z-up space
    vec3 L1 = normalize(vec3(0.55, -0.45, 0.72));
    vec3 L2 = normalize(vec3(-0.65, 0.55, 0.35));
    vec3 L3 = normalize(vec3(0.0, 0.25, -0.95));

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0);
    float diff3 = max(dot(N, L3), 0.0);

    // Subtle specular highlight for filament sheen (disabled when uSpecularStrength = 0)
    vec3 H1 = normalize(L1 + V);
    float spec = pow(max(dot(N, H1), 0.0), 36.0) * 0.16 * uSpecularStrength;

    // Hemisphere ambient (cool sky from +Z, warm bed bounce from -Z)
    float hemi = 0.5 + 0.5 * N.z;
    vec3 ambient = mix(vec3(0.18, 0.20, 0.24), vec3(0.36, 0.39, 0.44), hemi);
    float aoTerm = mix(1.0, 1.0, uAoStrength);

    vec3 lit = baseColor * aoTerm * (ambient + diff1 * 0.62 + diff2 * 0.22 + diff3 * 0.10) + vec3(spec);

    // Crisp rim/selection sheen on hovered paintable faces
    if (vPreview > 0.5) {
      float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.0);
      lit = mix(lit, mix(uBrushColor, vec3(0.2, 0.95, 1.0), 0.45), 0.22 + fresnel * 0.35);
    }

    // User-drawn part boundary borders (high-contrast glowing neon mint seam line)
    if (vBorder > 0.5) {
      vec3 borderCol = vec3(0.06, 0.96, 0.74);
      float pulse = 0.80 + 0.14 * sin(uTime * 4.5);
      lit = mix(lit, borderCol, pulse);
    }

    // Overhang (>45 deg) caution stripes overlay
    if (uShowOverhang > 0.5 && vOverhang > 0.01) {
      float stripe = step(0.5, fract((vWorldPos.x + vWorldPos.y + vWorldPos.z) * 0.35));
      vec3 warnColor = mix(vec3(0.98, 0.18, 0.32), vec3(1.0, 0.55, 0.12), stripe);
      lit = mix(lit, warnColor, 0.58 * clamp(vOverhang * 1.4, 0.35, 0.92));
    }

    // Optional Z-layer contour lines (1mm cadence)
    if (uShowZContours > 0.5) {
      float zBand = abs(fract(vWorldPos.z * 0.5) - 0.5);
      float line = 1.0 - smoothstep(0.0, 0.06, zBand);
      lit = mix(lit, lit * 0.65, line * 0.45);
    }

    // Real-time projected brush ring
    if (uBrushActive > 0.5 && uBrushRadius > 0.0) {
      float d = distance(vWorldPos, uBrushPos);
      float ringWidth = min(max(0.05, uBrushRadius * 0.14), max(0.35, uBrushRadius * 0.08));
      if (d <= uBrushRadius) {
        float ring = smoothstep(uBrushRadius - ringWidth * 1.6, uBrushRadius - ringWidth * 0.4, d) *
                     (1.0 - smoothstep(uBrushRadius - ringWidth * 0.2, uBrushRadius + ringWidth * 0.4, d));
        lit = mix(lit, vec3(0.15, 0.95, 1.0), ring * 0.85);
      }
    }

    // Visually mute non-selected models on the plate so the active model stands out
    if (vModelDim > 0.5) {
      float lum = dot(lit, vec3(0.299, 0.587, 0.114));
      vec3 muted = mix(vec3(lum), lit, 0.25);
      lit = mix(muted, vec3(0.11, 0.14, 0.2), 0.52);
    }

    // Highlight selected AI Assist cluster triangles in bright high-contrast accent
    if (vClusterHighlight > 0.5) {
      float hlPulse = 0.72 + 0.14 * sin(uTime * 5.0);
      lit = mix(lit, vec3(1.0, 0.92, 0.08), hlPulse);
    }

    gl_FragColor = vec4(lit, 1.0);
    #include <colorspace_fragment>
  }
`;

export function createMultiMaterialShader(toolheads: ToolheadSlot[]): THREE.ShaderMaterial {
  const palette = toolheads.map((t) => new THREE.Color(t.color));
  while (palette.length < 4) palette.push(new THREE.Color('#cbd5e1'));

  return new THREE.ShaderMaterial({
    vertexShader,
    fragmentShader,
    side: THREE.DoubleSide,
    uniforms: {
      uPalette: { value: palette },
      uShowOverhang: { value: 0 },
      uShowZContours: { value: 0 },
      uBrushPos: { value: new THREE.Vector3() },
      uBrushRadius: { value: 8 },
      uBrushActive: { value: 0 },
      uBrushColor: { value: new THREE.Color(toolheads[0]?.color ?? '#06B6D4') },
      uTime: { value: 0 },
      uUseCustomTriColor: { value: 0 },
      uForceRaw: { value: 0 },
      uLivePreviewSlot: { value: -1 },
      uSpecularStrength: { value: 1 },
      uAoStrength: { value: 1 },
    },
  });
}

function clamp01(v: number): number {
  return Number.isFinite(v) ? (v < 0 ? 0 : v > 1 ? 1 : v) : 1;
}

export function safeSetHexToThreeColor(target: THREE.Color, rawHex: string | undefined): void {
  const clean = typeof rawHex === 'string' ? rawHex.trim().replace(/^#/, '') : '';
  let r = 255;
  let g = 255;
  let b = 255;
  if (/^[0-9a-fA-F]{6,8}$/.test(clean)) {
    r = parseInt(clean.slice(0, 2), 16);
    g = parseInt(clean.slice(2, 4), 16);
    b = parseInt(clean.slice(4, 6), 16);
  } else if (/^[0-9a-fA-F]{3}$/.test(clean)) {
    r = parseInt(clean[0] + clean[0], 16);
    g = parseInt(clean[1] + clean[1], 16);
    b = parseInt(clean[2] + clean[2], 16);
  }
  target.setRGB(
    clamp01(r / 255),
    clamp01(g / 255),
    clamp01(b / 255),
    THREE.SRGBColorSpace
  );
  target.r = clamp01(target.r);
  target.g = clamp01(target.g);
  target.b = clamp01(target.b);
}

export function updateShaderPalette(
  mat: THREE.ShaderMaterial,
  toolheads: ToolheadSlot[]
): void {
  const arr = mat.uniforms.uPalette.value as THREE.Color[];
  for (let i = 0; i < 4; i++) {
    safeSetHexToThreeColor(arr[i], toolheads[i]?.color ?? '#ffffff');
  }
}

export function setShaderLivePreviewColor(
  mat: THREE.ShaderMaterial,
  slotIndex: number | null,
  rawHex?: string
): void {
  if (slotIndex === null || slotIndex < 0 || slotIndex > 3 || !rawHex) {
    if (mat.uniforms.uLivePreviewSlot) {
      mat.uniforms.uLivePreviewSlot.value = -1;
    }
    return;
  }
  const arr = mat.uniforms.uPalette.value as THREE.Color[];
  if (arr[slotIndex]) {
    safeSetHexToThreeColor(arr[slotIndex], rawHex);
  }
  if (mat.uniforms.uLivePreviewSlot) {
    mat.uniforms.uLivePreviewSlot.value = slotIndex;
  }
}
