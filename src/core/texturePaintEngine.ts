import {
  analyzeTopology,
  computePerTriangleNormals,
  ensureModelSlotArrays,
  MeshTopology,
} from './meshUtils';
import {
  CustomTextureTile,
  EditableMeshData,
  TexturePatternDef,
  TextureProjectionMode,
  ToolheadId,
} from '../types/studio';

export const TEXTURE_LIBRARY: TexturePatternDef[] = [
  {
    id: 'croc-scutes',
    name: 'Crocodile Scutes',
    defaultScaleMm: 20,
    colorLevels: 4,
    description: 'Armored alligator skin plates with deep mortar seams',
  },
  {
    id: 'python-scales',
    name: 'Python Scales',
    defaultScaleMm: 14,
    colorLevels: 4,
    description: 'Overlapping diamond snake scales with banded highlights',
  },
  {
    id: 'iguana-pebbles',
    name: 'Iguana Pebbles',
    defaultScaleMm: 16,
    colorLevels: 4,
    description: 'Organic beaded lizard scales of varied cellular sizes',
  },
  {
    id: 'turtle-shell',
    name: 'Tortoise Shell',
    defaultScaleMm: 26,
    colorLevels: 4,
    description: 'Hexagonal scute plates with concentric growth rings',
  },
  {
    id: 'leopard-rosettes',
    name: 'Leopard Rosettes',
    defaultScaleMm: 26,
    colorLevels: 3,
    description: 'Iconic spotted rosettes with dark outer rings',
  },
  {
    id: 'tiger-stripes',
    name: 'Tiger Stripes',
    defaultScaleMm: 24,
    colorLevels: 3,
    description: 'Flowing organic predator stripes across the body',
  },
  {
    id: 'zebra-stripes',
    name: 'Zebra Stripes',
    defaultScaleMm: 20,
    colorLevels: 2,
    description: 'High-contrast undulating zebra bands',
  },
  {
    id: 'giraffe-patches',
    name: 'Giraffe Net',
    defaultScaleMm: 28,
    colorLevels: 3,
    description: 'Polygonal giraffe patches separated by crisp veins',
  },
  {
    id: 'dalmatian-spots',
    name: 'Dalmatian / Cow',
    defaultScaleMm: 26,
    colorLevels: 2,
    description: 'Smooth organic bi-color spots & patches',
  },
  {
    id: 'honeycomb',
    name: 'Honeycomb',
    defaultScaleMm: 14,
    colorLevels: 3,
    description: 'Crisp hexagonal bee comb cells',
  },
  {
    id: 'carbon-twill',
    name: 'Carbon 2×2 Twill',
    defaultScaleMm: 10,
    colorLevels: 4,
    description: 'Diagonal woven carbon-fiber twill weave',
  },
  {
    id: 'houndstooth',
    name: 'Houndstooth',
    defaultScaleMm: 14,
    colorLevels: 2,
    description: 'Classic woven 2-tone houndstooth fashion check',
  },
  {
    id: 'herringbone',
    name: 'Herringbone',
    defaultScaleMm: 14,
    colorLevels: 3,
    description: 'Chevron zigzag woven wool textile',
  },
  {
    id: 'knit-sweater',
    name: 'Knit Stitch',
    defaultScaleMm: 12,
    colorLevels: 3,
    description: 'Interlocking V-shaped knitted yarn ribs',
  },
  {
    id: 'tartan-plaid',
    name: 'Tartan Plaid',
    defaultScaleMm: 24,
    colorLevels: 4,
    description: 'Layered orthogonal multi-color tartan fabric bands',
  },
  {
    id: 'burlap-canvas',
    name: 'Woven Linen',
    defaultScaleMm: 10,
    colorLevels: 3,
    description: 'Crisp over-under basketweave textile grid',
  },
  {
    id: 'wood-grain',
    name: 'Wood Grain',
    defaultScaleMm: 28,
    colorLevels: 4,
    description: 'Concentric organic timber rings and grain fibers',
  },
  {
    id: 'marble-veins',
    name: 'Veined Marble',
    defaultScaleMm: 32,
    colorLevels: 4,
    description: 'Turbulent mineral veins through polished stone',
  },
  {
    id: 'woodland-camo',
    name: 'Woodland Camo',
    defaultScaleMm: 34,
    colorLevels: 4,
    description: '4-tone tactical camouflage blotch layers',
  },
  {
    id: 'cracked-stone',
    name: 'Cracked Mosaic',
    defaultScaleMm: 22,
    colorLevels: 4,
    description: 'Angular shattered stone tiles & crack fissures',
  },
  {
    id: 'circuit-hex',
    name: 'Sci-Fi Hex Armor',
    defaultScaleMm: 16,
    colorLevels: 3,
    description: 'Bevelled futuristic armor hex plates',
  },
  {
    id: 'random-organic',
    name: 'Random Mix',
    defaultScaleMm: 20,
    colorLevels: 4,
    description: 'Generative multi-octave random pattern from active seed',
  },
];

const TILE_SIZE = 128;
const tileCache = new Map<string, Uint8Array>();

function modInt(n: number, m: number): number {
  return ((n % m) + m) % m;
}

function wrap01(v: number): number {
  const r = v - Math.floor(v);
  return r < 0 ? r + 1 : r;
}

function hash2(ix: number, iy: number, seed: number): number {
  let h = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967295;
}

function valueNoisePeriodic(u: number, v: number, period: number, seed: number): number {
  const x = wrap01(u) * period;
  const y = wrap01(v) * period;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);

  const ix0 = modInt(x0, period);
  const iy0 = modInt(y0, period);
  const ix1 = modInt(x0 + 1, period);
  const iy1 = modInt(y0 + 1, period);

  const n00 = hash2(ix0, iy0, seed);
  const n10 = hash2(ix1, iy0, seed);
  const n01 = hash2(ix0, iy1, seed);
  const n11 = hash2(ix1, iy1, seed);

  const nx0 = n00 + sx * (n10 - n00);
  const nx1 = n01 + sx * (n11 - n01);
  return nx0 + sy * (nx1 - nx0);
}

function fbmPeriodic(u: number, v: number, basePeriod: number, octaves: number, seed: number): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let freq = basePeriod;
  for (let o = 0; o < octaves; o++) {
    sum += amp * valueNoisePeriodic(u, v, freq, seed + o * 101);
    norm += amp;
    amp *= 0.5;
    freq *= 2;
  }
  return sum / Math.max(1e-6, norm);
}

function voronoiPeriodic(
  u: number,
  v: number,
  cells: number,
  jitter: number,
  seed: number
): { d1: number; d2: number; cellRand: number } {
  const px = wrap01(u) * cells;
  const py = wrap01(v) * cells;
  const cx = Math.floor(px);
  const cy = Math.floor(py);

  let d1 = 99;
  let d2 = 99;
  let bestRand = 0;

  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const gx = cx + dx;
      const gy = cy + dy;
      const wx = modInt(gx, cells);
      const wy = modInt(gy, cells);
      const ox = 0.5 + (hash2(wx, wy, seed) - 0.5) * jitter;
      const oy = 0.5 + (hash2(wx, wy, seed + 7919) - 0.5) * jitter;
      const rx = gx + ox - px;
      const ry = gy + oy - py;
      const d = Math.hypot(rx, ry);
      if (d < d1) {
        d2 = d1;
        d1 = d;
        bestRand = hash2(wx, wy, seed + 313);
      } else if (d < d2) {
        d2 = d;
      }
    }
  }
  return { d1, d2, cellRand: bestRand };
}

function hexDistancePeriodic(u: number, v: number, cols: number): { edgeDist: number; centerDist: number } {
  // Periodic rectangular tiling of staggered hexagons (2 cols x 2 rows per unit)
  const aspect = 1.7320508; // sqrt(3)
  const sx = wrap01(u) * cols;
  const sy = wrap01(v) * cols * (1 / aspect) * 2;
  let best1 = 99;
  let best2 = 99;
  const cx = Math.floor(sx);
  const cy = Math.floor(sy);
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const gx = cx + dx;
      const gy = cy + dy;
      const shift = (modInt(gy, 2) === 1) ? 0.5 : 0;
      const px = gx + shift + 0.25;
      const py = (gy + 0.5) * (aspect * 0.5);
      const d = Math.hypot(px - sx, py - (sy * aspect * 0.5));
      if (d < best1) {
        best2 = best1;
        best1 = d;
      } else if (d < best2) {
        best2 = d;
      }
    }
  }
  return { edgeDist: best2 - best1, centerDist: best1 };
}

/**
 * Evaluates a seamless tileable pattern at (u, v) in [0, 1)^2 and returns a quantized tone 0..3.
 */
export function evaluatePatternTone(
  patternId: string,
  u: number,
  v: number,
  seed: number = 1337
): 0 | 1 | 2 | 3 {
  const wu = wrap01(u);
  const wv = wrap01(v);

  switch (patternId) {
    case 'croc-scutes': {
      const warpU = wu + (fbmPeriodic(wu, wv, 4, 2, seed) - 0.5) * 0.06;
      const warpV = wv + (fbmPeriodic(wv, wu, 4, 2, seed + 53) - 0.5) * 0.06;
      const { d2, d1, cellRand } = voronoiPeriodic(warpU, warpV * 1.35, 5, 0.55, seed);
      const edge = d2 - d1;
      if (edge < 0.09) return 0;
      if (edge < 0.17) return 1;
      return cellRand > 0.62 && d1 < 0.28 ? 3 : 2;
    }

    case 'python-scales': {
      const cols = 6;
      const rows = 8;
      const rowF = wv * rows;
      const row = Math.floor(rowF);
      const rowFrac = rowF - row;
      const colF = wu * cols + (row % 2) * 0.5;
      const fx = wrap01(colF) - 0.5;
      const fy = rowFrac - 0.45;
      const diamond = Math.abs(fx) * 1.15 + Math.abs(fy) * 0.85;
      const cellId = hash2(modInt(Math.floor(colF), cols), modInt(row, rows), seed);
      if (diamond > 0.48) return 0;
      if (diamond > 0.36) return 1;
      return cellId > 0.55 ? 3 : 2;
    }

    case 'iguana-pebbles': {
      const { d1, d2, cellRand } = voronoiPeriodic(wu, wv, 7, 0.85, seed);
      const gap = d2 - d1;
      if (gap < 0.07) return 0;
      if (d1 < 0.22) return cellRand > 0.5 ? 3 : 2;
      return 1;
    }

    case 'turtle-shell': {
      const warpU = wu + (fbmPeriodic(wu, wv, 3, 2, seed) - 0.5) * 0.04;
      const warpV = wv + (fbmPeriodic(wv, wu, 3, 2, seed + 91) - 0.5) * 0.04;
      const { edgeDist, centerDist } = hexDistancePeriodic(warpU, warpV, 3);
      if (edgeDist < 0.09) return 0;
      const ring = Math.abs(Math.sin(centerDist * 28));
      if (centerDist < 0.18) return 3;
      return ring > 0.72 ? 1 : 2;
    }

    case 'leopard-rosettes': {
      const warpU = wu + (fbmPeriodic(wu, wv, 4, 2, seed) - 0.5) * 0.08;
      const warpV = wv + (fbmPeriodic(wv, wu, 4, 2, seed + 17) - 0.5) * 0.08;
      const { d1, cellRand } = voronoiPeriodic(warpU, warpV, 4, 0.8, seed);
      const r = d1 + (fbmPeriodic(wu, wv, 8, 2, seed + 41) - 0.5) * 0.09;
      if (r < 0.17) return 1; // tawny inner core
      if (r < 0.30 && cellRand > 0.12) return 3; // dark rosette ring
      return 0; // fur base
    }

    case 'tiger-stripes': {
      const warp = fbmPeriodic(wu, wv, 3, 3, seed) * 0.28;
      const band = Math.sin((wu + warp) * Math.PI * 8);
      const taper = valueNoisePeriodic(wu, wv * 2, 4, seed + 33);
      const vShift = band + (taper - 0.5) * 0.7;
      if (vShift > 0.38) return 3;
      if (vShift > 0.15) return 2;
      return 0;
    }

    case 'zebra-stripes': {
      const warp = (fbmPeriodic(wu, wv, 3, 2, seed) - 0.5) * 0.35;
      const stripe = Math.sin((wu + warp) * Math.PI * 8);
      return stripe > 0.05 ? 3 : 0;
    }

    case 'giraffe-patches': {
      const warpU = wu + (fbmPeriodic(wu, wv, 4, 2, seed) - 0.5) * 0.07;
      const warpV = wv + (fbmPeriodic(wv, wu, 4, 2, seed + 29) - 0.5) * 0.07;
      const { d1, d2, cellRand } = voronoiPeriodic(warpU, warpV, 4, 0.75, seed);
      if (d2 - d1 < 0.11) return 0; // light cream network lines
      return cellRand > 0.45 ? 3 : 2;
    }

    case 'dalmatian-spots': {
      const n = fbmPeriodic(wu, wv, 4, 3, seed);
      const spots = voronoiPeriodic(wu, wv, 3, 0.85, seed + 19).d1;
      const val = n * 0.55 + (1 - Math.min(1, spots * 1.9)) * 0.55;
      return val > 0.62 ? 3 : 0;
    }

    case 'honeycomb': {
      const { edgeDist, centerDist } = hexDistancePeriodic(wu, wv, 4);
      if (edgeDist < 0.11) return 3;
      return centerDist < 0.24 ? 1 : 2;
    }

    case 'carbon-twill': {
      const gx = Math.floor(wu * 16);
      const gy = Math.floor(wv * 16);
      const twill = modInt(gx + gy, 4);
      if (twill === 0) return 3;
      if (twill === 1) return 2;
      if (twill === 2) return 1;
      return 0;
    }

    case 'houndstooth': {
      const px = modInt(Math.floor(wu * 16), 8);
      const py = modInt(Math.floor(wv * 16), 8);
      const pattern = [
        [1, 1, 1, 1, 0, 0, 1, 0],
        [1, 1, 1, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 1, 1, 1],
      ];
      return pattern[py][px] === 1 ? 3 : 0;
    }

    case 'herringbone': {
      const col = Math.floor(wu * 8);
      const shift = col % 2 === 0 ? wu * 16 + wv * 16 : -wu * 16 + wv * 16;
      const rib = modInt(Math.floor(shift), 4);
      if (rib === 0) return 3;
      if (rib === 1) return 2;
      return 0;
    }

    case 'knit-sweater': {
      const cx = wrap01(wu * 6);
      const cy = wrap01(wv * 8);
      const vShape = Math.abs(cy - Math.abs(cx - 0.5) * 1.4 - 0.15);
      if (vShape < 0.16) return 2;
      if (vShape < 0.28) return 1;
      return 0;
    }

    case 'tartan-plaid': {
      const bx = wrap01(wu * 2);
      const by = wrap01(wv * 2);
      const sx = bx < 0.18 || (bx > 0.45 && bx < 0.55) ? 2 : bx > 0.72 && bx < 0.84 ? 1 : 0;
      const sy = by < 0.18 || (by > 0.45 && by < 0.55) ? 2 : by > 0.72 && by < 0.84 ? 1 : 0;
      const sum = sx + sy;
      if (sum >= 4) return 3;
      if (sum >= 2) return 2;
      if (sum === 1) return 1;
      return 0;
    }

    case 'burlap-canvas': {
      const gx = Math.floor(wu * 16);
      const gy = Math.floor(wv * 16);
      const fx = wrap01(wu * 16) - 0.5;
      const fy = wrap01(wv * 16) - 0.5;
      const horizontalOnTop = (gx + gy) % 2 === 0;
      const dThread = horizontalOnTop ? Math.abs(fy) : Math.abs(fx);
      if (dThread < 0.26) return horizontalOnTop ? 2 : 1;
      return 0;
    }

    case 'wood-grain': {
      const warp = fbmPeriodic(wu, wv, 3, 3, seed) * 0.25;
      const r = Math.hypot((wu - 0.5) * 2.2, (wv - 0.5) * 0.55) + warp;
      const ring = wrap01(r * 7);
      if (ring < 0.22) return 3;
      if (ring < 0.45) return 2;
      if (ring < 0.72) return 1;
      return 0;
    }

    case 'marble-veins': {
      const turb = fbmPeriodic(wu, wv, 4, 4, seed);
      const vein = Math.abs(Math.sin((wu * 2 + wv + turb * 2.8) * Math.PI * 2));
      if (vein < 0.12) return 3;
      if (vein < 0.28) return 2;
      if (turb > 0.6) return 1;
      return 0;
    }

    case 'woodland-camo': {
      const n1 = fbmPeriodic(wu, wv, 3, 3, seed);
      const n2 = fbmPeriodic(wu + 0.31, wv + 0.67, 4, 3, seed + 89);
      if (n1 > 0.60) return 3;
      if (n2 > 0.57) return 2;
      if (n1 > 0.41) return 1;
      return 0;
    }

    case 'cracked-stone': {
      const { d2, d1, cellRand } = voronoiPeriodic(wu, wv, 5, 0.9, seed);
      if (d2 - d1 < 0.08) return 0;
      if (cellRand > 0.7) return 3;
      if (cellRand > 0.35) return 2;
      return 1;
    }

    case 'circuit-hex': {
      const { edgeDist, centerDist } = hexDistancePeriodic(wu, wv, 4);
      if (edgeDist < 0.07) return 3;
      if (centerDist > 0.24 && centerDist < 0.30) return 1;
      return 0;
    }

    case 'random-organic':
    default: {
      const f = fbmPeriodic(wu, wv, 4 + modInt(seed, 4), 4, seed);
      if (f > 0.64) return 3;
      if (f > 0.51) return 2;
      if (f > 0.38) return 1;
      return 0;
    }
  }
}

/**
 * Generates or retrieves a cached 128x128 tileable pattern lookup table of tone levels (0..3).
 */
export function getPatternTile(patternId: string, seed: number = 1337): Uint8Array {
  const key = `${patternId}|${seed}`;
  const cached = tileCache.get(key);
  if (cached) return cached;

  const tile = new Uint8Array(TILE_SIZE * TILE_SIZE);
  for (let y = 0; y < TILE_SIZE; y++) {
    const v = (y + 0.5) / TILE_SIZE;
    const rowOff = y * TILE_SIZE;
    for (let x = 0; x < TILE_SIZE; x++) {
      const u = (x + 0.5) / TILE_SIZE;
      tile[rowOff + x] = evaluatePatternTone(patternId, u, v, seed);
    }
  }
  if (tileCache.size > 64) tileCache.clear();
  tileCache.set(key, tile);
  return tile;
}

/**
 * Renders a 56x56 preview data URL colored with the active 4-toolhead filament palette.
 */
export function renderTexturePreviewDataUrl(
  patternId: string,
  paletteHex: [string, string, string, string],
  toolheadMapping: [ToolheadId, ToolheadId, ToolheadId, ToolheadId],
  seed: number = 1337
): string {
  if (typeof document === 'undefined') return '';
  const size = 56;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  const parseHex = (hex: string): [number, number, number] => {
    const clean = hex.replace('#', '');
    const num = parseInt(clean.length === 3 ? clean.replace(/(.)/g, '$1$1') : clean, 16) || 0;
    return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
  };
  const rgbPalette = toolheadMapping.map((th) => parseHex(paletteHex[th] ?? '#ffffff'));
  const tile = getPatternTile(patternId, seed);
  const img = ctx.createImageData(size, size);
  const data = img.data;

  for (let y = 0; y < size; y++) {
    const ty = Math.min(TILE_SIZE - 1, Math.floor((y / size) * TILE_SIZE));
    for (let x = 0; x < size; x++) {
      const tx = Math.min(TILE_SIZE - 1, Math.floor((x / size) * TILE_SIZE));
      const tone = tile[ty * TILE_SIZE + tx] & 3;
      const rgb = rgbPalette[tone];
      const o = (y * size + x) * 4;
      data[o] = rgb[0];
      data[o + 1] = rgb[1];
      data[o + 2] = rgb[2];
      data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL('image/png');
}

export function rgbBytesToHex(r: number, g: number, b: number): string {
  const clampByte = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
  return (
    '#' +
    clampByte(r).toString(16).padStart(2, '0') +
    clampByte(g).toString(16).padStart(2, '0') +
    clampByte(b).toString(16).padStart(2, '0')
  ).toUpperCase();
}

export function parseHexBytes(hex: string): [number, number, number] {
  const clean = hex.trim().replace('#', '');
  if (clean.length < 6) return [241, 245, 249];
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return [
    Number.isFinite(r) ? r : 241,
    Number.isFinite(g) ? g : 245,
    Number.isFinite(b) ? b : 249,
  ];
}

/**
 * Returns the sorted unique tone indices (0..3) actually emitted by a built-in pattern tile.
 */
export function getPatternUsedTones(patternId: string, seed: number = 1337): number[] {
  const tile = getPatternTile(patternId, seed);
  const present = [false, false, false, false];
  let foundCount = 0;
  for (let i = 0; i < tile.length; i++) {
    const tone = tile[i] & 3;
    if (!present[tone]) {
      present[tone] = true;
      foundCount++;
      if (foundCount === 4) break;
    }
  }
  const tones: number[] = [];
  for (let t = 0; t < 4; t++) {
    if (present[t]) tones.push(t);
  }
  return tones.length > 0 ? tones : [0];
}

/**
 * Resolves an effective 4-entry tone -> toolhead mapping for a built-in pattern when some
 * pattern colors/tones are unchecked, remapping excluded tones to the closest active tone.
 */
export function resolveEffectiveTextureToolheadMap(
  patternId: string,
  seed: number,
  baseMapping: readonly [ToolheadId, ToolheadId, ToolheadId, ToolheadId],
  enabledTones: readonly boolean[],
  paletteHex?: readonly string[]
): [ToolheadId, ToolheadId, ToolheadId, ToolheadId] {
  const usedTones = getPatternUsedTones(patternId, seed);
  const activeTones = usedTones.filter((t) => enabledTones[t] !== false);
  const fallbackPool = activeTones.length > 0 ? activeTones : usedTones;
  const resolved: [ToolheadId, ToolheadId, ToolheadId, ToolheadId] = [
    baseMapping[0],
    baseMapping[1],
    baseMapping[2],
    baseMapping[3],
  ];

  const rgbOfTone = (tone: number): [number, number, number] | null => {
    if (!paletteHex) return null;
    const th = baseMapping[tone] ?? 0;
    const hex = paletteHex[th];
    return hex ? parseHexBytes(hex) : null;
  };

  for (let t = 0; t < 4; t++) {
    if (enabledTones[t] !== false && usedTones.includes(t)) {
      resolved[t] = baseMapping[t];
      continue;
    }
    let bestTone = fallbackPool[0];
    let bestLayerDist = Infinity;
    let bestColorDist = Infinity;
    const targetRgb = rgbOfTone(t);

    for (const candidate of fallbackPool) {
      const layerDist = Math.abs(candidate - t);
      let colorDist = 0;
      if (targetRgb) {
        const candRgb = rgbOfTone(candidate);
        if (candRgb) {
          const dr = targetRgb[0] - candRgb[0];
          const dg = targetRgb[1] - candRgb[1];
          const db = targetRgb[2] - candRgb[2];
          colorDist = dr * dr + dg * dg + db * db;
        }
      }
      if (
        layerDist < bestLayerDist ||
        (layerDist === bestLayerDist && colorDist < bestColorDist)
      ) {
        bestLayerDist = layerDist;
        bestColorDist = colorDist;
        bestTone = candidate;
      }
    }
    resolved[t] = baseMapping[bestTone];
  }

  return resolved;
}

export function rgbToLab(r: number, g: number, b: number): [number, number, number] {
  const toLin = (c: number) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  const rl = toLin(r);
  const gl = toLin(g);
  const bl = toLin(b);

  const x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / 0.95047;
  const y = (rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750) / 1.0;
  const z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / 1.08883;

  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function labDistSq(
  l0: number, a0: number, b0: number,
  l1: number, a1: number, b1: number
): number {
  const dl = l0 - l1;
  const da = a0 - a1;
  const db = b0 - b1;
  return dl * dl + da * da + db * db;
}

/**
 * Matches N extracted hex colors (1..4) to the closest distinct swatches from `paletteHexes`
 * using perceptual CIE L*a*b* distance.
 */
export function rematchPaletteColors(
  extractedColors: readonly string[],
  paletteHexes?: readonly string[] | null
): string[] {
  const count = Math.max(1, Math.min(4, extractedColors.length));
  if (!paletteHexes || paletteHexes.length === 0) {
    return extractedColors.slice(0, count).map((c) => c.toUpperCase());
  }

  const palLabs = paletteHexes.map((hex) => {
    const [r, g, b] = parseHexBytes(hex);
    return { hex: hex.toUpperCase(), lab: rgbToLab(r, g, b) };
  });

  const used = new Uint8Array(palLabs.length);
  const allowReuse = palLabs.length < count;
  const matched: string[] = [];

  for (let c = 0; c < count; c++) {
    const [r, g, b] = parseHexBytes(extractedColors[c]);
    const [l, a, bl] = rgbToLab(r, g, b);
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let p = 0; p < palLabs.length; p++) {
      if (!allowReuse && used[p]) continue;
      const [pl, pa, pb] = palLabs[p].lab;
      const d = labDistSq(l, a, bl, pl, pa, pb);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = p;
      }
    }
    used[bestIdx] = 1;
    matched.push(palLabs[bestIdx].hex);
  }

  return matched;
}

export interface QuantizedImageResult {
  levels: Uint8Array;
  colorCount: 1 | 2 | 3 | 4;
  extractedColors: string[];
  matchedPaletteColors: string[];
}

/**
 * Extracts actual distinct dominant colors (1..4) from RGBA pixels via edge-plateau filtering +
 * deterministic farthest-point seeding + CIE L*a*b* k-means + adaptive perceptual merging.
 * Automatically avoids inventing fake anti-aliased edge/JPEG colors on 2-color or 3-color textures,
 * or respects an explicit `maxColors` override (`2 | 3 | 4`).
 */
export function extractQuantizedImageTexture(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  paletteHexes?: readonly string[] | null,
  maxColors: 0 | 2 | 3 | 4 = 0
): QuantizedImageResult {
  const totalPixels = Math.max(1, width * height);
  const opaqueIndices: number[] = [];
  for (let i = 0; i < totalPixels; i++) {
    if (rgba[i * 4 + 3] >= 128) opaqueIndices.push(i);
  }
  const sourceIndices =
    opaqueIndices.length > 0 ? opaqueIndices : Array.from({ length: totalPixels }, (_, i) => i);

  // Filter out high-gradient edge/anti-aliasing boundary pixels so transition blends (e.g. grey/brown
  // edges between black & orange stripes) never become spurious extra palette clusters.
  const isAuto = maxColors === 0;
  const pixelL = new Float32Array(totalPixels);
  const pixelA = new Float32Array(totalPixels);
  const pixelBl = new Float32Array(totalPixels);
  for (let i = 0; i < totalPixels; i++) {
    const p4 = i * 4;
    const [l, a, bl] = rgbToLab(rgba[p4], rgba[p4 + 1], rgba[p4 + 2]);
    pixelL[i] = l;
    pixelA[i] = a;
    pixelBl[i] = bl;
  }

  const plateauIndices: number[] = [];
  if (width >= 3 && height >= 3) {
    const gradThreshSq = 14 * 14;
    for (let k = 0; k < sourceIndices.length; k++) {
      const idx = sourceIndices[k];
      const x = idx % width;
      const y = (idx - x) / width;
      let maxGradSq = 0;
      if (x + 1 < width) {
        const nIdx = idx + 1;
        if (rgba[nIdx * 4 + 3] >= 128 || opaqueIndices.length === 0) {
          const d = labDistSq(pixelL[idx], pixelA[idx], pixelBl[idx], pixelL[nIdx], pixelA[nIdx], pixelBl[nIdx]);
          if (d > maxGradSq) maxGradSq = d;
        }
      }
      if (y + 1 < height) {
        const nIdx = idx + width;
        if (rgba[nIdx * 4 + 3] >= 128 || opaqueIndices.length === 0) {
          const d = labDistSq(pixelL[idx], pixelA[idx], pixelBl[idx], pixelL[nIdx], pixelA[nIdx], pixelBl[nIdx]);
          if (d > maxGradSq) maxGradSq = d;
        }
      }
      if (maxGradSq <= gradThreshSq) {
        plateauIndices.push(idx);
      }
    }
  }

  const clusterSource =
    plateauIndices.length >= Math.max(16, Math.floor(sourceIndices.length * 0.2))
      ? plateauIndices
      : sourceIndices;

  const maxSamples = 16384;
  const step = Math.max(1, Math.floor(clusterSource.length / maxSamples));
  const sampleCount = Math.ceil(clusterSource.length / step);
  const sampleR = new Uint8Array(sampleCount);
  const sampleG = new Uint8Array(sampleCount);
  const sampleB = new Uint8Array(sampleCount);
  const sampleL = new Float32Array(sampleCount);
  const sampleA = new Float32Array(sampleCount);
  const sampleBl = new Float32Array(sampleCount);

  let usedCount = 0;
  for (let idx = 0; idx < clusterSource.length && usedCount < sampleCount; idx += step) {
    const pIdx = clusterSource[idx];
    const p4 = pIdx * 4;
    sampleR[usedCount] = rgba[p4];
    sampleG[usedCount] = rgba[p4 + 1];
    sampleB[usedCount] = rgba[p4 + 2];
    sampleL[usedCount] = pixelL[pIdx];
    sampleA[usedCount] = pixelA[pIdx];
    sampleBl[usedCount] = pixelBl[pIdx];
    usedCount++;
  }

  // Deterministic seed 0: pixel closest to global mean Lab
  let meanL = 0, meanA = 0, meanBl = 0;
  for (let s = 0; s < usedCount; s++) {
    meanL += sampleL[s];
    meanA += sampleA[s];
    meanBl += sampleBl[s];
  }
  meanL /= Math.max(1, usedCount);
  meanA /= Math.max(1, usedCount);
  meanBl /= Math.max(1, usedCount);

  let firstSeed = 0;
  let firstBest = Infinity;
  for (let s = 0; s < usedCount; s++) {
    const d = labDistSq(sampleL[s], sampleA[s], sampleBl[s], meanL, meanA, meanBl);
    if (d < firstBest) {
      firstBest = d;
      firstSeed = s;
    }
  }

  const targetMaxK = maxColors === 0 ? 4 : maxColors;
  const centL: number[] = [sampleL[firstSeed]];
  const centA: number[] = [sampleA[firstSeed]];
  const centBl: number[] = [sampleBl[firstSeed]];
  const centR: number[] = [sampleR[firstSeed]];
  const centG: number[] = [sampleG[firstSeed]];
  const centB: number[] = [sampleB[firstSeed]];

  const minDistToSeed = new Float64Array(usedCount).fill(Infinity);
  const minSeedDistSq = isAuto ? 18 * 18 : 1.0;

  for (let k = 1; k < targetMaxK; k++) {
    let farthestIdx = 0;
    let farthestDist = -1;
    for (let s = 0; s < usedCount; s++) {
      const d = labDistSq(
        sampleL[s], sampleA[s], sampleBl[s],
        centL[k - 1], centA[k - 1], centBl[k - 1]
      );
      if (d < minDistToSeed[s]) minDistToSeed[s] = d;
      if (minDistToSeed[s] > farthestDist) {
        farthestDist = minDistToSeed[s];
        farthestIdx = s;
      }
    }
    if (farthestDist < minSeedDistSq) break;
    centL.push(sampleL[farthestIdx]);
    centA.push(sampleA[farthestIdx]);
    centBl.push(sampleBl[farthestIdx]);
    centR.push(sampleR[farthestIdx]);
    centG.push(sampleG[farthestIdx]);
    centB.push(sampleB[farthestIdx]);
  }

  let kCount = centL.length;

  const runKMeans = (iters: number): Int32Array => {
    const counts = new Int32Array(kCount);
    const sumL = new Float64Array(kCount);
    const sumA = new Float64Array(kCount);
    const sumBl = new Float64Array(kCount);
    const sumR = new Float64Array(kCount);
    const sumG = new Float64Array(kCount);
    const sumB = new Float64Array(kCount);

    for (let iter = 0; iter < iters; iter++) {
      counts.fill(0);
      sumL.fill(0); sumA.fill(0); sumBl.fill(0);
      sumR.fill(0); sumG.fill(0); sumB.fill(0);

      for (let s = 0; s < usedCount; s++) {
        const sl = sampleL[s], sa = sampleA[s], sb = sampleBl[s];
        let bestK = 0;
        let bestD = Infinity;
        for (let k = 0; k < kCount; k++) {
          const d = labDistSq(sl, sa, sb, centL[k], centA[k], centBl[k]);
          if (d < bestD) {
            bestD = d;
            bestK = k;
          }
        }
        counts[bestK]++;
        sumL[bestK] += sl; sumA[bestK] += sa; sumBl[bestK] += sb;
        sumR[bestK] += sampleR[s]; sumG[bestK] += sampleG[s]; sumB[bestK] += sampleB[s];
      }

      for (let k = 0; k < kCount; k++) {
        if (counts[k] > 0) {
          const inv = 1 / counts[k];
          centL[k] = sumL[k] * inv;
          centA[k] = sumA[k] * inv;
          centBl[k] = sumBl[k] * inv;
          centR[k] = sumR[k] * inv;
          centG[k] = sumG[k] * inv;
          centB[k] = sumB[k] * inv;
        }
      }
    }
    return counts;
  };

  let counts = runKMeans(10);

  // Adaptive color-count consolidation when Auto mode is active:
  // 1) Remove noise clusters with < 3.5% coverage
  // 2) Merge perceptually close clusters (DeltaE < 22)
  // 3) Remove minor intermediate blend clusters collinear in Lab between two larger clusters
  if (isAuto && kCount > 1) {
    const removeClusterAt = (rmIdx: number) => {
      centL.splice(rmIdx, 1);
      centA.splice(rmIdx, 1);
      centBl.splice(rmIdx, 1);
      centR.splice(rmIdx, 1);
      centG.splice(rmIdx, 1);
      centB.splice(rmIdx, 1);
      kCount = centL.length;
    };

    const mergeClusters = (keepIdx: number, dropIdx: number) => {
      const wKeep = Math.max(1, counts[keepIdx]);
      const wDrop = Math.max(0, counts[dropIdx]);
      const inv = 1 / (wKeep + wDrop);
      centL[keepIdx] = (centL[keepIdx] * wKeep + centL[dropIdx] * wDrop) * inv;
      centA[keepIdx] = (centA[keepIdx] * wKeep + centA[dropIdx] * wDrop) * inv;
      centBl[keepIdx] = (centBl[keepIdx] * wKeep + centBl[dropIdx] * wDrop) * inv;
      centR[keepIdx] = (centR[keepIdx] * wKeep + centR[dropIdx] * wDrop) * inv;
      centG[keepIdx] = (centG[keepIdx] * wKeep + centG[dropIdx] * wDrop) * inv;
      centB[keepIdx] = (centB[keepIdx] * wKeep + centB[dropIdx] * wDrop) * inv;
      removeClusterAt(dropIdx);
      counts = runKMeans(4);
    };

    // Pass 1: drop clusters < 3.5% coverage
    let changed = true;
    while (changed && kCount > 1) {
      changed = false;
      let minIdx = -1;
      let minCnt = Infinity;
      for (let k = 0; k < kCount; k++) {
        if (counts[k] < minCnt) {
          minCnt = counts[k];
          minIdx = k;
        }
      }
      if (minIdx !== -1 && minCnt < usedCount * 0.035) {
        let nearestIdx = minIdx === 0 ? 1 : 0;
        let nearestD = Infinity;
        for (let k = 0; k < kCount; k++) {
          if (k === minIdx) continue;
          const d = labDistSq(centL[minIdx], centA[minIdx], centBl[minIdx], centL[k], centA[k], centBl[k]);
          if (d < nearestD) { nearestD = d; nearestIdx = k; }
        }
        mergeClusters(nearestIdx, minIdx);
        changed = true;
      }
    }

    // Pass 2: merge clusters closer than DeltaE = 22
    changed = true;
    while (changed && kCount > 1) {
      changed = false;
      let bestI = -1, bestJ = -1, bestD = 22 * 22;
      for (let i = 0; i < kCount; i++) {
        for (let j = i + 1; j < kCount; j++) {
          const d = labDistSq(centL[i], centA[i], centBl[i], centL[j], centA[j], centBl[j]);
          if (d < bestD) {
            bestD = d;
            bestI = i;
            bestJ = j;
          }
        }
      }
      if (bestI !== -1 && bestJ !== -1) {
        const keep = counts[bestI] >= counts[bestJ] ? bestI : bestJ;
        const drop = keep === bestI ? bestJ : bestI;
        mergeClusters(keep, drop);
        changed = true;
      }
    }

    // Pass 3: remove minor collinear anti-aliased edge-blend clusters sitting between 2 larger endpoints
    changed = true;
    while (changed && kCount > 2) {
      changed = false;
      for (let m = 0; m < kCount && !changed; m++) {
        if (counts[m] > usedCount * 0.16) continue;
        for (let a = 0; a < kCount && !changed; a++) {
          if (a === m || counts[a] < counts[m] * 1.8) continue;
          for (let b = a + 1; b < kCount && !changed; b++) {
            if (b === m || counts[b] < counts[m] * 1.8) continue;
            const abL = centL[b] - centL[a];
            const abA = centA[b] - centA[a];
            const abBl = centBl[b] - centBl[a];
            const abLenSq = abL * abL + abA * abA + abBl * abBl;
            if (abLenSq < 1e-4) continue;
            const amL = centL[m] - centL[a];
            const amA = centA[m] - centA[a];
            const amBl = centBl[m] - centBl[a];
            const t = (amL * abL + amA * abA + amBl * abBl) / abLenSq;
            if (t >= 0.12 && t <= 0.88) {
              const pL = centL[a] + t * abL;
              const pA = centA[a] + t * abA;
              const pBl = centBl[a] + t * abBl;
              const perpSq = labDistSq(centL[m], centA[m], centBl[m], pL, pA, pBl);
              if (perpSq <= 14 * 14) {
                removeClusterAt(m);
                counts = runKMeans(4);
                changed = true;
              }
            }
          }
        }
      }
    }
  }

  // Assign every full-image pixel to closest surviving cluster & sort descending by full-image coverage
  const rawLevels = new Uint8Array(totalPixels);
  const fullCounts = new Int32Array(kCount);
  for (let i = 0; i < totalPixels; i++) {
    const p4 = i * 4;
    if (rgba[p4 + 3] < 128 && opaqueIndices.length > 0) {
      rawLevels[i] = 0;
      continue;
    }
    const l = pixelL[i], a = pixelA[i], bl = pixelBl[i];
    let bestK = 0;
    let bestD = Infinity;
    for (let k = 0; k < kCount; k++) {
      const d = labDistSq(l, a, bl, centL[k], centA[k], centBl[k]);
      if (d < bestD) {
        bestD = d;
        bestK = k;
      }
    }
    rawLevels[i] = bestK;
    fullCounts[bestK]++;
  }

  const order = Array.from({ length: kCount }, (_, i) => i).sort(
    (a, b) => fullCounts[b] - fullCounts[a]
  );
  const remap = new Uint8Array(kCount);
  for (let i = 0; i < kCount; i++) remap[order[i]] = i;

  const levels = new Uint8Array(totalPixels);
  for (let i = 0; i < totalPixels; i++) {
    levels[i] = remap[rawLevels[i]];
  }

  const extractedColors: string[] = order.map((idx) =>
    rgbBytesToHex(centR[idx], centG[idx], centB[idx])
  );
  const matchedPaletteColors = rematchPaletteColors(extractedColors, paletteHexes);
  const colorCount = Math.max(1, Math.min(4, kCount)) as 1 | 2 | 3 | 4;

  return { levels, colorCount, extractedColors, matchedPaletteColors };
}

/**
 * Re-quantizes RGBA pixels strictly against an explicit subset of user-selected extracted hex colors
 * (preserving their exact order for Toolheads T0..T(N-1)) and snaps each to `paletteHexes`.
 */
export function quantizeRgbaToSelectedColors(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  selectedExtractedColors: readonly string[],
  paletteHexes?: readonly string[] | null
): QuantizedImageResult {
  const safeColors =
    selectedExtractedColors.length > 0
      ? selectedExtractedColors.slice(0, 4).map((c) => c.toUpperCase())
      : ['#F8FAFC'];
  const kCount = safeColors.length;
  const centLabs = safeColors.map((hex) => {
    const [r, g, b] = parseHexBytes(hex);
    return rgbToLab(r, g, b);
  });

  const totalPixels = Math.max(1, width * height);
  let hasOpaque = false;
  for (let i = 0; i < totalPixels; i++) {
    if (rgba[i * 4 + 3] >= 128) {
      hasOpaque = true;
      break;
    }
  }

  const levels = new Uint8Array(totalPixels);
  for (let i = 0; i < totalPixels; i++) {
    const p4 = i * 4;
    if (rgba[p4 + 3] < 128 && hasOpaque) {
      levels[i] = 0;
      continue;
    }
    const [l, a, bl] = rgbToLab(rgba[p4], rgba[p4 + 1], rgba[p4 + 2]);
    let bestK = 0;
    let bestD = Infinity;
    for (let k = 0; k < kCount; k++) {
      const [cl, ca, cb] = centLabs[k];
      const d = labDistSq(l, a, bl, cl, ca, cb);
      if (d < bestD) {
        bestD = d;
        bestK = k;
      }
    }
    levels[i] = bestK;
  }

  const matchedPaletteColors = rematchPaletteColors(safeColors, paletteHexes);
  return {
    levels,
    colorCount: Math.max(1, Math.min(4, kCount)) as 1 | 2 | 3 | 4,
    extractedColors: safeColors,
    matchedPaletteColors,
  };
}

/**
 * Renders an RGBA preview PNG data URL for a quantized CustomTextureTile using `matchedColors`.
 */
export function renderCustomTexturePreviewDataUrl(
  levels: Uint8Array,
  width: number,
  height: number,
  matchedColors: readonly string[]
): string {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  const previewImg = ctx.createImageData(width, height);
  const pData = previewImg.data;
  const rgbSwatches = matchedColors.map((hex) => parseHexBytes(hex));
  const maxIdx = Math.max(0, rgbSwatches.length - 1);
  for (let i = 0; i < width * height; i++) {
    const rgb = rgbSwatches[Math.min(maxIdx, levels[i] & 3)] ?? [248, 250, 252];
    const o = i * 4;
    pData[o] = rgb[0];
    pData[o + 1] = rgb[1];
    pData[o + 2] = rgb[2];
    pData[o + 3] = 255;
  }
  ctx.putImageData(previewImg, 0, 0);
  return canvas.toDataURL('image/png');
}

/**
 * Converts a user-uploaded HTMLImageElement / canvas image into a CustomTextureTile,
 * matching its detected number of colors (1..4) to the closest swatches from `paletteHexes`.
 */
export function buildCustomTextureTileFromImage(
  img: HTMLImageElement,
  name: string,
  maxSize: number = 128,
  paletteHexes?: readonly string[] | null,
  matchedPaletteId: string = 'studio',
  maxColors: 0 | 2 | 3 | 4 = 0
): CustomTextureTile {
  const w = Math.max(8, Math.min(maxSize, img.naturalWidth || img.width || 64));
  const h = Math.max(8, Math.min(maxSize, img.naturalHeight || img.height || 64));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  ctx.drawImage(img, 0, 0, w, h);
  const raw = ctx.getImageData(0, 0, w, h).data;

  const { levels, colorCount, extractedColors, matchedPaletteColors } =
    extractQuantizedImageTexture(raw, w, h, paletteHexes, maxColors);

  // Render preview using only the active matched colors
  const previewImg = ctx.createImageData(w, h);
  const pData = previewImg.data;
  const rgbSwatches = matchedPaletteColors.map((hex) => parseHexBytes(hex));
  const maxIdx = Math.max(0, rgbSwatches.length - 1);
  for (let i = 0; i < w * h; i++) {
    const rgb = rgbSwatches[Math.min(maxIdx, levels[i] & 3)] ?? [248, 250, 252];
    const o = i * 4;
    pData[o] = rgb[0];
    pData[o + 1] = rgb[1];
    pData[o + 2] = rgb[2];
    pData[o + 3] = 255;
  }
  ctx.putImageData(previewImg, 0, 0);

  return {
    name,
    width: w,
    height: h,
    levels,
    colorCount,
    previewDataUrl: canvas.toDataURL('image/png'),
    extractedColors,
    matchedPaletteColors,
    baseExtractedColors: [...extractedColors],
    enabledColors: extractedColors.map(() => true),
    rawRgba: new Uint8ClampedArray(raw),
    matchedPaletteId,
  };
}

export interface TexturePaintOptions {
  patternId: string;
  scaleMm: number;
  rotationDeg: number;
  seed: number;
  toolheadMapping: [ToolheadId, ToolheadId, ToolheadId, ToolheadId];
  projectionMode?: TextureProjectionMode;
  printClean?: boolean;
  minFeatureMm?: number;
  solidBedBase?: boolean;
  customTile?: CustomTextureTile | null;
  allowedMask?: Uint8Array | null;
  preservePaintedAreas?: boolean;
}

export interface PrintableTexturePaintResult {
  mesh: EditableMeshData;
  changed: boolean;
  refinedTriangles: number;
  cleanedSpecks: number;
}

function refineLongEdgesCore(
  mesh: EditableMeshData,
  maxEdgeMm: number,
  maxPasses: number = 6,
  skipBottomMinZ: number | null = null,
  allowedMask: Uint8Array | null = null
): { mesh: EditableMeshData; mask: Uint8Array | null } {
  let cur = mesh;
  let curMask: Uint8Array | null =
    allowedMask && allowedMask.length === Math.floor(mesh.positions.length / 9)
      ? allowedMask
      : null;
  const maxEdgeSq = Math.max(0.5, maxEdgeMm) ** 2;
  const VERT_STRIDE = 67108864;
  const initialTriCount = Math.floor(mesh.positions.length / 9);
  const maxTotalTris = Math.min(2_400_000, initialTriCount + 180_000);

  for (let pass = 0; pass < maxPasses; pass++) {
    const triCount = Math.floor(cur.positions.length / 9);
    if (triCount === 0 || triCount >= maxTotalTris) break;

    const topo = analyzeTopology(cur.positions);
    const uv = topo.uniquePositions;
    const vIds = topo.vertexIds;
    const edgeMidCache = new Map<number, [number, number, number]>();

    const checkEdge = (a: number, b: number) => {
      const lo = a < b ? a : b;
      const hi = a < b ? b : a;
      const key = hi * VERT_STRIDE + lo;
      if (edgeMidCache.has(key)) return;
      const oa = lo * 3;
      const ob = hi * 3;
      const dx = uv[ob] - uv[oa];
      const dy = uv[ob + 1] - uv[oa + 1];
      const dz = uv[ob + 2] - uv[oa + 2];
      if (dx * dx + dy * dy + dz * dz > maxEdgeSq) {
        edgeMidCache.set(key, [
          (uv[oa] + uv[ob]) * 0.5,
          (uv[oa + 1] + uv[ob + 1]) * 0.5,
          (uv[oa + 2] + uv[ob + 2]) * 0.5,
        ]);
      }
    };

    for (let t = 0; t < triCount; t++) {
      if (curMask && curMask[t] === 0) continue;
      if (skipBottomMinZ !== null) {
        const p9 = t * 9;
        const cz = (cur.positions[p9 + 2] + cur.positions[p9 + 5] + cur.positions[p9 + 8]) / 3;
        if (cz <= skipBottomMinZ + 0.55) {
          const ax = cur.positions[p9 + 3] - cur.positions[p9];
          const ay = cur.positions[p9 + 4] - cur.positions[p9 + 1];
          const az = cur.positions[p9 + 5] - cur.positions[p9 + 2];
          const bx = cur.positions[p9 + 6] - cur.positions[p9];
          const by = cur.positions[p9 + 7] - cur.positions[p9 + 1];
          const bz = cur.positions[p9 + 8] - cur.positions[p9 + 2];
          const nz = ax * by - ay * bx;
          const nLen = Math.hypot(ay * bz - az * by, az * bx - ax * bz, nz) || 1;
          if (nz / nLen < -0.65) continue;
        }
      }
      const b = t * 3;
      const va = vIds[b], vb = vIds[b + 1], vc = vIds[b + 2];
      checkEdge(va, vb);
      checkEdge(vb, vc);
      checkEdge(vc, va);
    }

    if (edgeMidCache.size === 0) break;

    const outPositions: number[] = [];
    const outToolheads: number[] = [];
    const hasSlots = !!(cur.triangleSlot && cur.triangleSlot.length === triCount);
    const outSlots: number[] = [];
    const hasManual = !!(cur.triangleManual && cur.triangleManual.length === triCount);
    const outManual: number[] = [];
    const hasOrig = !!(cur.originalToolheads && cur.originalToolheads.length === triCount);
    const outOrig: number[] = [];
    const hasParts = !!(cur.faceParts && cur.faceParts.length === triCount);
    const outParts: number[] = [];
    const outMask: number[] = [];

    const pushTri = (
      ax: number, ay: number, az: number,
      bx: number, by: number, bz: number,
      cx: number, cy: number, cz: number,
      th: number,
      sl: number,
      man: number,
      origTh: number,
      fp: number,
      mVal: number
    ) => {
      outPositions.push(ax, ay, az, bx, by, bz, cx, cy, cz);
      outToolheads.push(th);
      if (hasSlots) outSlots.push(sl);
      if (hasManual) outManual.push(man);
      if (hasOrig) outOrig.push(origTh);
      if (hasParts) outParts.push(fp);
      if (curMask) outMask.push(mVal);
    };

    const getKey = (a: number, b: number) => (a < b ? b * VERT_STRIDE + a : a * VERT_STRIDE + b);

    for (let t = 0; t < triCount; t++) {
      const b = t * 3;
      const th = cur.faceToolheads[t] ?? 0;
      const sl = hasSlots ? cur.triangleSlot![t] : th;
      const man = hasManual ? cur.triangleManual![t] : 0;
      const origTh = hasOrig ? cur.originalToolheads![t] : 0;
      const fp = hasParts ? cur.faceParts![t] : 0;
      const mVal = curMask ? curMask[t] : 1;

      const va = vIds[b], vb = vIds[b + 1], vc = vIds[b + 2];
      const s01 = edgeMidCache.get(getKey(va, vb));
      const s12 = edgeMidCache.get(getKey(vb, vc));
      const s20 = edgeMidCache.get(getKey(vc, va));
      const splitCount = (s01 ? 1 : 0) + (s12 ? 1 : 0) + (s20 ? 1 : 0);

      const oa = va * 3, ob = vb * 3, oc = vc * 3;
      if (splitCount === 0) {
        pushTri(
          uv[oa], uv[oa + 1], uv[oa + 2],
          uv[ob], uv[ob + 1], uv[ob + 2],
          uv[oc], uv[oc + 1], uv[oc + 2],
          th, sl, man, origTh, fp, mVal
        );
        continue;
      }

      if (splitCount === 1) {
        let p0: number, p1: number, p2: number;
        let mid: [number, number, number];
        if (s01) { p0 = oa; p1 = ob; p2 = oc; mid = s01; }
        else if (s12) { p0 = ob; p1 = oc; p2 = oa; mid = s12; }
        else { p0 = oc; p1 = oa; p2 = ob; mid = s20!; }
        pushTri(uv[p0], uv[p0 + 1], uv[p0 + 2], mid[0], mid[1], mid[2], uv[p2], uv[p2 + 1], uv[p2 + 2], th, sl, man, origTh, fp, mVal);
        pushTri(mid[0], mid[1], mid[2], uv[p1], uv[p1 + 1], uv[p1 + 2], uv[p2], uv[p2 + 1], uv[p2 + 2], th, sl, man, origTh, fp, mVal);
        continue;
      }

      if (splitCount === 3) {
        pushTri(uv[oa], uv[oa + 1], uv[oa + 2], s01![0], s01![1], s01![2], s20![0], s20![1], s20![2], th, sl, man, origTh, fp, mVal);
        pushTri(s01![0], s01![1], s01![2], uv[ob], uv[ob + 1], uv[ob + 2], s12![0], s12![1], s12![2], th, sl, man, origTh, fp, mVal);
        pushTri(s20![0], s20![1], s20![2], s12![0], s12![1], s12![2], uv[oc], uv[oc + 1], uv[oc + 2], th, sl, man, origTh, fp, mVal);
        pushTri(s01![0], s01![1], s01![2], s12![0], s12![1], s12![2], s20![0], s20![1], s20![2], th, sl, man, origTh, fp, mVal);
        continue;
      }

      let oS: number, o1: number, o2: number;
      let m1: [number, number, number], m2: [number, number, number];
      if (s01 && s20) { oS = oa; o1 = ob; o2 = oc; m1 = s01; m2 = s20; }
      else if (s01 && s12) { oS = ob; o1 = oc; o2 = oa; m1 = s12; m2 = s01; }
      else { oS = oc; o1 = oa; o2 = ob; m1 = s20!; m2 = s12!; }
      pushTri(uv[oS], uv[oS + 1], uv[oS + 2], m1[0], m1[1], m1[2], m2[0], m2[1], m2[2], th, sl, man, origTh, fp, mVal);
      pushTri(m1[0], m1[1], m1[2], uv[o1], uv[o1 + 1], uv[o1 + 2], uv[o2], uv[o2 + 1], uv[o2 + 2], th, sl, man, origTh, fp, mVal);
      pushTri(m1[0], m1[1], m1[2], uv[o2], uv[o2 + 1], uv[o2 + 2], m2[0], m2[1], m2[2], th, sl, man, origTh, fp, mVal);
    }

    cur = {
      name: cur.name,
      positions: new Float32Array(outPositions),
      faceToolheads: new Uint8Array(outToolheads),
      triangleSlot: hasSlots ? new Uint8Array(outSlots) : undefined,
      triangleManual: hasManual ? new Uint8Array(outManual) : undefined,
      originalToolheads: hasOrig ? new Uint8Array(outOrig) : undefined,
      faceParts: hasParts ? new Uint32Array(outParts) : undefined,
      facePartNames: cur.facePartNames ? { ...cur.facePartNames } : undefined,
    };
    if (curMask) {
      curMask = new Uint8Array(outMask);
    }
  }

  return { mesh: cur, mask: curMask };
}

/**
 * Watertight conformal refinement of ONLY oversized triangles (edges > maxEdgeMm).
 * Leaves dense sculpted/fuzzy-skin regions untouched while subdividing coarse flat regions
 * (e.g. large CAD bottom dishes) with zero T-junctions so patterns render cleanly everywhere.
 */
export function refineLongEdgesForTexture(
  mesh: EditableMeshData,
  maxEdgeMm: number,
  maxPasses: number = 6,
  skipBottomMinZ: number | null = null,
  allowedMask: Uint8Array | null = null
): EditableMeshData {
  return refineLongEdgesCore(mesh, maxEdgeMm, maxPasses, skipBottomMinZ, allowedMask).mesh;
}

/**
 * Computes macro-smoothed per-triangle normals by diffusing vertex normals over edge neighbors.
 * Eliminates fuzzy-skin micro-facet normal jitter so tri-planar texture projection has clean macro boundaries.
 */
function computeMacroSmoothedNormals(
  positions: Float32Array,
  topology: MeshTopology,
  rawNormals: Float32Array,
  smoothPasses: number = 6
): Float32Array {
  const uCount = topology.uniqueVertCount;
  const triCount = topology.triCount;
  const vIds = topology.vertexIds;
  const nbsFlat = topology.triNeighborsFlat;

  let vNorms = new Float32Array(uCount * 3);
  for (let t = 0; t < triCount; t++) {
    const ni = t * 3;
    const nx = rawNormals[ni], ny = rawNormals[ni + 1], nz = rawNormals[ni + 2];
    const b = t * 3;
    for (let k = 0; k < 3; k++) {
      const o = vIds[b + k] * 3;
      vNorms[o] += nx;
      vNorms[o + 1] += ny;
      vNorms[o + 2] += nz;
    }
  }
  for (let v = 0; v < uCount; v++) {
    const o = v * 3;
    const len = Math.hypot(vNorms[o], vNorms[o + 1], vNorms[o + 2]) || 1;
    vNorms[o] /= len; vNorms[o + 1] /= len; vNorms[o + 2] /= len;
  }

  // Smooth vertex normals using triangle-vertex diffusion (linear O(triCount))
  for (let pass = 0; pass < smoothPasses; pass++) {
    const acc = new Float32Array(uCount * 3);
    for (let t = 0; t < triCount; t++) {
      const b = t * 3;
      const v0 = vIds[b] * 3, v1 = vIds[b + 1] * 3, v2 = vIds[b + 2] * 3;
      const sx = vNorms[v0] + vNorms[v1] + vNorms[v2];
      const sy = vNorms[v0 + 1] + vNorms[v1 + 1] + vNorms[v2 + 1];
      const sz = vNorms[v0 + 2] + vNorms[v1 + 2] + vNorms[v2 + 2];
      acc[v0] += sx; acc[v0 + 1] += sy; acc[v0 + 2] += sz;
      acc[v1] += sx; acc[v1 + 1] += sy; acc[v1 + 2] += sz;
      acc[v2] += sx; acc[v2 + 1] += sy; acc[v2 + 2] += sz;
    }
    for (let v = 0; v < uCount; v++) {
      const o = v * 3;
      const len = Math.hypot(acc[o], acc[o + 1], acc[o + 2]) || 1;
      acc[o] /= len; acc[o + 1] /= len; acc[o + 2] /= len;
    }
    vNorms = acc;
  }

  // Average to face normals + 2 fast face-neighbor normal smoothing passes
  let fNorms = new Float32Array(triCount * 3);
  for (let t = 0; t < triCount; t++) {
    const b = t * 3;
    const v0 = vIds[b] * 3, v1 = vIds[b + 1] * 3, v2 = vIds[b + 2] * 3;
    let nx = vNorms[v0] + vNorms[v1] + vNorms[v2];
    let ny = vNorms[v0 + 1] + vNorms[v1 + 1] + vNorms[v2 + 1];
    let nz = vNorms[v0 + 2] + vNorms[v1 + 2] + vNorms[v2 + 2];
    const len = Math.hypot(nx, ny, nz) || 1;
    fNorms[b] = nx / len;
    fNorms[b + 1] = ny / len;
    fNorms[b + 2] = nz / len;
  }

  for (let p = 0; p < 2; p++) {
    const nextF = new Float32Array(triCount * 3);
    for (let t = 0; t < triCount; t++) {
      const b = t * 3;
      let nx = fNorms[b], ny = fNorms[b + 1], nz = fNorms[b + 2];
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        const nbB = nb * 3;
        nx += fNorms[nbB];
        ny += fNorms[nbB + 1];
        nz += fNorms[nbB + 2];
      }
      const len = Math.hypot(nx, ny, nz) || 1;
      nextF[b] = nx / len;
      nextF[b + 1] = ny / len;
      nextF[b + 2] = nz / len;
    }
    fNorms = nextF;
  }
  void positions;
  return fNorms;
}

/**
 * 3D-Printability cleanup filter:
 * 1) Majority-vote edge cleanup removes 1-triangle sawtooth jaggies.
 * 2) Connected-component surface-area filter merges unprintable sub-nozzle color islands (< minFeatureMm²)
 *    into their longest-border neighbor color so multi-toolhead slicing produces clean, solid walls.
 */
function despeckleToolheadsForPrinting(
  positions: Float32Array,
  faceToolheads: Uint8Array,
  topology: MeshTopology,
  minFeatureMm: number,
  allowedMask: Uint8Array | null = null
): number {
  const triCount = topology.triCount;
  if (triCount === 0) return 0;
  const nbsFlat = topology.triNeighborsFlat;
  const areas = new Float32Array(triCount);

  for (let t = 0; t < triCount; t++) {
    const p9 = t * 9;
    const ux = positions[p9 + 3] - positions[p9];
    const uy = positions[p9 + 4] - positions[p9 + 1];
    const uz = positions[p9 + 5] - positions[p9 + 2];
    const vx = positions[p9 + 6] - positions[p9];
    const vy = positions[p9 + 7] - positions[p9 + 1];
    const vz = positions[p9 + 8] - positions[p9 + 2];
    const cx = uy * vz - uz * vy;
    const cy = uz * vx - ux * vz;
    const cz = ux * vy - uy * vx;
    areas[t] = 0.5 * Math.hypot(cx, cy, cz);
  }

  let cleaned = 0;
  // Step 1: 2 passes of edge-neighbor majority cleanup on small triangles
  const maxTriAreaForMajority = Math.max(0.5, minFeatureMm * minFeatureMm * 0.65);
  for (let pass = 0; pass < 2; pass++) {
    const updates: Array<[number, number]> = [];
    for (let t = 0; t < triCount; t++) {
      if (allowedMask && allowedMask[t] === 0) continue;
      if (areas[t] > maxTriAreaForMajority) continue;
      const self = faceToolheads[t];
      const b = t * 3;
      const n0 = nbsFlat[b], n1 = nbsFlat[b + 1], n2 = nbsFlat[b + 2];
      const c0 = n0 !== -1 ? faceToolheads[n0] : self;
      const c1 = n1 !== -1 ? faceToolheads[n1] : self;
      const c2 = n2 !== -1 ? faceToolheads[n2] : self;
      if (c0 === c1 && c0 !== self) updates.push([t, c0]);
      else if (c1 === c2 && c1 !== self) updates.push([t, c1]);
      else if (c0 === c2 && c0 !== self) updates.push([t, c0]);
    }
    for (let i = 0; i < updates.length; i++) {
      faceToolheads[updates[i][0]] = updates[i][1];
      cleaned++;
    }
  }

  // Step 2: Merge tiny isolated islands (< minAreaMm2) into dominant neighboring color
  const minAreaMm2 = Math.max(0.4, minFeatureMm * minFeatureMm);
  const visited = new Uint8Array(triCount);
  const q = new Int32Array(triCount);
  const borderCounts = new Int32Array(4);

  for (let t = 0; t < triCount; t++) {
    if (allowedMask && allowedMask[t] === 0) continue;
    if (visited[t]) continue;
    visited[t] = 1;
    const selfColor = faceToolheads[t];
    let head = 0;
    let tail = 0;
    q[tail++] = t;
    let compArea = 0;
    borderCounts[0] = 0; borderCounts[1] = 0; borderCounts[2] = 0; borderCounts[3] = 0;

    while (head < tail) {
      const curr = q[head++];
      compArea += areas[curr];
      const b = curr * 3;
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        if (allowedMask && allowedMask[nb] === 0) continue;
        const nbColor = faceToolheads[nb];
        if (nbColor === selfColor) {
          if (!visited[nb]) {
            visited[nb] = 1;
            q[tail++] = nb;
          }
        } else {
          borderCounts[nbColor & 3]++;
        }
      }
    }

    if (compArea < minAreaMm2 && tail < triCount) {
      let bestColor = selfColor;
      let bestHits = 0;
      for (let c = 0; c < 4; c++) {
        if (c !== selfColor && borderCounts[c] > bestHits) {
          bestHits = borderCounts[c];
          bestColor = c;
        }
      }
      if (bestColor !== selfColor) {
        for (let i = 0; i < tail; i++) {
          faceToolheads[q[i]] = bestColor;
        }
        cleaned += tail;
      }
    }
  }

  return cleaned;
}

/**
 * Core projection pass onto `mesh.faceToolheads`. Returns whether any triangle changed.
 */
export function applyTexturePaint(
  mesh: EditableMeshData,
  faceNormals: Float32Array,
  options: TexturePaintOptions
): boolean {
  const pos = mesh.positions;
  const triCount = Math.floor(pos.length / 9);
  if (triCount === 0) return false;

  const scale = Math.max(2, options.scaleMm);
  const rad = (options.rotationDeg * Math.PI) / 180;
  const cosR = Math.cos(rad);
  const sinR = Math.sin(rad);
  const mapping = options.toolheadMapping;
  const mode: TextureProjectionMode = options.projectionMode ?? 'triplanar-smooth';

  const useCustom = !!(options.customTile && options.customTile.levels.length > 0);
  const tileW = useCustom ? options.customTile!.width : TILE_SIZE;
  const tileH = useCustom ? options.customTile!.height : TILE_SIZE;
  const tile = useCustom
    ? options.customTile!.levels
    : getPatternTile(options.patternId, options.seed);

  // Compute selected-model bounds for wrap360 & bed-base protection
  const mask =
    options.allowedMask && options.allowedMask.length === triCount ? options.allowedMask : null;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let t = 0; t < triCount; t++) {
    if (mask && mask[t] === 0) continue;
    const p9 = t * 9;
    for (let v = 0; v < 9; v += 3) {
      const x = pos[p9 + v], y = pos[p9 + v + 1], z = pos[p9 + v + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
  }
  if (!Number.isFinite(minX)) return false;
  const cx0 = (minX + maxX) * 0.5;
  const cy0 = (minY + maxY) * 0.5;
  const meanDiameter = Math.max(4, ((maxX - minX) + (maxY - minY)) * 0.5);
  const wraps360 = Math.max(2, Math.round((Math.PI * meanDiameter) / scale));
  const twistSlope = Math.round(Math.sin(rad) * 2);

  let changed = false;
  for (let t = 0; t < triCount; t++) {
    if (mask && mask[t] === 0) continue;
    const p9 = t * 9;
    const cx = (pos[p9] + pos[p9 + 3] + pos[p9 + 6]) / 3;
    const cy = (pos[p9 + 1] + pos[p9 + 4] + pos[p9 + 7]) / 3;
    const cz = (pos[p9 + 2] + pos[p9 + 5] + pos[p9 + 8]) / 3;

    const ni = t * 3;
    const nx = faceNormals[ni] ?? 0;
    const ny = faceNormals[ni + 1] ?? 0;
    const nz = faceNormals[ni + 2] ?? 1;

    // Optional Layer-1 PEI bed adhesion protection: keep downward build-plate base faces solid
    if (options.solidBedBase && cz <= minZ + 0.55 && nz < -0.65) {
      const baseTh = mapping[0] ?? 0;
      if (mesh.faceToolheads[t] !== baseTh) {
        mesh.faceToolheads[t] = baseTh;
        changed = true;
      }
      continue;
    }

    let u: number;
    let v: number;

    if (mode === 'wrap360') {
      const dx = cx - cx0;
      const dy = cy - cy0;
      const r = Math.hypot(dx, dy);
      const fracTheta = Math.atan2(dy, dx) / (Math.PI * 2) + 0.5;
      const capBlend = Math.min(1, Math.max(0, (Math.abs(nz) - 0.72) / 0.22));
      const vCoord = ((cz - minZ) * (1 - capBlend * 0.5) + r * capBlend * 0.9) / scale;
      u = wrap01(fracTheta * wraps360 + twistSlope * vCoord);
      v = wrap01(vCoord);
    } else if (mode === 'planar') {
      const ru = ((cx - cx0) * cosR - (cz - minZ) * sinR) / scale;
      const rv = ((cx - cx0) * sinR + (cz - minZ) * cosR) / scale;
      u = wrap01(ru);
      v = wrap01(rv);
    } else {
      // Smooth Tri-Planar using macro-smoothed face normals
      const ax = Math.abs(nx);
      const ay = Math.abs(ny);
      const az = Math.abs(nz);
      let uWorld: number;
      let vWorld: number;
      if (az >= ax && az >= ay) {
        uWorld = cx;
        vWorld = cy;
      } else if (ax >= ay && ax >= az) {
        uWorld = cy;
        vWorld = cz;
      } else {
        uWorld = cx;
        vWorld = cz;
      }
      u = wrap01((uWorld * cosR - vWorld * sinR) / scale);
      v = wrap01((uWorld * sinR + vWorld * cosR) / scale);
    }

    const tx = Math.min(tileW - 1, Math.floor(u * tileW));
    const ty = Math.min(tileH - 1, Math.floor(v * tileH));
    const tone = tile[ty * tileW + tx] & 3;
    const targetTh = mapping[tone] ?? 0;

    if (mesh.faceToolheads[t] !== targetTh) {
      mesh.faceToolheads[t] = targetTh;
      changed = true;
    }
  }

  return changed;
}

/**
 * Full 3D-print-ready texture painting pipeline:
 * 1) Automatically refines oversized flat CAD triangles (zero giant shard artifacts).
 * 2) Computes macro-smoothed vertex normals (eliminates fuzzy-skin 45° tearing).
 * 3) Projects seamless pattern using selected wrap mode + optional solid bed base.
 * 4) Cleans sub-nozzle micro-specks (< minFeatureMm²) so multi-extruder slicing is clean & reliable.
 */
export function applyPrintableTexturePaint(
  mesh: EditableMeshData,
  options: TexturePaintOptions
): PrintableTexturePaintResult {
  const beforeCount = Math.floor(mesh.positions.length / 9);
  const baseMask =
    options.allowedMask && options.allowedMask.length === beforeCount ? options.allowedMask : null;
  let rawMask: Uint8Array | null = baseMask;
  if (options.preservePaintedAreas) {
    const orig =
      mesh.originalToolheads && mesh.originalToolheads.length === beforeCount
        ? mesh.originalToolheads
        : null;
    const unpaintedMask = new Uint8Array(beforeCount);
    let matchCount = 0;
    for (let t = 0; t < beforeCount; t++) {
      if (baseMask && baseMask[t] === 0) continue;
      const baseTh = orig ? orig[t] : 0;
      if (mesh.faceToolheads[t] === baseTh) {
        unpaintedMask[t] = 1;
        matchCount++;
      }
    }
    if (matchCount === 0) {
      return { mesh, changed: false, refinedTriangles: 0, cleanedSpecks: 0 };
    }
    rawMask = unpaintedMask;
  }
  let skipBottomMinZ: number | null = null;
  if (options.solidBedBase && mesh.positions.length >= 3) {
    let minZ = Infinity;
    for (let t = 0; t < beforeCount; t++) {
      if (rawMask && rawMask[t] === 0) continue;
      const p9 = t * 9;
      for (let v = 2; v < 9; v += 3) {
        if (mesh.positions[p9 + v] < minZ) minZ = mesh.positions[p9 + v];
      }
    }
    if (Number.isFinite(minZ)) skipBottomMinZ = minZ;
  }
  const maxEdgeMm = Math.max(0.75, Math.min(1.15, options.scaleMm * 0.06));
  const { mesh: refined, mask: refinedMask } = refineLongEdgesCore(
    mesh,
    maxEdgeMm,
    6,
    skipBottomMinZ,
    rawMask
  );
  const afterCount = Math.floor(refined.positions.length / 9);
  const refinedTriangles = Math.max(0, afterCount - beforeCount);

  const working: EditableMeshData =
    refined === mesh
      ? {
          name: mesh.name,
          positions: new Float32Array(mesh.positions),
          faceToolheads: new Uint8Array(mesh.faceToolheads),
          triangleSlot: mesh.triangleSlot ? new Uint8Array(mesh.triangleSlot) : undefined,
          triangleManual: mesh.triangleManual ? new Uint8Array(mesh.triangleManual) : undefined,
          originalToolheads: mesh.originalToolheads
            ? new Uint8Array(mesh.originalToolheads)
            : undefined,
          faceParts: mesh.faceParts ? new Uint32Array(mesh.faceParts) : undefined,
          facePartNames: mesh.facePartNames ? { ...mesh.facePartNames } : undefined,
        }
      : refined;

  const workingMask = refined === mesh ? rawMask : refinedMask;
  const topo = analyzeTopology(working.positions);
  const rawNormals = computePerTriangleNormals(working.positions);
  const smoothNormals = computeMacroSmoothedNormals(working.positions, topo, rawNormals, 6);

  const prevToolheads = new Uint8Array(working.faceToolheads);
  const { slots: workSlots, manual: workManual } = ensureModelSlotArrays(working);
  const prevManual = new Uint8Array(workManual);
  applyTexturePaint(working, smoothNormals, {
    ...options,
    solidBedBase: false,
    allowedMask: workingMask,
  });

  let cleanedSpecks = 0;
  if (options.printClean !== false) {
    const minFeat = Math.max(0.6, options.minFeatureMm ?? 1.2);
    cleanedSpecks = despeckleToolheadsForPrinting(
      working.positions,
      working.faceToolheads,
      topo,
      minFeat,
      workingMask
    );
  }

  // Enforce Layer-1 bed-plate adhesion AFTER despeckling using raw geometric normals
  if (options.solidBedBase) {
    let minZ = Infinity;
    for (let t = 0; t < topo.triCount; t++) {
      if (workingMask && workingMask[t] === 0) continue;
      const p9 = t * 9;
      for (let v = 2; v < 9; v += 3) {
        if (working.positions[p9 + v] < minZ) minZ = working.positions[p9 + v];
      }
    }
    const baseTh = options.toolheadMapping[0] ?? 0;
    const zLimit = minZ + 0.55;
    for (let t = 0; t < topo.triCount; t++) {
      if (workingMask && workingMask[t] === 0) continue;
      const p9 = t * 9;
      const cz = (working.positions[p9 + 2] + working.positions[p9 + 5] + working.positions[p9 + 8]) / 3;
      if (cz <= zLimit && rawNormals[t * 3 + 2] < -0.65) {
        working.faceToolheads[t] = baseTh;
      }
    }
  }

  let changed = refinedTriangles > 0;
  for (let i = 0; i < working.faceToolheads.length; i++) {
    const touched = !workingMask || workingMask[i] !== 0;
    const faceDiff = working.faceToolheads[i] !== prevToolheads[i];
    if (touched) {
      workSlots[i] = working.faceToolheads[i];
      workManual[i] = 1;
      if (faceDiff || prevManual[i] === 0) {
        changed = true;
      }
    } else if (faceDiff) {
      workSlots[i] = working.faceToolheads[i];
      workManual[i] = 1;
      changed = true;
    }
  }

  return { mesh: working, changed, refinedTriangles, cleanedSpecks };
}

/**
 * Watertight 1-to-4 triangle midpoint subdivision for coarse meshes so texture patterns render crisply.
 */
export function subdivideMeshMidpoint(mesh: EditableMeshData): EditableMeshData {
  const pos = mesh.positions;
  const triCount = Math.floor(pos.length / 9);
  const hasSlots = !!(mesh.triangleSlot && mesh.triangleSlot.length === triCount);
  const hasManual = !!(mesh.triangleManual && mesh.triangleManual.length === triCount);
  const hasOrig = !!(mesh.originalToolheads && mesh.originalToolheads.length === triCount);
  const hasParts = !!(mesh.faceParts && mesh.faceParts.length === triCount);

  const outPos = new Float32Array(triCount * 4 * 9);
  const outTh = new Uint8Array(triCount * 4);
  const outSlots = hasSlots ? new Uint8Array(triCount * 4) : undefined;
  const outManual = hasManual ? new Uint8Array(triCount * 4) : undefined;
  const outOrig = hasOrig ? new Uint8Array(triCount * 4) : undefined;
  const outParts = hasParts ? new Uint32Array(triCount * 4) : undefined;

  for (let t = 0; t < triCount; t++) {
    const p9 = t * 9;
    const ax = pos[p9], ay = pos[p9 + 1], az = pos[p9 + 2];
    const bx = pos[p9 + 3], by = pos[p9 + 4], bz = pos[p9 + 5];
    const cx = pos[p9 + 6], cy = pos[p9 + 7], cz = pos[p9 + 8];

    const abx = (ax + bx) * 0.5, aby = (ay + by) * 0.5, abz = (az + bz) * 0.5;
    const bcx = (bx + cx) * 0.5, bcy = (by + cy) * 0.5, bcz = (bz + cz) * 0.5;
    const cax = (cx + ax) * 0.5, cay = (cy + ay) * 0.5, caz = (cz + az) * 0.5;

    const th = mesh.faceToolheads[t] ?? 0;
    const sl = hasSlots ? mesh.triangleSlot![t] : th;
    const man = hasManual ? mesh.triangleManual![t] : 0;
    const oTh = hasOrig ? mesh.originalToolheads![t] : 0;
    const fp = hasParts ? mesh.faceParts![t] : 0;

    const baseOut = t * 4;
    const writeTri = (
      subIdx: number,
      x0: number, y0: number, z0: number,
      x1: number, y1: number, z1: number,
      x2: number, y2: number, z2: number
    ) => {
      const dst = baseOut + subIdx;
      const o = dst * 9;
      outPos[o] = x0; outPos[o + 1] = y0; outPos[o + 2] = z0;
      outPos[o + 3] = x1; outPos[o + 4] = y1; outPos[o + 5] = z1;
      outPos[o + 6] = x2; outPos[o + 7] = y2; outPos[o + 8] = z2;
      outTh[dst] = th;
      if (outSlots) outSlots[dst] = sl;
      if (outManual) outManual[dst] = man;
      if (outOrig) outOrig[dst] = oTh;
      if (outParts) outParts[dst] = fp;
    };

    writeTri(0, ax, ay, az, abx, aby, abz, cax, cay, caz);
    writeTri(1, abx, aby, abz, bx, by, bz, bcx, bcy, bcz);
    writeTri(2, cax, cay, caz, bcx, bcy, bcz, cx, cy, cz);
    writeTri(3, abx, aby, abz, bcx, bcy, bcz, cax, cay, caz);
  }

  return {
    name: mesh.name,
    positions: outPos,
    faceToolheads: outTh,
    triangleSlot: outSlots,
    triangleManual: outManual,
    originalToolheads: outOrig,
    faceParts: outParts,
    facePartNames: mesh.facePartNames ? { ...mesh.facePartNames } : undefined,
  };
}
