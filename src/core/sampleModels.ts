import * as THREE from 'three';
import { EditableMeshData, ToolheadId } from '../types/studio';
import { centerAndDropToPlate } from './meshUtils';
import { greedyMeshVoxels, voxelKey } from './voxelEngine';

/**
 * Sample 1: 4-Color Articulated-Style Geometric Badge (pure crisp triangle mesh).
 * Features raised multi-tier facets, chamfered rings, and interlocking hinge-like tabs
 * ready to test Smart Fill, Brush Painting, Overhang check, and 3MF export.
 */
export function createGeometricBadgeSample(): EditableMeshData {
  const positions: number[] = [];
  const toolheads: number[] = [];

  const pushBox = (
    cx: number,
    cy: number,
    cz: number,
    sx: number,
    sy: number,
    sz: number,
    th: ToolheadId,
    rotZ = 0
  ) => {
    const geo = new THREE.BoxGeometry(sx, sy, sz);
    if (rotZ !== 0) geo.rotateZ(rotZ);
    geo.translate(cx, cy, cz);
    const nonIdx = geo.toNonIndexed();
    const arr = nonIdx.getAttribute('position').array as Float32Array;
    for (let i = 0; i < arr.length; i += 9) {
      positions.push(
        arr[i], arr[i + 1], arr[i + 2],
        arr[i + 3], arr[i + 4], arr[i + 5],
        arr[i + 6], arr[i + 7], arr[i + 8]
      );
      toolheads.push(th);
    }
    nonIdx.dispose();
    geo.dispose();
  };

  const pushPrism = (
    radiusTop: number,
    radiusBot: number,
    height: number,
    segments: number,
    cx: number,
    cy: number,
    cz: number,
    th: ToolheadId,
    rotZ = 0
  ) => {
    const geo = new THREE.CylinderGeometry(radiusTop, radiusBot, height, segments);
    geo.rotateX(Math.PI / 2);
    if (rotZ !== 0) geo.rotateZ(rotZ);
    geo.translate(cx, cy, cz);
    const nonIdx = geo.toNonIndexed();
    const arr = nonIdx.getAttribute('position').array as Float32Array;
    for (let i = 0; i < arr.length; i += 9) {
      positions.push(
        arr[i], arr[i + 1], arr[i + 2],
        arr[i + 3], arr[i + 4], arr[i + 5],
        arr[i + 6], arr[i + 7], arr[i + 8]
      );
      toolheads.push(th);
    }
    nonIdx.dispose();
    geo.dispose();
  };

  // Base hexagonal chassis (T3 Carbon Slate)
  pushPrism(40, 44, 6, 6, 0, 0, 3, 3, Math.PI / 6);

  // Raised hexagonal ring step (T0 Arctic White)
  pushPrism(32, 35, 4, 6, 0, 0, 8, 0, Math.PI / 6);

  // 6 Radial Accent Wedges (alternating T1 Cyan & T2 Orange)
  for (let i = 0; i < 6; i++) {
    const angle = (i * Math.PI) / 3;
    const r = 21;
    const th: ToolheadId = i % 2 === 0 ? 1 : 2;
    pushBox(
      Math.cos(angle) * r,
      Math.sin(angle) * r,
      11.5,
      14,
      8,
      3,
      th,
      angle
    );
  }

  // Articulated side link wings with slight chamfered overhang (T1 & T2)
  for (const side of [-1, 1]) {
    pushBox(side * 46, 0, 4, 14, 22, 8, 3);
    pushBox(side * 56, 0, 5.5, 10, 14, 7, side === -1 ? 1 : 2);
    pushPrism(6, 4, 9, 12, side * 56, 0, 5.5, 0);
  }

  // Center jewel pyramid / diamond core (T1 Cyan base, T2 Orange cap)
  pushPrism(13, 17, 5, 6, 0, 0, 12.5, 1);
  pushPrism(2, 10, 6, 6, 0, 0, 18, 2);

  return centerAndDropToPlate({
    name: 'U1 Articulated Hex Badge',
    positions: new Float32Array(positions),
    faceToolheads: new Uint8Array(toolheads),
  });
}

/**
 * Sample 2: 4-Color Voxel Bot ("Kogibot U1") as a native sparse voxel map.
 */
export function createVoxelCharacterCells(): {
  voxelSize: number;
  cells: Map<string, ToolheadId>;
} {
  const cells = new Map<string, ToolheadId>();
  const set = (x: number, y: number, z: number, th: ToolheadId) => {
    cells.set(voxelKey(x, y, z), th);
  };

  // Boots (T3 Slate)
  for (const sx of [-2, -1, 1, 2]) {
    for (let y = -1; y <= 1; y++) {
      set(sx, y, 0, 3);
    }
    set(sx, 0, 1, 3);
  }

  // Legs (T0 White)
  for (const sx of [-2, -1, 1, 2]) {
    for (let z = 2; z <= 4; z++) {
      set(sx, 0, z, 0);
    }
  }

  // Waist belt (T2 Signal Orange)
  for (let x = -2; x <= 2; x++) {
    for (let y = -1; y <= 1; y++) {
      set(x, y, 5, 2);
    }
  }

  // Torso (T0 White + T1 Cyan core facing -Y front + T3 Backpack on +Y)
  for (let x = -3; x <= 3; x++) {
    for (let y = -1; y <= 1; y++) {
      for (let z = 6; z <= 10; z++) {
        let th: ToolheadId = 0;
        if (y === -1 && Math.abs(x) <= 1 && z >= 7 && z <= 9) th = 1; // front cyan core
        if (y === 1 && Math.abs(x) <= 1 && z >= 7 && z <= 9) th = 3; // rear slate pack
        set(x, y, z, th);
      }
    }
  }

  // Arms (T3 shoulders, T0 forearms, T2 claws)
  for (const side of [-4, 4]) {
    set(side, 0, 9, 3);
    set(side, 0, 8, 0);
    set(side, 0, 7, 0);
    set(side, 0, 6, 2);
  }

  // Head (T0 White helmet, T3 visor band, T1 glowing eyes facing -Y front, T2 antenna)
  for (let x = -2; x <= 2; x++) {
    for (let y = -1; y <= 1; y++) {
      for (let z = 11; z <= 14; z++) {
        let th: ToolheadId = 0;
        if (y === -1 && z === 12) {
          th = x === -1 || x === 1 ? 1 : 3;
        }
        set(x, y, z, th);
      }
    }
  }
  // Antenna
  set(0, 0, 15, 3);
  set(0, 0, 16, 2);

  return { voxelSize: 5, cells };
}

export function createVoxelCharacterSample(): EditableMeshData {
  const { voxelSize, cells } = createVoxelCharacterCells();
  return centerAndDropToPlate(greedyMeshVoxels(cells, voxelSize, 'Kogibot Voxel Mech'));
}

/**
 * Sample 3: 4-Color Layered Relief Wave (demonstrates Z-Height Paint & Hueforge-style layers).
 */
export function createLayeredTerrainSample(): EditableMeshData {
  const positions: number[] = [];
  const toolheads: number[] = [];

  const grid = 22;
  const size = 88;
  const step = size / grid;
  const half = size / 2;

  const heightAt = (x: number, y: number) => {
    const r = Math.hypot(x, y);
    const wave = Math.sin(x * 0.14) * Math.cos(y * 0.14) * 4.5;
    const peak = Math.max(0, 14 - r * 0.24);
    return 4 + Math.max(0, wave + peak);
  };

  const colorForZ = (z: number): ToolheadId => {
    if (z < 6.5) return 3;
    if (z < 10.5) return 1;
    if (z < 14.5) return 0;
    return 2;
  };

  const pushTri = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
    th: ToolheadId
  ) => {
    positions.push(ax, ay, az, bx, by, bz, cx, cy, cz);
    toolheads.push(th);
  };

  for (let ix = 0; ix < grid; ix++) {
    for (let iy = 0; iy < grid; iy++) {
      const x0 = -half + ix * step;
      const x1 = x0 + step;
      const y0 = -half + iy * step;
      const y1 = y0 + step;

      const z00 = heightAt(x0, y0);
      const z10 = heightAt(x1, y0);
      const z11 = heightAt(x1, y1);
      const z01 = heightAt(x0, y1);

      const avgZ = (z00 + z10 + z11 + z01) / 4;
      const topTh = colorForZ(avgZ);

      // Top surface
      pushTri(x0, y0, z00, x1, y0, z10, x1, y1, z11, topTh);
      pushTri(x0, y0, z00, x1, y1, z11, x0, y1, z01, topTh);

      // Bottom surface (Z=0, T3 base)
      pushTri(x0, y0, 0, x1, y1, 0, x1, y0, 0, 3);
      pushTri(x0, y0, 0, x0, y1, 0, x1, y1, 0, 3);

      // Outer perimeter walls
      if (iy === 0) {
        pushTri(x0, y0, 0, x1, y0, 0, x1, y0, z10, 3);
        pushTri(x0, y0, 0, x1, y0, z10, x0, y0, z00, 3);
      }
      if (iy === grid - 1) {
        pushTri(x0, y1, 0, x1, y1, z11, x1, y1, 0, 3);
        pushTri(x0, y1, 0, x0, y1, z01, x1, y1, z11, 3);
      }
      if (ix === 0) {
        pushTri(x0, y0, 0, x0, y1, z01, x0, y1, 0, 3);
        pushTri(x0, y0, 0, x0, y0, z00, x0, y1, z01, 3);
      }
      if (ix === grid - 1) {
        pushTri(x1, y0, 0, x1, y1, 0, x1, y1, z11, 3);
        pushTri(x1, y0, 0, x1, y1, z11, x1, y0, z10, 3);
      }
    }
  }

  return centerAndDropToPlate({
    name: 'U1 Hueforge Relief Wave',
    positions: new Float32Array(positions),
    faceToolheads: new Uint8Array(toolheads),
  });
}
