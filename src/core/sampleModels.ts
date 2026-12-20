import * as THREE from 'three';
import { EditableMeshData, ToolheadId } from '../types/studio';
import { centerAndDropToPlate } from './meshUtils';
import { greedyMeshVoxels, voxelKey } from './voxelEngine';

/**
 * Default / Example Model: Elegant 4-Color 3D "SBS" Beveled Logo Plaque.
 * Uses smooth beveled ExtrudeGeometry for a dark slate pedestal, crisp white inner frame,
 * and bold sculpted 3D "S B S" typography across all 4 Snapmaker U1 toolheads (T0-T3).
 */
export function createSbsLogoSample(): EditableMeshData {
  const positions: number[] = [];
  const toolheads: number[] = [];

  const pushGeometry = (
    geo: THREE.BufferGeometry,
    th: ToolheadId,
    tx = 0,
    ty = 0,
    tz = 0
  ) => {
    if (tx !== 0 || ty !== 0 || tz !== 0) geo.translate(tx, ty, tz);
    const nonIdx = geo.index ? geo.toNonIndexed() : geo;
    const arr = nonIdx.getAttribute('position').array as Float32Array;
    for (let i = 0; i < arr.length; i += 9) {
      positions.push(
        arr[i], arr[i + 1], arr[i + 2],
        arr[i + 3], arr[i + 4], arr[i + 5],
        arr[i + 6], arr[i + 7], arr[i + 8]
      );
      toolheads.push(th);
    }
    if (nonIdx !== geo) nonIdx.dispose();
    geo.dispose();
  };

  const makeRoundedRectShape = (w: number, h: number, r: number): THREE.Shape => {
    const hw = w / 2;
    const hh = h / 2;
    const cr = Math.min(r, hw, hh);
    const s = new THREE.Shape();
    s.moveTo(-hw + cr, -hh);
    s.lineTo(hw - cr, -hh);
    s.quadraticCurveTo(hw, -hh, hw, -hh + cr);
    s.lineTo(hw, hh - cr);
    s.quadraticCurveTo(hw, hh, hw - cr, hh);
    s.lineTo(-hw + cr, hh);
    s.quadraticCurveTo(-hw, hh, -hw, hh - cr);
    s.lineTo(-hw, -hh + cr);
    s.quadraticCurveTo(-hw, -hh, -hw + cr, -hh);
    return s;
  };

  // Sculpted bold geometric "S" (height 34 mm, width ~25 mm, centered around x=0, y=0)
  const makeLetterSShape = (): THREE.Shape => {
    const s = new THREE.Shape();
    // Outer contour starting at bottom-left tip, going counter-clockwise
    s.moveTo(-11.5, -13.5);
    s.bezierCurveTo(-7.5, -17.8, 1.5, -18.2, 7.5, -16.2);
    s.bezierCurveTo(12.8, -14.4, 14.2, -9.8, 13.8, -5.2);
    s.bezierCurveTo(13.4, -0.4, 9.5, 2.2, 2.8, 3.6);
    s.lineTo(-2.4, 4.7);
    s.bezierCurveTo(-5.8, 5.4, -6.8, 6.7, -6.6, 8.6);
    s.bezierCurveTo(-6.4, 10.6, -4.0, 11.7, 0.2, 11.7);
    s.bezierCurveTo(4.0, 11.7, 7.2, 10.6, 9.6, 8.6);
    s.lineTo(12.8, 13.6);
    s.bezierCurveTo(9.2, 16.6, 4.4, 17.8, -0.6, 17.8);
    s.bezierCurveTo(-8.8, 17.8, -13.6, 13.8, -13.6, 7.8);
    s.bezierCurveTo(-13.6, 2.4, -9.6, -0.6, -2.8, -2.0);
    s.lineTo(2.4, -3.1);
    s.bezierCurveTo(6.0, -3.9, 7.2, -5.2, 7.0, -7.4);
    s.bezierCurveTo(6.8, -9.8, 4.0, -11.3, -0.4, -11.3);
    s.bezierCurveTo(-4.6, -11.3, -8.0, -10.0, -10.6, -7.6);
    s.lineTo(-13.4, -12.0);
    s.closePath();
    return s;
  };

  // Sculpted bold architectural "B" (height 34 mm, width ~26 mm, centered around x=0, y=0)
  const makeLetterBShape = (): THREE.Shape => {
    const s = new THREE.Shape();
    s.moveTo(-12.5, -17.0);
    s.lineTo(2.5, -17.0);
    s.bezierCurveTo(10.5, -17.0, 14.2, -13.2, 14.2, -7.4);
    s.bezierCurveTo(14.2, -3.0, 11.6, -0.2, 7.4, 0.8);
    s.bezierCurveTo(11.0, 1.9, 13.0, 4.8, 13.0, 8.6);
    s.bezierCurveTo(13.0, 13.8, 9.2, 17.0, 1.8, 17.0);
    s.lineTo(-12.5, 17.0);
    s.closePath();

    // Upper inner counter (clockwise hole)
    const upperHole = new THREE.Path();
    upperHole.moveTo(-5.8, 11.2);
    upperHole.lineTo(1.2, 11.2);
    upperHole.bezierCurveTo(4.8, 11.2, 6.4, 9.7, 6.4, 7.4);
    upperHole.bezierCurveTo(6.4, 5.1, 4.8, 3.6, 1.2, 3.6);
    upperHole.lineTo(-5.8, 3.6);
    upperHole.closePath();
    s.holes.push(upperHole);

    // Lower inner counter (clockwise hole)
    const lowerHole = new THREE.Path();
    lowerHole.moveTo(-5.8, -2.4);
    lowerHole.lineTo(1.8, -2.4);
    lowerHole.bezierCurveTo(5.8, -2.4, 7.4, -4.1, 7.4, -6.8);
    lowerHole.bezierCurveTo(7.4, -9.5, 5.8, -11.2, 1.8, -11.2);
    lowerHole.lineTo(-5.8, -11.2);
    lowerHole.closePath();
    s.holes.push(lowerHole);

    return s;
  };

  // 1. Sleek chamfered pedestal base (T3 Carbon Slate)
  const baseShape = makeRoundedRectShape(148, 62, 14);
  const baseGeo = new THREE.ExtrudeGeometry(baseShape, {
    depth: 5.5,
    bevelEnabled: true,
    bevelThickness: 1.2,
    bevelSize: 1.4,
    bevelSegments: 2,
    curveSegments: 20,
  });
  pushGeometry(baseGeo, 3, 0, 0, 1.2);

  // 2. Stepped architectural inner deck (T0 Arctic White)
  const deckShape = makeRoundedRectShape(136, 50, 10);
  const deckGeo = new THREE.ExtrudeGeometry(deckShape, {
    depth: 2.2,
    bevelEnabled: true,
    bevelThickness: 0.7,
    bevelSize: 0.8,
    bevelSegments: 2,
    curveSegments: 18,
  });
  pushGeometry(deckGeo, 0, 0, 0, 7.6);

  // 3. Dark inner recessed stage behind the letters (T3 Carbon Slate)
  const stageShape = makeRoundedRectShape(128, 43, 8);
  const stageGeo = new THREE.ExtrudeGeometry(stageShape, {
    depth: 1.0,
    bevelEnabled: true,
    bevelThickness: 0.4,
    bevelSize: 0.5,
    bevelSegments: 1,
    curveSegments: 16,
  });
  pushGeometry(stageGeo, 3, 0, 0, 10.0);

  // 4. Sculpted beveled 3D "S" (T1 Cyan), "B" (T0 White), "S" (T2 Orange)
  const letterOpts: THREE.ExtrudeGeometryOptions = {
    depth: 10.5,
    bevelEnabled: true,
    bevelThickness: 1.4,
    bevelSize: 0.9,
    bevelSegments: 3,
    curveSegments: 24,
  };
  const letterZ = 11.2;

  pushGeometry(new THREE.ExtrudeGeometry(makeLetterSShape(), letterOpts), 1, -36, 0, letterZ);
  pushGeometry(new THREE.ExtrudeGeometry(makeLetterBShape(), letterOpts), 0, 0, 0, letterZ);
  pushGeometry(new THREE.ExtrudeGeometry(makeLetterSShape(), letterOpts), 2, 36, 0, letterZ);

  // 5. Sleek beveled side accent pips (T1 left, T2 right)
  const pipShape = makeRoundedRectShape(4.5, 22, 2.2);
  const pipOpts: THREE.ExtrudeGeometryOptions = {
    depth: 4.5,
    bevelEnabled: true,
    bevelThickness: 0.7,
    bevelSize: 0.5,
    bevelSegments: 2,
    curveSegments: 12,
  };
  pushGeometry(new THREE.ExtrudeGeometry(pipShape, pipOpts), 1, -56, 0, 11.0);
  pushGeometry(new THREE.ExtrudeGeometry(pipShape, pipOpts), 2, 56, 0, 11.0);

  return centerAndDropToPlate({
    name: 'SBS 3D Logo Emblem',
    positions: new Float32Array(positions),
    faceToolheads: new Uint8Array(toolheads),
  });
}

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
