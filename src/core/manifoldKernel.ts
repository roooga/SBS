import * as THREE from 'three';
import type { ManifoldToplevel, Manifold as ManifoldType } from 'manifold-3d';
import { BooleanOp, EditableMeshData, ToolheadId } from '../types/studio';
import { quantizeVertexKey, repairMeshData } from './meshUtils';

let manifoldPromise: Promise<ManifoldToplevel> | null = null;

export async function getManifoldModule(): Promise<ManifoldToplevel> {
  if (!manifoldPromise) {
    manifoldPromise = (async () => {
      const initModule = (await import('manifold-3d')).default;
      const mod = await initModule();
      mod.setup();
      return mod;
    })();
  }
  return manifoldPromise;
}

/**
 * Converts EditableMeshData into a Manifold instance, preserving per-triangle toolhead IDs via faceID.
 */
export function editableMeshToManifold(
  mod: ManifoldToplevel,
  mesh: EditableMeshData
): ManifoldType {
  const { Manifold, Mesh } = mod;
  const repaired = repairMeshData(mesh).repaired;
  const pos = repaired.positions;
  const triCount = Math.floor(pos.length / 9);

  const vertMap = new Map<string, number>();
  const vertProps: number[] = [];
  const triVerts = new Uint32Array(triCount * 3);
  const faceID = new Uint32Array(triCount);

  for (let t = 0; t < triCount; t++) {
    faceID[t] = repaired.faceToolheads[t] ?? 0;
    for (let k = 0; k < 3; k++) {
      const vo = t * 9 + k * 3;
      const x = pos[vo];
      const y = pos[vo + 1];
      const z = pos[vo + 2];
      const key = quantizeVertexKey(x, y, z);
      let vid = vertMap.get(key);
      if (vid === undefined) {
        vid = vertProps.length / 3;
        vertMap.set(key, vid);
        vertProps.push(x, y, z);
      }
      triVerts[t * 3 + k] = vid;
    }
  }

  const mMesh = new Mesh({
    numProp: 3,
    vertProperties: new Float32Array(vertProps),
    triVerts,
    faceID,
  });
  mMesh.merge();

  return new Manifold(mMesh);
}

/**
 * Converts a Manifold back to EditableMeshData, recovering preserved toolhead colors from faceID.
 */
export function manifoldToEditableMesh(
  manifold: ManifoldType,
  name: string,
  fallbackToolhead: ToolheadId = 0
): EditableMeshData {
  const meshGL = manifold.getMesh();
  const numTri = meshGL.numTri;
  const numProp = meshGL.numProp;
  const positions = new Float32Array(numTri * 9);
  const faceToolheads = new Uint8Array(numTri);

  const verts = meshGL.triVerts;
  const props = meshGL.vertProperties;
  const faceIDs = meshGL.faceID;

  for (let t = 0; t < numTri; t++) {
    const rawId = faceIDs && faceIDs.length > t ? faceIDs[t] : fallbackToolhead;
    faceToolheads[t] = (rawId <= 3 ? rawId : fallbackToolhead) as ToolheadId;

    for (let k = 0; k < 3; k++) {
      const vi = verts[t * 3 + k];
      const src = vi * numProp;
      const dst = t * 9 + k * 3;
      positions[dst] = props[src];
      positions[dst + 1] = props[src + 1];
      positions[dst + 2] = props[src + 2];
    }
  }

  return {
    name,
    positions,
    faceToolheads,
  };
}

/**
 * Performs watertight CSG Boolean (union, subtract, intersect) via manifold-3d WASM,
 * preserving toolhead faceID assignments across both operands.
 */
export async function runManifoldBoolean(
  meshA: EditableMeshData,
  meshB: EditableMeshData,
  op: BooleanOp,
  resultName?: string
): Promise<EditableMeshData> {
  const mod = await getManifoldModule();
  const mA = editableMeshToManifold(mod, meshA);
  const mB = editableMeshToManifold(mod, meshB);

  let result: ManifoldType;
  try {
    if (op === 'union') {
      result = mA.add(mB);
    } else if (op === 'subtract') {
      result = mA.subtract(mB);
    } else {
      result = mA.intersect(mB);
    }

    const out = manifoldToEditableMesh(
      result,
      resultName ?? meshA.name,
      (meshA.faceToolheads[0] ?? 0) as ToolheadId
    );
    result.delete();
    return out;
  } finally {
    mA.delete();
    mB.delete();
  }
}

/**
 * Watertight manifold pass + tiny edge cleanup using manifold-3d,
 * preserving both active toolhead assignments and originalToolheads baseline.
 */
export async function manifoldCleanup(mesh: EditableMeshData): Promise<EditableMeshData> {
  const mod = await getManifoldModule();
  const triCount = Math.floor(mesh.positions.length / 9);
  const hasOrig = Boolean(mesh.originalToolheads && mesh.originalToolheads.length === triCount);
  const packedMesh: EditableMeshData = hasOrig
    ? {
        ...mesh,
        faceToolheads: Uint8Array.from(
          mesh.faceToolheads,
          (th, idx) => (((mesh.originalToolheads![idx] ?? 0) & 0x3) << 4) | (th & 0x3)
        ) as unknown as Uint8Array,
      }
    : mesh;

  const { Manifold, Mesh } = mod;
  const repaired = repairMeshData(packedMesh).repaired;
  const pos = repaired.positions;
  const rTriCount = Math.floor(pos.length / 9);
  const vertMap = new Map<string, number>();
  const vertProps: number[] = [];
  const triVerts = new Uint32Array(rTriCount * 3);
  const faceID = new Uint32Array(rTriCount);

  for (let t = 0; t < rTriCount; t++) {
    faceID[t] = repaired.faceToolheads[t] ?? 0;
    for (let k = 0; k < 3; k++) {
      const vo = t * 9 + k * 3;
      const x = pos[vo];
      const y = pos[vo + 1];
      const z = pos[vo + 2];
      const key = quantizeVertexKey(x, y, z);
      let vid = vertMap.get(key);
      if (vid === undefined) {
        vid = vertProps.length / 3;
        vertMap.set(key, vid);
        vertProps.push(x, y, z);
      }
      triVerts[t * 3 + k] = vid;
    }
  }

  const mMesh = new Mesh({
    numProp: 3,
    vertProperties: new Float32Array(vertProps),
    triVerts,
    faceID,
  });
  mMesh.merge();

  const m = new Manifold(mMesh);
  try {
    const simplified = m.simplify(0.01);
    const meshGL = simplified.getMesh();
    const numTri = meshGL.numTri;
    const numProp = meshGL.numProp;
    const outPos = new Float32Array(numTri * 9);
    const outTh = new Uint8Array(numTri);
    const outOrig = hasOrig ? new Uint8Array(numTri) : undefined;
    const verts = meshGL.triVerts;
    const props = meshGL.vertProperties;
    const faceIDs = meshGL.faceID;
    const fallbackTh = (mesh.faceToolheads[0] ?? 0) as ToolheadId;

    for (let t = 0; t < numTri; t++) {
      const packed = faceIDs && faceIDs.length > t ? faceIDs[t] : fallbackTh;
      outTh[t] = ((packed & 0x3) <= 3 ? (packed & 0x3) : fallbackTh) as ToolheadId;
      if (outOrig) {
        outOrig[t] = ((packed >> 4) & 0x3) as ToolheadId;
      }
      for (let k = 0; k < 3; k++) {
        const vi = verts[t * 3 + k];
        const src = vi * numProp;
        const dst = t * 9 + k * 3;
        outPos[dst] = props[src];
        outPos[dst + 1] = props[src + 1];
        outPos[dst + 2] = props[src + 2];
      }
    }
    simplified.delete();
    return {
      name: mesh.name,
      positions: outPos,
      faceToolheads: outTh,
      originalToolheads: outOrig,
    };
  } finally {
    m.delete();
  }
}

/**
 * Creates a Three.js primitive already oriented in Z-up print space resting on Z=0.
 */
export function createPrimitiveMeshData(
  type: 'cube' | 'sphere' | 'cylinder' | 'cone' | 'torus',
  sizeMm: number,
  toolhead: ToolheadId
): EditableMeshData {
  let geo: THREE.BufferGeometry;
  switch (type) {
    case 'cube':
      geo = new THREE.BoxGeometry(sizeMm, sizeMm, sizeMm);
      break;
    case 'sphere':
      geo = new THREE.SphereGeometry(sizeMm * 0.5, 36, 24);
      geo.rotateX(Math.PI / 2);
      break;
    case 'cylinder':
      geo = new THREE.CylinderGeometry(sizeMm * 0.5, sizeMm * 0.5, sizeMm, 40);
      geo.rotateX(Math.PI / 2);
      break;
    case 'cone':
      geo = new THREE.ConeGeometry(sizeMm * 0.5, sizeMm, 40);
      geo.rotateX(Math.PI / 2);
      break;
    case 'torus':
      geo = new THREE.TorusGeometry(sizeMm * 0.42, sizeMm * 0.16, 20, 44);
      break;
  }

  const nonIdx = geo.index ? geo.toNonIndexed() : geo;
  const posAttr = nonIdx.getAttribute('position');
  const positions = new Float32Array(posAttr.array as ArrayLike<number>);

  let minZ = Infinity;
  for (let i = 2; i < positions.length; i += 3) {
    if (positions[i] < minZ) minZ = positions[i];
  }
  for (let i = 2; i < positions.length; i += 3) {
    positions[i] -= minZ;
  }

  const triCount = Math.floor(positions.length / 9);
  const faceToolheads = new Uint8Array(triCount);
  faceToolheads.fill(toolhead);

  if (geo.index) nonIdx.dispose();
  geo.dispose();

  return {
    name: `${type.charAt(0).toUpperCase() + type.slice(1)} (${sizeMm}mm)`,
    positions,
    faceToolheads,
  };
}
