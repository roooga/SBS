import { EditableMeshData, ToolheadId, ToolheadSlot } from '../types/studio';
import { centerAndDropToPlate, getTriangleCount } from './meshUtils';

export function parseSTL(buffer: ArrayBuffer, name: string = 'Imported STL'): EditableMeshData {
  if (buffer.byteLength < 84) {
    throw new Error('Invalid STL file: file is too small.');
  }

  const view = new DataView(buffer);
  const triCountBinary = view.getUint32(80, true);
  const expectedBinarySize = 84 + triCountBinary * 50;

  // Detect ASCII vs Binary robustly
  const headerBytes = new Uint8Array(buffer, 0, Math.min(256, buffer.byteLength));
  const headerStr = new TextDecoder('ascii').decode(headerBytes).trimStart();
  const looksAscii =
    headerStr.startsWith('solid') &&
    buffer.byteLength !== expectedBinarySize &&
    new TextDecoder('ascii').decode(new Uint8Array(buffer, 0, Math.min(2048, buffer.byteLength))).includes('facet');

  let positions: Float32Array;

  if (looksAscii) {
    const text = new TextDecoder('utf-8').decode(buffer);
    const verts: number[] = [];
    const regex = /vertex\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)/g;
    let m: RegExpExecArray | null;
    while ((m = regex.exec(text)) !== null) {
      verts.push(parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3]));
    }
    const usable = Math.floor(verts.length / 9) * 9;
    positions = new Float32Array(verts.slice(0, usable));
  } else {
    const count = Math.min(triCountBinary, Math.floor((buffer.byteLength - 84) / 50));
    positions = new Float32Array(count * 9);
    let offset = 84;
    for (let t = 0; t < count; t++) {
      // Skip 12-byte normal
      const vOff = offset + 12;
      const dst = t * 9;
      positions[dst] = view.getFloat32(vOff, true);
      positions[dst + 1] = view.getFloat32(vOff + 4, true);
      positions[dst + 2] = view.getFloat32(vOff + 8, true);

      positions[dst + 3] = view.getFloat32(vOff + 12, true);
      positions[dst + 4] = view.getFloat32(vOff + 16, true);
      positions[dst + 5] = view.getFloat32(vOff + 20, true);

      positions[dst + 6] = view.getFloat32(vOff + 24, true);
      positions[dst + 7] = view.getFloat32(vOff + 28, true);
      positions[dst + 8] = view.getFloat32(vOff + 32, true);

      offset += 50;
    }
  }

  const triCount = Math.floor(positions.length / 9);
  const faceToolheads = new Uint8Array(triCount);
  return centerAndDropToPlate({
    name,
    positions,
    faceToolheads,
  });
}

function writeBinarySTLFromPositions(positions: Float32Array, headerText: string): ArrayBuffer {
  const triCount = Math.floor(positions.length / 9);
  const buffer = new ArrayBuffer(84 + triCount * 50);
  const view = new DataView(buffer);

  const enc = new TextEncoder();
  const headerBytes = enc.encode(headerText.slice(0, 79));
  new Uint8Array(buffer, 0, 80).set(headerBytes);
  view.setUint32(80, triCount, true);

  let offset = 84;
  for (let t = 0; t < triCount; t++) {
    const i = t * 9;
    const ax = positions[i], ay = positions[i + 1], az = positions[i + 2];
    const bx = positions[i + 3], by = positions[i + 4], bz = positions[i + 5];
    const cx = positions[i + 6], cy = positions[i + 7], cz = positions[i + 8];

    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;

    view.setFloat32(offset, nx, true);
    view.setFloat32(offset + 4, ny, true);
    view.setFloat32(offset + 8, nz, true);

    view.setFloat32(offset + 12, ax, true);
    view.setFloat32(offset + 16, ay, true);
    view.setFloat32(offset + 20, az, true);

    view.setFloat32(offset + 24, bx, true);
    view.setFloat32(offset + 28, by, true);
    view.setFloat32(offset + 32, bz, true);

    view.setFloat32(offset + 36, cx, true);
    view.setFloat32(offset + 40, cy, true);
    view.setFloat32(offset + 44, cz, true);

    view.setUint16(offset + 48, 0, true);
    offset += 50;
  }

  return buffer;
}

export function exportBinarySTL(mesh: EditableMeshData): ArrayBuffer {
  return writeBinarySTLFromPositions(
    mesh.positions,
    `Snapmaker U1 Studio - ${mesh.name}`
  );
}

export function exportAsciiSTL(mesh: EditableMeshData): string {
  const triCount = getTriangleCount(mesh);
  const pos = mesh.positions;
  const lines: string[] = [`solid ${mesh.name.replace(/\s+/g, '_')}`];

  for (let t = 0; t < triCount; t++) {
    const i = t * 9;
    const ax = pos[i], ay = pos[i + 1], az = pos[i + 2];
    const bx = pos[i + 3], by = pos[i + 4], bz = pos[i + 5];
    const cx = pos[i + 6], cy = pos[i + 7], cz = pos[i + 8];

    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;

    lines.push(`  facet normal ${nx.toFixed(6)} ${ny.toFixed(6)} ${nz.toFixed(6)}`);
    lines.push('    outer loop');
    lines.push(`      vertex ${ax.toFixed(6)} ${ay.toFixed(6)} ${az.toFixed(6)}`);
    lines.push(`      vertex ${bx.toFixed(6)} ${by.toFixed(6)} ${bz.toFixed(6)}`);
    lines.push(`      vertex ${cx.toFixed(6)} ${cy.toFixed(6)} ${cz.toFixed(6)}`);
    lines.push('    endloop');
    lines.push('  endfacet');
  }

  lines.push(`endsolid ${mesh.name.replace(/\s+/g, '_')}`);
  return lines.join('\n');
}

export interface PerToolheadSTLResult {
  filename: string;
  toolheadId: ToolheadId;
  triangleCount: number;
  buffer: ArrayBuffer;
}

/**
 * Exports one STL per active Snapmaker U1 toolhead (T0..T3), sharing the exact same world origin
 * so slicers auto-align all parts on drop.
 */
export function exportPerToolheadSTLs(
  mesh: EditableMeshData,
  toolheads: ToolheadSlot[],
  baseName: string = 'model'
): PerToolheadSTLResult[] {
  const triCount = getTriangleCount(mesh);
  const pos = mesh.positions;
  const safeBase = baseName.replace(/[^a-zA-Z0-9_-]/g, '_') || 'model';
  const results: PerToolheadSTLResult[] = [];

  for (const slot of toolheads) {
    const coords: number[] = [];
    for (let t = 0; t < triCount; t++) {
      if (mesh.faceToolheads[t] === slot.id) {
        const i = t * 9;
        coords.push(
          pos[i], pos[i + 1], pos[i + 2],
          pos[i + 3], pos[i + 4], pos[i + 5],
          pos[i + 6], pos[i + 7], pos[i + 8]
        );
      }
    }
    if (coords.length === 0) continue;

    const partTriCount = coords.length / 9;
    const buf = writeBinarySTLFromPositions(
      new Float32Array(coords),
      `Snapmaker U1 ${slot.code} (${slot.name})`
    );
    results.push({
      filename: `${safeBase}_${slot.code}.stl`,
      toolheadId: slot.id,
      triangleCount: partTriCount,
      buffer: buf,
    });
  }

  return results;
}
