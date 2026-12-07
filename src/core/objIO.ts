import { EditableMeshData, ToolheadId } from '../types/studio';
import { centerAndDropToPlate } from './meshUtils';

/**
 * Parses a Wavefront OBJ file into Z-up EditableMeshData.
 * Maps distinct `usemtl` material groups cyclically to T0..T3 if present.
 */
export function parseOBJ(text: string, name: string = 'Imported OBJ'): EditableMeshData {
  const vertices: number[] = [];
  const positions: number[] = [];
  const toolheads: number[] = [];
  const faceParts: number[] = [];

  const mtlMap = new Map<string, ToolheadId>();
  let currentToolhead: ToolheadId = 0;
  let currentPartId = 1;
  let trisInCurrentPart = 0;

  const lines = text.split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;

    const parts = line.split(/\s+/);
    const cmd = parts[0];

    if ((cmd === 'o' || cmd === 'g') && trisInCurrentPart > 0) {
      currentPartId++;
      trisInCurrentPart = 0;
    } else if (cmd === 'v' && parts.length >= 4) {
      vertices.push(parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3]));
    } else if (cmd === 'usemtl' && parts.length >= 2) {
      if (trisInCurrentPart > 0) {
        currentPartId++;
        trisInCurrentPart = 0;
      }
      const mtlName = parts[1];
      let assigned = mtlMap.get(mtlName);
      if (assigned === undefined) {
        assigned = (mtlMap.size % 4) as ToolheadId;
        mtlMap.set(mtlName, assigned);
      }
      currentToolhead = assigned;
    } else if (cmd === 'f' && parts.length >= 4) {
      const vCount = vertices.length / 3;
      const faceVerts: number[] = [];

      for (let i = 1; i < parts.length; i++) {
        const token = parts[i].split('/')[0];
        let idx = parseInt(token, 10);
        if (Number.isNaN(idx)) continue;
        if (idx < 0) idx = vCount + idx;
        else idx = idx - 1;
        if (idx >= 0 && idx < vCount) {
          faceVerts.push(idx);
        }
      }

      // Fan triangulation for triangles, quads, and convex n-gons
      for (let i = 1; i + 1 < faceVerts.length; i++) {
        const i0 = faceVerts[0] * 3;
        const i1 = faceVerts[i] * 3;
        const i2 = faceVerts[i + 1] * 3;
        positions.push(
          vertices[i0], vertices[i0 + 1], vertices[i0 + 2],
          vertices[i1], vertices[i1 + 1], vertices[i1 + 2],
          vertices[i2], vertices[i2 + 1], vertices[i2 + 2]
        );
        toolheads.push(currentToolhead);
        faceParts.push(currentPartId);
        trisInCurrentPart++;
      }
    }
  }

  return centerAndDropToPlate(
    {
      name,
      positions: new Float32Array(positions),
      faceToolheads: new Uint8Array(toolheads),
      faceParts: new Uint32Array(faceParts),
    },
    true
  );
}
