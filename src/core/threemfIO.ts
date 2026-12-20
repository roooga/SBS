import * as THREE from 'three';
import JSZip from 'jszip';
import { SLICER_PAINT_COLOR_CODES, SNAPMAKER_U1 } from '../constants/snapmakerU1';
import { EditableMeshData, ToolheadId, ToolheadSlot } from '../types/studio';
import { centerAndDropToPlate, getTriangleCount, weldVerticesFlat } from './meshUtils';
import { runManifoldBoolean } from './manifoldKernel';
import {
  adaptPrintSettingsForSnapmakerU1,
  Imported3MFPrintSettings,
  isAllowedObjectOverrideKey,
  parseSlic3rPeIniSettings,
} from './u1ProfileAdapter';

function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function escapeXml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function normalizeHexRGBA(hex: string): string {
  const clean = hex.replace('#', '').trim().toUpperCase();
  if (clean.length === 6) return `#${clean}FF`;
  if (clean.length === 8) return `#${clean}`;
  return '#FFFFFFFF';
}

function sanitizeModelName(name: string): string {
  const clean = name.replace(/[^\x20-\x7E]/g, '').trim();
  return clean.length > 0 ? clean : 'Snapmaker_U1_Model';
}

interface KeptExportTri {
  v1: number;
  v2: number;
  v3: number;
  th: ToolheadId;
}

function collectCleanExportTriangles(
  triCount: number,
  vertexIds: Int32Array,
  faceToolheads: Int8Array | Uint8Array
): {
  keptTris: KeptExportTri[];
  usedSlotIds: Set<number>;
} {
  if (triCount === 0) {
    return { keptTris: [], usedSlotIds: new Set<number>() };
  }

  // Filter collapsed zero-edge slivers (v1===v2 etc.) and exact duplicate faces without
  // dropping valid manifold neighbors (which would open count=1 boundary holes).
  let faceCap = 128;
  while (faceCap < triCount * 2) faceCap *= 2;
  const faceMask = faceCap - 1;
  const faceA = new Int32Array(faceCap).fill(-1);
  const faceB = new Int32Array(faceCap);
  const faceC = new Int32Array(faceCap);

  const keptTris: KeptExportTri[] = [];
  const usedSlotIds = new Set<number>();

  for (let t = 0; t < triCount; t++) {
    const b = t * 3;
    const v1 = vertexIds[b];
    const v2 = vertexIds[b + 1];
    const v3 = vertexIds[b + 2];
    if (v1 === v2 || v2 === v3 || v3 === v1) continue;

    // Sort vertex IDs to detect duplicate / oppositely-wound overlapping triangles
    let s0 = v1, s1 = v2, s2 = v3;
    if (s0 > s1) { const tmp = s0; s0 = s1; s1 = tmp; }
    if (s1 > s2) { const tmp = s1; s1 = s2; s2 = tmp; }
    if (s0 > s1) { const tmp = s0; s0 = s1; s1 = tmp; }

    let fh = (Math.imul(s0, 73856093) ^ Math.imul(s1, 19349663) ^ Math.imul(s2, 83492791)) & faceMask;
    let isDup = false;
    while (faceA[fh] !== -1) {
      if (faceA[fh] === s0 && faceB[fh] === s1 && faceC[fh] === s2) {
        isDup = true;
        break;
      }
      fh = (fh + 1) & faceMask;
    }
    if (isDup) continue;

    faceA[fh] = s0;
    faceB[fh] = s1;
    faceC[fh] = s2;

    const rawTh = faceToolheads[t] ?? 0;
    const th = (rawTh >= 0 && rawTh <= 3 ? rawTh : 0) as ToolheadId;
    keptTris.push({ v1, v2, v3, th });
    usedSlotIds.add(th);
  }

  return { keptTris, usedSlotIds };
}

function appendExportTrianglesXmlChunks(
  chunks: string[],
  keptTris: readonly KeptExportTri[],
  inUseSlots: readonly ToolheadSlot[],
  distinctP1Out?: Set<number>
): void {
  const slotToMatIdx = new Map<number, number>();
  inUseSlots.forEach((slot, idx) => slotToMatIdx.set(slot.id, idx));

  const CHUNK_LINES = 50000;
  for (let start = 0; start < keptTris.length; start += CHUNK_LINES) {
    const end = Math.min(keptTris.length, start + CHUNK_LINES);
    const lines = new Array<string>(end - start);
    for (let i = start; i < end; i++) {
      const tri = keptTris[i];
      const matIdx = slotToMatIdx.get(tri.th) ?? 0;
      if (distinctP1Out) distinctP1Out.add(matIdx);
      const paintCode = SLICER_PAINT_COLOR_CODES[tri.th] ?? '4';
      lines[i - start] =
        `<triangle v1="${tri.v1}" v2="${tri.v2}" v3="${tri.v3}" pid="1" p1="${matIdx}" p2="${matIdx}" p3="${matIdx}" paint_color="${paintCode}" slic3rpe:mmu_segmentation="${paintCode}" />`;
    }
    chunks.push(lines.join('\n'), '\n');
  }
}

function formatCoord(val: number): string {
  const fixed = val.toFixed(5);
  return fixed === '-0.00000' ? '0.00000' : fixed;
}

export interface Export3MFOptions {
  centerOnBuildPlate?: boolean;
  includeProjectSettings?: boolean;
  importedPrintSettings?: Imported3MFPrintSettings | null;
  transferPrintSettings?: boolean;
}

/**
 * Exports a compliant 3MF archive containing:
 * - [Content_Types].xml
 * - _rels/.rels
 * - 3D/3dmodel.model (Core + Materials Extension <basematerials> + OrcaSlicer paint_color + PrusaSlicer mmu_segmentation)
 * - Metadata/model_settings.config & Metadata/Slic3r_PE_model.config (Snapmaker U1 4-toolhead config, no purge tower bloat)
 */
export async function export3MF(
  mesh: EditableMeshData,
  toolheads: ToolheadSlot[],
  options: Export3MFOptions = { centerOnBuildPlate: true }
): Promise<Blob> {
  const zip = new JSZip();
  const safeName = sanitizeModelName(mesh.name);
  const triCount = getTriangleCount(mesh);

  const exportSlots = new Uint8Array(triCount);
  const srcSlots =
    mesh.triangleSlot && mesh.triangleSlot.length === triCount
      ? mesh.triangleSlot
      : mesh.faceToolheads;
  for (let t = 0; t < triCount; t++) {
    const raw = srcSlots[t] ?? -1;
    exportSlots[t] = raw >= 0 && raw <= 3 ? raw : (mesh.faceToolheads[t] ?? 0);
  }

  // Compute global bed-centering shift across all triangles so multi-model relative positions stay exact.
  let shiftX = 0;
  let shiftY = 0;
  let shiftZ = 0;
  if (options.centerOnBuildPlate && triCount > 0) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity;
    const posLen = triCount * 9;
    for (let i = 0; i < posLen; i += 3) {
      const x = mesh.positions[i], y = mesh.positions[i + 1], z = mesh.positions[i + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
    shiftX = (minX + maxX) * 0.5;
    shiftY = (minY + maxY) * 0.5;
    shiftZ = minZ;
  }

  // Group triangles by distinct faceParts when multiple imported models/parts exist on the plate.
  interface ExportModelGroup {
    partId: number;
    name: string;
    positions: Float32Array;
    slots: Uint8Array;
    triCount: number;
  }

  const exportGroups: ExportModelGroup[] = [];
  if (mesh.faceParts && mesh.faceParts.length === triCount && triCount > 0) {
    const partTriCounts = new Map<number, number>();
    const partOrder: number[] = [];
    for (let t = 0; t < triCount; t++) {
      const p = mesh.faceParts[t];
      const prev = partTriCounts.get(p);
      if (prev === undefined) {
        partOrder.push(p);
        partTriCounts.set(p, 1);
      } else {
        partTriCounts.set(p, prev + 1);
      }
    }
    if (partOrder.length > 1) {
      const groupMap = new Map<number, { positions: Float32Array; slots: Uint8Array; cursor: number }>();
      for (const p of partOrder) {
        const cnt = partTriCounts.get(p) ?? 0;
        groupMap.set(p, {
          positions: new Float32Array(cnt * 9),
          slots: new Uint8Array(cnt),
          cursor: 0,
        });
      }
      for (let t = 0; t < triCount; t++) {
        const g = groupMap.get(mesh.faceParts[t])!;
        const dstP = g.cursor * 9;
        const srcP = t * 9;
        for (let m = 0; m < 9; m++) g.positions[dstP + m] = mesh.positions[srcP + m];
        g.slots[g.cursor] = exportSlots[t];
        g.cursor++;
      }
      partOrder.forEach((p, idx) => {
        const g = groupMap.get(p)!;
        const rawPartName = mesh.facePartNames?.[p]?.trim();
        exportGroups.push({
          partId: p,
          name: sanitizeModelName(rawPartName || `${safeName}_${idx + 1}`),
          positions: g.positions,
          slots: g.slots,
          triCount: g.cursor,
        });
      });
    }
  }

  if (exportGroups.length === 0) {
    exportGroups.push({
      partId: 1,
      name: safeName,
      positions: mesh.positions,
      slots: exportSlots,
      triCount,
    });
  }

  // Pre-weld each model group and collect clean (non-degenerate, non-duplicate) triangles
  // FIRST so <basematerials id="1"> includes ONLY toolhead slots actually present in kept triangles.
  const preparedGroups = exportGroups.map((grp) => {
    const { uniquePositions, uniqueVertCount, vertexIds } = weldVerticesFlat(grp.positions);
    const { keptTris, usedSlotIds } = collectCleanExportTriangles(grp.triCount, vertexIds, grp.slots);
    return {
      grp,
      uniquePositions,
      uniqueVertCount,
      keptTris,
      usedSlotIds,
    };
  });

  const globalUsedSlotIds = new Set<number>();
  for (const pg of preparedGroups) {
    for (const id of pg.usedSlotIds) globalUsedSlotIds.add(id);
  }
  const orderedSlots = [...toolheads].sort((a, b) => a.id - b.id);
  const globalFilteredSlots = orderedSlots.filter((slot) => globalUsedSlotIds.has(slot.id));
  const inUseSlots = globalFilteredSlots.length > 0 ? globalFilteredSlots : orderedSlots.slice(0, 1);

  const contentTypesXml = `<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml" />
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml" />
  <Default Extension="config" ContentType="text/plain" />
</Types>
`;

  const relsXml = `<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />
</Relationships>
`;

  const baseMaterialsXml = inUseSlots
    .map(
      (slot) =>
        `        <base name="${escapeXml(`${slot.code} - ${slot.name} (${slot.filament})`)}" displaycolor="${normalizeHexRGBA(slot.color)}" />`
    )
    .join('\n');

  const bedCenterX = options.centerOnBuildPlate ? SNAPMAKER_U1.buildVolume.x / 2 : 0;
  const bedCenterY = options.centerOnBuildPlate ? SNAPMAKER_U1.buildVolume.y / 2 : 0;
  const buildTransform = `1 0 0 0 1 0 0 0 1 ${bedCenterX} ${bedCenterY} 0`;

  const makeUuid = (seq: number) =>
    `${seq.toString(16).padStart(8, '0')}-81cb-4c03-9d28-80fed5dfa1dc`;

  interface BuiltExportObject {
    fileIndex: number;
    partObjId: number;
    wrapperId: number;
    name: string;
    path: string;
    keptTriCount: number;
    objectBlob: Blob;
  }

  const builtObjects: BuiltExportObject[] = [];
  const distinctP1Values = new Set<number>();
  const totalExportObjects = preparedGroups.length;
  const VERT_CHUNK_LINES = 50000;

  for (let idx = 0; idx < totalExportObjects; idx++) {
    const { grp, uniquePositions, uniqueVertCount, keptTris } = preparedGroups[idx];
    const fileIndex = idx + 1;
    // Globally unique object IDs across all /3D/Objects/object_N.model files and 3D/3dmodel.model
    // (OrcaSlicer / Bambu Studio / Snapmaker Orca index sub-objects & <part id="..."> by objectid;
    // reusing id="1" across object_1.model and object_2.model causes object_2 to collide or drop).
    // For single-object export (N=1), partObjId=1 and wrapperId=2 (unchanged).
    const partObjId = idx + 1;
    const wrapperId = totalExportObjects + idx + 1;
    const keptTriCount = keptTris.length;

    // Build object XML as chunked Blob parts so 3M-10M+ triangle models never hit V8's ~512 MB max string length.
    const xmlChunks: string[] = [
      `<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06" requiredextensions="p">
  <metadata name="BambuStudio:3mfVersion">1</metadata>
  <metadata name="slic3rpe:Version3mf">1</metadata>
  <resources>
    <basematerials id="1">
${baseMaterialsXml}
    </basematerials>
    <object id="${partObjId}" p:UUID="${makeUuid(fileIndex * 10 + 1)}" name="${escapeXml(grp.name)}" type="model" pid="1" pindex="0">
      <mesh>
        <vertices>
`,
    ];

    for (let start = 0; start < uniqueVertCount; start += VERT_CHUNK_LINES) {
      const end = Math.min(uniqueVertCount, start + VERT_CHUNK_LINES);
      const vLines = new Array<string>(end - start);
      for (let i = start; i < end; i++) {
        const o = i * 3;
        const vx = formatCoord(uniquePositions[o] - shiftX);
        const vy = formatCoord(uniquePositions[o + 1] - shiftY);
        const rawZ = uniquePositions[o + 2] - shiftZ;
        const vz = formatCoord(options.centerOnBuildPlate && rawZ < 0 ? 0 : rawZ);
        vLines[i - start] = `<vertex x="${vx}" y="${vy}" z="${vz}" />`;
      }
      xmlChunks.push(vLines.join('\n'), '\n');
    }

    xmlChunks.push(`        </vertices>
        <triangles>
`);

    appendExportTrianglesXmlChunks(xmlChunks, keptTris, inUseSlots, distinctP1Values);

    xmlChunks.push(`        </triangles>
      </mesh>
    </object>
  </resources>
  <build/>
</model>
`);

    builtObjects.push({
      fileIndex,
      partObjId,
      wrapperId,
      name: grp.name,
      path: `/3D/Objects/object_${fileIndex}.model`,
      keptTriCount,
      objectBlob: new Blob(xmlChunks, { type: 'application/xml' }),
    });
  }

  if (inUseSlots.length > 1 && distinctP1Values.size < 2) {
    throw new Error(
      `3MF export aborted: ${inUseSlots.length} toolhead slots are in use, but written XML contains only ${distinctP1Values.size} distinct p1 value(s).`
    );
  }

  const modelRelsLines = builtObjects
    .map(
      (obj) =>
        `  <Relationship Target="${obj.path}" Id="rel-${obj.fileIndex}" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />`
    )
    .join('\n');

  const modelRelsXml = `<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
${modelRelsLines}
</Relationships>
`;

  const assemblyWrapperId = totalExportObjects + 1;
  const totalKeptTriCount = builtObjects.reduce((sum, o) => sum + o.keptTriCount, 0);

  // Export all parts as <component> children of a single assembled <object> so Snapmaker Orca /
  // Bambu Studio / OrcaSlicer preserves exact relative 3D Z-heights (never drops elevated parts
  // like figures/wolves down to Z=0 inside the base) while keeping each part individually named.
  const componentsXml = builtObjects
    .map(
      (obj) =>
        `        <component p:path="${obj.path}" objectid="${obj.partObjId}" p:UUID="${makeUuid(obj.fileIndex * 10 + 3)}" transform="1 0 0 0 1 0 0 0 1 0 0 0" />`
    )
    .join('\n');

  const rootObjectsXml = `    <object id="${assemblyWrapperId}" p:UUID="${makeUuid(2)}" name="${escapeXml(safeName)}" type="model">
      <components>
${componentsXml}
      </components>
    </object>`;

  const buildItemsXml = `    <item objectid="${assemblyWrapperId}" p:UUID="${makeUuid(4)}" transform="${buildTransform}" printable="1" />`;

  const rootModelXml = `<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06" requiredextensions="p">
  <metadata name="Application">SnapmakerOrca-2.3.1</metadata>
  <metadata name="Title">${escapeXml(safeName)}</metadata>
  <metadata name="PrinterProfile">Snapmaker U1 (0.4 nozzle)</metadata>
  <metadata name="BambuStudio:3mfVersion">1</metadata>
  <resources>
    <basematerials id="1">
${baseMaterialsXml}
    </basematerials>
${rootObjectsXml}
  </resources>
  <build>
${buildItemsXml}
  </build>
</model>
`;

  const filamentColorsCsv = toolheads.map((t) => t.color).join(',');
  const filamentTypesCsv = toolheads.map((t) => t.filament).join(',');

  const adaptedSettings = adaptPrintSettingsForSnapmakerU1(
    options.transferPrintSettings === false ? undefined : options.importedPrintSettings,
    toolheads
  );

  const objectOverridesXml = Object.entries(adaptedSettings.objectOverrides)
    .map(([k, v]) => `    <metadata key="${escapeXml(k)}" value="${escapeXml(v)}" />`)
    .join('\n');

  const modelSettingsPartsXml = builtObjects
    .map(
      (obj) => `    <part id="${obj.partObjId}" subtype="normal_part">
      <metadata key="name" value="${escapeXml(obj.name)}" />
      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1" />
      <metadata key="extruder" value="1" />
      <mesh_stat face_count="${obj.keptTriCount}" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0" />
    </part>`
    )
    .join('\n');

  const modelSettingsXml = `<?xml version="1.0" encoding="UTF-8"?>
<config>
  <object id="${assemblyWrapperId}">
    <metadata key="name" value="${escapeXml(safeName)}" />
    <metadata key="extruder" value="1" />
    <metadata key="face_count" value="${totalKeptTriCount}" />
${objectOverridesXml ? `${objectOverridesXml}\n` : ''}${modelSettingsPartsXml}
  </object>
  <plate>
    <metadata key="plater_id" value="1" />
    <metadata key="plater_name" value="" />
    <metadata key="locked" value="false" />
    <metadata key="is_seq_print" value="false" />
    <metadata key="filament_map_mode" value="Auto" />
    <metadata key="filament_maps" value="1 2 3 4" />
    <model_instance>
      <metadata key="object_id" value="${assemblyWrapperId}" />
      <metadata key="instance_id" value="0" />
      <metadata key="identify_id" value="100" />
    </model_instance>
  </plate>
  <assemble>
    <assemble_item object_id="${assemblyWrapperId}" instance_id="0" transform="${buildTransform}" offset="0 0 0" />
  </assemble>
</config>
`;

  const includeProjectSettings = options.includeProjectSettings !== false;
  const projectSettingsJson = JSON.stringify(adaptedSettings.projectSettings, null, 4);

  const slic3rModelConfig = `<?xml version="1.0" encoding="UTF-8"?>
<objects>
  <object id="${assemblyWrapperId}" instances_count="1">
    <metadata type="object" key="name" value="${escapeXml(safeName)}" />
    <metadata type="object" key="extruder" value="1" />
    <metadata type="object" key="wipe_tower" value="${adaptedSettings.projectSettings.enable_prime_tower === '1' ? '1' : '0'}" />
    <metadata type="object" key="mmu_segmented" value="1" />
    <metadata type="object" key="snapmaker_u1_toolhead_colors" value="${escapeXml(filamentColorsCsv)}" />
    <metadata type="object" key="snapmaker_u1_toolhead_filaments" value="${escapeXml(filamentTypesCsv)}" />
  </object>
</objects>
`;

  zip.file('[Content_Types].xml', contentTypesXml);
  zip.file('_rels/.rels', relsXml);
  zip.file('3D/_rels/3dmodel.model.rels', modelRelsXml);
  zip.file('3D/3dmodel.model', rootModelXml);
  for (const obj of builtObjects) {
    zip.file(`3D/Objects/object_${obj.fileIndex}.model`, obj.objectBlob);
  }
  zip.file('Metadata/model_settings.config', modelSettingsXml);
  if (includeProjectSettings) {
    zip.file('Metadata/project_settings.config', projectSettingsJson);
  }
  zip.file('Metadata/Slic3r_PE_model.config', slic3rModelConfig);

  return zip.generateAsync({
    type: 'blob',
    compression: 'DEFLATE',
    compressionOptions: { level: 6 },
  });
}

/**
 * Decodes OrcaSlicer / PrusaSlicer TriangleSelector paint_color / mmu_segmentation hex string
 * to a 0-based toolhead ID (0..3). Walks right-to-left through nibble tree to find the first leaf state.
 */
export function decodePaintColorHex(hex: string): ToolheadId {
  const clean = hex.trim().toUpperCase();
  if (!clean || clean === '0') return 0;
  if (clean === '4') return 0;
  if (clean === '8') return 1;
  if (clean === '0C') return 2;
  if (clean === '1C') return 3;

  // Walk nibble tree right-to-left until we encounter a leaf (split == 0)
  let idx = clean.length - 1;
  while (idx >= 0) {
    const nibble = parseInt(clean[idx], 16);
    if (Number.isNaN(nibble)) break;
    const split = nibble & 0x3;
    const state = (nibble >> 2) & 0x3;
    if (split === 0) {
      if (state === 0) return 0;
      if (state === 1) return 0;
      if (state === 2) return 1;
      if (state === 3) {
        if (idx - 1 >= 0) {
          const ext = parseInt(clean[idx - 1], 16);
          if (!Number.isNaN(ext)) {
            return (Math.min(3, (2 + ext) % 4) as ToolheadId);
          }
        }
        return 2;
      }
    }
    idx--;
  }
  return 0;
}

function parseAttributes(attrString: string): Record<string, string> {
  const attrs: Record<string, string> = {};
  // Support both double-quoted and single-quoted XML attributes
  const attrRegex = /([a-zA-Z0-9_:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  let m: RegExpExecArray | null;
  while ((m = attrRegex.exec(attrString)) !== null) {
    attrs[m[1]] = m[2] ?? m[3] ?? '';
  }
  return attrs;
}

function normalizeZipPath(p: string): string {
  return p.replace(/\\/g, '/').replace(/^\/+/, '').toLowerCase();
}

function parse3mfTransform(transformStr?: string): THREE.Matrix4 {
  const mat = new THREE.Matrix4();
  if (!transformStr) return mat;
  const nums = transformStr.trim().split(/\s+/).map(Number);
  if (nums.length !== 12 || nums.some((n) => Number.isNaN(n))) return mat;
  // 3MF stores 4 rows x 3 cols for row-vector multiplication [x y z 1] * M
  mat.set(
    nums[0], nums[3], nums[6], nums[9],
    nums[1], nums[4], nums[7], nums[10],
    nums[2], nums[5], nums[8], nums[11],
    0, 0, 0, 1
  );
  return mat;
}

/**
 * Parses a 16-float row-major 4x4 matrix from Bambu/Orca Metadata/model_settings.config
 * (`<metadata key="matrix" value="m00 m01 m02 tx  m10 m11 m12 ty  m20 m21 m22 tz  0 0 0 1" />`),
 * or a 12-float 3MF transform string.
 */
function parseModelSettingsMatrix(matrixStr?: string): THREE.Matrix4 | undefined {
  if (!matrixStr) return undefined;
  const nums = matrixStr.trim().split(/\s+/).map(Number);
  if (nums.some((n) => !Number.isFinite(n))) return undefined;
  const mat = new THREE.Matrix4();
  if (nums.length === 16) {
    mat.set(
      nums[0], nums[1], nums[2], nums[3],
      nums[4], nums[5], nums[6], nums[7],
      nums[8], nums[9], nums[10], nums[11],
      nums[12], nums[13], nums[14], nums[15]
    );
    return mat;
  }
  if (nums.length === 12) {
    return parse3mfTransform(matrixStr);
  }
  return undefined;
}

function isIdentityMatrix(mat: THREE.Matrix4): boolean {
  const e = mat.elements;
  return (
    Math.abs(e[0] - 1) < 1e-6 && Math.abs(e[4]) < 1e-6 && Math.abs(e[8]) < 1e-6 && Math.abs(e[12]) < 1e-6 &&
    Math.abs(e[1]) < 1e-6 && Math.abs(e[5] - 1) < 1e-6 && Math.abs(e[9]) < 1e-6 && Math.abs(e[13]) < 1e-6 &&
    Math.abs(e[2]) < 1e-6 && Math.abs(e[6]) < 1e-6 && Math.abs(e[10] - 1) < 1e-6 && Math.abs(e[14]) < 1e-6 &&
    Math.abs(e[3]) < 1e-6 && Math.abs(e[7]) < 1e-6 && Math.abs(e[11]) < 1e-6 && Math.abs(e[15] - 1) < 1e-6
  );
}

class Float32Builder {
  data: Float32Array;
  length = 0;
  constructor(initialCap = 1024) {
    this.data = new Float32Array(initialCap);
  }
  push3(a: number, b: number, c: number) {
    if (this.length + 3 > this.data.length) {
      const next = new Float32Array(this.data.length * 2);
      next.set(this.data);
      this.data = next;
    }
    this.data[this.length++] = a;
    this.data[this.length++] = b;
    this.data[this.length++] = c;
  }
  push9(
    a0: number, a1: number, a2: number,
    b0: number, b1: number, b2: number,
    c0: number, c1: number, c2: number
  ) {
    if (this.length + 9 > this.data.length) {
      const next = new Float32Array(Math.max(this.data.length * 2, this.length + 9));
      next.set(this.data);
      this.data = next;
    }
    const d = this.data;
    let l = this.length;
    d[l++] = a0; d[l++] = a1; d[l++] = a2;
    d[l++] = b0; d[l++] = b1; d[l++] = b2;
    d[l++] = c0; d[l++] = c1; d[l++] = c2;
    this.length = l;
  }
  append(other: Float32Array) {
    if (this.length + other.length > this.data.length) {
      const next = new Float32Array(Math.max(this.data.length * 2, this.length + other.length));
      next.set(this.data);
      this.data = next;
    }
    this.data.set(other, this.length);
    this.length += other.length;
  }
  toArray(): Float32Array {
    return this.data.slice(0, this.length);
  }
}

class Uint32Builder {
  data: Uint32Array;
  length = 0;
  constructor(initialCap = 1024) {
    this.data = new Uint32Array(initialCap);
  }
  push3(a: number, b: number, c: number) {
    if (this.length + 3 > this.data.length) {
      const next = new Uint32Array(this.data.length * 2);
      next.set(this.data);
      this.data = next;
    }
    this.data[this.length++] = a;
    this.data[this.length++] = b;
    this.data[this.length++] = c;
  }
  push(v: number) {
    if (this.length >= this.data.length) {
      const next = new Uint32Array(this.data.length * 2);
      next.set(this.data);
      this.data = next;
    }
    this.data[this.length++] = v;
  }
  append(other: Uint32Array) {
    if (this.length + other.length > this.data.length) {
      const next = new Uint32Array(Math.max(this.data.length * 2, this.length + other.length));
      next.set(this.data);
      this.data = next;
    }
    this.data.set(other, this.length);
    this.length += other.length;
  }
  toArray(): Uint32Array {
    return this.data.slice(0, this.length);
  }
}

class Uint8Builder {
  data: Uint8Array;
  length = 0;
  constructor(initialCap = 512) {
    this.data = new Uint8Array(initialCap);
  }
  push(v: number) {
    if (this.length >= this.data.length) {
      const next = new Uint8Array(this.data.length * 2);
      next.set(this.data);
      this.data = next;
    }
    this.data[this.length++] = v;
  }
  append(other: Uint8Array) {
    if (this.length + other.length > this.data.length) {
      const next = new Uint8Array(Math.max(this.data.length * 2, this.length + other.length));
      next.set(this.data);
      this.data = next;
    }
    this.data.set(other, this.length);
    this.length += other.length;
  }
  toArray(): Uint8Array {
    return this.data.slice(0, this.length);
  }
}

/** Finds next XML open tag `<tagName` followed by whitespace, `/`, or `>` (never `<triangles>` for `<triangle`). */
function findNextOpenTag(xml: string, prefix: string, from: number, limit: number): number {
  let pos = from;
  const plen = prefix.length;
  while (pos < limit) {
    const idx = xml.indexOf(prefix, pos);
    if (idx === -1 || idx >= limit) return -1;
    const nextCh = xml.charCodeAt(idx + plen);
    if (
      nextCh === 32 ||
      nextCh === 9 ||
      nextCh === 10 ||
      nextCh === 13 ||
      nextCh === 62 /* '>' */ ||
      nextCh === 47 /* '/' */
    ) {
      return idx;
    }
    pos = idx + plen;
  }
  return -1;
}

let attrValStart = -1;
let attrValEnd = -1;

/**
 * Zero-allocation bounded XML attribute finder strictly within `xml[start..end)`.
 * Never scans past `end`, eliminating O(N^2) full-document scans on dense 3MF meshes.
 */
function findTagAttrValueBounds(
  xml: string,
  start: number,
  end: number,
  attrName: string
): boolean {
  const len = attrName.length;
  if (len === 0 || end - start < len + 3) return false;
  const firstCode = attrName.charCodeAt(0);
  const limit = end - len;

  for (let i = start; i <= limit; i++) {
    if (xml.charCodeAt(i) !== firstCode) continue;
    const prev = i > start ? xml.charCodeAt(i - 1) : 32;
    // Ensure whitespace boundary before attribute name
    if (prev !== 32 && prev !== 9 && prev !== 10 && prev !== 13) continue;

    let match = true;
    for (let k = 1; k < len; k++) {
      if (xml.charCodeAt(i + k) !== attrName.charCodeAt(k)) {
        match = false;
        break;
      }
    }
    if (!match) continue;

    let cur = i + len;
    while (cur < end) {
      const ch = xml.charCodeAt(cur);
      if (ch === 32 || ch === 9 || ch === 10 || ch === 13) cur++;
      else break;
    }
    if (cur >= end || xml.charCodeAt(cur) !== 61 /* '=' */) continue;
    cur++;
    while (cur < end) {
      const ch = xml.charCodeAt(cur);
      if (ch === 32 || ch === 9 || ch === 10 || ch === 13) cur++;
      else break;
    }
    if (cur >= end) return false;
    const quote = xml.charCodeAt(cur);
    if (quote !== 34 && quote !== 39) continue;
    const vStart = cur + 1;
    for (let vEnd = vStart; vEnd < end; vEnd++) {
      if (xml.charCodeAt(vEnd) === quote) {
        attrValStart = vStart;
        attrValEnd = vEnd;
        return true;
      }
    }
    return false;
  }
  return false;
}

/** Fast bounded attribute reader on an XML tag range [start..end) */
function readTagAttr(xml: string, start: number, end: number, attrName: string): string | undefined {
  return findTagAttrValueBounds(xml, start, end, attrName)
    ? xml.slice(attrValStart, attrValEnd)
    : undefined;
}

/** Zero-allocation bounded non-negative integer attribute reader for dense <triangle v1= v2= v3=/> loops */
function readTagIntAttr(xml: string, start: number, end: number, attrName: string): number {
  if (!findTagAttrValueBounds(xml, start, end, attrName)) return -1;
  let val = 0;
  let hasDigit = false;
  for (let cur = attrValStart; cur < attrValEnd; cur++) {
    const c = xml.charCodeAt(cur);
    if (c >= 48 && c <= 57) {
      val = val * 10 + (c - 48);
      hasDigit = true;
    } else if (c !== 32) {
      return -1;
    }
  }
  return hasDigit ? val : -1;
}

interface Parsed3mfComponent {
  objectId: string;
  path?: string;
  transform: THREE.Matrix4;
}

interface Parsed3mfObject {
  id: string;
  name?: string;
  defaultPIndex?: number;
  vertices: Float32Array;
  triVerts: Uint32Array;
  /** 255 = inherit from object; 0..3 = explicit triangle toolhead */
  triToolheads: Uint8Array;
  components: Parsed3mfComponent[];
}

interface Parsed3mfModelDoc {
  path: string;
  unitScale: number;
  materialColors: Map<string, string[]>;
  objects: Map<string, Parsed3mfObject>;
  buildItems: Parsed3mfComponent[];
}

async function parseModelXmlDocument(
  xml: string,
  normalizedPath: string,
  onScanFraction?: (fraction: number, detail: string) => void
): Promise<Parsed3mfModelDoc> {
  const xmlLen = xml.length;
  const largeXml = xmlLen > 4_000_000;
  let unitScale = 1.0;
  const modelStart = findNextOpenTag(xml, '<model', 0, xmlLen);
  if (modelStart !== -1) {
    const modelEnd = xml.indexOf('>', modelStart);
    if (modelEnd !== -1) {
      const unit = readTagAttr(xml, modelStart, modelEnd, 'unit')?.toLowerCase().trim();
      if (unit === 'centimeter') unitScale = 10;
      else if (unit === 'meter') unitScale = 1000;
      else if (unit === 'inch') unitScale = 25.4;
      else if (unit === 'micron') unitScale = 0.001;
    }
  }

  // Parse <basematerials> and <m:colorgroup> palettes (bounded before first <object> when possible)
  const materialColors = new Map<string, string[]>();
  const firstObjPos = findNextOpenTag(xml, '<object', 0, xmlLen);
  const headerSlice = firstObjPos > 0 ? xml.slice(0, firstObjPos) : xml;
  if (
    headerSlice.indexOf('<basematerials') !== -1 ||
    headerSlice.indexOf('colorgroup') !== -1
  ) {
    const matGroupRegex = /<(?:basematerials|m:colorgroup|colorgroup)\b([^>]*)>([\s\S]*?)<\/(?:basematerials|m:colorgroup|colorgroup)>/gi;
    let mgm: RegExpExecArray | null;
    while ((mgm = matGroupRegex.exec(headerSlice)) !== null) {
      const gAttrs = parseAttributes(mgm[1]);
      const gid = gAttrs.id ?? '1';
      const colors: string[] = [];
      const entryRegex = /<(?:base|m:color|color)\b([^>]*)\/?>/gi;
      let em: RegExpExecArray | null;
      while ((em = entryRegex.exec(mgm[2])) !== null) {
        const ea = parseAttributes(em[1]);
        const rawColor = ea.displaycolor || ea.color;
        if (rawColor && rawColor.startsWith('#')) {
          colors.push(rawColor.slice(0, 7));
        }
      }
      if (colors.length > 0) {
        materialColors.set(gid, colors);
      }
    }
  }

  // Stream-scan all <object ...> ... </object> blocks without regex backtracking or per-tri JS objects
  const objects = new Map<string, Parsed3mfObject>();
  let searchPos = 0;
  while (true) {
    const objOpen = findNextOpenTag(xml, '<object', searchPos, xmlLen);
    if (objOpen === -1) break;
    const objTagEnd = xml.indexOf('>', objOpen);
    if (objTagEnd === -1) break;
    if (xml.charCodeAt(objTagEnd - 1) === 47 /* '/' */) {
      searchPos = objTagEnd + 1;
      continue;
    }
    const objClose = xml.indexOf('</object>', objTagEnd);
    if (objClose === -1) {
      searchPos = objTagEnd + 1;
      continue;
    }

    const id = readTagAttr(xml, objOpen, objTagEnd, 'id') ?? '';
    const objName = readTagAttr(xml, objOpen, objTagEnd, 'name')?.trim() || undefined;
    const pindexStr = readTagAttr(xml, objOpen, objTagEnd, 'pindex');
    const parsedPIndex = pindexStr !== undefined ? parseInt(pindexStr, 10) : undefined;

    if (id) {
      const vertsOpen = xml.indexOf('<vertices', objTagEnd);
      const hasVerts = vertsOpen !== -1 && vertsOpen < objClose;
      const vertsEnd = hasVerts ? xml.indexOf('</vertices>', vertsOpen) : -1;
      const vertsLimit = vertsEnd !== -1 && vertsEnd < objClose ? vertsEnd : objClose;

      const vertsBuilder = new Float32Builder(hasVerts ? 8192 : 16);
      if (hasVerts) {
        let cur = vertsOpen;
        let vCounter = 0;
        while (cur < vertsLimit) {
          const vOpen = findNextOpenTag(xml, '<vertex', cur, vertsLimit);
          if (vOpen === -1) break;
          const vEnd = xml.indexOf('>', vOpen);
          if (vEnd === -1 || vEnd > vertsLimit) break;
          const xStr = readTagAttr(xml, vOpen, vEnd, 'x');
          const yStr = readTagAttr(xml, vOpen, vEnd, 'y');
          const zStr = readTagAttr(xml, vOpen, vEnd, 'z');
          vertsBuilder.push3(
            (xStr ? parseFloat(xStr) : 0) * unitScale,
            (yStr ? parseFloat(yStr) : 0) * unitScale,
            (zStr ? parseFloat(zStr) : 0) * unitScale
          );
          cur = vEnd + 1;
          vCounter++;
          if (largeXml && (vCounter & 0x1ffff) === 0) {
            onScanFraction?.(
              Math.min(0.45, (cur / Math.max(1, xmlLen)) * 0.9),
              `Parsing vertices (${vCounter.toLocaleString()})...`
            );
            await yieldToEventLoop();
          }
        }
      }

      const vertices = vertsBuilder.toArray();
      const vertCount = Math.floor(vertices.length / 3);
      const trisOpen = xml.indexOf('<triangles', objTagEnd);
      const hasTris = trisOpen !== -1 && trisOpen < objClose;
      const trisEnd = hasTris ? xml.indexOf('</triangles>', trisOpen) : -1;
      const trisLimit = trisEnd !== -1 && trisEnd < objClose ? trisEnd : objClose;

      const triVertsBuilder = new Uint32Builder(hasTris ? 8192 : 16);
      const triThBuilder = new Uint8Builder(hasTris ? 4096 : 16);

      if (hasTris) {
        const paintProbe = xml.indexOf('paint_color', trisOpen);
        const hasPaintAttr = paintProbe !== -1 && paintProbe < trisLimit;
        const mmuProbe = xml.indexOf('mmu_segmentation', trisOpen);
        const hasMmuAttr = mmuProbe !== -1 && mmuProbe < trisLimit;
        const p1Probe = xml.indexOf('p1=', trisOpen);
        const hasP1Attr = p1Probe !== -1 && p1Probe < trisLimit;

        let cur = trisOpen;
        let tCounter = 0;
        while (cur < trisLimit) {
          const tOpen = findNextOpenTag(xml, '<triangle', cur, trisLimit);
          if (tOpen === -1) break;
          const tEnd = xml.indexOf('>', tOpen);
          if (tEnd === -1 || tEnd > trisLimit) break;

          const v1 = readTagIntAttr(xml, tOpen, tEnd, 'v1');
          const v2 = readTagIntAttr(xml, tOpen, tEnd, 'v2');
          const v3 = readTagIntAttr(xml, tOpen, tEnd, 'v3');

          if (v1 >= 0 && v2 >= 0 && v3 >= 0 && v1 < vertCount && v2 < vertCount && v3 < vertCount) {
            triVertsBuilder.push3(v1, v2, v3);
            let th = 255;
            if (hasPaintAttr || hasMmuAttr) {
              const paint =
                (hasPaintAttr ? readTagAttr(xml, tOpen, tEnd, 'paint_color') : undefined) ??
                (hasMmuAttr ? readTagAttr(xml, tOpen, tEnd, 'slic3rpe:mmu_segmentation') : undefined);
              if (paint) {
                th = decodePaintColorHex(paint);
              } else if (hasP1Attr) {
                const p1 = readTagIntAttr(xml, tOpen, tEnd, 'p1');
                if (p1 >= 0) th = p1 % 4;
              }
            } else if (hasP1Attr) {
              const p1 = readTagIntAttr(xml, tOpen, tEnd, 'p1');
              if (p1 >= 0) th = p1 % 4;
            }
            triThBuilder.push(th);
          }
          cur = tEnd + 1;
          tCounter++;
          if (largeXml && (tCounter & 0x1ffff) === 0) {
            onScanFraction?.(
              Math.min(0.98, 0.45 + (cur / Math.max(1, xmlLen)) * 0.55),
              `Parsing triangles (${tCounter.toLocaleString()})...`
            );
            await yieldToEventLoop();
          }
        }
      }

      const components: Parsed3mfComponent[] = [];
      const compProbe = xml.indexOf('<component', objTagEnd);
      if (compProbe !== -1 && compProbe < objClose) {
        let cur = compProbe;
        while (cur < objClose) {
          const cOpen = findNextOpenTag(xml, '<component', cur, objClose);
          if (cOpen === -1) break;
          const cEnd = xml.indexOf('>', cOpen);
          if (cEnd === -1 || cEnd > objClose) break;
          const objId = readTagAttr(xml, cOpen, cEnd, 'objectid');
          if (objId) {
            const compPath =
              readTagAttr(xml, cOpen, cEnd, 'p:path') ?? readTagAttr(xml, cOpen, cEnd, 'path');
            const trStr = readTagAttr(xml, cOpen, cEnd, 'transform');
            components.push({
              objectId: objId,
              path: compPath ? normalizeZipPath(compPath) : undefined,
              transform: parse3mfTransform(trStr),
            });
          }
          cur = cEnd + 1;
        }
      }

      objects.set(id, {
        id,
        name: objName,
        defaultPIndex:
          parsedPIndex !== undefined && !Number.isNaN(parsedPIndex) ? parsedPIndex : undefined,
        vertices,
        triVerts: triVertsBuilder.toArray(),
        triToolheads: triThBuilder.toArray(),
        components,
      });
    }

    searchPos = objClose + 9;
  }

  // Parse <build><item .../></build>
  const buildItems: Parsed3mfComponent[] = [];
  const buildOpen = findNextOpenTag(xml, '<build', 0, xmlLen);
  if (buildOpen !== -1) {
    const buildClose = xml.indexOf('</build>', buildOpen);
    const limit = buildClose !== -1 ? buildClose : xmlLen;
    let cur = buildOpen;
    while (cur < limit) {
      const iOpen = findNextOpenTag(xml, '<item', cur, limit);
      if (iOpen === -1) break;
      const iEnd = xml.indexOf('>', iOpen);
      if (iEnd === -1 || iEnd > limit) break;
      const objId = readTagAttr(xml, iOpen, iEnd, 'objectid');
      if (objId) {
        const itemPath =
          readTagAttr(xml, iOpen, iEnd, 'p:path') ?? readTagAttr(xml, iOpen, iEnd, 'path');
        const trStr = readTagAttr(xml, iOpen, iEnd, 'transform');
        buildItems.push({
          objectId: objId,
          path: itemPath ? normalizeZipPath(itemPath) : undefined,
          transform: parse3mfTransform(trStr),
        });
      }
      cur = iEnd + 1;
    }
  }

  return {
    path: normalizedPath,
    unitScale,
    materialColors,
    objects,
    buildItems,
  };
}

const STREAM_MODEL_XML_THRESHOLD_BYTES = 128 * 1024 * 1024; // 128 MB

/**
 * Streaming chunked parser for very large 3MF .model entries (> 128 MB uncompressed XML,
 * including > 512 MB files that exceed V8's maximum JS string length).
 * Decodes `bytes` in tag-aligned UTF-8 slices so no single JS string ever exceeds ~16 MB.
 */
export async function parseModelXmlBytes(
  bytes: Uint8Array,
  normalizedPath: string,
  onScanFraction?: (fraction: number, detail: string) => void,
  chunkBytes: number = 16 * 1024 * 1024
): Promise<Parsed3mfModelDoc> {
  const totalBytes = bytes.byteLength;
  const decoder = new TextDecoder('utf-8');

  let unitScale = 1.0;
  const materialColors = new Map<string, string[]>();
  const objects = new Map<string, Parsed3mfObject>();
  const buildItems: Parsed3mfComponent[] = [];

  let activeMatGroupId: string | null = null;
  let inBuild = false;
  let curObj: {
    id: string;
    name?: string;
    defaultPIndex?: number;
    vertsBuilder: Float32Builder;
    triVertsBuilder: Uint32Builder;
    triThBuilder: Uint8Builder;
    components: Parsed3mfComponent[];
    vertCount: number;
  } | null = null;

  let vTotal = 0;
  let tTotal = 0;
  let offset = 0;

  while (offset < totalBytes) {
    let end = Math.min(totalBytes, offset + chunkBytes);
    if (end < totalBytes) {
      // Advance to the next '>' (0x3E) byte so we never split an XML tag across chunks
      while (end < totalBytes && bytes[end] !== 0x3e) {
        end++;
      }
      if (end < totalBytes) end++; // include '>'
    }

    const chunk = decoder.decode(bytes.subarray(offset, end));
    const cLen = chunk.length;
    let pos = 0;

    while (pos < cLen) {
      const lt = chunk.indexOf('<', pos);
      if (lt === -1) break;
      const gt = chunk.indexOf('>', lt + 1);
      if (gt === -1) break;

      const c1 = chunk.charCodeAt(lt + 1);
      // Hot path: <triangle ... /> or <vertex ... />
      if (c1 === 116 /* 't' */ || c1 === 84 /* 'T' */) {
        if (
          curObj &&
          chunk.charCodeAt(lt + 2) === 114 /* 'r' */ &&
          chunk.slice(lt + 1, lt + 9).toLowerCase() === 'triangle' &&
          (chunk.charCodeAt(lt + 9) === 32 || chunk.charCodeAt(lt + 9) === 9)
        ) {
          if (curObj.vertCount === 0) {
            curObj.vertCount = Math.floor(curObj.vertsBuilder.length / 3);
          }
          const v1 = readTagIntAttr(chunk, lt, gt, 'v1');
          const v2 = readTagIntAttr(chunk, lt, gt, 'v2');
          const v3 = readTagIntAttr(chunk, lt, gt, 'v3');
          if (
            v1 >= 0 &&
            v2 >= 0 &&
            v3 >= 0 &&
            v1 < curObj.vertCount &&
            v2 < curObj.vertCount &&
            v3 < curObj.vertCount
          ) {
            curObj.triVertsBuilder.push3(v1, v2, v3);
            let th = 255;
            const paint =
              readTagAttr(chunk, lt, gt, 'paint_color') ??
              readTagAttr(chunk, lt, gt, 'slic3rpe:mmu_segmentation');
            if (paint) {
              th = decodePaintColorHex(paint);
            } else {
              const p1 = readTagIntAttr(chunk, lt, gt, 'p1');
              if (p1 >= 0) th = p1 % 4;
            }
            curObj.triThBuilder.push(th);
            tTotal++;
          }
        }
      } else if (c1 === 118 /* 'v' */ || c1 === 86 /* 'V' */) {
        if (
          curObj &&
          chunk.charCodeAt(lt + 2) === 101 /* 'e' */ &&
          chunk.slice(lt + 1, lt + 7).toLowerCase() === 'vertex' &&
          (chunk.charCodeAt(lt + 7) === 32 || chunk.charCodeAt(lt + 7) === 9)
        ) {
          const xStr = readTagAttr(chunk, lt, gt, 'x');
          const yStr = readTagAttr(chunk, lt, gt, 'y');
          const zStr = readTagAttr(chunk, lt, gt, 'z');
          curObj.vertsBuilder.push3(
            (xStr ? parseFloat(xStr) : 0) * unitScale,
            (yStr ? parseFloat(yStr) : 0) * unitScale,
            (zStr ? parseFloat(zStr) : 0) * unitScale
          );
          vTotal++;
        }
      } else if (c1 === 47 /* '/' closing tag */) {
        let nameEnd = lt + 2;
        while (nameEnd < gt && chunk.charCodeAt(nameEnd) > 32) nameEnd++;
        const closeName = chunk.slice(lt + 2, nameEnd).toLowerCase();
        if (closeName === 'object' && curObj) {
          objects.set(curObj.id, {
            id: curObj.id,
            name: curObj.name,
            defaultPIndex: curObj.defaultPIndex,
            vertices: curObj.vertsBuilder.toArray(),
            triVerts: curObj.triVertsBuilder.toArray(),
            triToolheads: curObj.triThBuilder.toArray(),
            components: curObj.components,
          });
          curObj = null;
        } else if (
          closeName === 'basematerials' ||
          closeName === 'm:colorgroup' ||
          closeName === 'colorgroup'
        ) {
          activeMatGroupId = null;
        } else if (closeName === 'build') {
          inBuild = false;
        }
      } else if (c1 !== 63 /* '?' */ && c1 !== 33 /* '!' */) {
        let nameEnd = lt + 1;
        while (nameEnd < gt && chunk.charCodeAt(nameEnd) > 32 && chunk.charCodeAt(nameEnd) !== 47) {
          nameEnd++;
        }
        const tagName = chunk.slice(lt + 1, nameEnd).toLowerCase();
        const selfClosing = chunk.charCodeAt(gt - 1) === 47;

        if (tagName === 'model') {
          const unit = readTagAttr(chunk, lt, gt, 'unit')?.toLowerCase().trim();
          if (unit === 'centimeter') unitScale = 10;
          else if (unit === 'meter') unitScale = 1000;
          else if (unit === 'inch') unitScale = 25.4;
          else if (unit === 'micron') unitScale = 0.001;
        } else if (
          tagName === 'basematerials' ||
          tagName === 'm:colorgroup' ||
          tagName === 'colorgroup'
        ) {
          if (!selfClosing) {
            activeMatGroupId = readTagAttr(chunk, lt, gt, 'id') ?? '1';
          }
        } else if (
          activeMatGroupId !== null &&
          (tagName === 'base' || tagName === 'm:color' || tagName === 'color')
        ) {
          const rawColor =
            readTagAttr(chunk, lt, gt, 'displaycolor') ?? readTagAttr(chunk, lt, gt, 'color');
          if (rawColor && rawColor.startsWith('#')) {
            let list = materialColors.get(activeMatGroupId);
            if (!list) {
              list = [];
              materialColors.set(activeMatGroupId, list);
            }
            list.push(rawColor.slice(0, 7));
          }
        } else if (tagName === 'object' && !selfClosing) {
          const id = readTagAttr(chunk, lt, gt, 'id') ?? '';
          if (id) {
            const objName = readTagAttr(chunk, lt, gt, 'name')?.trim() || undefined;
            const pindexStr = readTagAttr(chunk, lt, gt, 'pindex');
            const parsedPIndex = pindexStr !== undefined ? parseInt(pindexStr, 10) : undefined;
            curObj = {
              id,
              name: objName,
              defaultPIndex:
                parsedPIndex !== undefined && !Number.isNaN(parsedPIndex)
                  ? parsedPIndex
                  : undefined,
              vertsBuilder: new Float32Builder(8192),
              triVertsBuilder: new Uint32Builder(8192),
              triThBuilder: new Uint8Builder(4096),
              components: [],
              vertCount: 0,
            };
          }
        } else if (tagName === 'component' && curObj) {
          const objId = readTagAttr(chunk, lt, gt, 'objectid');
          if (objId) {
            const compPath =
              readTagAttr(chunk, lt, gt, 'p:path') ?? readTagAttr(chunk, lt, gt, 'path');
            const trStr = readTagAttr(chunk, lt, gt, 'transform');
            curObj.components.push({
              objectId: objId,
              path: compPath ? normalizeZipPath(compPath) : undefined,
              transform: parse3mfTransform(trStr),
            });
          }
        } else if (tagName === 'build' && !selfClosing) {
          inBuild = true;
        } else if (tagName === 'item' && inBuild) {
          const objId = readTagAttr(chunk, lt, gt, 'objectid');
          if (objId) {
            const itemPath =
              readTagAttr(chunk, lt, gt, 'p:path') ?? readTagAttr(chunk, lt, gt, 'path');
            const trStr = readTagAttr(chunk, lt, gt, 'transform');
            buildItems.push({
              objectId: objId,
              path: itemPath ? normalizeZipPath(itemPath) : undefined,
              transform: parse3mfTransform(trStr),
            });
          }
        }
      }

      pos = gt + 1;
    }

    offset = end;
    onScanFraction?.(
      Math.min(0.98, offset / Math.max(1, totalBytes)),
      tTotal > 0
        ? `Parsing triangles (${tTotal.toLocaleString()})...`
        : `Parsing vertices (${vTotal.toLocaleString()})...`
    );
    await yieldToEventLoop();
  }

  return {
    path: normalizedPath,
    unitScale,
    materialColors,
    objects,
    buildItems,
  };
}

const NON_SOLID_PART_SUBTYPES = new Set([
  'modifier_part',
  'support_blocker',
  'support_enforcer',
  'parameter_modifier',
]);

async function applyNegativeSubtractions(
  posMesh: EditableMeshData,
  negPositions: Float32Array,
  negToolheads: Uint8Array
): Promise<EditableMeshData> {
  if (negPositions.length < 9 || posMesh.positions.length < 9) {
    return posMesh;
  }
  const negMesh: EditableMeshData = {
    name: `${posMesh.name}_negative`,
    positions: negPositions,
    faceToolheads: negToolheads,
  };
  try {
    const subtracted = await runManifoldBoolean(posMesh, negMesh, 'subtract', posMesh.name);
    if (subtracted.positions.length >= 9) {
      return subtracted;
    }
  } catch (err) {
    console.warn('3MF negative_part subtraction failed; keeping positive geometry:', err);
  }
  return posMesh;
}

export interface Parsed3MFPlate {
  id: string;
  name: string;
  mesh: EditableMeshData;
  triangleCount: number;
  thumbnailDataUrl?: string;
}

export interface Parsed3MFResult {
  mesh: EditableMeshData;
  plates: Parsed3MFPlate[];
  extractedColors: string[];
  extractedFilaments: string[];
  extractedPrintSettings?: Imported3MFPrintSettings;
}

/**
 * Parses a .3mf archive with full support for:
 * - 3MF Core Specification (<mesh>, <basematerials>, <m:colorgroup>, <build><item transform>)
 * - 3MF Production Extension (<components><component p:path="/3D/Objects/*.model" ...>)
 * - Bambu Studio / OrcaSlicer / PrusaSlicer (paint_color, slic3rpe:mmu_segmentation,
 *   Metadata/model_settings.config extruder mapping, Metadata/project_settings.config filament_colour)
 */
export async function parse3MF(
  buffer: ArrayBuffer,
  fallbackName: string = 'Imported 3MF',
  onProgress?: (percent: number, stage: string) => void
): Promise<Parsed3MFResult> {
  onProgress?.(4, 'Opening .3mf archive...');
  const zip = await JSZip.loadAsync(buffer);

  // Map normalized paths -> ZipObject
  const zipByNormPath = new Map<string, JSZip.JSZipObject>();
  for (const [rawPath, fileObj] of Object.entries(zip.files)) {
    if (!fileObj.dir) {
      zipByNormPath.set(normalizeZipPath(rawPath), fileObj);
    }
  }

  // Parse every .model file in the archive (yielding on large files so UI stays responsive)
  const modelEntries = Array.from(zipByNormPath.entries()).filter(([normPath]) =>
    normPath.endsWith('.model')
  );
  const modelDocs = new Map<string, Parsed3mfModelDoc>();
  for (let mi = 0; mi < modelEntries.length; mi++) {
    const [normPath, fileObj] = modelEntries[mi];
    const basePct = 10 + Math.round((mi / Math.max(1, modelEntries.length)) * 45);
    const spanPct = Math.max(5, Math.round(45 / Math.max(1, modelEntries.length)));
    onProgress?.(basePct, `Extracting ${normPath.split('/').pop() ?? normPath}...`);
    const bytes = await fileObj.async('uint8array');
    const doc =
      bytes.byteLength > STREAM_MODEL_XML_THRESHOLD_BYTES
        ? await parseModelXmlBytes(bytes, normPath, (frac, detail) => {
            onProgress?.(Math.min(55, basePct + Math.round(frac * spanPct)), detail);
          })
        : await parseModelXmlDocument(new TextDecoder('utf-8').decode(bytes), normPath, (frac, detail) => {
            onProgress?.(Math.min(55, basePct + Math.round(frac * spanPct)), detail);
          });
    modelDocs.set(normPath, doc);
    if (bytes.byteLength > 1_000_000) {
      await yieldToEventLoop();
    }
  }
  onProgress?.(56, 'Assembling 3MF plates & settings...');

  if (modelDocs.size === 0) {
    throw new Error('No .model geometry file found inside .3mf archive.');
  }

  // Locate primary .model via _rels/.rels or 3d/3dmodel.model
  let rootModelPath = modelDocs.has('3d/3dmodel.model')
    ? '3d/3dmodel.model'
    : Array.from(modelDocs.keys())[0];

  const relsFile = zipByNormPath.get('_rels/.rels');
  if (relsFile) {
    const relsXml = await relsFile.async('string');
    const relRegex = /<Relationship\b([^>]*)\/?>/gi;
    let rm: RegExpExecArray | null;
    while ((rm = relRegex.exec(relsXml)) !== null) {
      const ra = parseAttributes(rm[1]);
      if (ra.Target && ra.Target.toLowerCase().endsWith('.model')) {
        const cand = normalizeZipPath(ra.Target);
        if (modelDocs.has(cand)) {
          rootModelPath = cand;
          break;
        }
      }
    }
  }

  // Parse Bambu / Orca Metadata/project_settings.config (or PrusaSlicer Slic3r_PE.config) & Metadata/model_settings.config
  const extractedColors: string[] = [];
  const extractedFilaments: string[] = [];
  let rawProjectSettings: Record<string, unknown> | undefined;
  const extractedObjectOverrides: Record<string, string> = {};
  let sourceApplication: string | undefined;

  const rootZipFile = zipByNormPath.get(rootModelPath);
  if (rootZipFile) {
    try {
      const rootBytes = await rootZipFile.async('uint8array');
      const rootHead = new TextDecoder('utf-8').decode(rootBytes.subarray(0, 8192));
      const appMatch = /<metadata\s+name=["']Application["'][^>]*>([^<]+)<\/metadata>/i.exec(rootHead);
      if (appMatch) sourceApplication = appMatch[1].trim();
    } catch {
      // ignore metadata header errors
    }
  }

  const projectSettingsFile = zipByNormPath.get('metadata/project_settings.config');
  if (projectSettingsFile) {
    try {
      const jsonText = (await projectSettingsFile.async('string')).replace(/^\uFEFF/, '');
      const json = JSON.parse(jsonText);
      if (json && typeof json === 'object' && !Array.isArray(json)) {
        rawProjectSettings = json as Record<string, unknown>;
        if (Array.isArray(json.filament_colour)) {
          for (const c of json.filament_colour) {
            if (typeof c === 'string' && c.startsWith('#') && extractedColors.length < 4) {
              extractedColors.push(c.slice(0, 7));
            }
          }
        }
        if (Array.isArray(json.filament_type)) {
          for (const ft of json.filament_type) {
            if (typeof ft === 'string' && extractedFilaments.length < 4) {
              extractedFilaments.push(ft.trim().toUpperCase());
            }
          }
        }
      }
    } catch {
      // Ignore non-JSON project settings
    }
  } else {
    const slic3rIniFile = zipByNormPath.get('metadata/slic3r_pe.config');
    if (slic3rIniFile) {
      try {
        const parsedIni = parseSlic3rPeIniSettings(await slic3rIniFile.async('string'));
        if (Object.keys(parsedIni).length > 0) {
          rawProjectSettings = parsedIni;
        }
      } catch {
        // Ignore unreadable ini
      }
    }
  }

  // Fallback to Metadata/slice_info.config <filament color="..." type="..."/> if colors/types were absent
  if (extractedColors.length === 0 || extractedFilaments.length === 0) {
    const sliceInfoFile = zipByNormPath.get('metadata/slice_info.config');
    if (sliceInfoFile) {
      try {
        const sliceXml = await sliceInfoFile.async('string');
        const filRegex = /<filament\b([^>]*)\/?>/gi;
        let fm: RegExpExecArray | null;
        while ((fm = filRegex.exec(sliceXml)) !== null) {
          const fa = parseAttributes(fm[1]);
          if (extractedColors.length < 4 && fa.color && fa.color.startsWith('#')) {
            extractedColors.push(fa.color.slice(0, 7));
          }
          if (extractedFilaments.length < 4 && fa.type && fa.type.trim()) {
            extractedFilaments.push(fa.type.trim().toUpperCase());
          }
        }
      } catch {
        // Ignore unreadable slice_info
      }
    }
  }

  // Map object/part IDs -> 0-based toolhead, part/object transform matrices, and <plate> layouts
  interface ConfigPlateDef {
    platerId: string;
    platerName: string;
    instances: Array<{ objectId: string; instanceId: number }>;
  }
  const configPlates: ConfigPlateDef[] = [];
  const partExtruderMap = new Map<string, ToolheadId>();
  const partNameMap = new Map<string, string>();
  const scopedPartNameMap = new Map<string, string>();
  const partSubtypeMap = new Map<string, string>();
  const conflictingSubtypePartIds = new Set<string>();
  const scopedPartSubtypeMap = new Map<string, string>();
  const partMatrixMap = new Map<string, THREE.Matrix4>();
  const scopedPartMatrixMap = new Map<string, THREE.Matrix4>();
  const singleLeafMatrixByObjId = new Map<string, THREE.Matrix4>();
  const assembleTransformMap = new Map<string, THREE.Matrix4>();

  const readMetadataMap = (chunk: string): Record<string, string> => {
    const out: Record<string, string> = {};
    const metaRegex = /<metadata\b([^>]*)\/?>/gi;
    let mm: RegExpExecArray | null;
    while ((mm = metaRegex.exec(chunk)) !== null) {
      const attrs = parseAttributes(mm[1]);
      if (attrs.key && attrs.value !== undefined) {
        out[attrs.key.toLowerCase()] = attrs.value;
      }
    }
    return out;
  };

  const modelSettingsFile = zipByNormPath.get('metadata/model_settings.config');
  if (modelSettingsFile) {
    const msXml = await modelSettingsFile.async('string');

    // Parse <object id="..."> blocks along with their nested <part id="..."> metadata
    const objectBlockRegex = /<object\b([^>]*)>([\s\S]*?)<\/object>/gi;
    let obm: RegExpExecArray | null;
    while ((obm = objectBlockRegex.exec(msXml)) !== null) {
      const oa = parseAttributes(obm[1]);
      const objId = oa.id;
      const objBody = obm[2];

      const firstPartIdx = objBody.search(/<part\b/i);
      const objHeader = firstPartIdx === -1 ? objBody : objBody.slice(0, firstPartIdx);
      const objMeta = readMetadataMap(objHeader);
      for (const [mk, mv] of Object.entries(objMeta)) {
        if (isAllowedObjectOverrideKey(mk) && mv !== '') {
          extractedObjectOverrides[mk] = mv;
        }
      }
      if (objId && objMeta.extruder) {
        const extNum = Math.max(1, parseInt(objMeta.extruder, 10));
        if (!Number.isNaN(extNum)) {
          partExtruderMap.set(objId, ((extNum - 1) % 4) as ToolheadId);
        }
      }
      if (objId && objMeta.name && objMeta.name.trim()) {
        partNameMap.set(objId, objMeta.name.trim());
      }
      if (objId && objMeta.matrix) {
        const parsedMat = parseModelSettingsMatrix(objMeta.matrix);
        if (parsedMat && !isIdentityMatrix(parsedMat)) {
          partMatrixMap.set(objId, parsedMat);
        }
      }

      const partMatricesInObj: THREE.Matrix4[] = [];
      const partRegex = /<part\b([^>]*)>([\s\S]*?)<\/part>/gi;
      let pm: RegExpExecArray | null;
      while ((pm = partRegex.exec(objBody)) !== null) {
        const pa = parseAttributes(pm[1]);
        const pMeta = readMetadataMap(pm[2]);
        for (const [mk, mv] of Object.entries(pMeta)) {
          if (isAllowedObjectOverrideKey(mk) && mv !== '' && !(mk in extractedObjectOverrides)) {
            extractedObjectOverrides[mk] = mv;
          }
        }
        const rawSubtype = (pa.subtype ?? pMeta.subtype)?.trim().toLowerCase();
        if (pa.id && rawSubtype) {
          if (objId) {
            scopedPartSubtypeMap.set(`${objId}:${pa.id}`, rawSubtype);
          }
          if (!conflictingSubtypePartIds.has(pa.id)) {
            const existing = partSubtypeMap.get(pa.id);
            if (existing && existing !== rawSubtype) {
              partSubtypeMap.delete(pa.id);
              conflictingSubtypePartIds.add(pa.id);
            } else {
              partSubtypeMap.set(pa.id, rawSubtype);
            }
          }
        }
        if (pa.id && pMeta.extruder) {
          const extNum = Math.max(1, parseInt(pMeta.extruder, 10));
          if (!Number.isNaN(extNum)) {
            partExtruderMap.set(pa.id, ((extNum - 1) % 4) as ToolheadId);
          }
        }
        if (pa.id && pMeta.name && pMeta.name.trim()) {
          const cleanName = pMeta.name.trim();
          partNameMap.set(pa.id, cleanName);
          if (objId) {
            scopedPartNameMap.set(`${objId}:${pa.id}`, cleanName);
          }
        }
        if (pMeta.matrix) {
          const parsedMat = parseModelSettingsMatrix(pMeta.matrix);
          if (parsedMat && !isIdentityMatrix(parsedMat)) {
            partMatricesInObj.push(parsedMat);
            if (pa.id) {
              partMatrixMap.set(pa.id, parsedMat);
              if (objId) {
                scopedPartMatrixMap.set(`${objId}:${pa.id}`, parsedMat);
              }
            }
          }
        }
      }
      if (objId && partMatricesInObj.length === 1 && !partMatrixMap.has(objId)) {
        singleLeafMatrixByObjId.set(objId, partMatricesInObj[0]);
      }
    }

    // Parse <assemble_item object_id="..." instance_id="..." transform="..." />
    const assembleItemRegex = /<assemble_item\b([^>]*)\/?>/gi;
    let aim: RegExpExecArray | null;
    while ((aim = assembleItemRegex.exec(msXml)) !== null) {
      const aa = parseAttributes(aim[1]);
      if (aa.object_id && aa.transform) {
        const mat = parseModelSettingsMatrix(aa.transform);
        if (mat && !isIdentityMatrix(mat)) {
          const instId = aa.instance_id ?? '0';
          assembleTransformMap.set(`${aa.object_id}:${instId}`, mat);
        }
      }
    }

    // Parse <plate> blocks (Bambu Studio / OrcaSlicer multi-plate layout)
    const plateRegex = /<plate\b[^>]*>([\s\S]*?)<\/plate>/gi;
    let plm: RegExpExecArray | null;
    let plateIdx = 1;
    while ((plm = plateRegex.exec(msXml)) !== null) {
      const pBody = plm[1];
      const firstInstIdx = pBody.search(/<model_instance\b/i);
      const plateHeader = firstInstIdx === -1 ? pBody : pBody.slice(0, firstInstIdx);
      const plateMeta = readMetadataMap(plateHeader);
      const platerId = plateMeta.plater_id || String(plateIdx);
      const platerName = plateMeta.plater_name?.trim() || `Plate ${platerId}`;

      const instances: Array<{ objectId: string; instanceId: number }> = [];
      const instRegex = /<model_instance\b[^>]*>([\s\S]*?)<\/model_instance>/gi;
      let inm: RegExpExecArray | null;
      while ((inm = instRegex.exec(pBody)) !== null) {
        const instMeta = readMetadataMap(inm[1]);
        if (instMeta.object_id) {
          const instNum = instMeta.instance_id ? parseInt(instMeta.instance_id, 10) : 0;
          instances.push({
            objectId: instMeta.object_id,
            instanceId: Number.isNaN(instNum) ? 0 : instNum,
          });
        }
      }
      if (instances.length > 0) {
        configPlates.push({ platerId, platerName, instances });
      }
      plateIdx++;
    }
  }

  // Gather material colors from .model documents if not already populated from project_settings
  if (extractedColors.length === 0) {
    for (const doc of modelDocs.values()) {
      for (const palette of doc.materialColors.values()) {
        for (const c of palette) {
          if (extractedColors.length < 4) extractedColors.push(c);
        }
      }
    }
  }

  const resolveItemTransform = (
    objectId: string,
    instanceId: number,
    itemTransform?: THREE.Matrix4
  ): THREE.Matrix4 => {
    if (itemTransform && !isIdentityMatrix(itemTransform)) return itemTransform;
    return (
      assembleTransformMap.get(`${objectId}:${instanceId}`) ??
      assembleTransformMap.get(`${objectId}:0`) ??
      itemTransform ??
      new THREE.Matrix4()
    );
  };

  const emitObjectIntoBuffers = (
    doc: Parsed3mfModelDoc,
    obj: Parsed3mfObject,
    worldMatrix: THREE.Matrix4,
    inheritedToolhead: ToolheadId,
    posOut: Float32Builder,
    thOut: Uint8Builder,
    partOut: Uint32Builder,
    nextPartIdRef: { value: number },
    depth: number = 0,
    componentTransformApplied: boolean = false,
    partNamesOut?: Record<number, string>,
    inheritedName?: string,
    negPosOut?: Float32Builder,
    negThOut?: Uint8Builder,
    inheritedSubtype?: string
  ) => {
    if (depth > 16) return;

    const effectiveSubtype =
      inheritedSubtype ?? partSubtypeMap.get(obj.id) ?? 'normal_part';
    if (NON_SOLID_PART_SUBTYPES.has(effectiveSubtype)) {
      return;
    }
    const isNegative = effectiveSubtype === 'negative_part';

    const objToolhead: ToolheadId =
      partExtruderMap.get(obj.id) ??
      (obj.defaultPIndex !== undefined
        ? ((obj.defaultPIndex % 4) as ToolheadId)
        : inheritedToolhead);

    const triCount = Math.floor(obj.triVerts.length / 3);
    if (triCount > 0 && obj.vertices.length >= 9 && (!isNegative || negPosOut)) {
      const partId = isNegative ? 0 : nextPartIdRef.value++;
      const resolvedName = (inheritedName ?? partNameMap.get(obj.id) ?? obj.name)?.trim();
      if (!isNegative && partNamesOut && resolvedName) {
        partNamesOut[partId] = resolvedName;
      }
      let leafMatrix = worldMatrix;
      if (!componentTransformApplied) {
        const partMat = partMatrixMap.get(obj.id) ?? singleLeafMatrixByObjId.get(obj.id);
        if (partMat) {
          leafMatrix = new THREE.Matrix4().multiplyMatrices(worldMatrix, partMat);
        }
      }
      const verts = obj.vertices;
      const tv = obj.triVerts;
      const tth = obj.triToolheads;
      const e = leafMatrix.elements;
      const m0 = e[0], m4 = e[4], m8 = e[8], m12 = e[12];
      const m1 = e[1], m5 = e[5], m9 = e[9], m13 = e[13];
      const m2 = e[2], m6 = e[6], m10 = e[10], m14 = e[14];
      const flipWinding = leafMatrix.determinant() < -1e-9;

      const targetPos = isNegative ? negPosOut! : posOut;
      const negFallbackTh = inheritedToolhead;

      for (let t = 0; t < triCount; t++) {
        const base = t * 3;
        const i1 = tv[base] * 3;
        const i2 = tv[base + 1] * 3;
        const i3 = tv[base + 2] * 3;

        const x1 = verts[i1], y1 = verts[i1 + 1], z1 = verts[i1 + 2];
        const x2 = verts[i2], y2 = verts[i2 + 1], z2 = verts[i2 + 2];
        const x3 = verts[i3], y3 = verts[i3 + 1], z3 = verts[i3 + 2];

        const ax = m0 * x1 + m4 * y1 + m8 * z1 + m12;
        const ay = m1 * x1 + m5 * y1 + m9 * z1 + m13;
        const az = m2 * x1 + m6 * y1 + m10 * z1 + m14;

        const bx = m0 * x2 + m4 * y2 + m8 * z2 + m12;
        const by = m1 * x2 + m5 * y2 + m9 * z2 + m13;
        const bz = m2 * x2 + m6 * y2 + m10 * z2 + m14;

        const cx = m0 * x3 + m4 * y3 + m8 * z3 + m12;
        const cy = m1 * x3 + m5 * y3 + m9 * z3 + m13;
        const cz = m2 * x3 + m6 * y3 + m10 * z3 + m14;

        if (flipWinding) {
          targetPos.push9(ax, ay, az, cx, cy, cz, bx, by, bz);
        } else {
          targetPos.push9(ax, ay, az, bx, by, bz, cx, cy, cz);
        }

        const rawTh = tth[t];
        if (isNegative) {
          negThOut?.push(rawTh <= 3 ? rawTh : negFallbackTh);
        } else {
          thOut.push(rawTh <= 3 ? rawTh : objToolhead);
          partOut.push(partId);
        }
      }
    }

    for (const comp of obj.components) {
      const targetDoc = comp.path ? modelDocs.get(comp.path) ?? doc : doc;
      const targetObj = targetDoc.objects.get(comp.objectId);
      if (!targetObj) continue;
      const compSubtype =
        scopedPartSubtypeMap.get(`${obj.id}:${comp.objectId}`) ??
        partSubtypeMap.get(comp.objectId) ??
        (effectiveSubtype !== 'normal_part' ? effectiveSubtype : undefined);
      if (compSubtype && NON_SOLID_PART_SUBTYPES.has(compSubtype)) {
        continue;
      }
      let compTransform = comp.transform;
      let applied = !isIdentityMatrix(compTransform);
      if (!applied) {
        const partMat =
          scopedPartMatrixMap.get(`${obj.id}:${comp.objectId}`) ??
          partMatrixMap.get(comp.objectId);
        if (partMat) {
          compTransform = partMat;
          applied = true;
        }
      }
      const nextMat = new THREE.Matrix4().multiplyMatrices(worldMatrix, compTransform);
      const compName =
        scopedPartNameMap.get(`${obj.id}:${comp.objectId}`) ??
        partNameMap.get(comp.objectId) ??
        targetObj.name ??
        partNameMap.get(obj.id) ??
        obj.name ??
        inheritedName;
      emitObjectIntoBuffers(
        targetDoc,
        targetObj,
        nextMat,
        objToolhead,
        posOut,
        thOut,
        partOut,
        nextPartIdRef,
        depth + 1,
        applied,
        partNamesOut,
        compName,
        negPosOut,
        negThOut,
        compSubtype
      );
    }
  };

  const rootDoc = modelDocs.get(rootModelPath)!;
  const plates: Parsed3MFPlate[] = [];

  const loadPlateThumb = async (platerId: string): Promise<string | undefined> => {
    const thumbFile = zipByNormPath.get(`metadata/plate_${platerId}.png`);
    if (!thumbFile) return undefined;
    try {
      const b64 = await thumbFile.async('base64');
      return `data:image/png;base64,${b64}`;
    } catch {
      return undefined;
    }
  };

  // Index build items by objectId -> list of items in instance order
  const buildItemsByObjId = new Map<string, Parsed3mfComponent[]>();
  for (const item of rootDoc.buildItems) {
    let arr = buildItemsByObjId.get(item.objectId);
    if (!arr) {
      arr = [];
      buildItemsByObjId.set(item.objectId, arr);
    }
    arr.push(item);
  }

  // Case A: Multiple <plate> blocks in Metadata/model_settings.config
  if (configPlates.length > 1 && rootDoc.buildItems.length > 0) {
    for (const cp of configPlates) {
      const pPos = new Float32Builder(4096);
      const pTh = new Uint8Builder(1024);
      const pParts = new Uint32Builder(1024);
      const pNegPos = new Float32Builder(512);
      const pNegTh = new Uint8Builder(256);
      const pPartNames: Record<number, string> = {};
      const nextPartIdRef = { value: 1 };
      cp.instances.forEach((inst, idx) => {
        const list = buildItemsByObjId.get(inst.objectId);
        const item = list ? (list[inst.instanceId] ?? list[0]) : undefined;
        const targetDoc = item?.path ? modelDocs.get(item.path) ?? rootDoc : rootDoc;
        const targetObj = targetDoc.objects.get(inst.objectId);
        if (targetObj) {
          const mat = resolveItemTransform(inst.objectId, inst.instanceId, item?.transform);
          emitObjectIntoBuffers(
            targetDoc,
            targetObj,
            mat,
            (idx % 4) as ToolheadId,
            pPos,
            pTh,
            pParts,
            nextPartIdRef,
            0,
            false,
            pPartNames,
            undefined,
            pNegPos,
            pNegTh
          );
        }
      });

      if (pPos.length >= 9) {
        const rawPlateMesh: EditableMeshData = {
          name: `${fallbackName} - ${cp.platerName}`,
          positions: pPos.toArray(),
          faceToolheads: pTh.toArray(),
          faceParts: pParts.toArray(),
          facePartNames: Object.keys(pPartNames).length > 0 ? pPartNames : undefined,
        };
        const carvedPlateMesh = await applyNegativeSubtractions(
          rawPlateMesh,
          pNegPos.toArray(),
          pNegTh.toArray()
        );
        const plateMesh = centerAndDropToPlate(carvedPlateMesh, true);
        plates.push({
          id: cp.platerId,
          name: cp.platerName,
          mesh: plateMesh,
          triangleCount: Math.floor(plateMesh.positions.length / 9),
          thumbnailDataUrl: await loadPlateThumb(cp.platerId),
        });
      }
    }
  }

  // Case B: Spatial multi-plate clustering when buildItems are placed across separate 280mm bed tiles
  if (plates.length === 0 && rootDoc.buildItems.length > 1) {
    const itemChunks: Array<{
      tileKey: string;
      pos: Float32Array;
      th: Uint8Array;
      parts: Uint32Array;
      negPos: Float32Array;
      negTh: Uint8Array;
      partNames: Record<number, string>;
    }> = [];
    const nextPartIdRef = { value: 1 };

    rootDoc.buildItems.forEach((item, idx) => {
      const targetDoc = item.path ? modelDocs.get(item.path) ?? rootDoc : rootDoc;
      const targetObj = targetDoc.objects.get(item.objectId);
      if (!targetObj) return;
      const iPos = new Float32Builder(1024);
      const iTh = new Uint8Builder(512);
      const iParts = new Uint32Builder(512);
      const iNegPos = new Float32Builder(256);
      const iNegTh = new Uint8Builder(128);
      const iPartNames: Record<number, string> = {};
      emitObjectIntoBuffers(
        targetDoc,
        targetObj,
        resolveItemTransform(item.objectId, idx, item.transform),
        (idx % 4) as ToolheadId,
        iPos,
        iTh,
        iParts,
        nextPartIdRef,
        0,
        false,
        iPartNames,
        undefined,
        iNegPos,
        iNegTh
      );
      if (iPos.length < 9) return;

      const arr = iPos.toArray();
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (let i = 0; i < arr.length; i += 3) {
        if (arr[i] < minX) minX = arr[i];
        if (arr[i] > maxX) maxX = arr[i];
        if (arr[i + 1] < minY) minY = arr[i + 1];
        if (arr[i + 1] > maxY) maxY = arr[i + 1];
      }
      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;
      const tileX = Math.floor(cx / 280);
      const tileY = Math.floor(cy / 280);
      itemChunks.push({
        tileKey: `${tileX},${tileY}`,
        pos: arr,
        th: iTh.toArray(),
        parts: iParts.toArray(),
        negPos: iNegPos.toArray(),
        negTh: iNegTh.toArray(),
        partNames: iPartNames,
      });
    });

    const tileGroups = new Map<
      string,
      {
        pos: Float32Builder;
        th: Uint8Builder;
        parts: Uint32Builder;
        negPos: Float32Builder;
        negTh: Uint8Builder;
        partNames: Record<number, string>;
      }
    >();
    for (const chunk of itemChunks) {
      let grp = tileGroups.get(chunk.tileKey);
      if (!grp) {
        grp = {
          pos: new Float32Builder(4096),
          th: new Uint8Builder(1024),
          parts: new Uint32Builder(1024),
          negPos: new Float32Builder(512),
          negTh: new Uint8Builder(256),
          partNames: {},
        };
        tileGroups.set(chunk.tileKey, grp);
      }
      grp.pos.append(chunk.pos);
      grp.th.append(chunk.th);
      grp.parts.append(chunk.parts);
      if (chunk.negPos.length > 0) grp.negPos.append(chunk.negPos);
      if (chunk.negTh.length > 0) grp.negTh.append(chunk.negTh);
      Object.assign(grp.partNames, chunk.partNames);
    }

    if (tileGroups.size > 1) {
      let idx = 1;
      for (const grp of tileGroups.values()) {
        const plateName = `Plate ${idx}`;
        const rawPlateMesh: EditableMeshData = {
          name: `${fallbackName} - ${plateName}`,
          positions: grp.pos.toArray(),
          faceToolheads: grp.th.toArray(),
          faceParts: grp.parts.toArray(),
          facePartNames:
            Object.keys(grp.partNames).length > 0 ? grp.partNames : undefined,
        };
        const carvedPlateMesh = await applyNegativeSubtractions(
          rawPlateMesh,
          grp.negPos.toArray(),
          grp.negTh.toArray()
        );
        const plateMesh = centerAndDropToPlate(carvedPlateMesh, true);
        plates.push({
          id: String(idx),
          name: plateName,
          mesh: plateMesh,
          triangleCount: Math.floor(plateMesh.positions.length / 9),
          thumbnailDataUrl: await loadPlateThumb(String(idx)),
        });
        idx++;
      }
    }
  }

  // Case C: Single plate / standard assembly
  if (plates.length === 0) {
    const allPositions = new Float32Builder(4096);
    const allToolheads = new Uint8Builder(1024);
    const allParts = new Uint32Builder(1024);
    const allNegPositions = new Float32Builder(512);
    const allNegToolheads = new Uint8Builder(256);
    const allPartNames: Record<number, string> = {};
    const nextPartIdRef = { value: 1 };

    if (rootDoc.buildItems.length > 0) {
      rootDoc.buildItems.forEach((item, idx) => {
        const targetDoc = item.path ? modelDocs.get(item.path) ?? rootDoc : rootDoc;
        const targetObj = targetDoc.objects.get(item.objectId);
        if (targetObj) {
          emitObjectIntoBuffers(
            targetDoc,
            targetObj,
            resolveItemTransform(item.objectId, idx, item.transform),
            (idx % 4) as ToolheadId,
            allPositions,
            allToolheads,
            allParts,
            nextPartIdRef,
            0,
            false,
            allPartNames,
            undefined,
            allNegPositions,
            allNegToolheads
          );
        }
      });
    }

    // Fallback if buildItems yielded 0 triangles
    if (allPositions.length === 0) {
      const identity = new THREE.Matrix4();
      let idx = 0;
      for (const doc of modelDocs.values()) {
        for (const obj of doc.objects.values()) {
          if (obj.triVerts.length > 0) {
            emitObjectIntoBuffers(
              doc,
              obj,
              identity,
              (idx % 4) as ToolheadId,
              allPositions,
              allToolheads,
              allParts,
              nextPartIdRef,
              0,
              false,
              allPartNames,
              undefined,
              allNegPositions,
              allNegToolheads
            );
            idx++;
          }
        }
      }
    }

    if (allPositions.length === 0) {
      throw new Error('No triangle mesh geometry found inside this .3mf file.');
    }

    const rawMesh: EditableMeshData = {
      name: fallbackName,
      positions: allPositions.toArray(),
      faceToolheads: allToolheads.toArray(),
      faceParts: allParts.toArray(),
      facePartNames:
        Object.keys(allPartNames).length > 0 ? allPartNames : undefined,
    };
    const carvedMesh = await applyNegativeSubtractions(
      rawMesh,
      allNegPositions.toArray(),
      allNegToolheads.toArray()
    );
    const mesh = centerAndDropToPlate(carvedMesh, true);

    plates.push({
      id: configPlates[0]?.platerId ?? '1',
      name: configPlates[0]?.platerName ?? 'Plate 1',
      mesh,
      triangleCount: Math.floor(mesh.positions.length / 9),
      thumbnailDataUrl: await loadPlateThumb(configPlates[0]?.platerId ?? '1'),
    });
  }

  modelDocs.clear();

  const hasExtractedPrintSettings =
    Boolean(rawProjectSettings && Object.keys(rawProjectSettings).length > 0) ||
    Object.keys(extractedObjectOverrides).length > 0;

  return {
    mesh: plates[0].mesh,
    plates,
    extractedColors: extractedColors.slice(0, 4),
    extractedFilaments: extractedFilaments.slice(0, 4),
    extractedPrintSettings: hasExtractedPrintSettings
      ? {
          rawProjectSettings,
          objectOverrides:
            Object.keys(extractedObjectOverrides).length > 0
              ? extractedObjectOverrides
              : undefined,
          sourceApplication,
          sourcePrinterName:
            (typeof rawProjectSettings?.printer_settings_id === 'string' &&
              rawProjectSettings.printer_settings_id) ||
            (typeof rawProjectSettings?.printer_model === 'string' &&
              rawProjectSettings.printer_model) ||
            undefined,
        }
      : undefined,
  };
}
