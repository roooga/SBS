import * as THREE from 'three';
import { MeshBVH } from 'three-mesh-bvh';
import JSZip from 'jszip';
import { describe, expect, it } from 'vitest';
import { DEFAULT_TOOLHEADS, FILAMENT_PRESETS, FILAMENT_PRESET_PALETTES } from '../../constants/snapmakerU1';
import {
  analyzeTopology,
  buildModelSelectionMask,
  buildViewportGeometry,
  computeMeshStats,
  computePerTriangleNormals,
  extractPlateModels,
  layFaceFlatOnPlate,
  moveMeshToPlatePoint,
  repairMeshData,
  rotateMeshAxis,
  scaleMeshAxes,
  scaleMeshUniform,
} from '../meshUtils';
import {
  applyAxisRangePaint,
  applyHeightRangePaint,
  applyPrecisionEditTriangles,
  applyToolheadToTriangles,
  collectAreaTrianglesInScreenRegion,
  collectAxisRangeTriangles,
  collectBrushTrianglesBVH,
  collectSmartFillTriangles,
  expandSelectionByAngle,
  paintSphereBrushBVH,
  smartFillByAngle,
} from '../paintEngine';
import {
  collectBorderedPartTriangles,
  cutMeshAlongSmoothContours,
  smoothEnclosedBorders,
  smoothGeometricSpline3D,
  smoothPolyline3D,
  stampBorderRibbon,
  traceSurfaceBorderPath,
  trimOverlappingStrokeEnds,
} from '../partBoundaryEngine';
import { createPrimitiveMeshData, manifoldCleanup, runManifoldBoolean } from '../manifoldKernel';
import {
  createGeometricBadgeSample,
  createVoxelCharacterSample,
} from '../sampleModels';
import {
  exportAsciiSTL,
  exportBinarySTL,
  exportPerToolheadSTLs,
  parseSTL,
} from '../stlIO';
import { createExtrudedTextMesh } from '../textEmboss';
import { export3MF, parse3MF } from '../threemfIO';
import { adaptPrintSettingsForSnapmakerU1 } from '../u1ProfileAdapter';
import { greedyMeshVoxels, voxelKey } from '../voxelEngine';
import {
  applyPrintableTexturePaint,
  applyTexturePaint,
  extractQuantizedImageTexture,
  getPatternTile,
  getPatternUsedTones,
  quantizeRgbaToSelectedColors,
  refineLongEdgesForTexture,
  rematchPaletteColors,
  resolveEffectiveTextureToolheadMap,
  subdivideMeshMidpoint,
  TEXTURE_LIBRARY,
} from '../texturePaintEngine';
import { ToolheadId } from '../../types/studio';

describe('Voxel Greedy Meshing', () => {
  it('merges a 2x2x2 uniform voxel block into 6 quads (12 triangles) with no internal faces', () => {
    const cells = new Map<string, ToolheadId>();
    for (let x = 0; x < 2; x++) {
      for (let y = 0; y < 2; y++) {
        for (let z = 0; z < 2; z++) {
          cells.set(voxelKey(x, y, z), 1);
        }
      }
    }
    const mesh = greedyMeshVoxels(cells, 5, 'Uniform 2x2x2');
    expect(mesh.faceToolheads.length).toBe(12);
    expect(Array.from(mesh.faceToolheads).every((t) => t === 1)).toBe(true);
    const stats = computeMeshStats(mesh);
    expect(stats.dimensions).toEqual([10, 10, 10]);
    expect(stats.nonManifoldEdges).toBe(0);
  });

  it('eliminates internal shared faces between multi-toolhead voxels', () => {
    const cells = new Map<string, ToolheadId>();
    cells.set(voxelKey(0, 0, 0), 0);
    cells.set(voxelKey(1, 0, 0), 2);
    const mesh = greedyMeshVoxels(cells, 4, 'Two-Color Pair');
    // Two touching cubes have 12 - 2 = 10 exposed quads = 20 triangles
    expect(mesh.faceToolheads.length).toBe(20);
    const stats = computeMeshStats(mesh);
    expect(stats.toolheadTriangles[0]).toBe(10);
    expect(stats.toolheadTriangles[2]).toBe(10);
    expect(stats.nonManifoldEdges).toBe(0);
  });

  it('produces a single watertight manifold shell with 0 T-junctions for Kogibot voxel character', () => {
    const kogibot = createVoxelCharacterSample();
    const stats = computeMeshStats(kogibot);
    expect(stats.nonManifoldEdges).toBe(0);
    expect(stats.invertedNormals).toBe(0);
    expect(stats.shellCount).toBe(1);
  });
});

describe('3MF Export & Round-Trip Import', () => {
  it('writes valid 3MF structure with basematerials, paint_color, and Snapmaker U1 metadata', async () => {
    const badge = createGeometricBadgeSample();
    const blob = await export3MF(badge, DEFAULT_TOOLHEADS, { centerOnBuildPlate: true });
    const buf = await blob.arrayBuffer();

    const zip = await JSZip.loadAsync(buf);
    expect(zip.file('[Content_Types].xml')).toBeTruthy();
    expect(zip.file('_rels/.rels')).toBeTruthy();
    expect(zip.file('3D/_rels/3dmodel.model.rels')).toBeTruthy();
    expect(zip.file('3D/3dmodel.model')).toBeTruthy();
    expect(zip.file('3D/Objects/object_1.model')).toBeTruthy();
    expect(zip.file('Metadata/model_settings.config')).toBeTruthy();
    expect(zip.file('Metadata/project_settings.config')).toBeTruthy();
    expect(zip.file('Metadata/Slic3r_PE_model.config')).toBeTruthy();

    const rootXml = await zip.file('3D/3dmodel.model')!.async('string');
    expect(rootXml).toContain('<metadata name="BambuStudio:3mfVersion">1</metadata>');
    expect(rootXml).toContain('/3D/Objects/object_1.model');

    const objXml = await zip.file('3D/Objects/object_1.model')!.async('string');
    expect(objXml).toContain('<basematerials id="1">');
    expect(objXml).toContain('paint_color="4"');
    expect(objXml).toContain('paint_color="8"');
    expect(objXml).toContain('paint_color="0C"');
    expect(objXml).toContain('paint_color="1C"');
    expect(objXml).toContain('slic3rpe:mmu_segmentation="1C"');

    const settingsXml = await zip.file('Metadata/model_settings.config')!.async('string');
    expect(settingsXml).toContain('key="plater_name" value=""');
    expect(settingsXml).toContain('key="is_seq_print" value="false"');
    expect(settingsXml).toContain('key="face_count"');

    const projJson = JSON.parse(await zip.file('Metadata/project_settings.config')!.async('string'));
    expect(projJson.filament_colour).toHaveLength(4);
    expect(projJson.enable_prime_tower).toBe('1');
    expect(projJson.purge_in_prime_tower).toBe('0');
    expect(projJson.single_extruder_multi_material).toBe('0');
    expect(projJson.gcode_flavor).toBe('klipper');
    expect(projJson.print_sequence).toBe('by layer');
    expect(projJson.wipe_tower_x).toEqual(['13', '13', '13', '13']);
    expect(projJson.wipe_tower_y).toEqual(['202', '202', '202', '202']);
    expect(projJson.printer_model).toBe('Snapmaker U1');
    expect(projJson.nozzle_diameter).toEqual(['0.4', '0.4', '0.4', '0.4']);
    expect(projJson.printable_area).toEqual(['0.5x1', '270.5x1', '270.5x271', '0.5x271']);
    expect(projJson.printable_height).toBe('270.05');
    expect(projJson.line_width).toBe('0.42');

    // Also verify pure geometry+paint mode when includeProjectSettings is false
    const geomOnlyBlob = await export3MF(badge, DEFAULT_TOOLHEADS, {
      centerOnBuildPlate: true,
      includeProjectSettings: false,
    });
    const geomZip = await JSZip.loadAsync(await geomOnlyBlob.arrayBuffer());
    expect(geomZip.file('Metadata/project_settings.config')).toBeNull();

    // Round-trip parse
    const parsed = await parse3MF(buf, 'Roundtrip');
    expect(parsed.mesh.faceToolheads.length).toBe(badge.faceToolheads.length);
    const parsedStats = computeMeshStats(parsed.mesh);
    const origStats = computeMeshStats(badge);
    expect(parsedStats.toolheadTriangles).toEqual(origStats.toolheadTriangles);
    expect(parsedStats.dimensions[0]).toBeCloseTo(origStats.dimensions[0], 3);
    expect(parsedStats.dimensions[1]).toBeCloseTo(origStats.dimensions[1], 3);
    expect(parsedStats.dimensions[2]).toBeCloseTo(origStats.dimensions[2], 3);

    // Verify scaleMeshUniform supports fitting large models down cleanly
    const huge = scaleMeshUniform(badge, 5); // ~620 mm wide
    expect(computeMeshStats(huge).fitsBuildVolume).toBe(false);
    const fitted = scaleMeshUniform(huge, 250 / computeMeshStats(huge).dimensions[0]);
    expect(computeMeshStats(fitted).fitsBuildVolume).toBe(true);
  });

  it('imports 3MF Production Extension files using 3D/Objects/*.model, components, and transforms', async () => {
    const zip = new JSZip();
    zip.file(
      '3D/3dmodel.model',
      `<?xml version="1.0" encoding="UTF-8"?>
      <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">
        <resources>
          <object id="2" type="model">
            <components>
              <component p:path="/3D/Objects/object_1.model" objectid="1" transform="2 0 0 0 2 0 0 0 2 10 20 0" />
            </components>
          </object>
        </resources>
        <build>
          <item objectid="2" transform="1 0 0 0 1 0 0 0 1 0 0 0" />
        </build>
      </model>`
    );
    zip.file(
      '3D/Objects/object_1.model',
      `<?xml version="1.0" encoding="UTF-8"?>
      <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
        <resources>
          <object id="1" type="model">
            <mesh>
              <vertices>
                <vertex x="0" y="0" z="0" />
                <vertex x="10" y="0" z="0" />
                <vertex x="0" y="10" z="0" />
                <vertex x="0" y="0" z="10" />
              </vertices>
              <triangles>
                <triangle v1="0" v2="2" v3="1" />
                <triangle v1="0" v2="1" v3="3" />
                <triangle v1="1" v2="2" v3="3" />
                <triangle v1="2" v2="0" v3="3" />
              </triangles>
            </mesh>
          </object>
        </resources>
      </model>`
    );
    zip.file(
      'Metadata/project_settings.config',
      JSON.stringify({ filament_colour: ['#FF0000', '#00FF00', '#0000FF', '#FFFF00'] })
    );
    zip.file(
      'Metadata/model_settings.config',
      `<config><object id="2"><metadata key="extruder" value="1"/><part id="1"><metadata key="extruder" value="3"/></part></object></config>`
    );

    const buf = await zip.generateAsync({ type: 'arraybuffer' });
    const parsed = await parse3MF(buf, 'BambuProd');
    const stats = computeMeshStats(parsed.mesh);
    expect(stats.triangleCount).toBe(4);
    // Component transform scaled 10mm tetrahedron by 2x -> 20mm
    expect(stats.dimensions[0]).toBeCloseTo(20, 3);
    expect(stats.dimensions[2]).toBeCloseTo(20, 3);
    // Part extruder=3 maps to T2 (index 2)
    expect(stats.toolheadTriangles[2]).toBe(4);
    expect(parsed.extractedColors).toEqual(['#FF0000', '#00FF00', '#0000FF', '#FFFF00']);
  });

  it('extracts separate previewable plates from multi-plate 3MF archives', async () => {
    const zip = new JSZip();
    zip.file(
      '3D/3dmodel.model',
      `<?xml version="1.0" encoding="UTF-8"?>
      <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
        <resources>
          <object id="1" type="model">
            <mesh>
              <vertices>
                <vertex x="0" y="0" z="0" />
                <vertex x="10" y="0" z="0" />
                <vertex x="0" y="10" z="0" />
                <vertex x="0" y="0" z="10" />
              </vertices>
              <triangles>
                <triangle v1="0" v2="2" v3="1" />
                <triangle v1="0" v2="1" v3="3" />
                <triangle v1="1" v2="2" v3="3" />
                <triangle v1="2" v2="0" v3="3" />
              </triangles>
            </mesh>
          </object>
          <object id="2" type="model">
            <mesh>
              <vertices>
                <vertex x="0" y="0" z="0" />
                <vertex x="20" y="0" z="0" />
                <vertex x="0" y="20" z="0" />
                <vertex x="0" y="0" z="20" />
              </vertices>
              <triangles>
                <triangle v1="0" v2="2" v3="1" />
                <triangle v1="0" v2="1" v3="3" />
                <triangle v1="1" v2="2" v3="3" />
                <triangle v1="2" v2="0" v3="3" />
              </triangles>
            </mesh>
          </object>
        </resources>
        <build>
          <item objectid="1" transform="1 0 0 0 1 0 0 0 1 100 100 0" />
          <item objectid="2" transform="1 0 0 0 1 0 0 0 1 400 100 0" />
        </build>
      </model>`
    );
    zip.file(
      'Metadata/model_settings.config',
      `<config>
        <plate>
          <metadata key="plater_id" value="1" />
          <metadata key="plater_name" value="Base Plate" />
          <model_instance><metadata key="object_id" value="1" /><metadata key="instance_id" value="0" /></model_instance>
        </plate>
        <plate>
          <metadata key="plater_id" value="2" />
          <metadata key="plater_name" value="Top Lid" />
          <model_instance><metadata key="object_id" value="2" /><metadata key="instance_id" value="0" /></model_instance>
        </plate>
      </config>`
    );

    const buf = await zip.generateAsync({ type: 'arraybuffer' });
    const parsed = await parse3MF(buf, 'MultiPlate');
    expect(parsed.plates.length).toBe(2);
    expect(parsed.plates[0].name).toBe('Base Plate');
    expect(parsed.plates[1].name).toBe('Top Lid');
    expect(computeMeshStats(parsed.plates[0].mesh).dimensions[0]).toBeCloseTo(10, 3);
    expect(computeMeshStats(parsed.plates[1].mesh).dimensions[0]).toBeCloseTo(20, 3);
  });
});

describe('STL Export & Per-Color Alignment', () => {
  it('exports unified binary & ASCII STL and origin-aligned per-toolhead STLs', () => {
    const badge = createGeometricBadgeSample();
    const binBuf = exportBinarySTL(badge);
    const reparsed = parseSTL(binBuf, 'BinaryRT');
    expect(reparsed.faceToolheads.length).toBe(badge.faceToolheads.length);

    const ascii = exportAsciiSTL(badge);
    expect(ascii).toContain('solid');
    expect(ascii).toContain('endsolid');

    const parts = exportPerToolheadSTLs(badge, DEFAULT_TOOLHEADS, 'badge');
    expect(parts.length).toBe(4);
    expect(parts.map((p) => p.filename)).toEqual([
      'badge_T0.stl',
      'badge_T1.stl',
      'badge_T2.stl',
      'badge_T3.stl',
    ]);
    const totalPartTris = parts.reduce((acc, p) => acc + p.triangleCount, 0);
    expect(totalPartTris).toBe(badge.faceToolheads.length);
  });
});

describe('Painting, Smart Fill, Height Bands, Repair & Lay Flat', () => {
  it('Smart Fill stops at 90-degree edges when threshold is 35 deg', () => {
    const cube = createPrimitiveMeshData('cube', 20, 0);
    const topo = analyzeTopology(cube.positions);
    const normals = new Float32Array(cube.faceToolheads.length * 3);
    for (let t = 0; t < cube.faceToolheads.length; t++) {
      const i = t * 9;
      const a = new THREE.Vector3(cube.positions[i], cube.positions[i + 1], cube.positions[i + 2]);
      const b = new THREE.Vector3(cube.positions[i + 3], cube.positions[i + 4], cube.positions[i + 5]);
      const c = new THREE.Vector3(cube.positions[i + 6], cube.positions[i + 7], cube.positions[i + 8]);
      const n = b.clone().sub(a).cross(c.clone().sub(a)).normalize();
      normals[t * 3] = n.x;
      normals[t * 3 + 1] = n.y;
      normals[t * 3 + 2] = n.z;
    }

    const previewFill = collectSmartFillTriangles(cube, topo, normals, 0, 35);
    expect(previewFill.length).toBe(2);

    const previewBrush = collectBrushTrianglesBVH(
      cube,
      null,
      normals,
      new THREE.Vector3(0, 0, 20),
      new THREE.Vector3(0, 0, 1),
      5,
      65
    );
    expect(previewBrush.length).toBeGreaterThan(0);

    // Verify indirect MeshBVH raycastFirst + shapecast preserves exact triangle indices
    const badge = createGeometricBadgeSample();
    const badgeGeo = buildViewportGeometry(badge);
    expect(badgeGeo.getAttribute('aPreview')).toBeTruthy();
    const badgeBvh = new MeshBVH(badgeGeo, { maxLeafTris: 8, indirect: true } as any);
    const badgeNormals = computePerTriangleNormals(badge.positions);
    const ray = new THREE.Ray(new THREE.Vector3(0, 0, 100), new THREE.Vector3(0, 0, -1));
    const hit = badgeBvh.raycastFirst(ray, THREE.DoubleSide);
    expect(hit).toBeTruthy();
    expect(hit.faceIndex).not.toBeNull();
    const bvhBrushTris = collectBrushTrianglesBVH(
      badge,
      badgeBvh,
      badgeNormals,
      hit.point,
      hit.face!.normal,
      8,
      65
    );
    expect(bvhBrushTris).toContain(hit.faceIndex);

    const res = smartFillByAngle(cube, topo, normals, 0, 35, 2);
    expect(res.changed).toBe(true);
    // One face of a cube has 2 triangles
    expect(res.paintedCount).toBe(2);
  });

  it('Range paint assigns bands cleanly by X, Y, and Z coordinates', () => {
    const cubeZ = createPrimitiveMeshData('cube', 20, 0);
    expect(
      applyHeightRangePaint(cubeZ, [
        { id: 'b0', minZ: 0, maxZ: 10, toolhead: 3 },
        { id: 'b1', minZ: 10, maxZ: 21, toolhead: 1 },
      ])
    ).toBe(true);
    const statsZ = computeMeshStats(cubeZ);
    expect(statsZ.toolheadTriangles[3]).toBeGreaterThan(0);
    expect(statsZ.toolheadTriangles[1]).toBeGreaterThan(0);

    // X-axis split: cube [-10..10] -> left half T2, right half T1
    const cubeX = createPrimitiveMeshData('cube', 20, 0);
    expect(
      applyAxisRangePaint(
        cubeX,
        [
          { id: 'x0', min: -10, max: 0, toolhead: 2 },
          { id: 'x1', min: 0, max: 10, toolhead: 1 },
        ],
        'x'
      )
    ).toBe(true);
    const statsX = computeMeshStats(cubeX);
    expect(statsX.toolheadTriangles[2]).toBeGreaterThan(0);
    expect(statsX.toolheadTriangles[1]).toBeGreaterThan(0);

    // Y-axis split: cube [-10..10] -> front half T3, back half T2
    const cubeY = createPrimitiveMeshData('cube', 20, 0);
    expect(
      applyAxisRangePaint(
        cubeY,
        [
          { id: 'y0', min: -10, max: 0, toolhead: 3 },
          { id: 'y1', min: 0, max: 10, toolhead: 2 },
        ],
        'y'
      )
    ).toBe(true);
    const statsY = computeMeshStats(cubeY);
    expect(statsY.toolheadTriangles[3]).toBeGreaterThan(0);
    expect(statsY.toolheadTriangles[2]).toBeGreaterThan(0);
  });

  it('Repairs inverted triangle winding and degenerate faces', () => {
    const cube = createPrimitiveMeshData('cube', 20, 0);
    // Flip winding of triangle 0 to simulate inverted normal
    const tmpX = cube.positions[3];
    const tmpY = cube.positions[4];
    const tmpZ = cube.positions[5];
    cube.positions[3] = cube.positions[6];
    cube.positions[4] = cube.positions[7];
    cube.positions[5] = cube.positions[8];
    cube.positions[6] = tmpX;
    cube.positions[7] = tmpY;
    cube.positions[8] = tmpZ;

    const before = computeMeshStats(cube);
    expect(before.invertedNormals).toBeGreaterThan(0);

    const fixed = repairMeshData(cube);
    expect(fixed.flippedTriangles).toBeGreaterThan(0);
    const after = computeMeshStats(fixed.repaired);
    expect(after.invertedNormals).toBe(0);
  });

  it('Lays selected side face flat onto Z = 0', () => {
    const cube = createPrimitiveMeshData('cube', 20, 0);
    // Find a triangle whose normal points +X
    let sideTri = 0;
    for (let t = 0; t < cube.faceToolheads.length; t++) {
      const i = t * 9;
      const a = new THREE.Vector3(cube.positions[i], cube.positions[i + 1], cube.positions[i + 2]);
      const b = new THREE.Vector3(cube.positions[i + 3], cube.positions[i + 4], cube.positions[i + 5]);
      const c = new THREE.Vector3(cube.positions[i + 6], cube.positions[i + 7], cube.positions[i + 8]);
      const n = b.sub(a).cross(c.sub(a)).normalize();
      if (n.x > 0.9) {
        sideTri = t;
        break;
      }
    }
    const flat = layFaceFlatOnPlate(cube, sideTri);
    const stats = computeMeshStats(flat);
    expect(stats.boundsMin[2]).toBeCloseTo(0, 4);
  });
});

describe('Manifold WASM Booleans & Extruded Text', () => {
  it('performs watertight boolean union preserving both toolhead colors', async () => {
    const cubeA = createPrimitiveMeshData('cube', 20, 0);
    const cubeB = createPrimitiveMeshData('cube', 14, 2);
    for (let i = 0; i < cubeB.positions.length; i += 3) {
      cubeB.positions[i] += 8;
      cubeB.positions[i + 2] += 10;
    }

    const unioned = await runManifoldBoolean(cubeA, cubeB, 'union', 'Union Test');
    const stats = computeMeshStats(unioned);
    expect(stats.nonManifoldEdges).toBe(0);
    expect(stats.invertedNormals).toBe(0);
    expect(stats.toolheadTriangles[0]).toBeGreaterThan(0);
    expect(stats.toolheadTriangles[2]).toBeGreaterThan(0);
  });

  it('creates watertight extruded 3D text', async () => {
    const textMesh = await createExtrudedTextMesh('U1', 14, 4, 1);
    const stats = computeMeshStats(textMesh);
    expect(stats.triangleCount).toBeGreaterThan(20);
    expect(stats.nonManifoldEdges).toBe(0);
    expect(stats.boundsMin[2]).toBeCloseTo(0, 3);
    expect(stats.dimensions[2]).toBeCloseTo(4, 2);
  });

  it('applies Metadata/model_settings.config <part> matrix without double-scaling component transforms', async () => {
    const makeTest3mf = async (compTransform: string, partMatrix: string) => {
      const zip = new JSZip();
      zip.file(
        '3D/3dmodel.model',
        `<?xml version="1.0" encoding="UTF-8"?>
        <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">
          <resources>
            <object id="2" type="model">
              <components>
                <component p:path="/3D/Objects/object_1.model" objectid="1" transform="${compTransform}" />
              </components>
            </object>
          </resources>
          <build><item objectid="2" transform="1 0 0 0 1 0 0 0 1 135 135 0" /></build>
        </model>`
      );
      zip.file(
        '3D/Objects/object_1.model',
        `<?xml version="1.0" encoding="UTF-8"?>
        <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
          <resources>
            <object id="1" type="model">
              <mesh>
                <vertices>
                  <vertex x="0" y="0" z="0" />
                  <vertex x="300" y="0" z="0" />
                  <vertex x="0" y="320" z="0" />
                  <vertex x="0" y="0" z="10" />
                </vertices>
                <triangles>
                  <triangle v1="0" v2="2" v3="1" />
                  <triangle v1="0" v2="1" v3="3" />
                  <triangle v1="1" v2="2" v3="3" />
                  <triangle v1="2" v2="0" v3="3" />
                </triangles>
              </mesh>
            </object>
          </resources>
        </model>`
      );
      zip.file(
        'Metadata/model_settings.config',
        `<config><object id="2"><part id="1" subtype="normal_part"><metadata key="matrix" value="${partMatrix}" /></part></object></config>`
      );
      return parse3MF(await zip.generateAsync({ type: 'arraybuffer' }), 'ScaledCheck');
    };

    // Case 1: component transform is identity, part matrix scales X & Y by 0.75 (300x320x10 -> 225x240x10)
    const parsedFromPartMatrix = await makeTest3mf(
      '1 0 0 0 1 0 0 0 1 0 0 0',
      '0.75 0 0 0 0 0.75 0 0 0 0 1 0 0 0 0 1'
    );
    const stats1 = computeMeshStats(parsedFromPartMatrix.mesh);
    expect(stats1.dimensions[0]).toBeCloseTo(225, 3);
    expect(stats1.dimensions[1]).toBeCloseTo(240, 3);
    expect(stats1.dimensions[2]).toBeCloseTo(10, 3);
    expect(stats1.fitsBuildVolume).toBe(true);

    // Case 2: component transform already applies 0.75 scale -> must NOT double-scale
    const parsedFromComp = await makeTest3mf(
      '0.75 0 0 0 0.75 0 0 0 1 0 0 0',
      '0.75 0 0 0 0 0.75 0 0 0 0 1 0 0 0 0 1'
    );
    const stats2 = computeMeshStats(parsedFromComp.mesh);
    expect(stats2.dimensions[0]).toBeCloseTo(225, 3);
    expect(stats2.dimensions[1]).toBeCloseTo(240, 3);
  });

  it('centers off-center meshes inside [0..270] bed coordinates during export3MF', async () => {
    const cube = createPrimitiveMeshData('cube', 100, 0);
    // Shift mesh far off-center (+160 mm X, +140 mm Y, +15 mm Z)
    for (let i = 0; i < cube.positions.length; i += 3) {
      cube.positions[i] += 160;
      cube.positions[i + 1] += 140;
      cube.positions[i + 2] += 15;
    }

    const blob = await export3MF(cube, DEFAULT_TOOLHEADS, { centerOnBuildPlate: true });
    const zip = await JSZip.loadAsync(await blob.arrayBuffer());
    const objXml = await zip.file('3D/Objects/object_1.model')!.async('string');

    const xs: number[] = [];
    const ys: number[] = [];
    const zs: number[] = [];
    const vRegex = /<vertex\s+x="([^"]+)"\s+y="([^"]+)"\s+z="([^"]+)"/g;
    let m: RegExpExecArray | null;
    while ((m = vRegex.exec(objXml)) !== null) {
      xs.push(parseFloat(m[1]));
      ys.push(parseFloat(m[2]));
      zs.push(parseFloat(m[3]));
    }
    // Vertices in object_1.model are centered around (0,0) with minZ=0; buildTransform adds (135,135,0)
    expect(Math.min(...xs) + 135).toBeCloseTo(85, 3);
    expect(Math.max(...xs) + 135).toBeCloseTo(185, 3);
    expect(Math.min(...ys) + 135).toBeCloseTo(85, 3);
    expect(Math.max(...ys) + 135).toBeCloseTo(185, 3);
    expect(Math.min(...zs)).toBeCloseTo(0, 3);
  });

  it('parses and analyzes dense high-poly 3MF geometry quickly without hanging', async () => {
    const gridN = 175; // 175 * 175 * 2 = 61,250 manifold triangles
    const verts: string[] = [];
    const tris: string[] = [];
    for (let y = 0; y <= gridN; y++) {
      for (let x = 0; x <= gridN; x++) {
        const z = Math.sin(x * 0.25) * Math.cos(y * 0.25) * 4 + 5;
        verts.push(`<vertex x="${x}" y="${y}" z="${z.toFixed(3)}" />`);
      }
    }
    const stride = gridN + 1;
    for (let y = 0; y < gridN; y++) {
      for (let x = 0; x < gridN; x++) {
        const i0 = y * stride + x;
        const i1 = i0 + 1;
        const i2 = i0 + stride;
        const i3 = i2 + 1;
        tris.push(`<triangle v1="${i0}" v2="${i1}" v3="${i3}" />`);
        tris.push(`<triangle v1="${i0}" v2="${i3}" v3="${i2}" />`);
      }
    }
    const triTarget = gridN * gridN * 2;
    const zip = new JSZip();
    zip.file(
      '3D/3dmodel.model',
      `<?xml version="1.0" encoding="UTF-8"?>
      <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
        <resources>
          <object id="1" type="model">
            <mesh>
              <vertices>${verts.join('')}</vertices>
              <triangles>${tris.join('')}</triangles>
            </mesh>
          </object>
        </resources>
        <build><item objectid="1" transform="1 0 0 0 1 0 0 0 1 135 135 0" /></build>
      </model>`
    );

    const t0 = performance.now();
    const res = await parse3MF(await zip.generateAsync({ type: 'arraybuffer' }), 'HighPoly');
    const st1 = computeMeshStats(res.mesh);
    const st2 = computeMeshStats(res.mesh);
    const elapsed = performance.now() - t0;

    expect(st1.triangleCount).toBe(triTarget);
    expect(st2.shellCount).toBe(1);
    expect(elapsed).toBeLessThan(3000);
  });

  it('recognizes each imported 3MF component part in Smart Fill even when parts touch flush', async () => {
    // Two separate 10x10x10 cubes in a single 3MF touching flush at x = 10 (coplanar shared edges on Y/Z!)
    const cubeXml = (id: string, xOffset: number) => `
      <object id="${id}" type="model">
        <mesh>
          <vertices>
            <vertex x="${xOffset}" y="0" z="0" />
            <vertex x="${xOffset + 10}" y="0" z="0" />
            <vertex x="${xOffset + 10}" y="10" z="0" />
            <vertex x="${xOffset}" y="10" z="0" />
            <vertex x="${xOffset}" y="0" z="10" />
            <vertex x="${xOffset + 10}" y="0" z="10" />
            <vertex x="${xOffset + 10}" y="10" z="10" />
            <vertex x="${xOffset}" y="10" z="10" />
          </vertices>
          <triangles>
            <triangle v1="0" v2="2" v3="1" /><triangle v1="0" v2="3" v3="2" />
            <triangle v1="4" v2="5" v3="6" /><triangle v1="4" v2="6" v3="7" />
            <triangle v1="0" v2="1" v3="5" /><triangle v1="0" v2="5" v3="4" />
            <triangle v1="1" v2="2" v3="6" /><triangle v1="1" v2="6" v3="5" />
            <triangle v1="2" v2="3" v3="7" /><triangle v1="2" v2="7" v3="6" />
            <triangle v1="3" v2="0" v3="4" /><triangle v1="3" v2="4" v3="7" />
          </triangles>
        </mesh>
      </object>`;

    const zip = new JSZip();
    zip.file(
      '3D/3dmodel.model',
      `<?xml version="1.0" encoding="UTF-8"?>
      <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">
        <resources>
          <object id="10" type="model">
            <components>
              <component p:path="/3D/Objects/parts.model" objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0" />
              <component p:path="/3D/Objects/parts.model" objectid="2" transform="1 0 0 0 1 0 0 0 1 0 0 0" />
            </components>
          </object>
        </resources>
        <build><item objectid="10" transform="1 0 0 0 1 0 0 0 1 135 135 0" /></build>
      </model>`
    );
    zip.file(
      '3D/Objects/parts.model',
      `<?xml version="1.0" encoding="UTF-8"?>
      <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
        <resources>${cubeXml('1', 0)}${cubeXml('2', 10)}</resources>
      </model>`
    );

    const parsed = await parse3MF(await zip.generateAsync({ type: 'arraybuffer' }), 'TouchingParts');
    const stats = computeMeshStats(parsed.mesh);
    expect(stats.triangleCount).toBe(24);
    expect(stats.partCount).toBe(2);

    const topo = analyzeTopology(parsed.mesh.positions);
    const normals = computePerTriangleNormals(parsed.mesh.positions);

    // Whole Part mode selects only the 12 triangles of Part 1 (even though Part 2 touches flush at x=10)
    const part1Tris = collectSmartFillTriangles(parsed.mesh, topo, normals, 0, 35, false, 'part');
    expect(part1Tris.length).toBe(12);
    expect(part1Tris.every((t) => t < 12)).toBe(true);

    // Whole Part mode on a triangle from Part 2 selects only the 12 triangles of Part 2
    const part2Tris = collectSmartFillTriangles(parsed.mesh, topo, normals, 14, 35, false, 'part');
    expect(part2Tris.length).toBe(12);
    expect(part2Tris.every((t) => t >= 12)).toBe(true);

    // By Angle mode (even at 89°) stops at the imported part boundary on coplanar top faces
    const angleTopPart1 = collectSmartFillTriangles(parsed.mesh, topo, normals, 2, 89, false, 'angle');
    expect(angleTopPart1.length).toBe(2);
    expect(angleTopPart1.every((t) => t < 12)).toBe(true);
  });

  it('Smart Part isolates a raised boss unioned onto a plaque and stops at concave fillets', async () => {
    const plaque = createPrimitiveMeshData('cube', 40, 0);
    // Flatten plaque to 40x40x6
    for (let i = 0; i < plaque.positions.length; i += 3) {
      plaque.positions[i + 2] *= 0.15;
    }
    const boss = createPrimitiveMeshData('cube', 14, 0);
    // Raise boss cleanly onto top of plaque (z = 5..19, overlapping 1mm for manifold union)
    for (let i = 0; i < boss.positions.length; i += 3) {
      boss.positions[i + 2] += 5;
    }
    const merged = await runManifoldBoolean(plaque, boss, 'union', 'EmbossedPlaque');
    const topo = analyzeTopology(merged.positions);
    const normals = computePerTriangleNormals(merged.positions);
    // It is 1 single watertight shell!
    expect(topo.shellCount).toBe(1);

    // Find top-most triangle (on top of the raised boss at z ≈ 19)
    let bossTopTri = 0;
    let maxZ = -Infinity;
    for (let t = 0; t < topo.triCount; t++) {
      const z = merged.positions[t * 9 + 2];
      if (z > maxZ) {
        maxZ = z;
        bossTopTri = t;
      }
    }

    // Whole Shell fills entire merged mesh; Smart Part isolates ONLY the raised boss (stops at concave base seam)
    const wholeShell = collectSmartFillTriangles(merged, topo, normals, bossTopTri, 35, false, 'part');
    const smartBoss = collectSmartFillTriangles(merged, topo, normals, bossTopTri, 35, false, 'smart', 65);
    const angleTop = collectSmartFillTriangles(merged, topo, normals, bossTopTri, 35, false, 'angle');

    expect(wholeShell.length).toBe(topo.triCount);
    expect(smartBoss.length).toBeGreaterThan(angleTop.length); // includes boss top + 4 convex sides
    expect(smartBoss.length).toBeLessThan(topo.triCount); // stops at concave seam, does NOT flood plaque!
    for (let i = 0; i < smartBoss.length; i++) {
      const triZ = Math.min(
        merged.positions[smartBoss[i] * 9 + 2],
        merged.positions[smartBoss[i] * 9 + 5],
        merged.positions[smartBoss[i] * 9 + 8]
      );
      expect(triZ).toBeGreaterThanOrEqual(5.9);
    }
  });

  it('Smart Part segments a dense smooth sculpted branch at its concave collar', () => {
    // Build a dense 12,000+ tri smooth surface of revolution:
    // z = 0..20: curved base body (convex bulge R = 25..20)
    // z = 20..24: smooth 2mm concave neck fillet (pinch R = 14)
    // z = 24..48: curved convex branch/antler shaft + rounded dome tip
    const rings = 96;
    const segs = 64;
    const ringPts: Array<{ r: number; z: number }> = [];
    for (let i = 0; i <= rings; i++) {
      const t = i / rings;
      const z = t * 48;
      let r: number;
      if (z < 20) {
        r = 15 + 10 * Math.sin((z / 20) * Math.PI * 0.5);
      } else if (z <= 26) {
        // Concave fillet between body (z=20, R=25) and branch (z=26, R=8) with pinch valley
        const u = (z - 20) / 6;
        r = 25 - 17 * u - 3.5 * Math.sin(u * Math.PI);
      } else if (z < 42) {
        r = 8 + 1.5 * Math.sin(((z - 26) / 16) * Math.PI);
      } else {
        const capT = (z - 42) / 6;
        r = Math.max(0.2, 8 * Math.cos(capT * Math.PI * 0.49));
      }
      ringPts.push({ r, z });
    }

    const posList: number[] = [];
    for (let i = 0; i < rings; i++) {
      const p0 = ringPts[i];
      const p1 = ringPts[i + 1];
      for (let j = 0; j < segs; j++) {
        const a0 = (j / segs) * Math.PI * 2;
        const a1 = ((j + 1) / segs) * Math.PI * 2;
        const c0 = Math.cos(a0), s0 = Math.sin(a0);
        const c1 = Math.cos(a1), s1 = Math.sin(a1);
        const ax = p0.r * c0, ay = p0.r * s0, az = p0.z;
        const bx = p0.r * c1, by = p0.r * s1, bz = p0.z;
        const cx = p1.r * c1, cy = p1.r * s1, cz = p1.z;
        const dx = p1.r * c0, dy = p1.r * s0, dz = p1.z;
        posList.push(ax, ay, az, bx, by, bz, cx, cy, cz);
        posList.push(ax, ay, az, cx, cy, cz, dx, dy, dz);
      }
    }

    const mesh = {
      name: 'SmoothBranch',
      positions: new Float32Array(posList),
      faceToolheads: new Uint8Array(posList.length / 9),
    };
    const topo = analyzeTopology(mesh.positions);
    const normals = computePerTriangleNormals(mesh.positions);
    expect(topo.triCount).toBeGreaterThan(10000);

    // Pick a triangle high on the branch (z ≈ 36)
    let branchTri = 0;
    for (let t = 0; t < topo.triCount; t++) {
      if (mesh.positions[t * 9 + 2] > 35 && mesh.positions[t * 9 + 2] < 38) {
        branchTri = t;
        break;
      }
    }

    const smartBranch = collectSmartFillTriangles(mesh, topo, normals, branchTri, 35, false, 'smart', 82);
    // Should wrap 360° around the entire curved branch + tip, but stop at the concave fillet (z >= 20)
    expect(smartBranch.length).toBeGreaterThan(segs * 30);
    expect(smartBranch.length).toBeLessThan(topo.triCount * 0.65);
    for (let i = 0; i < smartBranch.length; i++) {
      expect(mesh.positions[smartBranch[i] * 9 + 2]).toBeGreaterThanOrEqual(19.5);
    }
  });

  it('Smart Part isolates embossed 3D text on a cube at default Auto (82%) sensitivity', async () => {
    const cube = createPrimitiveMeshData('cube', 30, 0);
    const textMesh = await createExtrudedTextMesh('U1', 18, 3, 0);
    for (let i = 0; i < textMesh.positions.length; i += 3) {
      textMesh.positions[i + 2] += 29.4;
    }
    const fused = await runManifoldBoolean(cube, textMesh, 'union', 'FusedText');
    const topo = analyzeTopology(fused.positions);
    const normals = computePerTriangleNormals(fused.positions);
    expect(topo.shellCount).toBe(1);

    // Find top-most triangle on letter 'U' (left half, x < 0, z >= 32)
    let uTopTri = 0;
    for (let t = 0; t < topo.triCount; t++) {
      const i = t * 9;
      if (fused.positions[i] < -2 && fused.positions[i + 2] > 32) {
        uTopTri = t;
        break;
      }
    }

    const smartU = collectSmartFillTriangles(fused, topo, normals, uTopTri, 35, false, 'smart', 82);
    expect(smartU.length).toBeGreaterThan(10);
    expect(smartU.length).toBeLessThan(topo.triCount * 0.7);
    for (let i = 0; i < smartU.length; i++) {
      const z = Math.min(
        fused.positions[smartU[i] * 9 + 2],
        fused.positions[smartU[i] * 9 + 5],
        fused.positions[smartU[i] * 9 + 8]
      );
      expect(z).toBeGreaterThanOrEqual(29.3);
    }
  });

  it('recognizes cohesive parts (head/face, horn, body) across dense fuzzy-skin displacement without confetti holes', () => {
    // Build a 1-shell watertight ~22,800-tri sculpture with Body, Concave Neck, Curved Head/Face,
    // Concave Horn Socket, and Slender Horn, perturbed with +-0.22 mm fuzzy skin noise.
    const latSegs = 96;
    const lonSegs = 120;
    const verts: number[] = [];
    const faceIdx: number[] = [];

    const radiusAt = (_nx: number, ny: number, nz: number, vHash: number): number => {
      // Smooth blend between lower body (r ~ 32) and head (r ~ 24), separated by a concave neck groove around nz = -0.22
      const headWeight = 0.5 + 0.5 * Math.tanh((nz + 0.22) * 10.0);
      const neckDist = (nz + 0.22) / 0.065;
      const neckPinch = 9.0 * Math.exp(-neckDist * neckDist);
      const dz = (nz - 0.25) / 0.28;
      const faceZBand = Math.exp(-dz * dz);
      const snout = ny > 0 ? 10.0 * Math.pow(ny, 1.5) * faceZBand : 0;
      let r = 32.0 * (1 - headWeight) + (24.0 + snout) * headWeight - neckPinch;

      // Top +Z horn centered on (0, 0, 1) with a concave socket groove around hornCos ~ 0.90
      const hornCos = nz;
      if (hornCos > 0.8) {
        const grooveDist = (hornCos - 0.9) / 0.025;
        const groove = 4.5 * Math.exp(-grooveDist * grooveDist);
        const spikeWeight = 0.5 + 0.5 * Math.tanh((hornCos - 0.92) * 80.0);
        const spike = spikeWeight * 28.0 * Math.max(0, (hornCos - 0.905) / 0.095);
        r = r - groove + spike;
      }
      // Fuzzy skin perturbation: +-0.22 mm deterministic pseudo-random displacement
      return r + vHash * 0.22;
    };

    // Bottom pole (index 0)
    verts.push(0, 0, -30.0);
    // Rings 1..latSegs-1
    for (let i = 1; i < latSegs; i++) {
      const phi = (i / latSegs) * Math.PI; // 0 at +Z, PI at -Z (generate bottom-to-top for outward CCW)
      const theta = Math.PI - phi; // 0 at -Z -> PI at +Z
      const sinT = Math.sin(theta);
      const nz = Math.cos(theta);
      for (let j = 0; j < lonSegs; j++) {
        const u = (j / lonSegs) * Math.PI * 2;
        const nx = sinT * Math.cos(u);
        const ny = sinT * Math.sin(u);
        const hash = Math.sin(i * 127.1 + j * 311.7) * 43758.5453;
        const vHash = ((hash - Math.floor(hash)) * 2 - 1);
        const r = radiusAt(nx, ny, nz, vHash);
        verts.push(nx * r, ny * r, nz * r + 60.0);
      }
    }
    // Shift bottom pole too
    verts[2] += 60.0;
    // Top pole (index 1 + (latSegs-1)*lonSegs)
    const topPoleIdx = 1 + (latSegs - 1) * lonSegs;
    const topR = radiusAt(0, 0, 1, 0.1);
    verts.push(0, 0, topR + 60.0);

    // Bottom fan
    for (let j = 0; j < lonSegs; j++) {
      const jNext = (j + 1) % lonSegs;
      faceIdx.push(0, 1 + jNext, 1 + j);
    }
    // Middle quads
    for (let i = 1; i < latSegs - 1; i++) {
      const row0 = 1 + (i - 1) * lonSegs;
      const row1 = 1 + i * lonSegs;
      for (let j = 0; j < lonSegs; j++) {
        const jNext = (j + 1) % lonSegs;
        faceIdx.push(row0 + j, row0 + jNext, row1 + jNext);
        faceIdx.push(row0 + j, row1 + jNext, row1 + j);
      }
    }
    // Top fan
    const lastRow = 1 + (latSegs - 2) * lonSegs;
    for (let j = 0; j < lonSegs; j++) {
      const jNext = (j + 1) % lonSegs;
      faceIdx.push(lastRow + j, lastRow + jNext, topPoleIdx);
    }

    const triCount = faceIdx.length / 3;
    const positions = new Float32Array(triCount * 9);
    const triCentroidNz = new Float32Array(triCount);
    const triCentroidNy = new Float32Array(triCount);
    for (let t = 0; t < triCount; t++) {
      const a = faceIdx[t * 3];
      const b = faceIdx[t * 3 + 1];
      const c = faceIdx[t * 3 + 2];
      for (let k = 0; k < 3; k++) {
        positions[t * 9 + k] = verts[a * 3 + k];
        positions[t * 9 + 3 + k] = verts[b * 3 + k];
        positions[t * 9 + 6 + k] = verts[c * 3 + k];
      }
      const cz = (verts[a * 3 + 2] + verts[b * 3 + 2] + verts[c * 3 + 2]) / 3 - 60.0;
      const cy = (verts[a * 3 + 1] + verts[b * 3 + 1] + verts[c * 3 + 1]) / 3;
      const cx = (verts[a * 3] + verts[b * 3] + verts[c * 3]) / 3;
      const len = Math.hypot(cx, cy, cz) || 1;
      triCentroidNz[t] = cz / len;
      triCentroidNy[t] = cy / len;
    }

    const fuzzyMesh = {
      name: 'FuzzySculpture',
      positions,
      faceToolheads: new Uint8Array(triCount),
    };
    const topo = analyzeTopology(fuzzyMesh.positions);
    expect(topo.shellCount).toBe(1);
    expect(topo.nonManifoldEdges).toBe(0);
    const normals = computePerTriangleNormals(fuzzyMesh.positions);

    // Find a triangle squarely on the fuzzy-skin snout/face (ny > 0.85, nz in [0.05, 0.35])
    let faceSeedTri = -1;
    let totalHeadTris = 0;
    for (let t = 0; t < triCount; t++) {
      const nz = triCentroidNz[t];
      if (nz > -0.15 && nz < 0.85) totalHeadTris++;
      if (faceSeedTri < 0 && triCentroidNy[t] > 0.85 && nz > 0.05 && nz < 0.35) {
        faceSeedTri = t;
      }
    }
    expect(faceSeedTri).toBeGreaterThanOrEqual(0);

    const smartHead = collectSmartFillTriangles(fuzzyMesh, topo, normals, faceSeedTri, 35, false, 'smart', 82);
    // Must fill the vast majority of the curved fuzzy-skin head/face without shattering into confetti,
    // and must NOT flood into the lower body or top horn!
    expect(smartHead.length).toBeGreaterThan(totalHeadTris * 0.65);
    expect(smartHead.length).toBeLessThan(triCount * 0.6);

    // Also test clicking the horn tip (lastRing / topPole) -> isolates just the horn without flooding the head
    const hornSeedTri = triCount - 1;
    const smartHorn = collectSmartFillTriangles(fuzzyMesh, topo, normals, hornSeedTri, 35, false, 'smart', 82);
    expect(smartHorn.length).toBeGreaterThan(200);
    expect(smartHorn.length).toBeLessThan(triCount * 0.25);
  });

  it('recognizes whole face/head, ear, and antler cleanly on ultra-dense ~64k-tri Bambu/Orca fuzzy-skin craters', () => {
    // Models small ~0.4 mm triangles (like 1.6M-tri deer sculpts) with ~1 mm wide multi-ring
    // fuzzy-skin ripples (+-0.25 mm) and concave joints between Body, Head/Face, Ear, and Antler.
    const latSegs = 160;
    const lonSegs = 200;
    const verts: number[] = [];
    const faceIdx: number[] = [];

    const evalRadius = (nx: number, ny: number, nz: number, j: number, i: number): number => {
      // Base lower body vs upper head separated by concave neck valley around nz = -0.20
      const headW = 0.5 + 0.5 * Math.tanh((nz + 0.2) * 12.0);
      const nDist = (nz + 0.2) / 0.06;
      const neckPinch = 9.5 * Math.exp(-nDist * nDist);
      const dz = (nz - 0.22) / 0.28;
      const snout = ny > 0 ? 11.0 * Math.pow(ny, 1.4) * Math.exp(-dz * dz) : 0;
      let r = 34.0 * (1 - headW) + (25.0 + snout) * headW - neckPinch;

      // Side ear protruding along +X around (0.88, -0.1, 0.46)
      const earDot = nx * 0.88 + ny * -0.1 + nz * 0.46;
      if (earDot > 0.85) {
        const gDist = (earDot - 0.91) / 0.025;
        const earGroove = 4.0 * Math.exp(-gDist * gDist);
        const earBump = earDot > 0.92 ? 15.0 * ((earDot - 0.92) / 0.08) : 0;
        r = r - earGroove + earBump;
      }

      // Top antler along +Z (nz > 0.84)
      if (nz > 0.84) {
        const aDist = (nz - 0.91) / 0.022;
        const antlerGroove = 4.5 * Math.exp(-aDist * aDist);
        const antlerSpike = nz > 0.92 ? 26.0 * ((nz - 0.92) / 0.08) : 0;
        r = r - antlerGroove + antlerSpike;
      }

      // Multi-frequency fuzzy skin craters spanning several 0.4mm triangles (~1mm wavelength)
      const crater = Math.sin(i * 1.9 + j * 2.3) * 0.14 + Math.cos(i * 3.1 - j * 2.7) * 0.11;
      return r + crater * Math.sin((i / latSegs) * Math.PI);
    };

    verts.push(0, 0, 36.0); // shifted by +70
    for (let i = 1; i < latSegs; i++) {
      const theta = Math.PI - (i / latSegs) * Math.PI;
      const sinT = Math.sin(theta);
      const nz = Math.cos(theta);
      for (let j = 0; j < lonSegs; j++) {
        const u = (j / lonSegs) * Math.PI * 2;
        const nx = sinT * Math.cos(u);
        const ny = sinT * Math.sin(u);
        const r = evalRadius(nx, ny, nz, j, i);
        verts.push(nx * r, ny * r, nz * r + 70.0);
      }
    }
    const topPoleIdx = 1 + (latSegs - 1) * lonSegs;
    const topR = evalRadius(0, 0, 1, 0, latSegs);
    verts.push(0, 0, topR + 70.0);

    for (let j = 0; j < lonSegs; j++) {
      const jNext = (j + 1) % lonSegs;
      faceIdx.push(0, 1 + jNext, 1 + j);
    }
    for (let i = 1; i < latSegs - 1; i++) {
      const row0 = 1 + (i - 1) * lonSegs;
      const row1 = 1 + i * lonSegs;
      for (let j = 0; j < lonSegs; j++) {
        const jNext = (j + 1) % lonSegs;
        faceIdx.push(row0 + j, row0 + jNext, row1 + jNext);
        faceIdx.push(row0 + j, row1 + jNext, row1 + j);
      }
    }
    const lastRow = 1 + (latSegs - 2) * lonSegs;
    for (let j = 0; j < lonSegs; j++) {
      const jNext = (j + 1) % lonSegs;
      faceIdx.push(lastRow + j, lastRow + jNext, topPoleIdx);
    }

    const triCount = faceIdx.length / 3;
    const positions = new Float32Array(triCount * 9);
    const triNz = new Float32Array(triCount);
    const triNy = new Float32Array(triCount);
    const triEarDot = new Float32Array(triCount);
    for (let t = 0; t < triCount; t++) {
      const a = faceIdx[t * 3];
      const b = faceIdx[t * 3 + 1];
      const c = faceIdx[t * 3 + 2];
      for (let k = 0; k < 3; k++) {
        positions[t * 9 + k] = verts[a * 3 + k];
        positions[t * 9 + 3 + k] = verts[b * 3 + k];
        positions[t * 9 + 6 + k] = verts[c * 3 + k];
      }
      const cx = (verts[a * 3] + verts[b * 3] + verts[c * 3]) / 3;
      const cy = (verts[a * 3 + 1] + verts[b * 3 + 1] + verts[c * 3 + 1]) / 3;
      const cz = (verts[a * 3 + 2] + verts[b * 3 + 2] + verts[c * 3 + 2]) / 3 - 70.0;
      const len = Math.hypot(cx, cy, cz) || 1;
      const nx = cx / len, ny = cy / len, nz = cz / len;
      triNz[t] = nz;
      triNy[t] = ny;
      triEarDot[t] = nx * 0.88 + ny * -0.1 + nz * 0.46;
    }

    const deerMesh = {
      name: 'DenseFuzzyDeerProxy',
      positions,
      faceToolheads: new Uint8Array(triCount),
    };
    const topo = analyzeTopology(deerMesh.positions);
    const normals = computePerTriangleNormals(deerMesh.positions);
    expect(topo.triCount).toBeGreaterThan(60000);

    let faceTri = -1;
    let foreheadTri = -1;
    let snoutTipTri = -1;
    let cheekTri = -1;
    let earTri = -1;
    let antlerTri = -1;
    let headCount = 0;
    for (let t = 0; t < triCount; t++) {
      const nz = triNz[t];
      const ny = triNy[t];
      const ed = triEarDot[t];
      if (nz > -0.12 && nz < 0.86 && ed < 0.9) headCount++;
      if (faceTri < 0 && ny > 0.85 && nz > 0.1 && nz < 0.4) faceTri = t;
      if (foreheadTri < 0 && ny > 0.55 && ny < 0.75 && nz > 0.62 && nz < 0.75) foreheadTri = t;
      if (snoutTipTri < 0 && ny > 0.95 && nz > 0.12 && nz < 0.32) snoutTipTri = t;
      if (cheekTri < 0 && ny > 0.3 && ny < 0.6 && nz > 0.1 && nz < 0.4 && ed < 0.45) cheekTri = t;
      if (earTri < 0 && ed > 0.96) earTri = t;
      if (antlerTri < 0 && nz > 0.96) antlerTri = t;
    }

    const startMs = performance.now();
    const smartFace = collectSmartFillTriangles(deerMesh, topo, normals, faceTri, 35, false, 'smart', 82);
    const elapsedMs = performance.now() - startMs;
    const smartEar = collectSmartFillTriangles(deerMesh, topo, normals, earTri, 35, false, 'smart', 82);
    const smartAntler = collectSmartFillTriangles(deerMesh, topo, normals, antlerTri, 35, false, 'smart', 82);

    expect(elapsedMs).toBeLessThan(2000);
    // Whole curved fuzzy-skin head/face selected solidly without confetti shattering
    expect(smartFace.length).toBeGreaterThan(headCount * 0.72);
    expect(smartFace.length).toBeLessThan(triCount * 0.58);
    // Forehead, nose bridge, snout tip, and side cheek must all unify into the exact same Head/Face part
    const faceSet = new Set<number>(Array.from(smartFace));
    expect(faceSet.has(foreheadTri)).toBe(true);
    expect(faceSet.has(snoutTipTri)).toBe(true);
    expect(faceSet.has(cheekTri)).toBe(true);
    // Ear and antler isolated as separate parts, and Lower Body separates cleanly from Head/Face
    const bodyTri = 10;
    const smartBody = collectSmartFillTriangles(deerMesh, topo, normals, bodyTri, 35, false, 'smart', 82);
    const bodySet = new Set<number>(Array.from(smartBody));
    expect(bodySet.has(snoutTipTri)).toBe(false);
    expect(bodySet.has(foreheadTri)).toBe(false);
    expect(smartEar.length).toBeGreaterThan(400);
    expect(smartEar.length).toBeLessThan(triCount * 0.15);
    expect(smartAntler.length).toBeGreaterThan(500);
    expect(smartAntler.length).toBeLessThan(triCount * 0.15);
  });

  it('draws continuous surface borders, smooths wavy closed boundaries, and colors enclosed parts without gaps', () => {
    // High-res sphere (~3,000 tris) representing a continuous sculpted head/body shell
    const sphereGeo = new THREE.SphereGeometry(20, 48, 32);
    const nonIdx = sphereGeo.toNonIndexed();
    const pos = new Float32Array(nonIdx.getAttribute('position').array as ArrayLike<number>);
    for (let i = 2; i < pos.length; i += 3) pos[i] += 25;
    sphereGeo.dispose();
    nonIdx.dispose();

    const triCount = Math.floor(pos.length / 9);
    const mesh = {
      name: 'BorderTestSphere',
      positions: pos,
      faceToolheads: new Uint8Array(triCount),
    };
    const topo = analyzeTopology(mesh.positions);
    const normals = computePerTriangleNormals(mesh.positions);

    // Draw a wobbly wavy equator loop around Z ≈ 25 (with +-2.5 mm hand wobble!)
    const segSteps = 28;
    const rawPts: number[] = [];
    for (let i = 0; i <= segSteps; i++) {
      const ang = (i / segSteps) * Math.PI * 2;
      const wobbleZ = 25 + Math.sin(ang * 5) * 2.5;
      const rXY = Math.sqrt(Math.max(1, 400 - (wobbleZ - 25) * (wobbleZ - 25)));
      rawPts.push(rXY * Math.cos(ang), rXY * Math.sin(ang), wobbleZ);
    }

    // Smooth the 3D polyline before rasterizing onto mesh surface
    const smoothedPts = smoothPolyline3D(new Float32Array(rawPts), true, 2.0, 6);
    const smoothGeo = new THREE.BufferGeometry();
    smoothGeo.setAttribute('position', new THREE.BufferAttribute(mesh.positions, 3));
    const bvh = new MeshBVH(smoothGeo, { maxLeafTris: 8, indirect: true } as any);

    const hitTris: number[] = [];
    const q = new THREE.Vector3();
    const tmp = { point: new THREE.Vector3(), distance: 0, faceIndex: 0 };
    for (let i = 0; i < Math.floor(smoothedPts.length / 3); i++) {
      q.set(smoothedPts[i * 3], smoothedPts[i * 3 + 1], smoothedPts[i * 3 + 2]);
      const res = bvh.closestPointToPoint(q, tmp as any);
      if (res && res.faceIndex != null) hitTris.push(res.faceIndex);
    }

    const mask = new Uint8Array(triCount);
    const centerline: number[] = [hitTris[0]];
    for (let i = 0; i < hitTris.length - 1; i++) {
      const seg = traceSurfaceBorderPath(mesh.positions, topo, hitTris[i], hitTris[i + 1]);
      for (let j = 1; j < seg.length; j++) centerline.push(seg[j]);
    }
    const closeBridge = traceSurfaceBorderPath(
      mesh.positions,
      topo,
      hitTris[hitTris.length - 1],
      hitTris[0]
    );
    for (let j = 1; j < closeBridge.length; j++) centerline.push(closeBridge[j]);
    stampBorderRibbon(mesh.positions, topo, mask, centerline, 1.8, 1);

    // Run enclosed-region boundary smoother
    const smoothed = smoothEnclosedBorders(mesh.positions, topo, mask, 1.8, 10);
    smoothGeo.dispose();
    expect(smoothed.regionCount).toBe(2);

    // Find a triangle near top pole (+Z ~ 44) and one near bottom pole (+Z ~ 6)
    let topTri = -1;
    let botTri = -1;
    for (let t = 0; t < triCount; t++) {
      const z = (mesh.positions[t * 9 + 2] + mesh.positions[t * 9 + 5] + mesh.positions[t * 9 + 8]) / 3;
      if (topTri < 0 && z > 42 && smoothed.mask[t] === 0) topTri = t;
      if (botTri < 0 && z < 8 && smoothed.mask[t] === 0) botTri = t;
    }
    expect(topTri).toBeGreaterThanOrEqual(0);
    expect(botTri).toBeGreaterThanOrEqual(0);

    // Paint upper hemisphere T1 using Smart Fill with user border mask
    const upperFill = collectSmartFillTriangles(
      mesh,
      topo,
      normals,
      topTri,
      35,
      false,
      'smart',
      82,
      bvh,
      smoothed.mask
    );
    expect(upperFill.length).toBeGreaterThan(triCount * 0.35);
    expect(upperFill.length).toBeLessThan(triCount * 0.65);

    const upperRes = smartFillByAngle(mesh, topo, normals, topTri, 35, 1, false, 'smart', 82, bvh, smoothed.mask);
    expect(upperRes.changed).toBe(true);

    // Paint lower hemisphere T2 -> must leave ZERO unpainted faces across the sphere!
    const lowerRes = smartFillByAngle(mesh, topo, normals, botTri, 35, 2, false, 'smart', 82, bvh, smoothed.mask);
    expect(lowerRes.changed).toBe(true);
    let unpainted = 0;
    for (let t = 0; t < triCount; t++) {
      if (mesh.faceToolheads[t] === 0) unpainted++;
    }
    expect(unpainted).toBe(0);

    // Verify overshoot tail-hook trimming removes pigtail ends and preserves clean closed loops
    const hookPts: number[] = [];
    for (let i = 0; i <= 24; i++) {
      const a = (i / 24) * Math.PI * 2;
      hookPts.push(10 * Math.cos(a), 10 * Math.sin(a), 0);
    }
    // Add an overshoot pigtail hook sticking outward
    hookPts.push(12.2, 0.4, -1.5, 13.5, 0.8, -2.5);
    const trimmedHook = trimOverlappingStrokeEnds(new Float32Array(hookPts), 2.5);
    expect(trimmedHook.autoClosed).toBe(true);
    expect(trimmedHook.points.length / 3).toBeLessThan(26);
    const splinePts = smoothGeometricSpline3D(trimmedHook.points, true, 1.5, 18);
    expect(splinePts.length).toBeGreaterThanOrEqual(18);

    // Verify collectBorderedPartTriangles directly does not cross borders
    const recheckTop = collectBorderedPartTriangles(mesh, topo, smoothed.mask, topTri, true);
    expect(recheckTop.length).toBeGreaterThan(triCount * 0.35);

    // Verify harmonic marching-triangles contour cutting creates watertight linear seams with 0 non-manifold edges
    const linearCut = cutMeshAlongSmoothContours(
      { name: 'SphereRaw', positions: new Float32Array(pos), faceToolheads: new Uint8Array(triCount) },
      topo,
      mask,
      null,
      18
    );
    expect(linearCut.regionCount).toBe(2);
    expect(linearCut.mesh).not.toBeNull();
    expect(linearCut.cutSegments).not.toBeNull();
    expect(linearCut.cutSegments!.length).toBeGreaterThan(120);

    // Verify 1D C2 spline + Euclidean SDF collapses ±2.5mm multi-lobe wiggles into a smooth linear contour
    let maxEqZDev = 0;
    let maxSlopeRatio = 0;
    const segs = linearCut.cutSegments!;
    for (let i = 0; i < segs.length; i += 6) {
      const dz0 = Math.abs(segs[i + 2] - 25);
      const dz1 = Math.abs(segs[i + 5] - 25);
      if (dz0 > maxEqZDev) maxEqZDev = dz0;
      if (dz1 > maxEqZDev) maxEqZDev = dz1;
      const segLen = Math.hypot(segs[i + 3] - segs[i], segs[i + 4] - segs[i + 1], segs[i + 5] - segs[i + 2]);
      if (segLen > 0.2) {
        const slopeRatio = Math.abs(segs[i + 5] - segs[i + 2]) / segLen;
        if (slopeRatio > maxSlopeRatio) maxSlopeRatio = slopeRatio;
      }
    }
    expect(maxEqZDev).toBeLessThan(1.4);
    expect(maxSlopeRatio).toBeLessThan(0.35);

    const splitMesh = linearCut.mesh!;
    const splitTopo = analyzeTopology(splitMesh.positions);
    const splitNormals = computePerTriangleNormals(splitMesh.positions);
    expect(splitTopo.shellCount).toBe(1);
    expect(splitTopo.nonManifoldEdges).toBe(0);

    let splitTopTri = -1;
    let splitBotTri = -1;
    for (let t = 0; t < splitTopo.triCount; t++) {
      const z = (splitMesh.positions[t * 9 + 2] + splitMesh.positions[t * 9 + 5] + splitMesh.positions[t * 9 + 8]) / 3;
      if (splitTopTri < 0 && z > 42) splitTopTri = t;
      if (splitBotTri < 0 && z < 8) splitBotTri = t;
    }
    const rTop = smartFillByAngle(
      splitMesh, splitTopo, splitNormals, splitTopTri, 35, 1, false, 'smart', 82, null, linearCut.openMask, linearCut.cutSegments
    );
    const rBot = smartFillByAngle(
      splitMesh, splitTopo, splitNormals, splitBotTri, 35, 2, false, 'smart', 82, null, linearCut.openMask, linearCut.cutSegments
    );
    expect(rTop.changed).toBe(true);
    expect(rBot.changed).toBe(true);
    let splitUnpainted = 0;
    for (let t = 0; t < splitTopo.triCount; t++) {
      if (splitMesh.faceToolheads[t] === 0) splitUnpainted++;
    }
    expect(splitUnpainted).toBe(0);

    // Draw a SECOND disjoint closed loop (e.g. Ear cap at X > 10) on top of the already-cut sphere,
    // verify nonManifoldEdges stays strictly 0 (fixes loop-2 corrupting loop-1!) and all 3 regions isolate cleanly.
    const capPts: number[] = [];
    for (let i = 0; i <= 20; i++) {
      const a = (i / 20) * Math.PI * 2;
      const cx = 14.0;
      const rYZ = Math.sqrt(Math.max(1, 400 - cx * cx));
      capPts.push(cx, rYZ * Math.cos(a), 25 + rYZ * Math.sin(a));
    }
    const splitBvhGeo = new THREE.BufferGeometry();
    splitBvhGeo.setAttribute('position', new THREE.BufferAttribute(splitMesh.positions, 3));
    const splitBvh = new MeshBVH(splitBvhGeo, { maxLeafTris: 8, indirect: true } as any);
    const capMask = new Uint8Array(splitTopo.triCount);
    const capHits: number[] = [];
    for (let i = 0; i < Math.floor(capPts.length / 3); i++) {
      q.set(capPts[i * 3], capPts[i * 3 + 1], capPts[i * 3 + 2]);
      const res = splitBvh.closestPointToPoint(q, tmp as any);
      if (res && res.faceIndex != null) capHits.push(res.faceIndex);
    }
    const capLine: number[] = [capHits[0]];
    for (let i = 0; i < capHits.length - 1; i++) {
      const seg = traceSurfaceBorderPath(splitMesh.positions, splitTopo, capHits[i], capHits[i + 1]);
      for (let j = 1; j < seg.length; j++) capLine.push(seg[j]);
    }
    const capClose = traceSurfaceBorderPath(splitMesh.positions, splitTopo, capHits[capHits.length - 1], capHits[0]);
    for (let j = 1; j < capClose.length; j++) capLine.push(capClose[j]);
    stampBorderRibbon(splitMesh.positions, splitTopo, capMask, capLine, 1.5, 1);
    splitBvhGeo.dispose();

    const cut2 = cutMeshAlongSmoothContours(splitMesh, splitTopo, capMask, linearCut.cutSegments, 24);
    expect(cut2.mesh).not.toBeNull();
    const topo2 = analyzeTopology(cut2.mesh!.positions);
    expect(topo2.shellCount).toBe(1);
    expect(topo2.nonManifoldEdges).toBe(0);

    // Also test explicit "Smooth Borders" re-smoothing on active cutSegments
    const reSmoothed = cutMeshAlongSmoothContours(cut2.mesh!, topo2, null, cut2.cutSegments, 36, true);
    expect(reSmoothed.mesh).not.toBeNull();
    const topo3 = analyzeTopology(reSmoothed.mesh!.positions);
    expect(topo3.shellCount).toBe(1);
    expect(topo3.nonManifoldEdges).toBe(0);
  });

  it('isolates narrow pinched teardrop contours on dense surfaces without leaking to the whole model', () => {
    const geo = new THREE.SphereGeometry(20, 96, 64);
    geo.rotateX(Math.PI / 2);
    geo.translate(0, 0, 25);
    const nonIdx = geo.toNonIndexed();
    geo.dispose();
    const pos = new Float32Array((nonIdx.attributes.position as THREE.BufferAttribute).array as Float32Array);
    nonIdx.dispose();

    const triCount = Math.floor(pos.length / 9);
    const mesh = { name: 'DenseSphere', positions: pos, faceToolheads: new Uint8Array(triCount) };
    const topo = analyzeTopology(mesh.positions);

    const bvhGeo = new THREE.BufferGeometry();
    bvhGeo.setAttribute('position', new THREE.BufferAttribute(mesh.positions, 3));
    const bvh = new MeshBVH(bvhGeo, { maxLeafTris: 8, indirect: true } as any);

    // Draw a narrow pinched loop (~5mm wide at waist, ~12mm tall, plus a bottom tail crossing like a figure-8)
    const rawPts: number[] = [];
    for (let i = 0; i <= 40; i++) {
      const a = (i / 40) * Math.PI * 2;
      const x = 3.2 * Math.sin(a) + 0.9 * Math.sin(2 * a);
      const z = 25 + 6.0 * Math.cos(a);
      const y = -Math.sqrt(Math.max(1, 400 - x * x - (z - 25) * (z - 25)));
      rawPts.push(x, y, z);
    }
    const q = new THREE.Vector3();
    const tmp = { point: new THREE.Vector3(), distance: 0, faceIndex: 0 };
    const hitTris: number[] = [];
    for (let i = 0; i < Math.floor(rawPts.length / 3); i++) {
      q.set(rawPts[i * 3], rawPts[i * 3 + 1], rawPts[i * 3 + 2]);
      const res = bvh.closestPointToPoint(q, tmp as any);
      if (res && res.faceIndex != null) hitTris.push(res.faceIndex);
    }
    const mask = new Uint8Array(triCount);
    const line: number[] = [hitTris[0]];
    for (let i = 0; i < hitTris.length - 1; i++) {
      const seg = traceSurfaceBorderPath(mesh.positions, topo, hitTris[i], hitTris[i + 1]);
      for (let j = 1; j < seg.length; j++) line.push(seg[j]);
    }
    stampBorderRibbon(mesh.positions, topo, mask, line, 1.2, 1);
    bvhGeo.dispose();

    const cutRes = cutMeshAlongSmoothContours(mesh, topo, mask, null, 18);
    expect(cutRes.mesh).not.toBeNull();
    expect(cutRes.cutSegments).not.toBeNull();

    const cutMesh = cutRes.mesh!;
    const cutTopo = analyzeTopology(cutMesh.positions);
    expect(cutTopo.nonManifoldEdges).toBe(0);

    // Pick center triangle of loop (x=0, y=-20, z=25) -> must stay strictly bounded inside loop (< 10% of mesh)
    let centerTri = -1;
    let bestD2 = Infinity;
    for (let t = 0; t < cutTopo.triCount; t++) {
      const p9 = t * 9;
      const cx = (cutMesh.positions[p9] + cutMesh.positions[p9 + 3] + cutMesh.positions[p9 + 6]) / 3;
      const cy = (cutMesh.positions[p9 + 1] + cutMesh.positions[p9 + 4] + cutMesh.positions[p9 + 7]) / 3;
      const cz = (cutMesh.positions[p9 + 2] + cutMesh.positions[p9 + 5] + cutMesh.positions[p9 + 8]) / 3;
      const d2 = cx * cx + (cy + 20) * (cy + 20) + (cz - 25) * (cz - 25);
      if (d2 < bestD2) { bestD2 = d2; centerTri = t; }
    }
    const filled = collectBorderedPartTriangles(
      cutMesh, cutTopo, cutRes.openMask, centerTri, false, cutRes.cutSegments
    );
    expect(filled.length).toBeGreaterThan(20);
    expect(filled.length).toBeLessThan(cutTopo.triCount * 0.15);

    // Explicitly re-smooth the active contour ("Smooth Borders") and confirm zero leaks afterwards
    const reSmoothedPinched = cutMeshAlongSmoothContours(cutMesh, cutTopo, null, cutRes.cutSegments, 36, true);
    expect(reSmoothedPinched.mesh).not.toBeNull();
    expect(reSmoothedPinched.cutSegments).not.toBeNull();
    const reMesh = reSmoothedPinched.mesh!;
    const reTopo = analyzeTopology(reMesh.positions);
    expect(reTopo.nonManifoldEdges).toBe(0);
    let reCenterTri = -1;
    let reBestD2 = Infinity;
    for (let t = 0; t < reTopo.triCount; t++) {
      const p9 = t * 9;
      const cx = (reMesh.positions[p9] + reMesh.positions[p9 + 3] + reMesh.positions[p9 + 6]) / 3;
      const cy = (reMesh.positions[p9 + 1] + reMesh.positions[p9 + 4] + reMesh.positions[p9 + 7]) / 3;
      const cz = (reMesh.positions[p9 + 2] + reMesh.positions[p9 + 5] + reMesh.positions[p9 + 8]) / 3;
      const d2 = cx * cx + (cy + 20) * (cy + 20) + (cz - 25) * (cz - 25);
      if (d2 < reBestD2) { reBestD2 = d2; reCenterTri = t; }
    }
    const reFilled = collectBorderedPartTriangles(
      reMesh, reTopo, reSmoothedPinched.openMask, reCenterTri, false, reSmoothedPinched.cutSegments
    );
    expect(reFilled.length).toBeGreaterThan(20);
    expect(reFilled.length).toBeLessThan(reTopo.triCount * 0.15);
  });

  it('Precision Edit colors & erases single or enlarged triangle regions back to original colors', () => {
    const sample = createGeometricBadgeSample();
    const orig = new Uint8Array(sample.faceToolheads);
    const mesh = { ...sample, originalToolheads: orig };

    // 1) Enlarged BVH region color with T3
    const normals = computePerTriangleNormals(mesh.positions);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(mesh.positions, 3));
    const bvh = new MeshBVH(geo, { maxLeafTris: 8, indirect: true } as any);
    const hitPt = new THREE.Vector3(mesh.positions[0], mesh.positions[1], mesh.positions[2]);
    const hitN = new THREE.Vector3(normals[0], normals[1], normals[2]);

    const areaTris = collectBrushTrianglesBVH(mesh, bvh, normals, hitPt, hitN, 6.0, 145);
    geo.dispose();
    expect(areaTris.length).toBeGreaterThan(3);

    const painted = applyPrecisionEditTriangles(mesh, areaTris, 3, false);
    expect(painted.length).toBeGreaterThan(0);
    for (const t of areaTris) {
      expect(mesh.faceToolheads[t]).toBe(3);
    }

    // 2) Erase single triangle and enlarged area back to originalToolheads
    applyPrecisionEditTriangles(mesh, [areaTris[0]], 1, true);
    expect(mesh.faceToolheads[areaTris[0]]).toBe(orig[areaTris[0]]);

    applyPrecisionEditTriangles(mesh, areaTris, 1, true);
    for (const t of areaTris) {
      expect(mesh.faceToolheads[t]).toBe(orig[t]);
    }
  });

  it('Texture Paint applies reptile/animal/fabric/random patterns and custom tiles cleanly', () => {
    // Subdivide a coarse primitive sphere into a watertight high-detail mesh first
    const baseSphere = createPrimitiveMeshData('sphere', 30, 0);
    const sphere = { ...baseSphere, originalToolheads: new Uint8Array(baseSphere.faceToolheads) };
    const sub1 = subdivideMeshMidpoint(sphere);
    const sub2 = subdivideMeshMidpoint(sub1);
    expect(sub2.faceToolheads.length).toBe(sphere.faceToolheads.length * 16);
    expect(sub2.originalToolheads?.length).toBe(sub2.faceToolheads.length);

    const subTopo = analyzeTopology(sub2.positions);
    expect(subTopo.shellCount).toBe(1);
    expect(subTopo.nonManifoldEdges).toBe(0);

    const normals = computePerTriangleNormals(sub2.positions);

    // Every pattern in TEXTURE_LIBRARY must produce multiple distinct toolheads on the 3D surface
    expect(TEXTURE_LIBRARY.length).toBeGreaterThanOrEqual(20);
    for (const pat of TEXTURE_LIBRARY) {
      const tile = getPatternTile(pat.id, 1337);
      expect(tile.length).toBe(128 * 128);
      const clone = { ...sub2, faceToolheads: new Uint8Array(sub2.faceToolheads) };
      const changed = applyTexturePaint(clone, normals, {
        patternId: pat.id,
        scaleMm: pat.defaultScaleMm,
        rotationDeg: 15,
        seed: 1337,
        toolheadMapping: [0, 1, 2, 3],
      });
      expect(changed).toBe(true);
      const st = computeMeshStats(clone);
      const activeToolheads = st.toolheadTriangles.filter((n) => n > 0).length;
      expect(activeToolheads).toBeGreaterThanOrEqual(2);
    }

    // Custom 4x4 checkerboard tile must also map directly onto 3D faces
    const customLevels = new Uint8Array([
      0, 3, 0, 3,
      3, 0, 3, 0,
      0, 3, 0, 3,
      3, 0, 3, 0,
    ]);
    const customMesh = { ...sub2, faceToolheads: new Uint8Array(sub2.faceToolheads) };
    const customChanged = applyTexturePaint(customMesh, normals, {
      patternId: 'custom',
      scaleMm: 16,
      rotationDeg: 0,
      seed: 1,
      toolheadMapping: [0, 1, 2, 3],
      customTile: { name: 'Checker', width: 4, height: 4, levels: customLevels },
    });
    expect(customChanged).toBe(true);
    const customStats = computeMeshStats(customMesh);
    expect(customStats.toolheadTriangles[0]).toBeGreaterThan(0);
    expect(customStats.toolheadTriangles[3]).toBeGreaterThan(0);

    // Printable Texture pipeline: auto-refines giant coarse triangles (20mm cube faces -> <=3.5mm)
    // stays manifold (0 non-manifold edges), keeps solid bed base at Z=0, and despeckles tiny dots.
    const coarseCube = createPrimitiveMeshData('cube', 20, 0);
    const printableRes = applyPrintableTexturePaint(coarseCube, {
      patternId: 'herringbone',
      scaleMm: 10,
      rotationDeg: 0,
      seed: 1337,
      toolheadMapping: [0, 1, 2, 3],
      projectionMode: 'triplanar-smooth',
      printClean: true,
      minFeatureMm: 1.2,
      solidBedBase: true,
    });
    expect(printableRes.changed).toBe(true);
    expect(printableRes.refinedTriangles).toBeGreaterThan(0);
    const refinedTopo = analyzeTopology(printableRes.mesh.positions);
    expect(refinedTopo.shellCount).toBe(1);
    expect(refinedTopo.nonManifoldEdges).toBe(0);

    // Top flat floor triangles must all be refined below 1.25mm edge length (no jagged giant floor triangles)
    const refP = printableRes.mesh.positions;
    let maxTopEdge = 0;
    for (let t = 0; t < refinedTopo.triCount; t++) {
      const p9 = t * 9;
      const cz = (refP[p9 + 2] + refP[p9 + 5] + refP[p9 + 8]) / 3;
      if (cz > 19.5) {
        const e0 = Math.hypot(refP[p9 + 3] - refP[p9], refP[p9 + 4] - refP[p9 + 1], refP[p9 + 5] - refP[p9 + 2]);
        const e1 = Math.hypot(refP[p9 + 6] - refP[p9 + 3], refP[p9 + 7] - refP[p9 + 4], refP[p9 + 8] - refP[p9 + 5]);
        const e2 = Math.hypot(refP[p9] - refP[p9 + 6], refP[p9 + 1] - refP[p9 + 7], refP[p9 + 2] - refP[p9 + 8]);
        maxTopEdge = Math.max(maxTopEdge, e0, e1, e2);
      }
    }
    expect(maxTopEdge).toBeLessThan(1.25);

    // Bottom bed-plate faces (Z ~ 0, downward normal) must stay solid toolhead 0 for Layer-1 adhesion
    const refPos = printableRes.mesh.positions;
    const refNorms = computePerTriangleNormals(refPos);
    let bottomFacesChecked = 0;
    for (let t = 0; t < refinedTopo.triCount; t++) {
      const cz = (refPos[t * 9 + 2] + refPos[t * 9 + 5] + refPos[t * 9 + 8]) / 3;
      if (cz <= 0.1 && refNorms[t * 3 + 2] < -0.9) {
        expect(printableRes.mesh.faceToolheads[t]).toBe(0);
        bottomFacesChecked++;
      }
    }
    expect(bottomFacesChecked).toBeGreaterThan(4);

    // Wrap 360 mode on subdivided sphere also produces clean multi-toolhead coverage
    const wrapRes = applyPrintableTexturePaint(sub2, {
      patternId: 'tiger-stripes',
      scaleMm: 20,
      rotationDeg: 25,
      seed: 42,
      toolheadMapping: [0, 1, 2, 3],
      projectionMode: 'wrap360',
      printClean: true,
      minFeatureMm: 1.2,
      solidBedBase: false,
    });
    expect(wrapRes.changed).toBe(true);
    const wrapStats = computeMeshStats(wrapRes.mesh);
    expect(wrapStats.toolheadTriangles.filter((n) => n > 0).length).toBeGreaterThanOrEqual(2);
    void refineLongEdgesForTexture;
  });

  it('exports Snapmaker U1 3MF with aligned assemble_item transform, sanitized ASCII name, and 0 non-manifold edges', async () => {
    const cube = createPrimitiveMeshData('cube', 60, 0);
    // Append a duplicate/degenerate sliver triangle and an emoji-prefixed name
    const origTris = cube.positions.length / 9;
    const extraPos = new Float32Array((origTris + 2) * 9);
    extraPos.set(cube.positions);
    // Duplicate of triangle 0 at end
    extraPos.set(cube.positions.subarray(0, 9), origTris * 9);
    // Collapsed sliver triangle sharing vertices at 1e-6 precision
    extraPos.set(
      [0, 0, 0, 0.000001, 0, 0, 10, 0, 0],
      (origTris + 1) * 9
    );
    const extraTh = new Uint8Array(origTris + 2);
    extraTh.set(cube.faceToolheads);
    extraTh[origTris] = 1;
    extraTh[origTris + 1] = 2;

    const dirtyMesh = {
      name: '🦌 Nordic Glow Deer - Fuzzy Skin LED Light-U1',
      positions: extraPos,
      faceToolheads: extraTh,
      originalToolheads: new Uint8Array(origTris + 2),
    };

    const blob = await export3MF(dirtyMesh, DEFAULT_TOOLHEADS, { centerOnBuildPlate: true });
    const zip = await JSZip.loadAsync(await blob.arrayBuffer());

    const rootXml = await zip.file('3D/3dmodel.model')!.async('string');
    const settingsXml = await zip.file('Metadata/model_settings.config')!.async('string');
    const objXml = await zip.file('3D/Objects/object_1.model')!.async('string');

    // Leading emoji stripped cleanly -> no "?" artifact in Snapmaker Orca
    expect(settingsXml).toContain('value="Nordic Glow Deer - Fuzzy Skin LED Light-U1"');
    expect(rootXml).not.toContain('🦌');

    // Both <build><item> and <assemble_item> use identical centered bed transform (135, 135, 0)
    expect(rootXml).toContain('transform="1 0 0 0 1 0 0 0 1 135 135 0"');
    expect(settingsXml).toContain('<assemble_item object_id="2" instance_id="0" transform="1 0 0 0 1 0 0 0 1 135 135 0" offset="0 0 0" />');

    // Collapsed + duplicate faces filtered out -> kept triangle count matches cube's original manifold 12 faces
    const triMatches = objXml.match(/<triangle\b/g) ?? [];
    expect(triMatches.length).toBe(origTris);
    expect(settingsXml).toContain(`face_count="${origTris}"`);

    // Re-importing exported 3MF confirms 0 non-manifold edges and preserved original mesh dimensions
    const reparsed = await parse3MF(await blob.arrayBuffer(), 'ReimportCheck');
    const topo = analyzeTopology(reparsed.mesh.positions);
    expect(topo.nonManifoldEdges).toBe(0);
    expect(topo.triCount).toBe(origTris);

    // repairMeshData preserves originalToolheads when cleaning mesh
    const repaired = repairMeshData(dirtyMesh);
    expect(repaired.repaired.originalToolheads?.length).toBe(repaired.repaired.faceToolheads.length);

    // Refined texture mesh exported to 3MF remains 100% watertight (0 non-manifold edges)
    const box = createPrimitiveMeshData('cube', 60, 0);
    const refined = applyPrintableTexturePaint(box, {
      patternId: 'honeycomb',
      scaleMm: 14,
      rotationDeg: 0,
      seed: 1,
      toolheadMapping: [0, 1, 2, 3],
      projectionMode: 'triplanar-smooth',
      printClean: true,
      minFeatureMm: 0.9,
      solidBedBase: true,
    });
    const refined3mf = await export3MF(refined.mesh, DEFAULT_TOOLHEADS, { centerOnBuildPlate: true });
    const reparsedRefined = await parse3MF(await refined3mf.arrayBuffer(), 'RefinedCheck');
    const refinedTopo = analyzeTopology(reparsedRefined.mesh.positions);
    expect(refinedTopo.nonManifoldEdges).toBe(0);
    expect(refinedTopo.invertedEdges).toBe(0);
  });

  it('transfers creator print settings from imported 3MF and adapts non-U1 settings for Snapmaker U1', async () => {
    const zip = new JSZip();
    zip.file(
      '3D/3dmodel.model',
      `<?xml version="1.0" encoding="UTF-8"?>
      <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
        <metadata name="Application">BambuStudio-01.09.03.50</metadata>
        <resources>
          <object id="1" type="model">
            <mesh>
              <vertices>
                <vertex x="0" y="0" z="0" />
                <vertex x="20" y="0" z="0" />
                <vertex x="0" y="20" z="0" />
                <vertex x="0" y="0" z="20" />
              </vertices>
              <triangles>
                <triangle v1="0" v2="2" v3="1" />
                <triangle v1="0" v2="1" v3="3" />
                <triangle v1="1" v2="2" v3="3" />
                <triangle v1="2" v2="0" v3="3" />
              </triangles>
            </mesh>
          </object>
        </resources>
        <build>
          <item objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0" />
        </build>
      </model>`
    );
    zip.file(
      'Metadata/model_settings.config',
      `<?xml version="1.0" encoding="UTF-8"?>
      <config>
        <object id="1">
          <metadata key="name" value="FuzzyDeer" />
          <metadata key="fuzzy_skin" value="external" />
          <metadata key="fuzzy_skin_thickness" value="0.35" />
          <part id="1" subtype="normal_part">
            <metadata key="extruder" value="1" />
          </part>
        </object>
      </config>`
    );
    zip.file(
      'Metadata/project_settings.config',
      JSON.stringify({
        printer_model: 'Bambu Lab X1 Carbon',
        printer_settings_id: 'Bambu Lab X1 Carbon 0.4 nozzle',
        print_settings_id: '0.16mm Optimal @BBL X1C',
        nozzle_diameter: ['0.4'],
        printable_area: ['0x0', '256x0', '256x256', '0x256'],
        printable_height: '256',
        bed_exclude_area: ['0x0', '18x0', '18x28', '0x28'],
        curr_bed_type: 'Engineering Plate',
        print_sequence: 'by object',
        layer_height: '0.16',
        wall_loops: '4',
        sparse_infill_density: '22%',
        sparse_infill_pattern: 'gyroid',
        fuzzy_skin: 'external',
        fuzzy_skin_point_distance: '0.8',
        wipe_tower_x: ['255'],
        wipe_tower_y: ['255'],
        machine_start_gcode: 'M400 ; Bambu cutter start',
        single_extruder_multi_material: '1',
        gcode_flavor: 'marlin',
        enable_arc_fitting: '1',
        enable_long_retraction_when_cut: '2',
        ooze_prevention: '0',
        standby_temperature_delta: '-5',
        retract_length_toolchange: ['2'],
        retraction_length: ['0.8'],
        solid_infill_filament: '0',
        sparse_infill_filament: '0',
        wall_filament: '0',
        tree_support_wall_count: '-1',
        raft_first_layer_expansion: '-1',
        outer_wall_speed: ['200'],
        support_speed: ['150'],
        default_acceleration: ['6000'],
        inner_wall_acceleration: ['0'],
        travel_jerk: '9',
        wipe_speed: '80%',
        fan_min_speed: ['60', '60', '60', '60'],
        fan_max_speed: ['80', '80', '80', '80'],
        fan_cooling_layer_time: ['80', '80', '80', '80'],
        slow_down_layer_time: ['6', '6', '6', '6'],
        additional_cooling_fan_speed: ['70', '70', '70', '70'],
        during_print_exhaust_fan_speed: ['70', '70', '70', '70'],
        complete_print_exhaust_fan_speed: ['70', '70', '70', '70'],
        vertical_shell_speed: ['80%'],
        optional_cooling_fan_speed: ['70'],
        slowdown_start_speed: ['1000'],
        default_ams_type: '-1',
        ams_nozzle_idx: '0',
        prime_tower_lift_height: '-1',
        flush_volumes_matrix: ['0', '200'],
        filament_colour: ['#FFFFFF', '#06B6D4', '#F97316', '#475569', '#000000', '#FF00FF'],
        filament_type: ['PLA', 'PETG', 'PLA', 'PLA', 'PLA', 'PLA'],
        nozzle_temperature: ['220', '245', '215', '215', '215', '215'],
      })
    );

    const parsed = await parse3MF(await zip.generateAsync({ type: 'arraybuffer' }), 'BambuFuzzy');
    expect(parsed.extractedFilaments).toEqual(['PLA', 'PETG', 'PLA', 'PLA']);
    expect(parsed.extractedPrintSettings?.rawProjectSettings?.wall_loops).toBe('4');
    expect(parsed.extractedPrintSettings?.objectOverrides?.fuzzy_skin_thickness).toBe('0.35');

    const exportedBlob = await export3MF(parsed.mesh, DEFAULT_TOOLHEADS, {
      centerOnBuildPlate: true,
      importedPrintSettings: parsed.extractedPrintSettings,
      transferPrintSettings: true,
    });
    const outZip = await JSZip.loadAsync(await exportedBlob.arrayBuffer());
    const outProj = JSON.parse(await outZip.file('Metadata/project_settings.config')!.async('string'));
    const outModelSettings = await outZip.file('Metadata/model_settings.config')!.async('string');

    // Preserved creator quality/process settings
    expect(outProj.layer_height).toBe('0.16');
    expect(outProj.wall_loops).toBe('4');
    expect(outProj.sparse_infill_density).toBe('22%');
    expect(outProj.fuzzy_skin).toBe('external');
    expect(outProj.fuzzy_skin_point_distance).toBe('0.8');
    expect(outProj.different_settings_to_system[0]).toContain('fuzzy_skin');
    expect(outModelSettings).toContain('key="fuzzy_skin_thickness" value="0.35"');

    // Adapted non-U1 settings for Snapmaker U1
    expect(outProj.printer_model).toBe('Snapmaker U1');
    expect(outProj.printer_settings_id).toBe('Snapmaker U1 (0.4 nozzle)');
    expect(outProj.print_settings_id).toBe('0.16 Optimal @Snapmaker U1 (0.4 nozzle)');
    expect(outProj.default_print_profile).toBe('0.16 Optimal @Snapmaker U1 (0.4 nozzle)');
    expect(outProj.print_compatible_printers).toEqual([
      'Snapmaker U1 (0.4 nozzle)',
      'Snapmaker U1 (0.4 nozzle)',
      'Snapmaker U1 (0.4 nozzle)',
      'Snapmaker U1 (0.4 nozzle)',
    ]);
    expect(outProj.nozzle_diameter).toEqual(['0.4', '0.4', '0.4', '0.4']);
    expect(outProj.printable_area).toEqual(['0.5x1', '270.5x1', '270.5x271', '0.5x271']);
    expect(outProj.printable_height).toBe('270.05');
    expect(outProj.bed_exclude_area).toEqual(['0x0', '0x0', '0x0', '0x0']);
    expect(outProj.curr_bed_type).toBe('Textured PEI Plate');
    expect(outProj.print_sequence).toBe('by layer');
    expect(outProj.wipe_tower_x).toEqual(['240', '240', '240', '240']);
    expect(outProj.wipe_tower_y).toEqual(['240', '240', '240', '240']);
    expect(outProj.gcode_flavor).toBe('klipper');
    expect(outProj.single_extruder_multi_material).toBe('0');
    expect(outProj.single_extruder_multi_material_priming).toBe('0');
    expect(outProj.enable_prime_tower).toBe('1');
    expect(outProj.purge_in_prime_tower).toBe('0');
    expect(outProj.enable_arc_fitting).toBe('0');
    expect(outProj.enable_long_retraction_when_cut).toBe('0');
    expect(outProj.ooze_prevention).toBe('1');
    expect(outProj.standby_temperature_delta).toBe('-150');
    expect(outProj.retract_length_toolchange).toEqual(['10', '10', '10', '10']);
    expect(outProj.retraction_length).toEqual(['1.5', '1.5', '1.5', '1.5']);
    expect(outProj.nozzle_type).toBe('hardened_steel');
    expect(outProj.extruder_clearance_radius).toBe('72.5');
    expect(outProj.machine_start_gcode).toContain('PRINT_START');
    expect(outProj.machine_start_gcode).not.toContain('Bambu cutter');
    expect(outProj.change_filament_gcode).toContain('SM_PRINT_PREEXTRUDE_FILAMENT');
    expect(outProj.flush_volumes_matrix).toEqual(['0', '230', '748', '586']);
    expect(outProj.nozzle_temperature).toEqual(['220', '245', '215', '215']);
    // Sanitized Bambu 2.x sentinels, unwrapped scalar speeds, and stripped foreign AMS keys
    expect(outProj.solid_infill_filament).toBe('1');
    expect(outProj.sparse_infill_filament).toBe('1');
    expect(outProj.wall_filament).toBe('1');
    expect(outProj.tree_support_wall_count).toBe('0');
    expect(outProj.raft_first_layer_expansion).toBe('2');
    expect(outProj.outer_wall_speed).toBe('200');
    expect(outProj.support_speed).toBe('150');
    // Applied Snapmaker U1 speed, acceleration, jerk & fan/cooling settings
    expect(outProj.default_acceleration).toBe('10000');
    expect(outProj.inner_wall_acceleration).toBe('10000');
    expect(outProj.travel_jerk).toBe('12');
    expect(outProj.wipe_speed).toBe('80%');
    expect(outProj.prime_volume).toBe('36');
    expect(outProj.role_based_wipe_speed).toBe('1');
    expect(outProj.bridge_acceleration).toBe('50%');
    expect(outProj.internal_solid_infill_acceleration).toBe('100%');
    expect(outProj.initial_layer_travel_speed).toBe('100%');
    expect(outProj.internal_bridge_speed).toBe('150%');
    expect(outProj.scarf_joint_speed).toBe('100%');
    expect(outProj.skirt_speed).toBe('50');
    expect(outProj.min_resonance_avoidance_speed).toBe('70');
    expect(outProj.max_resonance_avoidance_speed).toBe('120');
    expect(outProj.auxiliary_fan).toBe('1');
    expect(outProj.fan_speedup_overhangs).toBe('1');
    expect(outProj.fan_speedup_time).toBe('0');
    expect(outProj.fan_kickstart).toBe('0');
    expect(outProj.fan_min_speed).toEqual(['100', '100', '100', '100']);
    expect(outProj.fan_max_speed).toEqual(['100', '100', '100', '100']);
    expect(outProj.fan_cooling_layer_time).toEqual(['100', '100', '100', '100']);
    expect(outProj.slow_down_layer_time).toEqual(['10', '10', '10', '10']);
    expect(outProj.additional_cooling_fan_speed).toEqual(['100', '100', '100', '100']);
    expect(outProj.during_print_exhaust_fan_speed).toEqual(['100', '100', '100', '100']);
    expect(outProj.complete_print_exhaust_fan_speed).toEqual(['100', '100', '100', '100']);
    expect(outProj.internal_bridge_fan_speed).toEqual(['-1', '-1', '-1', '-1']);
    expect(outProj.support_material_interface_fan_speed).toEqual(['-1', '-1', '-1', '-1']);
    expect(outProj.dont_slow_down_outer_wall).toEqual(['0', '0', '0', '0']);
    expect(outProj.filament_bridge_speed).toEqual(['25', '25', '25', '25']);
    expect(outProj.filament_self_index).toEqual(['1', '2', '3', '4']);
    expect(outProj.head_wrap_detect_zone).toEqual([]);
    expect(outProj.vertical_shell_speed).toBeUndefined();
    expect(outProj.optional_cooling_fan_speed).toBeUndefined();
    expect(outProj.slowdown_start_speed).toBeUndefined();
    expect(outProj.default_ams_type).toBeUndefined();
    expect(outProj.ams_nozzle_idx).toBeUndefined();
    expect(outProj.prime_tower_lift_height).toBeUndefined();

    // Re-importing the exported U1 3MF still strips any injected Bambu 2.x keys and preserves 4-element arrays
    const reParsed = await parse3MF(await exportedBlob.arrayBuffer(), 'ReExportedU1');
    reParsed.extractedPrintSettings!.rawProjectSettings!.ams_test_key = '1';
    reParsed.extractedPrintSettings!.rawProjectSettings!.vertical_shell_speed = '80%';
    const reExportedBlob = await export3MF(reParsed.mesh, DEFAULT_TOOLHEADS, {
      centerOnBuildPlate: true,
      importedPrintSettings: reParsed.extractedPrintSettings,
      transferPrintSettings: true,
    });
    const reOutZip = await JSZip.loadAsync(await reExportedBlob.arrayBuffer());
    const reOutProj = JSON.parse(await reOutZip.file('Metadata/project_settings.config')!.async('string'));
    expect(reOutProj.ams_test_key).toBeUndefined();
    expect(reOutProj.vertical_shell_speed).toBeUndefined();
    expect(reOutProj.filament_bridge_speed).toEqual(['25', '25', '25', '25']);
    expect(reOutProj.fan_min_speed).toEqual(['100', '100', '100', '100']);

    // Verify extension-aligned rules: tree+adaptive layer -> tree_hybrid, 2*N filament arrays, selective diff merge
    const extAdapt = adaptPrintSettingsForSnapmakerU1(
      {
        rawProjectSettings: {
          printer_model: 'Bambu Lab A1 mini',
          print_settings_id: '0.20mm Standard @BBL A1M',
          layer_height: '0.2',
          adaptive_layer_height: '1',
          enable_support: '1',
          support_type: 'tree(auto)',
          support_style: 'organic',
          default_acceleration: ['6000'], // NOT in different_settings_to_system -> must remain U1's 10000
          different_settings_to_system: ['wall_loops;enable_support;support_type'],
          wall_loops: '3',
          nozzle_temperature: ['225', '220', '235', '220', '210', '220', '218', '220'], // Bambu 2*N paired format
        },
      },
      DEFAULT_TOOLHEADS
    );
    expect(extAdapt.projectSettings.print_settings_id).toBe('0.20 Standard @Snapmaker U1 (0.4 nozzle)');
    expect(extAdapt.projectSettings.default_acceleration).toBe('10000');
    expect(extAdapt.projectSettings.wipe_speed).toBe('50');
    expect(extAdapt.projectSettings.wall_loops).toBe('3');
    expect(extAdapt.projectSettings.support_style).toBe('tree_hybrid');
    expect(extAdapt.projectSettings.different_settings_to_system).toHaveLength(6);
    expect((extAdapt.projectSettings.different_settings_to_system as string[])[0]).toContain('support_style');
    expect(extAdapt.projectSettings.nozzle_temperature).toEqual(['225', '235', '210', '218']);
    expect(extAdapt.projectSettings.filament_adaptive_volumetric_speed).toEqual(['0', '0', '0', '0']);
    expect(extAdapt.projectSettings.filament_flush_temp).toEqual(['0', '0', '0', '0']);
    expect(extAdapt.projectSettings.best_object_pos).toBe('0.5,0.5');
    expect(extAdapt.projectSettings.bbl_calib_mark_logo).toBe('1');
    expect(extAdapt.projectSettings.host_type).toBe('octoprint');
  });

  it('detects multi-model plates via shells and 3MF object names and isolates all paint tools to the selected model', async () => {
    // 1. Two separate disconnected cubes on the same build plate (no faceParts)
    const leftCube = createPrimitiveMeshData('cube', 16, 0);
    for (let i = 0; i < leftCube.positions.length; i += 3) {
      leftCube.positions[i] -= 30;
    }
    const rightCube = createPrimitiveMeshData('cube', 16, 1);
    for (let i = 0; i < rightCube.positions.length; i += 3) {
      rightCube.positions[i] += 30;
    }

    const triPerCube = Math.floor(leftCube.positions.length / 9);
    const twoShellMesh = {
      name: 'TwoCubesPlate',
      positions: new Float32Array(leftCube.positions.length + rightCube.positions.length),
      faceToolheads: new Uint8Array(triPerCube * 2),
      originalToolheads: new Uint8Array(triPerCube * 2),
    };
    twoShellMesh.positions.set(leftCube.positions, 0);
    twoShellMesh.positions.set(rightCube.positions, leftCube.positions.length);
    twoShellMesh.faceToolheads.set(leftCube.faceToolheads, 0);
    twoShellMesh.faceToolheads.set(rightCube.faceToolheads, triPerCube);
    twoShellMesh.originalToolheads.set(twoShellMesh.faceToolheads);

    const extracted = extractPlateModels(twoShellMesh);
    expect(extracted.models.length).toBe(2);
    expect(extracted.models[0].name).toBe('Model 1');
    expect(extracted.models[1].name).toBe('Model 2');
    // Left cube sorted first
    expect(extracted.models[0].boundsMax[0]).toBeLessThan(0);
    expect(extracted.models[1].boundsMin[0]).toBeGreaterThan(0);

    const rightId = extracted.models[1].id;
    const rightMask = buildModelSelectionMask(twoShellMesh, rightId, extracted)!;
    expect(rightMask.length).toBe(triPerCube * 2);
    expect(rightMask[0]).toBe(0);
    expect(rightMask[triPerCube]).toBe(1);

    // Viewport geometry exposes aModelDim for dimming non-selected models
    const vpGeo = buildViewportGeometry(twoShellMesh);
    expect(vpGeo.getAttribute('aModelDim')).toBeDefined();

    // Paint tools with rightMask active must never alter leftCube triangles (indices 0..triPerCube-1)
    const normals = computePerTriangleNormals(twoShellMesh.positions);
    const topo = analyzeTopology(twoShellMesh.positions);

    // Smart Fill on leftCube triangle 0 is blocked when rightCube is selected
    const blockedFill = smartFillByAngle(
      twoShellMesh,
      topo,
      normals,
      0,
      45,
      3,
      false,
      'part',
      82,
      null,
      null,
      null,
      rightMask
    );
    expect(blockedFill.changed).toBe(false);
    expect(twoShellMesh.faceToolheads[0]).toBe(0);

    // Sphere brush centered near origin with huge radius (100mm) only paints rightCube when isolated
    const bvh = new MeshBVH(vpGeo, { indirect: true } as any);
    const brushPainted = paintSphereBrushBVH(
      twoShellMesh,
      bvh,
      normals,
      new THREE.Vector3(0, 0, 8),
      new THREE.Vector3(0, 0, 1),
      100,
      180,
      2,
      rightMask
    );
    expect(brushPainted).toBe(true);
    expect(twoShellMesh.faceToolheads.subarray(0, triPerCube).every((v) => v === 0)).toBe(true);
    expect(twoShellMesh.faceToolheads.subarray(triPerCube).some((v) => v === 2)).toBe(true);

    // Precision Edit cannot change leftCube triangles
    const precChanged = applyPrecisionEditTriangles(
      twoShellMesh,
      [0, 1, triPerCube, triPerCube + 1],
      3,
      false,
      rightMask
    );
    expect(precChanged.every((t) => t >= triPerCube)).toBe(true);
    expect(twoShellMesh.faceToolheads[0]).toBe(0);

    // Axis Range Paint across full X (-60..60) only touches rightCube
    applyAxisRangePaint(
      twoShellMesh,
      [{ id: 'b0', min: -60, max: 60, toolhead: 3 }],
      'x',
      rightMask
    );
    expect(twoShellMesh.faceToolheads.subarray(0, triPerCube).every((v) => v === 0)).toBe(true);
    expect(twoShellMesh.faceToolheads.subarray(triPerCube).every((v) => v === 3)).toBe(true);

    // Texture Paint only patterns rightCube while leaving leftCube untouched at T0
    const texRes = applyPrintableTexturePaint(twoShellMesh, {
      patternId: 'zebra-stripes',
      scaleMm: 6,
      rotationDeg: 0,
      seed: 1337,
      toolheadMapping: [0, 1, 2, 3],
      projectionMode: 'triplanar-smooth',
      printClean: true,
      solidBedBase: false,
      allowedMask: rightMask,
    });
    expect(texRes.changed).toBe(true);
    const postModels = extractPlateModels(texRes.mesh);
    expect(postModels.models.length).toBe(2);
    // Count T0 vs painted on left model (all original T0 because we only painted rightModel!)
    for (let t = 0; t < postModels.triModelIds.length; t++) {
      if (postModels.triModelIds[t] === postModels.models[0].id) {
        expect(texRes.mesh.faceToolheads[t]).toBe(0);
      }
    }

    // 2. Multi-object 3MF preserves custom model names into facePartNames and extractPlateModels
    const mkCubeXml = (id: string, name: string, xOff: number) => `
      <object id="${id}" name="${name}" type="model">
        <mesh>
          <vertices>
            <vertex x="${xOff}" y="0" z="0" /><vertex x="${xOff + 10}" y="0" z="0" />
            <vertex x="${xOff + 10}" y="10" z="0" /><vertex x="${xOff}" y="10" z="0" />
            <vertex x="${xOff}" y="0" z="10" /><vertex x="${xOff + 10}" y="0" z="10" />
            <vertex x="${xOff + 10}" y="10" z="10" /><vertex x="${xOff}" y="10" z="10" />
          </vertices>
          <triangles>
            <triangle v1="0" v2="2" v3="1" /><triangle v1="0" v2="3" v3="2" />
            <triangle v1="4" v2="5" v3="6" /><triangle v1="4" v2="6" v3="7" />
            <triangle v1="0" v2="1" v3="5" /><triangle v1="0" v2="5" v3="4" />
            <triangle v1="1" v2="2" v3="6" /><triangle v1="1" v2="6" v3="5" />
            <triangle v1="2" v2="3" v3="7" /><triangle v1="2" v2="7" v3="6" />
            <triangle v1="3" v2="0" v3="4" /><triangle v1="3" v2="4" v3="7" />
          </triangles>
        </mesh>
      </object>`;
    const zip = new JSZip();
    zip.file(
      '3D/3dmodel.model',
      `<?xml version="1.0" encoding="UTF-8"?>
      <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
        <resources>
          ${mkCubeXml('1', 'Dragon Body', 0)}
          ${mkCubeXml('2', 'Display Base', 40)}
        </resources>
        <build>
          <item objectid="1" />
          <item objectid="2" />
        </build>
      </model>`
    );
    const parsedMulti = await parse3MF(
      await zip.generateAsync({ type: 'arraybuffer' }),
      'MultiNamed'
    );
    const namedModels = extractPlateModels(parsedMulti.mesh);
    expect(namedModels.models.length).toBe(2);
    expect(namedModels.models.map((m) => m.name)).toEqual(['Dragon Body', 'Display Base']);
  });

  it('allows selecting multiple models simultaneously on a 3-model plate while keeping unselected models untouched', () => {
    const offsets = [-45, 0, 45];
    const cubes = offsets.map((dx) => {
      const c = createPrimitiveMeshData('cube', 14, 0);
      for (let i = 0; i < c.positions.length; i += 3) {
        c.positions[i] += dx;
      }
      return c;
    });
    const triPerCube = Math.floor(cubes[0].positions.length / 9);
    const triCount = triPerCube * 3;
    const mesh = {
      name: 'ThreeCubesPlate',
      positions: new Float32Array(cubes[0].positions.length * 3),
      faceToolheads: new Uint8Array(triCount),
      originalToolheads: new Uint8Array(triCount),
    };
    cubes.forEach((c, idx) => {
      mesh.positions.set(c.positions, idx * c.positions.length);
    });

    const extracted = extractPlateModels(mesh);
    expect(extracted.models.length).toBe(3);
    const [m1, m2, m3] = extracted.models;

    // Selecting ALL models simplifies mask to null (full plate unlocked)
    expect(buildModelSelectionMask(mesh, [m1.id, m2.id, m3.id], extracted)).toBeNull();

    // Select model 1 + model 3 together, leaving model 2 untouched
    const pairMask = buildModelSelectionMask(mesh, [m1.id, m3.id], extracted)!;
    expect(pairMask).not.toBeNull();
    expect(pairMask.length).toBe(triCount);

    // Paint both selected models together with Range Paint across full X
    const changed = applyAxisRangePaint(
      mesh,
      [{ id: 'all-x', min: -100, max: 100, toolhead: 2 }],
      'x',
      pairMask
    );
    expect(changed).toBe(true);

    // Apply texture paint onto m1 + m3 together
    const texRes = applyPrintableTexturePaint(mesh, {
      patternId: 'tiger-stripes',
      scaleMm: 5,
      rotationDeg: 0,
      seed: 99,
      toolheadMapping: [1, 2, 3, 1],
      projectionMode: 'triplanar-smooth',
      printClean: true,
      solidBedBase: false,
      allowedMask: pairMask,
    });
    expect(texRes.changed).toBe(true);

    const post = extractPlateModels(texRes.mesh);
    expect(post.models.length).toBe(3);
    for (let t = 0; t < post.triModelIds.length; t++) {
      const mId = post.triModelIds[t];
      if (mId === post.models[1].id) {
        // Middle model stayed untouched at T0
        expect(texRes.mesh.faceToolheads[t]).toBe(0);
      } else {
        // Both outer models were textured using toolheadMapping [1,2,3,1] (never T0)
        expect(texRes.mesh.faceToolheads[t]).not.toBe(0);
      }
    }
  });

  it('extracts 4 dominant colors from an uploaded RGBA image and matches closest filament palette swatches', () => {
    const w = 16;
    const h = 16;
    const rgba = new Uint8ClampedArray(w * h * 4);
    // Paint unequal area regions so coverage ordering & color-based (not grayscale) clustering are tested:
    // Largest area: Cream White [245, 244, 240], plus Emerald [16, 185, 129], Red-Orange [240, 68, 56], Charcoal [25, 32, 46]
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let rgb: [number, number, number];
        if (y < 10 && x < 10) rgb = [245, 244, 240];
        else if (y < 10) rgb = [16, 185, 129];
        else if (x < 9) rgb = [240, 68, 56];
        else rgb = [25, 32, 46];
        const o = (y * w + x) * 4;
        rgba[o] = rgb[0];
        rgba[o + 1] = rgb[1];
        rgba[o + 2] = rgb[2];
        rgba[o + 3] = 255;
      }
    }

    const res = extractQuantizedImageTexture(rgba, w, h, FILAMENT_PRESETS);
    // Every pixel quadrant maps cleanly to its own cluster (4 distinct level indices)
    expect(new Set(res.levels).size).toBe(4);
    // Largest quadrant maps to cluster 0 (default solid bed base)
    expect(res.levels[0]).toBe(0);
    // Matched swatches are all valid members of FILAMENT_PRESETS and distinct
    expect(res.matchedPaletteColors.every((c) => FILAMENT_PRESETS.includes(c))).toBe(true);
    expect(new Set(res.matchedPaletteColors).size).toBe(4);
    // Check specific perceptual matches
    expect(res.matchedPaletteColors[0]).toBe('#F8FAFC');
    expect(res.matchedPaletteColors).toContain('#10B981');
    expect(res.matchedPaletteColors).toContain('#EF4444');

    // Rematching to Matte & Earth PLA snaps strictly into that palette
    const earthHexes = FILAMENT_PRESET_PALETTES.find((p) => p.id === 'matte-earth')!.swatches.map(
      (s) => s.hex
    );
    const rematched = rematchPaletteColors(res.extractedColors, earthHexes);
    expect(rematched.every((c) => earthHexes.includes(c))).toBe(true);
    expect(new Set(rematched).size).toBe(4);
  });

  it('auto-detects 2-color and 3-color uploaded textures with anti-aliased edges and applies only matching toolheads', () => {
    // Simulated 2-color Tiger Stripe texture (Orange [245, 118, 22] + Black [15, 15, 18])
    // WITH anti-aliased edge transition pixels blended 50/50 between orange and black!
    const w = 32;
    const h = 32;
    const rgba2 = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const band = x % 8;
        let rgb: [number, number, number];
        if (band < 4) rgb = [245, 118, 22]; // Orange stripe
        else if (band === 4 || band === 7) rgb = [130, 66, 20]; // Anti-aliased brown transition edge!
        else rgb = [15, 15, 18]; // Black stripe
        const o = (y * w + x) * 4;
        rgba2[o] = rgb[0];
        rgba2[o + 1] = rgb[1];
        rgba2[o + 2] = rgb[2];
        rgba2[o + 3] = 255;
      }
    }

    const q2 = extractQuantizedImageTexture(rgba2, w, h, FILAMENT_PRESETS);
    expect(q2.colorCount).toBe(2);
    expect(q2.extractedColors.length).toBe(2);
    expect(q2.matchedPaletteColors.length).toBe(2);
    // Every pixel must map cleanly to ONLY 0 or 1 (no 2 or 3!)
    const usedLvls = new Set(q2.levels);
    expect(usedLvls.size).toBe(2);
    expect(usedLvls.has(2)).toBe(false);
    expect(usedLvls.has(3)).toBe(false);

    // Apply custom 2-color tile onto a 3D cube and confirm ONLY T0 & T1 appear on the mesh
    const cube = scaleMeshUniform(createPrimitiveMeshData('cube', 20, 0), 1);
    const painted = applyPrintableTexturePaint(cube, {
      patternId: 'custom',
      scaleMm: 12,
      rotationDeg: 0,
      seed: 1,
      toolheadMapping: [0, 1, 2, 3],
      customTile: {
        name: 'Tiger2',
        width: w,
        height: h,
        levels: q2.levels,
        colorCount: q2.colorCount,
        extractedColors: q2.extractedColors,
        matchedPaletteColors: q2.matchedPaletteColors,
      },
    });
    const usedToolheads = new Set(painted.mesh.faceToolheads);
    expect(usedToolheads.has(0) || usedToolheads.has(1)).toBe(true);
    expect(usedToolheads.has(2)).toBe(false);
    expect(usedToolheads.has(3)).toBe(false);

    // Explicit maxColors override forces 2 colors even on a 3-color image
    const rgba3 = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const rgb: [number, number, number] =
          x < 12 ? [245, 244, 240] : x < 22 ? [16, 185, 129] : [240, 68, 56];
        const o = (y * w + x) * 4;
        rgba3[o] = rgb[0];
        rgba3[o + 1] = rgb[1];
        rgba3[o + 2] = rgb[2];
        rgba3[o + 3] = 255;
      }
    }
    const q3Auto = extractQuantizedImageTexture(rgba3, w, h, FILAMENT_PRESETS, 0);
    expect(q3Auto.colorCount).toBe(3);
    expect(q3Auto.matchedPaletteColors.length).toBe(3);

    const q2Forced = extractQuantizedImageTexture(rgba3, w, h, FILAMENT_PRESETS, 2);
    expect(q2Forced.colorCount).toBe(2);
    expect(q2Forced.matchedPaletteColors.length).toBe(2);

    // Checkbox subset selection: choose only 2 specific extracted colors out of 3
    const subset = quantizeRgbaToSelectedColors(
      rgba3,
      w,
      h,
      [q3Auto.extractedColors[0], q3Auto.extractedColors[2]],
      FILAMENT_PRESETS
    );
    expect(subset.colorCount).toBe(2);
    expect(subset.matchedPaletteColors.length).toBe(2);
    expect(new Set(subset.levels)).toEqual(new Set([0, 1]));
  });

  it('collectAxisRangeTriangles previews picked ranges matching applyAxisRangePaint and respects allowedMask', () => {
    const leftCube = createPrimitiveMeshData('cube', 10, 0);
    const rightCube = createPrimitiveMeshData('cube', 10, 0);
    for (let i = 0; i < leftCube.positions.length; i += 3) {
      leftCube.positions[i] -= 25;
    }
    for (let i = 0; i < rightCube.positions.length; i += 3) {
      rightCube.positions[i] += 25;
    }
    const triPer = Math.floor(leftCube.positions.length / 9);
    const mesh = {
      name: 'TwoCubesRange',
      positions: new Float32Array(leftCube.positions.length + rightCube.positions.length),
      faceToolheads: new Uint8Array(triPer * 2),
    };
    mesh.positions.set(leftCube.positions, 0);
    mesh.positions.set(rightCube.positions, leftCube.positions.length);

    // Z range covering top half of the 10mm cubes (handles swapped hi/lo arguments too)
    const allTop = collectAxisRangeTriangles(mesh, 'z', 9.9, 5.1);
    expect(allTop.length).toBeGreaterThan(0);

    // Restrict mask strictly to right cube
    const rightOnlyMask = new Uint8Array(triPer * 2);
    rightOnlyMask.fill(1, triPer);
    const pickedRight = collectAxisRangeTriangles(mesh, 'z', 5.1, 9.9, rightOnlyMask);
    expect(pickedRight.length).toBeGreaterThan(0);
    expect(pickedRight.every((t) => t >= triPer)).toBe(true);

    // Apply range paint: slices crossing triangles along z=5.1 and z=9.9 cleanly (0 non-manifold edges)
    const changed = applyAxisRangePaint(
      mesh,
      [{ id: 'picked', min: 5.1, max: 9.9, toolhead: 2 }],
      'z',
      rightOnlyMask
    );
    expect(changed).toBe(true);
    expect(computeMeshStats(mesh).nonManifoldEdges).toBe(0);

    let paintedCount = 0;
    const totalAfter = Math.floor(mesh.positions.length / 9);
    for (let t = 0; t < totalAfter; t++) {
      const p9 = t * 9;
      const cx = (mesh.positions[p9] + mesh.positions[p9 + 3] + mesh.positions[p9 + 6]) / 3;
      const cz = (mesh.positions[p9 + 2] + mesh.positions[p9 + 5] + mesh.positions[p9 + 8]) / 3;
      if (cx < 0) {
        // Left cube completely untouched
        expect(mesh.faceToolheads[t]).toBe(0);
      } else if (mesh.faceToolheads[t] === 2) {
        paintedCount++;
        expect(cz).toBeGreaterThanOrEqual(5.1 - 1e-4);
        expect(cz).toBeLessThanOrEqual(9.9 + 1e-4);
      } else {
        expect(cz < 5.1 + 1e-4 || cz > 9.9 - 1e-4).toBe(true);
      }
    }
    expect(paintedCount).toBeGreaterThan(0);

    // Narrower picked band wins over a wider overlapping base band on the right cube
    const postModels = extractPlateModels(mesh);
    const rightPostMask = buildModelSelectionMask(mesh, postModels.models[1].id, postModels)!;
    applyAxisRangePaint(
      mesh,
      [
        { id: 'wide', min: 0, max: 10, toolhead: 1 },
        { id: 'narrow-picked', min: 5.1, max: 9.9, toolhead: 3 },
      ],
      'z',
      rightPostMask
    );
    expect(computeMeshStats(mesh).nonManifoldEdges).toBe(0);
    for (let t = 0; t < Math.floor(mesh.positions.length / 9); t++) {
      const p9 = t * 9;
      const cx = (mesh.positions[p9] + mesh.positions[p9 + 3] + mesh.positions[p9 + 6]) / 3;
      const cz = (mesh.positions[p9 + 2] + mesh.positions[p9 + 5] + mesh.positions[p9 + 8]) / 3;
      if (cx > 0 && cz > 5.1 + 1e-3 && cz < 9.9 - 1e-3) {
        expect(mesh.faceToolheads[t]).toBe(3);
      }
    }
  });

  it('rotates on X/Y/Z, scales per-axis, and moves models to any point on the plate with optional model isolation', () => {
    // 1. Asymmetric box (20 x 10 x 6) scaled via scaleMeshAxes
    const box = scaleMeshAxes(createPrimitiveMeshData('cube', 10, 0), 2, 1, 0.6);
    const st0 = computeMeshStats(box);
    expect(st0.dimensions[0]).toBeCloseTo(20, 3);
    expect(st0.dimensions[1]).toBeCloseTo(10, 3);
    expect(st0.dimensions[2]).toBeCloseTo(6, 3);

    // Rotate +90° around X -> Y becomes Z (10mm height) and Z becomes Y (6mm depth), dropped flush to Z=0
    const rotX = rotateMeshAxis(box, 'x', 90, true);
    const stRotX = computeMeshStats(rotX);
    expect(stRotX.dimensions[0]).toBeCloseTo(20, 3);
    expect(stRotX.dimensions[1]).toBeCloseTo(6, 3);
    expect(stRotX.dimensions[2]).toBeCloseTo(10, 3);
    expect(stRotX.boundsMin[2]).toBeCloseTo(0, 3);

    // Rotate +90° around Y -> X becomes Z (20mm height) and Z becomes X (6mm width)
    const rotY = rotateMeshAxis(box, 'y', 90, true);
    const stRotY = computeMeshStats(rotY);
    expect(stRotY.dimensions[0]).toBeCloseTo(6, 3);
    expect(stRotY.dimensions[1]).toBeCloseTo(10, 3);
    expect(stRotY.dimensions[2]).toBeCloseTo(20, 3);
    expect(stRotY.boundsMin[2]).toBeCloseTo(0, 3);

    // Rotate +90° around Z -> X and Y swap (10 x 20 x 6)
    const rotZ = rotateMeshAxis(box, 'z', 90, false);
    const stRotZ = computeMeshStats(rotZ);
    expect(stRotZ.dimensions[0]).toBeCloseTo(10, 3);
    expect(stRotZ.dimensions[1]).toBeCloseTo(20, 3);
    expect(stRotZ.dimensions[2]).toBeCloseTo(6, 3);

    // Move to arbitrary plate point (65, -45, 2)
    const moved = moveMeshToPlatePoint(box, 65, -45, 2);
    const stMoved = computeMeshStats(moved);
    expect((stMoved.boundsMin[0] + stMoved.boundsMax[0]) / 2).toBeCloseTo(65, 3);
    expect((stMoved.boundsMin[1] + stMoved.boundsMax[1]) / 2).toBeCloseTo(-45, 3);
    expect(stMoved.boundsMin[2]).toBeCloseTo(2, 3);

    // Multi-model isolation: moving only model 2 leaves model 1 fixed
    const left = moveMeshToPlatePoint(createPrimitiveMeshData('cube', 10, 0), -30, 0, 0);
    const right = moveMeshToPlatePoint(createPrimitiveMeshData('cube', 10, 1), 30, 0, 0);
    const triPer = Math.floor(left.positions.length / 9);
    const two = {
      name: 'TwoMove',
      positions: new Float32Array(left.positions.length + right.positions.length),
      faceToolheads: new Uint8Array(triPer * 2),
    };
    two.positions.set(left.positions, 0);
    two.positions.set(right.positions, left.positions.length);
    const rightMask = new Uint8Array(triPer * 2);
    rightMask.fill(1, triPer);
    const movedRightOnly = moveMeshToPlatePoint(two, 80, 70, 0, rightMask);
    const modelsAfter = extractPlateModels(movedRightOnly).models;
    expect(modelsAfter.length).toBe(2);
    expect((modelsAfter[0].boundsMin[0] + modelsAfter[0].boundsMax[0]) / 2).toBeCloseTo(-30, 3);
    expect((modelsAfter[1].boundsMin[0] + modelsAfter[1].boundsMax[0]) / 2).toBeCloseTo(80, 3);
    expect((modelsAfter[1].boundsMin[1] + modelsAfter[1].boundsMax[1]) / 2).toBeCloseTo(70, 3);
  });
});

describe('Smart Fill By Angle Cursor Area Selection', () => {
  it('selects visible front-facing triangles in box and lasso screen regions, expands by angle, and paints', () => {
    const left = moveMeshToPlatePoint(createPrimitiveMeshData('cube', 10, 0), -25, 0, 0);
    const right = moveMeshToPlatePoint(createPrimitiveMeshData('cube', 10, 0), 25, 0, 0);
    const triPer = Math.floor(left.positions.length / 9);
    const twoCubes = {
      name: 'TwoCubesArea',
      positions: new Float32Array(left.positions.length + right.positions.length),
      faceToolheads: new Uint8Array(triPer * 2),
    };
    twoCubes.positions.set(left.positions, 0);
    twoCubes.positions.set(right.positions, left.positions.length);

    const normals = computePerTriangleNormals(twoCubes.positions);
    const topo = analyzeTopology(twoCubes.positions);

    const camera = new THREE.PerspectiveCamera(45, 800 / 600, 0.1, 500);
    camera.position.set(0, 0, 120);
    camera.up.set(0, 1, 0);
    camera.lookAt(0, 0, 5);
    camera.updateMatrixWorld();
    camera.updateProjectionMatrix();
    const viewProj = new THREE.Matrix4().multiplyMatrices(
      camera.projectionMatrix,
      camera.matrixWorldInverse
    );
    const camPos: [number, number, number] = [camera.position.x, camera.position.y, camera.position.z];

    // 1. Box over right half of viewport selects only the right cube's direct-faced top (+Z) triangles (neglecting steep ~80 deg side wall)
    const boxRight = collectAreaTrianglesInScreenRegion(
      twoCubes,
      normals,
      viewProj.elements,
      camPos,
      800,
      600,
      { shape: 'box', minX: 410, minY: 100, maxX: 780, maxY: 500 },
      { frontFacingOnly: true }
    );
    expect(boxRight.length).toBe(2);
    for (const tri of boxRight) {
      expect(tri).toBeGreaterThanOrEqual(triPer);
    }

    // 2. Lasso over left half selects only the left cube's direct-faced top (+Z) triangles (2 tris)
    const lassoLeft = collectAreaTrianglesInScreenRegion(
      twoCubes,
      normals,
      viewProj.elements,
      camPos,
      800,
      600,
      {
        shape: 'lasso',
        minX: 20,
        minY: 100,
        maxX: 390,
        maxY: 500,
        points: [
          { x: 20, y: 100 },
          { x: 390, y: 100 },
          { x: 390, y: 500 },
          { x: 20, y: 500 },
        ],
      },
      { frontFacingOnly: true }
    );
    expect(lassoLeft.length).toBe(2);
    for (const tri of lassoLeft) {
      expect(tri).toBeLessThan(triPer);
    }

    // 3. allowedMask isolates selection to masked model
    const rightOnlyMask = new Uint8Array(triPer * 2);
    rightOnlyMask.fill(1, triPer);
    const fullBoxWithMask = collectAreaTrianglesInScreenRegion(
      twoCubes,
      normals,
      viewProj.elements,
      camPos,
      800,
      600,
      { shape: 'box', minX: 0, minY: 0, maxX: 800, maxY: 600 },
      { frontFacingOnly: true, allowedMask: rightOnlyMask }
    );
    expect(fullBoxWithMask.length).toBe(2);
    for (const tri of fullBoxWithMask) {
      expect(tri).toBeGreaterThanOrEqual(triPer);
    }

    // 4. expandSelectionByAngle grows 1 top triangle of the right cube to both coplanar top triangles without crossing 90 deg edges
    const rightTopTri = Array.from(boxRight).find((t) => normals[t * 3 + 2] > 0.9)!;
    const expanded = expandSelectionByAngle(twoCubes, topo, normals, [rightTopTri], 35, false, rightOnlyMask);
    expect(expanded.length).toBe(2);

    // 5. applyToolheadToTriangles paints only the selected triangles cleanly
    const painted = applyToolheadToTriangles(twoCubes, boxRight, 2, rightOnlyMask);
    expect(painted.changed).toBe(true);
    expect(painted.paintedCount).toBe(2);
    expect(twoCubes.faceToolheads[boxRight[0]]).toBe(2);
    expect(twoCubes.faceToolheads[lassoLeft[0]]).toBe(0);
  });

  it('excludes occluded rear surfaces behind foreground geometry so area selection projects only onto visible surface', () => {
    const front = moveMeshToPlatePoint(createPrimitiveMeshData('cube', 14, 0), 0, 0, 50);
    const back = moveMeshToPlatePoint(createPrimitiveMeshData('cube', 40, 0), 0, 0, 0);
    const frontTris = Math.floor(front.positions.length / 9);
    const backTris = Math.floor(back.positions.length / 9);
    const stacked = {
      name: 'StackedOcclusion',
      positions: new Float32Array(front.positions.length + back.positions.length),
      faceToolheads: new Uint8Array(frontTris + backTris),
    };
    stacked.positions.set(front.positions, 0);
    stacked.positions.set(back.positions, front.positions.length);

    const normals = computePerTriangleNormals(stacked.positions);
    const topo = analyzeTopology(stacked.positions);
    const camera = new THREE.PerspectiveCamera(45, 800 / 600, 0.5, 3000);
    camera.position.set(0, 0, 120);
    camera.up.set(0, 1, 0);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    camera.updateProjectionMatrix();
    const viewProj = new THREE.Matrix4().multiplyMatrices(
      camera.projectionMatrix,
      camera.matrixWorldInverse
    );
    const camPos: [number, number, number] = [camera.position.x, camera.position.y, camera.position.z];

    // Small center box strictly over the front cube's +Z face (which occludes the center of the larger back cube)
    const box = { shape: 'box' as const, minX: 375, minY: 275, maxX: 425, maxY: 325 };

    const withoutOcclusion = collectAreaTrianglesInScreenRegion(
      stacked,
      normals,
      viewProj.elements,
      camPos,
      800,
      600,
      box,
      { frontFacingOnly: true, occludeHidden: false }
    );
    expect(withoutOcclusion.length).toBe(4);

    const withOcclusion = collectAreaTrianglesInScreenRegion(
      stacked,
      normals,
      viewProj.elements,
      camPos,
      800,
      600,
      box,
      { frontFacingOnly: true, occludeHidden: true }
    );
    expect(withOcclusion.length).toBe(2);
    for (const tri of withOcclusion) {
      expect(tri).toBeLessThan(frontTris);
    }

    // Even when a wider screen box spills past the front face onto the visible back body, seeding on the front face stays strictly on the front surface
    const wideBox = { shape: 'box' as const, minX: 150, minY: 100, maxX: 650, maxY: 500 };
    const seededOnFront = collectAreaTrianglesInScreenRegion(
      stacked,
      normals,
      viewProj.elements,
      camPos,
      800,
      600,
      wideBox,
      {
        frontFacingOnly: true,
        occludeHidden: true,
        seedFaceIndex: withOcclusion[0],
        topology: topo,
      }
    );
    expect(seededOnFront.length).toBe(2);
    for (const tri of seededOnFront) {
      expect(tri).toBeLessThan(frontTris);
    }

    // Seeded on a cube's +Z top face viewed at 45 deg neglects orthogonal 90 deg -Y side face even inside the same screen box
    const singleCube = createPrimitiveMeshData('cube', 20, 0);
    const cNormals = computePerTriangleNormals(singleCube.positions);
    const cTopo = analyzeTopology(singleCube.positions);
    const cam45 = new THREE.PerspectiveCamera(45, 800 / 600, 0.5, 3000);
    cam45.position.set(0, -60, 70);
    cam45.up.set(0, 0, 1);
    cam45.lookAt(0, 0, 10);
    cam45.updateMatrixWorld();
    cam45.updateProjectionMatrix();
    const vp45 = new THREE.Matrix4().multiplyMatrices(cam45.projectionMatrix, cam45.matrixWorldInverse);
    let topTri = 0;
    for (let t = 0; t < cNormals.length / 3; t++) {
      if (cNormals[t * 3 + 2] > 0.9) {
        topTri = t;
        break;
      }
    }
    const onlyDirectTop = collectAreaTrianglesInScreenRegion(
      singleCube,
      cNormals,
      vp45.elements,
      [cam45.position.x, cam45.position.y, cam45.position.z],
      800,
      600,
      { shape: 'box', minX: 0, minY: 0, maxX: 800, maxY: 600 },
      { frontFacingOnly: true, occludeHidden: true, seedFaceIndex: topTri, topology: cTopo }
    );
    expect(onlyDirectTop.length).toBe(2);
    for (const tri of onlyDirectTop) {
      expect(cNormals[tri * 3 + 2]).toBeGreaterThan(0.9);
    }
  });

  it('Texture Paint leaves all previously painted areas untouched when preservePaintedAreas is set', () => {
    const cube = createPrimitiveMeshData('cube', 20, 0);
    cube.originalToolheads = new Uint8Array(cube.faceToolheads); // all T1 originally
    const cNormals = computePerTriangleNormals(cube.positions);
    // Simulate user painting +Z top face with T3 (2) and +X side face with T2 (1)
    let topCount = 0;
    let rightCount = 0;
    for (let t = 0; t < cube.faceToolheads.length; t++) {
      if (cNormals[t * 3 + 2] > 0.9) {
        cube.faceToolheads[t] = 2;
        topCount++;
      } else if (cNormals[t * 3] > 0.9) {
        cube.faceToolheads[t] = 1;
        rightCount++;
      }
    }
    expect(topCount).toBe(2);
    expect(rightCount).toBe(2);

    const res = applyPrintableTexturePaint(cube, {
      patternId: 'tiger-stripes',
      scaleMm: 10,
      rotationDeg: 0,
      seed: 1337,
      toolheadMapping: [0, 1, 2, 3],
      projectionMode: 'triplanar-smooth',
      printClean: true,
      solidBedBase: false,
      preservePaintedAreas: true,
    });

    expect(res.changed).toBe(true);
    const outNormals = computePerTriangleNormals(res.mesh.positions);
    let topStillT3 = 0;
    let rightStillT2 = 0;
    const unpaintedColors = new Set<number>();
    for (let t = 0; t < res.mesh.faceToolheads.length; t++) {
      if (outNormals[t * 3 + 2] > 0.9) {
        expect(res.mesh.faceToolheads[t]).toBe(2);
        topStillT3++;
      } else if (outNormals[t * 3] > 0.9) {
        expect(res.mesh.faceToolheads[t]).toBe(1);
        rightStillT2++;
      } else {
        unpaintedColors.add(res.mesh.faceToolheads[t]);
      }
    }
    expect(topStillT3).toBeGreaterThanOrEqual(2);
    expect(rightStillT2).toBeGreaterThanOrEqual(2);
    expect(unpaintedColors.size).toBeGreaterThan(1);

    // When every triangle has already been painted away from originalToolheads, nothing changes
    cube.faceToolheads.fill(3);
    const noopRes = applyPrintableTexturePaint(cube, {
      patternId: 'tiger-stripes',
      scaleMm: 10,
      rotationDeg: 0,
      seed: 1337,
      toolheadMapping: [0, 1, 2, 3],
      preservePaintedAreas: true,
    });
    expect(noopRes.changed).toBe(false);
  });

  it('Printability & Repair detects overhangs, bed fit, inverted normals, and preserves painted & original toolheads across manifoldCleanup', async () => {
    // Sphere has overhanging bottom hemisphere (>45 deg); cube on Z=0 has 0 overhangs
    const sphere = createPrimitiveMeshData('sphere', 30, 0);
    sphere.originalToolheads = new Uint8Array(sphere.faceToolheads);
    // Paint upper hemisphere triangles T2 (1)
    const sNormals = computePerTriangleNormals(sphere.positions);
    for (let t = 0; t < sphere.faceToolheads.length; t++) {
      if (sNormals[t * 3 + 2] > 0.5) sphere.faceToolheads[t] = 1;
    }

    const sphereStats = computeMeshStats(sphere);
    expect(sphereStats.overhangTriangles).toBeGreaterThan(0);
    expect(sphereStats.fitsBuildVolume).toBe(true);
    expect(sphereStats.nonManifoldEdges).toBe(0);
    expect(sphereStats.invertedNormals).toBe(0);

    // Oversized mesh exceeds 270^3 build volume
    const giant = createPrimitiveMeshData('cube', 300, 0);
    expect(computeMeshStats(giant).fitsBuildVolume).toBe(false);

    // Flip winding of one triangle + add a degenerate triangle -> repairMeshData fixes both
    const cube = createPrimitiveMeshData('cube', 20, 0);
    const flipPos = new Float32Array(cube.positions.length + 9);
    flipPos.set(cube.positions);
    flipPos.set([0, 0, 0, 0, 0, 0, 1, 0, 0], cube.positions.length); // degenerate zero-area tri
    const flipTh = new Uint8Array(cube.faceToolheads.length + 1);
    flipTh.set(cube.faceToolheads);
    const tx = flipPos[3], ty = flipPos[4], tz = flipPos[5];
    flipPos[3] = flipPos[6]; flipPos[4] = flipPos[7]; flipPos[5] = flipPos[8];
    flipPos[6] = tx; flipPos[7] = ty; flipPos[8] = tz;
    const dirtyCube = { name: 'DirtyCube', positions: flipPos, faceToolheads: flipTh };
    const beforeDirty = computeMeshStats(dirtyCube);
    expect(beforeDirty.invertedNormals).toBeGreaterThan(0);
    const repaired = repairMeshData(dirtyCube);
    expect(repaired.removedDegenerate).toBe(1);
    expect(repaired.flippedTriangles).toBeGreaterThan(0);
    expect(computeMeshStats(repaired.repaired).invertedNormals).toBe(0);

    // manifoldCleanup keeps mesh watertight while preserving both faceToolheads and originalToolheads
    const cleaned = await manifoldCleanup(sphere);
    const cleanStats = computeMeshStats(cleaned);
    expect(cleanStats.nonManifoldEdges).toBe(0);
    expect(cleanStats.invertedNormals).toBe(0);
    expect(cleanStats.toolheadTriangles[0]).toBeGreaterThan(0);
    expect(cleanStats.toolheadTriangles[1]).toBeGreaterThan(0);
    expect(cleaned.originalToolheads?.length).toBe(cleaned.faceToolheads.length);
    for (let t = 0; t < cleaned.originalToolheads!.length; t++) {
      expect(cleaned.originalToolheads![t]).toBe(0);
    }

    // Open boundary holes (missing 1 triangle = 3 boundary edges; missing 2 tris / 1 quad face = 4 boundary edges)
    // AND duplicate triangles are repaired to 0 non-manifold edges & pass manifoldCleanup cleanly
    const baseCube = createPrimitiveMeshData('cube', 20, 1);
    // Remove first 2 triangles (one whole quad face = 4 boundary edges) and duplicate triangle 2
    const holePos = new Float32Array((10 + 1) * 9);
    holePos.set(baseCube.positions.subarray(18)); // tris 2..11 (10 tris)
    holePos.set(baseCube.positions.subarray(18, 27), 10 * 9); // duplicate of tri 2
    const holeTh = new Uint8Array(11).fill(1);
    const holeCube = {
      name: 'HoleAndDupCube',
      positions: holePos,
      faceToolheads: holeTh,
      originalToolheads: new Uint8Array(11),
    };
    const beforeHole = computeMeshStats(holeCube);
    expect(beforeHole.nonManifoldEdges).toBeGreaterThan(0);

    const holeFixed = repairMeshData(holeCube);
    expect(holeFixed.removedDuplicates).toBe(1);
    expect(holeFixed.filledHoleTriangles).toBe(4);
    const afterHole = computeMeshStats(holeFixed.repaired);
    expect(afterHole.nonManifoldEdges).toBe(0);
    expect(afterHole.invertedNormals).toBe(0);

    // Also verify manifoldCleanup succeeds directly on an open-hole mesh
    const remeshedFromHole = await manifoldCleanup(holeCube);
    const remeshedStats = computeMeshStats(remeshedFromHole);
    expect(remeshedStats.nonManifoldEdges).toBe(0);
    expect(remeshedStats.invertedNormals).toBe(0);

    // Pinched non-manifold edge (two 10mm cubes touching along an edge -> cnt=4 edge) repairs to 0 non-manifold edges
    const cubeA = createPrimitiveMeshData('cube', 10, 0);
    const cubeB = createPrimitiveMeshData('cube', 10, 2);
    // Offset cubeB by +10 in X and +10 in Y so edge (x=5, y=5, z=0..10) is shared by 4 triangles
    for (let i = 0; i < cubeB.positions.length; i += 3) {
      cubeB.positions[i] += 10;
      cubeB.positions[i + 1] += 10;
    }
    const pinchPos = new Float32Array(cubeA.positions.length + cubeB.positions.length);
    pinchPos.set(cubeA.positions, 0);
    pinchPos.set(cubeB.positions, cubeA.positions.length);
    const pinchTh = new Uint8Array(cubeA.faceToolheads.length + cubeB.faceToolheads.length);
    pinchTh.set(cubeA.faceToolheads, 0);
    pinchTh.set(cubeB.faceToolheads, cubeA.faceToolheads.length);
    const pinchedMesh = { name: 'PinchedCubes', positions: pinchPos, faceToolheads: pinchTh };

    const beforePinch = computeMeshStats(pinchedMesh);
    expect(beforePinch.nonManifoldEdges).toBeGreaterThan(0);
    const fixedPinch = repairMeshData(pinchedMesh);
    expect(fixedPinch.splitNonManifoldPinches).toBeGreaterThan(0);
    const afterPinch = computeMeshStats(fixedPinch.repaired);
    expect(afterPinch.nonManifoldEdges).toBe(0);
    expect(afterPinch.invertedNormals).toBe(0);
  });

  it('parse3MF carves negative_part volumes as grooves and ignores non-solid modifier volumes', async () => {
    const buildBoxObjectXml = (
      id: number,
      minX: number,
      minY: number,
      minZ: number,
      maxX: number,
      maxY: number,
      maxZ: number
    ) => {
      const verts = [
        [minX, minY, minZ],
        [maxX, minY, minZ],
        [maxX, maxY, minZ],
        [minX, maxY, minZ],
        [minX, minY, maxZ],
        [maxX, minY, maxZ],
        [maxX, maxY, maxZ],
        [minX, maxY, maxZ],
      ]
        .map(([x, y, z]) => `<vertex x="${x}" y="${y}" z="${z}" />`)
        .join('');
      const tris = [
        [0, 2, 1], [0, 3, 2], // bottom (-Z)
        [4, 5, 6], [4, 6, 7], // top (+Z)
        [0, 1, 5], [0, 5, 4], // front (-Y)
        [2, 3, 7], [2, 7, 6], // back (+Y)
        [1, 2, 6], [1, 6, 5], // right (+X)
        [3, 0, 4], [3, 4, 7], // left (-X)
      ]
        .map(([v1, v2, v3]) => `<triangle v1="${v1}" v2="${v2}" v3="${v3}" />`)
        .join('');
      return `<object id="${id}" type="model"><mesh><vertices>${verts}</vertices><triangles>${tris}</triangles></mesh></object>`;
    };

    const zip = new JSZip();
    zip.file(
      '3D/Objects/object_1.model',
      `<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    ${buildBoxObjectXml(1, -10, -10, 0, 10, 10, 20)}
    ${buildBoxObjectXml(2, -5, -5, 16, 5, 5, 22)}
    ${buildBoxObjectXml(4, -5, -5, 30, 5, 5, 40)}
  </resources>
  <build/>
</model>`
    );
    zip.file(
      '3D/3dmodel.model',
      `<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">
  <resources>
    <object id="3" type="model">
      <components>
        <component p:path="/3D/Objects/object_1.model" objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0" />
        <component p:path="/3D/Objects/object_1.model" objectid="2" transform="1 0 0 0 1 0 0 0 1 0 0 0" />
        <component p:path="/3D/Objects/object_1.model" objectid="4" transform="1 0 0 0 1 0 0 0 1 0 0 0" />
      </components>
    </object>
  </resources>
  <build>
    <item objectid="3" transform="1 0 0 0 1 0 0 0 1 0 0 0" />
  </build>
</model>`
    );
    zip.file(
      'Metadata/model_settings.config',
      `<?xml version="1.0" encoding="UTF-8"?>
<config>
  <object id="3">
    <metadata key="name" value="GroovedCube"/>
    <metadata key="extruder" value="2"/>
    <part id="1" subtype="normal_part">
      <metadata key="name" value="Base"/>
    </part>
    <part id="2" subtype="negative_part">
      <metadata key="name" value="GrooveCutter"/>
      <metadata key="extruder" value="0"/>
    </part>
    <part id="4" subtype="support_blocker">
      <metadata key="name" value="SupportBlocker"/>
    </part>
  </object>
</config>`
    );

    const buf = await zip.generateAsync({ type: 'arraybuffer' });
    const parsed = await parse3MF(buf, 'GrooveTest');

    const stats = computeMeshStats(parsed.mesh);
    // Top face stays at Z=20 (neither the Z=22 negative cutter cap nor Z=40 support_blocker protrudes)
    expect(stats.boundsMax[2]).toBeCloseTo(20, 3);
    expect(stats.boundsMin[2]).toBeCloseTo(0, 3);
    expect(stats.triangleCount).toBeGreaterThan(12);
    expect(stats.nonManifoldEdges).toBe(0);
    expect(stats.invertedNormals).toBe(0);

    // Compute signed volume: 20x20x20 (8000) minus 10x10x4 pocket (400) = 7600 mm^3
    const pos = parsed.mesh.positions;
    let signedVol = 0;
    for (let t = 0; t < stats.triangleCount; t++) {
      const b = t * 9;
      const ax = pos[b], ay = pos[b + 1], az = pos[b + 2];
      const bx = pos[b + 3], by = pos[b + 4], bz = pos[b + 5];
      const cx = pos[b + 6], cy = pos[b + 7], cz = pos[b + 8];
      signedVol +=
        (ax * (by * cz - bz * cy) +
          ay * (bz * cx - bx * cz) +
          az * (bx * cy - by * cx)) /
        6;
    }
    expect(signedVol).toBeCloseTo(7600, 1);

    // Parent object extruder="2" -> toolhead 1 preserved across carved faces
    expect(parsed.mesh.faceToolheads[0]).toBe(1);
  });

  it('built-in texture color checkboxes collapse excluded tones cleanly and respect solidBedBase', () => {
    expect(getPatternUsedTones('zebra-stripes', 1337)).toEqual([0, 3]);
    expect(getPatternUsedTones('croc-scutes', 1337)).toEqual([0, 1, 2, 3]);
    expect(getPatternUsedTones('honeycomb', 1337)).toEqual([1, 2, 3]);

    const baseMap: [ToolheadId, ToolheadId, ToolheadId, ToolheadId] = [0, 1, 2, 3];
    // Uncheck tones 0 and 3 -> only tones 1 and 2 remain active (toolheads T1 and T2)
    const effMap = resolveEffectiveTextureToolheadMap(
      'croc-scutes',
      1337,
      baseMap,
      [false, true, true, false],
      ['#FFFFFF', '#06B6D4', '#F97316', '#1E293B']
    );
    expect(effMap).toEqual([1, 1, 2, 2]);

    const cube = createPrimitiveMeshData('cube', 24, 0);
    const painted = applyPrintableTexturePaint(cube, {
      patternId: 'croc-scutes',
      scaleMm: 20,
      rotationDeg: 0,
      seed: 1337,
      toolheadMapping: effMap,
      projectionMode: 'triplanar-smooth',
      printClean: true,
      solidBedBase: true,
    });
    expect(painted.changed).toBe(true);
    const present = new Set<number>();
    for (let i = 0; i < painted.mesh.faceToolheads.length; i++) {
      present.add(painted.mesh.faceToolheads[i]);
    }
    expect(present.has(0)).toBe(false);
    expect(present.has(3)).toBe(false);
    expect(present.has(1)).toBe(true);
    expect(present.has(2)).toBe(true);
  });
});
