import React from 'react';
import * as THREE from 'three';

export type CameraPreset = 'iso' | 'top' | 'bottom' | 'front' | 'back' | 'left' | 'right';

interface ViewCubeProps {
  cameraQuaternion: THREE.Quaternion;
  onSelectPreset: (preset: CameraPreset) => void;
}

/**
 * Interactive CAD ViewCube synced to Z-up Three.js camera orientation.
 */
export const ViewCube: React.FC<ViewCubeProps> = ({ cameraQuaternion, onSelectPreset }) => {
  // Convert Z-up Three.js camera quaternion to screen-space cube transform:
  // CSS 3D uses X-right, Y-down, Z-toward-viewer.
  // First map Z-up world (X right, Y depth into screen, Z up) into Y-up CSS space,
  // then apply camera view rotation (inverse quaternion).
  const invQuat = cameraQuaternion.clone().invert();
  const m = new THREE.Matrix4().makeRotationFromQuaternion(invQuat);
  // CSS Y axis points down, Three.js camera space Y points up -> flip Y rows/cols for CSS matrix3d
  const e = m.elements;
  // Build column-major CSS matrix3d with Y-flip so +Z world points UP on screen
  const cssMatrix = [
    e[0], -e[1], e[2], 0,
    -e[4], e[5], -e[6], 0,
    e[8], -e[9], e[10], 0,
    0, 0, 0, 1,
  ]
    .map((v) => v.toFixed(4))
    .join(',');

  return (
    <div className="viewcube-wrapper" title="Click a face to snap camera view">
      <div className="viewcube-scene">
        <div
          className="viewcube-cube"
          style={{ transform: `translateZ(-28px) matrix3d(${cssMatrix})` }}
        >
          {/* +Z TOP */}
          <button
            type="button"
            className="vc-face vc-top"
            onClick={() => onSelectPreset('top')}
          >
            TOP
          </button>
          {/* -Z BOTTOM */}
          <button
            type="button"
            className="vc-face vc-bottom"
            onClick={() => onSelectPreset('bottom')}
          >
            BOT
          </button>
          {/* -Y FRONT */}
          <button
            type="button"
            className="vc-face vc-front"
            onClick={() => onSelectPreset('front')}
          >
            FRONT
          </button>
          {/* +Y BACK */}
          <button
            type="button"
            className="vc-face vc-back"
            onClick={() => onSelectPreset('back')}
          >
            BACK
          </button>
          {/* +X RIGHT */}
          <button
            type="button"
            className="vc-face vc-right"
            onClick={() => onSelectPreset('right')}
          >
            RIGHT
          </button>
          {/* -X LEFT */}
          <button
            type="button"
            className="vc-face vc-left"
            onClick={() => onSelectPreset('left')}
          >
            LEFT
          </button>
        </div>
      </div>
      <div className="viewcube-quick-row">
        <button
          type="button"
          className="vc-iso-btn"
          onClick={() => onSelectPreset('iso')}
        >
          ISO
        </button>
        <button
          type="button"
          className="vc-iso-btn"
          onClick={() => onSelectPreset('top')}
        >
          Z+
        </button>
        <button
          type="button"
          className="vc-iso-btn"
          onClick={() => onSelectPreset('front')}
        >
          Y-
        </button>
      </div>
    </div>
  );
};
