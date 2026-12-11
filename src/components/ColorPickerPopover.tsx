import React, { useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { FILAMENT_PRESETS } from '../constants/snapmakerU1';

interface ColorPickerPopoverProps {
  color: string;
  slotCode: string;
  anchorRect: { top: number; left: number; bottom: number; right: number };
  onLivePreview?: (nextHex: string) => void;
  onChange: (nextHex: string) => void;
  onClose: () => void;
}

function normalizeHex6(raw: string): string {
  const clean = raw.trim().replace(/^#/, '');
  if (/^[0-9a-fA-F]{3}$/.test(clean)) {
    const r = clean[0] + clean[0];
    const g = clean[1] + clean[1];
    const b = clean[2] + clean[2];
    return `#${r}${g}${b}`.toUpperCase();
  }
  if (/^[0-9a-fA-F]{6,8}$/.test(clean)) {
    return `#${clean.slice(0, 6)}`.toUpperCase();
  }
  return '#06B6D4';
}

function hexToHsl(hex: string): [number, number, number] {
  const norm = normalizeHex6(hex);
  const r = parseInt(norm.slice(1, 3), 16) / 255;
  const g = parseInt(norm.slice(3, 5), 16) / 255;
  const b = parseInt(norm.slice(5, 7), 16) / 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const l = (max + min) / 2;
  if (max === min) return [0, 0, Math.round(l * 100)];
  const d = max - min;
  const s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
  let h = 0;
  if (max === r) h = (g - b) / d + (g < b ? 6 : 0);
  else if (max === g) h = (b - r) / d + 2;
  else h = (r - g) / d + 4;
  return [Math.round(h * 60), Math.round(s * 100), Math.round(l * 100)];
}

function hslToHex(h: number, s: number, l: number): string {
  const hn = Number.isFinite(h) ? ((h % 360) + 360) % 360 : 0;
  const sn = Math.max(0, Math.min(100, Number.isFinite(s) ? s : 0)) / 100;
  const ln = Math.max(0, Math.min(100, Number.isFinite(l) ? l : 0)) / 100;
  const c = (1 - Math.abs(2 * ln - 1)) * sn;
  const x = c * (1 - Math.abs(((hn / 60) % 2) - 1));
  const m = ln - c / 2;
  let r = 0, g = 0, b = 0;
  if (hn < 60) { r = c; g = x; }
  else if (hn < 120) { r = x; g = c; }
  else if (hn < 180) { g = c; b = x; }
  else if (hn < 240) { g = x; b = c; }
  else if (hn < 300) { r = x; b = c; }
  else { r = c; b = x; }
  const toByte = (v: number) =>
    Math.max(0, Math.min(255, Math.round((v + m) * 255) || 0))
      .toString(16)
      .padStart(2, '0');
  return `#${toByte(r)}${toByte(g)}${toByte(b)}`.toUpperCase();
}

export const ColorPickerPopover: React.FC<ColorPickerPopoverProps> = ({
  color,
  slotCode,
  anchorRect,
  onLivePreview,
  onChange,
  onClose,
}) => {
  const popoverRef = useRef<HTMLDivElement>(null);
  const normColor = normalizeHex6(color);
  const [hexDraft, setHexDraft] = useState(normColor);
  const [hsl, setHsl] = useState<[number, number, number]>(() => hexToHsl(normColor));
  const isDraggingSliderRef = useRef(false);
  const latestHexRef = useRef(normColor);
  const committedHexRef = useRef(normColor);

  useEffect(() => {
    if (isDraggingSliderRef.current) return;
    const next = normalizeHex6(color);
    setHexDraft(next);
    setHsl(hexToHsl(next));
    latestHexRef.current = next;
    committedHexRef.current = next;
  }, [color]);

  useEffect(() => {
    const handlePointerDown = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        if (isDraggingSliderRef.current) {
          isDraggingSliderRef.current = false;
          if (latestHexRef.current !== committedHexRef.current) {
            committedHexRef.current = latestHexRef.current;
            onChange(latestHexRef.current);
          }
        }
        onClose();
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    // Defer listener one tick so the opening click itself does not close the popover
    const timer = setTimeout(() => {
      window.addEventListener('mousedown', handlePointerDown);
      window.addEventListener('keydown', handleKeyDown);
    }, 0);
    return () => {
      clearTimeout(timer);
      window.removeEventListener('mousedown', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [onClose, onChange]);

  const width = 236;
  const approxHeight = 290;
  const left = Math.max(8, Math.min(anchorRect.left - width - 8, window.innerWidth - width - 12));
  const top = Math.max(8, Math.min(anchorRect.top - 12, window.innerHeight - approxHeight - 12));

  const finishSliderDrag = () => {
    if (!isDraggingSliderRef.current) return;
    isDraggingSliderRef.current = false;
    if (latestHexRef.current !== committedHexRef.current) {
      committedHexRef.current = latestHexRef.current;
      onChange(latestHexRef.current);
    }
  };

  const applyHsl = (nextH: number, nextS: number, nextL: number) => {
    setHsl([nextH, nextS, nextL]);
    const nextHex = hslToHex(nextH, nextS, nextL);
    setHexDraft(nextHex);
    latestHexRef.current = nextHex;
    if (isDraggingSliderRef.current && onLivePreview) {
      onLivePreview(nextHex);
    } else {
      committedHexRef.current = nextHex;
      onChange(nextHex);
    }
  };

  const displayHex = normalizeHex6(hexDraft);

  return (
    <div
      ref={popoverRef}
      className="color-popover"
      style={{ top, left }}
      onClick={(e) => e.stopPropagation()}
    >
      <div className="color-popover-head">
        <span className="mono">{slotCode} Filament Color</span>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close color picker">
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      <div className="color-preset-grid">
        {FILAMENT_PRESETS.map((preset) => (
          <button
            key={preset}
            type="button"
            className={`color-preset-chip ${displayHex === preset ? 'active' : ''}`}
            style={{ backgroundColor: preset }}
            title={preset}
            onClick={() => {
              isDraggingSliderRef.current = false;
              setHexDraft(preset);
              setHsl(hexToHsl(preset));
              latestHexRef.current = preset;
              committedHexRef.current = preset;
              onChange(preset);
            }}
          />
        ))}
      </div>

      <div className="color-slider-group">
        <label className="color-slider-row">
          <span>Hue</span>
          <input
            type="range"
            min={0}
            max={359}
            value={hsl[0]}
            className="hue-slider"
            onPointerDown={() => { isDraggingSliderRef.current = true; }}
            onPointerUp={finishSliderDrag}
            onPointerCancel={finishSliderDrag}
            onBlur={finishSliderDrag}
            onChange={(e) => applyHsl(Number(e.target.value), hsl[1], hsl[2])}
          />
        </label>
        <label className="color-slider-row">
          <span>Sat</span>
          <input
            type="range"
            min={0}
            max={100}
            value={hsl[1]}
            onPointerDown={() => { isDraggingSliderRef.current = true; }}
            onPointerUp={finishSliderDrag}
            onPointerCancel={finishSliderDrag}
            onBlur={finishSliderDrag}
            onChange={(e) => applyHsl(hsl[0], Number(e.target.value), hsl[2])}
          />
        </label>
        <label className="color-slider-row">
          <span>Light</span>
          <input
            type="range"
            min={5}
            max={95}
            value={hsl[2]}
            onPointerDown={() => { isDraggingSliderRef.current = true; }}
            onPointerUp={finishSliderDrag}
            onPointerCancel={finishSliderDrag}
            onBlur={finishSliderDrag}
            onChange={(e) => applyHsl(hsl[0], hsl[1], Number(e.target.value))}
          />
        </label>
      </div>

      <div className="color-popover-footer">
        <span className="color-preview-dot" style={{ backgroundColor: displayHex }} />
        <input
          type="text"
          className="cad-input mono text-xs flex-1"
          value={hexDraft}
          maxLength={7}
          onChange={(e) => {
            const val = e.target.value;
            setHexDraft(val);
            if (/^#?[0-9a-fA-F]{6}$/.test(val.trim())) {
              const next = normalizeHex6(val);
              setHsl(hexToHsl(next));
              latestHexRef.current = next;
              committedHexRef.current = next;
              onChange(next);
            }
          }}
        />
        <input
          type="color"
          className="native-color-mini"
          value={displayHex}
          title="System Color Picker"
          onChange={(e) => {
            const next = normalizeHex6(e.target.value);
            setHexDraft(next);
            setHsl(hexToHsl(next));
            latestHexRef.current = next;
            committedHexRef.current = next;
            onChange(next);
          }}
        />
      </div>
    </div>
  );
};
