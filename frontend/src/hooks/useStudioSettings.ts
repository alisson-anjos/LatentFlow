import { useCallback, useEffect, useState } from 'react';

export type StudioTheme = 'obsidian' | 'midnight' | 'oled' | 'light';
export type StudioAccent = 'indigo' | 'cyan' | 'emerald' | 'rose' | 'amber' | 'violet';
export type CanvasBgVariant = 'dots' | 'grid' | 'cross' | 'none';
export type DefaultNodeState = 'expanded' | 'collapsed' | 'auto';
export type AnimationMode = 'full' | 'subtle' | 'off';
export type EdgeStyleMode = 'bezier' | 'smoothstep' | 'straight';
export type NodeVisualMode = 'artwork' | 'reactive_3d' | 'off';
export type NewTabStart = 'starter' | 'empty';

export interface StudioSettings {
  theme: StudioTheme;
  accent: StudioAccent;
  canvasBg: CanvasBgVariant;
  inspectorMode: 'side' | 'modal';
  defaultNodeState: DefaultNodeState;
  animationMode: AnimationMode;
  edgeStyle: EdgeStyleMode;
  nodeVisualMode: NodeVisualMode;
  showMinimap: boolean;
  showPalette: boolean;
  showNodeArtwork: boolean;
  /** what a new tab (+) opens with */
  newTabStart: NewTabStart;
}

export const DEFAULT_STUDIO_SETTINGS: StudioSettings = {
  theme: 'obsidian',
  accent: 'indigo',
  canvasBg: 'dots',
  inspectorMode: 'side',
  defaultNodeState: 'expanded',
  animationMode: 'full',
  edgeStyle: 'bezier',
  nodeVisualMode: 'reactive_3d',
  showMinimap: true,
  showPalette: true,
  showNodeArtwork: true,
  newTabStart: 'starter',
};

export const THEME_META: Record<
  StudioTheme,
  { label: string; bg: string; gridColor: string; surface: string; desc: string }
> = {
  obsidian: {
    label: 'Obsidian Dark',
    bg: '#090b10',
    gridColor: '#1e293b',
    surface: '#0d111a',
    desc: 'Default deep slate studio',
  },
  midnight: {
    label: 'Midnight Navy',
    bg: '#070d1f',
    gridColor: '#1e3a5f',
    surface: '#0b142c',
    desc: 'Cool deep-blue contrast',
  },
  oled: {
    label: 'Carbon OLED',
    bg: '#000000',
    gridColor: '#18181b',
    surface: '#070709',
    desc: 'Pure black for OLED displays',
  },
  light: {
    label: 'Daylight Studio',
    bg: '#eef2f6',
    gridColor: '#cbd5e1',
    surface: '#ffffff',
    desc: 'High-visibility light canvas',
  },
};

export const ACCENT_META: Record<StudioAccent, { label: string; hex: string; soft: string }> = {
  indigo: { label: 'Indigo', hex: '#818cf8', soft: 'rgba(129, 140, 248, 0.25)' },
  cyan: { label: 'Cyan', hex: '#22d3ee', soft: 'rgba(34, 211, 238, 0.25)' },
  emerald: { label: 'Emerald', hex: '#34d399', soft: 'rgba(52, 211, 153, 0.25)' },
  violet: { label: 'Violet', hex: '#a78bfa', soft: 'rgba(167, 139, 250, 0.25)' },
  amber: { label: 'Amber', hex: '#fbbf24', soft: 'rgba(251, 191, 36, 0.25)' },
  rose: { label: 'Rose', hex: '#fb7185', soft: 'rgba(251, 113, 133, 0.25)' },
};

const STORAGE_KEY = 'latentflow_studio_settings_v1';

function loadSettings(): StudioSettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_STUDIO_SETTINGS;
    const parsed = JSON.parse(raw);
    return { ...DEFAULT_STUDIO_SETTINGS, ...(parsed && typeof parsed === 'object' ? parsed : {}) };
  } catch {
    return DEFAULT_STUDIO_SETTINGS;
  }
}

export function useStudioSettings() {
  const [settings, setSettings] = useState<StudioSettings>(() => loadSettings());

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
    } catch {
      // ignore storage quota errors
    }
    const root = document.documentElement;
    root.dataset.theme = settings.theme;
    root.dataset.accent = settings.accent;
    root.dataset.anim = settings.animationMode;
    root.dataset.artwork = settings.nodeVisualMode === 'off' || !settings.showNodeArtwork ? 'off' : 'on';
    root.dataset.visualMode = settings.nodeVisualMode;
    root.style.setProperty('--lf-accent', ACCENT_META[settings.accent].hex);
    root.style.setProperty('--lf-accent-soft', ACCENT_META[settings.accent].soft);
    root.style.setProperty('--lf-canvas-bg', THEME_META[settings.theme].bg);
  }, [settings]);

  const updateSettings = useCallback((patch: Partial<StudioSettings>) => {
    setSettings((prev) => ({ ...prev, ...patch }));
  }, []);

  const resetSettings = useCallback(() => {
    setSettings(DEFAULT_STUDIO_SETTINGS);
  }, []);

  return { settings, updateSettings, resetSettings };
}
