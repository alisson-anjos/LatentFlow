import { nodeCheck } from './lib/nodeCheck';
import { streamAdditions } from './lib/streamAdditions';
import { trainingNotice } from './lib/trainingNotice';
import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  addEdge,
  useEdgesState,
  useNodesState,
  useReactFlow,
  useUpdateNodeInternals,
  type Connection,
  type Edge,
  type Node,
  type NodeChange,
  type OnConnectStartParams,
} from '@xyflow/react';
import { errorMessage, SESSION_EXPIRED } from './lib/http';
import { hasFiles, importFiles, readDrop, type DroppedFile } from './lib/canvasImport';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { AnimatedEdge } from './components/AnimatedEdge';
import { CustomNode } from './components/CustomNode';
import { IntegrationsModal } from './components/IntegrationsModal';
import { ErrorFix } from './components/ErrorFix';
import { OPEN_INTEGRATIONS } from './lib/errorActions';
import { NodeArtwork } from './components/NodeArtwork';
import { NodeInspector } from './components/NodeInspector';
import { NodePalette } from './components/NodePalette';
import { NoteNode } from './components/NoteNode';
import type { DbInfo, PendingQueueItem, PersistedRunItem } from './components/QueuePopover';
import { SavedWorkflowsModal, type SavedWorkflowItem } from './components/SavedWorkflowsModal';
import { SettingsModal } from './components/SettingsModal';
import { ArchitectVisualizerModal, type ArchitectureIssue, type InspectedArchitecture } from './components/ArchitectVisualizerModal';
import { TabBar } from './components/TabBar';
import { TelemetryDock } from './components/TelemetryDock';
import { TemplateGallery } from './components/TemplateGallery';
import { Assistant } from './components/assistant/Assistant';
import { PHONE_QUERY, useMediaQuery } from './lib/useMediaQuery';
import { issueText } from './lib/issueText';
import { TopBar, type ValidateButtonState } from './components/TopBar';
import { WorkflowSummaryFlyout } from './components/WorkflowSummaryFlyout';
import { WorkspaceFileManager } from './components/WorkspaceFileManager';
import { THEME_META, useStudioSettings } from './hooks/useStudioSettings';
import { I18nProvider, useI18n } from './i18n';
import { TopProgress, TransferProgress } from './components/TopProgress';
import { WORKFLOW_TEMPLATES } from './templates/workflows';
import { VramGuardDialog } from './components/VramGuardDialog';
import { LEFTOVER_MB, studioHeldMb } from './lib/freeVram';
import { dedupeNodeIds, newNodeId as makeNodeId } from './lib/nodeIds';
import { MAX_METRICS, mergeMetrics, metricsFromDetail } from './lib/runMetrics';
import type {
  DraggingPortInfo,
  FlowNodeData,
  LiveSystemStats,
  LogEntry,
  NodeMetricSnapshot,
  NodeSpec,
  NodeValidationState,
  NoteNodeData,
  SamplePreview,
  StepMetric,
  ValidationIssue,
  WorkflowTemplateDef,
} from './types/graph';

const nodeTypes = { latentNode: CustomNode, noteNode: NoteNode };
const edgeTypes = { animated: AnimatedEdge };
const STORAGE_KEY = 'latentflow_workspace_v1';
const CANVAS_HISTORY_LIMIT = 40;

interface SerializedNode {
  id: string;
  kind: 'latentNode' | 'noteNode';
  specType?: string;
  position: { x: number; y: number };
  params?: Record<string, unknown>;
  customTitle?: string;
  customSize?: FlowNodeData['customSize'];
  customColor?: string;
  collapsed?: boolean;
  bypassed?: boolean;
  noteTitle?: string;
  noteContent?: string;
  noteColor?: string;
}

interface SerializedEdge {
  id: string;
  source: string;
  sourceHandle: string;
  target: string;
  targetHandle: string;
  color?: string;
}

function inputOccupied(edges: Edge[], target: string, handle: string | null | undefined) {
  return edges.some((edge) => edge.target === target && (edge.targetHandle || '') === (handle || ''));
}

/** An input holds one cable: a new one replaces the cable already plugged into it. */
function plugInto(edges: Edge[], edge: Edge | (Connection & Partial<Edge>)) {
  const rest = edges.filter((e) => !(e.target === edge.target && (e.targetHandle || '') === (edge.targetHandle || '')));
  return addEdge(edge, rest);
}

interface WorkspaceTab {
  id: string;
  name: string;
  modality: 'image' | 'video' | 'mixed' | 'text' | 'vlm_image_text';
  templateId: string;
  nodes: SerializedNode[];
  edges: SerializedEdge[];
}

interface CanvasHistory {
  current: string;
  past: string[];
  future: string[];
}

export interface PhaseProgress {
  phase: string;
  label: string;
  percent: number;
  detail?: string;
}

interface TabRunState {
  failedNode?: { node_id: string; message: string };
  runId?: string;
  isRunning: boolean;
  pulsingNodeId: string | null;
  backendEngine: string;
  phaseProgress?: PhaseProgress | null;
  metrics: StepMetric[];
  perNodeMetrics: Record<string, NodeMetricSnapshot>;
  perNodeHistory: Record<string, number[]>;
  samples: SamplePreview[];
  targetImage?: string;
  logs: LogEntry[];
}

const EMPTY_RUN: TabRunState = {
  isRunning: false,
  pulsingNodeId: null,
  backendEngine: '',
  phaseProgress: null,
  metrics: [],
  perNodeMetrics: {},
  perNodeHistory: {},
  samples: [],
  logs: [],
};

function serializeGraph(nodes: Node[], edges: Edge[]): { nodes: SerializedNode[]; edges: SerializedEdge[] } {
  return {
    nodes: nodes.map((n) => {
      if (n.type === 'noteNode') {
        const d = n.data as NoteNodeData;
        return {
          id: n.id,
          kind: 'noteNode',
          position: n.position,
          collapsed: d.collapsed,
          noteTitle: d.title,
          noteContent: d.content,
          noteColor: d.color,
        };
      }
      const d = n.data as FlowNodeData;
      return {
        id: n.id,
        kind: 'latentNode',
        specType: d.spec?.type,
        position: n.position,
        params: d.params,
        customTitle: d.customTitle,
        customSize: d.customSize,
        customColor: d.customColor,
        collapsed: d.collapsed,
        bypassed: d.bypassed,
      };
    }),
    edges: edges.map((e) => ({
      id: e.id,
      source: e.source,
      sourceHandle: e.sourceHandle || '',
      target: e.target,
      targetHandle: e.targetHandle || '',
      color: (e.data?.color as string) || '#818cf8',
    })),
  };
}

function StudioCanvas() {
  const { screenToFlowPosition, fitView } = useReactFlow();
  const updateNodeInternals = useUpdateNodeInternals();
  const { t, tNodeTitle, tPortLabel, tCategory } = useI18n();
  const [specs, setSpecs] = useState<NodeSpec[]>([]);
  const [templates, setTemplates] = useState<WorkflowTemplateDef[]>(WORKFLOW_TEMPLATES);
  const [systemStats, setSystemStats] = useState<LiveSystemStats | null>(null);
  const [tabs, setTabs] = useState<WorkspaceTab[]>([]);
  const [activeTabId, setActiveTabId] = useState<string>('tab_1');
  const currentTab = useRef(activeTabId);
  currentTab.current = activeTabId;
  const [tabRuns, setTabRuns] = useState<Record<string, TabRunState>>({});
  const [pendingQueue, setPendingQueue] = useState<PendingQueueItem[]>([]);
  const [runHistory, setRunHistory] = useState<PersistedRunItem[]>([]);
  const [dbInfo, setDbInfo] = useState<DbInfo | null>(null);
  const [activeTemplate, setActiveTemplate] = useState<WorkflowTemplateDef>(WORKFLOW_TEMPLATES[0]);
  const [galleryOpen, setGalleryOpen] = useState(false);
  const [integrationsOpen, setIntegrationsOpen] = useState(false);
  const [integrationsTab, setIntegrationsTab] = useState<string | undefined>(undefined);
  useEffect(() => {
    const open = (event: Event) => {
      setIntegrationsTab((event as CustomEvent<{ tab?: string }>).detail?.tab);
      setIntegrationsOpen(true);
      setSettingsOpen(false);
    };
    window.addEventListener(OPEN_INTEGRATIONS, open);
    return () => window.removeEventListener(OPEN_INTEGRATIONS, open);
  }, []);
  const [authChecked, setAuthChecked] = useState(false);
  const [authRequired, setAuthRequired] = useState(false);
  const [authPassword, setAuthPassword] = useState('');
  const [authError, setAuthError] = useState('');

  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([]);
  const altDrag = useRef<{ sourceId: string; cloneId: string; stationary: Set<string> } | null>(null);
  const handleNodeChanges = useCallback((changes: NodeChange<Node>[]) => {
    const drag = altDrag.current;
    if (!drag) {
      onNodesChange(changes);
      return;
    }
    onNodesChange(changes.flatMap<NodeChange<Node>>((change) => {
      if (change.type !== 'position') return [change];
      if (change.id === drag.sourceId) return [{ ...change, id: drag.cloneId }];
      return drag.stationary.has(change.id) ? [] : [change];
    }));
  }, [onNodesChange]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const applyCanvasHistoryRef = useRef<(direction: 'undo' | 'redo') => boolean>(() => false);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [draggingPort, setDraggingPort] = useState<DraggingPortInfo | null>(null);
  const [quickMenu, setQuickMenu] = useState<{
    screenX: number;
    screenY: number;
    flowPos: { x: number; y: number };
    originNodeId: string;
    originHandleId: string;
    originHandleType: 'source' | 'target';
    portType: string;
    color: string;
  } | null>(null);
  const [quickSearch, setQuickSearch] = useState('');
  const [contextMenu, setContextMenu] = useState<{
    kind: 'pane' | 'node' | 'edge';
    screenX: number;
    screenY: number;
    flowPos: { x: number; y: number };
    nodeId?: string;
    edgeId?: string;
  } | null>(null);
  const [ctxSearch, setCtxSearch] = useState('');
  const connectOriginRef = useRef<{
    nodeId: string;
    handleId: string;
    handleType: 'source' | 'target';
    portType: string;
    color: string;
  } | null>(null);
  const didConnectRef = useRef(false);
  const clipboardRef = useRef<{
    nodes: Node[];
    internalEdges: Edge[];
    incomingEdges: Edge[];
  } | null>(null);
  const [allCollapsed, setAllCollapsed] = useState(false);
  const { settings, updateSettings, resetSettings } = useStudioSettings();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [architectModalOpen, setArchitectModalOpen] = useState(false);
  const [liveArchitectures, setLiveArchitectures] = useState<InspectedArchitecture[]>([]);
  const focusedArchitecture = liveArchitectures.find((arch) =>
    selectedNodeId && Object.hasOwnProperty.call(arch.parts ?? {}, selectedNodeId)
  ) ?? liveArchitectures[0];
  const [liveArchitectureIssues, setLiveArchitectureIssues] = useState<ArchitectureIssue[]>([]);

  useEffect(() => {
    const hasArch = nodes.some((n) => typeof (n.data as { spec?: { type?: string } })?.spec?.type === 'string' && ((n.data as { spec?: { type?: string } }).spec!.type!).startsWith('arch_'));
    if (!hasArch) {
      setLiveArchitectures([]);
      setLiveArchitectureIssues([]);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      const payload = {
        nodes: nodes.map((n) => ({
          id: n.id,
          type: (n.data as { spec?: { type?: string } })?.spec?.type || n.type,
          params: (n.data as { params?: Record<string, unknown> })?.params || {},
          bypassed: Boolean((n.data as { bypassed?: boolean })?.bypassed),
        })),
        edges: edges.map((e) => ({
          id: e.id,
          source: e.source,
          target: e.target,
          source_handle: e.sourceHandle || '',
          target_handle: e.targetHandle || '',
        })),
      };
      fetch('/api/architect/inspect', {
        method: 'POST',
        signal: controller.signal,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
        .then((r) => r.json())
        .then((d) => {
          if (controller.signal.aborted) return;
          setLiveArchitectures(Array.isArray(d?.architectures) ? d.architectures : []);
          setLiveArchitectureIssues(Array.isArray(d?.issues) ? d.issues : []);
        })
        .catch(() => {});
    }, 220);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [nodes, edges]);
  const [summaryOpen, setSummaryOpen] = useState(false);
  const [savedWorkflowsOpen, setSavedWorkflowsOpen] = useState(false);
  const [fileManagerOpen, setFileManagerOpen] = useState(false);
  const [fileManagerInitialPath, setFileManagerInitialPath] = useState('');
  const liveNodesRef = useRef<Node[]>([]);
  liveNodesRef.current = nodes;
  const archCatalogRef = useRef<{
    dit_model?: Record<string, { recommended_vae?: string; recommended_text_encoder?: string }>;
    vae?: Record<string, { compatible_with?: string[] }>;
    text_encoder?: Record<string, { compatible_with?: string[] }>;
  } | null>(null);
  const [backboneSyncPrompt, setBackboneSyncPrompt] = useState<{
    architecture: string;
    updates: Array<{
      nodeId: string;
      nodeTitle: string;
      paramName: 'encoder_arch' | 'vae_type';
      fromValue: string;
      toValue: string;
    }>;
  } | null>(null);

  useEffect(() => {
    fetch('/api/architectures')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data) archCatalogRef.current = data;
      })
      .catch(() => {});
  }, []);

  const openFileManagerAt = useCallback((rawPath?: string) => {
    let rel = (rawPath || '').trim();
    for (const prefix of ['./workspace/', 'workspace/', '/workspace/LatentFlow/workspace/']) {
      if (rel.startsWith(prefix)) {
        rel = rel.slice(prefix.length);
        break;
      }
    }
    if (rel === './workspace' || rel === 'workspace') rel = '';
    setFileManagerInitialPath(rel);
    setFileManagerOpen(true);
  }, []);
  const showMiniMap = settings.showMinimap;
  const setShowMiniMap = useCallback(
    (updater: boolean | ((prev: boolean) => boolean)) => {
      updateSettings({
        showMinimap: typeof updater === 'function' ? updater(settings.showMinimap) : updater,
      });
    },
    [settings.showMinimap, updateSettings]
  );

  const [checks, setNodeValidations] = useState<Record<string, NodeValidationState>>({});
  const [validationIssues, setValidationIssues] = useState<ValidationIssue[]>([]);
  const [validateState, setValidateState] = useState<ValidateButtonState>({ status: 'idle' });
  const [dockOpen, setDockOpen] = useState(true);
  const isPhone = useMediaQuery(PHONE_QUERY);
  // Phones show the canvas or the full telemetry; the canvas keeps the telemetry summary below it.
  const [phoneView, setPhoneView] = useState<'canvas' | 'telemetry'>('canvas');
  useEffect(() => {
    // A canvas that was hidden has no size; fit the nodes once it is shown again on a phone.
    if (!isPhone || phoneView !== 'canvas') return;
    const frame = requestAnimationFrame(() => void fitView({ padding: 0.12, duration: 200 }));
    return () => cancelAnimationFrame(frame);
  }, [isPhone, phoneView, fitView]);
  const [banner, setBanner] = useState<{ kind: 'ok' | 'error'; text: string } | null>(null);

  const graphEditSig = useMemo(
    () =>
      JSON.stringify({
        n: nodes.map((n) => [n.id, (n.data as FlowNodeData)?.params]),
        e: edges.map((e) => [e.source, e.sourceHandle, e.target, e.targetHandle]),
      }),
    [nodes, edges]
  );

  useEffect(() => {
    setValidateState((prev) => (prev.status === 'idle' ? prev : { status: 'idle' }));
  }, [graphEditSig, activeTabId]);

  useEffect(() => {
    if (!banner) return;
    const ms = banner.kind === 'ok' ? 4500 : 8500;
    const timer = window.setTimeout(() => setBanner(null), ms);
    return () => window.clearTimeout(timer);
  }, [banner]);

  const activeRun = tabRuns[activeTabId] || EMPTY_RUN;
  const nodeValidations = useMemo<Record<string, NodeValidationState>>(() => {
    const failure = activeRun.failedNode;
    return failure ? { ...checks, [failure.node_id]: { status: 'error', message: failure.message } } : checks;
  }, [checks, activeRun.failedNode]);
  useEffect(() => {
    if (!activeTabId.startsWith('history_') || activeRun.runId || !authChecked || authRequired) return;
    const runId = activeTabId.slice('history_'.length);
    const controller = new AbortController();
    fetch(`/api/runs/${encodeURIComponent(runId)}`, { signal: controller.signal })
      .then((response) => response.ok ? response.json() : null)
      .then((detail) => {
        if (!detail || controller.signal.aborted) return;
        setTabRuns((prev) => prev[activeTabId] ? prev : {
          ...prev,
          [activeTabId]: {
            ...EMPTY_RUN,
            runId,
            perNodeMetrics: detail.per_node || {},
            samples: detail.samples || [],
            targetImage: detail.target_image,
          },
        });
      })
      .catch(() => {});
    return () => controller.abort();
  }, [activeTabId, activeRun.runId, authChecked, authRequired]);
  const {
    isRunning,
    pulsingNodeId,
    backendEngine,
    phaseProgress,
    metrics,
    perNodeMetrics,
    perNodeHistory,
    samples,
    targetImage,
    logs,
  } = activeRun;

  const [dismissedNotice, setDismissedNotice] = useState<Record<string, string>>({});
  const trainingNotices = logs.filter((entry) => entry.level === 'error'
    || /^\[(Resume|Cache|Checkpoint|Telemetry)\]/.test(entry.message)
    || /^\[Dataset\] (Ignoring|Restoring) target/.test(entry.message));
  const lastNotice = trainingNotices[trainingNotices.length - 1];
  const visibleNotice = lastNotice && lastNotice.id !== dismissedNotice[activeTabId] ? lastNotice : undefined;
  const noticeId = visibleNotice?.id;
  useEffect(() => {
    if (!noticeId || visibleNotice?.level === 'error') return;
    const timeout = window.setTimeout(() => {
      setDismissedNotice((previous) => ({ ...previous, [activeTabId]: noticeId }));
    }, 6500);
    return () => window.clearTimeout(timeout);
  }, [activeTabId, noticeId, visibleNotice?.level]);

  const specsByType = useMemo(() => {
    const map: Record<string, NodeSpec> = {};
    for (const s of specs) map[s.type] = s;
    return map;
  }, [specs]);

  // Keep the original API response in history so switching languages also updates old messages.
  const localizedLogs = useMemo(() => logs.map(entry => {
    const match = /^\[([^\]]+)\] (.+)$/.exec(entry.message);
    if (!match) return entry;
    const spec = specs.find(candidate => candidate.title === match[1]);
    return spec ? { ...entry, message: `[${tNodeTitle(spec.type, spec.title)}] ${nodeCheck(match[2], t)}` } : entry;
  }), [logs, specs, t, tNodeTitle]);

  const appendLog = useCallback(
    (level: LogEntry['level'], message: string, targetTabId?: string) => {
      const tid = targetTabId || activeTabId;
      const ts = new Date().toLocaleTimeString();
      setTabRuns((prev) => {
        const cur = prev[tid] || EMPTY_RUN;
        return {
          ...prev,
          [tid]: {
            ...cur,
            logs: [...cur.logs.slice(-120), { id: `${Date.now()}-${Math.random()}`, level, message, ts }],
          },
        };
      });
    },
    [activeTabId]
  );

  const clearTabFailure = useCallback((tabId: string) => {
    setTabRuns((prev) =>
      prev[tabId]?.failedNode
        ? { ...prev, [tabId]: { ...prev[tabId], failedNode: undefined } }
        : prev
    );
    fetch(`/api/runs/${encodeURIComponent(tabId)}/failure`, { method: 'DELETE' }).catch(() => {});
  }, []);

  const handleDismissNodeError = useCallback(
    (nodeId: string) => {
      const tab = currentTab.current;
      setTabRuns((prev) => {
        if (prev[tab]?.failedNode?.node_id !== nodeId) return prev;
        fetch(`/api/runs/${encodeURIComponent(tab)}/failure`, { method: 'DELETE' }).catch(() => {});
        return { ...prev, [tab]: { ...prev[tab], failedNode: undefined } };
      });
      setNodeValidations((prev) => {
        if (!prev[nodeId]) return prev;
        const next = { ...prev };
        delete next[nodeId];
        return next;
      });
    },
    []
  );

  const handleParamChange = useCallback(
    (nodeId: string, paramName: string, value: unknown) => {
      const currentNodes = liveNodesRef.current;
      const targetNode = currentNodes.find((n) => n.id === nodeId);
      const targetData = targetNode?.data as FlowNodeData | undefined;
      if (
        targetData?.spec?.type === 'dit_model' &&
        paramName === 'architecture' &&
        typeof value === 'string' &&
        value &&
        String(targetData.params?.architecture ?? '') !== value
      ) {
        const cat = archCatalogRef.current;
        const ditSpec = cat?.dit_model?.[value];
        let recVae = ditSpec?.recommended_vae || '';
        let recTe = ditSpec?.recommended_text_encoder || '';
        if (!recVae && cat?.vae) {
          const low = value.toLowerCase();
          for (const [k, v] of Object.entries(cat.vae)) {
            if ((v.compatible_with || []).some((c) => c.toLowerCase() === low)) {
              recVae = k;
              break;
            }
          }
        }
        if (!recTe && cat?.text_encoder) {
          const low = value.toLowerCase();
          for (const [k, v] of Object.entries(cat.text_encoder)) {
            if ((v.compatible_with || []).some((c) => c.toLowerCase() === low)) {
              recTe = k;
              break;
            }
          }
        }
        const updates: Array<{
          nodeId: string;
          nodeTitle: string;
          paramName: 'encoder_arch' | 'vae_type';
          fromValue: string;
          toValue: string;
        }> = [];
        for (const n of currentNodes) {
          if (n.id === nodeId) continue;
          const d = n.data as FlowNodeData | undefined;
          const st = d?.spec?.type;
          if (!d || !st) continue;
          if (st === 'text_encoder' && recTe) {
            const cur = String(d.params?.encoder_arch ?? '');
            if (cur !== recTe) {
              updates.push({
                nodeId: n.id,
                nodeTitle: d.customTitle || d.spec.title,
                paramName: 'encoder_arch',
                fromValue: cur,
                toValue: recTe,
              });
            }
          } else if ((st === 'vae_encoder' || st === 'vae_decoder') && recVae) {
            const cur = String(d.params?.vae_type ?? '');
            if (cur !== recVae) {
              updates.push({
                nodeId: n.id,
                nodeTitle: d.customTitle || d.spec.title,
                paramName: 'vae_type',
                fromValue: cur,
                toValue: recVae,
              });
            }
          }
        }
        if (updates.length > 0) {
          setBackboneSyncPrompt({ architecture: value, updates });
        }
      }

      setNodes((nds) =>
        nds.map((n) => {
          if (n.id !== nodeId) return n;
          const d = n.data as FlowNodeData;
          return {
            ...n,
            data: {
              ...d,
              params: { ...d.params, [paramName]: value },
            },
          };
        })
      );

      const tab = currentTab.current;
      setTabRuns((prev) => {
        if (prev[tab]?.failedNode?.node_id !== nodeId) return prev;
        fetch(`/api/runs/${encodeURIComponent(tab)}/failure`, { method: 'DELETE' }).catch(() => {});
        return { ...prev, [tab]: { ...prev[tab], failedNode: undefined } };
      });
      setNodeValidations((prev) => {
        if (!prev[nodeId]) return prev;
        const next = { ...prev };
        delete next[nodeId];
        return next;
      });
    },
    [setNodes]
  );

  const handleConfirmBackboneSync = useCallback(() => {
    if (!backboneSyncPrompt) return;
    const byId = new Map(backboneSyncPrompt.updates.map((u) => [u.nodeId, u]));
    setNodes((nds) =>
      nds.map((n) => {
        const upd = byId.get(n.id);
        if (!upd) return n;
        const d = n.data as FlowNodeData;
        return {
          ...n,
          data: {
            ...d,
            params: { ...d.params, [upd.paramName]: upd.toValue },
          },
        };
      })
    );
    setNodeValidations((prev) => {
      const next = { ...prev };
      for (const u of backboneSyncPrompt.updates) delete next[u.nodeId];
      return next;
    });
    setBackboneSyncPrompt(null);
  }, [backboneSyncPrompt, setNodes]);

  const handleUpdateNodeMeta = useCallback(
    (
      nodeId: string,
      patch: Pick<FlowNodeData, 'customTitle' | 'customColor' | 'collapsed' | 'customSize'>
    ) => {
      setNodes((nds) =>
        nds.map((n) => (n.id === nodeId ? { ...n, data: { ...n.data, ...patch } } : n))
      );
    },
    [setNodes]
  );

  const handleUpdateNote = useCallback(
    (
      nodeId: string,
      patch: { title?: string; content?: string; color?: string; collapsed?: boolean }
    ) => {
      setNodes((nds) =>
        nds.map((n) => (n.id === nodeId ? { ...n, data: { ...n.data, ...patch } } : n))
      );
    },
    [setNodes]
  );

  const handleAddNote = useCallback(() => {
    const noteNode: Node = {
      id: `note_${Date.now().toString(36)}`,
      type: 'noteNode',
      position: { x: 260 + Math.random() * 140, y: 80 + Math.random() * 100 },
      data: {
        title: 'Workflow Note',
        content: '## Pipeline Notes\n- Double-click to edit **Markdown**\n- Use `notes` to document hyperparameters or experiment ideas',
        color: '#f59e0b',
        collapsed: false,
        onUpdateNote: handleUpdateNote,
      } satisfies NoteNodeData,
    };
    setNodes((nds) => [...nds, noteNode]);
  }, [handleUpdateNote, setNodes]);

  const handleToggleCollapseAll = useCallback(() => {
    const next = !allCollapsed;
    setAllCollapsed(next);
    setNodes((nds) =>
      nds.map((n) => ({
        ...n,
        data: { ...n.data, collapsed: next },
      }))
    );
  }, [allCollapsed, setNodes]);

  const handleAutoLayout = useCallback(() => {
    setNodes((nds) => {
      const computeNodes = nds.filter((n) => n.type !== 'noteNode');
      const inDeg: Record<string, number> = {};
      const adj: Record<string, string[]> = {};
      for (const n of computeNodes) {
        inDeg[n.id] = 0;
        adj[n.id] = [];
      }
      for (const e of edges) {
        if (adj[e.source] && inDeg[e.target] !== undefined) {
          adj[e.source].push(e.target);
          inDeg[e.target] += 1;
        }
      }
      const depth: Record<string, number> = {};
      const queue = computeNodes.filter((n) => inDeg[n.id] === 0).map((n) => n.id);
      for (const id of queue) depth[id] = 0;
      while (queue.length > 0) {
        const curr = queue.shift()!;
        for (const nxt of adj[curr] || []) {
          depth[nxt] = Math.max(depth[nxt] ?? 0, (depth[curr] ?? 0) + 1);
          inDeg[nxt] -= 1;
          if (inDeg[nxt] <= 0) queue.push(nxt);
        }
      }
      const cols: Record<number, string[]> = {};
      for (const n of computeNodes) {
        const col = depth[n.id] ?? 0;
        if (!cols[col]) cols[col] = [];
        cols[col].push(n.id);
      }
      const positions: Record<string, { x: number; y: number }> = {};
      for (const [colStr, ids] of Object.entries(cols)) {
        const col = Number(colStr);
        ids.forEach((id, rowIdx) => {
          positions[id] = { x: 40 + col * 330, y: 60 + rowIdx * 290 };
        });
      }
      return nds.map((n) => (positions[n.id] ? { ...n, position: positions[n.id] } : n));
    });
    setTimeout(() => fitView({ padding: 0.14, duration: 350 }), 60);
  }, [edges, fitView, setNodes]);

  const cloneSelection = useCallback(
    (sourceNodes: Node[], internalEdges: Edge[], incomingEdges: Edge[], keepIncoming: boolean) => {
      if (sourceNodes.length === 0) return;
      const idMap: Record<string, string> = {};
      const suffix = Date.now().toString(36).slice(-4);

      const newNodes: Node[] = sourceNodes.map((orig, idx) => {
        const cloneId = `${orig.id}_c${suffix}${idx}`;
        idMap[orig.id] = cloneId;
        return {
          ...orig,
          id: cloneId,
          selected: true,
          position: { x: orig.position.x + 50, y: orig.position.y + 50 },
          data:
            orig.type === 'noteNode'
              ? { ...orig.data }
              : { ...(orig.data as FlowNodeData), params: { ...(orig.data as FlowNodeData).params } },
        };
      });

      const newEdges: Edge[] = [];
      for (const e of internalEdges) {
        if (idMap[e.source] && idMap[e.target]) {
          newEdges.push({
            ...e,
            id: `e_${idMap[e.source]}_${idMap[e.target]}_${Math.random().toString(36).slice(2, 6)}`,
            source: idMap[e.source],
            target: idMap[e.target],
          });
        }
      }
      if (keepIncoming) {
        for (const e of incomingEdges) {
          if (idMap[e.target]) {
            newEdges.push({
              ...e,
              id: `e_${e.source}_${idMap[e.target]}_${Math.random().toString(36).slice(2, 6)}`,
              target: idMap[e.target],
            });
          }
        }
      }

      setNodes((nds) => [...nds.map((n) => ({ ...n, selected: false })), ...newNodes]);
      if (newEdges.length > 0) {
        setEdges((eds) => [...eds, ...newEdges]);
      }
      if (newNodes.length === 1) {
        setSelectedNodeId(newNodes[0].id);
      }
    },
    [setNodes, setEdges]
  );

  const handleDuplicateNode = useCallback(
    (nodeId: string, keepIncoming = false) => {
      const orig = nodes.find((n) => n.id === nodeId);
      if (!orig) return;
      const incoming = edges.filter((e) => e.target === nodeId);
      cloneSelection([orig], [], incoming, keepIncoming);
    },
    [nodes, edges, cloneSelection]
  );

  const handleDeleteNode = useCallback(
    (nodeId: string) => {
      setNodes((nds) => nds.filter((n) => n.id !== nodeId));
      setEdges((eds) => eds.filter((e) => e.source !== nodeId && e.target !== nodeId));
      if (selectedNodeId === nodeId) setSelectedNodeId(null);
    },
    [selectedNodeId, setNodes, setEdges]
  );

  const handleDisconnectNode = useCallback(
    (nodeId: string) => {
      setEdges((eds) => eds.filter((e) => e.source !== nodeId && e.target !== nodeId));
    },
    [setEdges]
  );

  const handleDeleteEdge = useCallback(
    (edgeId: string) => {
      setEdges((eds) => eds.filter((e) => e.id !== edgeId));
    },
    [setEdges]
  );

  const handleInsertNodeOnEdge = useCallback(
    (edgeId: string, spec: NodeSpec, inPortId: string, outPortId: string, pos: { x: number; y: number }) => {
      const edge = edges.find((e) => e.id === edgeId);
      if (!edge) return;
      const defaults: Record<string, unknown> = {};
      for (const p of spec.params) defaults[p.name] = p.default;
      const newNodeId = makeNodeId(spec.type, nodesRef.current.map((n) => n.id));
      const edgeColor = (edge.data?.color as string) || spec.accent;
      const newNode: Node = {
        id: newNodeId,
        type: 'latentNode',
        position: { x: pos.x - (spec.type === 'reroute' ? 31 : 125), y: pos.y - (spec.type === 'reroute' ? 14 : 60) },
        data: {
          spec,
          params: defaults,
          customColor: spec.type === 'reroute' ? edgeColor : undefined,
          onParamChange: handleParamChange,
          onUpdateNodeMeta: handleUpdateNodeMeta,
        } satisfies FlowNodeData,
      };
      setNodes((nds) => [...nds, newNode]);
      setEdges((eds) => [
        ...eds.filter((e) => e.id !== edgeId),
        {
          id: `e_${edge.source}_${newNodeId}_${Date.now().toString(36)}`,
          source: edge.source,
          sourceHandle: edge.sourceHandle,
          target: newNodeId,
          targetHandle: inPortId,
          type: 'animated',
          data: { color: edgeColor, isRunning },
        },
        {
          id: `e_${newNodeId}_${edge.target}_${Date.now().toString(36)}`,
          source: newNodeId,
          sourceHandle: outPortId,
          target: edge.target,
          targetHandle: edge.targetHandle,
          type: 'animated',
          data: { color: edgeColor, isRunning },
        },
      ]);
    },
    [edges, handleParamChange, handleUpdateNodeMeta, isRunning, setNodes, setEdges]
  );

  // ComfyUI-compatible keyboard shortcuts: Delete, Ctrl+C, Ctrl+V, Ctrl+Shift+V (with inputs), Ctrl+D, Ctrl+Shift+D, Ctrl+A, Esc
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isEditingText =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);

      if (e.key === 'Escape') {
        setContextMenu(null);
        setQuickMenu(null);
        return;
      }
      if (isEditingText) return;

      const key = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && !e.altKey && (key === 'z' || key === 'y')) {
        if (e.defaultPrevented || target?.closest('[role="dialog"]') || document.querySelector('[aria-modal="true"]')) return;
        if (applyCanvasHistoryRef.current(key === 'y' || e.shiftKey ? 'redo' : 'undo')) e.preventDefault();
        return;
      }

      const selectedNodes = nodes.filter((n) => n.selected || n.id === selectedNodeId);
      const selectedIds = new Set(selectedNodes.map((n) => n.id));

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'a') {
        e.preventDefault();
        setNodes((nds) => nds.map((n) => ({ ...n, selected: true })));
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'c' && selectedNodes.length > 0) {
        e.preventDefault();
        const internalEdges = edges.filter((ed) => selectedIds.has(ed.source) && selectedIds.has(ed.target));
        const incomingEdges = edges.filter((ed) => !selectedIds.has(ed.source) && selectedIds.has(ed.target));
        clipboardRef.current = { nodes: selectedNodes, internalEdges, incomingEdges };
        appendLog('info', `Copied ${selectedNodes.length} node(s). Use Ctrl+V or Ctrl+Shift+V (keep inputs).`);
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'v' && clipboardRef.current) {
        e.preventDefault();
        const { nodes: cpNodes, internalEdges, incomingEdges } = clipboardRef.current;
        cloneSelection(cpNodes, internalEdges, incomingEdges, e.shiftKey);
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'd' && selectedNodes.length > 0) {
        e.preventDefault();
        const internalEdges = edges.filter((ed) => selectedIds.has(ed.source) && selectedIds.has(ed.target));
        const incomingEdges = edges.filter((ed) => !selectedIds.has(ed.source) && selectedIds.has(ed.target));
        cloneSelection(selectedNodes, internalEdges, incomingEdges, e.shiftKey);
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b' && selectedNodes.length > 0) {
        e.preventDefault();
        setNodes((prev) =>
          prev.map((n) => {
            if (!selectedIds.has(n.id) || n.type === 'noteNode') return n;
            const cur = Boolean((n.data as FlowNodeData)?.bypassed);
            return { ...n, data: { ...n.data, bypassed: !cur } };
          })
        );
        return;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [nodes, edges, selectedNodeId, cloneSelection, setNodes, appendLog]);

  const nodesRef = useRef(nodes);
  nodesRef.current = nodes;

  const handleValidateNode = useCallback(
    async (nodeId: string) => {
      const targetNode = nodesRef.current.find((n) => n.id === nodeId);
      if (!targetNode) return;
      const d = targetNode.data as FlowNodeData;
      setNodeValidations((prev) => ({ ...prev, [nodeId]: { status: 'checking', message: t('node.validating') } }));
      try {
        const res = await fetch('/api/node/validate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ node_type: d.spec.type, params: d.params }),
        });
        const data = await res.json().catch(() => null);
        if (!res.ok || !data?.message) {
          const message = res.ok ? t('node_check.empty') : errorMessage(res.status, data);
          setNodeValidations((prev) => ({ ...prev, [nodeId]: { status: 'error', message } }));
          appendLog('warn', `[${d.spec.title}] ${message}`);
          return;
        }
        setNodeValidations((prev) => ({
          ...prev,
          [nodeId]: {
            status: data.status || (data.valid ? 'valid' : 'error'),
            message: nodeCheck(data.message, t),
            stats: data.stats,
          },
        }));
        appendLog(data.valid ? 'info' : 'warn', `[${d.spec.title}] ${data.message}`);
      } catch {
        setNodeValidations((prev) => ({
          ...prev,
          [nodeId]: { status: 'error', message: t('node_check.failed') },
        }));
      }
    },
    [appendLog, t]
  );

  useEffect(() => {
    const expired = () => setAuthRequired(true);
    window.addEventListener(SESSION_EXPIRED, expired);
    return () => window.removeEventListener(SESSION_EXPIRED, expired);
  }, []);

  // Check auth status first (for Docker / Cloud Pods with LATENTFLOW_AUTH_ENABLED=true)
  useEffect(() => {
    fetch('/api/auth/status')
      .then((r) => (r.ok ? r.json() : null))
      .then((st: { auth_enabled: boolean; authenticated: boolean } | null) => {
        if (st && st.auth_enabled && !st.authenticated) {
          setAuthRequired(true);
        }
      })
      .catch(() => {})
      .finally(() => setAuthChecked(true));
  }, []);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError('');
    const res = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password: authPassword }),
    });
    if (res.ok) {
      setAuthRequired(false);
      window.location.reload();
    } else {
      setAuthError('Invalid password or access token.');
    }
  };

  // Load node catalog + templates hub from backend (only after auth check passes)
  useEffect(() => {
    if (!authChecked || authRequired) return;
    fetch('/api/nodes')
      .then((r) => (r.ok ? r.json() : null))
      .then((data: NodeSpec[] | null) => {
        if (Array.isArray(data)) setSpecs(data);
      })
      .catch(() => appendLog('error', 'Failed to load node catalog from backend (/api/nodes).'));

    fetch('/api/templates')
      .then((r) => (r.ok ? r.json() : null))
      .then((tpls: WorkflowTemplateDef[] | null) => {
        if (Array.isArray(tpls) && tpls.length > 0) {
          setTemplates(tpls);
          setActiveTemplate(tpls[0]);
        }
      })
      .catch(() => {});
  }, [authChecked, authRequired, appendLog]);

  // Poll live GPU / RAM / CPU telemetry every 2 seconds (only when authenticated)
  useEffect(() => {
    if (!authChecked || authRequired) return;
    let mounted = true;
    const poll = () => {
      fetch('/api/system/live')
        .then((r) => (r.ok ? r.json() : null))
        .then((data: LiveSystemStats | null) => {
          if (mounted && data && Array.isArray(data.gpus)) setSystemStats(data);
        })
        .catch(() => {});
    };
    poll();
    const timer = setInterval(poll, 2000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, [authChecked, authRequired]);

  const hydrateTabGraph = useCallback(
    (tab: WorkspaceTab, catalog: Record<string, NodeSpec>, fit = true) => {
      const builtNodes: Node[] = [];
      for (const sn of tab.nodes) {
        if (sn.kind === 'noteNode') {
          builtNodes.push({
            id: sn.id,
            type: 'noteNode',
            position: sn.position,
            data: {
              title: sn.noteTitle || 'Workflow Note',
              content: sn.noteContent || '',
              color: sn.noteColor || '#f59e0b',
              collapsed: sn.collapsed,
              onUpdateNote: handleUpdateNote,
            } satisfies NoteNodeData,
          });
        } else if (sn.specType && catalog[sn.specType]) {
          builtNodes.push({
            id: sn.id,
            type: 'latentNode',
            position: sn.position,
            ...(sn.customSize && { width: sn.customSize.width, height: sn.customSize.height }),
            data: {
              spec: catalog[sn.specType],
              params: { ...(sn.params || {}) },
              customTitle: sn.customTitle,
              customSize: sn.customSize,
              customColor: sn.customColor,
              collapsed: sn.collapsed,
              bypassed: sn.bypassed,
              onParamChange: handleParamChange,
              onUpdateNodeMeta: handleUpdateNodeMeta,
            } satisfies FlowNodeData,
          });
        }
      }

      // Old probes could have two wires on A. Move the second to B when B is free.
      // Keep any additional wires visible so validation can point out the conflict.
      const previews = new Set(tab.nodes.filter((n) => n.specType === 'data_preview').map((n) => n.id));
      const occupiedB = new Set(tab.edges.filter((e) => e.targetHandle === 'comparison').map((e) => e.target));
      const seenA = new Set<string>();
      const builtEdges: Edge[] = tab.edges.map((se) => {
        let targetHandle = se.targetHandle;
        if (previews.has(se.target) && targetHandle === 'data') {
          if (seenA.has(se.target) && !occupiedB.has(se.target)) {
            targetHandle = 'comparison';
            occupiedB.add(se.target);
          }
          seenA.add(se.target);
        }
        return {
          id: se.id,
          source: se.source,
          sourceHandle: se.sourceHandle,
          target: se.target,
          targetHandle,
          type: 'animated',
          data: { color: se.color || '#818cf8', isRunning: false },
        };
      });

      setNodeValidations({});
      setNodes(builtNodes);
      setEdges(builtEdges);
      setSelectedNodeId(null);
      setValidationIssues([]);
      setBanner(null);
      const ids = builtNodes.map((n) => n.id);
      if (!fit) {
        requestAnimationFrame(() => updateNodeInternals(ids));
        return;
      }
      // Force ReactFlow v12 to measure freshly mounted node Handles so all imported edges render immediately
      requestAnimationFrame(() => {
        updateNodeInternals(ids);
        setEdges(builtEdges.map((e) => ({ ...e })));
      });
      setTimeout(() => {
        updateNodeInternals(ids);
        setEdges(builtEdges.map((e) => ({ ...e })));
        fitView({ padding: 0.14, duration: 280 });
      }, 140);
    },
    [fitView, handleParamChange, handleUpdateNodeMeta, handleUpdateNote, setEdges, setNodes, updateNodeInternals]
  );

  const specsByTypeRef = useRef(specsByType);
  specsByTypeRef.current = specsByType;
  const hydrateTabGraphRef = useRef(hydrateTabGraph);
  hydrateTabGraphRef.current = hydrateTabGraph;

  const loadTemplate = useCallback(
    (tpl: WorkflowTemplateDef, catalog: Record<string, NodeSpec>, targetTabId?: string) => {
      if (Object.keys(catalog).length === 0) return;
      const tid = targetTabId || activeTabId;

      const shouldCollapse =
        settings.defaultNodeState === 'collapsed' ||
        (settings.defaultNodeState === 'auto' && tpl.nodes.length > 8);

      const serNodes: SerializedNode[] = tpl.nodes
        .filter((n) => Boolean(catalog[n.type]))
        .map((n) => ({
          id: n.id,
          kind: 'latentNode',
          specType: n.type,
          position: n.position,
          params: { ...n.params },
          collapsed: shouldCollapse,
        }));

      const serEdges: SerializedEdge[] = tpl.edges.map((e) => {
        const srcNode = tpl.nodes.find((n) => n.id === e.source);
        const srcSpec = srcNode ? catalog[srcNode.type] : undefined;
        const srcPort = srcSpec?.outputs.find((p) => p.id === e.sourceHandle);
        return {
          id: e.id,
          source: e.source,
          sourceHandle: e.sourceHandle,
          target: e.target,
          targetHandle: e.targetHandle,
          color: srcPort?.color || '#818cf8',
        };
      });

      const updatedTab: WorkspaceTab = {
        id: tid,
        name: tpl.name,
        modality: tpl.modality,
        templateId: tpl.id,
        nodes: serNodes,
        edges: serEdges,
      };

      setTabs((prev) => {
        const exists = prev.some((t) => t.id === tid);
        return exists ? prev.map((t) => (t.id === tid ? updatedTab : t)) : [...prev, updatedTab];
      });
      setActiveTabId(tid);
      setActiveTemplate(tpl);
      clearTabFailure(tid);
      hydrateTabGraph(updatedTab, catalog);
    },
    [activeTabId, clearTabFailure, hydrateTabGraph, settings.defaultNodeState]
  );

  const persistWorkspacesNow = useCallback((nextTabs: WorkspaceTab[], nextActiveId: string) => {
    if (nextTabs.length === 0) return;
    const savedAt = Date.now();
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ activeTabId: nextActiveId, savedAt, tabs: nextTabs }));
    } catch {
      // ignore storage quota errors
    }
    const dbPayload = nextTabs.map((t) => ({
      tab_id: t.id,
      name: t.name,
      modality: t.modality,
      is_active: t.id === nextActiveId,
      graph: { templateId: t.templateId, savedAt, nodes: t.nodes, edges: t.edges },
    }));
    const body = JSON.stringify(dbPayload);
    latestDbPayloadRef.current = body;
    fetch('/api/workspaces', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body,
      keepalive: true,
    }).catch(() => {});
  }, []);

  const handleSelectTab = useCallback(
    (nextTabId: string) => {
      if (nextTabId === activeTabId) return;
      const currentSer = serializeGraph(nodes, edges);
      const nextTabs = tabs.map((t) =>
        t.id === activeTabId ? { ...t, nodes: currentSer.nodes, edges: currentSer.edges } : t
      );
      setTabs(nextTabs);
      const targetTab = nextTabs.find((t) => t.id === nextTabId);
      if (targetTab) {
        setActiveTabId(nextTabId);
        hydrateTabGraph(targetTab, specsByType);
        persistWorkspacesNow(nextTabs, nextTabId);
      }
    },
    [activeTabId, nodes, edges, tabs, hydrateTabGraph, specsByType, persistWorkspacesNow]
  );

  /** The generic image training a new tab starts from (Settings: "New tabs start with"). */
  const STARTER_TEMPLATE = 'minimal_image_lora';

  const handleAddTab = useCallback(() => {
    const currentSer = serializeGraph(nodes, edges);
    const newId = `tab_${Date.now().toString(36)}`;
    const starter = settings.newTabStart === 'starter' ? templates.find((tpl) => tpl.id === STARTER_TEMPLATE) : undefined;
    const savedTabs = tabs.map((t) =>
      t.id === activeTabId ? { ...t, nodes: currentSer.nodes, edges: currentSer.edges } : t
    );
    if (starter) {
      setTabs(savedTabs);
      loadTemplate(starter, specsByType, newId);
      return;
    }
    const newTab: WorkspaceTab = {
      id: newId,
      name: `Workflow ${tabs.length + 1}`,
      modality: 'image',
      templateId: 'custom',
      nodes: [],
      edges: [],
    };
    const nextTabs = [...savedTabs, newTab];
    setTabs(nextTabs);
    setActiveTabId(newId);
    hydrateTabGraph(newTab, specsByType);
    persistWorkspacesNow(nextTabs, newId);
  }, [activeTabId, nodes, edges, tabs, templates, settings.newTabStart, loadTemplate, hydrateTabGraph, specsByType, persistWorkspacesNow]);

  const handleRenameTab = useCallback(
    (tabId: string, name: string) => {
      const currentSer = serializeGraph(nodes, edges);
      const nextTabs = tabs.map((t) => {
        const synced = t.id === activeTabId ? { ...t, nodes: currentSer.nodes, edges: currentSer.edges } : t;
        return synced.id === tabId ? { ...synced, name } : synced;
      });
      setTabs(nextTabs);
      persistWorkspacesNow(nextTabs, activeTabId);
    },
    [tabs, activeTabId, nodes, edges, persistWorkspacesNow]
  );

  const handleCloseTab = useCallback(
    (tabId: string) => {
      if (tabs.length <= 1) return;
      if (tabRuns[tabId]?.isRunning) {
        fetch(`/api/train/stop?tab_id=${encodeURIComponent(tabId)}`, { method: 'POST' }).catch(() => {});
      }
      const currentSer = serializeGraph(nodes, edges);
      const remaining = tabs
        .map((t) => (t.id === activeTabId ? { ...t, nodes: currentSer.nodes, edges: currentSer.edges } : t))
        .filter((t) => t.id !== tabId);
      const nextActiveId = tabId === activeTabId ? remaining[0].id : activeTabId;
      setTabs(remaining);
      setTabRuns((prev) => {
        if (!prev[tabId]) return prev;
        const copy = { ...prev };
        delete copy[tabId];
        return copy;
      });
      if (tabId === activeTabId && remaining.length > 0) {
        setActiveTabId(remaining[0].id);
        hydrateTabGraph(remaining[0], specsByType);
      }
      persistWorkspacesNow(remaining, nextActiveId);
    },
    [tabs, tabRuns, activeTabId, nodes, edges, hydrateTabGraph, specsByType, persistWorkspacesNow]
  );

  const refreshRunHistory = useCallback(() => {
    fetch('/api/runs/history?limit=50')
      .then((r) => (r.ok ? r.json() : []))
      .then((list: PersistedRunItem[]) => {
        if (Array.isArray(list)) setRunHistory(list);
      })
      .catch(() => {});
    fetch('/api/db/info')
      .then((r) => (r.ok ? r.json() : null))
      .then((info: DbInfo | null) => {
        if (info && info.path) setDbInfo(info);
      })
      .catch(() => {});
  }, []);

  // Restore saved workspace tabs (newest of SQLite vs localStorage) + live backend runs on startup / F5!
  const initializedRef = useRef(false);
  const hydratedRef = useRef(false);
  const latestDbPayloadRef = useRef<string | null>(null);
  const canvasHistory = useRef(new Map<string, CanvasHistory>());
  const historyTab = useRef<string | null>(null);
  const restoringCanvas = useRef(false);

  useLayoutEffect(() => {
    if (!hydratedRef.current) return;
    const activeTab = tabs.find((tab) => tab.id === activeTabId);
    if (!activeTab || nodes.some((node) => node.dragging || node.resizing)) return;
    for (const id of canvasHistory.current.keys()) {
      if (!tabs.some((tab) => tab.id === id)) canvasHistory.current.delete(id);
    }

    // The serialized graph excludes selection, measurements and live telemetry.
    const snapshot = JSON.stringify({ ...activeTab, ...serializeGraph(nodes, edges) });
    const history = canvasHistory.current.get(activeTabId);
    const switched = historyTab.current !== activeTabId;
    historyTab.current = activeTabId;
    if (!history) {
      canvasHistory.current.set(activeTabId, { current: snapshot, past: [], future: [] });
    } else if (switched || restoringCanvas.current) {
      history.current = snapshot;
    } else if (snapshot !== history.current) {
      history.past.push(history.current);
      if (history.past.length > CANVAS_HISTORY_LIMIT) history.past.shift();
      history.current = snapshot;
      history.future = [];
    }
    restoringCanvas.current = false;
  }, [activeTabId, tabs, nodes, edges]);

  applyCanvasHistoryRef.current = (direction) => {
    if (nodes.some((node) => node.dragging || node.resizing)) return false;
    const history = canvasHistory.current.get(activeTabId);
    if (!history) return false;
    const steps = direction === 'undo' ? history.past : history.future;
    const opposite = direction === 'undo' ? history.future : history.past;
    const previous = steps.pop();
    if (!previous) return false;
    opposite.push(history.current);
    history.current = previous;
    const restored = JSON.parse(previous) as WorkspaceTab;
    restoringCanvas.current = true;
    setTabs((current) => current.map((tab) => tab.id === activeTabId ? restored : tab));
    const template = templates.find((item) => item.id === restored.templateId);
    if (template) setActiveTemplate(template);
    hydrateTabGraph(restored, specsByType, false);
    return true;
  };

  useEffect(() => {
    if (!initializedRef.current && Object.keys(specsByType).length > 0 && templates.length > 0) {
      initializedRef.current = true;

      let localParsed: { activeTabId?: string; savedAt?: number; tabs?: WorkspaceTab[] } | null = null;
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (raw) {
          const p = JSON.parse(raw) as { activeTabId?: string; savedAt?: number; tabs?: WorkspaceTab[] };
          if (Array.isArray(p.tabs) && p.tabs.length > 0) localParsed = p;
        }
      } catch {
        // ignore corrupted storage
      }

      const restoreFromLocalOrDefault = () => {
        if (localParsed && Array.isArray(localParsed.tabs) && localParsed.tabs.length > 0) {
          const targetId =
            localParsed.activeTabId && localParsed.tabs.some((t) => t.id === localParsed!.activeTabId)
              ? localParsed.activeTabId
              : localParsed.tabs[0].id;
          const targetTab = localParsed.tabs.find((t) => t.id === targetId) || localParsed.tabs[0];
          setTabs(localParsed.tabs);
          setActiveTabId(targetTab.id);
          hydrateTabGraph(targetTab, specsByType);
        } else {
          loadTemplate(templates[0], specsByType, 'tab_1');
        }
        hydratedRef.current = true;
      };

      fetch('/api/workspaces')
        .then((r) => (r.ok ? r.json() : []))
        .then((rows: { tab_id: string; name: string; modality: 'image' | 'video' | 'mixed'; is_active: boolean; graph: { templateId?: string; savedAt?: number; nodes?: SerializedNode[]; edges?: SerializedEdge[] } }[]) => {
          if (Array.isArray(rows) && rows.length > 0) {
            const dbSavedAt = rows.reduce((mx, row) => Math.max(mx, Number(row.graph?.savedAt || 0)), 0);
            const localSavedAt = Number(localParsed?.savedAt || 0);
            // If user pressed F5 faster than the backend PUT debounce, localStorage is newer — keep it!
            if (localParsed && localSavedAt > dbSavedAt) {
              restoreFromLocalOrDefault();
              return;
            }
            const dbTabs: WorkspaceTab[] = rows.map((row) => ({
              id: row.tab_id,
              name: row.name,
              modality: row.modality || 'image',
              templateId: row.graph?.templateId || 'custom',
              nodes: row.graph?.nodes || [],
              edges: row.graph?.edges || [],
            }));
            const activeRow = rows.find((r) => r.is_active) || rows[0];
            const targetTab = dbTabs.find((t) => t.id === activeRow.tab_id) || dbTabs[0];
            setTabs(dbTabs);
            setActiveTabId(targetTab.id);
            hydrateTabGraph(targetTab, specsByType);
            hydratedRef.current = true;
          } else {
            restoreFromLocalOrDefault();
          }
        })
        .catch(() => {
          restoreFromLocalOrDefault();
        });

      refreshRunHistory();

      // Restore pending FIFO execution queue so F5 never hides queued jobs!
      fetch('/api/queue')
        .then((r) => (r.ok ? r.json() : []))
        .then((qList: PendingQueueItem[]) => {
          if (Array.isArray(qList)) {
            setPendingQueue(qList.filter((q) => q.status === 'queued'));
          }
        })
        .catch(() => {});

      // Sync any active/recent backend training runs so F5 keeps live training visible!
      fetch('/api/runs')
        .then((r) => r.json())
        .then((runsMap: Record<string, {
          tab_id: string;
          run_id: string;
          status: string;
          backend_engine: string;
          target_image?: string;
          metrics?: StepMetric[];
          samples?: SamplePreview[];
          logs?: { level?: string; message: string }[];
          phase_progress?: PhaseProgress | null;
          failed_node?: TabRunState['failedNode'];
          pulsing_node_id?: string | null;
          per_node?: Record<string, NodeMetricSnapshot>;
        }>) => {
          const hydratedRuns: Record<string, TabRunState> = {};
          for (const [tid, snap] of Object.entries(runsMap || {})) {
            const mList = snap.metrics || [];
            const running = snap.status === 'running';
            const lastPerNode = { ...(mList.length > 0 ? mList[mList.length - 1].per_node || {} : {}), ...(snap.per_node || {}) };
            const perNodeHist: Record<string, number[]> = {};
            for (const m of mList) {
              if (m.per_node) {
                for (const [nid, pSnap] of Object.entries(m.per_node)) {
                  if (!perNodeHist[nid]) perNodeHist[nid] = [];
                  perNodeHist[nid].push(pSnap.chart_value);
                }
              }
            }
            hydratedRuns[tid] = {
              runId: snap.run_id,
              failedNode: snap.failed_node ?? undefined,
              isRunning: running,
              // what was on screen before a reload: the working node and the loading bar
              pulsingNodeId: running ? snap.pulsing_node_id || null : null,
              phaseProgress: running ? snap.phase_progress || null : null,
              backendEngine: snap.backend_engine || '',
              metrics: mList,
              perNodeMetrics: lastPerNode,
              perNodeHistory: perNodeHist,
              samples: snap.samples || [],
              targetImage: snap.target_image,
              logs: (snap.logs || []).map((l, i) => ({
                id: `restored-${i}`,
                level: (l.level as LogEntry['level']) || 'info',
                message: l.message,
                ts: 'restored',
              })),
            };
          }
          if (Object.keys(hydratedRuns).length > 0) {
            setTabRuns((prev) => ({ ...prev, ...hydratedRuns }));
          }
        })
        .catch(() => {});
    }
  }, [specsByType, templates, loadTemplate, hydrateTabGraph, refreshRunHistory]);

  // Auto-save open tabs & edits to localStorage + local SQLite DB so F5 or browser switches never lose work
  useEffect(() => {
    if (!hydratedRef.current || tabs.length === 0) return;
    const savedAt = Date.now();
    const currentSer = serializeGraph(nodes, edges);
    const snapshotTabs = tabs.map((t) =>
      t.id === activeTabId ? { ...t, nodes: currentSer.nodes, edges: currentSer.edges } : t
    );
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ activeTabId, savedAt, tabs: snapshotTabs }));
    } catch {
      // ignore storage quota errors
    }

    const dbPayload = snapshotTabs.map((t) => ({
      tab_id: t.id,
      name: t.name,
      modality: t.modality,
      is_active: t.id === activeTabId,
      graph: { templateId: t.templateId, savedAt, nodes: t.nodes, edges: t.edges },
    }));
    const serializedBody = JSON.stringify(dbPayload);
    latestDbPayloadRef.current = serializedBody;

    const timer = setTimeout(() => {
      fetch('/api/workspaces', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: serializedBody,
      }).catch(() => {});
    }, 350);

    return () => clearTimeout(timer);
  }, [nodes, edges, tabs, activeTabId]);

  // Flush any pending workspace edits immediately on F5 / tab close
  useEffect(() => {
    const flushOnUnload = () => {
      const body = latestDbPayloadRef.current;
      if (!body || !hydratedRef.current) return;
      try {
        fetch('/api/workspaces', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body,
          keepalive: true,
        }).catch(() => {});
      } catch {
        // ignore
      }
    };
    window.addEventListener('pagehide', flushOnUnload);
    window.addEventListener('beforeunload', flushOnUnload);
    return () => {
      window.removeEventListener('pagehide', flushOnUnload);
      window.removeEventListener('beforeunload', flushOnUnload);
    };
  }, []);

  // Ctrl+S / Cmd+S shortcut to open Save Custom Workflow modal
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's' && !fileManagerOpen) {
        e.preventDefault();
        setSavedWorkflowsOpen(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [fileManagerOpen]);

  // Fill the loss chart with the steps sent while the page was not listening (sleeping tab, dropped socket).
  const tabRunsRef = useRef(tabRuns);
  tabRunsRef.current = tabRuns;
  const resyncLiveRuns = useCallback(() => {
    for (const [tid, run] of Object.entries(tabRunsRef.current)) {
      if (!run.isRunning || !run.runId) continue;
      const runId = run.runId;
      fetch(`/api/runs/${encodeURIComponent(runId)}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((detail) => {
          if (!detail) return;
          const saved = metricsFromDetail(detail);
          setTabRuns((prev) => {
            const cur = prev[tid];
            if (!cur || cur.runId !== runId) return prev;
            return { ...prev, [tid]: { ...cur, metrics: mergeMetrics(saved, cur.metrics) } };
          });
        })
        .catch(() => {});
    }
  }, []);
  const resyncLiveRunsRef = useRef(resyncLiveRuns);
  resyncLiveRunsRef.current = resyncLiveRuns;
  useEffect(() => {
    const onVisible = () => {
      if (document.visibilityState === 'visible') resyncLiveRunsRef.current();
    };
    document.addEventListener('visibilitychange', onVisible);
    return () => document.removeEventListener('visibilitychange', onVisible);
  }, []);

  // Auto-reconnecting WebSocket live telemetry (survives server restarts & Cloud Pod hiccups!)
  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let disposed = false;
    let connectedOnce = false;

    const connect = async () => {
      if (disposed) return;
      let ticket = '';
      try {
        const r = await fetch('/api/auth/ws-ticket');
        if (r.ok) ticket = String((await r.json()).ticket || '');
      } catch {
        // server unreachable: the socket below fails and schedules a retry
      }
      if (disposed) return;
      const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
      ws = new WebSocket(`${protocol}://${window.location.host}/ws/telemetry?ticket=${encodeURIComponent(ticket)}`);
      const sock = ws;
      let lastMessageAt = Date.now();
      // A connection a proxy dropped without closing it never fires onclose: ping it, and reconnect
      // when nothing (not even the pong) came back for a while.
      const heartbeat = setInterval(() => {
        if (sock.readyState !== WebSocket.OPEN) return;
        if (Date.now() - lastMessageAt > 45000) {
          sock.close();
          return;
        }
        try {
          sock.send('ping');
        } catch {
          // closing: onclose reconnects
        }
      }, 15000);
      sock.addEventListener('message', () => {
        lastMessageAt = Date.now();
      });
      sock.addEventListener('close', () => clearInterval(heartbeat));
      ws.onopen = () => {
        if (connectedOnce) resyncLiveRunsRef.current();
        connectedOnce = true;
      };

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          if (msg.type === 'pong' || msg.type === 'connected') return;
          if (msg.type === 'queue_updated' && Array.isArray(msg.queue)) {
            setPendingQueue(msg.queue.filter((q: PendingQueueItem) => q.status === 'queued'));
            refreshRunHistory();
            return;
          }
          if (msg.type === 'workspace_pushed' && msg.tab) {
            const pushed: WorkspaceTab = msg.tab;
            setTabs((prev) => {
              const exists = prev.some((t) => t.id === pushed.id);
              return exists ? prev.map((t) => (t.id === pushed.id ? pushed : t)) : [...prev, pushed];
            });
            if (msg.activate !== false) {
              setActiveTabId(pushed.id);
              hydrateTabGraphRef.current(pushed, specsByTypeRef.current);
            }
            return;
          }
          const tid: string = msg.tab_id || 'tab_1';

          if (msg.type === 'run_started') {
            setTabRuns((prev) => ({
              ...prev,
              [tid]: {
                ...EMPTY_RUN,
                isRunning: true,
                runId: msg.run_id,
                backendEngine: msg.backend_engine || '',
                logs: prev[tid]?.logs || [],
              },
            }));
            setDockOpen(true);
            refreshRunHistory();
          } else if (msg.type === 'phase_progress') {
            setTabRuns((prev) => ({
              ...prev,
              [tid]: {
                ...(prev[tid] || EMPTY_RUN),
                isRunning: prev[tid]?.isRunning ?? false,
                phaseProgress: msg.phase && prev[tid]?.isRunning
                  ? {
                      phase: String(msg.phase),
                      label: String(msg.label || msg.phase),
                      percent: Number(msg.percent ?? 0),
                      detail: msg.detail ? String(msg.detail) : '',
                    }
                  : null,
              },
            }));
          } else if (msg.type === 'node_pulse') {
            setTabRuns((prev) => {
              const cur = prev[tid];
              if (!cur?.isRunning) return prev;
              return {
                ...prev,
                [tid]: { ...cur, pulsingNodeId: msg.node_id },
              };
            });
          } else if (msg.type === 'step_metrics') {
            const stepMsg = msg as StepMetric;
            setTabRuns((prev) => {
              const cur = prev[tid] || EMPTY_RUN;
              const nextHist = { ...cur.perNodeHistory };
              if (stepMsg.per_node) {
                for (const [nid, snap] of Object.entries(stepMsg.per_node)) {
                  nextHist[nid] = nextHist[nid]
                    ? [...nextHist[nid].slice(-120), snap.chart_value]
                    : [snap.chart_value];
                }
              }
              return {
                ...prev,
                [tid]: {
                  ...cur,
                  isRunning: cur.isRunning,
                  phaseProgress: msg.no_loss ? cur.phaseProgress : null,
                  metrics: msg.no_loss
                    ? cur.metrics
                    : (() => {
                        const prev = cur.metrics.length >= MAX_METRICS ? cur.metrics.slice(-(MAX_METRICS - 1)) : cur.metrics.slice();
                        if (prev.length > 0 && prev[prev.length - 1].per_node) {
                          prev[prev.length - 1] = { ...prev[prev.length - 1], per_node: undefined };
                        }
                        prev.push(stepMsg);
                        return prev;
                      })(),
                  // progress reports (no loss) carry only the working nodes: keep what the others show
                  perNodeMetrics: stepMsg.per_node
                    ? msg.no_loss
                      ? { ...cur.perNodeMetrics, ...stepMsg.per_node }
                      : stepMsg.per_node
                    : cur.perNodeMetrics,
                  perNodeHistory: nextHist,
                },
              };
            });
          } else if (msg.type === 'sample_preview') {
            setTabRuns((prev) => {
              const cur = prev[tid] || EMPTY_RUN;
              return {
                ...prev,
                [tid]: {
                  ...cur,
                  samples: [
                    ...cur.samples.slice(-20),
                    {
                      step: msg.step,
                      image: msg.image,
                      video_url: msg.video_url ?? null,
                      preview_kind: msg.preview_kind ?? null,
                      noisy_image: msg.noisy_image ?? null,
                      input_image: msg.input_image ?? null,
                      ref_images: Array.isArray(msg.ref_images) ? msg.ref_images : null,
                      target_image: msg.target_image ?? null,
                      loss: typeof msg.loss === 'number' ? msg.loss : null,
                      timestep: typeof msg.timestep === 'number' ? msg.timestep : null,
                      prompt: msg.prompt ?? null,
                      sample_name: msg.sample_name ?? null,
                      sample_path: msg.sample_path ?? null,
                    },
                  ],
                },
              };
            });
          } else if (msg.type === 'target_preview') {
            setTabRuns((prev) => ({
              ...prev,
              [tid]: { ...(prev[tid] || EMPTY_RUN), targetImage: msg.image },
            }));
          } else if (msg.type === 'trigger_alert') {
            setBanner({ kind: 'ok', text: `🔔 ${msg.message}` });
            appendLog('warn', `🔔 [Alert] ${msg.message}`, tid);
            if (msg.sound && msg.sound !== 'none') {
              try {
                const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
                const ctx = new AudioCtx();
                const now = ctx.currentTime;
                const notes =
                  msg.sound === 'alarm'
                    ? [880, 660, 880, 660]
                    : msg.sound === 'beep'
                      ? [740, 740]
                      : [523.25, 659.25, 783.99];
                notes.forEach((freq, i) => {
                  const osc = ctx.createOscillator();
                  const gain = ctx.createGain();
                  osc.type = msg.sound === 'alarm' ? 'sawtooth' : 'sine';
                  osc.frequency.setValueAtTime(freq, now + i * 0.13);
                  gain.gain.setValueAtTime(0.001, now + i * 0.13);
                  gain.gain.exponentialRampToValueAtTime(0.14, now + i * 0.13 + 0.02);
                  gain.gain.exponentialRampToValueAtTime(0.0001, now + i * 0.13 + 0.22);
                  osc.connect(gain);
                  gain.connect(ctx.destination);
                  osc.start(now + i * 0.13);
                  osc.stop(now + i * 0.13 + 0.24);
                });
              } catch {
                // browser autoplay policy may block before user interaction
              }
            }
          } else if (msg.type === 'log') {
            appendLog(msg.level || 'info', msg.message, tid);
          } else if (msg.type === 'run_completed') {
            setTabRuns((prev) => ({
              ...prev,
              [tid]: { ...(prev[tid] || EMPTY_RUN), isRunning: false, pulsingNodeId: null, phaseProgress: null, failedNode: undefined },
            }));
            appendLog('info', 'Execution completed successfully!', tid);
            refreshRunHistory();
          } else if (msg.type === 'run_stopped') {
            setTabRuns((prev) => ({
              ...prev,
              [tid]: { ...(prev[tid] || EMPTY_RUN), isRunning: false, pulsingNodeId: null, phaseProgress: null, failedNode: undefined },
            }));
            appendLog('warn', 'Execution stopped by user.', tid);
            refreshRunHistory();
          } else if (msg.type === 'run_error') {
            setTabRuns((prev) => {
              const run = prev[tid] || EMPTY_RUN;
              if (run.isRunning && run.runId && msg.run_id && run.runId !== msg.run_id) return prev;
              return { ...prev, [tid]: {
                ...run, isRunning: false, pulsingNodeId: null, phaseProgress: null,
                failedNode: msg.node_id ? { node_id: msg.node_id, message: msg.message } : undefined,
              } };
            });
            appendLog('error', `Execution error: ${msg.message}`, tid);
            refreshRunHistory();
          }
        } catch {
          // ignore malformed packets
        }
      };

      ws.onclose = () => {
        if (!disposed) {
          reconnectTimer = setTimeout(connect, 1500);
        }
      };
    };

    connect();
    return () => {
      disposed = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, [appendLog, refreshRunHistory]);

  const latestLoss = metrics.length > 0 ? metrics[metrics.length - 1].loss : undefined;
  const lossHistory = useMemo(() => metrics.map((m) => m.loss), [metrics]);
  const latestPreview = samples.length > 0 ? samples[samples.length - 1].image : undefined;

  const prepPhase = useMemo(() => {
    if (!isRunning || !phaseProgress || phaseProgress.percent >= 100) return null;
    const p = phaseProgress.phase.toLowerCase();
    if (p === 'downloading' || p === 'loading' || p === 'caching' || p === 'calibrating') {
      return p;
    }
    return null;
  }, [isRunning, phaseProgress]);

  useEffect(() => {
    setEdges((eds) => {
      const hasOutgoing = pulsingNodeId ? eds.some((e) => e.source === pulsingNodeId) : false;
      let changed = false;
      const next = eds.map((e) => {
        const isActiveFlow = Boolean(
          isRunning &&
            !prepPhase &&
            pulsingNodeId &&
            (hasOutgoing ? e.source === pulsingNodeId : e.target === pulsingNodeId)
        );
        const patch: Record<string, unknown> = {
          isRunning: isRunning && !prepPhase,
          isActiveFlow,
          animationMode: settings.animationMode,
          edgeStyle: settings.edgeStyle,
        };
        const data = (e.data ?? {}) as Record<string, unknown>;
        if (Object.entries(patch).every(([key, value]) => data[key] === value)) return e;
        changed = true;
        return { ...e, data: { ...data, ...patch } };
      });
      return changed ? next : eds;
    });
  }, [edges, isRunning, prepPhase, pulsingNodeId, settings.animationMode, settings.edgeStyle, setEdges]);

  // nodes with a wire: a disconnected or bypassed node takes no part in the run, so it never lights up
  const wiredNodeIds = useMemo(() => new Set(edges.flatMap((e) => [e.source, e.target])), [edges]);

  useEffect(() => {
    setNodes((nds) => {
      let changed = false;
      const next = nds.map((n) => {
        let patch: Record<string, unknown>;
        if (n.type === 'noteNode') {
          patch = { onUpdateNote: handleUpdateNote };
        } else {
          const specType = (n.data as FlowNodeData).spec?.type || '';
          const takesPart = wiredNodeIds.has(n.id) && !(n.data as FlowNodeData).bypassed;
          let nodeRunning = isRunning && takesPart;
          let nodePulsing = isRunning && pulsingNodeId === n.id;

          if (prepPhase) {
            // During weight loading/downloading/caching, highlight ONLY the responsible node(s)
            const isPrepOwner =
              takesPart && (
              ((prepPhase === 'downloading' || prepPhase === 'loading') && specType === 'dit_model') ||
              (prepPhase === 'caching' &&
                (specType === 'latent_cache' || specType === 'vae_encoder' || specType === 'text_encoder')) ||
              (prepPhase === 'calibrating' && specType === 'platos_key'));
            nodeRunning = isPrepOwner;
            nodePulsing = isPrepOwner;
          }

          patch = {
            isRunning: nodeRunning,
            isPulsing: nodePulsing,
            nodeVisualMode: settings.nodeVisualMode,
            draggingPort,
            nodeMetric: perNodeMetrics[n.id],
            validation: nodeValidations[n.id],
            latestLoss,
            lossHistory,
            previewImage: latestPreview,
            targetImage,
            onValidateNode: handleValidateNode,
            onDismissError: handleDismissNodeError,
            onUpdateNodeMeta: handleUpdateNodeMeta,
          };
        }
        const data = n.data as Record<string, unknown>;
        if (Object.entries(patch).every(([key, value]) => data[key] === value)) return n;
        changed = true;
        return { ...n, data: { ...data, ...patch } };
      });
      // returning the same array stops React here; otherwise this effect would feed itself
      return changed ? next : nds;
    });
  }, [nodes, wiredNodeIds, isRunning, prepPhase, pulsingNodeId, settings.nodeVisualMode, draggingPort, perNodeMetrics, nodeValidations, latestLoss, lossHistory, latestPreview, targetImage, handleValidateNode, handleDismissNodeError, handleUpdateNodeMeta, handleUpdateNote, setNodes]);

  const onConnectStart = useCallback(
    (_event: unknown, params: OnConnectStartParams) => {
      didConnectRef.current = false;
      connectOriginRef.current = null;
      setQuickMenu(null);
      if (!params.nodeId || !params.handleId || !params.handleType) return;
      const node = nodes.find((n) => n.id === params.nodeId);
      const spec = (node?.data as FlowNodeData | undefined)?.spec;
      if (!spec) return;
      const list = params.handleType === 'source' ? spec.outputs : spec.inputs;
      const port = list.find((p) => p.id === params.handleId);
      if (port) {
        const info = {
          nodeId: params.nodeId,
          handleId: params.handleId,
          handleType: params.handleType,
          portType: port.port_type,
          color: port.color,
        };
        connectOriginRef.current = info;
        setDraggingPort({
          portType: port.port_type,
          handleType: params.handleType,
          color: port.color,
        });
      }
    },
    [nodes, edges, t]
  );

  const onConnectEnd = useCallback(
    (event: MouseEvent | TouchEvent) => {
      const origin = connectOriginRef.current;
      setDraggingPort(null);
      connectOriginRef.current = null;

      if (!origin || didConnectRef.current) return;

      const clientX = 'changedTouches' in event ? event.changedTouches[0].clientX : event.clientX;
      const clientY = 'changedTouches' in event ? event.changedTouches[0].clientY : event.clientY;

      // Smart Drop-on-Node Auto-Connect: dropping a wire anywhere on a compatible node
      // fills the next available compatible port in declaration order!
      const dropEl =
        (document.elementFromPoint(clientX, clientY) as HTMLElement | null) ||
        (event.target as HTMLElement | null);
      const nodeEl = dropEl?.closest('.react-flow__node') as HTMLElement | null;
      const droppedNodeId = nodeEl?.getAttribute('data-id');

      if (droppedNodeId && droppedNodeId !== origin.nodeId) {
        const handle = dropEl?.closest('.react-flow__handle');
        if (handle) return;
        const droppedNode = nodes.find((n) => n.id === droppedNodeId);
        const droppedSpec = (droppedNode?.data as FlowNodeData | undefined)?.spec;
        if (droppedSpec) {
          const TENSOR_TYPES = new Set(['TENSOR', 'LATENT', 'CONDITIONING', 'PREDICTION', 'MEDIA_BATCH', 'GUIDE_BATCH']);
          const isCompatible = (a: string, b: string) =>
            a === b ||
            a === 'ANY' ||
            b === 'ANY' ||
            (a === 'TENSOR' && TENSOR_TYPES.has(b)) ||
            (b === 'TENSOR' && TENSOR_TYPES.has(a));

          const candidates = (origin.handleType === 'source' ? droppedSpec.inputs : droppedSpec.outputs).filter((p) =>
            isCompatible(origin.portType, p.port_type)
          );

          if (candidates.length > 0) {
            // Prefer exact type matches first, preserving port order on the node
            const ordered = [
              ...candidates.filter((p) => p.port_type === origin.portType),
              ...candidates.filter((p) => p.port_type !== origin.portType),
            ];

            // Outputs may fan out. A body drop fills the first free input, or replaces the first cable.
            const chosen = origin.handleType === 'source'
              ? ordered.find((p) => !inputOccupied(edges, droppedNodeId, p.id)) ?? ordered[0]
              : ordered[0];
            if (!chosen) {
              setBanner({ kind: 'error', text: t('canvas.input_occupied') });
              return;
            }

            const newEdge: Edge =
              origin.handleType === 'source'
                ? {
                    id: `e_${origin.nodeId}_${origin.handleId}_${droppedNodeId}_${chosen.id}_${Date.now().toString(36)}`,
                    source: origin.nodeId,
                    sourceHandle: origin.handleId,
                    target: droppedNodeId,
                    targetHandle: chosen.id,
                    type: 'animated',
                    data: { color: origin.color || '#818cf8', isRunning },
                  }
                : {
                    id: `e_${droppedNodeId}_${chosen.id}_${origin.nodeId}_${origin.handleId}_${Date.now().toString(36)}`,
                    source: droppedNodeId,
                    sourceHandle: chosen.id,
                    target: origin.nodeId,
                    targetHandle: origin.handleId,
                    type: 'animated',
                    data: { color: chosen.color || origin.color || '#818cf8', isRunning },
                  };

            const duplicate = edges.some(
              (e) =>
                e.source === newEdge.source &&
                e.sourceHandle === newEdge.sourceHandle &&
                e.target === newEdge.target &&
                e.targetHandle === newEdge.targetHandle
            );
            if (!duplicate) {
              setEdges((eds) => plugInto(eds, newEdge));
            }
          }
        }
        return;
      }

      const target = event.target as HTMLElement | null;
      if (!target || !target.classList.contains('react-flow__pane')) return;

      const flowPos = screenToFlowPosition({ x: clientX, y: clientY });

      setQuickSearch('');
      setQuickMenu({
        screenX: clientX,
        screenY: clientY,
        flowPos,
        originNodeId: origin.nodeId,
        originHandleId: origin.handleId,
        originHandleType: origin.handleType,
        portType: origin.portType,
        color: origin.color,
      });
    },
    [nodes, edges, isRunning, setEdges, screenToFlowPosition, t]
  );

  const spawnAndConnectFromQuickMenu = useCallback(
    (spec: NodeSpec, matchingPortId: string) => {
      if (!quickMenu) return;
      const defaults: Record<string, unknown> = {};
      for (const p of spec.params) defaults[p.name] = p.default;
      const newNodeId = makeNodeId(spec.type, nodesRef.current.map((n) => n.id));
      const offsetX = quickMenu.originHandleType === 'target' ? (spec.type === 'reroute' ? -70 : -270) : 12;
      const newNode: Node = {
        id: newNodeId,
        type: 'latentNode',
        position: { x: quickMenu.flowPos.x + offsetX, y: quickMenu.flowPos.y - (spec.type === 'reroute' ? 14 : 60) },
        data: {
          spec,
          params: defaults,
          customColor: spec.type === 'reroute' ? quickMenu.color : undefined,
          onParamChange: handleParamChange,
          onUpdateNodeMeta: handleUpdateNodeMeta,
        } satisfies FlowNodeData,
      };
      setNodes((nds) => [...nds, newNode]);

      const newEdge: Edge =
        quickMenu.originHandleType === 'source'
          ? {
              id: `e_${quickMenu.originNodeId}_${newNodeId}_${Date.now().toString(36)}`,
              source: quickMenu.originNodeId,
              sourceHandle: quickMenu.originHandleId,
              target: newNodeId,
              targetHandle: matchingPortId,
              type: 'animated',
              data: { color: quickMenu.color, isRunning },
            }
          : {
              id: `e_${newNodeId}_${quickMenu.originNodeId}_${Date.now().toString(36)}`,
              source: newNodeId,
              sourceHandle: matchingPortId,
              target: quickMenu.originNodeId,
              targetHandle: quickMenu.originHandleId,
              type: 'animated',
              data: { color: quickMenu.color, isRunning },
            };

      setEdges((eds) => plugInto(eds, newEdge));
      setQuickMenu(null);
    },
    [quickMenu, edges, t, handleParamChange, handleUpdateNodeMeta, handleValidateNode, isRunning, setNodes, setEdges]
  );

  const isValidConnection = useCallback(
    (connection: Edge | Connection) => {
      if (connection.source === connection.target) return false;
      const srcNode = nodes.find((n) => n.id === connection.source);
      const tgtNode = nodes.find((n) => n.id === connection.target);
      const srcSpec = (srcNode?.data as FlowNodeData | undefined)?.spec;
      const tgtSpec = (tgtNode?.data as FlowNodeData | undefined)?.spec;
      if (!srcSpec || !tgtSpec) return false;
      const srcPort = srcSpec.outputs.find((p) => p.id === connection.sourceHandle);
      const tgtPort = tgtSpec.inputs.find((p) => p.id === connection.targetHandle);
      if (!srcPort || !tgtPort) return false;
      const TENSOR_TYPES = new Set(['TENSOR', 'LATENT', 'CONDITIONING', 'PREDICTION', 'MEDIA_BATCH', 'GUIDE_BATCH']);
      if (srcPort.port_type === tgtPort.port_type) return true;
      if (srcPort.port_type === 'ANY' || tgtPort.port_type === 'ANY') return true;
      // pictures made by a branch (grayscale, blur, edges of the targets) can serve as the references of a pair
      if (srcPort.port_type === 'MEDIA_BATCH' && tgtPort.port_type === 'GUIDE_BATCH') return true;
      if (
        (srcPort.port_type === 'TENSOR' && TENSOR_TYPES.has(tgtPort.port_type)) ||
        (tgtPort.port_type === 'TENSOR' && TENSOR_TYPES.has(srcPort.port_type))
      ) {
        return true;
      }
      return false;
    },
    [nodes, edges]
  );

  const onConnect = useCallback(
    (connection: Connection) => {
      didConnectRef.current = true;
      const srcNode = nodes.find((n) => n.id === connection.source);
      const srcSpec = (srcNode?.data as FlowNodeData | undefined)?.spec;
      const srcPort = srcSpec?.outputs.find((p) => p.id === connection.sourceHandle);
      setEdges((eds) =>
        plugInto(eds, {
          ...connection,
          type: 'animated',
          data: { color: srcPort?.color || '#818cf8', isRunning },
        })
      );
    },
    [nodes, isRunning, setEdges]
  );

  const addNodeAt = useCallback(
    (spec: NodeSpec, position: { x: number; y: number }, overrides: Record<string, unknown> = {}) => {
      const defaults: Record<string, unknown> = {};
      for (const p of spec.params) defaults[p.name] = p.default;
      Object.assign(defaults, overrides);
      const newNode: Node = {
        id: makeNodeId(spec.type, nodesRef.current.map((n) => n.id)),
        type: 'latentNode',
        position,
        data: {
          spec,
          params: defaults,
          collapsed: settings.defaultNodeState === 'collapsed',
          onParamChange: handleParamChange,
          onUpdateNodeMeta: handleUpdateNodeMeta,
        } satisfies FlowNodeData,
      };
      setNodes((nds) => [...nds, newNode]);
    },
    [handleParamChange, handleUpdateNodeMeta, setNodes, settings.defaultNodeState]
  );

  const handleFileDrop = useCallback(
    async (pending: Promise<DroppedFile[]>, position: { x: number; y: number }) => {
      try {
        setBanner({ kind: 'ok', text: t('execution.reading') });
        const source = await importFiles(await pending);
        const spec = specsByType[source.nodeType];
        if (!spec) throw new Error(`Node '${source.nodeType}' is not available.`);
        addNodeAt(spec, position, source.params);
        setBanner({ kind: 'ok', text: `Imported ${source.summary} as ${spec.title}.` });
      } catch (err) {
        setBanner({ kind: 'error', text: err instanceof Error ? err.message : String(err) });
      }
    },
    [addNodeAt, specsByType, t]
  );

  const buildPayload = useCallback(() => {
    const computeNodes = nodes.filter((n) => n.type !== 'noteNode');
    const dsNode = computeNodes.find((n) => (n.data as FlowNodeData).spec?.type === 'dataset_loader');
    const currentTab = tabs.find((t) => t.id === activeTabId);
    const modality =
      ((dsNode?.data as FlowNodeData | undefined)?.params?.modality as 'image' | 'video' | 'mixed') ||
      currentTab?.modality ||
      activeTemplate?.modality ||
      'image';

    return {
      name: currentTab?.name || activeTemplate?.name || 'Custom Workflow',
      tab_id: activeTabId,
      modality,
      nodes: computeNodes.map((n) => {
        const d = n.data as FlowNodeData;
        return {
          id: n.id,
          type: d.spec.type,
          position: n.position,
          params: d.params,
          bypassed: Boolean(d.bypassed),
        };
      }),
      edges: edges.map((e) => ({
        id: e.id,
        source: e.source,
        source_handle: e.sourceHandle || '',
        sourceHandle: e.sourceHandle || '',
        target: e.target,
        target_handle: e.targetHandle || '',
        targetHandle: e.targetHandle || '',
      })),
    };
  }, [activeTemplate, nodes, edges]);

  const handleNewCanvas = () => {
    setNodes([]);
    setEdges([]);
    setSelectedNodeId(null);
    setActiveTemplate({
      id: 'custom-blank',
      name: 'Untitled Workflow',
      modality: 'image',
      description: '',
      nodes: [],
      edges: [],
    });
    setBanner({ kind: 'ok', text: t('execution.blank') });
  };

  const handleImportJson = (rawText: string) => {
    try {
      const parsed = JSON.parse(rawText);
      const rawNodes = Array.isArray(parsed.nodes) ? parsed.nodes : [];
      const rawEdges = Array.isArray(parsed.edges) ? parsed.edges : [];
      const imported: WorkflowTemplateDef = {
        id: `imported-${Date.now()}`,
        name: parsed.name || 'Imported Workflow',
        modality: parsed.modality || 'image',
        description: parsed.description || '',
        nodes: rawNodes.map((n: Record<string, unknown>, idx: number) => ({
          id: String(n.id || `node_${idx}`),
          type: String(n.type || n.specType || ''),
          position: (n.position as { x: number; y: number }) || { x: 80 + (idx % 4) * 320, y: 80 + Math.floor(idx / 4) * 260 },
          params: (n.params as Record<string, unknown>) || {},
        })),
        edges: rawEdges.map((e: Record<string, string>, idx: number) => ({
          id: e.id || `imp_e_${idx}_${Date.now()}`,
          source: e.source,
          sourceHandle: e.sourceHandle || e.source_handle || '',
          target: e.target,
          targetHandle: e.targetHandle || e.target_handle || '',
        })),
      };
      const unique = dedupeNodeIds(imported.nodes, imported.edges);
      imported.nodes = unique.nodes;
      imported.edges = unique.edges;
      if (unique.renamed.length) {
        appendLog('warn', `Imported workflow had repeated node ids (${unique.renamed.join(', ')}); the copies were renamed and start without cables.`);
      }
      loadTemplate(imported, specsByType);
      setBanner({
        kind: 'ok',
        text: `Imported "${imported.name}" (${imported.nodes.length} nodes, ${imported.edges.length} connections).`,
      });
      appendLog('info', `Imported workflow "${imported.name}" (${imported.nodes.length} nodes, ${imported.edges.length} edges).`);
    } catch {
      setBanner({ kind: 'error', text: t('execution.parse') });
    }
  };

  const focusNode = useCallback(
    (nodeId: string) => {
      setSelectedNodeId(nodeId);
      fitView({ nodes: [{ id: nodeId }], padding: 0.95, duration: 400 });
    },
    [fitView]
  );

  const applyValidationIssues = useCallback((issues: ValidationIssue[]) => {
    const shown = issues.map((issue) => ({ ...issue, message: issueText(issue, t) }));
    setValidationIssues(shown);
    const map: Record<string, NodeValidationState> = {};
    for (const issue of shown) {
      if (!issue.node_id) continue;
      const existing = map[issue.node_id];
      const status = issue.level === 'error' ? 'error' : 'warning';
      // Keep error priority over warning
      if (!existing || (existing.status !== 'error' && status === 'error')) {
        map[issue.node_id] = { status, message: issue.message, fromGraph: true };
      }
    }
    setNodeValidations((prev) => ({
      ...Object.fromEntries(Object.entries(prev).filter(([, value]) => !value.fromGraph)), ...map,
    }));
  }, [t]);

  const handleValidate = async () => {
    setValidationIssues([]);
    setValidateState({ status: 'validating' });
    const payload = buildPayload();
    try {
      const res = await fetch('/api/graph/validate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = (await res.json()) as { valid: boolean; issues: ValidationIssue[] };
      const issues = data.issues || [];
      applyValidationIssues(issues);
      if (data.valid && issues.length === 0) {
        clearTabFailure(activeTabId);
        setValidateState({ status: 'valid' });
        setBanner({ kind: 'ok', text: t('validation.valid').replace('{nodes}', String(payload.nodes.length)).replace('{links}', String(payload.edges.length)) });
        appendLog('info', `Validation passed (${payload.modality.toUpperCase()} pipeline).`);
      } else if (data.valid) {
        clearTabFailure(activeTabId);
        setValidateState({ status: 'warn', count: issues.length });
        setBanner({ kind: 'ok', text: t('validation.warnings').replace('{count}', String(issues.length)) });
        appendLog('warn', `Validation passed with ${issues.length} warning(s).`);
      } else {
        const msg = issues.map((i) => issueText(i, t)).join(' | ');
        setValidateState({ status: 'error', count: issues.length });
        setBanner({ kind: 'error', text: t('validation.failed').replace('{count}', String(issues.length)) });
        appendLog('error', `Validation failed: ${msg}`);
        const firstErr = issues.find((i) => i.node_id);
        if (firstErr?.node_id) focusNode(firstErr.node_id);
      }
    } catch (err) {
      setValidateState({ status: 'error', count: 1 });
      setBanner({ kind: 'error', text: t('validation.request_failed').replace('{error}', String(err)) });
      appendLog('error', t('validation.request_failed').replace('{error}', String(err)));
    }
  };

  const handleStart = async (targetNodeId?: string) => {
    setBanner(null);
    setValidationIssues([]);
    setNodeValidations((prev) => Object.fromEntries(Object.entries(prev).filter(([, value]) => !value.fromGraph)));
    const startTabId = activeTabId;
    // Optimistic instant UI feedback: clear previous run's console logs/metrics/samples (saved in SQLite History)
    setTabRuns((prev) => ({
      ...prev,
      [startTabId]: { ...EMPTY_RUN, isRunning: true },
    }));
    setDockOpen(true);

    try {
      const payload = { ...buildPayload(), ...(targetNodeId ? { target_node_id: targetNodeId } : {}) };
      const res = await fetch('/api/train/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        const { run_id } = await res.json();
        setTabRuns((prev) => ({
          ...prev,
          [startTabId]: { ...(prev[startTabId] || EMPTY_RUN), runId: prev[startTabId]?.runId || run_id },
        }));
        if (targetNodeId) {
          setBanner({ kind: 'ok', text: t('execution.run', {node: targetNodeId}) });
        }
      } else {
        setTabRuns((prev) => ({
          ...prev,
          [startTabId]: { ...(prev[startTabId] || EMPTY_RUN), isRunning: false },
        }));
        const err = await res.json();
        const detail = err.detail;
        if (detail && typeof detail === 'object' && Array.isArray(detail.issues)) {
          applyValidationIssues(detail.issues);
          const first = detail.issues.find((i: ValidationIssue) => i.level === 'error');
          const text = first ? issueText(first, t) : detail.message || 'Graph validation failed';
          setBanner({ kind: 'error', text });
          appendLog('error', text);
          const firstErr = detail.issues.find((i: ValidationIssue) => i.node_id);
          if (firstErr?.node_id) focusNode(firstErr.node_id);
        } else {
          setBanner({ kind: 'error', text: String(detail || t('execution.start')) });
          appendLog('error', String(detail || t('execution.start')));
        }
      }
    } catch {
      setTabRuns((prev) => ({
        ...prev,
        [startTabId]: { ...(prev[startTabId] || EMPTY_RUN), isRunning: false },
      }));
      setBanner({ kind: 'error', text: t('execution.network') });
    }
  };

  // before a run starts: the Studio may still hold GPU memory from a finished run (asked once per start)
  const [vramGuard, setVramGuard] = useState<{ heldMb: number; proceed: () => void } | null>(null);
  const guardVram = (proceed: () => void) => {
    const held = studioHeldMb(systemStats);
    if (systemStats && !systemStats.studio_busy && held >= LEFTOVER_MB) setVramGuard({ heldMb: held, proceed });
    else proceed();
  };

  const handleQueueCurrentTab = async () => {
    const payload = buildPayload();
    const res = await fetch('/api/queue/enqueue', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const data = await res.json();
      setPendingQueue((data.queue || []).filter((q: PendingQueueItem) => q.status === 'queued'));
      setBanner({ kind: 'ok', text: t('execution.queue', {name: payload.name, position: data.position}) });
      appendLog('info', `Enqueued "${payload.name}" into chained execution queue.`);
    } else {
      const err = await res.json();
      const detail = err.detail;
      const issues: ValidationIssue[] = Array.isArray(detail?.issues) ? detail.issues : [];
      const errors = issues.filter((issue) => issue.level === 'error');
      if (issues.length) applyValidationIssues(issues);
      const message = errors.length ? issueText(errors[0], t) : detail?.message || String(detail || 'Queue failed');
      setBanner({ kind: 'error', text: message });
      for (const error of errors) appendLog('error', issueText(error, t), payload.tab_id);
      if (!errors.length) appendLog('error', message, payload.tab_id);
      const nodeId = errors.find((issue) => issue.node_id)?.node_id;
      if (nodeId) focusNode(nodeId);
    }
  };

  const handleCancelPending = async (jobId: string) => {
    const res = await fetch(`/api/queue/${encodeURIComponent(jobId)}`, { method: 'DELETE' });
    if (res.ok) {
      const data = await res.json();
      setPendingQueue((data.queue || []).filter((q: PendingQueueItem) => q.status === 'queued'));
    }
  };

  const handleStopJob = async (tabId: string) => {
    await fetch(`/api/train/stop?tab_id=${encodeURIComponent(tabId)}`, { method: 'POST' });
    setTabRuns((prev) => ({
      ...prev,
      [tabId]: { ...(prev[tabId] || EMPTY_RUN), isRunning: false, pulsingNodeId: null },
    }));
  };

  const handleStopAll = async () => {
    try {
      await fetch('/api/train/stop-all', { method: 'POST' });
    } catch {
      // still reset local UI state
    }
    setPendingQueue([]);
    setTabRuns((prev) => {
      const next: Record<string, TabRunState> = {};
      for (const [tid, r] of Object.entries(prev)) {
        next[tid] = { ...r, isRunning: false, pulsingNodeId: null, phaseProgress: null };
      }
      return next;
    });
    refreshRunHistory();
    setBanner({ kind: 'ok', text: t('execution.stopped') });
  };

  const handleStop = async () => {
    await handleStopJob(activeTabId);
  };

  const handleSaveCheckpointNow = async () => {
    try {
      const res = await fetch(`/api/train/save-checkpoint?tab_id=${encodeURIComponent(activeTabId)}`, {
        method: 'POST',
      });
      if (res.ok) {
        setBanner({ kind: 'ok', text: t('execution.save') });
        appendLog('info', '[Checkpoint] Manual save requested — saving after current step...', activeTabId);
      } else {
        appendLog('error', '[Checkpoint] No active training run on this tab to save.');
      }
    } catch {
      appendLog('error', '[Checkpoint] Network error while requesting checkpoint save.');
    }
  };

  const handleClearFinishedJobs = async () => {
    setTabRuns((prev) => {
      const next: Record<string, TabRunState> = {};
      for (const [k, v] of Object.entries(prev)) {
        if (v.isRunning) next[k] = v;
      }
      return next;
    });
    await fetch('/api/runs/history/finished', { method: 'DELETE' }).catch(() => {});
    refreshRunHistory();
  };

  const handleDeleteHistoryRun = async (runId: string) => {
    await fetch(`/api/runs/${encodeURIComponent(runId)}`, { method: 'DELETE' }).catch(() => {});
    refreshRunHistory();
  };

  const handleRestoreHistoryRun = async (runId: string) => {
    try {
      const res = await fetch(`/api/runs/${encodeURIComponent(runId)}`);
      if (!res.ok) return;
      const detail = await res.json();
      if (!detail.graph || !Array.isArray(detail.graph.nodes)) {
        setBanner({ kind: 'error', text: t('execution.missing') });
        return;
      }
      const isLiveRunning = detail.status === 'running';
      const newTabId = isLiveRunning && detail.tab_id ? String(detail.tab_id) : `history_${runId}`;
      const restoredTab: WorkspaceTab = {
        id: newTabId,
        name: `${detail.workflow_name} (${detail.run_id.slice(0, 6)})`,
        modality: detail.modality === 'video' ? 'video' : 'image',
        templateId: 'restored_run',
        nodes: detail.graph.nodes.map(
          (
            n: { id: string; type: string; position?: { x: number; y: number }; params?: Record<string, unknown> },
            idx: number
          ) => ({
            id: n.id,
            kind: 'latentNode' as const,
            specType: n.type,
            position:
              n.position && (n.position.x !== 0 || n.position.y !== 0)
                ? n.position
                : { x: 60 + (idx % 4) * 320, y: 80 + Math.floor(idx / 4) * 280 },
            params: n.params || {},
          })
        ),
        edges: (detail.graph.edges || []).map(
          (e: {
            id: string;
            source: string;
            source_handle?: string;
            sourceHandle?: string;
            target: string;
            target_handle?: string;
            targetHandle?: string;
          }) => {
            const srcHandle = e.source_handle || e.sourceHandle || '';
            const tgtHandle = e.target_handle || e.targetHandle || '';
            const srcNode = detail.graph.nodes.find((n: { id: string }) => n.id === e.source);
            const srcSpec = srcNode ? specsByType[srcNode.type] : undefined;
            const srcPort = srcSpec?.outputs.find((p) => p.id === srcHandle);
            return {
              id: e.id,
              source: e.source,
              sourceHandle: srcHandle,
              target: e.target,
              targetHandle: tgtHandle,
              color: srcPort?.color || '#818cf8',
            };
          }
        ),
      };
      const currentSer = serializeGraph(nodes, edges);
      setTabs((prev) => {
        const updated = prev.map((t) =>
          t.id === activeTabId ? { ...t, nodes: currentSer.nodes, edges: currentSer.edges } : t
        );
        const exists = updated.some((t) => t.id === newTabId);
        return exists ? updated.map((t) => (t.id === newTabId ? restoredTab : t)) : [...updated, restoredTab];
      });
      setActiveTabId(newTabId);
      hydrateTabGraph(restoredTab, specsByType);
      // Also restore saved metrics, sample previews, target image, per-node outputs & logs from SQLite!
      setTabRuns((prev) => ({
        ...prev,
        [newTabId]: {
          ...EMPTY_RUN,
          isRunning: isLiveRunning,
          runId: runId,
          backendEngine: detail.backend_engine || '',
          targetImage: detail.target_image || undefined,
          samples: Array.isArray(detail.samples) ? detail.samples : [],
          perNodeMetrics: detail.per_node && typeof detail.per_node === 'object' ? detail.per_node : {},
          metrics: metricsFromDetail(detail),
          logs: (detail.logs || []).map((l: { level?: string; message?: string }, i: number) => ({
            id: `hist-${i}`,
            level: (l.level as LogEntry['level']) || 'info',
            message: String(l.message || ''),
            ts: 'history',
          })),
        },
      }));
      setDockOpen(true);
      setBanner({ kind: 'ok', text: `Restored workflow, samples & metrics from run ${detail.run_id}.` });
    } catch {
      setBanner({ kind: 'error', text: t('execution.restore') });
    }
  };

  const handleExportJson = () => {
    const payload = buildPayload();
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${payload.name.toLowerCase().replace(/\s+/g, '_')}.latentflow.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const selectedNode = useMemo(
    () => (selectedNodeId ? nodes.find((n) => n.id === selectedNodeId && n.type !== 'noteNode') : undefined),
    [selectedNodeId, nodes]
  );

  if (!authChecked) {
    return (
      <div className="h-screen w-screen bg-[#090b10] flex items-center justify-center text-xs font-mono text-slate-400">
        Connecting to LatentFlow Studio...
      </div>
    );
  }

  if (authRequired) {
    return (
      <div
        className="h-screen w-screen bg-[#090b10] flex items-center justify-center p-6"
        style={{
          backgroundImage:
            'radial-gradient(circle at 50% 25%, rgba(99, 102, 241, 0.14), transparent 55%), radial-gradient(circle at 80% 80%, rgba(34, 211, 238, 0.08), transparent 45%)',
        }}
      >
        <form
          onSubmit={handleLogin}
          className="w-full max-w-md rounded-2xl bg-[#0e131f]/95 border border-slate-700/80 shadow-2xl overflow-hidden backdrop-blur-xl"
        >
          <div className="relative border-b border-slate-800/90 bg-[#070a10]">
            <img
              src="/assets/banner.jpg"
              alt="LatentFlow — PyTorch-first visual AI training studio"
              className="w-full h-44 object-cover object-center select-none pointer-events-none"
              draggable={false}
            />
          </div>
          <div className="p-6 space-y-4">
            <div className="space-y-1">
              <p className="text-xs text-slate-400 leading-relaxed">
                {t('auth.enabled_hint')}
              </p>
            </div>
            <input
              autoFocus
              type="password"
              value={authPassword}
              onChange={(e) => setAuthPassword(e.target.value)}
              placeholder={t('auth.password_placeholder')}
              className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-indigo-400"
            />
            {authError && <div className="text-xs text-rose-400">{authError}</div>}
            <button
              type="submit"
              className="w-full py-2.5 rounded-xl bg-gradient-to-r from-indigo-500 to-cyan-500 hover:from-indigo-400 hover:to-cyan-400 text-xs font-semibold text-white cursor-pointer shadow-lg shadow-indigo-950/50 transition-all"
            >
              {t('auth.unlock_studio')}
            </button>
          </div>
        </form>
      </div>
    );
  }

  const activeTabName = tabs.find((t) => t.id === activeTabId)?.name || activeTemplate?.name || 'Custom Workflow';
  const tabSummaries = tabs.map((t) => {
    const run = tabRuns[t.id];
    const last = run?.metrics?.[run.metrics.length - 1];
    return {
      id: t.id,
      name: t.name,
      isRunning: Boolean(run?.isRunning),
      progressText: run?.isRunning && last ? `${last.step}/${last.max_steps}` : undefined,
    };
  });

  const queueJobs = Object.entries(tabRuns).map(([tid, run]) => {
    const tab = tabs.find((t) => t.id === tid);
    const last = run.metrics[run.metrics.length - 1];
    return {
      tabId: tid,
      name: tab?.name || tid,
      isRunning: run.isRunning,
      step: last?.step || 0,
      maxSteps: last?.max_steps || 0,
      status: run.isRunning ? ('running' as const) : ('completed' as const),
      backendEngine: run.backendEngine,
    };
  });

  const activeRunId = activeRun?.runId || (activeRun?.isRunning
    ? null
    : runHistory.find((run) => run.tab_id === activeTabId && run.status !== 'queued')?.run_id
      || (activeTabId.startsWith('history_') ? activeTabId.slice('history_'.length) : null));

  const activeTabModality = tabs.find((x) => x.id === activeTabId)?.modality || 'image';
  const phoneTelemetry = isPhone && phoneView === 'telemetry';
  const assistantTabName = tabs.find((tab) => tab.id === activeTabId)?.name ?? activeTabId;

  const modalInspector = selectedNode && settings.inspectorMode === 'modal';
  const workflowBanner = banner && validationIssues.length === 0 && (
    <div role={banner.kind === 'error' ? 'alert' : 'status'}
      onClick={() => setBanner(null)}
      title={t('diagnostics.dismiss')}
      className={`px-3.5 py-2 rounded-xl text-xs font-medium border backdrop-blur-md shadow-xl flex items-center gap-2 cursor-pointer ${
        banner.kind === 'ok'
          ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200'
          : 'bg-rose-500/15 border-rose-500/40 text-rose-200'
      }`}
    >
      <span>{banner.text}<ErrorFix message={banner.text} /></span>
      <span className="text-[11px] opacity-60 hover:opacity-100 pl-1">×</span>
    </div>
  );
  const workflowIssues = validationIssues.length > 0 && !draggingPort && (
    <div role="alert" className={`${modalInspector ? '' : 'absolute top-3 left-1/2 -translate-x-1/2 z-30'} w-full max-w-xl rounded-2xl bg-[#0e131f]/96 border border-rose-500/45 backdrop-blur-xl shadow-2xl p-3 space-y-2`}>
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold text-rose-300">
          {t('diagnostics.title')} ({validationIssues.length})
        </span>
        <button
          onClick={() => { setValidationIssues([]); if (modalInspector) setBanner(null); }}
          className="text-[11px] text-slate-400 hover:text-white cursor-pointer"
        >
          {t('diagnostics.dismiss')}
        </button>
      </div>
      <div className="max-h-36 overflow-y-auto space-y-1.5">
        {validationIssues.map((issue, idx) => (
          <div
            key={idx}
            className={`flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-xl border text-[11px] ${
              issue.level === 'error'
                ? 'bg-rose-500/10 border-rose-500/30 text-rose-200'
                : 'bg-amber-500/10 border-amber-500/30 text-amber-200'
            }`}
          >
            <span className="leading-snug">{issue.message}<ErrorFix message={issue.message} /></span>
            {issue.node_id && (
              <button
                onClick={() => focusNode(issue.node_id!)}
                className="shrink-0 px-2 py-1 rounded-lg bg-slate-950/90 hover:bg-indigo-600 text-[10px] font-mono text-white border border-slate-700 cursor-pointer transition-colors"
              >
                {t('diagnostics.focus').replace('{node}', issue.node_id)}
              </button>
            )}
          </div>
        ))}
      </div>
    </div>
  );

  return (
    <div className="h-screen w-screen flex flex-col bg-[#090b10] text-slate-100 overflow-hidden">
      <TopBar
        activeWorkflowName={activeTabName}
        onOpenTemplates={() => setGalleryOpen(true)}
        onOpenIntegrations={() => { setIntegrationsTab(undefined); setIntegrationsOpen(true); }}
        onOpenSettings={() => setSettingsOpen(true)}
        onOpenSummary={() => setSummaryOpen(true)}
        onOpenArchitect={
          liveArchitectures.length > 0 || liveArchitectureIssues.length > 0 ? () => setArchitectModalOpen(true) : undefined
        }
        architectSummary={
          liveArchitectures.length > 0
            ? `${focusedArchitecture.summary.total_params_m}M · ${focusedArchitecture.summary.total_layers}L`
            : liveArchitectureIssues.length > 0
              ? t('arch.badge_issue')
              : undefined
        }
        onOpenFileManager={() => openFileManagerAt('')}
        onOpenSavedWorkflows={() => setSavedWorkflowsOpen(true)}
        systemStats={systemStats}
        queueJobs={queueJobs}
        pendingQueue={pendingQueue}
        runHistory={runHistory}
        dbInfo={dbInfo}
        onQueueCurrentTab={() => guardVram(() => void handleQueueCurrentTab())}
        onCancelPending={handleCancelPending}
        onFocusTab={(tid) => {
          const match =
            runHistory.find((r) => r.tab_id === tid && r.status === 'running') ||
            runHistory.find((r) => r.tab_id === tid);
          if (match) {
            void handleRestoreHistoryRun(match.run_id);
            return;
          }
          const exists = tabs.some((t) => t.id === tid);
          if (exists) {
            handleSelectTab(tid);
            setDockOpen(true);
          }
        }}
        onStopJob={handleStopJob}
        onStopAll={handleStopAll}
        onClearFinishedJobs={handleClearFinishedJobs}
        onDeleteHistoryRun={handleDeleteHistoryRun}
        onRestoreHistoryRun={handleRestoreHistoryRun}
        isRunning={isRunning}
        allCollapsed={allCollapsed}
        onToggleCollapseAll={handleToggleCollapseAll}
        onAddNote={handleAddNote}
        onNewCanvas={handleNewCanvas}
        onImportJson={handleImportJson}
        onExportJson={handleExportJson}
        onValidate={handleValidate}
        validateState={validateState}
        onStart={() => guardVram(() => void handleStart())}
        onStop={handleStop}
        onSaveCheckpoint={handleSaveCheckpointNow}
        assistantSlot={isPhone ? <Assistant docked tabId={activeTabId} tabName={assistantTabName} /> : undefined}
      />

      <TabBar
        tabs={tabSummaries}
        activeTabId={activeTabId}
        onSelectTab={handleSelectTab}
        onAddTab={handleAddTab}
        onCloseTab={handleCloseTab}
        onCloseTabs={(idsToClose) => {
          const idSet = new Set(idsToClose);
          for (const cid of idsToClose) {
            if (tabRuns[cid]?.isRunning) {
              fetch(`/api/train/stop?tab_id=${encodeURIComponent(cid)}`, { method: 'POST' }).catch(() => {});
            }
          }
          const currentSer = serializeGraph(nodes, edges);
          const remaining = tabs
            .map((t) => (t.id === activeTabId ? { ...t, nodes: currentSer.nodes, edges: currentSer.edges } : t))
            .filter((t) => !idSet.has(t.id));
          if (remaining.length === 0) return;
          const nextActiveId = idSet.has(activeTabId) ? remaining[0].id : activeTabId;
          setTabs(remaining);
          setTabRuns((prev) => {
            const copy = { ...prev };
            for (const cid of idsToClose) delete copy[cid];
            return copy;
          });
          if (idSet.has(activeTabId)) {
            setActiveTabId(remaining[0].id);
            hydrateTabGraph(remaining[0], specsByType);
          }
          persistWorkspacesNow(remaining, nextActiveId);
        }}
        onRenameTab={handleRenameTab}
      />

      {visibleNotice && validationIssues.length === 0 && (
        <div role={visibleNotice.level === 'error' ? 'alert' : 'status'}
          className="flex min-w-0 shrink-0 items-center gap-2 border-b border-slate-800 bg-[#0d111a] px-3 py-1 text-[11px]">
          <span aria-hidden="true" className={`h-1.5 w-1.5 shrink-0 rounded-full ${visibleNotice.level === 'error'
            ? 'bg-rose-400' : visibleNotice.level === 'warn' ? 'bg-amber-400' : 'bg-sky-400'}`} />
          <span className="min-w-0 flex-1 truncate text-slate-300" title={trainingNotice(visibleNotice.message, t)}>
            {trainingNotice(visibleNotice.message.split('/').length > 3
              ? visibleNotice.message.replace(/(?:\/[^\s]+)+\/([^/\s]+)$/, '$1') : visibleNotice.message, t)}
          </span>
          {visibleNotice.level === 'error' && <ErrorFix message={visibleNotice.message} />}
          <button type="button" className="shrink-0 rounded px-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
            aria-label={t('diagnostics.dismiss')}
            onClick={() => setDismissedNotice((previous) => ({ ...previous, [activeTabId]: visibleNotice.id }))}>×</button>
        </div>
      )}

      {isPhone && (
        <div role="tablist" aria-label={t('telemetry.title')} className="flex shrink-0 gap-1 border-b border-slate-800/80 bg-[#0a0d14] p-1">
          {(['canvas', 'telemetry'] as const).map((view) => (
            <button key={view} type="button" role="tab" aria-selected={phoneTelemetry === (view === 'telemetry')}
              onClick={() => setPhoneView(view)}
              className={`flex-1 rounded-lg py-1.5 text-xs font-semibold ${phoneTelemetry === (view === 'telemetry')
                ? 'bg-indigo-600/25 text-indigo-100 border border-indigo-400/50' : 'text-slate-400 border border-transparent'}`}>
              {view === 'telemetry' ? t('telemetry.title') : t('topbar.canvas')}
            </button>
          ))}
        </div>
      )}

      <div className={`flex-1 min-h-0 relative ${phoneTelemetry ? 'hidden' : 'flex'}`}>
        <NodePalette
          specs={specs}
          open={settings.showPalette}
          onToggleOpen={() => updateSettings({ showPalette: !settings.showPalette })}
          onAddNode={(spec) => addNodeAt(spec, { x: 420 + Math.random() * 140, y: 180 + Math.random() * 140 })}
        />

        <div
          className="flex-1 relative min-w-0"
          onDragOver={(e) => {
            e.preventDefault();
            e.dataTransfer.dropEffect = hasFiles(e.dataTransfer) ? 'copy' : 'move';
          }}
          onDrop={(e) => {
            e.preventDefault();
            if (hasFiles(e.dataTransfer)) {
              void handleFileDrop(readDrop(e.dataTransfer), screenToFlowPosition({ x: e.clientX, y: e.clientY }));
              return;
            }
            const type = e.dataTransfer.getData('application/latentflow-node');
            const spec = specsByType[type];
            if (!spec) return;
            const pos = screenToFlowPosition({ x: e.clientX, y: e.clientY });
            addNodeAt(spec, pos);
          }}
        >
          {/* Live Workflow Context Tags (Core DiT, Adapter, Quantization, Mode) */}
          {(() => {
            const ditN = nodes.find((n) => (n.data as FlowNodeData)?.spec?.type === 'dit_model');
            const loraN = nodes.find((n) => (n.data as FlowNodeData)?.spec?.type === 'lora_adapter');
            const dsN = nodes.find((n) => (n.data as FlowNodeData)?.spec?.type === 'dataset_loader');
            const forgeN = nodes.find((n) => (n.data as FlowNodeData)?.spec?.type === 'save_to_disk');
            const ditArch = ditN ? String((ditN.data as FlowNodeData).params?.architecture || '') : '';
            const ditQuant = ditN ? String((ditN.data as FlowNodeData).params?.quantization || '') : '';
            const hasTrainingReferences = Boolean(ditN && dsN &&
              String((dsN.data as FlowNodeData).params?.guide_mode || 'none') !== 'none');
            const adapterType = loraN ? String((loraN.data as FlowNodeData).params?.adapter_type || 'LoRA') : '';
            const adapterRank = loraN ? Number((loraN.data as FlowNodeData).params?.rank || 0) : 0;
            const modality = dsN ? String((dsN.data as FlowNodeData).params?.modality || '') : '';
            if (!ditArch && !forgeN) return null;
            return (
              <div
                className={`absolute left-3 z-20 flex items-center gap-1.5 flex-wrap pointer-events-none transition-all ${
                  settings.showPalette ? 'top-3' : 'top-14'
                }`}
              >
                {ditArch && (
                  <span className="px-2 py-0.5 rounded-lg bg-[#0d1220]/90 border border-orange-400/40 text-[10.5px] font-mono font-semibold text-orange-200 backdrop-blur-md shadow">
                    {ditArch}
                  </span>
                )}
                {adapterType && (
                  <span className="px-2 py-0.5 rounded-lg bg-[#0d1220]/90 border border-amber-400/35 text-[10px] font-mono text-amber-200 backdrop-blur-md shadow">
                    {adapterType === 'Full Fine-Tune' ? 'Full FT' : `${adapterType}${adapterRank ? ` r${adapterRank}` : ''}`}
                  </span>
                )}
                {ditQuant && ditQuant !== 'none' && (
                  <span className="px-2 py-0.5 rounded-lg bg-[#0d1220]/90 border border-cyan-400/35 text-[10px] font-mono text-cyan-200 backdrop-blur-md shadow">
                    {ditQuant}
                  </span>
                )}
                {hasTrainingReferences && (
                  <span className="px-2 py-0.5 rounded-lg bg-[#0d1220]/90 border border-pink-400/35 text-[10px] font-mono text-pink-200 backdrop-blur-md shadow">
                    {t('references.training')}
                  </span>
                )}
                {forgeN && (
                  <span className="px-2 py-0.5 rounded-lg bg-[#0d1220]/90 border border-emerald-400/40 text-[10px] font-mono text-emerald-200 backdrop-blur-md shadow">
                    Dataset Forge
                  </span>
                )}
                {modality && (
                  <span className="px-1.5 py-0.5 rounded-lg bg-[#0d1220]/80 border border-slate-700/80 text-[9.5px] font-mono uppercase text-slate-400 backdrop-blur-md">
                    {modality}
                  </span>
                )}
              </div>
            );
          })()}

          {draggingPort && (
            <div
              className="absolute top-3 left-1/2 -translate-x-1/2 z-30 px-4 py-2 rounded-xl text-xs font-medium border backdrop-blur-md shadow-2xl flex items-center gap-2 bg-slate-950/90 text-white"
              style={{ borderColor: draggingPort.color, boxShadow: `0 0 20px -4px ${draggingPort.color}` }}
            >
              <span className="w-2.5 h-2.5 rounded-full animate-ping" style={{ backgroundColor: draggingPort.color }} />
              <span>
                <strong style={{ color: draggingPort.color }}>{draggingPort.portType}</strong> — {t('connect.hint')}
              </span>
            </div>
          )}

          {!draggingPort && (
            <div className="absolute top-3 left-1/2 -translate-x-1/2 z-30 w-full max-w-xl flex flex-col gap-2 pointer-events-none [&>*]:pointer-events-auto">
              {phaseProgress && (
                <TopProgress
                  stage={phaseProgress.phase}
                  label={phaseProgress.label}
                  percent={phaseProgress.percent}
                  left={phaseProgress.detail}
                  right={phaseProgress.detail ? 'Preparing before Step 1...' : undefined}
                />
              )}
              <TransferProgress />
              {!modalInspector && workflowBanner}
            </div>
          )}

          {!modalInspector && workflowIssues}

          <ReactFlow
            nodes={nodes}
            edges={edges}
            minZoom={0.08}
            maxZoom={2.5}
            onNodesChange={handleNodeChanges}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            onConnectStart={onConnectStart}
            onConnectEnd={onConnectEnd}
            isValidConnection={isValidConnection}
            connectionRadius={34}
            deleteKeyCode={['Delete', 'Backspace']}
            // as in ComfyUI: Ctrl (Cmd on a Mac) + click adds to the selection, Ctrl + drag draws a selection box; Shift still works
            multiSelectionKeyCode={['Control', 'Meta', 'Shift']}
            selectionKeyCode={['Control', 'Meta', 'Shift']}
            onNodeClick={(_e, node) => {
              setQuickMenu(null);
              setContextMenu(null);
              setSelectedNodeId(node.id);
            }}
            onNodeDragStart={(event, node, draggedNodes) => {
              altDrag.current = null;
              if (!event.altKey) return;
              const prefix =
                node.type === 'noteNode'
                  ? 'note'
                  : (node.data as FlowNodeData)?.spec?.type || 'node';
              const cloneId = `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`;
              const clonedData =
                node.type === 'noteNode'
                  ? { ...(node.data as NoteNodeData) }
                  : {
                      ...(node.data as FlowNodeData),
                      params: { ...((node.data as FlowNodeData)?.params || {}) },
                      isPulsing: false,
                    };
              const cloneNode: Node = {
                id: cloneId,
                type: node.type,
                position: { x: node.position.x, y: node.position.y },
                data: clonedData,
                style: node.style,
                width: node.width,
                height: node.height,
              };
              altDrag.current = {
                sourceId: node.id,
                cloneId,
                stationary: new Set(draggedNodes.map((dragged) => dragged.id)),
              };
              setNodes((prev) => [...prev.map((current) => current.selected ? { ...current, selected: false } : current),
                { ...cloneNode, selected: true }]);
              setSelectedNodeId(cloneId);
            }}
            onNodeDragStop={() => { altDrag.current = null; }}
            onPaneClick={() => {
              setQuickMenu(null);
              setContextMenu(null);
              setSelectedNodeId(null);
            }}
            onPaneContextMenu={(e) => {
              e.preventDefault();
              setQuickMenu(null);
              setCtxSearch('');
              setContextMenu({
                kind: 'pane',
                screenX: e.clientX,
                screenY: e.clientY,
                flowPos: screenToFlowPosition({ x: e.clientX, y: e.clientY }),
              });
            }}
            onNodeContextMenu={(e, node) => {
              e.preventDefault();
              setQuickMenu(null);
              setContextMenu({
                kind: 'node',
                screenX: e.clientX,
                screenY: e.clientY,
                flowPos: screenToFlowPosition({ x: e.clientX, y: e.clientY }),
                nodeId: node.id,
              });
            }}
            onEdgeContextMenu={(e, edge) => {
              e.preventDefault();
              setQuickMenu(null);
              setContextMenu({
                kind: 'edge',
                screenX: e.clientX,
                screenY: e.clientY,
                flowPos: screenToFlowPosition({ x: e.clientX, y: e.clientY }),
                edgeId: edge.id,
              });
            }}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            fitView
            colorMode="dark"
            proOptions={{ hideAttribution: true }}
          >
            {settings.canvasBg !== 'none' && (
              <Background
                variant={
                  settings.canvasBg === 'grid'
                    ? BackgroundVariant.Lines
                    : settings.canvasBg === 'cross'
                      ? BackgroundVariant.Cross
                      : BackgroundVariant.Dots
                }
                gap={22}
                size={1.2}
                color={THEME_META[settings.theme].gridColor}
              />
            )}
            <Controls />
            {showMiniMap && !isPhone && (
              <MiniMap
                pannable
                zoomable
                nodeColor={(n) => {
                  if (n.type === 'noteNode') return (n.data as NoteNodeData)?.color || '#f59e0b';
                  const d = n.data as FlowNodeData;
                  return d?.customColor || d?.spec?.accent || '#6366f1';
                }}
                maskColor="rgba(9, 11, 16, 0.72)"
              />
            )}
          </ReactFlow>

          <button
            type="button"
            onClick={() => setShowMiniMap((v) => !v)}
            className="max-md:hidden absolute bottom-3 right-3 z-20 px-2.5 py-1 rounded-lg bg-slate-900/90 hover:bg-slate-800 border border-slate-700/80 text-[10px] font-mono text-slate-300 backdrop-blur-md shadow-lg cursor-pointer transition-colors"
            title={showMiniMap ? t('canvas.hide_map') : t('canvas.show_map')}
          >
            {showMiniMap ? t('canvas.hide_map') : t('canvas.show_map')}
          </button>

          {/* Subtle Port Legend */}
          <div className="max-md:hidden absolute bottom-3 left-14 z-20 px-2.5 py-1 rounded-lg bg-slate-900/85 border border-slate-800/90 text-[10px] text-slate-400 backdrop-blur-md flex items-center gap-3 pointer-events-none">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-[2px] bg-indigo-400 rotate-45 inline-block" />
              <span>{t('canvas.required')}</span>
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full border-2 border-indigo-400 inline-block" />
              <span>{t('canvas.optional')}</span>
            </span>
          </div>
        </div>

        {/* Per-Node Dynamic Configuration & Live Metrics Inspector */}
        {selectedNode && (() => {
          const dsNode = nodes.find((n) => (n.data as FlowNodeData)?.spec?.type === 'dataset_loader');
          const activeDatasetPath = dsNode ? String((dsNode.data as FlowNodeData)?.params?.source_uri || '') : '';
          return (
            <NodeInspector
              modal={settings.inspectorMode === 'modal'}
              workflowNotice={workflowIssues || workflowBanner}
              nodeId={selectedNode.id}
              nodeData={selectedNode.data as FlowNodeData}
              metric={perNodeMetrics[selectedNode.id]}
              validation={modalInspector && nodeValidations[selectedNode.id]?.fromGraph ? undefined : nodeValidations[selectedNode.id]}
              history={perNodeHistory[selectedNode.id] || []}
              onHistoryDeleted={(runId) => {
                setTabRuns(previous => {
                  const current = previous[activeTabId];
                  if (!current || (runId && runId !== current.runId)) return previous;
                  const perNodeHistory = { ...current.perNodeHistory };
                  const perNodeMetrics = { ...current.perNodeMetrics };
                  delete perNodeHistory[selectedNode.id];
                  if (!current.isRunning) delete perNodeMetrics[selectedNode.id];
                  return { ...previous, [activeTabId]: { ...current, perNodeHistory, perNodeMetrics } };
                });
              }}
              tabId={activeTabId}
              historyKey={`${isRunning}-${Math.floor(metrics.length / 25)}`}
              onParamChange={handleParamChange}
              onUpdateNodeMeta={handleUpdateNodeMeta}
              onValidateNode={handleValidateNode}
              onRunUpToNode={(nid) => handleStart(nid)}
              onClose={() => setSelectedNodeId(null)}
              activeDatasetPath={activeDatasetPath}
              hasSamplerModel={edges.some((edge) => edge.target === selectedNode.id && edge.targetHandle === 'model')}
              samplerNeedsVae={(() => {
                if (edges.some((edge) => edge.target === selectedNode.id && edge.targetHandle === 'vae_weights')) return false;
                const wire = edges.find((edge) => edge.target === selectedNode.id && edge.targetHandle === 'model');
                const source = nodes.find((node) => node.id === wire?.source)?.data as FlowNodeData | undefined;
                return source?.spec?.type === 'dit_model' && source.params.model_source === 'local_safetensors_or_folder'
                  && /\.safetensors$/i.test(String(source.params.local_model_path || '').trim());
              })()}
              hasTrainer={nodes.some((node) => (node.data as FlowNodeData)?.spec?.type === 'trainer_engine'
                && !(node.data as FlowNodeData).bypassed)}
              datasetCalibration={(() => {
                if ((selectedNode.data as FlowNodeData).spec?.type !== 'dataset_loader') return undefined;
                const calibrator = nodes.find((node) =>
                  (node.data as FlowNodeData).spec?.type === 'platos_key' &&
                  edges.some((edge) => edge.source === selectedNode.id && edge.target === node.id && edge.targetHandle === 'text'));
                if (!calibrator) return undefined;
                const params = (calibrator.data as FlowNodeData).params;
                return ['pk_lora_vision', 'vision_adapter'].includes(String(params.export_variant)) ? {
                  vision: {
                    folder: String(params.vision_dataset_path || ''),
                    onChange: (path: string) => handleParamChange(calibrator.id, 'vision_dataset_path', path),
                  },
                } : {};
              })()}
              streamAdditions={(selectedNode.data as FlowNodeData).spec?.type === 'dataset_loader' ? streamAdditions(selectedNode.id, nodes, edges) : undefined}
              onSelectNode={setSelectedNodeId}
              graphFamily={(() => {
                const dit = nodes.find((n) => (n.data as FlowNodeData).spec?.type === 'dit_model');
                const data = dit?.data as FlowNodeData | undefined;
                const arch = data?.spec.params.find((p) => p.name === 'architecture');
                return arch?.option_groups?.[String(data?.params.architecture)];
              })()}
              onOpenFileManager={openFileManagerAt}
            />
          );
        })()}
      </div>

      <TelemetryDock
        fill={phoneTelemetry}
        stacked={isPhone}
        isAlignmentWorkflow={nodes.some((node) => (node.data as FlowNodeData).spec?.type === 'platos_key')}
        open={isPhone ? phoneTelemetry : dockOpen}
        onToggle={() => (isPhone ? setPhoneView('telemetry') : setDockOpen((v) => !v))}
        isRunning={isRunning}
        backendEngine={backendEngine}
        activeRunId={activeRunId}
        phaseProgress={phaseProgress}
        metrics={metrics}
        samples={samples}
        logs={localizedLogs}
        onNotice={appendLog}
        perNodeMetrics={perNodeMetrics}
        selectedNodeId={selectedNodeId}
        nodeLabels={Object.fromEntries(
          nodes.map((n) => {
            const d = n.data as FlowNodeData;
            return [n.id, d?.customTitle?.trim() || d?.spec?.title || n.id];
          })
        )}
      />

      <TemplateGallery
        open={galleryOpen}
        templates={templates}
        activeTemplateId={activeTemplate?.id || ''}
        onSelect={(tpl) => loadTemplate(tpl, specsByType)}
        onSelectSaved={(wf, inNewTab) => {
          const tabObj: WorkspaceTab = {
            id: inNewTab ? `tab_${Date.now().toString(36)}` : activeTabId,
            name: wf.name,
            modality: (wf.modality as WorkspaceTab['modality']) || 'image',
            templateId: `saved:${wf.id}`,
            nodes: (wf.nodes as SerializedNode[]) || [],
            edges: (wf.edges as SerializedEdge[]) || [],
          };
          if (inNewTab) {
            const curSer = serializeGraph(nodes, edges);
            const nextTabs = [
              ...tabs.map((t) => (t.id === activeTabId ? { ...t, nodes: curSer.nodes, edges: curSer.edges } : t)),
              tabObj,
            ];
            setTabs(nextTabs);
            setActiveTabId(tabObj.id);
            persistWorkspacesNow(nextTabs, tabObj.id);
          } else {
            const nextTabs = tabs.map((t) => (t.id === activeTabId ? tabObj : t));
            setTabs(nextTabs);
            persistWorkspacesNow(nextTabs, activeTabId);
          }
          hydrateTabGraph(tabObj, specsByType);
          setBanner({ kind: 'ok', text: t('execution.load', {name: wf.name}) });
        }}
        onClose={() => setGalleryOpen(false)}
      />

      <IntegrationsModal
        initialTab={integrationsTab}
        open={integrationsOpen}
        onClose={() => setIntegrationsOpen(false)}
      />

      <ArchitectVisualizerModal
        open={architectModalOpen}
        onClose={() => setArchitectModalOpen(false)}
        architectures={liveArchitectures}
        focusedId={focusedArchitecture?.node_id}
        focusedPart={selectedNodeId ? focusedArchitecture?.parts?.[selectedNodeId] : undefined}
        issues={liveArchitectureIssues}
        onExpandToCanvas={(arch, warmStartPath) => {
          const bp = arch.blueprint;
          const uid = Date.now().toString(36);
          const mkSpec = (type: string) => specsByType[type];
          const newNodes: Node<FlowNodeData>[] = [];
          const newEdges: Edge[] = [];
          const baseX = 120;
          const baseY = 480;
          const dx = 310;
          const freezePretrained = Boolean(warmStartPath);

          const pushNode = (id: string, type: string, x: number, y: number, paramsOverride: Record<string, unknown>) => {
            const spec = mkSpec(type);
            if (!spec) return false;
            const defaults: Record<string, unknown> = {};
            for (const p of spec.params) defaults[p.name] = p.default;
            newNodes.push({
              id,
              type: 'latentNode',
              position: { x, y },
              data: { spec, params: { ...defaults, ...paramsOverride } },
            });
            return true;
          };

          const stemId = `surg_stem_${uid}`;
          pushNode(stemId, 'arch_input_stem', baseX, baseY, {
            name: `${bp.name}_Custom`,
            modality: bp.modality,
            stem_type: bp.stem.stem_type,
            in_channels: bp.stem.in_channels,
            guide_channels: bp.stem.guide_channels ?? 0,
            hidden_size: bp.stem.hidden_size,
            cond_dim: bp.stem.cond_dim,
            pos_encoding: bp.stem.pos_encoding,
            frozen: freezePretrained,
          });

          let prevId = stemId;
          let col = 1;
          for (let i = 0; i < bp.stacks.length; i++) {
            const st = bp.stacks[i];
            const stId = `surg_stack_${i}_${uid}`;
            if (
              pushNode(stId, 'arch_block_stack', baseX + col * dx, baseY, {
                stack_name: st.name,
                block_type: st.block_type,
                num_layers: st.num_layers,
                hidden_size: st.hidden_size,
                num_heads: st.num_heads,
                num_kv_heads: st.num_kv_heads,
                attention_type: st.attention_type,
                ffn_type: st.ffn_type,
                num_experts: st.num_experts,
                top_k: st.top_k,
                shared_expert: st.shared_expert,
                norm_type: st.norm_type,
                qk_norm: st.qk_norm,
                modulation: st.modulation,
                frozen: freezePretrained,
                zero_init_residual: false,
              })
            ) {
              newEdges.push({
                id: `e_${prevId}_${stId}`,
                source: prevId,
                sourceHandle: 'arch',
                target: stId,
                targetHandle: 'arch',
              });
              prevId = stId;
              col++;
            }
          }

          const headId = `surg_head_${uid}`;
          if (
            pushNode(headId, 'arch_output_head', baseX + col * dx, baseY, {
              head_type: bp.head.head_type,
              out_channels: bp.head.out_channels,
              objective: bp.head.objective,
              frozen: freezePretrained,
            })
          ) {
            newEdges.push({
              id: `e_${prevId}_${headId}`,
              source: prevId,
              sourceHandle: 'arch',
              target: headId,
              targetHandle: 'arch',
            });
            prevId = headId;
            col++;
          }

          const compId = `surg_compile_${uid}`;
          if (
            pushNode(compId, 'arch_compile', baseX + col * dx, baseY, {
              warm_start_path: warmStartPath || '',
            })
          ) {
            newEdges.push({
              id: `e_${prevId}_${compId}`,
              source: prevId,
              sourceHandle: 'arch',
              target: compId,
              targetHandle: 'arch',
            });
            col++;
          }

          // Auto-wire a ready-to-train Data + Train + Sample pipeline so the user just picks a dataset folder & clicks Train!
          const hasDataset = nodes.some((n) => (n.data as FlowNodeData | undefined)?.spec?.type === 'dataset_loader');
          const hasTrainer = nodes.some((n) => (n.data as FlowNodeData | undefined)?.spec?.type === 'arch_train_scratch');
          if (!hasTrainer) {
            const trainId = `surg_train_${uid}`;
            const sampId = `surg_samp_${uid}`;
            const isVisual = bp.modality === 'image_dit' || bp.modality === 'video_dit' || bp.modality === 'unet' || bp.modality === 'vae';
            if (
              pushNode(trainId, 'arch_train_scratch', baseX + col * dx, baseY, {
                steps: 5000,
                batch_size: 2,
                optimizer_type: 'Muon',
                sample_every: 500,
                save_every: 2500,
                output_dir: `./workspace/models/${bp.name}_custom`,
              })
            ) {
              newEdges.push({
                id: `e_${compId}_${trainId}`,
                source: compId,
                sourceHandle: 'model',
                target: trainId,
                targetHandle: 'model',
              });
              if (!hasDataset) {
                const dsId = `surg_ds_${uid}`;
                pushNode(dsId, 'dataset_loader', baseX, baseY - 260, {});
                if (isVisual) {
                  const encId = `surg_vae_enc_${uid}`;
                  if (pushNode(encId, 'vae_encoder', baseX + dx, baseY - 260, {})) {
                    newEdges.push(
                      { id: `e_${dsId}_${encId}_m`, source: dsId, sourceHandle: 'media', target: encId, targetHandle: 'media' },
                      { id: `e_${dsId}_${encId}_g`, source: dsId, sourceHandle: 'guide', target: encId, targetHandle: 'guide' },
                      { id: `e_${encId}_${trainId}_l`, source: encId, sourceHandle: 'latent', target: trainId, targetHandle: 'latent' },
                    );
                  }
                } else {
                  newEdges.push({ id: `e_${dsId}_${trainId}_d`, source: dsId, sourceHandle: 'media', target: trainId, targetHandle: 'dataset' });
                }
              }
              if (pushNode(sampId, 'arch_sample', baseX + (col + 1) * dx, baseY, {})) {
                newEdges.push({
                  id: `e_${trainId}_${sampId}`,
                  source: trainId,
                  sourceHandle: 'model',
                  target: sampId,
                  targetHandle: 'model',
                });
                if (isVisual) {
                  const decId = `surg_vae_dec_${uid}`;
                  if (pushNode(decId, 'vae_decoder', baseX + (col + 2) * dx, baseY, {})) {
                    newEdges.push({
                      id: `e_${sampId}_${decId}`,
                      source: sampId,
                      sourceHandle: 'latent',
                      target: decId,
                      targetHandle: 'latent',
                    });
                  }
                }
              }
            }
          }

          setNodes((prev) => [...prev, ...newNodes]);
          setEdges((prev) => [...prev, ...newEdges]);
          setBanner({
            kind: 'ok',
            text: `Expanded ${bp.name} into ${newNodes.length} ready-to-train Model Surgery nodes${freezePretrained ? ' (pretrained layers frozen)' : ''}!`,
          });
        }}
      />

      {!isPhone && <Assistant tabId={activeTabId} tabName={assistantTabName} />}

      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        settings={settings}
        onUpdate={(patch) => {
          updateSettings(patch);
          if (patch.defaultNodeState) {
            const nextCollapsed =
              patch.defaultNodeState === 'collapsed' ||
              (patch.defaultNodeState === 'auto' && nodes.length > 8);
            setAllCollapsed(nextCollapsed);
            setNodes((nds) =>
              nds.map((n) => ({
                ...n,
                data: { ...n.data, collapsed: nextCollapsed },
              })),
            );
            requestAnimationFrame(() => {
              updateNodeInternals(nodes.map((n) => n.id));
            });
          }
        }}
        onReset={resetSettings}
      />

      <WorkflowSummaryFlyout
        open={summaryOpen}
        onClose={() => setSummaryOpen(false)}
        workflowName={activeTabName}
        modality={activeTabModality}
        nodes={nodes}
        onFocusNode={(nid) => {
          setSelectedNodeId(nid);
          setNodes((nds) => nds.map((n) => ({ ...n, selected: n.id === nid })));
          window.setTimeout(() => {
            fitView({ nodes: [{ id: nid }], duration: 350, padding: 0.45, maxZoom: 1.15 });
          }, 40);
        }}
      />

      <WorkspaceFileManager
        open={fileManagerOpen}
        onClose={() => setFileManagerOpen(false)}
        initialPath={fileManagerInitialPath}
      />

      {backboneSyncPrompt && (
        <div
          className="fixed inset-0 z-[70] flex items-center justify-center bg-slate-950/75 backdrop-blur-sm p-4"
          onClick={() => setBackboneSyncPrompt(null)}
        >
          <div
            className="w-full max-w-lg rounded-2xl bg-[#0e131f] border border-slate-700/80 shadow-2xl overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-5 py-4 border-b border-slate-800/80 bg-slate-900/60">
              <h3 className="text-sm font-semibold text-slate-100">
                {t('backbone_sync.title')}
              </h3>
              <p className="mt-1 text-xs text-slate-400">
                {t('backbone_sync.desc', { model: backboneSyncPrompt.architecture })}
              </p>
            </div>
            <div className="px-5 py-4 space-y-2.5 max-h-64 overflow-y-auto">
              {backboneSyncPrompt.updates.map((u) => (
                <div
                  key={u.nodeId}
                  className="rounded-xl bg-slate-900/70 border border-slate-800/80 px-3 py-2.5 text-xs"
                >
                  <div className="font-medium text-slate-200">{u.nodeTitle}</div>
                  <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="text-slate-400 line-through truncate max-w-[200px]" title={u.fromValue}>
                      {u.fromValue || '—'}
                    </span>
                    <span className="text-indigo-400">→</span>
                    <span className="text-emerald-300 font-medium truncate max-w-[240px]" title={u.toValue}>
                      {u.toValue}
                    </span>
                  </div>
                </div>
              ))}
            </div>
            <div className="px-5 py-3.5 border-t border-slate-800/80 bg-slate-950/50 flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setBackboneSyncPrompt(null)}
                className="px-3.5 py-1.5 rounded-lg text-xs font-medium text-slate-300 bg-slate-800/80 hover:bg-slate-700/80 border border-slate-700/70 transition-colors"
              >
                {t('backbone_sync.keep')}
              </button>
              <button
                type="button"
                onClick={handleConfirmBackboneSync}
                className="px-3.5 py-1.5 rounded-lg text-xs font-semibold text-white bg-indigo-600 hover:bg-indigo-500 transition-colors shadow-lg shadow-indigo-500/20"
              >
                {t('backbone_sync.apply')}
              </button>
            </div>
          </div>
        </div>
      )}

      <SavedWorkflowsModal
        open={savedWorkflowsOpen}
        onClose={() => setSavedWorkflowsOpen(false)}
        activeWorkflowName={activeTabName}
        activeModality={activeTabModality}
        getCurrentSerializedGraph={() => serializeGraph(nodes, edges)}
        onSavedRenamed={(newName) => {
          setTabs((prev) => prev.map((t) => (t.id === activeTabId ? { ...t, name: newName } : t)));
        }}
        onLoadWorkflow={(wf: SavedWorkflowItem, inNewTab: boolean) => {
          const tabObj: WorkspaceTab = {
            id: inNewTab ? `tab_${Date.now().toString(36)}` : activeTabId,
            name: wf.name,
            modality: (wf.modality as WorkspaceTab['modality']) || 'image',
            templateId: `saved:${wf.id}`,
            nodes: (wf.nodes as SerializedNode[]) || [],
            edges: (wf.edges as SerializedEdge[]) || [],
          };
          if (inNewTab) {
            const curSer = serializeGraph(nodes, edges);
            setTabs((prev) => [
              ...prev.map((t) => (t.id === activeTabId ? { ...t, nodes: curSer.nodes, edges: curSer.edges } : t)),
              tabObj,
            ]);
            setActiveTabId(tabObj.id);
          } else {
            setTabs((prev) => prev.map((t) => (t.id === activeTabId ? tabObj : t)));
          }
          hydrateTabGraph(tabObj, specsByType);
          setBanner({ kind: 'ok', text: t('execution.load', {name: wf.name}) });
        }}
      />

      {/* Right-Click Context Menu (Canvas or Node) */}
      {vramGuard && (
        <VramGuardDialog
          heldMb={vramGuard.heldMb}
          onCancel={() => setVramGuard(null)}
          onProceed={() => {
            const proceed = vramGuard.proceed;
            setVramGuard(null);
            proceed();
          }}
        />
      )}
      {contextMenu && (
        <div
          className="fixed z-50 w-68 rounded-2xl bg-[#0e131f]/98 border border-slate-700/80 shadow-2xl backdrop-blur-xl overflow-hidden"
          style={{
            left: Math.min(contextMenu.screenX, window.innerWidth - 290),
            top: Math.min(contextMenu.screenY, window.innerHeight - 380),
          }}
        >
          {contextMenu.kind === 'pane' ? (() => {
            const q = ctxSearch.trim().toLowerCase();
            const filteredSpecs = q
              ? specs.filter(
                  (s) =>
                    s.title.toLowerCase().includes(q) ||
                    tNodeTitle(s.type, s.title).toLowerCase().includes(q) ||
                    s.category.toLowerCase().includes(q) ||
                    tCategory(s.category).toLowerCase().includes(q)
                )
              : specs;

            return (
              <>
                <div className="p-2 border-b border-slate-800/80 bg-slate-950/70">
                  <input
                    autoFocus
                    type="text"
                    value={ctxSearch}
                    onChange={(e) => setCtxSearch(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Escape') {
                        setContextMenu(null);
                      } else if (e.key === 'Enter' && filteredSpecs.length > 0) {
                        addNodeAt(filteredSpecs[0], contextMenu.flowPos);
                        setContextMenu(null);
                      }
                    }}
                    placeholder={t('ctx.add_node_search')}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-700/80 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-indigo-400"
                  />
                </div>

                {/* Canvas Actions */}
                <div className="p-1.5 border-b border-slate-800/80 space-y-0.5 text-xs">
                  <button
                    onClick={() => {
                      handleAutoLayout();
                      setContextMenu(null);
                    }}
                    className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-indigo-300 font-medium cursor-pointer flex justify-between"
                  >
                    <span>{t('ctx.auto_layout')}</span>
                    <span className="text-[10px] text-slate-500">DAG</span>
                  </button>
                  <button
                    onClick={() => {
                      fitView({ padding: 0.14, duration: 300 });
                      setContextMenu(null);
                    }}
                    className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-slate-200 cursor-pointer"
                  >
                    {t('ctx.fit_view')}
                  </button>
                  <button
                    onClick={() => {
                      const noteNode: Node = {
                        id: `note_${Date.now().toString(36)}`,
                        type: 'noteNode',
                        position: contextMenu.flowPos,
                        data: {
                          title: 'Workflow Note',
                          content: '## Notes\n- Double-click to edit **Markdown**',
                          color: '#f59e0b',
                          collapsed: false,
                          onUpdateNote: handleUpdateNote,
                        } satisfies NoteNodeData,
                      };
                      setNodes((nds) => [...nds, noteNode]);
                      setContextMenu(null);
                    }}
                    className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-amber-300 cursor-pointer"
                  >
                    {t('ctx.add_note')}
                  </button>
                  <button
                    onClick={() => {
                      handleToggleCollapseAll();
                      setContextMenu(null);
                    }}
                    className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-slate-200 cursor-pointer"
                  >
                    {allCollapsed ? t('ctx.expand_all') : t('ctx.minimize_all')}
                  </button>
                  <button
                    onClick={() => {
                      setShowMiniMap((v) => !v);
                      setContextMenu(null);
                    }}
                    className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-slate-200 cursor-pointer"
                  >
                    {showMiniMap ? t('ctx.hide_minimap') : t('ctx.show_minimap')}
                  </button>
                  <button
                    onClick={() => {
                      handleValidate();
                      setContextMenu(null);
                    }}
                    className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-sky-300 cursor-pointer"
                  >
                    {t('ctx.validate_workflow')}
                  </button>
                </div>

                {/* Add Node List */}
                <div className="max-h-48 overflow-y-auto p-1.5 space-y-0.5">
                  <div className="px-2 py-0.5 text-[10px] uppercase tracking-wider text-slate-500 font-semibold">
                    {t('ctx.insert_module')}
                  </div>
                  {filteredSpecs.map((spec) => (
                    <button
                      key={spec.type}
                      onClick={() => {
                        addNodeAt(spec, contextMenu.flowPos);
                        setContextMenu(null);
                      }}
                      className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg hover:bg-slate-800/90 text-left cursor-pointer"
                    >
                      <NodeArtwork type={spec.type} accent={spec.accent} size={22} />
                      <span className="text-xs text-slate-200 truncate flex-1">{tNodeTitle(spec.type, spec.title)}</span>
                      <span className="text-[9px] text-slate-500">{tCategory(spec.category)}</span>
                    </button>
                  ))}
                </div>
              </>
            );
          })() : contextMenu.kind === 'edge' ? (() => {
            const edge = edges.find((e) => e.id === contextMenu.edgeId);
            const srcNode = edge ? nodes.find((n) => n.id === edge.source) : undefined;
            const srcSpec = (srcNode?.data as FlowNodeData | undefined)?.spec;
            const srcPort = srcSpec?.outputs.find((p) => p.id === edge?.sourceHandle);
            const wireType = srcPort?.port_type || 'ANY';

            // Find all specs that can sit inline on this wire (compatible input AND output)
            const inlineCandidates = specs
              .map((spec) => {
                const inP = spec.inputs.find((p) => p.port_type === wireType || p.port_type === 'ANY');
                const outP = spec.outputs.find((p) => p.port_type === wireType || p.port_type === 'ANY');
                return inP && outP ? { spec, inP, outP } : null;
              })
              .filter((x): x is { spec: NodeSpec; inP: NodeSpec['inputs'][number]; outP: NodeSpec['outputs'][number] } => x !== null);

            return (
              <div className="p-1.5 space-y-0.5 text-xs">
                <div className="px-2.5 py-1 text-[10px] font-mono text-slate-400 border-b border-slate-800 mb-1 flex items-center justify-between">
                  <span>{t('ctx.wire')} · {wireType}</span>
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: srcPort?.color || '#818cf8' }} />
                </div>

                {inlineCandidates.length > 0 && (
                  <div className="pb-1 mb-1 border-b border-slate-800/80 space-y-0.5">
                    <div className="px-2 py-0.5 text-[10px] uppercase tracking-wider text-slate-500 font-semibold">
                      {t('ctx.insert_inline')}
                    </div>
                    {inlineCandidates.map(({ spec, inP, outP }) => (
                      <button
                        key={spec.type}
                        onClick={() => {
                          if (edge) {
                            handleInsertNodeOnEdge(edge.id, spec, inP.id, outP.id, contextMenu.flowPos);
                          }
                          setContextMenu(null);
                        }}
                        className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg hover:bg-slate-800/90 text-left cursor-pointer"
                      >
                        <NodeArtwork type={spec.type} accent={spec.accent} size={20} />
                        <span className="text-xs text-slate-200 truncate">{tNodeTitle(spec.type, spec.title)}</span>
                      </button>
                    ))}
                  </div>
                )}

                {edge && (
                  <>
                    <button
                      onClick={() => {
                        focusNode(edge.source);
                        setContextMenu(null);
                      }}
                      className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-slate-300 cursor-pointer"
                    >
                      {t('ctx.focus_source')} ({edge.source})
                    </button>
                    <button
                      onClick={() => {
                        focusNode(edge.target);
                        setContextMenu(null);
                      }}
                      className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-slate-300 cursor-pointer"
                    >
                      {t('ctx.focus_target')} ({edge.target})
                    </button>
                    <button
                      onClick={() => {
                        handleDeleteEdge(edge.id);
                        setContextMenu(null);
                      }}
                      className="w-full px-2.5 py-1.5 rounded-lg hover:bg-rose-500/20 text-left text-rose-400 font-medium cursor-pointer"
                    >
                      {t('ctx.delete_wire')}
                    </button>
                  </>
                )}
              </div>
            );
          })() : (
            /* Node-Specific Context Menu */
            <div className="p-1.5 space-y-0.5 text-xs">
              <div className="px-2.5 py-1 text-[10px] font-mono text-slate-500 border-b border-slate-800 mb-1 truncate">
                {contextMenu.nodeId}
              </div>
              <button
                onClick={() => {
                  if (contextMenu.nodeId) handleStart(contextMenu.nodeId);
                  setContextMenu(null);
                }}
                className="w-full px-2.5 py-1.5 rounded-lg hover:bg-emerald-500/20 text-left text-emerald-300 font-semibold cursor-pointer"
              >
                {t('ctx.run_up_to')}
              </button>
              <button
                onClick={() => {
                  if (contextMenu.nodeId) setSelectedNodeId(contextMenu.nodeId);
                  setContextMenu(null);
                }}
                className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-slate-200 cursor-pointer"
              >
                {t('ctx.configure')}
              </button>
              <button
                onClick={() => {
                  if (contextMenu.nodeId) handleDuplicateNode(contextMenu.nodeId, false);
                  setContextMenu(null);
                }}
                className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-slate-200 cursor-pointer flex justify-between"
              >
                <span>{t('ctx.duplicate')}</span>
                <span className="text-[10px] text-slate-500 font-mono">Ctrl+D</span>
              </button>
              <button
                onClick={() => {
                  if (contextMenu.nodeId) handleDuplicateNode(contextMenu.nodeId, true);
                  setContextMenu(null);
                }}
                className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-indigo-300 cursor-pointer flex justify-between"
              >
                <span>{t('ctx.duplicate_inputs')}</span>
                <span className="text-[10px] text-slate-500 font-mono">Ctrl+Shift+D</span>
              </button>
              <button
                onClick={() => {
                  if (contextMenu.nodeId) {
                    const target = nodes.find((n) => n.id === contextMenu.nodeId);
                    const cur = Boolean((target?.data as FlowNodeData)?.bypassed);
                    setNodes((prev) =>
                      prev.map((n) => (n.id === contextMenu.nodeId ? { ...n, data: { ...n.data, bypassed: !cur } } : n))
                    );
                  }
                  setContextMenu(null);
                }}
                className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-fuchsia-300 cursor-pointer flex justify-between"
              >
                <span>{t('ctx.toggle_bypass')}</span>
                <span className="text-[10px] text-slate-500 font-mono">Ctrl+B</span>
              </button>
              <button
                onClick={() => {
                  if (contextMenu.nodeId) {
                    const target = nodes.find((n) => n.id === contextMenu.nodeId);
                    const cur = Boolean((target?.data as FlowNodeData | NoteNodeData)?.collapsed);
                    handleUpdateNodeMeta(contextMenu.nodeId, { collapsed: !cur });
                  }
                  setContextMenu(null);
                }}
                className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-slate-200 cursor-pointer"
              >
                {t('ctx.toggle_collapse')}
              </button>
              <button
                onClick={() => {
                  if (contextMenu.nodeId) handleValidateNode(contextMenu.nodeId);
                  setContextMenu(null);
                }}
                className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-sky-300 cursor-pointer"
              >
                {t('ctx.validate_node')}
              </button>
              <button
                onClick={() => {
                  if (contextMenu.nodeId) handleDisconnectNode(contextMenu.nodeId);
                  setContextMenu(null);
                }}
                className="w-full px-2.5 py-1.5 rounded-lg hover:bg-slate-800/90 text-left text-amber-300 cursor-pointer"
              >
                {t('ctx.disconnect_all')}
              </button>
              <button
                onClick={() => {
                  if (contextMenu.nodeId) handleDeleteNode(contextMenu.nodeId);
                  setContextMenu(null);
                }}
                className="w-full px-2.5 py-1.5 rounded-lg hover:bg-rose-500/20 text-left text-rose-400 font-medium cursor-pointer"
              >
                {t('ctx.delete_node')}
              </button>
            </div>
          )}
        </div>
      )}

      {/* Quick Spawn & Auto-Connect Menu when dropping a wire on empty canvas */}
      {quickMenu && (() => {
        const q = quickSearch.trim().toLowerCase();
        const matches = specs
          .map((spec) => {
            const candidatePorts = quickMenu.originHandleType === 'source' ? spec.inputs : spec.outputs;
            const match = candidatePorts.find(
              (p) => p.port_type === quickMenu.portType || p.port_type === 'ANY' || quickMenu.portType === 'ANY'
            );
            return match ? { spec, match } : null;
          })
          .filter((x): x is { spec: NodeSpec; match: NodeSpec['inputs'][number] } => x !== null)
          .filter(
            ({ spec, match }) =>
              !q ||
              spec.title.toLowerCase().includes(q) ||
              tNodeTitle(spec.type, spec.title).toLowerCase().includes(q) ||
              spec.category.toLowerCase().includes(q) ||
              tCategory(spec.category).toLowerCase().includes(q) ||
              match.label.toLowerCase().includes(q) ||
              tPortLabel(match.label).toLowerCase().includes(q)
          );

        return (
          <div
            className="fixed z-50 w-72 rounded-2xl bg-[#0e131f]/98 border shadow-2xl backdrop-blur-xl overflow-hidden"
            style={{
              left: Math.min(quickMenu.screenX, window.innerWidth - 300),
              top: Math.min(quickMenu.screenY, window.innerHeight - 360),
              borderColor: `${quickMenu.color}66`,
              boxShadow: `0 12px 40px -8px rgba(0,0,0,0.8), 0 0 24px -6px ${quickMenu.color}44`,
            }}
          >
            <div className="px-3 py-2 border-b border-slate-800 flex items-center justify-between bg-slate-950/80">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-white">
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: quickMenu.color }} />
                <span>{t('ctx.matching_nodes').replace('{type}', quickMenu.portType)}</span>
              </div>
              <button
                onClick={() => setQuickMenu(null)}
                className="text-[10px] text-slate-400 hover:text-white cursor-pointer"
              >
                Esc
              </button>
            </div>
            <div className="p-2 border-b border-slate-800/70 bg-slate-950/50">
              <input
                autoFocus
                type="text"
                value={quickSearch}
                onChange={(e) => setQuickSearch(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') {
                    setQuickMenu(null);
                  } else if (e.key === 'Enter' && matches.length > 0) {
                    spawnAndConnectFromQuickMenu(matches[0].spec, matches[0].match.id);
                  }
                }}
                placeholder={t('ctx.search_matching')}
                className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-700/80 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-indigo-400"
              />
            </div>
            <div className="max-h-60 overflow-y-auto p-1.5 space-y-1">
              {matches.length === 0 ? (
                <div className="py-4 text-center text-[11px] text-slate-500">
                  {t('ctx.no_matching')}
                </div>
              ) : (
                matches.map(({ spec, match }) => (
                  <button
                    key={`${spec.type}-${match.id}`}
                    onClick={() => spawnAndConnectFromQuickMenu(spec, match.id)}
                    className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-xl hover:bg-slate-800/90 text-left transition-colors cursor-pointer"
                  >
                    <NodeArtwork type={spec.type} accent={spec.accent} size={28} />
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-semibold text-slate-100 truncate">{tNodeTitle(spec.type, spec.title)}</div>
                      <div className="text-[10px] text-slate-400 truncate">
                        {t('ctx.connects_to')} <span className="font-mono text-indigo-300">{tPortLabel(match.label)}</span>
                      </div>
                    </div>
                  </button>
                ))
              )}
            </div>
          </div>
        );
      })()}
    </div>
  );
}

export default function App() {
  return (
    <I18nProvider>
      <ReactFlowProvider>
        <StudioCanvas />
      </ReactFlowProvider>
    </I18nProvider>
  );
}
