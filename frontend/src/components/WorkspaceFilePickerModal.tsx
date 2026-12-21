import {
  ArrowUp,
  Check,
  ClipboardPaste,
  Copy,
  Download,
  Eye,
  File as FileIcon,
  Folder,
  FolderPlus,
  HardDrive,
  Loader2,
  Lock,
  RefreshCw,
  Scissors,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useI18n } from '../i18n';
import { PathJumpBar } from './PathJumpBar';
import { appendPage, browseUrl, thumbFallback, thumbUrl, useLoadMoreSentinel, type BrowsePaging } from '../lib/fsBrowse';

export type PickerMode = 'file' | 'folder' | 'any';

interface FsDir {
  name: string;
  rel_path: string;
  workspace_path: string;
  modified_at: number;
}

interface FsFile {
  name: string;
  rel_path: string;
  workspace_path: string;
  size_mb: number;
  modified_at: number;
}

interface FsBrowseResponse extends BrowsePaging {
  current_rel: string;
  workspace_path: string;
  parent_rel: string | null;
  shortcuts: Array<{ label: string; rel: string; location_id?: string; read_only?: boolean }>;
  dirs: FsDir[];
  files: FsFile[];
  /** set inside a model location: paths are absolute and nothing can be changed */
  read_only?: boolean;
  /** why an absolute path asked for could not be opened (the workspace is shown instead) */
  notice?: string;
  location_name?: string;
  location_id?: string;
}

interface WorkspaceFilePickerModalProps {
  open: boolean;
  title: string;
  mode: PickerMode;
  initialPath?: string;
  acceptExts?: string[];
  allowCachedWeights?: boolean;
  referenceSelection?: boolean;
  /** the chosen path is written to (an output): a read-only model location cannot be picked */
  forOutput?: boolean;
  onSelect: (workspacePath: string) => void;
  onClose: () => void;
}

function formatSize(mb: number): string {
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  if (mb >= 10) return `${mb.toFixed(1)} MB`;
  return `${mb.toFixed(2)} MB`;
}

export function WorkspaceFilePickerModal({
  open,
  title,
  mode,
  initialPath = '',
  acceptExts,
  allowCachedWeights = false,
  referenceSelection = false,
  forOutput = false,
  onSelect,
  onClose,
}: WorkspaceFilePickerModalProps) {
  const { t } = useI18n();
  const [data, setData] = useState<FsBrowseResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [cachedView, setCachedView] = useState(false);
  const [cachedWeights, setCachedWeights] = useState<Array<{ repo: string; name: string; path: string }> | null>(null);
  const [selectedFile, setSelectedFile] = useState<string | null>(null);
  const [showAllFiles, setShowAllFiles] = useState(false);
  const [creatingFolder, setCreatingFolder] = useState(false);
  const [newFolderName, setNewFolderName] = useState('');
  const [extractZip, setExtractZip] = useState(true);
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [confirmDeleteRel, setConfirmDeleteRel] = useState<string | null>(null);
  const [deletingRel, setDeletingRel] = useState<string | null>(null);
  const [checkedRels, setCheckedRels] = useState<Set<string>>(new Set());
  const [pendingMove, setPendingMove] = useState<string[]>([]);
  const [movingNow, setMovingNow] = useState(false);
  const [confirmBulkDelete, setConfirmBulkDelete] = useState(false);
  const [previewItem, setPreviewItem] = useState<{
    name: string;
    relPath: string;
    kind: 'image' | 'text';
    text?: string;
    readOnly?: boolean;
  } | null>(null);
  const [copiedPreview, setCopiedPreview] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const IMAGE_EXTS = /\.(png|jpe?g|webp|gif|bmp|svg)$/i;
  const TEXT_EXTS = /\.(txt|json|jsonl|md|ya?ml|toml|py|log|csv|sh|ini|cfg)$/i;
  const PROTECTED_DIRS = new Set(['models', 'datasets', 'runs', 'cache', 'platos_keys']);

  const toggleChecked = (relPath: string) => {
    setCheckedRels((prev) => {
      const next = new Set(prev);
      if (next.has(relPath)) next.delete(relPath);
      else next.add(relPath);
      return next;
    });
  };

  const handleMoveHere = async () => {
    if (!data || pendingMove.length === 0) return;
    setMovingNow(true);
    setErrorMsg(null);
    try {
      const r = await fetch('/api/fs/move', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sources: pendingMove, dest_dir: data.current_rel }),
      });
      if (!r.ok) {
        const err = await r.json().catch(() => ({}));
        throw new Error(err.detail || `Move failed (HTTP ${r.status})`);
      }
      const res = await r.json();
      setPendingMove([]);
      setCheckedRels(new Set());
      if (res.errors && res.errors.length > 0) {
        setErrorMsg(`Moved ${res.moved}; skipped: ${res.errors.join(', ')}`);
      } else {
        setUploadStatus(`Moved ${res.moved} item${res.moved === 1 ? '' : 's'} into ${data.workspace_path}`);
      }
      await browse(data.current_rel);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Move failed');
    } finally {
      setMovingNow(false);
    }
  };

  const handleBulkDelete = async () => {
    if (!data || checkedRels.size === 0) return;
    setErrorMsg(null);
    const targets = Array.from(checkedRels);
    let deletedCount = 0;
    for (const rel of targets) {
      try {
        const r = await fetch(`/api/fs/delete?path=${encodeURIComponent(rel)}`, { method: 'DELETE' });
        if (r.ok) deletedCount++;
      } catch {
        // continue deleting remaining items
      }
    }
    setConfirmBulkDelete(false);
    setCheckedRels(new Set());
    setUploadStatus(t('fm.msg_deleted_count').replace('{count}', String(deletedCount)));
    await browse(data.current_rel);
  };

  const handleDeleteEntry = async (relPath: string) => {
    setDeletingRel(relPath);
    setErrorMsg(null);
    try {
      const r = await fetch(`/api/fs/delete?path=${encodeURIComponent(relPath)}`, { method: 'DELETE' });
      if (!r.ok) {
        const err = await r.json().catch(() => ({}));
        throw new Error(err.detail || `Delete failed (HTTP ${r.status})`);
      }
      setConfirmDeleteRel(null);
      if (selectedFile && selectedFile.endsWith(`/${relPath}`)) setSelectedFile(null);
      if (data) await browse(data.current_rel);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : t('fp.delete_failed'));
    } finally {
      setDeletingRel(null);
    }
  };

  const handleOpenPreview = async (name: string, relPath: string) => {
    const readOnly = Boolean(data?.read_only);
    if (IMAGE_EXTS.test(name)) {
      setPreviewItem({ name, relPath, kind: 'image', readOnly });
      return;
    }
    if (TEXT_EXTS.test(name)) {
      try {
        const r = await fetch(`/api/fs/preview?path=${encodeURIComponent(relPath)}`);
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const res = await r.json();
        setPreviewItem({ name, relPath, kind: 'text', text: String(res.content || ''), readOnly });
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : t('fp.preview_failed'));
      }
    }
  };

  const browse = useCallback(async (relPath: string) => {
    setCachedView(false);
    setLoading(true);
    setErrorMsg(null);
    setSelectedFile(null);
    setCheckedRels(new Set());
    setConfirmBulkDelete(false);
    try {
      const res = await fetch(browseUrl(relPath));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = (await res.json()) as FsBrowseResponse;
      setData(json);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : t('fp.browse_failed'));
    } finally {
      setLoading(false);
    }
  }, []);

  // big folders come in pages: the next one loads when the end of the list scrolls into view
  const dataRef = useRef(data);
  dataRef.current = data;
  const loadingMoreRef = useRef(false);
  const loadMore = useCallback(async () => {
    const current = dataRef.current;
    if (!current || current.next_offset == null || loadingMoreRef.current) return;
    loadingMoreRef.current = true;
    try {
      const res = await fetch(browseUrl(current.current_rel, { offset: current.next_offset }));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = (await res.json()) as FsBrowseResponse;
      setData((prev) => (prev && prev.current_rel === json.current_rel ? appendPage(prev, json) : prev));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : t('fp.browse_failed'));
    } finally {
      loadingMoreRef.current = false;
    }
  }, []);
  const shownCount = (data?.dirs.length || 0) + (data?.files.length || 0);
  const totalCount = (data?.total_dirs ?? data?.dirs.length ?? 0) + (data?.total_files ?? data?.files.length ?? 0);
  const sentinelRef = useLoadMoreSentinel(() => void loadMore(), data?.next_offset != null && !loading, shownCount);

  useEffect(() => {
    if (open) {
      setUploadPct(null);
      setUploadStatus(null);
      setCreatingFolder(false);
      setNewFolderName('');
      void browse(initialPath);
    }
  }, [open, initialPath, browse]);

  if (!open) return null;

  const readOnly = Boolean(data?.read_only);
  // a folder elsewhere on the machine reads as such, not as a model location
  const onComputer = data?.location_id === 'computer';
  const roLabel = onComputer
    ? t('fs.read_only_computer')
    : `${t('fs.read_only')}${data?.location_name ? ` · ${data.location_name}` : ''}`;
  const roHint = onComputer ? t('fs.read_only_computer_hint') : t('fs.read_only_hint');
  const canPick = !(readOnly && forOutput);

  const openCachedWeights = async () => {
    setCachedView(true);
    setCachedWeights(null);
    setSelectedFile(null);
    setErrorMsg(null);
    try {
      const response = await fetch('/api/model-files/cached-weights');
      if (!response.ok) throw new Error(t('fp.browse_failed'));
      setCachedWeights(await response.json());
    } catch (error) {
      setCachedWeights([]);
      setErrorMsg(error instanceof Error ? error.message : t('fp.browse_failed'));
    }
  };

  const handleCreateFolder = async () => {
    if (!newFolderName.trim() || !data) return;
    try {
      const res = await fetch('/api/fs/mkdir', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          parent_path: data.current_rel,
          folder_name: newFolderName.trim(),
        }),
      });
      if (!res.ok) throw new Error('Failed to create folder');
      const created = await res.json();
      setCreatingFolder(false);
      setNewFolderName('');
      await browse(created.rel_path || data.current_rel);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : t('fp.create_folder_failed'));
    }
  };

  const handleUploadFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0 || !data) return;
    // 16 MB chunks safely bypass RunPod / Cloudflare 100 MB proxy request limits
    const CHUNK_BYTES = 16 * 1024 * 1024;
    const files = Array.from(fileList);
    const grandTotalBytes = files.reduce((acc, f) => acc + f.size, 0) || 1;
    let uploadedBytesSoFar = 0;
    let totalSaved = 0;
    let totalExtracted = 0;
    let lastSavedPath: string | null = null;

    setErrorMsg(null);
    setUploadPct(1);

    try {
      for (let fIdx = 0; fIdx < files.length; fIdx++) {
        const file = files[fIdx];
        const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_BYTES));
        const uploadId = `${Date.now().toString(36)}_${fIdx}_${Math.random().toString(36).slice(2, 7)}`;

        for (let cIdx = 0; cIdx < totalChunks; cIdx++) {
          const start = cIdx * CHUNK_BYTES;
          const end = Math.min(file.size, start + CHUNK_BYTES);
          const blob = file.slice(start, end);

          const form = new FormData();
          form.append('upload_id', uploadId);
          form.append('target_dir', data.current_rel);
          form.append('filename', file.name);
          form.append('chunk_index', String(cIdx));
          form.append('total_chunks', String(totalChunks));
          form.append('extract_zip', String(extractZip));
          form.append('chunk', blob, file.name);

          const resp = await new Promise<Record<string, unknown>>((resolve, reject) => {
            const xhr = new XMLHttpRequest();
            xhr.open('POST', '/api/fs/upload-chunk');
            xhr.upload.onprogress = (ev) => {
              if (ev.lengthComputable) {
                const current = uploadedBytesSoFar + Math.min(ev.loaded, end - start);
                const pct = Math.min(99, Math.round((current / grandTotalBytes) * 100));
                const loadedMb = (current / (1024 * 1024)).toFixed(1);
                const totalMb = (grandTotalBytes / (1024 * 1024)).toFixed(1);
                setUploadPct(pct);
                setUploadStatus(
                  `${file.name} (${cIdx + 1}/${totalChunks}) · ${loadedMb} / ${totalMb} MB (${pct}%)`,
                );
              }
            };
            xhr.onload = () => {
              if (xhr.status >= 200 && xhr.status < 300) {
                try {
                  resolve(JSON.parse(xhr.responseText));
                } catch {
                  resolve({});
                }
              } else {
                reject(new Error(`Upload failed (HTTP ${xhr.status})`));
              }
            };
            xhr.onerror = () => reject(new Error('Network error during chunk upload'));
            xhr.send(form);
          });

          uploadedBytesSoFar += end - start;
          if (resp.status === 'uploaded') {
            const savedList = (resp.saved as Array<{ workspace_path: string }>) || [];
            totalSaved += savedList.length;
            totalExtracted += Number(resp.extracted_count || 0);
            if (savedList.length === 1) lastSavedPath = savedList[0].workspace_path;
          }
        }
      }

      setUploadPct(100);
      setUploadStatus(
        totalExtracted > 0
          ? `Uploaded & extracted ${totalExtracted} files into ${data.workspace_path}`
          : `Uploaded ${totalSaved} file${totalSaved === 1 ? '' : 's'} into ${data.workspace_path}`,
      );
      await browse(data.current_rel);
      if (mode === 'file' && files.length === 1 && lastSavedPath) {
        setSelectedFile(lastSavedPath);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : t('fp.upload_failed'));
      setUploadStatus(null);
    } finally {
      setUploadPct(null);
    }
  };

  return (
    <div
      className="fixed inset-0 z-[60] bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-2 sm:p-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={t('fp.title')}
    >
      <div
        className="w-full max-w-2xl max-h-[86vh] rounded-2xl bg-[#0d111a] border border-slate-700/80 shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-xl bg-cyan-500/15 border border-cyan-400/35 flex items-center justify-center shrink-0">
              <HardDrive className="w-4 h-4 text-cyan-300" />
            </div>
            <div className="min-w-0">
              <h3 className="text-sm font-bold text-slate-100 truncate">{title}</h3>
              <p className="text-[11px] text-slate-400 font-mono truncate">
                {data?.workspace_path || './workspace'}
              </p>
              {readOnly && !cachedView && (
                <p className="inline-flex items-center gap-1 text-[10.5px] text-cyan-300" title={roHint}>
                  <Lock className="w-3 h-3" />
                  <span>{roLabel}</span>
                </p>
              )}
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer shrink-0"
            aria-label={t('fp.close')}
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Shortcuts + Actions */}
        <div className="px-4 py-2.5 border-b border-slate-800/80 bg-slate-950/60 space-y-2 shrink-0">
          <div className="flex flex-wrap items-center gap-1.5">
            {(data?.shortcuts || []).map((sc) => {
              const active = !cachedView && data?.current_rel === sc.rel;
              return (
                <button
                  key={sc.location_id || sc.rel}
                  type="button"
                  onClick={() => void browse(sc.rel)}
                  title={sc.read_only ? `${sc.rel} · ${t('fs.read_only')}` : undefined}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-medium border cursor-pointer transition-colors ${
                    active
                      ? 'bg-indigo-600/25 border-indigo-400/55 text-indigo-100'
                      : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {sc.read_only && <Lock className="w-2.5 h-2.5 text-cyan-400" />}
                  {sc.label}
                </button>
              );
            })}
            {allowCachedWeights && (
              <button
                type="button"
                onClick={() => void openCachedWeights()}
                aria-pressed={cachedView}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border cursor-pointer ${cachedView
                  ? 'bg-indigo-600/25 border-indigo-400/55 text-indigo-100'
                  : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'}`}
              >
                {t('fp.cached_weights')}
              </button>
            )}
          </div>

          <div hidden={cachedView}>
          <div className="mb-2">
            <PathJumpBar current={data?.workspace_path || './workspace'} notice={data?.notice} onGo={(path) => void browse(path)} />
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              {data && data.parent_rel !== null && (
                <button
                  type="button"
                  onClick={() => void browse(data.parent_rel || '')}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-[11px] text-slate-300 cursor-pointer"
                >
                  <ArrowUp className="w-3 h-3" />
                  <span>{t('fs.up')}</span>
                </button>
              )}
              {!readOnly && (
              <button
                type="button"
                onClick={() => setCreatingFolder((v) => !v)}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-[11px] text-slate-300 cursor-pointer"
              >
                <FolderPlus className="w-3 h-3 text-amber-300" />
                <span>{t('fs.new_folder')}</span>
              </button>
              )}
              <button
                type="button"
                onClick={() => data && void browse(data.current_rel)}
                className="p-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-400 hover:text-white cursor-pointer"
                title={t('fp.refresh')}
              >
                <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin' : ''}`} />
              </button>
            </div>

            {readOnly ? (
              <span className="inline-flex items-center gap-1 text-[10.5px] text-cyan-300">
                <Lock className="w-3 h-3" />
                <span>{roHint}</span>
              </span>
            ) : (
            <div className="flex items-center gap-2">
              <label className="inline-flex items-center gap-1.5 text-[10.5px] text-slate-400 cursor-pointer">
                <input
                  type="checkbox"
                  checked={extractZip}
                  onChange={(e) => setExtractZip(e.target.checked)}
                  className="accent-indigo-500 cursor-pointer"
                />
                <span>{t('fs.auto_extract')}</span>
              </label>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={uploadPct !== null}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-cyan-600/25 hover:bg-cyan-600/40 border border-cyan-400/50 text-[11px] font-semibold text-cyan-100 cursor-pointer disabled:opacity-50"
              >
                <Upload className="w-3 h-3" />
                <span>{t('fs.upload_here')}</span>
              </button>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                className="hidden"
                onChange={(e) => {
                  handleUploadFiles(e.target.files);
                  e.target.value = '';
                }}
              />
            </div>
            )}
          </div>

          {creatingFolder && !readOnly && (
            <div className="flex items-center gap-1.5 pt-1">
              <input
                type="text"
                value={newFolderName}
                onChange={(e) => setNewFolderName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void handleCreateFolder();
                }}
                placeholder="new_folder_name"
                className="flex-1 px-2.5 py-1 rounded-lg bg-slate-900 border border-slate-700 text-xs font-mono text-slate-100 focus:outline-none focus:border-indigo-400"
              />
              <button
                type="button"
                onClick={() => void handleCreateFolder()}
                className="px-2.5 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white cursor-pointer"
              >
                {t('fs.create')}
              </button>
            </div>
          )}

          {uploadPct !== null && (
            <div className="space-y-1 pt-1">
              <div className="flex justify-between text-[10.5px] font-mono text-cyan-200">
                <span>{uploadStatus}</span>
                <span>{uploadPct}%</span>
              </div>
              <div className="h-1.5 rounded-full bg-slate-900 overflow-hidden">
                <div className="h-full bg-cyan-400 transition-all" style={{ width: `${uploadPct}%` }} />
              </div>
            </div>
          )}
          {uploadPct === null && uploadStatus && (
            <div className="text-[11px] text-emerald-300 font-mono">{uploadStatus}</div>
          )}
          {errorMsg && <div className="text-[11px] text-rose-300">{errorMsg}</div>}

          {/* Pending Move Clipboard Banner */}
          {pendingMove.length > 0 && !readOnly && (
            <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-xl bg-amber-500/15 border border-amber-400/45 text-[11px]">
              <span className="text-amber-100 font-medium">
                {t('fp.moving_banner').replace('{count}', String(pendingMove.length))}
              </span>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  disabled={movingNow}
                  onClick={() => void handleMoveHere()}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold cursor-pointer disabled:opacity-50"
                >
                  <ClipboardPaste className="w-3.5 h-3.5" />
                  <span>{movingNow ? t('fp.moving') : t('fp.move_here_count').replace('{count}', String(pendingMove.length))}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setPendingMove([])}
                  className="px-2 py-1 rounded-lg bg-slate-900 border border-slate-700 text-slate-300 hover:text-white cursor-pointer"
                >
                  {t('fm.cancel')}
                </button>
              </div>
            </div>
          )}

          {/* Multi-Select Action Bar */}
          {checkedRels.size > 0 && !readOnly && (
            <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 rounded-xl bg-indigo-500/15 border border-indigo-400/40 text-[11px]">
              <span className="text-indigo-200 font-mono">
                {t('fm.selected_count').replace('{count}', String(checkedRels.size))}
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setPendingMove(Array.from(checkedRels));
                    setCheckedRels(new Set());
                  }}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-amber-600/30 hover:bg-amber-600/45 border border-amber-400/50 text-amber-100 font-semibold cursor-pointer"
                >
                  <Scissors className="w-3 h-3" />
                  <span>{t('fm.move_btn').replace('{count}', String(checkedRels.size))}</span>
                </button>
                {confirmBulkDelete ? (
                  <>
                    <button
                      type="button"
                      onClick={() => void handleBulkDelete()}
                      className="px-2.5 py-1 rounded-lg bg-rose-600 hover:bg-rose-500 text-white font-semibold cursor-pointer"
                    >
                      {t('fm.confirm_delete_btn').replace('{count}', String(checkedRels.size))}
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmBulkDelete(false)}
                      className="px-2 py-1 rounded-lg bg-slate-800 text-slate-300 cursor-pointer"
                    >
                      {t('fm.no')}
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    onClick={() => setConfirmBulkDelete(true)}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-rose-600/25 hover:bg-rose-600/40 border border-rose-400/45 text-rose-200 font-semibold cursor-pointer"
                  >
                    <Trash2 className="w-3 h-3" />
                    <span>{t('fm.delete_btn').replace('{count}', String(checkedRels.size))}</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setCheckedRels(new Set())}
                  className="px-2 py-1 rounded-lg bg-slate-900 border border-slate-700 text-slate-400 hover:text-white cursor-pointer"
                >
                  {t('fm.clear')}
                </button>
              </div>
            </div>
          )}
          </div>
        </div>

        {/* Directory & File Listing */}
        <div
          className="flex-1 min-h-0 overflow-y-auto p-3 space-y-1"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            if (!cachedView && !readOnly) void handleUploadFiles(e.dataTransfer.files);
          }}
        >
          {cachedView ? (
            <div className="space-y-1">
              {errorMsg && <p className="text-xs text-rose-300">{errorMsg}</p>}
              {cachedWeights === null && <p className="p-3 text-xs text-slate-400">{t('fs.loading')}</p>}
              {cachedWeights?.length === 0 && !errorMsg && (
                <p className="p-3 text-xs text-slate-400">{t('fp.no_cached_weights')}</p>
              )}
              {cachedWeights?.map((weight) => (
                <button
                  key={weight.path}
                  title={weight.path}
                  type="button"
                  aria-pressed={selectedFile === weight.path}
                  onClick={() => setSelectedFile(weight.path)}
                  onDoubleClick={() => { onSelect(weight.path); onClose(); }}
                  className={`w-full rounded-lg border px-3 py-2 text-left text-xs cursor-pointer ${selectedFile === weight.path
                    ? 'border-indigo-400/70 bg-indigo-600/25 text-white'
                    : 'border-slate-800 bg-slate-950/60 text-slate-200 hover:bg-slate-900'}`}
                >
                  <span className="block break-all font-mono">{weight.name}</span>
                  <span className="block text-[10px] text-slate-400">{weight.repo}</span>
                </button>
              ))}
            </div>
          ) : loading && !data ? (
            <div className="py-10 flex items-center justify-center gap-2 text-xs text-slate-400">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>{t('fs.loading')}</span>
            </div>
          ) : (
            <>
              {(data?.dirs || []).map((d) => {
                const canDelete = !readOnly && !PROTECTED_DIRS.has(d.rel_path);
                const confirming = confirmDeleteRel === d.rel_path;
                const isChecked = checkedRels.has(d.rel_path);
                return (
                  <div
                    key={d.rel_path}
                    className={`w-full px-3 py-2 rounded-xl border flex items-center justify-between gap-2 transition-colors ${
                      isChecked
                        ? 'bg-indigo-500/15 border-indigo-400/50'
                        : 'bg-slate-900/70 hover:bg-slate-800/90 border-slate-800/80'
                    }`}
                  >
                    {canDelete && !referenceSelection && (
                      <input
                        type="checkbox"
                        checked={isChecked}
                        onChange={() => toggleChecked(d.rel_path)}
                        className="accent-indigo-500 cursor-pointer shrink-0"
                        title={t('fp.select_folder_tip').replace('{name}', d.name)}
                      />
                    )}
                    <button
                      type="button"
                      onClick={() => void browse(d.rel_path)}
                      className="flex-1 flex items-center gap-2 min-w-0 text-left cursor-pointer"
                    >
                      <Folder className="w-4 h-4 text-amber-400 shrink-0" />
                      <span className="text-xs font-mono font-medium text-slate-100 truncate">{d.name}</span>
                    </button>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {confirming ? (
                        <>
                          <button
                            type="button"
                            disabled={deletingRel === d.rel_path}
                            onClick={() => void handleDeleteEntry(d.rel_path)}
                            className="px-2 py-0.5 rounded bg-rose-600 hover:bg-rose-500 text-[10px] font-semibold text-white cursor-pointer"
                          >
                            {deletingRel === d.rel_path ? '...' : t('fm.delete')}
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteRel(null)}
                            className="px-1.5 py-0.5 rounded bg-slate-800 text-[10px] text-slate-300 cursor-pointer"
                          >
                            {t('fm.no')}
                          </button>
                        </>
                      ) : (
                        <>
                          <span className="text-[10px] font-mono text-slate-500">{t('fs.folder')} →</span>
                          {canDelete && (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteRel(d.rel_path)}
                              className="p-1 rounded-lg text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 cursor-pointer"
                              title={t('fm.delete_folder')}
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </>
                      )}
                    </div>
                  </div>
                );
              })}

              {acceptExts && acceptExts.length > 0 && (
                <div className="flex items-center justify-between gap-2 px-3 py-1.5 rounded-xl bg-slate-900/80 border border-slate-800 text-[10.5px] font-mono text-slate-400 mb-1">
                  <span className="truncate">
                    {t('menu.allowed_types')} <strong className="text-cyan-300">{acceptExts.join(', ')}</strong>
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowAllFiles((v) => !v)}
                    className="text-indigo-300 hover:text-indigo-200 underline cursor-pointer shrink-0"
                  >
                    {showAllFiles ? t('fp.filter_expected') : t('fp.show_all')}
                  </button>
                </div>
              )}

              {(data?.files || [])
                .filter((f) => {
                  if (!acceptExts || acceptExts.length === 0 || showAllFiles) return true;
                  const low = f.name.toLowerCase();
                  return acceptExts.some((ext) => low.endsWith(ext.toLowerCase()));
                })
                .map((f) => {
                const isSel = selectedFile === f.workspace_path;
                const extAllowed =
                  !acceptExts ||
                  acceptExts.length === 0 ||
                  acceptExts.some((ext) => f.name.toLowerCase().endsWith(ext.toLowerCase()));
                const clickable = mode !== 'folder' && extAllowed && canPick;
                const isImg = IMAGE_EXTS.test(f.name);
                const isTxt = TEXT_EXTS.test(f.name);
                const confirming = confirmDeleteRel === f.rel_path;
                const isChecked = checkedRels.has(f.rel_path);
                return (
                  <div
                    key={f.rel_path}
                    className={`w-full px-3 py-1.5 rounded-xl border flex items-center justify-between gap-2 transition-colors ${
                      isChecked
                        ? 'bg-indigo-500/15 border-indigo-400/50 text-white'
                        : isSel
                          ? 'bg-indigo-600/25 border-indigo-400/70 text-white'
                          : clickable
                            ? 'bg-slate-950/60 hover:bg-slate-900 border-slate-800/70 text-slate-200'
                            : 'bg-slate-950/40 border-slate-900 text-slate-300'
                    }`}
                  >
                    {!referenceSelection && !readOnly && (
                      <input
                        type="checkbox"
                        checked={isChecked}
                        onChange={() => toggleChecked(f.rel_path)}
                        className="accent-indigo-500 cursor-pointer shrink-0"
                        title={t('fp.select_file_tip').replace('{name}', f.name)}
                      />
                    )}
                    <button
                      type="button"
                      onClick={() => {
                        if (clickable) setSelectedFile(f.workspace_path);
                        else if (isImg || isTxt) void handleOpenPreview(f.name, f.rel_path);
                      }}
                      onDoubleClick={() => {
                        if (clickable) {
                          onSelect(f.workspace_path);
                          onClose();
                        } else if (isImg || isTxt) {
                          void handleOpenPreview(f.name, f.rel_path);
                        }
                      }}
                      className="flex-1 flex items-center gap-2.5 min-w-0 text-left cursor-pointer"
                    >
                      {isImg ? (
                        <img
                          src={thumbUrl(f.workspace_path, 96)}
                            onError={(e) => thumbFallback(e.currentTarget, f.rel_path)}
                          alt={f.name}
                          loading="lazy"
                          className="w-8 h-8 rounded-md object-cover bg-slate-900 border border-slate-700/80 shrink-0"
                        />
                      ) : (
                        <FileIcon className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                      )}
                      <span className="text-xs font-mono truncate">{f.name}</span>
                    </button>

                    <div className="flex items-center gap-1.5 shrink-0">
                      <span className="text-[10.5px] font-mono text-slate-400 tabular-nums">
                        {formatSize(f.size_mb)}
                      </span>
                      {referenceSelection && clickable && (
                        <button
                          type="button"
                          className="shrink-0 rounded px-2 py-1 text-[10px] text-cyan-200 hover:bg-cyan-500/15 cursor-pointer"
                          onClick={() => { onSelect(f.workspace_path); onClose(); }}
                        >
                          {t('fs.select_file')}
                        </button>
                      )}
                      {(isImg || isTxt) && (
                        <button
                          type="button"
                          onClick={() => void handleOpenPreview(f.name, f.rel_path)}
                          className="p-1 rounded-lg text-slate-400 hover:text-cyan-300 hover:bg-cyan-500/10 cursor-pointer"
                          title={t('fp.preview_tip').replace('{name}', f.name)}
                        >
                          <Eye className="w-3.5 h-3.5" />
                        </button>
                      )}
                      {readOnly ? null : confirming ? (
                        <>
                          <button
                            type="button"
                            disabled={deletingRel === f.rel_path}
                            onClick={() => void handleDeleteEntry(f.rel_path)}
                            className="px-2 py-0.5 rounded bg-rose-600 hover:bg-rose-500 text-[10px] font-semibold text-white cursor-pointer"
                          >
                            {deletingRel === f.rel_path ? '...' : t('fm.delete')}
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteRel(null)}
                            className="px-1.5 py-0.5 rounded bg-slate-800 text-[10px] text-slate-300 cursor-pointer"
                          >
                            {t('fm.no')}
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteRel(f.rel_path)}
                          className="p-1 rounded-lg text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 cursor-pointer"
                          title={t('fm.delete')}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}

              {previewItem && (
                <div
                  className="fixed inset-0 z-[70] bg-black/80 backdrop-blur-sm flex items-center justify-center p-4"
                  onClick={() => setPreviewItem(null)}
                >
                  <div
                    className="w-full max-w-2xl max-h-[82vh] rounded-2xl bg-[#0d111a] border border-slate-700 shadow-2xl flex flex-col overflow-hidden"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <div className="px-4 py-2.5 border-b border-slate-800 flex items-center justify-between gap-2 shrink-0">
                      <span className="text-xs font-mono font-semibold text-slate-100 truncate">
                        {previewItem.name}
                      </span>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {previewItem.kind === 'text' && (
                          <button
                            type="button"
                            onClick={() => {
                              const content = previewItem.text || '';
                              navigator.clipboard?.writeText(content).catch(() => {});
                              setCopiedPreview(true);
                              setTimeout(() => setCopiedPreview(false), 1600);
                            }}
                            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border text-[11px] font-medium transition-colors cursor-pointer ${
                              copiedPreview
                                ? 'bg-emerald-500/20 border-emerald-400/50 text-emerald-200'
                                : 'bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-200'
                            }`}
                            title={t('fp.copy_text')}
                          >
                            {copiedPreview ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                            <span>{copiedPreview ? t('fm.copied') : t('fm.copy')}</span>
                          </button>
                        )}
                        {!previewItem.readOnly && (
                        <a
                          href={`/api/fs/download?path=${encodeURIComponent(previewItem.relPath)}`}
                          download={previewItem.name}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] font-medium text-slate-200 cursor-pointer"
                          title={t('fp.download_file')}
                        >
                          <Download className="w-3 h-3" />
                          <span>{t('fm.download')}</span>
                        </a>
                        )}
                        <button
                          type="button"
                          onClick={() => setPreviewItem(null)}
                          className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
                        >
                          <X className="w-4 h-4" />
                        </button>
                      </div>
                    </div>
                    <div className="p-4 overflow-auto flex items-center justify-center">
                      {previewItem.kind === 'image' ? (
                        <img
                          src={`/api/fs/preview?path=${encodeURIComponent(previewItem.relPath)}`}
                          alt={previewItem.name}
                          className="max-h-[68vh] w-auto object-contain rounded-xl border border-slate-800"
                        />
                      ) : (
                        <pre className="w-full p-3 rounded-xl bg-slate-950 border border-slate-800 text-xs font-mono text-slate-200 whitespace-pre-wrap break-words max-h-[65vh] overflow-auto">
                          {previewItem.text || t('fm.empty_file')}
                        </pre>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {data && totalCount > shownCount && (
                <div ref={sentinelRef} className="py-3 flex items-center justify-center gap-2 text-[10.5px] font-mono text-slate-500">
                  <Loader2 className="w-3 h-3 animate-spin" />
                  <span>{t('fs.showing', { shown: shownCount, total: totalCount })}</span>
                </div>
              )}

              {data && data.dirs.length === 0 && data.files.length === 0 && (
                <div className="py-10 text-center text-xs text-slate-500">
                  {readOnly ? (
                    t('fs.empty_location')
                  ) : (
                    <>{t('menu.empty_folder_drag_amp_drop_files_here_or_click')} <strong className="text-slate-300">{t('menu.upload_here')}</strong>.</>
                  )}
                </div>
              )}
            </>
          )}
        </div>

        {/* Footer Confirm Bar */}
        <div className="px-4 py-3 border-t border-slate-800 bg-slate-950/80 flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="min-w-0 max-w-[340px]">
            <div className="text-[11px] font-mono text-slate-400 truncate">
              {selectedFile || (cachedView ? t('fp.cached_weights') : data?.workspace_path || './workspace')}
            </div>
            {!canPick && !cachedView && <div className="text-[10.5px] text-amber-300">{t('fp.output_in_location')}</div>}
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={onClose}
              className="px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-300 cursor-pointer"
            >
              {t('common.cancel')}
            </button>
            {(mode === 'folder' || mode === 'any') && data && (
              <button
                type="button"
                disabled={!canPick && !cachedView}
                onClick={() => {
                  onSelect(data.workspace_path);
                  onClose();
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-amber-600/25 hover:bg-amber-600/40 border border-amber-400/50 text-xs font-semibold text-amber-100 cursor-pointer disabled:opacity-40"
              >
                <Check className="w-3.5 h-3.5" />
                <span>{t('fs.select_folder')}</span>
              </button>
            )}
            {mode !== 'folder' && (
              <button
                type="button"
                disabled={!selectedFile}
                onClick={() => {
                  if (selectedFile) {
                    onSelect(selectedFile);
                    onClose();
                  }
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white cursor-pointer disabled:opacity-40"
              >
                <Check className="w-3.5 h-3.5" />
                <span>{t('fs.select_file')}</span>
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
