import { Link2, PackageOpen,
  ArrowLeft,
  ArrowUp,
  Check,
  ChevronLeft,
  ChevronRight,
  ClipboardCopy,
  ClipboardPaste,
  Copy,
  Download,
  Edit3,
  File as FileIcon,
  FileCode2,
  FileImage,
  FilePlus2,
  FileText,
  Film,
  Folder,
  FolderPlus,
  HardDrive,
  LayoutGrid,
  List,
  Loader2,
  Lock,
  Music,
  Pencil,
  RefreshCw,
  Save,
  Scissors,
  Search,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { beginTransfer } from '../lib/transfers';
import { uploadFile } from '../lib/upload';
import { useI18n } from '../i18n';
import { MODEL_FILES, ModelFileView } from './ModelFileView';
import { ModelCacheModal } from './ModelCacheModal';
import { PathJumpBar } from './PathJumpBar';
import { appendPage, browseUrl, thumbFallback, thumbUrl, useLoadMoreSentinel, type BrowsePaging } from '../lib/fsBrowse';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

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

interface BrowseResponse extends BrowsePaging {
  current_rel: string;
  workspace_path: string;
  parent_rel: string | null;
  shortcuts: Array<{ label: string; rel: string; location_id?: string; read_only?: boolean }>;
  dirs: FsDir[];
  files: FsFile[];
  /** set inside a model location: every path is absolute and nothing can be changed */
  read_only?: boolean;
  location_name?: string;
  location_id?: string;
  location_root?: string;
  /** why an absolute path asked for could not be opened (the workspace is shown instead) */
  notice?: string;
}

interface WorkspaceFileManagerProps {
  open: boolean;
  onClose: () => void;
  initialPath?: string;
}

const IMAGE_EXTS = /\.(png|jpe?g|webp|gif|bmp|svg)$/i;
const VIDEO_EXTS = /\.(mp4|webm|mov)$/i;
const AUDIO_EXTS = /\.(wav|mp3|flac|ogg)$/i;
const TEXT_EXTS = /\.(txt|json|jsonl|md|ya?ml|toml|py|log|csv|sh|ini|cfg)$/i;
const PROTECTED_DIRS = new Set(['models', 'datasets', 'runs', 'cache', 'platos_keys']);

/** Workspace entries carry relative paths; entries of a read-only model location carry absolute ones. */
const isAbsolutePath = (path: string) => /^(?:\/|[A-Za-z]:[\\/]|\\\\)/.test(path);

function formatSize(sizeMb: number): string {
  if (sizeMb >= 1024) return `${(sizeMb / 1024).toFixed(2)} GB`;
  if (sizeMb >= 1) return `${sizeMb.toFixed(2)} MB`;
  return `${Math.max(1, Math.round(sizeMb * 1024))} KB`;
}

function formatDate(ts: number): string {
  if (!ts) return '';
  try {
    return new Date(ts * 1000).toLocaleString(undefined, {
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return '';
  }
}

function getFileKind(name: string): 'image' | 'video' | 'audio' | 'text' | 'binary' {
  if (IMAGE_EXTS.test(name)) return 'image';
  if (VIDEO_EXTS.test(name)) return 'video';
  if (AUDIO_EXTS.test(name)) return 'audio';
  if (TEXT_EXTS.test(name)) return 'text';
  return 'binary';
}

export function WorkspaceFileManager({ open, onClose, initialPath = '' }: WorkspaceFileManagerProps) {
  const { t } = useI18n();
  const [data, setData] = useState<BrowseResponse | null>(null);
  const [cacheOpen, setCacheOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [search, setSearch] = useState('');
  const [viewMode, setViewMode] = useState<'list' | 'grid'>('list');
  const [sortBy, setSortBy] = useState<'name' | 'size' | 'date'>('name');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc');
  const queryRef = useRef({ q: '', sort: 'name' as 'name' | 'size' | 'date', order: 'asc' as 'asc' | 'desc' });
  queryRef.current = { q: search.trim(), sort: sortBy, order: sortDir };
  const fetchedKeyRef = useRef('');

  // Selection & clipboard (move / copy)
  const [checkedRels, setCheckedRels] = useState<Set<string>>(new Set());
  const [clipboard, setClipboard] = useState<{ mode: 'move' | 'copy'; sources: string[] } | null>(null);
  const [busyAction, setBusyAction] = useState(false);
  const [confirmBulkDelete, setConfirmBulkDelete] = useState(false);
  const [confirmDeleteRel, setConfirmDeleteRel] = useState<string | null>(null);

  // Create folder / file / rename
  const [creatingFolder, setCreatingFolder] = useState(false);
  const [newFolderName, setNewFolderName] = useState('');
  const [creatingFile, setCreatingFile] = useState(false);
  const [newFileName, setNewFileName] = useState('notes.txt');
  const [renamingRel, setRenamingRel] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState('');

  // Upload
  const [extractZip, setExtractZip] = useState(false);
  const [extractingRel, setExtractingRel] = useState<string | null>(null);
  const [urlOpen, setUrlOpen] = useState(false);
  const [downloadUrl, setDownloadUrl] = useState('');
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [statusBanner, setStatusBanner] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Right-pane active inspector
  const [activeFile, setActiveFile] = useState<FsFile | null>(null);
  const [textContent, setTextContent] = useState<string>('');
  const [textDraft, setTextDraft] = useState<string>('');
  const [textTruncated, setTextTruncated] = useState(false);
  const [textLoading, setTextLoading] = useState(false);
  const [editingText, setEditingText] = useState(false);
  const [savingText, setSavingText] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  // Paired caption for selected image
  const [pairedCaptionRel, setPairedCaptionRel] = useState<string | null>(null);
  const [pairedCaptionText, setPairedCaptionText] = useState<string>('');
  const [editingCaption, setEditingCaption] = useState(false);

  const flashCopied = (key: string, value: string) => {
    navigator.clipboard?.writeText(value).catch(() => {});
    setCopiedKey(key);
    setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 1600);
  };

  const showBanner = (kind: 'ok' | 'err', text: string) => {
    setStatusBanner({ kind, text });
    setTimeout(() => setStatusBanner((prev) => (prev?.text === text ? null : prev)), 4000);
  };

  const browse = useCallback(async (relPath: string) => {
    setLoading(true);
    setCheckedRels(new Set());
    setConfirmBulkDelete(false);
    setConfirmDeleteRel(null);
    setRenamingRel(null);
    try {
      const query = queryRef.current;
      fetchedKeyRef.current = `${query.q}|${query.sort}|${query.order}`;
      const res = await fetch(browseUrl(relPath, query));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = (await res.json()) as BrowseResponse;
      setData(json);
    } catch (err) {
      showBanner('err', `Failed to load folder: ${String(err)}`);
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
      const res = await fetch(browseUrl(current.current_rel, { ...queryRef.current, offset: current.next_offset }));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = (await res.json()) as BrowseResponse;
      setData((prev) => (prev && prev.current_rel === json.current_rel ? appendPage(prev, json) : prev));
    } catch (err) {
      showBanner('err', `Failed to load folder: ${String(err)}`);
    } finally {
      loadingMoreRef.current = false;
    }
  }, []);

  // the search and the order are applied by the server (to the whole folder, not only the loaded part)
  useEffect(() => {
    const current = dataRef.current;
    if (!open || !current || fetchedKeyRef.current === `${search.trim()}|${sortBy}|${sortDir}`) return;
    const timer = setTimeout(() => void browse(current.current_rel), 250);
    return () => clearTimeout(timer);
  }, [open, search, sortBy, sortDir, browse]);

  useEffect(() => {
    if (open) {
      setActiveFile(null);
      setSearch('');
      void browse(initialPath);
    }
  }, [open, initialPath, browse]);

  // Filtered & sorted entries
  const filteredDirs = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = (data?.dirs || []).filter((d) => !q || d.name.toLowerCase().includes(q));
    return [...list].sort((a, b) => {
      const cmp =
        sortBy === 'date'
          ? a.modified_at - b.modified_at
          : a.name.toLowerCase().localeCompare(b.name.toLowerCase());
      return sortDir === 'asc' ? cmp : -cmp;
    });
  }, [data?.dirs, search, sortBy, sortDir]);

  const filteredFiles = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = (data?.files || []).filter((f) => !q || f.name.toLowerCase().includes(q));
    return [...list].sort((a, b) => {
      const cmp =
        sortBy === 'size'
          ? a.size_mb - b.size_mb
          : sortBy === 'date'
            ? a.modified_at - b.modified_at
            : a.name.toLowerCase().localeCompare(b.name.toLowerCase());
      return sortDir === 'asc' ? cmp : -cmp;
    });
  }, [data?.files, search, sortBy, sortDir]);

  const shownCount = (data?.dirs.length || 0) + (data?.files.length || 0);
  const totalCount = (data?.total_dirs ?? data?.dirs.length ?? 0) + (data?.total_files ?? data?.files.length ?? 0);
  const sentinelRef = useLoadMoreSentinel(() => void loadMore(), data?.next_offset != null && !loading, shownCount);

  const imageFilesInFolder = useMemo(
    () => filteredFiles.filter((f) => getFileKind(f.name) === 'image'),
    [filteredFiles]
  );

  // Load file preview / paired caption whenever activeFile changes
  useEffect(() => {
    if (!activeFile) {
      setTextContent('');
      setTextDraft('');
      setEditingText(false);
      setPairedCaptionRel(null);
      setPairedCaptionText('');
      setEditingCaption(false);
      return;
    }

    const kind = getFileKind(activeFile.name);
    setEditingText(false);
    setEditingCaption(false);
    setPairedCaptionRel(null);
    setPairedCaptionText('');

    if (kind === 'text') {
      setTextLoading(true);
      fetch(`/api/fs/preview?path=${encodeURIComponent(activeFile.rel_path)}`)
        .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
        .then((j) => {
          const content = String(j.content || '');
          setTextContent(content);
          setTextDraft(content);
          setTextTruncated(Boolean(j.truncated));
        })
        .catch(() => {
          setTextContent('');
          setTextDraft('');
        })
        .finally(() => setTextLoading(false));
    } else if (kind === 'image' && data?.files) {
      const stem = activeFile.name.replace(/\.[^.]+$/, '');
      const capFile = data.files.find((f) => f.name === `${stem}.txt`);
      if (capFile) {
        setPairedCaptionRel(capFile.rel_path);
        fetch(`/api/fs/preview?path=${encodeURIComponent(capFile.rel_path)}`)
          .then((r) => (r.ok ? r.json() : null))
          .then((j) => {
            if (j && typeof j.content === 'string') setPairedCaptionText(j.content);
          })
          .catch(() => {});
      }
    }
  }, [activeFile, data?.files]);

  // Keyboard shortcuts: Esc closes (unless editing/renaming), Left/Right switches images
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (renamingRel) {
          setRenamingRel(null);
        } else if (editingText) {
          setEditingText(false);
        } else {
          onClose();
        }
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's' && editingText && activeFile) {
        e.preventDefault();
        void handleSaveText(activeFile.rel_path, textDraft);
        return;
      }
      if (
        activeFile &&
        getFileKind(activeFile.name) === 'image' &&
        !editingCaption &&
        document.activeElement?.tagName !== 'INPUT' &&
        document.activeElement?.tagName !== 'TEXTAREA'
      ) {
        const idx = imageFilesInFolder.findIndex((f) => f.rel_path === activeFile.rel_path);
        if (idx >= 0) {
          if (e.key === 'ArrowLeft' && idx > 0) {
            e.preventDefault();
            setActiveFile(imageFilesInFolder[idx - 1]);
          } else if (e.key === 'ArrowRight' && idx < imageFilesInFolder.length - 1) {
            e.preventDefault();
            setActiveFile(imageFilesInFolder[idx + 1]);
          }
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, renamingRel, editingText, editingCaption, activeFile, textDraft, imageFilesInFolder, onClose]);

  const handleSaveText = async (relPath: string, content: string, isPairedCaption = false) => {
    setSavingText(true);
    try {
      const res = await fetch('/api/fs/write', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: relPath, content }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      if (isPairedCaption) {
        setPairedCaptionText(content);
        setEditingCaption(false);
      } else {
        setTextContent(content);
        setTextDraft(content);
        setEditingText(false);
      }
      showBanner('ok', t('fm.msg_saved').replace('{name}', relPath.split('/').pop() || ''));
      await browse(data?.current_rel || '');
    } catch (err) {
      showBanner('err', t('fm.msg_save_failed').replace('{err}', String(err)));
    } finally {
      setSavingText(false);
    }
  };

  const handleCreateFolder = async () => {
    const name = newFolderName.trim();
    if (!name || !data) return;
    try {
      const res = await fetch('/api/fs/mkdir', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ parent_path: data.current_rel, folder_name: name }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      setCreatingFolder(false);
      setNewFolderName('');
      showBanner('ok', t('fm.msg_created_folder').replace('{name}', name));
      await browse(data.current_rel);
    } catch (err) {
      showBanner('err', t('fm.msg_create_folder_failed').replace('{err}', String(err)));
    }
  };

  const handleCreateFile = async () => {
    const name = newFileName.trim();
    if (!name || !data) return;
    const rel = data.current_rel ? `${data.current_rel}/${name}` : name;
    try {
      const res = await fetch('/api/fs/write', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: rel, content: '' }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const created = await res.json();
      setCreatingFile(false);
      setNewFileName('notes.txt');
      showBanner('ok', t('fm.msg_created_file').replace('{name}', name));
      await browse(data.current_rel);
      setActiveFile({
        name,
        rel_path: created.rel_path,
        workspace_path: created.workspace_path,
        size_mb: 0,
        modified_at: Date.now() / 1000,
      });
      setEditingText(true);
    } catch (err) {
      showBanner('err', t('fm.msg_create_file_failed').replace('{err}', String(err)));
    }
  };

  const handleRename = async (relPath: string) => {
    const nextName = renameValue.trim();
    if (!nextName || !data) {
      setRenamingRel(null);
      return;
    }
    try {
      const res = await fetch('/api/fs/rename', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: relPath, new_name: nextName }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const j = await res.json();
      if (activeFile?.rel_path === relPath) {
        setActiveFile({ ...activeFile, name: j.name, rel_path: j.rel_path, workspace_path: j.workspace_path });
      }
      setRenamingRel(null);
      showBanner('ok', t('fm.msg_renamed').replace('{name}', j.name));
      await browse(data.current_rel);
    } catch (err) {
      showBanner('err', t('fm.msg_rename_failed').replace('{err}', String(err)));
    }
  };

  /** The server downloads the address into the open folder; it goes on when the page reloads. */
  const handleDownloadUrl = async () => {
    if (!data || !downloadUrl.trim()) return;
    try {
      const res = await fetch('/api/fs/download-url', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: downloadUrl.trim(), target_dir: data.current_rel, extract: true }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
      showBanner('ok', t('fm.download_started'));
      setDownloadUrl('');
      setUrlOpen(false);
      const folder = data.current_rel;
      const timer = window.setInterval(async () => {
        const jobs = await fetch('/api/fs/downloads').then((r) => r.json()).catch(() => []);
        const job = jobs.find((j: { id: string }) => j.id === body.id);
        if (!job || job.status === 'running') return;
        window.clearInterval(timer);
        showBanner(job.status === 'done' ? 'ok' : 'err', job.status === 'done' ? t('fm.download_done', { name: job.name }) : job.error);
        await browse(folder);
      }, 2000);
    } catch (err) {
      showBanner('err', (err as Error).message);
    }
  };

  /** Unpacks a .zip of the workspace into a folder beside it; the zip stays. */
  const handleExtract = async (relPath: string, name: string) => {
    if (!data) return;
    setExtractingRel(relPath);
    const transfer = beginTransfer(name, 1);
    transfer.extracting();
    try {
      const res = await fetch('/api/fs/extract', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: relPath }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
      showBanner('ok', t('fm.msg_extracted', { count: body.files, path: body.workspace_path }));
      await browse(data.current_rel);
    } catch (err) {
      showBanner('err', (err as Error).message);
    } finally {
      transfer.end();
      setExtractingRel(null);
    }
  };

  /** Copies a workspace path in the form nodes accept (./workspace/...). */
  const copyPath = async (rel: string) => {
    const path = data?.read_only ? rel : rel ? `./workspace/${rel}` : './workspace';
    try {
      await navigator.clipboard.writeText(path);
      showBanner('ok', t('fm.msg_path_copied', { path }));
    } catch {
      showBanner('err', path);
    }
  };

  const handleDeleteSingle = async (relPath: string) => {
    if (!data) return;
    setBusyAction(true);
    try {
      const res = await fetch(`/api/fs/delete?path=${encodeURIComponent(relPath)}`, { method: 'DELETE' });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      if (activeFile?.rel_path === relPath) setActiveFile(null);
      setConfirmDeleteRel(null);
      showBanner('ok', t('fm.msg_deleted').replace('{name}', relPath.split('/').pop() || ''));
      await browse(data.current_rel);
    } catch (err) {
      showBanner('err', t('fm.msg_delete_failed').replace('{err}', String(err)));
    } finally {
      setBusyAction(false);
    }
  };

  const handleBulkDelete = async () => {
    if (!data || checkedRels.size === 0) return;
    setBusyAction(true);
    let deleted = 0;
    for (const rel of Array.from(checkedRels)) {
      try {
        const res = await fetch(`/api/fs/delete?path=${encodeURIComponent(rel)}`, { method: 'DELETE' });
        if (res.ok) {
          deleted += 1;
          if (activeFile?.rel_path === rel) setActiveFile(null);
        }
      } catch {
        // continue
      }
    }
    setBusyAction(false);
    setConfirmBulkDelete(false);
    showBanner('ok', t('fm.msg_deleted_count').replace('{count}', String(deleted)));
    await browse(data.current_rel);
  };

  const handlePasteClipboard = async () => {
    if (!data || !clipboard || clipboard.sources.length === 0) return;
    setBusyAction(true);
    try {
      const endpoint = clipboard.mode === 'move' ? '/api/fs/move' : '/api/fs/copy';
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sources: clipboard.sources, dest_dir: data.current_rel }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const j = await res.json();
      const count = clipboard.mode === 'move' ? j.moved : j.copied;
      if (clipboard.mode === 'move') setClipboard(null);
      showBanner('ok', (clipboard.mode === 'move' ? t('fm.msg_moved_here') : t('fm.msg_copied_here')).replace('{count}', String(count)));
      await browse(data.current_rel);
    } catch (err) {
      showBanner('err', t('fm.msg_paste_failed').replace('{err}', String(err)));
    } finally {
      setBusyAction(false);
    }
  };

  const handleUploadFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0 || !data) return;
    const files = Array.from(fileList);
    const totalBytes = files.reduce((s, f) => s + Math.max(1, f.size), 0);
    let uploadedBytes = 0;
    setUploadPct(0);
    const transfer = beginTransfer(files.length === 1 ? files[0].name : t('upload.files', { count: files.length }), totalBytes);

    try {
      for (const file of files) {
        await uploadFile(file, data.current_rel, {
          extractZip,
          onBytes: (bytes) => {
            uploadedBytes += bytes;
            transfer.advance(bytes);
            setUploadPct(Math.min(100, Math.round((uploadedBytes / totalBytes) * 100)));
          },
          onServerWork: () => extractZip && /\.zip$/i.test(file.name) && transfer.extracting(),
        });
      }
      showBanner('ok', t('fm.msg_uploaded').replace('{count}', String(files.length)));
      await browse(data.current_rel);
    } catch (err) {
      showBanner('err', String(err));
    } finally {
      transfer.end();
      setUploadPct(null);
    }
  };

  const toggleChecked = (rel: string) => {
    setCheckedRels((prev) => {
      const next = new Set(prev);
      if (next.has(rel)) next.delete(rel);
      else next.add(rel);
      return next;
    });
  };

  const selectableRels = useMemo(() => {
    if (data?.read_only) return [];
    const d = filteredDirs.filter((x) => !PROTECTED_DIRS.has(x.rel_path)).map((x) => x.rel_path);
    const f = filteredFiles.map((x) => x.rel_path);
    return [...d, ...f];
  }, [filteredDirs, filteredFiles, data?.read_only]);

  const allSelected = selectableRels.length > 0 && selectableRels.every((r) => checkedRels.has(r));

  if (!open) return null;

  const readOnly = Boolean(data?.read_only);
  // a folder elsewhere on the machine reads as such, not as a model location
  const onComputer = data?.location_id === 'computer';
  const roLabel = onComputer
    ? t('fs.read_only_computer')
    : `${t('fs.read_only')}${data?.location_name ? ` · ${data.location_name}` : ''}`;
  const roHint = onComputer ? t('fs.read_only_computer_hint') : t('fs.read_only_hint');
  // inside a model location the crumbs start at the location's root, written with its own separator
  const locationRoot = readOnly ? data?.location_root || '' : '';
  const sep = locationRoot.includes('\\') && !locationRoot.includes('/') ? '\\' : '/';
  const breadcrumbs = readOnly
    ? (data?.current_rel || '').slice(locationRoot.length).split(/[\\/]/).filter(Boolean)
    : (data?.current_rel || '').split('/').filter(Boolean);
  const crumbPath = (count: number) =>
    readOnly
      ? [locationRoot.replace(/[\\/]+$/, ''), ...breadcrumbs.slice(0, count)].join(sep)
      : breadcrumbs.slice(0, count).join('/');
  const totalFolderMb = (data?.files || []).reduce((s, f) => s + f.size_mb, 0);
  const activeKind = activeFile ? getFileKind(activeFile.name) : null;
  const activeReadOnly = activeFile ? isAbsolutePath(activeFile.rel_path) : false;
  const activeImageIdx =
    activeFile && activeKind === 'image'
      ? imageFilesInFolder.findIndex((f) => f.rel_path === activeFile.rel_path)
      : -1;

  return (
    <div className="fixed inset-0 z-50 bg-[#080c14] text-slate-100 flex flex-col">
      {/* Top Header */}
      <header className="h-14 shrink-0 px-4 bg-[#0d111a] border-b border-slate-800 flex items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={onClose}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-xs font-medium text-slate-200 cursor-pointer shrink-0"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>{t('fm.back_to_studio')}</span>
          </button>
          <div className="flex items-center gap-2 min-w-0">
            <div className="w-8 h-8 rounded-xl bg-indigo-500/20 border border-indigo-400/35 flex items-center justify-center shrink-0">
              <HardDrive className="w-4 h-4 text-indigo-300" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-bold text-white leading-tight truncate">{t('fm.title')}</h2>
              <div className="text-[10.5px] font-mono text-slate-400 truncate">
                {data?.workspace_path || './workspace'}
              </div>
              {readOnly && (
                <div className="inline-flex items-center gap-1 text-[10.5px] text-cyan-300" title={roHint}>
                  <Lock className="w-3 h-3" />
                  <span>{roLabel}</span>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Breadcrumb + Status */}
        <div className="flex items-center gap-2 shrink-0">
          {statusBanner && (
            <div
              className={`px-3 py-1 rounded-lg border text-xs font-medium ${
                statusBanner.kind === 'ok'
                  ? 'bg-emerald-500/15 border-emerald-400/40 text-emerald-200'
                  : 'bg-rose-500/15 border-rose-400/40 text-rose-200'
              }`}
            >
              {statusBanner.text}
            </div>
          )}
          <button
            type="button"
            onClick={() => setCacheOpen(true)}
            className="lf-open-cache px-2.5 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-xs font-medium text-slate-200 cursor-pointer"
          >
            {t('fm.model_cache')}
          </button>
          {cacheOpen && <ModelCacheModal onClose={() => setCacheOpen(false)} />}
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
            title={t('fm.close_esc')}
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Main 3-Column Body */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* Left Sidebar: Quick Shortcuts & Folder Summary */}
        <aside className="w-52 shrink-0 bg-[#0b0f18] border-r border-slate-800/90 p-3 hidden md:flex flex-col justify-between gap-4">
          <div className="space-y-1">
            <div className="px-2 pb-1.5 text-[10px] font-mono uppercase tracking-wider text-slate-500">
              {t('fm.quick_access')}
            </div>
            {(data?.shortcuts || []).map((sc) => {
              const active = (data?.current_rel || '') === sc.rel;
              return (
                <button
                  key={sc.location_id || sc.rel}
                  type="button"
                  onClick={() => void browse(sc.rel)}
                  className={`w-full px-2.5 py-2 rounded-xl text-xs font-medium flex items-center gap-2 transition-colors cursor-pointer ${
                    active
                      ? 'bg-indigo-500/20 text-indigo-200 border border-indigo-400/40'
                      : 'text-slate-300 hover:bg-slate-800/70 hover:text-white border border-transparent'
                  }`}
                >
                  {sc.read_only ? (
                    <Lock className={`w-3.5 h-3.5 shrink-0 ${active ? 'text-indigo-300' : 'text-cyan-400/80'}`} />
                  ) : (
                    <Folder className={`w-3.5 h-3.5 shrink-0 ${active ? 'text-indigo-300' : 'text-amber-400/80'}`} />
                  )}
                  <span className="truncate" title={sc.read_only ? `${sc.rel} · ${t('fs.read_only')}` : undefined}>{sc.label}</span>
                </button>
              );
            })}
          </div>

          <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 space-y-1.5 text-[11px] font-mono text-slate-400">
            <div className="text-[10px] uppercase tracking-wider text-slate-500">{t('fm.current_folder')}</div>
            <div className="flex justify-between">
              <span>{t('fm.folders')}</span>
              <span className="text-slate-200">{data?.counts?.dirs ?? data?.dirs.length ?? 0}</span>
            </div>
            <div className="flex justify-between">
              <span>{t('fm.files')}</span>
              <span className="text-slate-200">{data?.counts?.files ?? data?.files.length ?? 0}</span>
            </div>
            <div className="flex justify-between">
              <span>{t('fm.total_size')}</span>
              <span className="text-cyan-300">{formatSize(totalFolderMb)}{data?.next_offset != null ? '+' : ''}</span>
            </div>
          </div>
        </aside>

        {/* Center Pane: Toolbar + File Explorer */}
        <section
          className="flex-1 min-w-0 flex flex-col bg-[#090d16] overflow-hidden"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            if (!readOnly) void handleUploadFiles(e.dataTransfer.files);
          }}
        >
          {/* Breadcrumbs + Action Toolbar */}
          <div className="px-4 py-2.5 border-b border-slate-800/90 bg-[#0d111a]/80 space-y-2 shrink-0">
            <div className="flex flex-wrap items-center justify-between gap-2">
              {/* Navigation + Breadcrumbs */}
              <div className="flex items-center gap-1.5 min-w-0 flex-wrap">
                <button
                  type="button"
                  disabled={!data || data.parent_rel === null}
                  onClick={() => data && data.parent_rel !== null && void browse(data.parent_rel)}
                  className="p-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-slate-300 disabled:opacity-35 cursor-pointer"
                  title={t('fm.go_parent')}
                >
                  <ArrowUp className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => void browse(data?.current_rel || '')}
                  className="p-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-slate-300 cursor-pointer"
                  title={t('fm.refresh')}
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
                </button>

                <div className="flex items-center gap-1 text-xs font-mono text-slate-400 pl-1 flex-wrap">
                  <button
                    type="button"
                    onClick={() => void browse(readOnly ? locationRoot : '')}
                    className="hover:text-white cursor-pointer"
                    title={readOnly ? locationRoot : undefined}
                  >
                    {readOnly ? data?.location_name || locationRoot : 'workspace'}
                  </button>
                  {breadcrumbs.map((seg, i) => {
                    const targetRel = crumbPath(i + 1);
                    return (
                      <span key={targetRel} className="inline-flex items-center gap-1">
                        <span className="text-slate-600">/</span>
                        <button
                          type="button"
                          onClick={() => void browse(targetRel)}
                          className={`hover:text-white cursor-pointer ${
                            i === breadcrumbs.length - 1 ? 'text-indigo-300 font-semibold' : ''
                          }`}
                        >
                          {seg}
                        </button>
                      </span>
                    );
                  })}
                  <button
                    type="button"
                    onClick={() => void copyPath(data?.current_rel || '')}
                    className="ml-1 inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md border border-slate-700 text-[10.5px] font-sans text-slate-300 hover:text-white hover:border-indigo-400 cursor-pointer"
                    title={t('fm.copy_path_hint')}
                  >
                    <Copy className="w-3 h-3" />
                    {t('fm.copy_path')}
                  </button>
                </div>
              </div>

              {/* Action Buttons */}
              {readOnly ? (
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-cyan-500/10 border border-cyan-500/30 text-[11px] text-cyan-200">
                  <Lock className="w-3.5 h-3.5" />
                  <span>{roHint}</span>
                </span>
              ) : (
              <div className="flex items-center gap-1.5 flex-wrap">
                <button
                  type="button"
                  onClick={() => {
                    setCreatingFolder((v) => !v);
                    setCreatingFile(false);
                  }}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-medium text-slate-200 cursor-pointer"
                >
                  <FolderPlus className="w-3.5 h-3.5 text-amber-400" />
                  <span>{t('fm.new_folder')}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setCreatingFile((v) => !v);
                    setCreatingFolder(false);
                  }}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-medium text-slate-200 cursor-pointer"
                >
                  <FilePlus2 className="w-3.5 h-3.5 text-cyan-400" />
                  <span>{t('fm.new_file')}</span>
                </button>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white cursor-pointer"
                >
                  <Upload className="w-3.5 h-3.5" />
                  <span>{t('fm.upload')}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setUrlOpen((v) => !v)}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-medium text-slate-200 cursor-pointer"
                  title={t('fm.from_url_hint')}
                >
                  <Link2 className="w-3.5 h-3.5 text-emerald-400" />
                  <span>{t('fm.from_url')}</span>
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  className="hidden"
                  onChange={(e) => {
                    void handleUploadFiles(e.target.files);
                    e.target.value = '';
                  }}
                />
                <label className="inline-flex items-center gap-1.5 px-2 py-1 text-[11px] text-slate-400 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={extractZip}
                    onChange={(e) => setExtractZip(e.target.checked)}
                    className="accent-indigo-500"
                  />
                  <span>{t('fm.auto_unzip')}</span>
                </label>
              </div>
              )}
            </div>

            {urlOpen && !readOnly && (
              <form
                className="flex flex-wrap items-center gap-2"
                onSubmit={(e) => {
                  e.preventDefault();
                  void handleDownloadUrl();
                }}
              >
                <input
                  id="fm-download-url"
                  value={downloadUrl}
                  onChange={(e) => setDownloadUrl(e.target.value)}
                  placeholder="https://…/dataset.zip  ·  hf:user/dataset"
                  className="flex-1 min-w-[220px] rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-slate-200"
                  aria-label={t('fm.from_url')}
                />
                <button type="submit" disabled={!downloadUrl.trim()} className="px-2.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white cursor-pointer disabled:opacity-50">
                  {t('fm.download_here')}
                </button>
                <span className="w-full text-[10.5px] text-slate-500">{t('fm.from_url_note')}</span>
              </form>
            )}

            <PathJumpBar current={data?.workspace_path || './workspace'} notice={data?.notice} onGo={(path) => void browse(path)} />

            {/* Search + Sort + View Toggle Row */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="relative flex-1 min-w-[180px] max-w-sm">
                <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder={t('fm.filter_placeholder')}
                  className="w-full pl-8 pr-7 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-xs text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-indigo-500"
                />
                {search && (
                  <button
                    type="button"
                    onClick={() => setSearch('')}
                    className="absolute right-2 top-1/2 -translate-y-1/2 text-slate-500 hover:text-white cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                )}
              </div>

              <div className="flex items-center gap-2">
                <label hidden={readOnly} className="inline-flex items-center gap-1.5 text-[11px] text-slate-400 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={allSelected}
                    onChange={() => {
                      if (allSelected) setCheckedRels(new Set());
                      else setCheckedRels(new Set(selectableRels));
                    }}
                    className="accent-indigo-500 cursor-pointer"
                  />
                  <span>{t('fm.select_all')}</span>
                </label>

                <select
                  value={`${sortBy}:${sortDir}`}
                  onChange={(e) => {
                    const [by, dir] = e.target.value.split(':') as ['name' | 'size' | 'date', 'asc' | 'desc'];
                    setSortBy(by);
                    setSortDir(dir);
                  }}
                  className="px-2 py-1 rounded-lg bg-slate-950 border border-slate-800 text-[11px] text-slate-300 focus:outline-none"
                >
                  <option value="name:asc">{t('fm.sort_name_asc')}</option>
                  <option value="name:desc">{t('fm.sort_name_desc')}</option>
                  <option value="size:desc">{t('fm.sort_size_desc')}</option>
                  <option value="size:asc">{t('fm.sort_size_asc')}</option>
                  <option value="date:desc">{t('fm.sort_date_desc')}</option>
                  <option value="date:asc">{t('fm.sort_date_asc')}</option>
                </select>

                <div className="flex items-center rounded-lg bg-slate-950 border border-slate-800 p-0.5">
                  <button
                    type="button"
                    onClick={() => setViewMode('list')}
                    className={`p-1 rounded-md cursor-pointer ${
                      viewMode === 'list' ? 'bg-indigo-500/25 text-indigo-200' : 'text-slate-400 hover:text-white'
                    }`}
                    title={t('fm.list_view')}
                  >
                    <List className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode('grid')}
                    className={`p-1 rounded-md cursor-pointer ${
                      viewMode === 'grid' ? 'bg-indigo-500/25 text-indigo-200' : 'text-slate-400 hover:text-white'
                    }`}
                    title={t('fm.grid_view')}
                  >
                    <LayoutGrid className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            </div>

            {/* Inline Create Folder / New File Inputs */}
            {creatingFolder && !readOnly && (
              <div className="flex items-center gap-2 pt-1">
                <input
                  type="text"
                  autoFocus
                  value={newFolderName}
                  onChange={(e) => setNewFolderName(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && void handleCreateFolder()}
                  placeholder={t('fm.new_folder_placeholder')}
                  className="flex-1 max-w-xs px-2.5 py-1 rounded-lg bg-slate-950 border border-amber-500/50 text-xs text-white focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => void handleCreateFolder()}
                  className="px-3 py-1 rounded-lg bg-amber-600 hover:bg-amber-500 text-xs font-semibold text-white cursor-pointer"
                >
                  {t('fm.create')}
                </button>
                <button
                  type="button"
                  onClick={() => setCreatingFolder(false)}
                  className="px-2 py-1 rounded-lg bg-slate-800 text-xs text-slate-300 cursor-pointer"
                >
                  {t('fm.cancel')}
                </button>
              </div>
            )}

            {creatingFile && !readOnly && (
              <div className="flex items-center gap-2 pt-1">
                <input
                  type="text"
                  autoFocus
                  value={newFileName}
                  onChange={(e) => setNewFileName(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && void handleCreateFile()}
                  placeholder={t('fm.new_file_placeholder')}
                  className="flex-1 max-w-xs px-2.5 py-1 rounded-lg bg-slate-950 border border-cyan-500/50 text-xs text-white focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => void handleCreateFile()}
                  className="px-3 py-1 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-xs font-semibold text-white cursor-pointer"
                >
                  {t('fm.create_and_edit')}
                </button>
                <button
                  type="button"
                  onClick={() => setCreatingFile(false)}
                  className="px-2 py-1 rounded-lg bg-slate-800 text-xs text-slate-300 cursor-pointer"
                >
                  {t('fm.cancel')}
                </button>
              </div>
            )}

            {/* Upload progress */}
            {uploadPct !== null && (
              <div className="space-y-1">
                <div className="flex justify-between text-[11px] font-mono text-indigo-300">
                  <span>{t('fm.uploading')}</span>
                  <span>{uploadPct}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                  <div className="h-full bg-indigo-500 transition-all" style={{ width: `${uploadPct}%` }} />
                </div>
              </div>
            )}

            {/* Clipboard Paste Banner */}
            {clipboard && clipboard.sources.length > 0 && !readOnly && (
              <div className="flex items-center justify-between gap-2 px-3 py-1.5 rounded-xl bg-amber-500/15 border border-amber-400/40 text-xs">
                <span className="text-amber-200 font-mono">
                  {(clipboard.mode === 'move' ? t('fm.clipboard_cut') : t('fm.clipboard_copied')).replace('{count}', String(clipboard.sources.length))}
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={busyAction}
                    onClick={() => void handlePasteClipboard()}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-amber-600 hover:bg-amber-500 text-white font-semibold cursor-pointer disabled:opacity-50"
                  >
                    <ClipboardPaste className="w-3.5 h-3.5" />
                    <span>{clipboard.mode === 'move' ? t('fm.move_here') : t('fm.copy_here')}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setClipboard(null)}
                    className="px-2 py-1 rounded-lg bg-slate-900 border border-slate-700 text-slate-300 hover:text-white cursor-pointer"
                  >
                    {t('fm.cancel')}
                  </button>
                </div>
              </div>
            )}

            {/* Multi-select Bulk Actions */}
            {checkedRels.size > 0 && !readOnly && (
              <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 rounded-xl bg-indigo-500/15 border border-indigo-400/40 text-xs">
                <span className="text-indigo-200 font-mono">{t('fm.selected_count').replace('{count}', String(checkedRels.size))}</span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      setClipboard({ mode: 'move', sources: Array.from(checkedRels) });
                      setCheckedRels(new Set());
                    }}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-amber-600/30 hover:bg-amber-600/45 border border-amber-400/50 text-amber-100 font-semibold cursor-pointer"
                  >
                    <Scissors className="w-3 h-3" />
                    <span>{t('fm.move_btn').replace('{count}', String(checkedRels.size))}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setClipboard({ mode: 'copy', sources: Array.from(checkedRels) });
                      setCheckedRels(new Set());
                    }}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-cyan-600/30 hover:bg-cyan-600/45 border border-cyan-400/50 text-cyan-100 font-semibold cursor-pointer"
                  >
                    <ClipboardCopy className="w-3 h-3" />
                    <span>{t('fm.copy_btn').replace('{count}', String(checkedRels.size))}</span>
                  </button>
                  {confirmBulkDelete ? (
                    <>
                      <button
                        type="button"
                        disabled={busyAction}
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

          {/* Explorer Listing (List or Grid) */}
          <div className="flex-1 min-h-0 overflow-y-auto p-4">
            {loading && !data ? (
              <div className="h-full flex items-center justify-center gap-2 text-xs text-slate-400">
                <Loader2 className="w-4 h-4 animate-spin" />
                <span>{t('fm.loading')}</span>
              </div>
            ) : filteredDirs.length === 0 && filteredFiles.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-center gap-2 text-slate-500">
                <Folder className="w-10 h-10 text-slate-700" />
                <p className="text-xs">
                  {search ? t('fm.no_match').replace('{query}', search) : readOnly ? t('fs.empty_location') : t('fm.empty_folder')}
                </p>
              </div>
            ) : viewMode === 'list' ? (
              <div className="space-y-1">
                {filteredDirs.map((d) => {
                  const isProtected = PROTECTED_DIRS.has(d.rel_path);
                  const isChecked = checkedRels.has(d.rel_path);
                  const isRenaming = renamingRel === d.rel_path;
                  const editable = !isProtected && !readOnly;
                  return (
                    <div
                      key={d.rel_path}
                      className={`px-3 py-2 rounded-xl border flex items-center justify-between gap-2 transition-colors ${
                        isChecked
                          ? 'bg-indigo-500/15 border-indigo-400/50'
                          : 'bg-slate-900/60 hover:bg-slate-800/80 border-slate-800/80'
                      }`}
                    >
                      <div className="flex items-center gap-2.5 min-w-0 flex-1">
                        {editable ? (
                          <input
                            type="checkbox"
                            checked={isChecked}
                            onChange={() => toggleChecked(d.rel_path)}
                            className="accent-indigo-500 cursor-pointer shrink-0"
                          />
                        ) : (
                          <span className="w-3.5 shrink-0" />
                        )}
                        <Folder className="w-4 h-4 text-amber-400 shrink-0" />
                        {isRenaming ? (
                          <div className="flex items-center gap-1.5 flex-1">
                            <input
                              type="text"
                              autoFocus
                              value={renameValue}
                              onChange={(e) => setRenameValue(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter') void handleRename(d.rel_path);
                                if (e.key === 'Escape') setRenamingRel(null);
                              }}
                              className="px-2 py-0.5 rounded bg-slate-950 border border-indigo-400 text-xs font-mono text-white flex-1 max-w-xs"
                            />
                            <button
                              type="button"
                              onClick={() => void handleRename(d.rel_path)}
                              className="px-2 py-0.5 rounded bg-indigo-600 text-[11px] text-white cursor-pointer"
                            >
                              {t('fm.save')}
                            </button>
                          </div>
                        ) : (
                          <button
                            type="button"
                            onClick={() => void browse(d.rel_path)}
                            className="flex-1 text-left text-xs font-mono font-medium text-slate-100 hover:text-indigo-200 truncate cursor-pointer"
                          >
                            {d.name}
                          </button>
                        )}
                      </div>

                      <div className="flex items-center gap-2 shrink-0 text-[11px] font-mono text-slate-500">
                        <span className="hidden sm:inline">{formatDate(d.modified_at)}</span>
                        {readOnly && (
                          <button
                            type="button"
                            onClick={() => void copyPath(d.rel_path)}
                            className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
                            title={t('fm.copy_path_hint')}
                          >
                            <Copy className="w-3.5 h-3.5" />
                          </button>
                        )}
                        {editable && !isRenaming && (
                          <>
                            <button
                              type="button"
                              onClick={() => void copyPath(d.rel_path)}
                              className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
                              title={t('fm.copy_path_hint')}
                            >
                              <Copy className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                setRenamingRel(d.rel_path);
                                setRenameValue(d.name);
                              }}
                              className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
                              title={t('fm.rename_folder')}
                            >
                              <Pencil className="w-3.5 h-3.5" />
                            </button>
                            {confirmDeleteRel === d.rel_path ? (
                              <div className="flex items-center gap-1">
                                <button
                                  type="button"
                                  onClick={() => void handleDeleteSingle(d.rel_path)}
                                  className="px-2 py-0.5 rounded bg-rose-600 text-[10px] text-white font-semibold cursor-pointer"
                                >
                                  {t('fm.delete')}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setConfirmDeleteRel(null)}
                                  className="px-1.5 py-0.5 rounded bg-slate-800 text-[10px] text-slate-300 cursor-pointer"
                                >
                                  {t('fm.no')}
                                </button>
                              </div>
                            ) : (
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

                {filteredFiles.map((f) => {
                  const kind = getFileKind(f.name);
                  const isChecked = checkedRels.has(f.rel_path);
                  const isActive = activeFile?.rel_path === f.rel_path;
                  const isRenaming = renamingRel === f.rel_path;
                  return (
                    <div
                      key={f.rel_path}
                      onClick={() => !isRenaming && setActiveFile(f)}
                      className={`px-3 py-2 rounded-xl border flex items-center justify-between gap-2 transition-colors cursor-pointer ${
                        isActive
                          ? 'bg-indigo-500/20 border-indigo-400/60'
                          : isChecked
                            ? 'bg-indigo-500/10 border-indigo-400/40'
                            : 'bg-slate-900/45 hover:bg-slate-800/75 border-slate-800/70'
                      }`}
                    >
                      <div className="flex items-center gap-2.5 min-w-0 flex-1">
                        {readOnly ? (
                          <span className="w-3.5 shrink-0" />
                        ) : (
                          <input
                            type="checkbox"
                            checked={isChecked}
                            onClick={(e) => e.stopPropagation()}
                            onChange={() => toggleChecked(f.rel_path)}
                            className="accent-indigo-500 cursor-pointer shrink-0"
                          />
                        )}
                        {kind === 'image' ? (
                          <img
                            src={thumbUrl(f.workspace_path, 96)}
                            onError={(e) => thumbFallback(e.currentTarget, f.rel_path)}
                            alt={f.name}
                            loading="lazy"
                            className="w-8 h-8 rounded-lg object-cover border border-slate-700 shrink-0 bg-slate-950"
                          />
                        ) : kind === 'text' ? (
                          <FileText className="w-4 h-4 text-cyan-400 shrink-0" />
                        ) : kind === 'video' ? (
                          <Film className="w-4 h-4 text-pink-400 shrink-0" />
                        ) : kind === 'audio' ? (
                          <Music className="w-4 h-4 text-emerald-400 shrink-0" />
                        ) : (
                          <FileIcon className="w-4 h-4 text-slate-400 shrink-0" />
                        )}
                        {isRenaming ? (
                          <div className="flex items-center gap-1.5 flex-1" onClick={(e) => e.stopPropagation()}>
                            <input
                              type="text"
                              autoFocus
                              value={renameValue}
                              onChange={(e) => setRenameValue(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter') void handleRename(f.rel_path);
                                if (e.key === 'Escape') setRenamingRel(null);
                              }}
                              className="px-2 py-0.5 rounded bg-slate-950 border border-indigo-400 text-xs font-mono text-white flex-1 max-w-xs"
                            />
                            <button
                              type="button"
                              onClick={() => void handleRename(f.rel_path)}
                              className="px-2 py-0.5 rounded bg-indigo-600 text-[11px] text-white cursor-pointer"
                            >
                              {t('fm.save')}
                            </button>
                          </div>
                        ) : (
                          <span className="text-xs font-mono text-slate-100 truncate">{f.name}</span>
                        )}
                      </div>

                      <div
                        className="flex items-center gap-2 shrink-0 text-[11px] font-mono text-slate-400"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <span className="text-slate-500">{formatSize(f.size_mb)}</span>
                        <span className="hidden lg:inline text-slate-600">{formatDate(f.modified_at)}</span>
                        {!readOnly && (
                        <a
                          href={`/api/fs/download?path=${encodeURIComponent(f.rel_path)}`}
                          download={f.name}
                          className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
                          title={t('fm.download')}
                        >
                          <Download className="w-3.5 h-3.5" />
                        </a>
                        )}
                        {!readOnly && /\.zip$/i.test(f.name) && (
                          <button
                            type="button"
                            disabled={extractingRel !== null}
                            onClick={() => void handleExtract(f.rel_path, f.name)}
                            className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-lg text-[10.5px] font-semibold text-amber-300 hover:text-white hover:bg-slate-800 cursor-pointer disabled:opacity-50"
                            title={t('fm.extract_hint')}
                          >
                            <PackageOpen className="w-3.5 h-3.5" />
                            {extractingRel === f.rel_path ? t('upload.stage_extract') : t('fm.extract')}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => void copyPath(f.rel_path)}
                          className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
                          title={t('fm.copy_path_hint')}
                        >
                          <Copy className="w-3.5 h-3.5" />
                        </button>
                        {!readOnly && (<>
                        <button
                          type="button"
                          onClick={() => {
                            setRenamingRel(f.rel_path);
                            setRenameValue(f.name);
                          }}
                          className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
                          title={t('fm.rename')}
                        >
                          <Pencil className="w-3.5 h-3.5" />
                        </button>
                        {confirmDeleteRel === f.rel_path ? (
                          <div className="flex items-center gap-1">
                            <button
                              type="button"
                              onClick={() => void handleDeleteSingle(f.rel_path)}
                              className="px-2 py-0.5 rounded bg-rose-600 text-[10px] text-white font-semibold cursor-pointer"
                            >
                              {t('fm.delete')}
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteRel(null)}
                              className="px-1.5 py-0.5 rounded bg-slate-800 text-[10px] text-slate-300 cursor-pointer"
                            >
                              {t('fm.no')}
                            </button>
                          </div>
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
                        </>)}
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              /* Grid / Gallery View */
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-3">
                {filteredDirs.map((d) => {
                  const isProtected = PROTECTED_DIRS.has(d.rel_path);
                  const isChecked = checkedRels.has(d.rel_path);
                  return (
                    <div
                      key={d.rel_path}
                      onDoubleClick={() => void browse(d.rel_path)}
                      onClick={() => void browse(d.rel_path)}
                      className={`group relative p-3 rounded-xl border flex flex-col items-center justify-center gap-2 text-center cursor-pointer transition-all ${
                        isChecked
                          ? 'bg-indigo-500/15 border-indigo-400/60'
                          : 'bg-slate-900/60 hover:bg-slate-800/80 border-slate-800'
                      }`}
                    >
                      {!isProtected && !readOnly && (
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onClick={(e) => e.stopPropagation()}
                          onChange={() => toggleChecked(d.rel_path)}
                          className="absolute top-2 left-2 accent-indigo-500 cursor-pointer"
                        />
                      )}
                      <Folder className="w-10 h-10 text-amber-400/90" />
                      <span className="text-xs font-mono text-slate-100 truncate w-full">{d.name}</span>
                    </div>
                  );
                })}

                {filteredFiles.map((f) => {
                  const kind = getFileKind(f.name);
                  const isChecked = checkedRels.has(f.rel_path);
                  const isActive = activeFile?.rel_path === f.rel_path;
                  return (
                    <div
                      key={f.rel_path}
                      onClick={() => setActiveFile(f)}
                      className={`group relative rounded-xl border overflow-hidden flex flex-col cursor-pointer transition-all ${
                        isActive
                          ? 'bg-indigo-500/20 border-indigo-400/70 ring-1 ring-indigo-400/50'
                          : isChecked
                            ? 'bg-indigo-500/10 border-indigo-400/40'
                            : 'bg-slate-900/60 hover:bg-slate-800/80 border-slate-800'
                      }`}
                    >
                      {!readOnly && (
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onClick={(e) => e.stopPropagation()}
                          onChange={() => toggleChecked(f.rel_path)}
                          className="absolute top-2 left-2 z-10 accent-indigo-500 cursor-pointer"
                        />
                      )}
                      <div className="h-28 bg-slate-950 flex items-center justify-center overflow-hidden">
                        {kind === 'image' ? (
                          <img
                            src={thumbUrl(f.workspace_path, 320)}
                            onError={(e) => thumbFallback(e.currentTarget, f.rel_path)}
                            alt={f.name}
                            loading="lazy"
                            className="w-full h-full object-cover"
                          />
                        ) : kind === 'text' ? (
                          <FileCode2 className="w-9 h-9 text-cyan-400/80" />
                        ) : kind === 'video' ? (
                          <Film className="w-9 h-9 text-pink-400/80" />
                        ) : kind === 'audio' ? (
                          <Music className="w-9 h-9 text-emerald-400/80" />
                        ) : (
                          <FileIcon className="w-9 h-9 text-slate-500" />
                        )}
                      </div>
                      <div className="p-2 border-t border-slate-800/80">
                        <div className="text-[11px] font-mono text-slate-100 truncate" title={f.name}>
                          {f.name}
                        </div>
                        <div className="text-[10px] font-mono text-slate-500">{formatSize(f.size_mb)}</div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
            {data && totalCount > shownCount && (
              <div ref={sentinelRef} className="py-3 flex items-center justify-center gap-2 text-[10.5px] font-mono text-slate-500">
                <Loader2 className="w-3 h-3 animate-spin" />
                <span>{t('fs.showing', { shown: shownCount, total: totalCount })}</span>
              </div>
            )}
          </div>
        </section>

        {/* Right Pane: Live Inspector, Preview & Text Editor */}
        <aside className="w-[380px] xl:w-[440px] shrink-0 bg-[#0c101a] border-l border-slate-800/90 flex flex-col overflow-hidden">
          {!activeFile ? (
            <div className="flex-1 flex flex-col items-center justify-center p-6 text-center gap-2 text-slate-500">
              <FileImage className="w-10 h-10 text-slate-700" />
              <div className="text-xs font-medium text-slate-400">{t('fm.select_to_inspect')}</div>
              <p className="text-[11px] text-slate-500 max-w-[240px]">
                {t('fm.select_to_inspect_hint')}
              </p>
            </div>
          ) : (
            <>
              {/* Inspector Header (fixed position!) */}
              <div className="px-4 py-3 border-b border-slate-800 space-y-2 shrink-0">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-xs font-mono font-semibold text-white truncate" title={activeFile.name}>
                      {activeFile.name}
                    </div>
                    <div className="text-[10.5px] font-mono text-slate-500 mt-0.5">
                      {formatSize(activeFile.size_mb)} · {formatDate(activeFile.modified_at)}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setActiveFile(null)}
                    className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer shrink-0"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>

                {/* Quick Actions Row */}
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => flashCopied('path', activeFile.workspace_path)}
                    className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg border text-[11px] font-medium cursor-pointer transition-colors ${
                      copiedKey === 'path'
                        ? 'bg-emerald-500/20 border-emerald-400/50 text-emerald-200'
                        : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-200'
                    }`}
                  >
                    {copiedKey === 'path' ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedKey === 'path' ? t('fm.path_copied') : t('fm.copy_path')}</span>
                  </button>
                  {!activeReadOnly && (
                  <a
                    href={`/api/fs/download?path=${encodeURIComponent(activeFile.rel_path)}`}
                    download={activeFile.name}
                    className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-[11px] font-medium text-slate-200 cursor-pointer"
                  >
                    <Download className="w-3 h-3" />
                    <span>{t('fm.download')}</span>
                  </a>
                  )}
                  {activeKind === 'image' && imageFilesInFolder.length > 1 && (
                    <div className="ml-auto flex items-center gap-1">
                      <button
                        type="button"
                        disabled={activeImageIdx <= 0}
                        onClick={() => activeImageIdx > 0 && setActiveFile(imageFilesInFolder[activeImageIdx - 1])}
                        className="p-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-200 disabled:opacity-35 cursor-pointer"
                        title={t('fm.prev_image')}
                      >
                        <ChevronLeft className="w-3.5 h-3.5" />
                      </button>
                      <span className="text-[10.5px] font-mono text-slate-400 px-1">
                        {activeImageIdx + 1}/{imageFilesInFolder.length}
                      </span>
                      <button
                        type="button"
                        disabled={activeImageIdx < 0 || activeImageIdx >= imageFilesInFolder.length - 1}
                        onClick={() =>
                          activeImageIdx >= 0 &&
                          activeImageIdx < imageFilesInFolder.length - 1 &&
                          setActiveFile(imageFilesInFolder[activeImageIdx + 1])
                        }
                        className="p-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-200 disabled:opacity-35 cursor-pointer"
                        title={t('fm.next_image')}
                      >
                        <ChevronRight className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  )}
                </div>
              </div>

              {/* Inspector Content Area */}
              <div className="flex-1 min-h-0 p-4 flex flex-col gap-3 overflow-hidden">
                {activeKind === 'image' && (
                  <>
                    <div className="flex-1 min-h-0 rounded-xl bg-slate-950 border border-slate-800 flex items-center justify-center p-2 overflow-hidden">
                      <img
                        src={`/api/fs/preview?path=${encodeURIComponent(activeFile.rel_path)}`}
                        alt={activeFile.name}
                        className="max-h-full max-w-full object-contain rounded-lg"
                      />
                    </div>
                    {pairedCaptionRel && (
                      <div className="shrink-0 rounded-xl bg-slate-900/90 border border-slate-800 p-3 space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[10px] font-mono uppercase tracking-wider text-violet-300 font-semibold">
                            {t('fm.paired_caption')}
                          </span>
                          <div className="flex items-center gap-1">
                            <button
                              type="button"
                              onClick={() => flashCopied('caption', pairedCaptionText)}
                              className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-[10px] font-mono text-slate-200 cursor-pointer"
                            >
                              {copiedKey === 'caption' ? <Check className="w-2.5 h-2.5 text-emerald-400" /> : <Copy className="w-2.5 h-2.5" />}
                              <span>{copiedKey === 'caption' ? t('fm.copied') : t('fm.copy')}</span>
                            </button>
                            {activeReadOnly ? null : !editingCaption ? (
                              <button
                                type="button"
                                onClick={() => setEditingCaption(true)}
                                className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-[10px] font-mono text-cyan-300 cursor-pointer"
                              >
                                <Edit3 className="w-2.5 h-2.5" />
                                <span>{t('fm.edit')}</span>
                              </button>
                            ) : (
                              <button
                                type="button"
                                disabled={savingText}
                                onClick={() => void handleSaveText(pairedCaptionRel, pairedCaptionText, true)}
                                className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-600 hover:bg-emerald-500 text-[10px] font-mono text-white font-semibold cursor-pointer"
                              >
                                <Save className="w-2.5 h-2.5" />
                                <span>{t('fm.save')}</span>
                              </button>
                            )}
                          </div>
                        </div>
                        {editingCaption ? (
                          <textarea
                            value={pairedCaptionText}
                            onChange={(e) => setPairedCaptionText(e.target.value)}
                            rows={4}
                            className="w-full p-2 rounded-lg bg-slate-950 border border-indigo-500/60 text-xs font-mono text-slate-100 focus:outline-none resize-none"
                          />
                        ) : (
                          <p className="text-xs text-slate-200 leading-relaxed whitespace-pre-wrap max-h-28 overflow-y-auto">
                            {pairedCaptionText || t('fm.empty_caption')}
                          </p>
                        )}
                      </div>
                    )}
                  </>
                )}

                {activeKind === 'video' && (
                  <div className="flex-1 min-h-0 rounded-xl bg-slate-950 border border-slate-800 flex items-center justify-center p-2 overflow-hidden">
                    <video
                      key={activeFile.rel_path}
                      src={`/api/fs/preview?path=${encodeURIComponent(activeFile.rel_path)}`}
                      controls
                      className="max-h-full max-w-full rounded-lg"
                    />
                  </div>
                )}

                {activeKind === 'audio' && (
                  <div className="rounded-xl bg-slate-950 border border-slate-800 p-6 flex flex-col items-center gap-4">
                    <Music className="w-10 h-10 text-emerald-400" />
                    <audio
                      key={activeFile.rel_path}
                      src={`/api/fs/preview?path=${encodeURIComponent(activeFile.rel_path)}`}
                      controls
                      className="w-full"
                    />
                  </div>
                )}

                {activeKind === 'text' && (
                  <div className="flex-1 min-h-0 flex flex-col gap-2 overflow-hidden">
                    <div className="flex items-center justify-between gap-2 shrink-0">
                      <span className="text-[10.5px] font-mono uppercase tracking-wider text-cyan-300">
                        {editingText ? t('fm.editing_text') : t('fm.text_content')}
                        {textTruncated ? t('fm.truncated_note') : ''}
                      </span>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => flashCopied('text', editingText ? textDraft : textContent)}
                          className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border text-[11px] font-medium cursor-pointer transition-colors ${
                            copiedKey === 'text'
                              ? 'bg-emerald-500/20 border-emerald-400/50 text-emerald-200'
                              : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-200'
                          }`}
                        >
                          {copiedKey === 'text' ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                          <span>{copiedKey === 'text' ? t('fm.copied') : t('fm.copy')}</span>
                        </button>
                        {!textTruncated && !editingText && !activeReadOnly && (
                          <button
                            type="button"
                            onClick={() => {
                              setTextDraft(textContent);
                              setEditingText(true);
                            }}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-[11px] font-medium text-cyan-200 cursor-pointer"
                          >
                            <Edit3 className="w-3 h-3" />
                            <span>{t('fm.edit')}</span>
                          </button>
                        )}
                        {editingText && (
                          <>
                            <button
                              type="button"
                              disabled={savingText}
                              onClick={() => void handleSaveText(activeFile.rel_path, textDraft)}
                              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-[11px] font-semibold text-white cursor-pointer disabled:opacity-50"
                            >
                              <Save className="w-3 h-3" />
                              <span>{savingText ? t('fm.saving') : t('fm.save')}</span>
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                setTextDraft(textContent);
                                setEditingText(false);
                              }}
                              className="px-2 py-1 rounded-lg bg-slate-800 text-[11px] text-slate-300 cursor-pointer"
                            >
                              {t('fm.cancel')}
                            </button>
                          </>
                        )}
                      </div>
                    </div>

                    {textLoading ? (
                      <div className="flex-1 flex items-center justify-center text-xs text-slate-400 gap-2">
                        <Loader2 className="w-4 h-4 animate-spin" />
                        <span>{t('fm.loading_text')}</span>
                      </div>
                    ) : editingText ? (
                      <textarea
                        value={textDraft}
                        onChange={(e) => setTextDraft(e.target.value)}
                        spellCheck={false}
                        className="flex-1 min-h-0 w-full p-3 rounded-xl bg-slate-950 border border-indigo-500/60 text-xs font-mono text-slate-100 leading-relaxed focus:outline-none resize-none"
                      />
                    ) : (
                      <pre className="flex-1 min-h-0 w-full p-3 rounded-xl bg-slate-950 border border-slate-800 text-xs font-mono text-slate-200 leading-relaxed whitespace-pre-wrap break-words overflow-auto select-text">
                        {textContent || t('fm.empty_file')}
                      </pre>
                    )}
                  </div>
                )}

                {activeKind === 'binary' && (
                  <div className="rounded-xl bg-slate-950 border border-slate-800 p-5 space-y-3">
                    <div className="flex items-center gap-3">
                      <FileIcon className="w-8 h-8 text-indigo-400 shrink-0" />
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-white truncate">{activeFile.name}</div>
                        <div className="text-[11px] font-mono text-slate-400">{formatSize(activeFile.size_mb)}</div>
                      </div>
                    </div>
                    <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800 text-[11px] font-mono text-slate-300 break-all">
                      {activeFile.workspace_path}
                    </div>
                    {MODEL_FILES.test(activeFile.name) && <ModelFileView key={activeFile.rel_path} path={activeFile.rel_path} />}
                    <p className="text-[11px] text-slate-500">
                      {activeReadOnly ? roHint : (
                        <>{t('fm.binary_hint_prefix')}<strong>{t('fm.copy_path')}</strong>{t('fm.binary_hint_mid')}<strong>{t('fm.download')}</strong>{t('fm.binary_hint_suffix')}</>
                      )}
                    </p>
                  </div>
                )}
              </div>
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
