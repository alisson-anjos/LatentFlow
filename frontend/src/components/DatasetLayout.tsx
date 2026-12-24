import { useEffect, useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, FolderOpen, Loader2, Plus, Upload, X } from 'lucide-react';
import { useI18n } from '../i18n';
import type { StreamAddition } from '../lib/streamAdditions';
import { browseUrl } from '../lib/fsBrowse';

/** Dataset Loader settings this editor writes; the inspector hides them while it shows the editor. */
export const DATASET_LAYOUT_FIELDS = ['source_type', 'source_uri', 'guide_mode', 'guide_folder', 'caption_mode', 'default_caption', 'modality'];

type Kind = 'Picture' | 'Video' | 'Audio';
type TaskId = 't2i' | 'r2i' | 't2v' | 'fl2v' | 'r2v' | 'v2v' | 'a2v';

interface Task {
  id: TaskId;
  label: string;
  modality: 'image' | 'video';
  /** where the conditioning comes from: nothing, reference folders, or the clip's own first and last frames */
  conditioning: 'none' | 'folders' | 'frames';
  /** what a new reference folder is expected to hold */
  adds?: Kind;
  models: string;
}

const TASKS: Task[] = [
  { id: 't2i', label: 'T2I', modality: 'image', conditioning: 'none', models: 'FLUX.2 Klein · Qwen-Image 2.1 · MOSS-Image · MiniMax-H3 Image' },
  { id: 'r2i', label: 'Edit / R2I', modality: 'image', conditioning: 'folders', adds: 'Picture', models: 'FLUX.2 Klein · Qwen-Image 2.1 · MiniMax-H3 Image' },
  { id: 't2v', label: 'T2V', modality: 'video', conditioning: 'none', models: 'LTX-2.5' },
  { id: 'fl2v', label: 'FL2V / I2V', modality: 'video', conditioning: 'frames', models: 'MiniMax-H3 Video FL2VA' },
  { id: 'r2v', label: 'R2V', modality: 'video', conditioning: 'folders', adds: 'Picture', models: 'MiniMax-H3 Video Ref2VA' },
  { id: 'v2v', label: 'V2V', modality: 'video', conditioning: 'folders', adds: 'Video', models: 'MiniMax-H3 Video Ref2VA (guide latents)' },
  { id: 'a2v', label: 'A2V', modality: 'video', conditioning: 'folders', adds: 'Audio', models: 'MiniMax-H3 Video Ref2VA' },
];

/** Whether the Dataset Loader settings can belong to a task: same kind of media and conditioning (a folder task with no
 * folder yet still fits: they are added next). */
const fits = (task: Task, mode: string, video: boolean, refCount: number) =>
  (task.modality === 'video') === video &&
  (task.conditioning === 'frames') === (mode === 'first_last_video_frames') &&
  (task.conditioning !== 'none' || refCount === 0);

const SOURCES = [
  { id: 'local_folder', key: 'layout.source_local' },
  { id: 'huggingface', key: 'layout.source_hf' },
] as const;

/** An absolute path (a model location, or anywhere on the server) is kept as it is. */
const isAbsolute = (path: string) => /^(?:\/|[A-Za-z]:[\\/]|\\\\)/.test(path);
const toRel = (path: string) => {
  const text = path.trim();
  if (isAbsolute(text)) return text.replace(/(.)[\\/]+$/, '$1');
  return text.replace(/^(?:\.\/)?workspace(?:\/+|$)/, '').replace(/\/+$/, '');
};
const toWorkspace = (rel: string) => (isAbsolute(rel) ? rel : rel ? `./workspace/${rel}` : './workspace');
const lastName = (path: string) => toRel(path).split(/[\\/]/).pop() || path;
const isGuide = (path: string) => /^guide/i.test(lastName(path));
/** The folder that holds a path, written the way it came (workspace or absolute). */
const parentOf = (path: string) => {
  const rel = toRel(path);
  const cut = Math.max(rel.lastIndexOf('/'), rel.lastIndexOf('\\'));
  if (cut < 0) return './workspace/datasets';
  const parent = cut === 0 ? rel.slice(0, 1) : rel.slice(0, cut);
  return toWorkspace(/^[A-Za-z]:$/.test(parent) ? `${parent}\\` : parent);
};

interface FolderInfo {
  kind: Kind | null;
  files: number;
  pictures: number;
  videos: number;
  /** subfolders: a folder without media of its own stands for one reference per subfolder */
  slots: number;
}

async function inspect(path: string): Promise<FolderInfo> {
  // the server counts the whole folder by kind; no entry is listed (limit 0), so a huge folder answers at once
  const body = await fetch(browseUrl(toRel(path), { limit: 0 })).then((r) => r.json()).catch(() => ({}));
  const c = body.counts || { dirs: 0, images: 0, videos: 0, audio: 0 };
  const counts: [Kind, number][] = [['Picture', c.images], ['Video', c.videos], ['Audio', c.audio]];
  const [kind, files] = [...counts].sort((a, b) => b[1] - a[1])[0];
  return { kind: files ? kind : null, files: c.images + c.videos + c.audio, pictures: c.images, videos: c.videos, slots: c.dirs };
}

/**
 * How each model's text encoder labels the inputs it is given, so a caption can point at them. Taken from the
 * encoders themselves: Qwen-Image 2.1 writes <image1>, MiniMax-H3 Image "Picture 1", MiniMax-H3 Video numbers
 * pictures, clips and sounds apart; FLUX.2 Klein and MOSS-Image add no label.
 */
type Naming = 'qwen_image' | 'h3_image' | 'h3_video' | 'none';
function namingFor(family: string | undefined): Naming {
  if (family === 'Qwen-Image-2.1') return 'qwen_image';
  if (family === 'MiniMax-H3') return 'h3_image';
  if (family === 'MiniMax-H3-Video') return 'h3_video';
  return 'none';
}
function captionName(naming: Naming, kind: Kind, index: number, ofKind: number): string {
  if (naming === 'qwen_image') return `<image${index}>`;
  if (naming === 'h3_image') return `Picture ${index}`;
  if (naming === 'h3_video') return `<${kind} ${ofKind}>`;
  return '';
}

interface Upload {
  name: string;
  setName: (name: string) => void;
  start: () => void;
  busy: boolean;
  status: string | null;
}

export interface DatasetCalibration {
  vision?: { folder: string; onChange: (path: string) => void };
}

interface Props {
  /** model family of the workflow's backbone, which decides how captions name the inputs */
  family?: string;
  calibration?: DatasetCalibration;
  /** nodes further on that attach a guide or reference, so no folder is needed here */
  additions?: StreamAddition[];
  onOpenNode?: (id: string) => void;
  upload: Upload;
  params: Record<string, unknown>;
  onChange: (key: string, value: unknown) => void;
  /** opens the workspace folder picker; the chosen folder comes back as ./workspace/... */
  pickFolder: (initialPath: string, onPicked: (path: string) => void, mode?: 'folder' | 'file') => void;
  showingFields: boolean;
  onToggleFields: () => void;
}

/**
 * The data a training needs, asked in order: where it is, what is trained, which folders play which part, and the
 * captions. Writes the Dataset Loader's own settings, which stay editable as plain settings.
 */
export function DatasetLayout({ params, onChange, pickFolder, showingFields, onToggleFields, family, upload, calibration, additions = [], onOpenNode }: Props) {
  const { t, tNodeTitle } = useI18n();
  const rawSource = String(params.source_type ?? 'local_folder');
  const source = rawSource === 'local' || rawSource === 'local_file' || rawSource === 'disk' ? 'local_folder' : rawSource;
  const target = String(params.source_uri ?? '');
  // "Fill from a folder" opens where the last fill came from: the folder that holds the target
  const fillStart = target.trim() ? parentOf(target) : './workspace/datasets';
  const mode = String(params.guide_mode ?? 'none');
  const refs = useMemo(
    () => (mode === 'none' || mode === 'first_last_video_frames' ? [] : String(params.guide_folder ?? '').split(',').map((p) => p.trim()).filter(Boolean)),
    [mode, params.guide_folder],
  );
  const modality = String(params.modality ?? 'mixed');
  // annotation tables (e.g. referring segmentation) carry their own layout: no task, folders or captions to set
  const referring = String(params.data_format ?? 'media_captions') === 'referring_annotations';

  const [info, setInfo] = useState<Record<string, FolderInfo>>({});

  // the task chosen here is saved (dataset_task) and kept while the folders still fit it: R2V, V2V and A2V write the
  // same settings, so reading the task back from the folders alone flipped a V2V choice to R2V. Workflows without a
  // saved task (or with one the settings no longer fit) read it back from the settings, as before.
  const stored = String(params.dataset_task ?? 'auto');
  const derived: TaskId = useMemo(() => {
    // 'mixed' is what most image templates carry: it is a video task only when the target folder holds clips
    const video = modality === 'video' || (modality === 'mixed' && (info[target]?.videos ?? 0) > 0);
    const saved = TASKS.find((x) => x.id === stored);
    if (saved && fits(saved, mode, video, refs.length)) return saved.id;
    if (mode === 'first_last_video_frames') return 'fl2v';
    if (video) {
      if (!refs.length) return 't2v';
      if (refs.every(isGuide)) return 'v2v';
      return 'r2v';
    }
    return refs.length ? 'r2i' : 't2i';
  }, [stored, mode, modality, refs, info, target]);
  const [taskId, setTaskId] = useState<TaskId>(derived);
  useEffect(() => setTaskId(derived), [derived]);
  const task = TASKS.find((x) => x.id === taskId) ?? TASKS[0];

  // a node further on makes the guide or reference: the folders here stay those of a plain task, the training does not
  const made = task.conditioning === 'none' ? additions[0]?.adds : undefined;
  const shownTask = !made ? task : TASKS.find((x) => x.id === (task.modality === 'image' ? 'r2i' : made === 'guide' ? 'v2v' : 'r2v')) ?? task;

  useEffect(() => {
    if (source !== 'local_folder' || calibration) return;
    [target, ...refs].filter((p) => p && !info[p]).forEach((p) => void inspect(p).then((i) => setInfo((prev) => ({ ...prev, [p]: i }))));
  }, [source, target, refs, info, calibration]);

  const targetInfo = info[target];

  const [scanning, setScanning] = useState(false);
  const [note, setNote] = useState<string | null>(null);

  /** A video training takes pictures too (one frame each): a target folder with both is a mixed dataset. */
  const modalityFor = (nextTask: Task, nextTarget: string) => {
    const found = info[nextTarget];
    return nextTask.modality === 'video' && found && found.pictures > 0 && found.videos > 0 ? 'mixed' : nextTask.modality;
  };

  const write = (nextTarget: string, nextRefs: string[], nextTask: Task = task) => {
    const clean = nextTask.conditioning === 'folders' ? nextRefs.filter(Boolean) : [];
    setNote(null);
    onChange('dataset_task', nextTask.id);
    onChange('source_uri', nextTarget);
    onChange('modality', modalityFor(nextTask, nextTarget));
    onChange(
      'guide_mode',
      // a single listed folder may hold one slot per subfolder; multi_control_folders reads both layouts
      nextTask.conditioning === 'frames' ? 'first_last_video_frames' : clean.length === 0 ? 'none' : 'multi_control_folders',
    );
    onChange('guide_folder', clean.join(','));
  };

  const chooseTask = (next: Task) => {
    setTaskId(next.id);
    write(target, refs, next);
  };

  const choosePromptSource = (path: string) => {
    onChange('source_uri', path);
    onChange('modality', 'text');
  };

  /** Reads a folder's subfolders: target* (or the first) becomes the target, the others references in name order. */
  const fillFrom = async (root: string) => {
    setScanning(true);
    setNote(null);
    try {
      const res = await fetch(browseUrl(toRel(root), { only: 'dirs', limit: 5000 }));
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
      const found = (body.dirs as { name: string; rel_path: string }[]).map((d) => ({ name: d.name, path: toWorkspace(d.rel_path) }));
      // a masks folder holds loss masks for a Masked Loss node, never a reference
      const masks = found.find((d) => /^masks?$/i.test(d.name));
      const dirs = found.filter((d) => d !== masks);
      if (!dirs.length) {
        setNote(t('layout.no_subfolders'));
        return;
      }
      const chosen = dirs.find((d) => /^targets?$/i.test(d.name)) ?? dirs[0];
      const rest = dirs.filter((d) => d !== chosen).map((d) => d.path);
      const nextTask = task.conditioning === 'folders' ? task : TASKS.find((x) => x.id === (task.modality === 'video' ? 'r2v' : 'r2i'))!;
      setTaskId(nextTask.id);
      write(chosen.path, rest, nextTask);
      if (masks) {
        onChange('mask_source', 'mask_folder');
        onChange('mask_folder', masks.path);
      }
      setNote(t('layout.filled', { count: rest.length }) + (masks ? ` ${t('layout.masks_found', { folder: masks.name })}` : ''));
    } catch (err) {
      setNote((err as Error).message);
    } finally {
      setScanning(false);
    }
  };

  // every input is "Input N"; MiniMax-H3 also names them in captions (Picture N, or <Picture N> <Video N> <Audio N>
  // per kind in video), shown beside it. Guide folders are never named.
  const naming = namingFor(family);
  const labels = useMemo(() => {
    const seen: Record<Kind, number> = { Picture: 0, Video: 0, Audio: 0 };
    let input = 0;
    return refs.map((p) => {
      if (task.modality === 'video' && isGuide(p)) return { label: t('layout.guide'), caption: '' };
      input += 1;
      const kind = info[p]?.kind ?? (task.modality === 'video' ? task.adds ?? 'Picture' : 'Picture');
      seen[kind] += 1;
      const caption = captionName(naming, kind, input, seen[kind]);
      return { label: t('layout.input', { n: input }), caption };
    });
  }, [refs, info, task, t, naming]);

  const setRef = (index: number, path: string) => write(target, refs.map((r, i) => (i === index ? path : r)));
  const removeRef = (index: number) => write(target, refs.filter((_, i) => i !== index));
  const moveRef = (index: number, by: number) => {
    const next = [...refs];
    const [item] = next.splice(index, 1);
    next.splice(index + by, 0, item);
    write(target, next);
  };

  const folderButton = (path: string, onPick: (p: string) => void) => {
    const found = info[path];
    return (
      <button
        type="button"
        onClick={() => pickFolder(path || './workspace/datasets', onPick)}
        className="flex-1 min-w-0 inline-flex items-center gap-1.5 rounded-lg bg-slate-950 border border-slate-700 hover:border-violet-400 px-2 py-1 text-left cursor-pointer"
        title={path || t('layout.choose')}
      >
        <FolderOpen className="w-3 h-3 shrink-0 text-violet-300" />
        <span className={`truncate text-[11px] font-mono ${path ? 'text-slate-200' : 'text-slate-500'}`}>{path ? lastName(path) : t('layout.choose')}</span>
        {found && (
          <span className={`ml-auto shrink-0 text-[9.5px] font-mono ${found.files || found.slots ? 'text-slate-500' : 'text-rose-300'}`}>
            {found.files || !found.slots ? t('layout.files', { count: found.files }) : t('layout.slots', { count: found.slots })}
          </span>
        )}
      </button>
    );
  };

  const [caption, setCaption] = useState(String(params.default_caption ?? ''));
  useEffect(() => setCaption(String(params.default_caption ?? '')), [params.default_caption]);
  const fixed = String(params.caption_mode ?? 'same_name_txt') === 'fixed_text';
  const [captionChoice, setCaptionChoice] = useState<'files' | 'missing' | 'all'>(fixed ? 'all' : caption ? 'missing' : 'files');
  const chooseCaptions = (choice: 'files' | 'missing' | 'all') => {
    setCaptionChoice(choice);
    onChange('caption_mode', choice === 'all' ? 'fixed_text' : 'same_name_txt');
    if (choice === 'files') {
      setCaption('');
      onChange('default_caption', '');
    }
  };

  const step = (n: number, title: string) => (
    <div className="flex items-center gap-2 text-[11px] font-semibold text-violet-200">
      <span className="w-4 h-4 rounded-full bg-violet-500/25 text-violet-200 text-[9.5px] flex items-center justify-center">{n}</span>
      {title}
    </div>
  );

  return (
    <div className="p-3 rounded-xl bg-violet-500/5 border border-violet-500/30 space-y-3.5">
      <div className="space-y-1.5">
        {step(1, t('layout.where'))}
        <div className="grid grid-cols-2 gap-1">
          {SOURCES.map((s) => (
            <button
              key={s.id}
              type="button"
              aria-pressed={source === s.id}
              onClick={() => onChange('source_type', s.id)}
              className={`px-1.5 py-1 rounded-md border text-[10.5px] cursor-pointer ${source === s.id ? 'border-violet-400 bg-violet-500/20 text-white' : 'border-slate-700 text-slate-400 hover:text-slate-200'}`}
            >
              {t(s.key)}
            </button>
          ))}
        </div>
        {source === 'local_folder' && (
          <div className="flex items-center gap-1.5 pt-0.5">
            <span className="text-[10px] text-slate-500 shrink-0">{t('layout.or_upload')}</span>
            <input
              id="layout-upload-name"
              value={upload.name}
              onChange={(e) => upload.setName(e.target.value)}
              placeholder="dataset_name"
              className="flex-1 min-w-0 rounded-md bg-slate-950 border border-slate-700 px-1.5 py-0.5 text-[10.5px] font-mono text-slate-200"
              aria-label={t('layout.upload_name')}
            />
            <button
              type="button"
              disabled={upload.busy}
              onClick={upload.start}
              className="shrink-0 inline-flex items-center gap-1 px-2 py-0.5 rounded-md border border-violet-500/50 text-[10.5px] text-violet-200 hover:bg-violet-500/15 cursor-pointer disabled:opacity-50"
            >
              <Upload className="w-3 h-3" />
              {upload.busy ? t('fm.uploading') : t('layout.upload')}
            </button>
          </div>
        )}
        {source === 'local_folder' && upload.status && <div className="text-[10px] font-mono text-violet-200 break-all">{upload.status}</div>}
        {source === 'huggingface' && (
          <input
            id="layout-hf"
            value={target}
            onChange={(e) => onChange('source_uri', e.target.value)}
            placeholder="user/dataset-name"
            className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 text-[11px] font-mono text-slate-200"
            aria-label={t('layout.source_hf')}
          />
        )}
        {source === 'zip_archive' && (
          <p className="text-[10.5px] text-amber-300">{t('layout.zip_legacy')}</p>
        )}
      </div>

      {referring ? (
        <div className="space-y-1.5">
          {step(2, t('layout.referring'))}
          {source === 'local_folder' && (
            <div className="flex items-center gap-1.5">{folderButton(target, (p) => onChange('source_uri', p))}</div>
          )}
          <p className="text-[10.5px] text-slate-400">
            {t(source === 'huggingface' ? 'layout.referring_help_hf' : 'layout.referring_help_local')}
          </p>
        </div>
      ) : calibration ? (
        <div className="space-y-1.5">
          {step(2, t('layout.calibration'))}
          <p className="text-[11px] font-medium text-violet-200">
            {t(calibration.vision ? 'layout.calibration_multimodal' : 'layout.calibration_text')}
          </p>
          <p className="text-[10.5px] text-slate-400">{t('layout.calibration_prompts')}</p>
          {source === 'local_folder' && (
            <div className="flex items-center gap-1.5">
              {folderButton(target, choosePromptSource)}
              <button type="button" className="shrink-0 rounded border border-slate-700 px-2 py-1 text-[10px] text-violet-200"
                onClick={() => pickFolder('./workspace/datasets', choosePromptSource, 'file')}>
                {t('layout.calibration_choose_file')}
              </button>
            </div>
          )}
          {calibration.vision && (
            <div className="space-y-1.5 pt-1.5">
              {step(3, t('layout.calibration_vision'))}
              {calibration.vision.folder ? (
                <div className="flex items-center gap-2">
                  {folderButton(calibration.vision.folder, calibration.vision.onChange)}
                  <button type="button" className="text-[10px] text-violet-200 underline"
                    onClick={() => calibration.vision?.onChange('')}>
                    {t('layout.calibration_use_dataset')}
                  </button>
                </div>
              ) : (
                <button type="button" className="rounded border border-slate-700 px-2 py-1 text-[10px] text-violet-200"
                  onClick={() => pickFolder('./workspace/datasets', calibration.vision!.onChange)}>
                  {t('layout.calibration_override_folder')}
                </button>
              )}
              <p className="text-[10.5px] text-slate-400">{t('layout.calibration_vision_help')}</p>
            </div>
          )}
        </div>
      ) : <div className="space-y-1.5">
        {step(2, t('layout.task'))}
        <div className="flex flex-wrap gap-1">
          {TASKS.map((x) => (
            <button
              key={x.id}
              type="button"
              aria-pressed={shownTask.id === x.id}
              onClick={() => { if (x.id !== shownTask.id) chooseTask(x); }}
              className={`px-2 py-0.5 rounded-full border text-[10.5px] font-mono cursor-pointer ${shownTask.id === x.id ? 'border-violet-400 bg-violet-500/20 text-white' : 'border-slate-700 text-slate-400 hover:text-slate-200'}`}
            >
              {x.label}
            </button>
          ))}
        </div>
        <p className="text-[10.5px] text-slate-300">{made ? t('layout.made_task', { task: shownTask.label }) : t(`layout.task_${task.id}`)}</p>
        <p className="text-[10px] text-slate-500">{shownTask.models}</p>
      </div>}

      {!calibration && source === 'local_folder' && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            {step(3, t('layout.folders'))}
            {task.conditioning === 'folders' && (
              <button
                type="button"
                disabled={scanning}
                onClick={() => pickFolder(fillStart, (root) => void fillFrom(root))}
                className="inline-flex items-center gap-1 text-[10.5px] text-violet-300 hover:text-violet-100 cursor-pointer disabled:opacity-50"
                title={t('layout.fill_hint')}
              >
                {scanning && <Loader2 className="w-3 h-3 animate-spin" />}
                {t('layout.fill')}
              </button>
            )}
          </div>
          {note && <div className="text-[10.5px] text-violet-200">{note}</div>}
          <div className="flex items-center gap-1.5">
            <span className="w-[74px] shrink-0 text-[10.5px] font-mono text-violet-200">{t('layout.target')}</span>
            {folderButton(target, (p) => write(p, refs))}
          </div>
          {targetInfo && targetInfo.pictures > 0 && targetInfo.videos > 0 && task.modality === 'video' && (
            <p className="text-[10.5px] text-emerald-300">{t('layout.mixed_note', { videos: targetInfo.videos, pictures: targetInfo.pictures })}</p>
          )}
          {targetInfo && targetInfo.videos > 0 && task.modality === 'image' && (
            <p className="text-[10.5px] text-amber-300">{t('layout.videos_in_image', { count: targetInfo.videos })}</p>
          )}
          {task.conditioning === 'frames' && <p className="text-[10.5px] text-slate-400">{t('layout.frames_note')}</p>}
          {task.conditioning === 'folders' &&
            refs.map((path, i) => (
              <div key={`${path}-${i}`} className="flex items-center gap-1.5">
                <span className="w-[74px] shrink-0 flex flex-col leading-tight" title={labels[i].caption ? t('layout.caption_name', { name: labels[i].caption }) : undefined}>
                  <span className="text-[10.5px] font-mono text-violet-200 truncate">{labels[i].label}</span>
                  {labels[i].caption && <span className="text-[9px] font-mono text-slate-500 truncate">{labels[i].caption}</span>}
                </span>
                {folderButton(path, (p) => setRef(i, p))}
                <div className="flex items-center shrink-0">
                  <button type="button" disabled={i === 0} onClick={() => moveRef(i, -1)} className="p-1 text-slate-400 hover:text-white disabled:opacity-30 cursor-pointer" aria-label={t('layout.up')}>
                    <ArrowUp className="w-3 h-3" />
                  </button>
                  <button type="button" disabled={i === refs.length - 1} onClick={() => moveRef(i, 1)} className="p-1 text-slate-400 hover:text-white disabled:opacity-30 cursor-pointer" aria-label={t('layout.down')}>
                    <ArrowDown className="w-3 h-3" />
                  </button>
                  <button type="button" onClick={() => removeRef(i)} className="p-1 text-slate-400 hover:text-rose-300 cursor-pointer" aria-label={t('layout.remove')}>
                    <X className="w-3 h-3" />
                  </button>
                </div>
              </div>
            ))}
          {additions.map((node) => (
            <div key={node.nodeId} className="flex items-center gap-1.5">
              <span className="w-[74px] shrink-0 text-[10.5px] font-mono text-violet-200">{t(`layout.made_${node.adds}`)}</span>
              <button type="button" onClick={() => onOpenNode?.(node.nodeId)}
                className="flex-1 min-w-0 rounded-lg border border-cyan-500/30 bg-cyan-500/5 hover:border-cyan-400 px-2 py-1 text-left text-[11px] text-cyan-200 cursor-pointer truncate">
                {t('layout.made_by', { node: tNodeTitle(node.type, node.title) })}
              </button>
            </div>
          ))}
          {task.conditioning === 'folders' && (
            <button
              type="button"
              onClick={() => pickFolder(target || './workspace/datasets', (p) => write(target, [...refs, p]))}
              className="w-full inline-flex items-center justify-center gap-1 rounded-lg border border-dashed border-violet-500/40 hover:border-violet-400 py-1 text-[11px] text-violet-200 cursor-pointer"
            >
              <Plus className="w-3 h-3" />
              {t(`layout.add_${task.id === 'v2v' ? 'guide' : task.id === 'a2v' ? 'audio' : 'ref'}`)}
            </button>
          )}
          {task.conditioning === 'folders' && <p className="text-[10px] text-slate-500">{t(task.id === 'v2v' ? 'layout.guide_note' : 'layout.pairing_note')}</p>}
          {task.conditioning === 'folders' && <p className="text-[10px] text-slate-500">{t(`layout.naming_${naming}`)}</p>}
        </div>
      )}

      {!calibration && !referring && <div className="space-y-1.5">
        {step(source === 'local_folder' ? 4 : 3, t('layout.captions'))}
        {(['files', 'missing', 'all'] as const).map((choice) => (
          <label key={choice} className="flex items-start gap-2 text-[11px] text-slate-300 cursor-pointer">
            <input type="radio" name="layout-captions" checked={captionChoice === choice} onChange={() => chooseCaptions(choice)} className="mt-0.5 accent-violet-500" />
            <span>{t(`layout.captions_${choice}`)}</span>
          </label>
        ))}
        {captionChoice !== 'files' && (
          <textarea
            id="layout-caption"
            value={caption}
            onChange={(e) => setCaption(e.target.value)}
            onBlur={() => onChange('default_caption', caption.trim())}
            rows={2}
            placeholder={t('layout.caption_placeholder')}
            className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 text-[11px] text-slate-200"
          />
        )}
      </div>}

      <button type="button" onClick={onToggleFields} className="text-[10px] text-slate-500 hover:text-slate-300 cursor-pointer">
        {showingFields ? t('layout.hide_fields') : t('layout.show_fields')}
      </button>
    </div>
  );
}
