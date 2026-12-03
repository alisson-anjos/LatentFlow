import { beginTransfer } from './transfers';
/** Turns files dragged from the user's computer onto the canvas into an uploaded data source node. */
import { uploadFile } from './upload';

const IMAGE = /\.(png|jpe?g|webp|bmp)$/i;
const VIDEO = /\.(mp4|mov|webm|mkv|avi)$/i;
const TEXT = /\.(txt|md|json|jsonl|csv|ya?ml)$/i;
const ZIP = /\.zip$/i;

export interface DroppedFile {
  file: File;
  /** Folder of the file inside the dropped selection, '' at the top level. */
  dir: string;
}

export interface ImportedSource {
  nodeType: 'load_image' | 'load_video' | 'load_text' | 'dataset_loader';
  params: Record<string, unknown>;
  summary: string;
}

async function walk(entry: FileSystemEntry, dir: string, out: DroppedFile[]): Promise<void> {
  if (entry.isFile) {
    const file = await new Promise<File>((ok, fail) => (entry as FileSystemFileEntry).file(ok, fail));
    out.push({ file, dir });
    return;
  }
  const reader = (entry as FileSystemDirectoryEntry).createReader();
  const nested = dir ? `${dir}/${entry.name}` : entry.name;
  for (;;) {
    const batch = await new Promise<FileSystemEntry[]>((ok, fail) => reader.readEntries(ok, fail));
    if (!batch.length) return;
    for (const child of batch) await walk(child, nested, out);
  }
}

export function hasFiles(transfer: DataTransfer): boolean {
  return Array.from(transfer.types).includes('Files');
}

/** Must be called synchronously from the drop event: the browser empties the transfer afterwards. */
export function readDrop(transfer: DataTransfer): Promise<DroppedFile[]> {
  const entries = Array.from(transfer.items ?? [])
    .map((item) => item.webkitGetAsEntry?.())
    .filter((e): e is FileSystemEntry => Boolean(e));
  if (!entries.length) return Promise.resolve(Array.from(transfer.files).map((file) => ({ file, dir: '' })));
  const out: DroppedFile[] = [];
  return (async () => {
    // A single dropped folder becomes the dataset root itself.
    if (entries.length === 1 && entries[0].isDirectory) {
      await walk(entries[0], '', out);
      const prefix = entries[0].name;
      return out.map((f) => ({ ...f, dir: f.dir === prefix ? '' : f.dir.replace(`${prefix}/`, '') }));
    }
    for (const entry of entries) await walk(entry, '', out);
    return out;
  })();
}

const safeDir = (dir: string) => dir.split('/').map((p) => p.replace(/[^a-zA-Z0-9._-]+/g, '_')).filter((p) => p && p !== '..').join('/');

export async function importFiles(dropped: DroppedFile[]): Promise<ImportedSource> {
  const usable = dropped.filter(({ file }) => !file.name.startsWith('.') && [IMAGE, VIDEO, TEXT, ZIP].some((r) => r.test(file.name)));
  if (!usable.length) throw new Error('Nothing to import: drop images, videos, text files, a folder or a .zip.');
  if (usable.length > 1 && !usable.some(({ file }) => IMAGE.test(file.name) || VIDEO.test(file.name))) {
    throw new Error('Drop a single text file, or text files together with their images / videos.');
  }

  const root = `datasets/uploads/${new Date().toISOString().replace(/[-:T.Z]/g, '').slice(0, 14)}_${Math.random().toString(36).slice(2, 6)}`;
  const total = usable.reduce((sum, f) => sum + Math.max(1, f.file.size), 0);
  // the progress shows in the bar at the top of the canvas
  const transfer = beginTransfer(usable.length === 1 ? usable[0].file.name : `${usable.length} files`, total);
  const send = ({ file, dir }: DroppedFile) =>
    uploadFile(file, dir ? `${root}/${safeDir(dir)}` : root, { onBytes: transfer.advance });
  try {
    if (usable.length === 1 && ZIP.test(usable[0].file.name)) {
      // datasets are always folders: the zip is unpacked where it lands and the loader points at that folder
      const { file } = usable[0];
      const folder = await uploadFile(file, `${root}/${safeDir(file.name.replace(/\.zip$/i, ''))}`, {
        extractZip: true,
        onBytes: transfer.advance,
        onServerWork: transfer.extracting,
      });
      return { nodeType: 'dataset_loader', params: { source_type: 'local_folder', source_uri: folder, modality: 'mixed' }, summary: file.name };
    }
    if (usable.length === 1) {
      const { file } = usable[0];
      const path = await send(usable[0]);
      if (IMAGE.test(file.name)) return { nodeType: 'load_image', params: { image_path: path }, summary: file.name };
      if (VIDEO.test(file.name)) return { nodeType: 'load_video', params: { video_path: path }, summary: file.name };
      return { nodeType: 'load_text', params: { text_source: 'file_path', file_path: path }, summary: file.name };
    }
    for (const item of usable) await send(item);
  } finally {
    transfer.end();
  }
  const hasMetadata = usable.some(({ file, dir }) => !dir && file.name === 'metadata.jsonl');
  return {
    nodeType: 'dataset_loader',
    params: {
      source_type: 'local_folder',
      source_uri: `./workspace/${root}`,
      modality: 'mixed',
      ...(hasMetadata ? { caption_mode: 'metadata_json' } : {}),
    },
    summary: `${usable.length} files`,
  };
}
