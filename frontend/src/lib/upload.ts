/** Chunked uploads into the workspace (16 MB parts stay under reverse-proxy body limits). */
const CHUNK_SIZE = 16 * 1024 * 1024;

export interface UploadOptions {
  extractZip?: boolean;
  onBytes?: (bytes: number) => void;
}

/** Uploads one file into `targetDir` (relative to the workspace) and returns its `./workspace/...` path. */
export async function uploadFile(file: File, targetDir: string, options: UploadOptions = {}): Promise<string> {
  const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));
  const uploadId = `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
  let saved = '';
  for (let index = 0; index < totalChunks; index++) {
    const start = index * CHUNK_SIZE;
    const end = Math.min(file.size, start + CHUNK_SIZE);
    const form = new FormData();
    form.append('upload_id', uploadId);
    form.append('target_dir', targetDir);
    form.append('filename', file.name);
    form.append('chunk_index', String(index));
    form.append('total_chunks', String(totalChunks));
    form.append('extract_zip', String(Boolean(options.extractZip)));
    form.append('chunk', file.slice(start, end), file.name);
    const res = await fetch('/api/fs/upload-chunk', { method: 'POST', body: form });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `Upload failed (HTTP ${res.status})`);
    saved = body.saved?.[0]?.workspace_path ?? saved;
    options.onBytes?.(end - start);
  }
  return saved;
}
