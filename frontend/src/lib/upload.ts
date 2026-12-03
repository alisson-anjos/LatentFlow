import { SESSION_EXPIRED } from './http';

/** Chunked uploads into the workspace (16 MB parts stay under reverse-proxy body limits). */
const CHUNK_SIZE = 16 * 1024 * 1024;

export interface UploadOptions {
  extractZip?: boolean;
  /** bytes sent since the last call, while each part travels */
  onBytes?: (bytes: number) => void;
  /** the last part arrived; the server is now assembling (and extracting a zip) */
  onServerWork?: () => void;
  onDone?: (result: { target: string; extracted: number }) => void;
}

interface ChunkReply {
  detail?: string;
  saved?: { workspace_path?: string }[];
  target_workspace_path?: string;
  extracted_count?: number;
}

/** One part with XMLHttpRequest, which (unlike fetch) reports upload progress. */
function sendChunk(form: FormData, onBytes: (bytes: number) => void, onServerWork?: () => void): Promise<ChunkReply> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    let reported = 0;
    request.open('POST', '/api/fs/upload-chunk');
    request.upload.onprogress = (event) => {
      if (!event.lengthComputable) return;
      onBytes(event.loaded - reported);
      reported = event.loaded;
    };
    request.upload.onload = () => onServerWork?.();
    request.onload = () => {
      let body: ChunkReply = {};
      try {
        body = JSON.parse(request.responseText || '{}');
      } catch {
        body = {};
      }
      if (request.status === 401) window.dispatchEvent(new Event(SESSION_EXPIRED));
      if (request.status >= 200 && request.status < 300) resolve(body);
      else reject(new Error(body.detail || `Upload failed (HTTP ${request.status})`));
    };
    request.onerror = () => reject(new Error('Upload network error.'));
    request.send(form);
  });
}

/** Uploads one file into `targetDir` (relative to the workspace) and returns its `./workspace/...` path. */
export async function uploadFile(file: File, targetDir: string, options: UploadOptions = {}): Promise<string> {
  const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));
  const uploadId = `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
  let saved = '';
  let target = '';
  let extracted = 0;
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
    const last = index === totalChunks - 1;
    const body = await sendChunk(form, (bytes) => options.onBytes?.(bytes), last ? options.onServerWork : undefined);
    saved = body.saved?.[0]?.workspace_path ?? saved;
    target = body.target_workspace_path ?? target;
    extracted = body.extracted_count ?? extracted;
  }
  options.onDone?.({ target, extracted });
  return saved || target;
}
