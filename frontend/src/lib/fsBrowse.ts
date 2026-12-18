import { useEffect, useRef } from 'react';

/** How many folders + files one request brings; the next ones load as the list is scrolled. */
export const BROWSE_PAGE = 500;

export interface BrowsePageQuery {
  offset?: number;
  limit?: number;
  q?: string;
  sort?: 'name' | 'size' | 'date';
  order?: 'asc' | 'desc';
  only?: 'dirs' | 'files';
}

/** Fields every /api/fs/browse answer carries for paging. */
export interface BrowsePaging {
  total_dirs?: number;
  total_files?: number;
  counts?: { dirs: number; files: number; images: number; videos: number; audio: number; captions: number };
  offset?: number;
  next_offset?: number | null;
}

export function browseUrl(path: string, query: BrowsePageQuery = {}): string {
  const params = new URLSearchParams({ path });
  params.set('limit', String(query.limit ?? BROWSE_PAGE));
  if (query.offset) params.set('offset', String(query.offset));
  if (query.q?.trim()) params.set('q', query.q.trim());
  if (query.sort && query.sort !== 'name') params.set('sort', query.sort);
  if (query.order === 'desc') params.set('order', 'desc');
  if (query.only) params.set('only', query.only);
  return `/api/fs/browse?${params.toString()}`;
}

/** The listing so far with the next page added to it. */
export function appendPage<T extends { dirs: unknown[]; files: unknown[] } & BrowsePaging>(current: T, next: T): T {
  return { ...next, dirs: [...current.dirs, ...next.dirs], files: [...current.files, ...next.files] };
}

/** Calls `onVisible` when the returned element scrolls into view (the end of a list), while `enabled`; `loaded` (how
 * many entries are shown) re-arms it, so a page that still leaves the end in view asks for the next one. */
export function useLoadMoreSentinel(onVisible: () => void, enabled: boolean, loaded: number) {
  const ref = useRef<HTMLDivElement | null>(null);
  const callback = useRef(onVisible);
  callback.current = onVisible;
  useEffect(() => {
    const node = ref.current;
    if (!node || !enabled) return;
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) callback.current();
    }, { rootMargin: '400px' });
    observer.observe(node);
    return () => observer.disconnect();
  }, [enabled, loaded]);
  return ref;
}

/** A small WebP of a picture (or a video's first frame) for list thumbnails, instead of the full file. */
export function thumbUrl(workspacePath: string, size: number): string {
  return `/api/dataset/image?path=${encodeURIComponent(workspacePath)}&max_size=${size}`;
}

/** When no thumbnail can be made (a GIF, an SVG), show the file itself, once. */
export function thumbFallback(img: HTMLImageElement, relPath: string) {
  if (img.dataset.full) return;
  img.dataset.full = '1';
  img.src = `/api/fs/preview?path=${encodeURIComponent(relPath)}`;
}
