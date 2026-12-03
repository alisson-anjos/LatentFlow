interface Info {
  kind?: string;
  image_url?: string | null;
  media_url?: string | null;
  caption?: string;
}

/** Shows or plays one dataset file according to its kind. */
export function ArtifactMedia({ info, path, name }: { info: Info | null; path: string; name: string }) {
  if (info?.kind === 'video' && info.media_url) {
    return <video src={info.media_url} poster={info.image_url ?? undefined} controls autoPlay loop muted className="max-h-full max-w-full rounded-lg" />;
  }
  if (info?.kind === 'audio' && info.media_url) return <audio src={info.media_url} controls className="w-full" />;
  if (info?.kind === 'text') {
    return <pre className="max-h-full w-full overflow-auto whitespace-pre-wrap text-xs text-slate-200">{info.caption}</pre>;
  }
  return (
    <img
      src={info?.image_url || `/api/dataset/image?path=${encodeURIComponent(path)}&max_size=768`}
      alt={name}
      className="max-h-full max-w-full object-contain rounded-lg"
    />
  );
}
