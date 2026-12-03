import { Fragment, type ReactNode } from 'react';

const TOKEN = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\(https?:\/\/[^\s)]+\)|https?:\/\/[^\s<>)\]]+)/g;

function inline(line: string): ReactNode[] {
  return line.split(TOKEN).map((part, index) => {
    if (part.startsWith('**') && part.endsWith('**')) return <strong key={index} className="text-white">{part.slice(2, -2)}</strong>;
    if (part.startsWith('`') && part.endsWith('`')) return <code key={index} className="px-1 rounded bg-slate-800 text-cyan-200 break-all">{part.slice(1, -1)}</code>;
    const named = /^\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)$/.exec(part);
    const url = named ? named[2] : /^https?:\/\//.test(part) ? part : null;
    if (url) return <a key={index} href={url} target="_blank" rel="noreferrer noopener" className="text-indigo-300 underline break-all">{named ? named[1] : part}</a>;
    return <Fragment key={index}>{part}</Fragment>;
  });
}

/** The little formatting answers use: code blocks, bold, inline code and links. Everything stays plain React text. */
export function RichText({ text }: { text: string }) {
  return (
    <div className="space-y-1 break-words">
      {text.split('```').map((block, index) =>
        index % 2 ? (
          <pre key={index} className="p-2 rounded-lg bg-slate-950 border border-slate-800 overflow-x-auto text-[10.5px]">{block.replace(/^\w*\n/, '')}</pre>
        ) : (
          block.split('\n').filter((line, i, all) => line.trim() || (i > 0 && i < all.length - 1)).map((line, i) => (
            <p key={`${index}-${i}`} className="min-h-[0.5em] whitespace-pre-wrap">{inline(line)}</p>
          ))
        ))}
    </div>
  );
}
