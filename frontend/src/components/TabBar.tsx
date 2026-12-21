import { ChevronDown, Plus, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useI18n } from '../i18n';

export interface TabSummary {
  id: string;
  name: string;
  isRunning: boolean;
  progressText?: string;
}

interface TabBarProps {
  tabs: TabSummary[];
  activeTabId: string;
  onSelectTab: (id: string) => void;
  onAddTab: () => void;
  onCloseTab: (id: string) => void;
  onCloseTabs?: (ids: string[]) => void;
  onRenameTab: (id: string, name: string) => void;
}

export function TabBar({
  tabs,
  activeTabId,
  onSelectTab,
  onAddTab,
  onCloseTab,
  onCloseTabs,
  onRenameTab,
}: TabBarProps) {
  const { t } = useI18n();
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState('');
  const [ctxMenu, setCtxMenu] = useState<{ tabId: string; x: number; y: number } | null>(null);
  const [actionsOpen, setActionsOpen] = useState(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!ctxMenu && !actionsOpen) return;
    const close = () => {
      setCtxMenu(null);
      setActionsOpen(false);
    };
    window.addEventListener('click', close);
    return () => window.removeEventListener('click', close);
  }, [ctxMenu, actionsOpen]);

  // a tab chosen elsewhere (the list, a pushed workflow) is scrolled into sight
  useEffect(() => {
    scrollRef.current?.querySelector('[data-active="true"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [activeTabId, tabs.length]);

  const commitRename = (id: string) => {
    const cleaned = draftName.trim();
    if (cleaned) onRenameTab(id, cleaned);
    setEditingId(null);
  };

  const closeBulk = (ids: string[]) => {
    if (ids.length === 0) return;
    if (onCloseTabs) {
      onCloseTabs(ids);
    } else {
      ids.forEach((id) => onCloseTab(id));
    }
    setCtxMenu(null);
    setActionsOpen(false);
  };

  const getTabsToRight = (refId: string) => {
    const idx = tabs.findIndex((t) => t.id === refId);
    if (idx < 0) return [];
    return tabs.slice(idx + 1).filter((t) => !t.isRunning).map((t) => t.id);
  };

  const getTabsToLeft = (refId: string) => {
    const idx = tabs.findIndex((t) => t.id === refId);
    if (idx <= 0) return [];
    return tabs.slice(0, idx).filter((t) => !t.isRunning).map((t) => t.id);
  };

  const getOtherTabs = (refId: string) => {
    return tabs.filter((t) => t.id !== refId && !t.isRunning).map((t) => t.id);
  };

  return (
    <div className="h-9 shrink-0 px-2 bg-[#0a0d14] border-b border-slate-800/80 flex items-center gap-1.5 z-20 relative select-none">
      {/* Scrollable Tabs Strip (strictly no vertical scrollbar; wheel scrolls horizontally) */}
      <div
        ref={scrollRef}
        onWheel={(e) => {
          if (scrollRef.current && Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
            scrollRef.current.scrollLeft += e.deltaY;
          }
        }}
        className="flex-1 min-w-0 h-full flex items-center gap-1 overflow-x-auto overflow-y-hidden [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
      >
        {tabs.map((tab) => {
          const active = tab.id === activeTabId;
          const isEditing = editingId === tab.id;
          return (
            <div
              key={tab.id}
              data-active={active}
              onClick={() => onSelectTab(tab.id)}
              onDoubleClick={(e) => {
                e.stopPropagation();
                setEditingId(tab.id);
                setDraftName(tab.name);
              }}
              onContextMenu={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setActionsOpen(false);
                setCtxMenu({ tabId: tab.id, x: Math.min(e.clientX, window.innerWidth - 210), y: e.clientY + 4 });
              }}
              title={`${tab.name}\n${t('menu.double_click_to_rename_right_click_for_tab_actions')}`}
              className={`group flex items-center gap-2 px-3 h-7 rounded-lg text-xs font-medium cursor-pointer transition-all shrink-0 max-w-[240px] border ${
                active
                  ? 'bg-[#131926] border-indigo-500/40 text-white shadow-sm'
                  : 'bg-transparent border-transparent text-slate-400 hover:bg-slate-900/80 hover:text-slate-200'
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  tab.isRunning ? 'bg-emerald-400 animate-pulse' : active ? 'bg-indigo-400' : 'bg-slate-600'
                }`}
              />
              {isEditing ? (
                <input
                  autoFocus
                  type="text"
                  value={draftName}
                  onChange={(e) => setDraftName(e.target.value)}
                  onClick={(e) => e.stopPropagation()}
                  onBlur={() => commitRename(tab.id)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') commitRename(tab.id);
                    else if (e.key === 'Escape') setEditingId(null);
                  }}
                  className="w-36 bg-slate-950 border border-indigo-400 rounded px-1.5 py-0.5 text-xs text-white focus:outline-none"
                />
              ) : (
                <span className="truncate">{tab.name}</span>
              )}
              {tab.progressText && (
                <span className="text-[10px] font-mono text-emerald-300 shrink-0">{tab.progressText}</span>
              )}
              {tabs.length > 1 && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onCloseTab(tab.id);
                  }}
                  className="p-0.5 rounded hover:bg-slate-700/80 text-slate-500 hover:text-white opacity-70 group-hover:opacity-100 cursor-pointer"
                  title={t('menu.close_tab')}
                >
                  <X className="w-3 h-3" />
                </button>
              )}
            </div>
          );
        })}
      </div>

      {/* Fixed Right Controls: + New Tab & Bulk Tab Cleanup Menu */}
      <div className="flex items-center gap-1 shrink-0 pl-1 border-l border-slate-800/80">
        <button
          type="button"
          onClick={onAddTab}
          className="flex items-center gap-1 px-2 h-7 rounded-lg text-[11px] font-medium text-slate-400 hover:text-white hover:bg-slate-900 transition-colors cursor-pointer shrink-0"
          title={t('menu.new_workflow_tab')}
        >
          <Plus className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">{t('tab.new_tab')}</span>
        </button>

        {tabs.length > 1 && (
          <div className="relative">
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setCtxMenu(null);
                setActionsOpen((v) => !v);
              }}
              className="flex items-center gap-1 px-2 h-7 rounded-lg text-[11px] font-medium text-slate-400 hover:text-white hover:bg-slate-900 border border-slate-800/80 cursor-pointer"
              title={t('menu.all_tabs_and_tab_cleanup')}
            >
              <span className="text-[10px] font-mono">{tabs.length}</span>
              <ChevronDown className="w-3 h-3" />
            </button>

            {actionsOpen && (
              <div
                onClick={(e) => e.stopPropagation()}
                className="lf-all-tabs absolute right-0 mt-1.5 w-96 max-w-[90vw] rounded-xl bg-[#0e131f]/98 border border-slate-700/80 shadow-2xl p-1 text-xs z-50 backdrop-blur-xl"
              >
                {/* every tab with its whole name: the strip above shortens long ones */}
                <div className="max-h-72 overflow-y-auto">
                  {tabs.map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => {
                        onSelectTab(tab.id);
                        setActionsOpen(false);
                      }}
                      className={`w-full flex items-start gap-2 text-left px-2.5 py-1.5 rounded-lg hover:bg-slate-800 cursor-pointer ${tab.id === activeTabId ? 'bg-indigo-500/20 text-white' : 'text-slate-300'}`}
                    >
                      <span className={`mt-1 w-2 h-2 rounded-full shrink-0 ${tab.isRunning ? 'bg-emerald-400 animate-pulse' : tab.id === activeTabId ? 'bg-indigo-400' : 'bg-slate-600'}`} />
                      <span className="min-w-0 break-words">{tab.name}</span>
                      {tab.progressText && <span className="ml-auto text-[10px] font-mono text-emerald-300 shrink-0">{tab.progressText}</span>}
                    </button>
                  ))}
                </div>
                <div className="my-1 border-t border-slate-800" />
                <button
                  type="button"
                  disabled={getOtherTabs(activeTabId).length === 0}
                  onClick={() => closeBulk(getOtherTabs(activeTabId))}
                  className="w-full text-left px-2.5 py-1.5 rounded-lg text-slate-200 hover:bg-slate-800 disabled:opacity-35 cursor-pointer"
                >
                  {t('menu.close_other_tabs')} ({getOtherTabs(activeTabId).length})
                </button>
                <button
                  type="button"
                  disabled={getTabsToRight(activeTabId).length === 0}
                  onClick={() => closeBulk(getTabsToRight(activeTabId))}
                  className="w-full text-left px-2.5 py-1.5 rounded-lg text-slate-200 hover:bg-slate-800 disabled:opacity-35 cursor-pointer"
                >
                  {t('menu.close_tabs_to_right')} ({getTabsToRight(activeTabId).length})
                </button>
                <button
                  type="button"
                  disabled={getTabsToLeft(activeTabId).length === 0}
                  onClick={() => closeBulk(getTabsToLeft(activeTabId))}
                  className="w-full text-left px-2.5 py-1.5 rounded-lg text-slate-200 hover:bg-slate-800 disabled:opacity-35 cursor-pointer"
                >
                  {t('menu.close_tabs_to_left')} ({getTabsToLeft(activeTabId).length})
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right-Click Context Menu on Any Tab */}
      {ctxMenu && (
        <div
          onClick={(e) => e.stopPropagation()}
          style={{ left: ctxMenu.x, top: ctxMenu.y }}
          className="fixed w-48 rounded-xl bg-[#0e131f]/98 border border-slate-700/80 shadow-2xl p-1 text-xs z-50 backdrop-blur-xl"
        >
          <button
            type="button"
            onClick={() => {
              const t = tabs.find((x) => x.id === ctxMenu.tabId);
              if (t) {
                setEditingId(t.id);
                setDraftName(t.name);
              }
              setCtxMenu(null);
            }}
            className="w-full text-left px-2.5 py-1.5 rounded-lg text-slate-200 hover:bg-slate-800 cursor-pointer"
          >
            {t('menu.rename_tab')}
          </button>
          <div className="my-1 border-t border-slate-800" />
          <button
            type="button"
            disabled={getOtherTabs(ctxMenu.tabId).length === 0}
            onClick={() => closeBulk(getOtherTabs(ctxMenu.tabId))}
            className="w-full text-left px-2.5 py-1.5 rounded-lg text-slate-200 hover:bg-slate-800 disabled:opacity-35 cursor-pointer"
          >
            {t('menu.close_other_tabs')} ({getOtherTabs(ctxMenu.tabId).length})
          </button>
          <button
            type="button"
            disabled={getTabsToRight(ctxMenu.tabId).length === 0}
            onClick={() => closeBulk(getTabsToRight(ctxMenu.tabId))}
            className="w-full text-left px-2.5 py-1.5 rounded-lg text-slate-200 hover:bg-slate-800 disabled:opacity-35 cursor-pointer"
          >
            {t('menu.close_tabs_to_right')} ({getTabsToRight(ctxMenu.tabId).length})
          </button>
          <button
            type="button"
            disabled={getTabsToLeft(ctxMenu.tabId).length === 0}
            onClick={() => closeBulk(getTabsToLeft(ctxMenu.tabId))}
            className="w-full text-left px-2.5 py-1.5 rounded-lg text-slate-200 hover:bg-slate-800 disabled:opacity-35 cursor-pointer"
          >
            {t('menu.close_tabs_to_left')} ({getTabsToLeft(ctxMenu.tabId).length})
          </button>
          {tabs.length > 1 && (
            <>
              <div className="my-1 border-t border-slate-800" />
              <button
                type="button"
                onClick={() => {
                  onCloseTab(ctxMenu.tabId);
                  setCtxMenu(null);
                }}
                className="w-full text-left px-2.5 py-1.5 rounded-lg text-rose-300 hover:bg-rose-500/20 cursor-pointer"
              >
                {t('menu.close_tab')}
              </button>
            </>
          )}
        </div>
      )}
    </div>
  );
}
