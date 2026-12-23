import React from 'react';
import { Sun, Moon, RotateCcw, BarChart2 } from 'lucide-react';
import type { HealthResponse } from '../types';

export type ActiveTab = 'chat' | 'resume' | 'analytics';

interface HeaderProps {
  health: HealthResponse | null;
  theme: 'light' | 'dark';
  onToggleTheme: () => void;
  onClearHistory: () => void;
  onOpenEval: () => void;
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
}

export const Header: React.FC<HeaderProps> = ({
  health,
  theme,
  onToggleTheme,
  onClearHistory,
  onOpenEval,
  activeTab,
  onSelectTab,
}) => {
  const isOffline = health?.mode === 'offline' || health?.offline_mode === true;
  const showModePill = health?.mode === 'online' || health?.mode === 'offline';

  return (
    <header className="sticky top-0 z-30 w-full border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)]/90 backdrop-blur-md transition-colors">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-3 px-4 sm:px-6">
        {/* Left: Editorial Wordmark + subtle runtime mode indicator */}
        <div className="flex items-center gap-2.5 shrink-0">
          <span className="font-editorial text-xl font-medium tracking-tight text-[var(--text-primary)]">
            CareerPilot
          </span>
          {showModePill && (
            <span
              title={
                isOffline
                  ? 'Offline mode: hybrid search + reranker only (explicit user filters still apply)'
                  : 'Online mode: LLM tool calling & synthesis active'
              }
              className={`hidden sm:inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-medium leading-none ${
                isOffline
                  ? 'border-[var(--amber-border)] bg-[var(--amber-bg)] text-[var(--amber-text)]'
                  : 'border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[var(--text-muted)]'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  isOffline ? 'bg-amber-500' : 'bg-[#10B981]'
                }`}
              />
              {isOffline ? 'Offline' : 'Online'}
            </span>
          )}
        </div>

        {/* Center: Segmented Tabs with Crisp Terracotta Indicator */}
        <nav
          className="inline-flex items-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-0.5 overflow-x-auto scrollbar-none"
          aria-label="Main Navigation"
        >
          <button
            type="button"
            onClick={() => onSelectTab('chat')}
            className={`relative rounded-md border px-3 py-1 text-xs sm:text-[13px] font-medium whitespace-nowrap transition-colors ${
              activeTab === 'chat'
                ? 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)]'
                : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
            }`}
          >
            <span className="hidden sm:inline">Job Q&amp;A</span>
            <span className="sm:hidden inline">Q&amp;A</span>
            {activeTab === 'chat' && (
              <span className="absolute inset-x-3 bottom-0 h-[2px] rounded-full bg-[var(--accent)]" />
            )}
          </button>

          <button
            type="button"
            onClick={() => onSelectTab('resume')}
            className={`relative rounded-md border px-3 py-1 text-xs sm:text-[13px] font-medium whitespace-nowrap transition-colors ${
              activeTab === 'resume'
                ? 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)]'
                : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
            }`}
          >
            <span className="hidden sm:inline">Resume Gap Analysis</span>
            <span className="sm:hidden inline">Resume Gap</span>
            {activeTab === 'resume' && (
              <span className="absolute inset-x-3 bottom-0 h-[2px] rounded-full bg-[var(--accent)]" />
            )}
          </button>

          <button
            type="button"
            onClick={() => onSelectTab('analytics')}
            className={`relative rounded-md border px-3 py-1 text-xs sm:text-[13px] font-medium whitespace-nowrap transition-colors ${
              activeTab === 'analytics'
                ? 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)]'
                : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
            }`}
          >
            <span className="hidden sm:inline">Market Analytics</span>
            <span className="sm:hidden inline">Analytics</span>
            {activeTab === 'analytics' && (
              <span className="absolute inset-x-3 bottom-0 h-[2px] rounded-full bg-[var(--accent)]" />
            )}
          </button>
        </nav>

        {/* Right: Quiet Controls */}
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={onOpenEval}
            title="View empirical IR & CV evaluation metrics"
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-muted)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)] transition-colors"
          >
            <BarChart2 className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Benchmarks</span>
          </button>

          <button
            type="button"
            onClick={onClearHistory}
            title="Clear chat history"
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] px-2 py-1.5 sm:px-2.5 text-xs font-medium text-[var(--text-muted)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)] transition-colors"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Clear</span>
          </button>

          <button
            type="button"
            onClick={onToggleTheme}
            title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            aria-label="Toggle theme"
            className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-[var(--border-hairline)] text-[var(--text-muted)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)] transition-colors"
          >
            {theme === 'dark' ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          </button>
        </div>
      </div>
    </header>
  );
};
