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
  const isHealthy = health?.status === 'healthy';

  return (
    <header className="sticky top-0 z-30 w-full border-b border-stone-200/80 bg-stone-50/90 backdrop-blur-md dark:border-stone-800/80 dark:bg-stone-950/90 transition-colors">
      <div className="mx-auto flex h-14 max-w-5xl items-center justify-between px-4 sm:px-6">
        {/* Left: Brand + Status Dot */}
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <span className="font-serif text-lg font-bold tracking-tight text-stone-950 dark:text-white">
              CareerPilot
            </span>

            {/* Quiet API Status Dot */}
            <div
              className="flex items-center gap-1.5"
              title={
                isHealthy
                  ? 'API Online • BGE-M3 + Qdrant + Pandas'
                  : health?.error || 'Connecting to backend...'
              }
            >
              <span
                aria-label={isHealthy ? 'API Online' : 'API Offline'}
                className={`h-2 w-2 rounded-full ${
                  isHealthy ? 'bg-emerald-500' : 'bg-amber-500 animate-pulse'
                }`}
              />
              <span className="sr-only">{isHealthy ? 'API Online' : 'API Offline'}</span>
            </div>
          </div>
        </div>

        {/* Center: Underlined Tabs */}
        <nav className="flex items-center gap-1 sm:gap-6 -mb-[1px] overflow-x-auto scrollbar-none" aria-label="Main Navigation">
          <button
            type="button"
            onClick={() => onSelectTab('chat')}
            className={`border-b-2 py-3.5 px-2 text-xs sm:text-sm whitespace-nowrap transition-colors ${
              activeTab === 'chat'
                ? 'border-accent font-semibold text-stone-950 dark:border-accent dark:text-stone-50'
                : 'border-transparent font-medium text-stone-500 hover:text-stone-800 dark:text-stone-400 dark:hover:text-stone-200'
            }`}
          >
            <span className="hidden sm:inline">Job Q&A</span>
            <span className="sm:hidden inline">Q&A</span>
          </button>

          <button
            type="button"
            onClick={() => onSelectTab('resume')}
            className={`border-b-2 py-3.5 px-2 text-xs sm:text-sm whitespace-nowrap transition-colors ${
              activeTab === 'resume'
                ? 'border-accent font-semibold text-stone-950 dark:border-accent dark:text-stone-50'
                : 'border-transparent font-medium text-stone-500 hover:text-stone-800 dark:text-stone-400 dark:hover:text-stone-200'
            }`}
          >
            <span className="hidden sm:inline">Resume Gap Analysis</span>
            <span className="sm:hidden inline">Resume Gap</span>
          </button>

          <button
            type="button"
            onClick={() => onSelectTab('analytics')}
            className={`border-b-2 py-3.5 px-2 text-xs sm:text-sm whitespace-nowrap transition-colors ${
              activeTab === 'analytics'
                ? 'border-accent font-semibold text-stone-950 dark:border-accent dark:text-stone-50'
                : 'border-transparent font-medium text-stone-500 hover:text-stone-800 dark:text-stone-400 dark:hover:text-stone-200'
            }`}
          >
            <span className="hidden sm:inline">Market Analytics</span>
            <span className="sm:hidden inline">Analytics</span>
          </button>
        </nav>

        {/* Right: Actions */}
        <div className="flex items-center gap-1 sm:gap-2 text-xs font-mono text-stone-500 dark:text-stone-400 shrink-0">
          <button
            type="button"
            onClick={onOpenEval}
            title="View empirical IR & CV evaluation metrics"
            className="hidden sm:inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs hover:text-stone-900 dark:hover:text-stone-100 transition-colors"
          >
            <BarChart2 className="h-3.5 w-3.5 text-stone-400" />
            <span>Benchmarks</span>
          </button>

          <button
            type="button"
            onClick={onClearHistory}
            title="Clear chat history"
            className="flex items-center gap-1 rounded p-1 sm:px-2 sm:py-1 hover:text-stone-900 dark:hover:text-stone-100 transition-colors"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Clear</span>
          </button>

          <button
            type="button"
            onClick={onToggleTheme}
            title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            aria-label="Toggle theme"
            className="flex h-7 w-7 items-center justify-center rounded text-stone-500 hover:text-stone-900 dark:text-stone-400 dark:hover:text-stone-100 transition-colors"
          >
            {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </div>
    </header>
  );
};
