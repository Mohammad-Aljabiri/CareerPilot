import React from 'react';
import { Info } from 'lucide-react';

interface FooterProps {
  onOpenEval?: () => void;
  indexedJobs?: number;
  indexedChunks?: number;
}

export const Footer: React.FC<FooterProps> = ({
  onOpenEval,
  indexedJobs = 6804,
  indexedChunks = 35963,
}) => {
  return (
    <footer className="w-full border-t border-stone-200/70 bg-stone-50/50 py-3.5 text-center text-xs text-stone-500 dark:border-stone-800/70 dark:bg-stone-950/50 dark:text-stone-400">
      <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-3 px-4 sm:px-6">
        <div className="flex items-center gap-1.5 text-[11px] font-mono text-stone-400 dark:text-stone-500">
          <Info className="h-3 w-3 shrink-0" />
          <span>
            2023–2024 Historical Tech Snapshot ({indexedJobs.toLocaleString()} jobs,{' '}
            {indexedChunks.toLocaleString()} indexed chunks) • Market dynamics & hiring standards have evolved
          </span>
        </div>

        <div className="flex items-center gap-4 text-[11px] font-mono text-stone-400 dark:text-stone-500">
          <span>Tri-Modal: Pandas • Vector RAG • CV Matcher</span>
          {onOpenEval && (
            <button
              type="button"
              onClick={onOpenEval}
              className="hover:text-stone-700 dark:hover:text-stone-300 underline underline-offset-2"
            >
              Benchmark Metrics
            </button>
          )}
        </div>
      </div>
    </footer>
  );
};
