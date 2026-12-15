import React, { useState } from 'react';
import { Info, X } from 'lucide-react';

interface MarketNoticeBannerProps {
  indexedJobs?: number;
  indexedChunks?: number;
}

export const MarketNoticeBanner: React.FC<MarketNoticeBannerProps> = ({
  indexedJobs = 6804,
  indexedChunks = 35963,
}) => {
  const [isDismissed, setIsDismissed] = useState<boolean>(() => {
    return localStorage.getItem('careerpilot_disclaimer_dismissed') === 'true';
  });

  if (isDismissed) return null;

  const handleDismiss = () => {
    setIsDismissed(true);
    localStorage.setItem('careerpilot_disclaimer_dismissed', 'true');
  };

  return (
    <div
      role="region"
      aria-label="Dataset historical notice"
      className="w-full border-b border-stone-200/70 bg-stone-100/70 py-2 px-4 text-stone-600 backdrop-blur-xs transition-colors dark:border-stone-800/70 dark:bg-stone-900/40 dark:text-stone-400"
    >
      <div className="mx-auto flex max-w-5xl items-center justify-between gap-3 text-[11px] sm:text-xs">
        <div className="flex items-center gap-2 leading-relaxed">
          <Info className="h-3.5 w-3.5 shrink-0 text-stone-500 dark:text-stone-400" />
          <span>
            <strong className="font-semibold text-stone-800 dark:text-stone-200">
              Historical Market Snapshot:
            </strong>{' '}
            Postings reflect a 2023–2024 hiring archive ({indexedJobs.toLocaleString()} jobs,{' '}
            {indexedChunks.toLocaleString()} indexed chunks). Because tech hiring bars, compensation, and AI tooling demand have evolved significantly, treat these citations as an analytical baseline rather than active job openings.
          </span>
        </div>

        <button
          type="button"
          onClick={handleDismiss}
          className="shrink-0 rounded p-1 text-stone-400 hover:bg-stone-200/50 hover:text-stone-700 dark:hover:bg-stone-800/60 dark:hover:text-stone-200 transition-colors"
          title="Dismiss notice"
          aria-label="Dismiss notice"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
};
