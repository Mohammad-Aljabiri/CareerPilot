import React, { useState } from 'react';
import { X } from 'lucide-react';

interface MarketNoticeBannerProps {
  indexedJobs?: number;
  indexedChunks?: number;
}

export const MarketNoticeBanner: React.FC<MarketNoticeBannerProps> = ({
  indexedJobs = 6804,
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
      className="w-full border-b border-[var(--amber-border)] bg-[var(--bg-surface)] py-1.5 px-4 text-[var(--text-muted)] transition-colors"
    >
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 text-xs">
        <p className="truncate">
          2023–2024 dataset (<span className="tabular-nums">{indexedJobs.toLocaleString()}</span> postings) — historical baseline for market trends, not active openings.
        </p>

        <button
          type="button"
          onClick={handleDismiss}
          className="shrink-0 rounded p-0.5 text-[var(--text-muted)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)] transition-colors"
          title="Dismiss notice"
          aria-label="Dismiss notice"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
};
