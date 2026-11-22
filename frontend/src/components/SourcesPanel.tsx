import React, { useEffect, useRef } from 'react';
import { Layers } from 'lucide-react';
import type { SourceCitation } from '../types';
import { CitationCard } from './CitationCard';

interface SourcesPanelProps {
  citations: SourceCitation[];
  highlightedCitation: number | null;
  onSelectCitation: (index: number) => void;
  className?: string;
}

export const SourcesPanel: React.FC<SourcesPanelProps> = ({
  citations,
  highlightedCitation,
  onSelectCitation,
  className = '',
}) => {
  const containerRef = useRef<HTMLDivElement>(null);

  // Auto-scroll matching card into view when citation chip is clicked or hovered
  useEffect(() => {
    if (highlightedCitation && containerRef.current) {
      const targetCard = containerRef.current.querySelector(
        `#source-card-${highlightedCitation}`
      );
      if (targetCard) {
        targetCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }
  }, [highlightedCitation]);

  if (!citations || citations.length === 0) return null;

  return (
    <aside
      ref={containerRef}
      aria-label="Retrieved job postings"
      className={`flex flex-col gap-3 rounded-2xl border border-stone-200/80 bg-stone-50/70 p-4 dark:border-stone-800/80 dark:bg-stone-900/40 ${className}`}
    >
      <div className="flex items-center justify-between border-b border-stone-200/60 pb-2.5 dark:border-stone-800/60">
        <div className="flex items-center gap-2">
          <Layers className="h-3.5 w-3.5 text-stone-500 dark:text-stone-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-700 dark:text-stone-300">
            Retrieved Sources
          </h3>
        </div>
        <span className="rounded-full bg-stone-200/80 px-2 py-0.5 text-[11px] font-mono font-medium text-stone-700 dark:bg-stone-800 dark:text-stone-300">
          {citations.length} postings
        </span>
      </div>

      <div className="flex flex-col gap-2.5 max-h-[580px] overflow-y-auto pr-1">
        {citations.map((cite, idx) => (
          <CitationCard
            key={cite.id || cite.chunk_id || `${cite.job_id}-${idx}`}
            citation={cite}
            index={idx}
            isHighlighted={highlightedCitation === idx + 1}
            onSelect={() => onSelectCitation(idx + 1)}
          />
        ))}
      </div>
    </aside>
  );
};
