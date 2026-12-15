import React, { useEffect, useRef } from 'react';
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
    <section
      ref={containerRef}
      aria-label="Cited jobs"
      className={`flex flex-col space-y-2.5 ${className}`}
    >
      <div className="flex items-baseline justify-between border-b border-[var(--border-hairline)] pb-1.5">
        <h3 className="text-xs font-semibold tracking-tight text-[var(--text-primary)]">
          Cited jobs
        </h3>
        <span className="font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
          {citations.length} {citations.length === 1 ? 'posting' : 'postings'}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
        {citations.map((cite, idx) => (
          <CitationCard
            key={cite.chunk_id || `${cite.job_id}-${idx}`}
            citation={cite}
            index={idx}
            isHighlighted={highlightedCitation === idx + 1}
            onSelect={() => onSelectCitation(idx + 1)}
          />
        ))}
      </div>
    </section>
  );
};
