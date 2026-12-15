import React, { useState, useRef, useEffect } from 'react';
import { ExternalLink } from 'lucide-react';
import type { SourceCitation } from '../types';

interface CitationCardProps {
  citation: SourceCitation;
  index: number;
  isHighlighted?: boolean;
  onSelect?: () => void;
}

export const CitationCard: React.FC<CitationCardProps> = ({
  citation,
  index,
  isHighlighted = false,
  onSelect,
}) => {
  const [isExpanded, setIsExpanded] = useState(false);
  const [isTruncated, setIsTruncated] = useState(false);
  const excerptRef = useRef<HTMLParagraphElement>(null);
  const citationNumber = index + 1;

  useEffect(() => {
    const el = excerptRef.current;
    if (!el || isExpanded) return;
    const checkTruncation = () => {
      setIsTruncated(el.scrollHeight > el.clientHeight + 1);
    };
    checkTruncation();
    window.addEventListener('resize', checkTruncation);
    return () => window.removeEventListener('resize', checkTruncation);
  }, [citation.content, isExpanded]);

  const formatSalary = () => {
    const min = citation.min_salary ?? 0;
    const max = citation.max_salary ?? 0;
    if (min <= 0 && max <= 0) return null;
    const minK = Math.round(min / 1000);
    const maxK = Math.round(max / 1000);
    if (minK <= 0 && maxK <= 0) return null;
    const curr = citation.currency || 'USD';
    const period = citation.pay_period ? `/${citation.pay_period.toLowerCase()}` : '';
    if (minK > 0 && maxK > 0) {
      return `${curr} ${minK}k–${maxK}k${period}`;
    }
    const valK = maxK > 0 ? maxK : minK;
    return `${curr} ${valK}k${period}`;
  };

  const salaryStr = formatSalary();

  return (
    <div
      id={`source-card-${citationNumber}`}
      onClick={onSelect}
      className={`group relative rounded-lg border p-3 text-left transition-colors duration-150 ${
        isHighlighted
          ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
          : 'border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--accent-border)]'
      }`}
    >
      {/* Compact single top row: [index] + title on left, LinkedIn on right */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 flex-1 items-center gap-1.5">
          <span
            className={`flex h-4.5 w-4.5 shrink-0 items-center justify-center rounded font-mono text-[10px] font-medium tabular-nums transition-colors ${
              isHighlighted
                ? 'border border-[var(--accent)] bg-[var(--accent)] text-white dark:text-[#11100F]'
                : 'border border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[var(--accent)]'
            }`}
          >
            {citationNumber}
          </span>

          <h4 className="line-clamp-1 text-xs font-semibold text-[var(--text-primary)]">
            {citation.title}
          </h4>
        </div>

        {citation.job_posting_url && (
          <a
            href={citation.job_posting_url}
            target="_blank"
            rel="noopener noreferrer"
            title="View original posting on LinkedIn"
            onClick={(e) => e.stopPropagation()}
            className="inline-flex shrink-0 items-center gap-1 text-[11px] font-medium text-[var(--text-muted)] hover:text-[var(--accent)] transition-colors"
          >
            <span>LinkedIn</span>
            <ExternalLink className="h-3 w-3" />
          </a>
        )}
      </div>

      {/* Compact metadata line */}
      <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-[var(--text-muted)]">
        <span className="font-medium text-[var(--text-primary)]">
          {citation.company_name}
        </span>
        {citation.location && <span>{citation.location}</span>}
        {citation.work_type && <span>{citation.work_type}</span>}
        {citation.remote_allowed && (
          <span className="rounded bg-[var(--emerald-bg)] px-1.5 py-0.5 text-[10px] font-medium leading-none text-[var(--emerald-text)]">
            Remote
          </span>
        )}
        {salaryStr && (
          <span className="font-mono tabular-nums text-[var(--text-primary)]">
            {salaryStr}
          </span>
        )}
      </div>

      {/* Compact excerpt with inline Show more / Show less */}
      {citation.content && (
        <div className="mt-2">
          <p
            ref={excerptRef}
            className={`text-xs leading-snug text-stone-600 dark:text-stone-300 ${
              isExpanded ? '' : 'line-clamp-2'
            }`}
          >
            {citation.content}
          </p>

          {(isTruncated || isExpanded) && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setIsExpanded(!isExpanded);
              }}
              className="mt-1 text-[11px] font-medium text-[var(--text-muted)] hover:text-[var(--accent)] transition-colors"
            >
              {isExpanded ? 'Show less' : 'Show more'}
            </button>
          )}
        </div>
      )}
    </div>
  );
};
