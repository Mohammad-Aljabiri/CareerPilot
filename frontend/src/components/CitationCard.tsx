import React, { useState } from 'react';
import { ExternalLink, ChevronDown, ChevronUp, MapPin } from 'lucide-react';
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
  const citationNumber = index + 1;

  // Format salary if available
  const hasSalary = citation.min_salary || citation.max_salary;
  const formatSalary = () => {
    if (!hasSalary) return null;
    const curr = citation.currency || 'USD';
    const period = citation.pay_period ? `/${citation.pay_period.toLowerCase()}` : '';
    if (citation.min_salary && citation.max_salary) {
      return `${curr} ${Math.round(citation.min_salary / 1000)}k–${Math.round(
        citation.max_salary / 1000
      )}k${period}`;
    }
    const val = citation.max_salary || citation.min_salary || 0;
    return `${curr} ${Math.round(val / 1000)}k${period}`;
  };

  const salaryStr = formatSalary();

  return (
    <div
      id={`source-card-${citationNumber}`}
      onClick={onSelect}
      className={`group relative rounded-xl border p-3.5 transition-all duration-200 text-left ${
        isHighlighted
          ? 'border-accent bg-accent/5 ring-2 ring-accent/30 shadow-xs dark:bg-accent/10 dark:ring-accent/40'
          : 'border-stone-200 bg-white hover:border-stone-300 hover:shadow-2xs dark:border-stone-800 dark:bg-stone-900/90 dark:hover:border-stone-700'
      }`}
    >
      <div className="flex items-start justify-between gap-2.5">
        <div className="flex items-start gap-2.5 min-w-0 flex-1">
          {/* Citation Number Tag */}
          <span
            className={`flex h-5 w-5 shrink-0 items-center justify-center rounded text-[11px] font-mono font-semibold transition-colors ${
              isHighlighted
                ? 'bg-accent text-white'
                : 'bg-stone-100 text-stone-700 group-hover:bg-accent group-hover:text-white dark:bg-stone-800 dark:text-stone-300'
            }`}
          >
            {citationNumber}
          </span>

          <div className="min-w-0 flex-1">
            <h4 className="text-[13px] font-semibold leading-snug tracking-tight text-stone-900 dark:text-stone-100 line-clamp-1">
              {citation.title}
            </h4>
            <p className="text-xs text-stone-600 dark:text-stone-400 font-medium line-clamp-1">
              {citation.company_name}
            </p>
          </div>
        </div>

        {/* LinkedIn Link */}
        {citation.job_posting_url && (
          <a
            href={citation.job_posting_url}
            target="_blank"
            rel="noopener noreferrer"
            title="View original posting on LinkedIn"
            onClick={(e) => e.stopPropagation()}
            className="flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-mono text-stone-500 hover:text-accent dark:text-stone-400 dark:hover:text-accent transition-colors"
          >
            <span>LinkedIn</span>
            <ExternalLink className="h-3 w-3" />
          </a>
        )}
      </div>

      {/* Meta Badges */}
      <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[11px] font-mono text-stone-500 dark:text-stone-400">
        {citation.location && (
          <span className="inline-flex items-center gap-1 rounded bg-stone-100 px-1.5 py-0.5 dark:bg-stone-800 text-stone-700 dark:text-stone-300">
            <MapPin className="h-2.5 w-2.5 text-stone-400" />
            <span className="truncate max-w-[140px]">{citation.location}</span>
          </span>
        )}

        {citation.work_type && (
          <span className="rounded bg-stone-100 px-1.5 py-0.5 dark:bg-stone-800 text-stone-700 dark:text-stone-300">
            {citation.work_type}
          </span>
        )}

        {citation.remote_allowed && (
          <span className="rounded bg-stone-100 px-1.5 py-0.5 text-stone-700 dark:bg-stone-800 dark:text-stone-300">
            Remote
          </span>
        )}

        {salaryStr && (
          <span className="rounded bg-stone-100 border border-stone-200/80 px-1.5 py-0.5 font-semibold text-stone-900 dark:bg-stone-800 dark:border-stone-700/80 dark:text-stone-100">
            {salaryStr}
          </span>
        )}
      </div>

      {/* Excerpt Toggle */}
      {(citation.content || citation.excerpt) && (
        <div className="mt-2.5 border-t border-stone-100 pt-2 dark:border-stone-800/80">
          <p
            className={`text-xs leading-relaxed text-stone-600 dark:text-stone-400 ${
              isExpanded ? '' : 'line-clamp-2'
            }`}
          >
            {citation.content || citation.excerpt}
          </p>

          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setIsExpanded(!isExpanded);
            }}
            className="mt-1.5 flex items-center gap-1 text-[11px] font-medium text-stone-400 hover:text-accent dark:text-stone-500 dark:hover:text-accent transition-colors"
          >
            <span>{isExpanded ? 'Less' : 'More excerpt'}</span>
            {isExpanded ? (
              <ChevronUp className="h-3 w-3" />
            ) : (
              <ChevronDown className="h-3 w-3" />
            )}
          </button>
        </div>
      )}
    </div>
  );
};
