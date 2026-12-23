import React from 'react';
import { ArrowUpRight } from 'lucide-react';

interface MarketAnalyticsViewProps {
  onSelectQuery: (query: string) => void;
  isLoading: boolean;
  indexedJobs?: number;
  isOfflineMode?: boolean;
}

const STATISTICAL_QUERIES = [
  {
    title: 'Containerization & Cloud Infrastructure',
    query: 'How many job postings mention Docker, Kubernetes, or AWS?',
    desc: 'Share of postings requesting Docker, Kubernetes, or AWS',
    category: 'Infrastructure',
  },
  {
    title: 'Backend Language Demand: Python vs TypeScript',
    query: 'How many postings mention Python vs TypeScript?',
    desc: 'Comparison of Python and TypeScript demand across postings',
    category: 'Languages',
  },
  {
    title: 'Remote Work Distribution',
    query: 'What percentage of postings are remote?',
    desc: 'Share of postings offering remote work',
    category: 'Workplace',
  },
  {
    title: 'AI & Machine Learning Frameworks',
    query: 'How many postings mention PyTorch, TensorFlow, or LangChain?',
    desc: 'Demand for PyTorch, TensorFlow, and LangChain across AI and data roles',
    category: 'AI / ML',
  },
  {
    title: 'Salary & Compensation: Backend Roles',
    query: 'What is the average salary for backend roles?',
    desc: 'Average annualized salary for backend roles',
    category: 'Compensation',
  },
  {
    title: 'Regional Compensation: AI Engineers in Austin',
    query: 'Average salary for AI engineers in Austin',
    desc: 'Average compensation and posting volume for AI roles in Austin',
    category: 'Regional',
  },
];

export const MarketAnalyticsView: React.FC<MarketAnalyticsViewProps> = ({
  onSelectQuery,
  isLoading,
  indexedJobs = 6804,
  isOfflineMode = false,
}) => {
  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col px-4 py-8 sm:px-6">
      {/* Header */}
      <div className="border-b border-[var(--border-hairline)] pb-5">
        <h2 className="text-xl font-semibold tracking-tight text-[var(--text-primary)] sm:text-2xl">
          Market analytics
        </h2>
        <p className="mt-1.5 text-sm text-[var(--text-muted)]">
          Compute exact counts, distributions, and salary averages across{' '}
          <span className="tabular-nums">{indexedJobs.toLocaleString()}</span> tech postings.
        </p>
      </div>

      {isOfflineMode && (
        <div
          role="status"
          className="mt-5 rounded-xl border border-[var(--amber-border)] bg-[var(--amber-bg)] px-4 py-3 text-xs leading-relaxed text-[var(--amber-text)]"
        >
          Offline mode is active. Exact counts, distributions, and salary aggregations require online LLM tool calling (configure{' '}
          <code className="font-mono">GEMINI_API_KEY</code> and disable{' '}
          <code className="font-mono">CAREERPILOT_OFFLINE</code> to enable these queries).
        </div>
      )}

      {/* Example Queries Grid */}
      <div className="mt-6 flex flex-col gap-3">
        <h3 className="text-xs font-medium text-[var(--text-muted)]">
          Example queries
        </h3>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {STATISTICAL_QUERIES.map((item, idx) => (
            <button
              key={idx}
              type="button"
              disabled={isLoading || isOfflineMode}
              onClick={() => onSelectQuery(item.query)}
              className="group flex h-full flex-col justify-between rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 text-left transition-all duration-150 hover:-translate-y-0.5 hover:border-[var(--accent-border)] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <div className="w-full">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-medium text-[var(--text-muted)]">
                    {item.category}
                  </span>
                  <ArrowUpRight className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)] transition-transform duration-150 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-[var(--accent)]" />
                </div>

                <h4 className="mt-1.5 text-sm font-semibold tracking-tight text-[var(--text-primary)]">
                  {item.title}
                </h4>

                <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-muted)]">
                  {item.desc}
                </p>
              </div>

              <div className="mt-4 border-l-2 border-[var(--border-strong)] pl-3 font-mono text-xs leading-relaxed text-[var(--text-muted)]">
                “{item.query}”
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
