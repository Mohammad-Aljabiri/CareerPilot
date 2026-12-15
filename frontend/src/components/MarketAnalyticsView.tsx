import React from 'react';
import { Database, ArrowUpRight, ShieldCheck } from 'lucide-react';

interface MarketAnalyticsViewProps {
  onSelectQuery: (query: string) => void;
  isLoading: boolean;
  indexedJobs?: number;
}

const STATISTICAL_QUERIES = [
  {
    title: 'Containerization & Cloud Infrastructure',
    query: 'How many job postings mention Docker, Kubernetes, or AWS?',
    desc: 'Analyzes mentions of container orchestration and cloud platforms across cleaned postings.',
    badge: 'Infrastructure',
  },
  {
    title: 'Backend Language Demand: Python vs TypeScript',
    query: 'How many postings mention Python vs TypeScript?',
    desc: 'Compares backend and data engineering language market share.',
    badge: 'Languages',
  },
  {
    title: 'Remote Work Distribution',
    query: 'What percentage of postings are remote?',
    desc: 'Aggregates explicit remote_allowed flags across the historical tech dataset.',
    badge: 'Workplace',
  },
  {
    title: 'AI & Machine Learning Frameworks',
    query: 'How many postings mention PyTorch, TensorFlow, or LangChain?',
    desc: 'Measures framework requirements across AI, ML, and data roles.',
    badge: 'AI / ML',
  },
  {
    title: 'Salary & Compensation: Backend Roles',
    query: 'What is the average salary for backend roles?',
    desc: 'Deterministic calculation over reported compensation fields (annualized).',
    badge: 'Compensation',
  },
  {
    title: 'Regional Compensation: AI Engineers in Austin',
    query: 'Average salary for AI engineers in Austin',
    desc: 'Aggregates compensation and posting counts for AI roles in Austin, Texas.',
    badge: 'Regional',
  },
];

export const MarketAnalyticsView: React.FC<MarketAnalyticsViewProps> = ({
  onSelectQuery,
  isLoading,
  indexedJobs = 6804,
}) => {
  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col px-4 py-8 sm:px-6">
      {/* Banner */}
      <div className="rounded-2xl border border-stone-200 bg-white p-6 dark:border-stone-800 dark:bg-stone-900 shadow-2xs">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-stone-100 text-stone-800 dark:bg-stone-800 dark:text-stone-200">
            <Database className="h-4 w-4" />
          </div>
          <div>
            <h2 className="font-serif text-2xl font-bold tracking-tight text-stone-900 dark:text-stone-100">
              Deterministic Market Statistics Engine
            </h2>
            <p className="mt-0.5 text-xs text-stone-500 dark:text-stone-400 font-mono">
              Direct pandas execution over {indexedJobs.toLocaleString()} cleaned tech postings
            </p>
          </div>
        </div>

        <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-stone-200/80 bg-stone-50/70 p-3.5 text-xs text-stone-700 dark:border-stone-800 dark:bg-stone-800/40 dark:text-stone-300">
          <ShieldCheck className="h-4 w-4 shrink-0 text-accent mt-0.5" />
          <p className="leading-relaxed">
            <strong className="font-semibold text-stone-900 dark:text-stone-100">Zero-Hallucination Design:</strong> Traditional LLMs and vector RAG notoriously fail at counting and numerical aggregation. CareerPilot routes statistical inquiries directly to deterministic pandas execution.
          </p>
        </div>
      </div>

      {/* Query cards */}
      <div className="mt-8 flex flex-col gap-3">
        <div className="flex items-center justify-between text-xs font-mono uppercase tracking-wider text-stone-400 dark:text-stone-500">
          <span>Preset statistical inquiries</span>
          <span>Click to execute</span>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          {STATISTICAL_QUERIES.map((item, idx) => (
            <button
              key={idx}
              type="button"
              disabled={isLoading}
              onClick={() => onSelectQuery(item.query)}
              className="group flex flex-col justify-between rounded-xl border border-stone-200 bg-white p-4.5 text-left transition-all duration-150 hover:border-accent hover:shadow-2xs dark:border-stone-800 dark:bg-stone-900 dark:hover:border-accent disabled:opacity-50"
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-mono text-accent uppercase tracking-wider font-semibold">
                    {item.badge}
                  </span>
                  <ArrowUpRight className="h-3.5 w-3.5 text-stone-400 group-hover:text-accent transition-colors" />
                </div>

                <h3 className="mt-1.5 font-semibold text-sm text-stone-900 group-hover:text-accent dark:text-stone-100 transition-colors">
                  {item.title}
                </h3>

                <p className="mt-2 text-xs text-stone-600 dark:text-stone-400 font-mono bg-stone-50 dark:bg-stone-800/60 p-2 rounded border border-stone-200/50 dark:border-stone-700/50">
                  "{item.query}"
                </p>

                <p className="mt-2 text-xs text-stone-500 dark:text-stone-400 leading-relaxed">
                  {item.desc}
                </p>
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
