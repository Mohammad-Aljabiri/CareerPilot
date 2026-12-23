import React from 'react';
import { ArrowUpRight } from 'lucide-react';

interface EmptyStateProps {
  onSelectPrompt: (prompt: string) => void;
  onOpenCVMode: () => void;
  indexedJobs?: number;
  isOfflineMode?: boolean;
}

const EXAMPLE_QUESTIONS = [
  {
    index: '01',
    title: 'What do ML internships look for?',
    description: 'Summarize common qualifications and technical skills across ML intern postings.',
    actionType: 'prompt',
    query: 'What do ML internships look for?',
  },
  {
    index: '02',
    title: 'Remote AI roles for entry level',
    description: 'Find remote-friendly entry-level AI postings with salary ranges and requirements.',
    actionType: 'prompt',
    query: 'Remote AI roles for entry level',
  },
  {
    index: '03',
    title: 'Skills gap for my resume',
    description: 'Upload your resume or paste experience to compare your skills against open roles.',
    actionType: 'tab',
    query: '',
  },
  {
    index: '04',
    title: 'Most requested tools in data roles',
    description: 'Compare how often Docker, Python, SQL, and cloud tools appear in data roles.',
    actionType: 'prompt',
    query: 'Most requested tools in data roles',
  },
];

export const EmptyState: React.FC<EmptyStateProps> = ({
  onSelectPrompt,
  onOpenCVMode,
  indexedJobs = 6804,
  isOfflineMode = false,
}) => {
  const handleItemClick = (item: (typeof EXAMPLE_QUESTIONS)[0]) => {
    if (item.actionType === 'tab') {
      onOpenCVMode();
    } else {
      onSelectPrompt(item.query);
    }
  };

  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col px-4 py-12 pb-16 sm:px-6">
      <div className="mb-10 max-w-2xl">
        <h1 className="font-editorial text-3xl font-normal tracking-tight text-[var(--text-primary)] sm:text-4xl">
          Explore tech hiring trends and role requirements.
        </h1>
        <p className="mt-3 text-sm leading-relaxed text-[var(--text-muted)]">
          Search <span className="tabular-nums">{indexedJobs.toLocaleString()}</span> archived tech postings, compare role requirements, or check your resume for skill gaps.
        </p>
      </div>

      <div>
        <h2 className="mb-3 text-xs font-medium text-[var(--text-muted)]">
          Try asking
        </h2>

        <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
          {EXAMPLE_QUESTIONS.map((item) => {
            const requiresOnline = isOfflineMode && item.index === '04';
            return (
              <button
                key={item.index}
                type="button"
                disabled={requiresOnline}
                onClick={() => handleItemClick(item)}
                className="group flex h-full flex-col justify-start rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 text-left shadow-[0_1px_2px_rgba(28,25,23,0.03)] transition-colors duration-150 hover:border-[var(--accent-border)] disabled:cursor-not-allowed disabled:opacity-55 dark:shadow-none"
              >
                <div className="flex w-full items-center justify-between">
                  <span className="font-mono text-[11px] font-medium tabular-nums text-[var(--accent)] opacity-85">
                    {item.index}
                  </span>
                  <ArrowUpRight className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)] transition-transform duration-150 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-[var(--accent)]" />
                </div>
                <span className="mt-2 text-sm font-medium text-[var(--text-primary)]">
                  {item.title}
                </span>
                <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-muted)]">
                  {requiresOnline ? 'Requires online mode (LLM tool calling).' : item.description}
                </p>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
