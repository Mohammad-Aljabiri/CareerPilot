import React from 'react';
import { ArrowUpRight, Search, FileCheck, Database, Sparkles } from 'lucide-react';

interface EmptyStateProps {
  onSelectPrompt: (prompt: string) => void;
  onOpenCVMode: () => void;
  indexedJobs?: number;
}

const EXAMPLE_QUESTIONS = [
  {
    title: 'What do ML internships look for?',
    description: 'Synthesizes qualifications and skills across real machine learning intern postings.',
    icon: Search,
    actionType: 'prompt',
    query: 'What do ML internships look for?',
  },
  {
    title: 'Remote AI roles for entry level',
    description: 'Retrieves remote-friendly entry level AI postings with compensation and requirements.',
    icon: Search,
    actionType: 'prompt',
    query: 'Remote AI roles for entry level',
  },
  {
    title: 'Skills gap for my resume',
    description: 'Upload your CV or paste experience to map 64 technical skills against target roles.',
    icon: FileCheck,
    actionType: 'tab',
    query: '',
  },
  {
    title: 'Most requested tools in data roles',
    description: 'Runs deterministic pandas aggregation on Docker, Python, SQL, and cloud demand.',
    icon: Database,
    actionType: 'prompt',
    query: 'Most requested tools in data roles',
  },
];

export const EmptyState: React.FC<EmptyStateProps> = ({
  onSelectPrompt,
  onOpenCVMode,
  indexedJobs = 6804,
}) => {
  const handleItemClick = (item: (typeof EXAMPLE_QUESTIONS)[0]) => {
    if (item.actionType === 'tab') {
      onOpenCVMode();
    } else {
      onSelectPrompt(item.query);
    }
  };

  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col px-4 py-12 sm:px-6">
      {/* Editorial Intro */}
      <div className="mb-10 text-center sm:text-left max-w-2xl">
        <div className="inline-flex items-center gap-1.5 text-xs font-mono uppercase tracking-wider text-accent mb-2.5">
          <Sparkles className="h-3 w-3" />
          <span>Job Market Intelligence</span>
        </div>
        <h1 className="font-serif text-3xl font-bold tracking-tight text-stone-900 dark:text-stone-100 sm:text-4xl">
          Search and evaluate tech roles with grounded precision.
        </h1>
        <p className="mt-3 text-sm leading-relaxed text-stone-600 dark:text-stone-400">
          Deterministic pandas aggregation for market numbers, hybrid vector search for role
          requirements, and automated CV skill gap analysis — backed by {indexedJobs.toLocaleString()} verified postings.
        </p>
      </div>

      {/* 4 Clickable Example Questions */}
      <div>
        <h2 className="mb-3 text-xs font-mono uppercase tracking-wider text-stone-400 dark:text-stone-500">
          Explore example inquiries
        </h2>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          {EXAMPLE_QUESTIONS.map((item, idx) => {
            const Icon = item.icon;
            return (
              <button
                key={idx}
                type="button"
                onClick={() => handleItemClick(item)}
                className="group relative flex flex-col justify-between rounded-xl border border-stone-200/90 bg-white p-4.5 text-left transition-all duration-150 hover:border-accent hover:shadow-xs dark:border-stone-800 dark:bg-stone-900/80 dark:hover:border-accent"
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-sm text-stone-900 group-hover:text-accent dark:text-stone-100 transition-colors">
                      {item.title}
                    </span>
                    <ArrowUpRight className="h-4 w-4 text-stone-400 group-hover:text-accent transition-colors shrink-0" />
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-stone-500 dark:text-stone-400">
                    {item.description}
                  </p>
                </div>

                <div className="mt-4 flex items-center gap-1.5 text-[11px] font-mono text-stone-400 dark:text-stone-500 group-hover:text-accent/80 transition-colors">
                  <Icon className="h-3 w-3" />
                  <span>
                    {item.actionType === 'tab' ? 'Open Matcher' : 'Run Query'}
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
