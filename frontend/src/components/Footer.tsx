import React from 'react';

interface FooterProps {
  onOpenEval?: () => void;
  indexedJobs?: number;
  indexedChunks?: number;
}

export const Footer: React.FC<FooterProps> = ({ onOpenEval }) => {
  return (
    <footer className="w-full border-t border-[var(--border-hairline)] bg-[var(--bg-canvas)] py-2.5 text-xs text-[var(--text-muted)]">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
        <span>Hybrid retrieval · Market statistics · Resume gap matching</span>
        {onOpenEval && (
          <button
            type="button"
            onClick={onOpenEval}
            className="hover:text-[var(--text-primary)] underline underline-offset-2 transition-colors"
          >
            Benchmarks
          </button>
        )}
      </div>
    </footer>
  );
};
