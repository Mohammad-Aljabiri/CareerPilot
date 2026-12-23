import React, { useRef, useEffect } from 'react';
import { ArrowUp, Loader2 } from 'lucide-react';

interface ChatInputProps {
  input: string;
  setInput: (value: string) => void;
  onSubmit: () => void;
  isLoading: boolean;
  isOfflineMode?: boolean;
  loadingStatus?: string;
  placeholder?: string;
}

export const ChatInput: React.FC<ChatInputProps> = ({
  input,
  setInput,
  onSubmit,
  isLoading,
  isOfflineMode = false,
  loadingStatus,
  placeholder,
}) => {
  const effectiveLoadingStatus =
    loadingStatus ??
    (isOfflineMode
      ? 'Running hybrid search & reranking...'
      : 'Searching postings & analyzing requirements...');
  const effectivePlaceholder =
    placeholder ??
    (isOfflineMode
      ? 'Search roles by meaning (offline: no inferred filters or analytics)...'
      : 'Ask about roles, skills, or salaries (e.g. "What do AI internships ask for?")...');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      const scrollHeight = textareaRef.current.scrollHeight;
      textareaRef.current.style.height = `${Math.min(scrollHeight, 160)}px`;
    }
  }, [input]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!isLoading && input.trim()) {
        onSubmit();
      }
    }
  };

  return (
    <div className="sticky bottom-0 z-20 w-full border-t border-[var(--border-hairline)] bg-[var(--bg-canvas)]/95 px-4 py-3 backdrop-blur-md transition-colors sm:px-6">
      <div className="mx-auto max-w-6xl">
        {isLoading && (
          <div className="mb-2 flex items-center gap-2 px-0.5 text-xs text-[var(--text-muted)]">
            <Loader2 className="h-3 w-3 animate-spin" />
            <span>{effectiveLoadingStatus}</span>
          </div>
        )}

        <div className="relative flex items-end rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5 transition-colors duration-150 focus-within:border-[var(--border-strong)]">
          <textarea
            ref={textareaRef}
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={effectivePlaceholder}
            disabled={isLoading}
            className="max-h-40 w-full resize-none bg-transparent px-2.5 py-1.5 text-sm text-[var(--text-primary)] placeholder-[var(--text-muted)] outline-none focus:ring-0"
          />

          <div className="flex items-center pl-2 pb-0.5 pr-0.5">
            <button
              type="button"
              onClick={onSubmit}
              disabled={!input.trim() || isLoading}
              title="Send message"
              aria-label="Send message"
              className="flex h-7 w-7 items-center justify-center rounded-md bg-[var(--accent)] text-white transition-opacity duration-150 hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-30 dark:text-[#11100F]"
            >
              {isLoading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <ArrowUp className="h-3.5 w-3.5" />
              )}
            </button>
          </div>
        </div>

        <div className="mt-1.5 flex items-center justify-between px-0.5 text-[11px] text-[var(--text-muted)]">
          <span>Enter to send · Shift+Enter for new line</span>
        </div>
      </div>
    </div>
  );
};
