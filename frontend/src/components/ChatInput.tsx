import React, { useRef, useEffect } from 'react';
import { ArrowUp, Loader2 } from 'lucide-react';

interface ChatInputProps {
  input: string;
  setInput: (value: string) => void;
  onSubmit: () => void;
  isLoading: boolean;
  loadingStatus?: string;
  placeholder?: string;
}

export const ChatInput: React.FC<ChatInputProps> = ({
  input,
  setInput,
  onSubmit,
  isLoading,
  loadingStatus = 'Searching postings & analyzing requirements...',
  placeholder = 'Ask about roles, skills, or salaries (e.g. "What do AI internships ask for?")...',
}) => {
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
    <div className="sticky bottom-0 z-20 w-full border-t border-stone-200/80 bg-stone-50/95 p-3.5 backdrop-blur-md dark:border-stone-800/80 dark:bg-stone-950/95 transition-colors sm:p-4">
      <div className="mx-auto max-w-5xl">
        {/* Loading Status Indicator (Editorial Status Line, not a spinning wheel) */}
        {isLoading && (
          <div className="mb-2.5 flex items-center gap-2 text-xs font-mono text-accent animate-pulse px-1">
            <span className="h-1.5 w-1.5 rounded-full bg-accent" />
            <span>{loadingStatus}</span>
          </div>
        )}

        <div className="relative flex items-end rounded-xl border border-stone-300 bg-white p-2 transition-colors duration-150 focus-within:border-accent focus-within:ring-1 focus-within:ring-accent dark:border-stone-700 dark:bg-stone-900 dark:focus-within:border-accent">
          <textarea
            ref={textareaRef}
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={placeholder}
            disabled={isLoading}
            className="max-h-40 w-full resize-none bg-transparent px-2.5 py-1 text-sm text-stone-900 placeholder-stone-400 outline-none focus:ring-0 dark:text-stone-100 dark:placeholder-stone-500"
          />

          <div className="flex items-center pl-2">
            <button
              type="button"
              onClick={onSubmit}
              disabled={!input.trim() || isLoading}
              title="Send inquiry (Enter)"
              className="flex h-7 w-7 items-center justify-center rounded-lg bg-stone-900 text-stone-100 transition-all duration-150 disabled:opacity-30 disabled:cursor-not-allowed hover:bg-accent dark:bg-stone-100 dark:text-stone-900 dark:hover:bg-accent dark:hover:text-white"
            >
              {isLoading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <ArrowUp className="h-3.5 w-3.5" />
              )}
            </button>
          </div>
        </div>

        <div className="mt-2 flex items-center justify-between px-1 text-[11px] font-mono text-stone-400 dark:text-stone-500">
          <span>Enter to submit • Shift + Enter for newline</span>
          <span className="hidden sm:inline">Tri-Modal Routing Active</span>
        </div>
      </div>
    </div>
  );
};
