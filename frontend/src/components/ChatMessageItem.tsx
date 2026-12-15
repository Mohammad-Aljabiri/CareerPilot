import React, { useState } from 'react';
import { Check, Copy, AlertCircle } from 'lucide-react';
import type { ChatMessage } from '../types';
import { MarkdownRenderer } from './MarkdownRenderer';
import { SourcesPanel } from './SourcesPanel';
import { SkillsGapVisualizer } from './SkillsGapVisualizer';

interface ChatMessageItemProps {
  message: ChatMessage;
}

export const ChatMessageItem: React.FC<ChatMessageItemProps> = ({ message }) => {
  const isUser = message.role === 'user';
  const [copied, setCopied] = useState(false);
  const [highlightedCitation, setHighlightedCitation] = useState<number | null>(null);

  const handleCopy = () => {
    navigator.clipboard.writeText(message.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  if (isUser) {
    return (
      <div className="border-b border-[var(--border-hairline)] py-4">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <div className="border-l-2 border-[var(--border-strong)] py-0.5 pl-3.5">
            <span className="mb-1 block text-xs font-medium text-[var(--text-muted)]">
              You
            </span>
            <p className="whitespace-pre-wrap text-sm font-medium leading-relaxed text-[var(--text-primary)]">
              {message.content}
            </p>
          </div>
        </div>
      </div>
    );
  }

  const getIntentLabel = () => {
    if (!message.intent) return null;
    if (message.intent === 'counting_analytics') {
      return 'Market statistics';
    }
    if (message.intent === 'cv_matching') {
      return 'Resume analysis';
    }
    return 'Role retrieval';
  };

  const intentLabel = getIntentLabel();
  const hasCitations = message.citations && message.citations.length > 0;

  return (
    <div className="group/msg border-b border-[var(--border-hairline)] py-6 transition-colors">
      <div className="mx-auto max-w-6xl px-4 sm:px-6">
        {/* Top quiet header */}
        <div className="mb-3.5 flex items-center justify-between text-xs text-[var(--text-muted)]">
          <div className="flex items-center gap-2.5">
            <span className="font-editorial text-base font-medium tracking-tight text-[var(--text-primary)]">
              CareerPilot
            </span>
            {intentLabel && (
              <>
                <span className="text-[var(--border-strong)]">·</span>
                <span>{intentLabel}</span>
              </>
            )}
          </div>

          <div className="flex items-center gap-2.5 opacity-0 transition-opacity duration-150 focus-within:opacity-100 group-hover/msg:opacity-100">
            <button
              type="button"
              onClick={handleCopy}
              className="flex items-center gap-1 rounded px-1.5 py-0.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
              title="Copy answer"
            >
              {copied ? (
                <>
                  <Check className="h-3 w-3 text-[var(--emerald-text)]" />
                  <span className="text-[var(--emerald-text)]">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3" />
                  <span>Copy</span>
                </>
              )}
            </button>
            <span className="font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
              {new Date(message.timestamp).toLocaleTimeString([], {
                hour: '2-digit',
                minute: '2-digit',
              })}
            </span>
          </div>
        </div>

        {/* Error notice */}
        {message.error && (
          <div className="mb-4 flex items-start gap-2.5 rounded-lg border border-red-500/25 bg-red-500/5 p-3.5 text-xs text-red-700 dark:text-red-300">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600 dark:text-red-400" />
            <div>
              <p className="font-semibold">Query execution error</p>
              <p className="mt-0.5">{message.error}</p>
            </div>
          </div>
        )}

        {/* Main Content Layout: Single reading column + Cited jobs below */}
        <div className={message.cvReport ? 'w-full' : 'max-w-3xl'}>
          <MarkdownRenderer
            content={message.content}
            highlightedCitation={highlightedCitation}
            onSelectCitation={(idx) => setHighlightedCitation(idx)}
            onHoverCitation={(idx) => setHighlightedCitation(idx)}
          />

          {message.cvReport && (
            <div className="mt-6 w-full">
              <SkillsGapVisualizer report={message.cvReport} />
            </div>
          )}

          {hasCitations && (
            <div className="mt-5">
              <SourcesPanel
                citations={message.citations!}
                highlightedCitation={highlightedCitation}
                onSelectCitation={(idx) => setHighlightedCitation(idx)}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
