import React, { useState } from 'react';
import { Check, Copy, AlertCircle, Database, Search, FileCheck } from 'lucide-react';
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

  // User Message: Clean, quiet text block (no floating rounded pill)
  if (isUser) {
    return (
      <div className="py-4 border-b border-stone-100 dark:border-stone-900">
        <div className="mx-auto max-w-5xl px-4 sm:px-6">
          <div className="border-l-2 border-accent/70 pl-3.5 py-0.5">
            <span className="block text-[11px] font-mono uppercase tracking-wider text-stone-400 dark:text-stone-500 mb-1">
              You
            </span>
            <p className="text-sm font-medium leading-relaxed text-stone-900 dark:text-stone-100 whitespace-pre-wrap">
              {message.content}
            </p>
          </div>
        </div>
      </div>
    );
  }

  const getIntentBadge = () => {
    if (!message.intent) return null;
    if (message.intent === 'counting_analytics') {
      return (
        <span className="inline-flex items-center gap-1 font-mono text-[11px] text-stone-600 dark:text-stone-400">
          <Database className="h-3 w-3 text-stone-500" />
          <span>Pandas Analytics</span>
        </span>
      );
    }
    if (message.intent === 'cv_matching') {
      return (
        <span className="inline-flex items-center gap-1 font-mono text-[11px] text-stone-600 dark:text-stone-400">
          <FileCheck className="h-3 w-3 text-stone-500" />
          <span>Skills Gap Pipeline</span>
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 font-mono text-[11px] text-stone-600 dark:text-stone-400">
        <Search className="h-3 w-3 text-stone-500" />
        <span>Hybrid Vector RAG</span>
      </span>
    );
  };

  const hasCitations = message.citations && message.citations.length > 0;

  return (
    <div className="group/msg py-6 border-b border-stone-200/70 dark:border-stone-800/70 transition-colors">
      <div className="mx-auto max-w-5xl px-4 sm:px-6">
        {/* Top quiet header with Model, Engine, Copy and Timestamp */}
        <div className="mb-3.5 flex items-center justify-between text-xs text-stone-400 dark:text-stone-500">
          <div className="flex items-center gap-3">
            <span className="font-serif font-bold text-sm tracking-tight text-stone-950 dark:text-stone-100">
              CareerPilot
            </span>
            <span className="text-stone-300 dark:text-stone-700">•</span>
            {getIntentBadge()}
          </div>

          <div className="flex items-center gap-2 opacity-0 group-hover/msg:opacity-100 focus-within:opacity-100 transition-opacity duration-150">
            <button
              type="button"
              onClick={handleCopy}
              className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-mono text-stone-500 hover:text-stone-900 dark:text-stone-400 dark:hover:text-stone-200 transition-colors"
              title="Copy answer"
            >
              {copied ? (
                <>
                  <Check className="h-3 w-3 text-emerald-600 dark:text-emerald-400" />
                  <span className="text-emerald-600 dark:text-emerald-400">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3" />
                  <span>Copy</span>
                </>
              )}
            </button>
            <span className="font-mono text-[11px] text-stone-400">
              {new Date(message.timestamp).toLocaleTimeString([], {
                hour: '2-digit',
                minute: '2-digit',
              })}
            </span>
          </div>
        </div>

        {/* Error notice if failed */}
        {message.error && (
          <div className="mb-4 flex items-start gap-2.5 rounded-xl border border-red-200 bg-red-50/60 p-3.5 text-xs text-red-800 dark:border-red-900/50 dark:bg-red-950/20 dark:text-red-300">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600 dark:text-red-400" />
            <div>
              <p className="font-semibold">Query Execution Error</p>
              <p className="mt-0.5">{message.error}</p>
            </div>
          </div>
        )}

        {/* Main Content Layout: 2-Column on Desktop (Answer 68ch + Sources side panel), Stacked on Mobile */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Left Column: Answer text limited to ~68ch (or full width if CV Report) */}
          <div
            className={
              hasCitations
                ? 'lg:col-span-7 xl:col-span-8 max-w-[68ch]'
                : message.cvReport
                ? 'lg:col-span-12 w-full'
                : 'lg:col-span-12 max-w-[68ch]'
            }
          >
            <MarkdownRenderer
              content={message.content}
              highlightedCitation={highlightedCitation}
              onSelectCitation={(idx) => setHighlightedCitation(idx)}
              onHoverCitation={(idx) => setHighlightedCitation(idx)}
            />

            {/* CV Match Report Visualizer */}
            {message.cvReport && (
              <div className="mt-6 w-full">
                <SkillsGapVisualizer report={message.cvReport} />
              </div>
            )}
          </div>

          {/* Right Column / Side Panel: Compact Retrieved Job Postings */}
          {hasCitations && (
            <div className="lg:col-span-5 xl:col-span-4 lg:sticky lg:top-24">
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
