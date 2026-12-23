import { useState, useEffect, useRef } from 'react';
import { MarketNoticeBanner } from './components/MarketNoticeBanner';
import { Header } from './components/Header';
import { Footer } from './components/Footer';
import { EmptyState } from './components/EmptyState';
import { ChatMessageItem } from './components/ChatMessageItem';
import { ChatInput } from './components/ChatInput';
import { CVDropzone } from './components/CVDropzone';
import { MarketAnalyticsView } from './components/MarketAnalyticsView';
import { EvalModal } from './components/EvalModal';
import type { ChatMessage, CVMatchReport, HealthResponse } from './types';
import {
  fetchHealth,
  executeUnifiedQuery,
  matchCVText,
  uploadCVFile,
} from './services/api';

type ActiveTab = 'chat' | 'resume' | 'analytics';

export default function App() {
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    const saved = localStorage.getItem('careerpilot_theme');
    if (saved === 'light' || saved === 'dark') return saved;
    return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  });

  const [activeTab, setActiveTab] = useState<ActiveTab>(() => {
    const init = (window as unknown as { __INITIAL_TAB?: ActiveTab }).__INITIAL_TAB;
    if (init === 'chat' || init === 'resume' || init === 'analytics') return init;
    return 'chat';
  });
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [isEvalOpen, setIsEvalOpen] = useState(false);

  const [messages, setMessages] = useState<ChatMessage[]>(() => {
    try {
      const saved = localStorage.getItem('careerpilot_messages');
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (theme === 'dark') {
      document.documentElement.classList.add('dark');
    } else {
      document.documentElement.classList.remove('dark');
    }
    localStorage.setItem('careerpilot_theme', theme);
  }, [theme]);

  useEffect(() => {
    try {
      localStorage.setItem('careerpilot_messages', JSON.stringify(messages));
    } catch (e) {
      console.warn('Failed to persist messages', e);
    }
  }, [messages]);

  useEffect(() => {
    let mounted = true;
    async function checkHealth() {
      try {
        const res = await fetchHealth();
        if (mounted) setHealth(res);
      } catch (err) {
        if (mounted) {
          setHealth({
            status: 'unhealthy',
            service: 'CareerPilot',
            version: '0.1.0',
            error: err instanceof Error ? err.message : 'Backend connection failed',
          });
        }
      }
    }
    checkHealth();
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (activeTab === 'chat' && messages.length > 2) {
      messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, activeTab]);

  const handleSendMessage = async (text?: string) => {
    const content = (text ?? input).trim();
    if (!content || isLoading) return;

    setInput('');
    setActiveTab('chat');

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content,
      timestamp: Date.now(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setIsLoading(true);

    try {
      const res = await executeUnifiedQuery(content);

      const cvReport =
        res.intent === 'cv_matching' &&
        res.data?.candidate_profile &&
        Array.isArray(res.data?.top_matches)
          ? (res.data as unknown as CVMatchReport)
          : undefined;

      const botMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: res.summary,
        timestamp: Date.now(),
        intent: res.intent,
        citations: res.citations,
        cvReport,
        analyticsData: res.data,
        mode: res.mode,
        offlineReason: res.offline_reason,
        filtersApplied: res.filters_applied,
        toolCalls: res.tool_calls,
      };

      setMessages((prev) => [...prev, botMessage]);
    } catch (err) {
      const errorMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: 'Failed to process inquiry with backend engine.',
        timestamp: Date.now(),
        error: err instanceof Error ? err.message : 'Unknown communication error',
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleAnalyzeCVFile = async (file: File, topK: number, remoteOnly: boolean) => {
    if (isLoading) return;

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: `Uploaded resume for skills gap analysis: "${file.name}" (Filtering: top ${topK} matches${
        remoteOnly ? ', remote only' : ''
      })`,
      timestamp: Date.now(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setIsLoading(true);
    setActiveTab('chat');

    try {
      const report = await uploadCVFile(file, topK, remoteOnly);

      const botMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content:
          report.mode === 'offline' || report.skills_evaluated === false
            ? `Offline CV match: retrieved ${report.top_matches.length} similar roles via hybrid search + reranker (LLM skill-gap analysis unavailable).`
            : `Analyzed resume for ${report.candidate_profile.candidate_name || 'Candidate'}. Identified ${report.top_matches.length} matching positions across technical postings.`,
        timestamp: Date.now(),
        intent: 'cv_matching',
        cvReport: report,
        mode: report.mode,
        offlineReason: report.offline_reason,
        filtersApplied: report.filters_applied,
      };

      setMessages((prev) => [...prev, botMessage]);
    } catch (err) {
      const errorMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: 'Failed to parse resume document.',
        timestamp: Date.now(),
        error: err instanceof Error ? err.message : 'Unknown error during CV processing',
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleAnalyzeCVText = async (text: string, topK: number, remoteOnly: boolean) => {
    if (isLoading) return;

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: `Submitted resume profile text for skills gap analysis (Filtering: top ${topK} matches${
        remoteOnly ? ', remote only' : ''
      })`,
      timestamp: Date.now(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setIsLoading(true);
    setActiveTab('chat');

    try {
      const report = await matchCVText(text, topK, remoteOnly);

      const botMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content:
          report.mode === 'offline' || report.skills_evaluated === false
            ? `Offline CV match: retrieved ${report.top_matches.length} similar roles via hybrid search + reranker (LLM skill-gap analysis unavailable).`
            : `Analyzed resume text. Identified ${report.top_matches.length} matching positions across technical postings.`,
        timestamp: Date.now(),
        intent: 'cv_matching',
        cvReport: report,
        mode: report.mode,
        offlineReason: report.offline_reason,
        filtersApplied: report.filters_applied,
      };

      setMessages((prev) => [...prev, botMessage]);
    } catch (err) {
      const errorMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: 'Failed to process resume text.',
        timestamp: Date.now(),
        error: err instanceof Error ? err.message : 'Unknown error during CV matching',
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleClearHistory = () => {
    setMessages([]);
    localStorage.removeItem('careerpilot_messages');
  };

  const indexedJobs = health?.indexed_jobs ?? 6804;
  const indexedChunks = health?.indexed_chunks ?? 35963;
  const isOfflineMode = health?.mode === 'offline' || health?.offline_mode === true;

  return (
    <div className="flex h-screen flex-col bg-[var(--bg-canvas)] font-sans text-[var(--text-primary)] transition-colors duration-150">
      <Header
        health={health}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        onClearHistory={handleClearHistory}
        onOpenEval={() => setIsEvalOpen(true)}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
      />

      <MarketNoticeBanner indexedJobs={indexedJobs} indexedChunks={indexedChunks} />

      {/* Main Content Area */}
      <main className="flex-1 overflow-y-auto flex flex-col">
        <div className="flex-1">
          {activeTab === 'chat' && (
            <>
              {messages.length === 0 ? (
                <EmptyState
                  onSelectPrompt={(p) => handleSendMessage(p)}
                  onOpenCVMode={() => setActiveTab('resume')}
                  indexedJobs={indexedJobs}
                  isOfflineMode={isOfflineMode}
                />
              ) : (
                <div className="pt-2 sm:pt-4 pb-8">
                  {messages.map((msg) => (
                    <ChatMessageItem key={msg.id} message={msg} />
                  ))}
                  <div ref={messagesEndRef} />
                </div>
              )}
            </>
          )}

          {activeTab === 'resume' && (
            <div className="py-8">
              <CVDropzone
                onAnalyzeFile={handleAnalyzeCVFile}
                onAnalyzeText={handleAnalyzeCVText}
                isLoading={isLoading}
                isOfflineMode={isOfflineMode}
              />
            </div>
          )}

          {activeTab === 'analytics' && (
            <MarketAnalyticsView
              onSelectQuery={(q) => handleSendMessage(q)}
              isLoading={isLoading}
              indexedJobs={indexedJobs}
              isOfflineMode={isOfflineMode}
            />
          )}
        </div>

        {/* Quiet Editorial Footer (omitted on Chat view to avoid colliding with anchored input bar) */}
        {activeTab !== 'chat' && (
          <Footer
            onOpenEval={() => setIsEvalOpen(true)}
            indexedJobs={indexedJobs}
            indexedChunks={indexedChunks}
          />
        )}
      </main>

      {/* Input bar only shown in Chat tab */}
      {activeTab === 'chat' && (
        <ChatInput
          input={input}
          setInput={setInput}
          onSubmit={() => handleSendMessage()}
          isLoading={isLoading}
          isOfflineMode={isOfflineMode}
        />
      )}

      {/* Benchmark Evaluation Modal */}
      <EvalModal isOpen={isEvalOpen} onClose={() => setIsEvalOpen(false)} />
    </div>
  );
}
