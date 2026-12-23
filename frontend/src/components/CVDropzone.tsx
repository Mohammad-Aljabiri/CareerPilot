import React, { useState, useRef } from 'react';
import { Upload, FileText, X, Loader2, ArrowRight } from 'lucide-react';

interface CVDropzoneProps {
  onAnalyzeFile: (file: File, topK: number, remoteOnly: boolean) => void;
  onAnalyzeText: (text: string, topK: number, remoteOnly: boolean) => void;
  isLoading: boolean;
  isOfflineMode?: boolean;
}

export const CVDropzone: React.FC<CVDropzoneProps> = ({
  onAnalyzeFile,
  onAnalyzeText,
  isLoading,
  isOfflineMode = false,
}) => {
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [mode, setMode] = useState<'upload' | 'paste'>('upload');
  const [pastedText, setPastedText] = useState('');
  const [topK, setTopK] = useState(5);
  const [remoteOnly, setRemoteOnly] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setSelectedFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setSelectedFile(e.target.files[0]);
    }
  };

  const handleSubmit = () => {
    if (isLoading) return;
    if (mode === 'upload' && selectedFile) {
      onAnalyzeFile(selectedFile, topK, remoteOnly);
    } else if (mode === 'paste' && pastedText.trim()) {
      onAnalyzeText(pastedText.trim(), topK, remoteOnly);
    }
  };

  const isSubmitDisabled =
    isLoading || (mode === 'upload' ? !selectedFile : !pastedText.trim());

  return (
    <div className="mx-auto w-full max-w-2xl px-4 py-8 sm:px-6">
      <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6 sm:p-8">
        {/* Header */}
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[var(--border-hairline)] pb-5">
          <div className="max-w-md">
            <h2 className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">
              Resume gap analysis
            </h2>
            <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-muted)]">
              Compare your resume against open tech roles to find matching positions and missing requirements.
            </p>
          </div>

          {/* Segmented Tab Switcher */}
          <div
            className="inline-flex items-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-0.5"
            role="tablist"
            aria-label="Resume input mode"
          >
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'upload'}
              onClick={() => setMode('upload')}
              className={`relative rounded-md border px-3 py-1 text-xs font-medium transition-colors ${
                mode === 'upload'
                  ? 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)]'
                  : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              Upload
              {mode === 'upload' && (
                <span className="absolute inset-x-2.5 bottom-0 h-[2px] rounded-full bg-[var(--accent)]" />
              )}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'paste'}
              onClick={() => setMode('paste')}
              className={`relative rounded-md border px-3 py-1 text-xs font-medium transition-colors ${
                mode === 'paste'
                  ? 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)]'
                  : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              Paste text
              {mode === 'paste' && (
                <span className="absolute inset-x-2.5 bottom-0 h-[2px] rounded-full bg-[var(--accent)]" />
              )}
            </button>
          </div>
        </div>

        {/* Upload / Paste Area */}
        <div className="mt-6">
          {mode === 'upload' ? (
            <div>
              {!selectedFile ? (
                <div
                  onDragEnter={handleDrag}
                  onDragLeave={handleDrag}
                  onDragOver={handleDrag}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                  className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed p-10 text-center transition-colors ${
                    dragActive
                      ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                      : 'border-[var(--border-strong)] bg-[var(--bg-canvas)] hover:border-[var(--accent-border)]'
                  }`}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".pdf,.txt,.md"
                    onChange={handleFileChange}
                    className="hidden"
                  />
                  <div className="mb-3 flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-muted)]">
                    <Upload className="h-4 w-4" />
                  </div>
                  <p className="text-sm font-medium text-[var(--text-primary)]">
                    Drop your resume here, or{' '}
                    <span className="underline underline-offset-2">browse file</span>
                  </p>
                  <p className="mt-1 text-xs text-[var(--text-muted)]">
                    {isOfflineMode
                      ? 'PDF, TXT, or MD · text-based PDFs only (OCR requires online mode)'
                      : 'PDF, TXT, or MD · OCR supported'}
                  </p>
                </div>
              ) : (
                <div className="flex items-center justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-4">
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)]">
                      <FileText className="h-4 w-4" />
                    </div>
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium text-[var(--text-primary)]">
                        {selectedFile.name}
                      </p>
                      <p className="font-mono text-xs tabular-nums text-[var(--text-muted)]">
                        {(selectedFile.size / 1024).toFixed(1)} KB
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setSelectedFile(null)}
                    title="Remove file"
                    aria-label="Remove file"
                    className="rounded p-1 text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)] transition-colors"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              )}
            </div>
          ) : (
            <div>
              <textarea
                rows={8}
                value={pastedText}
                onChange={(e) => setPastedText(e.target.value)}
                placeholder="Paste your resume, technical skills summary, or work experience here..."
                className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3.5 text-xs leading-relaxed text-[var(--text-primary)] placeholder-[var(--text-muted)] focus:border-[var(--border-strong)] focus:outline-none"
              />
            </div>
          )}

          {/* Bottom Action Bar */}
          <div className="mt-6 flex flex-wrap items-center justify-between gap-4 border-t border-[var(--border-hairline)] pt-5">
            <div className="flex items-center gap-5 text-xs text-[var(--text-muted)]">
              <label className="flex cursor-pointer items-center gap-2 select-none">
                <input
                  type="checkbox"
                  checked={remoteOnly}
                  onChange={(e) => setRemoteOnly(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-[var(--border-strong)] accent-[#C25423] dark:accent-[#D96B38]"
                />
                <span>Remote only</span>
              </label>

              <label className="flex items-center gap-2">
                <span>Top matches</span>
                <select
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-2 py-1 font-mono text-xs tabular-nums text-[var(--text-primary)] focus:border-[var(--border-strong)] focus:outline-none"
                >
                  <option value={3}>3</option>
                  <option value={5}>5</option>
                  <option value={10}>10</option>
                </select>
              </label>
            </div>

            <button
              type="button"
              onClick={handleSubmit}
              disabled={isSubmitDisabled}
              className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent)] px-4 py-2 text-xs font-semibold text-white transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-35 dark:text-[#11100F]"
            >
              {isLoading ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  <span>{isOfflineMode ? 'Searching roles...' : 'Analyzing resume...'}</span>
                </>
              ) : (
                <>
                  <span>{isOfflineMode ? 'Find similar roles (offline)' : 'Analyze resume'}</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
