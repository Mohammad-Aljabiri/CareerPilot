import React, { useState, useRef } from 'react';
import { Upload, FileText, X, Filter, Loader2, ArrowRight } from 'lucide-react';

interface CVDropzoneProps {
  onAnalyzeFile: (file: File, topK: number, remoteOnly: boolean) => void;
  onAnalyzeText: (text: string, topK: number, remoteOnly: boolean) => void;
  isLoading: boolean;
}

export const CVDropzone: React.FC<CVDropzoneProps> = ({
  onAnalyzeFile,
  onAnalyzeText,
  isLoading,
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

  return (
    <div className="mx-auto w-full max-w-3xl px-4 py-8 sm:px-6">
      <div className="rounded-2xl border border-stone-200 bg-white p-6 dark:border-stone-800 dark:bg-stone-900 shadow-2xs">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-stone-100 pb-5 dark:border-stone-800">
          <div>
            <h2 className="font-serif text-2xl font-bold tracking-tight text-stone-900 dark:text-stone-100">
              Resume Matcher & Skills Gap Engine
            </h2>
            <p className="mt-1 text-xs text-stone-500 dark:text-stone-400">
              Extracts 40+ technical skills from your resume, ranks matching roles, and calculates missing requirements.
            </p>
          </div>

          {/* Underlined Sub-Tabs: Upload vs Paste */}
          <div className="flex items-center gap-4 text-xs font-mono">
            <button
              type="button"
              onClick={() => setMode('upload')}
              className={`pb-1 border-b-2 transition-colors ${
                mode === 'upload'
                  ? 'border-accent font-semibold text-stone-950 dark:text-stone-100'
                  : 'border-transparent text-stone-400 hover:text-stone-700 dark:hover:text-stone-300'
              }`}
            >
              Upload Document
            </button>
            <button
              type="button"
              onClick={() => setMode('paste')}
              className={`pb-1 border-b-2 transition-colors ${
                mode === 'paste'
                  ? 'border-accent font-semibold text-stone-950 dark:text-stone-100'
                  : 'border-transparent text-stone-400 hover:text-stone-700 dark:hover:text-stone-300'
              }`}
            >
              Paste Text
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
                  className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed p-10 text-center transition-colors ${
                    dragActive
                      ? 'border-accent bg-accent/5 dark:bg-accent/10'
                      : 'border-stone-300 hover:border-stone-400 dark:border-stone-700 dark:hover:border-stone-600'
                  }`}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".pdf,.txt,.docx"
                    onChange={handleFileChange}
                    className="hidden"
                  />
                  <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-stone-100 text-stone-700 dark:bg-stone-800 dark:text-stone-300 mb-3">
                    <Upload className="h-5 w-5" />
                  </div>
                  <p className="text-sm font-medium text-stone-900 dark:text-stone-100">
                    Drop your resume here, or <span className="text-accent underline underline-offset-2">browse file</span>
                  </p>
                  <p className="mt-1 text-xs text-stone-400 font-mono">
                    PDF, DOCX, or TXT • Local parser with Gemini Vision OCR fallback
                  </p>
                </div>
              ) : (
                <div className="flex items-center justify-between rounded-xl border border-stone-200 bg-stone-50/70 p-4 dark:border-stone-800 dark:bg-stone-800/50">
                  <div className="flex items-center gap-3">
                    <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-stone-200 text-stone-800 dark:bg-stone-700 dark:text-stone-200">
                      <FileText className="h-5 w-5" />
                    </div>
                    <div>
                      <p className="text-sm font-medium text-stone-900 dark:text-stone-100">
                        {selectedFile.name}
                      </p>
                      <p className="text-xs font-mono text-stone-400">
                        {(selectedFile.size / 1024).toFixed(1)} KB
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setSelectedFile(null)}
                    title="Remove file"
                    className="rounded p-1 text-stone-400 hover:text-stone-700 dark:hover:text-stone-200"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              )}
            </div>
          ) : (
            <div>
              <textarea
                rows={7}
                value={pastedText}
                onChange={(e) => setPastedText(e.target.value)}
                placeholder="Paste your CV, technical skills summary, or LinkedIn profile experience here..."
                className="w-full rounded-xl border border-stone-300 p-3.5 text-xs text-stone-900 placeholder-stone-400 focus:border-accent focus:outline-none dark:border-stone-700 dark:bg-stone-950 dark:text-stone-100 font-mono"
              />
            </div>
          )}

          {/* Options Bar */}
          <div className="mt-5 flex flex-wrap items-center justify-between gap-4 border-t border-stone-100 pt-4 dark:border-stone-800">
            <div className="flex items-center gap-5 text-xs text-stone-600 dark:text-stone-400 font-mono">
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={remoteOnly}
                  onChange={(e) => setRemoteOnly(e.target.checked)}
                  className="rounded border-stone-300 text-accent focus:ring-0"
                />
                <span>Remote only</span>
              </label>

              <div className="flex items-center gap-1.5">
                <Filter className="h-3.5 w-3.5 text-stone-400" />
                <span>Top matches:</span>
                <select
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="rounded border border-stone-200 bg-white px-2 py-0.5 text-xs text-stone-800 dark:border-stone-700 dark:bg-stone-800 dark:text-stone-200"
                >
                  <option value={3}>3</option>
                  <option value={5}>5</option>
                  <option value={10}>10</option>
                </select>
              </div>
            </div>

            <button
              type="button"
              onClick={handleSubmit}
              disabled={isLoading || (mode === 'upload' ? !selectedFile : !pastedText.trim())}
              className="flex items-center gap-2 rounded-xl bg-stone-900 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-accent disabled:opacity-40 disabled:cursor-not-allowed dark:bg-stone-100 dark:text-stone-900 dark:hover:bg-accent dark:hover:text-white"
            >
              {isLoading ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  <span>Analyzing Skills & Roles...</span>
                </>
              ) : (
                <>
                  <span>Evaluate Skills Gap</span>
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
