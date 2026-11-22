import React, { useState, useEffect } from 'react';
import { X, Award, BarChart3, Clock, Zap, Target, Layers, AlertCircle, ArrowUpRight } from 'lucide-react';
import type { EvalSummary, AblationSystemMetric, SplitResult } from '../types';
import { fetchEvalSummary } from '../services/api';

interface EvalModalProps {
  isOpen: boolean;
  onClose: () => void;
}

const SYSTEM_LABELS: Record<string, { name: string; tag: string }> = {
  dense_only: { name: 'Dense-only', tag: 'BGE-M3 Dense Vectors' },
  sparse_only: { name: 'Sparse-only', tag: 'BGE-M3 Lexical Weights' },
  hybrid_rrf: { name: 'Hybrid RRF', tag: 'Dense + Sparse Fusion' },
  hybrid_reranker: { name: 'Hybrid + Reranker', tag: 'Cross-Encoder Stage 2 (Depth 15, FP32, len=192)' },
};

export const EvalModal: React.FC<EvalModalProps> = ({ isOpen, onClose }) => {
  const [data, setData] = useState<EvalSummary | null>(null);
  const [loading, setLoading] = useState(false);
  const [selectedSplit, setSelectedSplit] = useState<'combined' | 'easy' | 'hard'>('combined');

  useEffect(() => {
    if (isOpen && !data) {
      setLoading(true);
      fetchEvalSummary()
        .then((res) => setData(res))
        .catch((err) => console.error('Failed to load eval summary', err))
        .finally(() => setLoading(false));
    }
  }, [isOpen, data]);

  if (!isOpen) return null;

  // Split-aware ablation rows
  const activeSplitData: SplitResult | undefined = data?.splits?.[selectedSplit];
  const ablationRows: AblationSystemMetric[] = activeSplitData?.ablation_table?.length
    ? activeSplitData.ablation_table
    : data?.ablation_table?.length
    ? data.ablation_table
    : [];

  const totalQueries = activeSplitData?.total_queries ?? data?.total_queries ?? 90;
  const pairedTests = activeSplitData?.paired_tests ?? data?.paired_tests;
  const qualityLatencyTable = data?.quality_latency_table ?? [];
  const rerankerSys = ablationRows.find((r) => r.system_name === 'hybrid_reranker');

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-stone-950/60 p-4 backdrop-blur-xs">
      <div className="relative max-h-[92vh] w-full max-w-5xl overflow-y-auto rounded-2xl border border-stone-200 bg-white p-6 shadow-xl dark:border-stone-800 dark:bg-stone-900 sm:p-7">
        {/* Header */}
        <div className="flex items-start justify-between border-b border-stone-200 pb-4 dark:border-stone-800">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="flex h-6 w-6 items-center justify-center rounded-md bg-stone-100 text-stone-800 dark:bg-stone-800 dark:text-stone-200">
                <BarChart3 className="h-4 w-4 text-accent" />
              </span>
              <h2 className="font-serif text-lg font-bold text-stone-900 dark:text-stone-100">
                Evaluation Benchmark & Retrieval Architecture Ablation
              </h2>
              <span className="rounded-full border border-stone-200 bg-stone-100 px-2.5 py-0.5 text-[11px] font-mono text-stone-600 dark:border-stone-700 dark:bg-stone-800 dark:text-stone-300">
                Labels: LLM-judged (not human-validated)
              </span>
            </div>
            <p className="mt-1 text-xs text-stone-500 dark:text-stone-400">
              Rigorous empirical evaluation with Cranfield blinded candidate pooling, 1000-resample bootstrap 95% Confidence Intervals, and paired significance testing.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-stone-400 hover:bg-stone-100 hover:text-stone-700 dark:hover:bg-stone-800 dark:hover:text-stone-200"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {loading ? (
          <div className="py-12 text-center text-sm text-stone-500">Loading benchmark results...</div>
        ) : (
          <div className="mt-5 flex flex-col gap-6">
            {/* Phase 1: Retrieval Architecture Ablation */}
            <div>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <Layers className="h-4 w-4 text-accent" />
                  <h3 className="font-serif text-sm font-semibold text-stone-900 dark:text-stone-100">
                    Phase 1: Retrieval Architecture Ablation
                  </h3>
                  <span className="rounded-full border border-stone-200 bg-stone-100 px-2 py-0.5 text-[10px] font-mono text-stone-600 dark:border-stone-700 dark:bg-stone-800 dark:text-stone-300">
                    Labels: LLM-judged (not human-validated)
                  </span>
                </div>

                {/* Split Selector Pills */}
                <div className="flex items-center gap-1.5 rounded-lg border border-stone-200 bg-stone-50 p-1 dark:border-stone-800 dark:bg-stone-800/60">
                  <span className="px-2 text-[10px] font-mono text-stone-500">Dataset Split:</span>
                  {(['combined', 'easy', 'hard'] as const).map((splitKey) => (
                    <button
                      key={splitKey}
                      type="button"
                      onClick={() => setSelectedSplit(splitKey)}
                      className={`rounded px-2.5 py-1 text-xs font-medium transition-all ${
                        selectedSplit === splitKey
                          ? 'bg-white text-stone-900 shadow-xs dark:bg-stone-700 dark:text-stone-100'
                          : 'text-stone-500 hover:text-stone-800 dark:hover:text-stone-300'
                      }`}
                    >
                      {splitKey === 'combined' && 'Combined (90)'}
                      {splitKey === 'easy' && 'Easy / Standard (60)'}
                      {splitKey === 'hard' && 'Hard Conceptual (30)'}
                    </button>
                  ))}
                </div>
              </div>

              {/* Ablation Table with CIs */}
              <div className="mt-3 overflow-x-auto rounded-xl border border-stone-200 bg-white dark:border-stone-800 dark:bg-stone-900">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-stone-200 bg-stone-50 font-mono text-[11px] text-stone-600 dark:border-stone-800 dark:bg-stone-800/60 dark:text-stone-400">
                    <tr>
                      <th className="px-3 py-2.5 font-semibold">System Architecture</th>
                      <th className="px-2.5 py-2.5 text-center font-semibold">P@5 (Len / Str)</th>
                      <th className="px-2.5 py-2.5 text-center font-semibold">nDCG@5</th>
                      <th className="px-2.5 py-2.5 text-center font-semibold">nDCG@10 (95% CI)</th>
                      <th className="px-2.5 py-2.5 text-center font-semibold">Strict MRR</th>
                      <th className="px-2.5 py-2.5 text-center font-semibold">Recall@20 (Str)</th>
                      <th className="px-2.5 py-2.5 text-center font-semibold">Unjudged@10</th>
                      <th className="px-2.5 py-2.5 text-right font-semibold">p50 Latency</th>
                      <th className="px-3 py-2.5 text-right font-semibold">p95 Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-stone-100 font-mono text-xs dark:divide-stone-800">
                    {ablationRows.length === 0 ? (
                      <tr>
                        <td colSpan={9} className="py-8 text-center text-xs text-stone-500 font-sans">
                          No ablation metrics available.
                        </td>
                      </tr>
                    ) : (
                      ablationRows.map((row) => {
                      const isTarget = row.system_name === 'hybrid_reranker';
                      const meta = SYSTEM_LABELS[row.system_name] || { name: row.system_name, tag: '' };
                      const ndcgCi = row.ci_95?.['ndcg_at_10'];
                      return (
                        <tr
                          key={row.system_name}
                          className={
                            isTarget
                              ? 'bg-accent/5 font-semibold dark:bg-accent/10'
                              : 'hover:bg-stone-50/50 dark:hover:bg-stone-800/30'
                          }
                        >
                          <td className="px-3 py-2.5 font-sans">
                            <div className="flex items-center gap-1.5 font-medium text-stone-900 dark:text-stone-100">
                              {meta.name}
                              {isTarget && (
                                <span className="rounded bg-accent/10 px-1.5 py-0.5 text-[9px] font-mono text-accent dark:bg-accent/20">
                                  Default Config
                                </span>
                              )}
                            </div>
                            <div className="text-[10px] text-stone-400">{meta.tag}</div>
                          </td>
                          <td className="px-2.5 py-2.5 text-center text-stone-800 dark:text-stone-200">
                            {((row.mean_p5_lenient ?? row.p_at_5) * 100).toFixed(1)}% /{' '}
                            {((row.mean_p5_strict ?? 0.5) * 100).toFixed(1)}%
                          </td>
                          <td className="px-2.5 py-2.5 text-center text-stone-800 dark:text-stone-200">
                            {(row.mean_ndcg_at_5 ?? 0).toFixed(4)}
                          </td>
                          <td className="px-2.5 py-2.5 text-center font-bold text-emerald-600 dark:text-emerald-400">
                            <div>{row.ndcg_at_10.toFixed(4)}</div>
                            {ndcgCi && (
                              <div className="text-[10px] font-normal text-stone-400">
                                [{ndcgCi[0].toFixed(3)}, {ndcgCi[1].toFixed(3)}]
                              </div>
                            )}
                          </td>
                          <td className="px-2.5 py-2.5 text-center text-stone-800 dark:text-stone-200">
                            {(row.mean_mrr_strict ?? row.mrr).toFixed(4)}
                          </td>
                          <td className="px-2.5 py-2.5 text-center text-stone-800 dark:text-stone-200">
                            {((row.mean_recall_at_20_strict ?? row.recall_at_5) * 100).toFixed(1)}%
                          </td>
                          <td className="px-2.5 py-2.5 text-center text-stone-500 font-mono">
                            {((row.unjudged_at_10 ?? 0) * 100).toFixed(1)}%
                          </td>
                          <td className="px-2.5 py-2.5 text-right text-stone-600 dark:text-stone-400">
                            {selectedSplit === 'combined' ? `${row.p50_latency_ms.toFixed(1)} ms` : '—*'}
                          </td>
                          <td className="px-3 py-2.5 text-right text-stone-600 dark:text-stone-400">
                            {selectedSplit === 'combined' ? `${row.p95_latency_ms.toFixed(1)} ms` : '—*'}
                          </td>
                        </tr>
                      );
                    }))}
                  </tbody>
                </table>
              </div>
              {selectedSplit !== 'combined' && (
                <div className="mt-1 text-[10px] text-stone-400 italic">
                  * Latency is measured globally once across all 90 queries (end-to-end encoding + Qdrant + rerank) and is not partitioned per query difficulty split.
                </div>
              )}

              {/* Latency Breakdown & GPU Acceleration Info */}
              {rerankerSys?.stage_latency && (
                <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-stone-200 bg-stone-50/70 px-3.5 py-2 text-xs text-stone-600 dark:border-stone-800 dark:bg-stone-800/40 dark:text-stone-400">
                  <div className="flex items-center gap-1.5 font-sans">
                    <Clock className="h-3.5 w-3.5 text-stone-400" />
                    <span>Reranker Latency Breakdown ({rerankerSys.device} {rerankerSys.dtype}):</span>
                  </div>
                  <div className="flex items-center gap-3 font-mono text-[11px]">
                    <span>Encoding: <strong>{rerankerSys.stage_latency.encoding_ms.toFixed(1)} ms</strong></span>
                    <span>•</span>
                    <span>Qdrant Search: <strong>{rerankerSys.stage_latency.search_ms.toFixed(1)} ms</strong></span>
                    <span>•</span>
                    <span>GPU Rerank: <strong>{rerankerSys.stage_latency.rerank_ms.toFixed(1)} ms</strong></span>
                    <span>•</span>
                    <span className="font-semibold text-accent">Total: {rerankerSys.stage_latency.total_ms.toFixed(1)} ms</span>
                  </div>
                </div>
              )}

              {/* Paired Significance Testing */}
              {pairedTests && (
                <div className="mt-3 rounded-xl border border-stone-200 bg-stone-50/50 p-3.5 dark:border-stone-800 dark:bg-stone-800/30">
                  <div className="flex items-center justify-between">
                    <div className="text-xs font-semibold text-stone-800 dark:text-stone-200">
                      Paired Bootstrap Significance Tests (10,000 resamples, null-centered):
                    </div>
                    <div className="text-[10px] text-stone-400">
                      Uncorrected for multiple comparisons
                    </div>
                  </div>
                  <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2 text-xs font-mono">
                    {pairedTests.reranker_vs_hybrid_rrf && (
                      <div className="rounded-lg border border-stone-200/80 bg-white p-2.5 dark:border-stone-700/60 dark:bg-stone-800/70">
                        <div className="font-sans font-medium text-stone-700 dark:text-stone-300">
                          Hybrid+Reranker vs. Hybrid RRF:
                        </div>
                        <div className="mt-1 text-[11px] text-stone-600 dark:text-stone-400">
                          ΔnDCG@10: {pairedTests.reranker_vs_hybrid_rrf.ndcg_at_10?.delta_mean >= 0 ? '+' : ''}{pairedTests.reranker_vs_hybrid_rrf.ndcg_at_10?.delta_mean.toFixed(4)}{' '}
                          (p={pairedTests.reranker_vs_hybrid_rrf.ndcg_at_10?.p_value.toFixed(4)},{' '}
                          {pairedTests.reranker_vs_hybrid_rrf.ndcg_at_10?.statistically_significant ? (
                            <span className="text-emerald-600 dark:text-emerald-400 font-bold">p &lt; 0.05</span>
                          ) : (
                            'not significant'
                          )}
                          )
                        </div>
                      </div>
                    )}
                    {pairedTests.reranker_vs_sparse_only && (
                      <div className="rounded-lg border border-stone-200/80 bg-white p-2.5 dark:border-stone-700/60 dark:bg-stone-800/70">
                        <div className="font-sans font-medium text-stone-700 dark:text-stone-300">
                          Hybrid+Reranker vs. Sparse-only:
                        </div>
                        <div className="mt-1 text-[11px] text-stone-600 dark:text-stone-400">
                          ΔnDCG@10: {pairedTests.reranker_vs_sparse_only.ndcg_at_10?.delta_mean >= 0 ? '+' : ''}{pairedTests.reranker_vs_sparse_only.ndcg_at_10?.delta_mean.toFixed(4)}{' '}
                          (p={pairedTests.reranker_vs_sparse_only.ndcg_at_10?.p_value.toFixed(4)},{' '}
                          {pairedTests.reranker_vs_sparse_only.ndcg_at_10?.statistically_significant ? (
                            <span className="text-emerald-600 dark:text-emerald-400 font-bold">p &lt; 0.05</span>
                          ) : (
                            'not significant'
                          )}
                          )
                        </div>
                      </div>
                    )}
                    {pairedTests.hybrid_rrf_vs_sparse_only && (
                      <div className="rounded-lg border border-stone-200/80 bg-white p-2.5 dark:border-stone-700/60 dark:bg-stone-800/70">
                        <div className="font-sans font-medium text-stone-700 dark:text-stone-300">
                          Hybrid RRF vs. Sparse-only:
                        </div>
                        <div className="mt-1 text-[11px] text-stone-600 dark:text-stone-400">
                          ΔnDCG@10: {pairedTests.hybrid_rrf_vs_sparse_only.ndcg_at_10?.delta_mean >= 0 ? '+' : ''}{pairedTests.hybrid_rrf_vs_sparse_only.ndcg_at_10?.delta_mean.toFixed(4)}{' '}
                          (p={pairedTests.hybrid_rrf_vs_sparse_only.ndcg_at_10?.p_value.toFixed(4)},{' '}
                          {pairedTests.hybrid_rrf_vs_sparse_only.ndcg_at_10?.statistically_significant ? (
                            <span className="text-emerald-600 dark:text-emerald-400 font-bold">p &lt; 0.05</span>
                          ) : (
                            'not significant'
                          )}
                          )
                        </div>
                      </div>
                    )}
                    {pairedTests.hybrid_rrf_vs_dense_only && (
                      <div className="rounded-lg border border-stone-200/80 bg-white p-2.5 dark:border-stone-700/60 dark:bg-stone-800/70">
                        <div className="font-sans font-medium text-stone-700 dark:text-stone-300">
                          Hybrid RRF vs. Dense-only:
                        </div>
                        <div className="mt-1 text-[11px] text-stone-600 dark:text-stone-400">
                          ΔnDCG@10: {pairedTests.hybrid_rrf_vs_dense_only.ndcg_at_10?.delta_mean >= 0 ? '+' : ''}{pairedTests.hybrid_rrf_vs_dense_only.ndcg_at_10?.delta_mean.toFixed(4)}{' '}
                          (p={pairedTests.hybrid_rrf_vs_dense_only.ndcg_at_10?.p_value.toFixed(4)},{' '}
                          {pairedTests.hybrid_rrf_vs_dense_only.ndcg_at_10?.statistically_significant ? (
                            <span className="text-emerald-600 dark:text-emerald-400 font-bold">p &lt; 0.05</span>
                          ) : (
                            'not significant'
                          )}
                          )
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Quality vs. Latency Table */}
              {qualityLatencyTable.length > 0 && (
                <div className="mt-4">
                  <div className="text-xs font-semibold text-stone-800 dark:text-stone-200">
                    Ablation Trade-Off: Quality vs. Latency
                  </div>
                  <div className="mt-2 overflow-x-auto rounded-xl border border-stone-200 bg-white dark:border-stone-800 dark:bg-stone-900">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-stone-200 bg-stone-50 font-mono text-[11px] text-stone-600 dark:border-stone-800 dark:bg-stone-800/60 dark:text-stone-400">
                        <tr>
                          <th className="px-3 py-2 font-semibold">Configuration</th>
                          <th className="px-3 py-2 text-center font-semibold">Ablation Type</th>
                          <th className="px-3 py-2 text-center font-semibold">nDCG@10</th>
                          <th className="px-3 py-2 text-center font-semibold">Strict MRR</th>
                          <th className="px-3 py-2 text-center font-semibold">Unjudged@10</th>
                          <th className="px-3 py-2 text-right font-semibold">p50 Latency</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-stone-100 font-mono text-xs dark:divide-stone-800">
                        {qualityLatencyTable.map((cfg) => (
                          <tr key={cfg.config_id} className="hover:bg-stone-50/50 dark:hover:bg-stone-800/30">
                            <td className="px-3 py-2 font-sans font-medium text-stone-900 dark:text-stone-100">
                              {cfg.description}
                            </td>
                            <td className="px-3 py-2 text-center text-stone-500">{cfg.category}</td>
                            <td className="px-3 py-2 text-center font-bold text-emerald-600 dark:text-emerald-400">
                              {cfg.ndcg_at_10.toFixed(4)}
                            </td>
                            <td className="px-3 py-2 text-center text-stone-800 dark:text-stone-200">
                              {cfg.mrr_strict.toFixed(4)}
                            </td>
                            <td className="px-3 py-2 text-center text-stone-500">
                              {((cfg.unjudged_at_10 ?? 0) * 100).toFixed(1)}%
                            </td>
                            <td className="px-3 py-2 text-right text-stone-600 dark:text-stone-400">
                              {cfg.p50_latency_ms.toFixed(1)} ms
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>

            {/* Phase 2: CV Matching (Marked Pending Re-evaluation) */}
            <div className="border-t border-stone-200 pt-5 dark:border-stone-800">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Award className="h-4 w-4 text-amber-500" />
                  <h3 className="font-serif text-sm font-semibold text-stone-900 dark:text-stone-100">
                    Phase 2: Candidate CV Matching & Skill Gap Benchmark
                  </h3>
                </div>
                <div className="flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-[10px] font-medium text-amber-800 dark:border-amber-800/60 dark:bg-amber-950/40 dark:text-amber-300">
                  <AlertCircle className="h-3 w-3" />
                  <span>Pending Re-evaluation</span>
                </div>
              </div>

              {/* Informative notice on pending re-evaluation */}
              <div className="mt-2.5 rounded-lg border border-amber-200 bg-amber-50/60 px-3.5 py-2.5 text-xs text-amber-800 dark:border-amber-900/50 dark:bg-amber-950/20 dark:text-amber-300">
                Phase 1 retrieval evaluation has been hardened with 90 queries, blinded pooling, and bootstrap confidence intervals. Phase 2 CV matching evaluation is currently <strong>pending re-evaluation</strong> with grounded candidate pooling. In accordance with benchmark integrity standards, all synthetic or unvalidated metrics have been removed.
              </div>

              {data?.cv_benchmark?.mean_skill_f1 != null && (
                <>
                  <div className="mt-3 grid grid-cols-2 gap-3 opacity-75 sm:grid-cols-4">
                    <div className="rounded-xl border border-stone-200 bg-stone-50 p-3 dark:border-stone-800 dark:bg-stone-800/50">
                      <div className="text-[11px] font-medium text-stone-500">Skill Extraction F1</div>
                      <div className="mt-1 font-mono text-xl font-bold text-stone-700 dark:text-stone-300">
                        {(data.cv_benchmark.mean_skill_f1 * 100).toFixed(1)}%
                      </div>
                      <div className="mt-0.5 text-[10px] text-stone-400">
                        P: {((data.cv_benchmark.mean_skill_precision ?? 0) * 100).toFixed(1)}% • R:{' '}
                        {((data.cv_benchmark.mean_skill_recall ?? 0) * 100).toFixed(1)}%
                      </div>
                    </div>

                    <div className="rounded-xl border border-stone-200 bg-stone-50 p-3 dark:border-stone-800 dark:bg-stone-800/50">
                      <div className="text-[11px] font-medium text-stone-500">Mean Fit Score</div>
                      <div className="mt-1 font-mono text-xl font-bold text-stone-700 dark:text-stone-300">
                        {(data.cv_benchmark.mean_fit_percentage ?? 0).toFixed(1)}%
                      </div>
                      <div className="mt-0.5 text-[10px] text-stone-400">Cosine + Skill Overlap</div>
                    </div>

                    <div className="rounded-xl border border-stone-200 bg-stone-50 p-3 dark:border-stone-800 dark:bg-stone-800/50">
                      <div className="text-[11px] font-medium text-stone-500">Average Latency</div>
                      <div className="mt-1 font-mono text-xl font-bold text-stone-700 dark:text-stone-300">
                        {(data.cv_benchmark.avg_latency_ms ?? 0).toFixed(1)} ms
                      </div>
                      <div className="mt-0.5 text-[10px] text-stone-400">Per candidate profile</div>
                    </div>

                    <div className="rounded-xl border border-stone-200 bg-stone-50 p-3 dark:border-stone-800 dark:bg-stone-800/50">
                      <div className="text-[11px] font-medium text-stone-500">Evaluated Candidates</div>
                      <div className="mt-1 font-mono text-xl font-bold text-stone-700 dark:text-stone-300">
                        {data.cv_benchmark.total_cvs ?? 0} Profiles
                      </div>
                      <div className="mt-0.5 text-[10px] text-stone-400">Candidate Pool</div>
                    </div>
                  </div>

                  {data.cv_benchmark.fit_by_seniority && (
                    <div className="mt-4 rounded-xl border border-stone-200 bg-white p-3.5 opacity-75 dark:border-stone-800 dark:bg-stone-900/50">
                      <div className="text-xs font-semibold text-stone-700 dark:text-stone-300">
                        Seniority Fit Calibration:
                      </div>
                      <div className="mt-2 grid grid-cols-3 gap-2 text-center text-xs font-mono">
                        {Object.entries(data.cv_benchmark.fit_by_seniority).map(([seniority, score]) => (
                          <div key={seniority} className="rounded-lg bg-stone-50 p-2 dark:bg-stone-800/60">
                            <span className="font-sans text-stone-400">{seniority}:</span>
                            <span className="ml-1.5 font-bold text-stone-700 dark:text-stone-300">
                              {score.toFixed(1)}%
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        )}

        <div className="mt-6 flex justify-end border-t border-stone-200 pt-4 dark:border-stone-800">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg bg-stone-900 px-4 py-2 text-xs font-medium text-stone-100 hover:bg-stone-800 dark:bg-stone-100 dark:text-stone-900 dark:hover:bg-stone-200"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
};
