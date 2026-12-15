import React, { useState, useEffect } from 'react';
import { X } from 'lucide-react';
import type { EvalSummary, AblationSystemMetric, SplitResult } from '../types';
import { fetchEvalSummary } from '../services/api';

interface EvalModalProps {
  isOpen: boolean;
  onClose: () => void;
}

const SYSTEM_LABELS: Record<string, { name: string; tag: string }> = {
  dense_only: { name: 'Dense-only', tag: 'BGE-M3 dense vectors' },
  sparse_only: { name: 'Sparse-only', tag: 'BGE-M3 lexical weights' },
  hybrid_rrf: { name: 'Hybrid RRF', tag: '1:1 dense + sparse fusion baseline' },
  hybrid_reranker: { name: 'Hybrid + Reranker', tag: 'Weighted RRF + cross-encoder stage 2' },
};

export const EvalModal: React.FC<EvalModalProps> = ({ isOpen, onClose }) => {
  const [data, setData] = useState<EvalSummary | null>(null);
  const [fetchError, setFetchError] = useState(false);
  const [selectedSplit, setSelectedSplit] = useState<'combined' | 'easy' | 'hard'>('combined');

  useEffect(() => {
    if (!isOpen || data || fetchError) return;
    let cancelled = false;
    fetchEvalSummary()
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        console.error('Failed to load eval summary', err);
        if (!cancelled) setFetchError(true);
      });
    return () => {
      cancelled = true;
    };
  }, [isOpen, data, fetchError]);

  if (!isOpen) return null;

  const loading = isOpen && !data && !fetchError;

  const activeSplitData: SplitResult | undefined = data?.splits?.[selectedSplit];
  const ablationRows: AblationSystemMetric[] = activeSplitData?.ablation_table?.length
    ? activeSplitData.ablation_table
    : data?.ablation_table?.length
    ? data.ablation_table
    : [];

  const pairedTests = activeSplitData?.paired_tests ?? data?.paired_tests;
  const qualityLatencyTable = data?.quality_latency_table ?? [];
  const rerankerSys = ablationRows.find((r) => r.system_name === 'hybrid_reranker');
  const runtimeCfg = data?.runtime_config;
  const agreement = data?.judge_provenance?.inter_judge_agreement;
  const cvEval = data?.cv_benchmark;
  const isCvEvaluated = Boolean(cvEval?.evaluated);
  const cvCount = cvEval?.num_cvs ?? cvEval?.total_cvs ?? 0;

  const pairedComparisons = pairedTests
    ? [
        { label: 'Hybrid+Reranker vs. Hybrid RRF', test: pairedTests.reranker_vs_hybrid_rrf },
        { label: 'Hybrid+Reranker vs. Sparse-only', test: pairedTests.reranker_vs_sparse_only },
        { label: 'Hybrid RRF vs. Sparse-only', test: pairedTests.hybrid_rrf_vs_sparse_only },
        { label: 'Hybrid RRF vs. Dense-only', test: pairedTests.hybrid_rrf_vs_dense_only },
      ].filter((item) => Boolean(item.test))
    : [];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-xs">
      <div className="relative max-h-[92vh] w-full max-w-4xl overflow-y-auto rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6 text-[var(--text-primary)] sm:p-7">
        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-[var(--border-hairline)] pb-4">
          <div>
            <h2 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
              Evaluation benchmark &amp; retrieval ablation
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-[var(--text-muted)]">
              Cranfield candidate pooling with bootstrap 95% confidence intervals and paired significance testing. Labels: LLM-judged (not human-validated).
              {agreement?.quadratic_weighted_kappa != null && (
                <>
                  {' '}
                  Cross-model judge agreement (<span className="font-mono tabular-nums">{agreement.sample_size}</span> pairs):{' '}
                  <span className="font-mono tabular-nums text-[var(--text-primary)]">
                    {(agreement.exact_agreement_pct ?? 0).toFixed(1)}% exact, κ = {agreement.quadratic_weighted_kappa.toFixed(4)}
                  </span>
                  .
                </>
              )}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close benchmarks modal"
            className="rounded-md p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)] transition-colors"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {loading ? (
          <div className="py-12 text-center text-sm text-[var(--text-muted)]">
            Loading benchmark results...
          </div>
        ) : fetchError ? (
          <div className="py-12 text-center text-sm text-[var(--text-muted)]">
            Failed to load benchmark summary from the API.
          </div>
        ) : (
          <div className="mt-6 flex flex-col gap-7">
            {/* Phase 1: Retrieval Architecture Ablation */}
            <section>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h3 className="text-sm font-semibold tracking-tight text-[var(--text-primary)]">
                  Phase 1: Retrieval architecture ablation
                </h3>

                {/* Split Selector */}
                <div className="inline-flex items-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-0.5">
                  <span className="px-2 text-[11px] text-[var(--text-muted)]">Split</span>
                  {(['combined', 'easy', 'hard'] as const).map((splitKey) => (
                    <button
                      key={splitKey}
                      type="button"
                      onClick={() => setSelectedSplit(splitKey)}
                      className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                        selectedSplit === splitKey
                          ? 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)]'
                          : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                      }`}
                    >
                      {splitKey === 'combined' && 'Combined (90)'}
                      {splitKey === 'easy' && 'Easy (60)'}
                      {splitKey === 'hard' && 'Hard (30)'}
                    </button>
                  ))}
                </div>
              </div>

              {/* Ablation Table */}
              <div className="mt-3 overflow-x-auto rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)]">
                <table className="w-full border-collapse text-xs">
                  <thead className="border-b border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[11px] font-medium text-[var(--text-muted)]">
                    <tr>
                      <th className="min-w-[190px] px-3 py-2.5 text-left font-medium">System architecture</th>
                      <th className="px-2.5 py-2.5 text-right font-medium whitespace-nowrap">P@5 (Len / Str)</th>
                      <th className="px-2.5 py-2.5 text-right font-medium whitespace-nowrap">nDCG@5</th>
                      <th className="px-2.5 py-2.5 text-right font-medium whitespace-nowrap">nDCG@10 (95% CI)</th>
                      <th className="px-2.5 py-2.5 text-right font-medium whitespace-nowrap">Strict MRR</th>
                      <th className="px-2.5 py-2.5 text-right font-medium whitespace-nowrap">Recall@20 (Str)</th>
                      <th className="px-2.5 py-2.5 text-right font-medium whitespace-nowrap">Unjudged@10</th>
                      <th className="px-2.5 py-2.5 text-right font-medium whitespace-nowrap">p50</th>
                      <th className="px-3 py-2.5 text-right font-medium whitespace-nowrap">p95</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-hairline)]">
                    {ablationRows.length === 0 ? (
                      <tr>
                        <td colSpan={9} className="py-8 text-center text-xs text-[var(--text-muted)]">
                          No ablation metrics available.
                        </td>
                      </tr>
                    ) : (
                      ablationRows.map((row) => {
                        const isTarget = row.system_name === 'hybrid_reranker';
                        const baseMeta = SYSTEM_LABELS[row.system_name] || {
                          name: row.system_name,
                          tag: '',
                        };
                        const targetTag =
                          isTarget && runtimeCfg
                            ? `${runtimeCfg.rrf_sparse_weight ?? 3}:${runtimeCfg.rrf_dense_weight ?? 1} RRF + cross-encoder (depth ${runtimeCfg.prefetch_limit ?? 15}, len=${runtimeCfg.rerank_max_length ?? row.max_length ?? 384})`
                            : baseMeta.tag;
                        const ndcgCi = row.ci_95?.['ndcg_at_10'];

                        return (
                          <tr
                            key={row.system_name}
                            className={
                              isTarget
                                ? 'border-l-2 border-l-[var(--accent)] bg-[var(--accent-soft)]'
                                : 'hover:bg-[var(--bg-elevated)]/50'
                            }
                          >
                            <td className="min-w-[190px] px-3 py-2.5 text-left">
                              <div className="flex flex-wrap items-center gap-1.5 font-medium text-[var(--text-primary)]">
                                <span className="whitespace-nowrap">{baseMeta.name}</span>
                                {isTarget && (
                                  <span className="rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--accent)]">
                                    Default
                                  </span>
                                )}
                              </div>
                              <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                                {targetTag}
                              </div>
                            </td>
                            <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-[var(--text-primary)] whitespace-nowrap">
                              {(row.mean_p5_lenient * 100).toFixed(1)}% / {(row.mean_p5_strict * 100).toFixed(1)}%
                            </td>
                            <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-[var(--text-primary)]">
                              {row.mean_ndcg_at_5.toFixed(4)}
                            </td>
                            <td className="px-2.5 py-2.5 text-right font-mono tabular-nums">
                              <div className={isTarget ? 'font-semibold text-[var(--emerald-text)]' : 'font-medium text-[var(--text-primary)]'}>
                                {row.ndcg_at_10.toFixed(4)}
                              </div>
                              {ndcgCi && (
                                <div className="whitespace-nowrap text-[10px] text-[var(--text-muted)]">
                                  [{ndcgCi[0].toFixed(3)}, {ndcgCi[1].toFixed(3)}]
                                </div>
                              )}
                            </td>
                            <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-[var(--text-primary)]">
                              {row.mean_mrr_strict.toFixed(4)}
                            </td>
                            <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-[var(--text-primary)]">
                              {(row.mean_recall_at_20_strict * 100).toFixed(1)}%
                            </td>
                            <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-[var(--text-muted)]">
                              {((row.unjudged_at_10 ?? 0) * 100).toFixed(1)}%
                            </td>
                            <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-[var(--text-muted)] whitespace-nowrap">
                              {selectedSplit === 'combined' ? `${row.p50_latency_ms.toFixed(1)} ms` : '—*'}
                            </td>
                            <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[var(--text-muted)] whitespace-nowrap">
                              {selectedSplit === 'combined' ? `${row.p95_latency_ms.toFixed(1)} ms` : '—*'}
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>

              {selectedSplit !== 'combined' && (
                <p className="mt-1.5 text-[11px] text-[var(--text-muted)]">
                  * Latency is measured globally once across all 90 queries (end-to-end encoding + Qdrant + rerank) and is not partitioned per difficulty split.
                </p>
              )}

              {/* Stage Latency Breakdown */}
              {rerankerSys?.stage_latency && (
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3.5 py-2 text-xs text-[var(--text-muted)]">
                  <span>
                    Reranker stage latency ({rerankerSys.device} {rerankerSys.dtype})
                  </span>
                  <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums">
                    <span>
                      Encoding: <strong className="font-medium text-[var(--text-primary)]">{rerankerSys.stage_latency.encoding_ms.toFixed(1)} ms</strong>
                    </span>
                    <span>·</span>
                    <span>
                      Search: <strong className="font-medium text-[var(--text-primary)]">{rerankerSys.stage_latency.search_ms.toFixed(1)} ms</strong>
                    </span>
                    <span>·</span>
                    <span>
                      Rerank: <strong className="font-medium text-[var(--text-primary)]">{rerankerSys.stage_latency.rerank_ms.toFixed(1)} ms</strong>
                    </span>
                    <span>·</span>
                    <span className="font-semibold text-[var(--text-primary)]">
                      Total: {rerankerSys.stage_latency.total_ms.toFixed(1)} ms
                    </span>
                  </div>
                </div>
              )}

              {/* Paired Bootstrap Significance Tests */}
              {pairedComparisons.length > 0 && (
                <div className="mt-4 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-xs font-semibold text-[var(--text-primary)]">
                      Paired bootstrap significance tests (10,000 resamples, null-centered)
                    </h4>
                    <span className="text-[11px] text-[var(--text-muted)]">
                      Uncorrected for multiple comparisons
                    </span>
                  </div>

                  <div className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                    {pairedComparisons.map(({ label, test }) => {
                      const ndcg = test?.ndcg_at_10;
                      if (!ndcg) return null;
                      const delta = ndcg.delta_mean;
                      const isSig = ndcg.statistically_significant;

                      return (
                        <div
                          key={label}
                          className="flex items-center justify-between gap-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2.5 text-xs"
                        >
                          <span className="font-medium text-[var(--text-primary)]">{label}</span>
                          <div className="flex items-center gap-2 font-mono text-[11px] tabular-nums shrink-0">
                            <span className="text-[var(--text-primary)]">
                              Δ {delta >= 0 ? '+' : ''}
                              {delta.toFixed(4)}
                            </span>
                            <span
                              className={
                                isSig
                                  ? 'font-medium text-[var(--emerald-text)]'
                                  : 'text-[var(--text-muted)]'
                              }
                            >
                              p={ndcg.p_value.toFixed(4)}
                              {isSig ? ' (<0.05)' : ''}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Quality vs Latency Table */}
              {qualityLatencyTable.length > 0 && (
                <div className="mt-4">
                  <h4 className="text-xs font-semibold text-[var(--text-primary)]">
                    Quality vs. latency trade-off
                  </h4>
                  <div className="mt-2 overflow-x-auto rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)]">
                    <table className="w-full border-collapse text-xs">
                      <thead className="border-b border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[11px] font-medium text-[var(--text-muted)]">
                        <tr>
                          <th className="px-3 py-2 text-left font-medium">Configuration</th>
                          <th className="px-3 py-2 text-left font-medium">Ablation type</th>
                          <th className="px-3 py-2 text-right font-medium">nDCG@10</th>
                          <th className="px-3 py-2 text-right font-medium">Strict MRR</th>
                          <th className="px-3 py-2 text-right font-medium">Unjudged@10</th>
                          <th className="px-3 py-2 text-right font-medium">p50 latency</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--border-hairline)]">
                        {qualityLatencyTable.map((cfg) => (
                          <tr key={cfg.config_id} className="hover:bg-[var(--bg-elevated)]/50">
                            <td className="px-3 py-2 text-left font-medium text-[var(--text-primary)]">
                              {cfg.description}
                            </td>
                            <td className="px-3 py-2 text-left text-[var(--text-muted)]">
                              {cfg.category}
                            </td>
                            <td className="px-3 py-2 text-right font-mono font-medium tabular-nums text-[var(--emerald-text)]">
                              {cfg.ndcg_at_10.toFixed(4)}
                            </td>
                            <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--text-primary)]">
                              {cfg.mrr_strict.toFixed(4)}
                            </td>
                            <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--text-muted)]">
                              {((cfg.unjudged_at_10 ?? 0) * 100).toFixed(1)}%
                            </td>
                            <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--text-muted)] whitespace-nowrap">
                              {cfg.p50_latency_ms.toFixed(1)} ms
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>

            {/* Phase 2: Candidate CV Matching & Skill Gap Benchmark */}
            <section className="border-t border-[var(--border-hairline)] pt-6">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold tracking-tight text-[var(--text-primary)]">
                  Phase 2: Candidate CV matching &amp; skill gap benchmark
                </h3>
                {isCvEvaluated ? (
                  <span className="rounded border border-[var(--emerald-border)] bg-[var(--emerald-bg)] px-2 py-0.5 text-[11px] font-medium text-[var(--emerald-text)]">
                    Evaluated (<span className="font-mono tabular-nums">{cvCount}</span> synthetic CVs)
                  </span>
                ) : (
                  <span className="rounded border border-[var(--amber-border)] bg-[var(--amber-bg)] px-2 py-0.5 text-[11px] font-medium text-[var(--amber-text)]">
                    Not evaluated
                  </span>
                )}
              </div>

              {!isCvEvaluated ? (
                <div className="mt-3 rounded-lg border border-[var(--amber-border)] bg-[var(--amber-bg)] px-3.5 py-2.5 text-xs text-[var(--amber-text)]">
                  {cvEval?.note ||
                    'Phase 2 CV matching benchmark has not been evaluated yet. Run `python eval/run.py --stages cv-eval` to generate live CV metrics.'}
                </div>
              ) : (
                <>
                  <p className="mt-2 text-xs leading-relaxed text-[var(--text-muted)]">
                    Synthetic regression benchmark (<span className="font-mono tabular-nums">{cvCount}</span> profiles):{' '}
                    <span className="font-mono">mean_skill_precision/recall/f1</span> serves as a canonical taxonomy extraction sanity check, distinct from real-world candidate generalization.{' '}
                    <span className="font-mono">Seniority Mismatch@5</span> uses the same rule-based seniority classifier as the ranking penalty (so 0% is by construction) and is measured on{' '}
                    <span className="font-mono tabular-nums">{cvEval?.entry_level_cvs_count ?? 5}</span> entry-level synthetic CVs.
                  </p>

                  <div className="mt-3.5 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3">
                      <div className="text-[11px] font-medium text-[var(--text-muted)]">Role Hit@5</div>
                      <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--emerald-text)]">
                        {((cvEval?.role_hit_at_5 ?? 0) * 100).toFixed(1)}%
                      </div>
                      <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                        Top-5 relevance (<span className="font-mono tabular-nums">{cvCount}</span> CVs)
                      </div>
                    </div>

                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3">
                      <div className="text-[11px] font-medium text-[var(--text-muted)]">Skill Extraction F1</div>
                      <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--text-primary)]">
                        {((cvEval?.mean_skill_f1 ?? 0) * 100).toFixed(1)}%
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
                        P {((cvEval?.mean_skill_precision ?? 0) * 100).toFixed(1)}% · R {((cvEval?.mean_skill_recall ?? 0) * 100).toFixed(1)}%
                      </div>
                    </div>

                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3">
                      <div className="text-[11px] font-medium text-[var(--text-muted)]">Zero-Skill Leak</div>
                      <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--text-primary)]">
                        {((cvEval?.zero_skill_leak_rate ?? 0) * 100).toFixed(1)}%
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
                        {cvEval?.zero_skill_leak_count ?? 0}/{cvEval?.zero_skill_top5_count ?? 0} top-5 &gt;0% fit
                      </div>
                    </div>

                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3">
                      <div className="text-[11px] font-medium text-[var(--text-muted)]">Forbidden Bias</div>
                      <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--text-primary)]">
                        {((cvEval?.forbidden_bias_rate ?? 0) * 100).toFixed(1)}%
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
                        {cvEval?.forbidden_bias_count ?? 0}/{cvEval?.non_ai_cvs_count ?? 0} non-AI CVs
                      </div>
                    </div>

                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3">
                      <div className="text-[11px] font-medium text-[var(--text-muted)]">Seniority Mismatch@5</div>
                      <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--text-primary)]">
                        {((cvEval?.seniority_mismatch_at_5 ?? 0) * 100).toFixed(1)}%
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
                        {cvEval?.seniority_mismatch_count ?? 0}/{cvEval?.seniority_mismatch_total_slots ?? 0} ({cvEval?.entry_level_cvs_count ?? 0} entry CVs)
                      </div>
                    </div>
                  </div>

                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3.5 py-2 text-xs text-[var(--text-muted)]">
                    <span>
                      Production parity:{' '}
                      {cvEval?.reranker_enabled !== false ? 'BGE Reranker enabled' : 'Reranker disabled'}
                      {cvEval?.device ? ` (${cvEval.device}` : ''}
                      {cvEval?.reranker_max_length
                        ? `, len=${cvEval.reranker_max_length})`
                        : cvEval?.device
                        ? ')'
                        : ''}
                    </span>
                    <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums">
                      <span>
                        Mean: <strong className="font-medium text-[var(--text-primary)]">{(cvEval?.mean_latency_ms ?? 0).toFixed(1)} ms</strong>
                      </span>
                      {cvEval?.p95_latency_ms != null && (
                        <>
                          <span>·</span>
                          <span>
                            p95: <strong className="font-medium text-[var(--text-primary)]">{cvEval.p95_latency_ms.toFixed(1)} ms</strong>
                          </span>
                        </>
                      )}
                    </div>
                  </div>

                  {cvEval?.track_summary && Object.keys(cvEval.track_summary).length > 0 && (
                    <div className="mt-3 overflow-x-auto rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)]">
                      <table className="w-full border-collapse text-xs">
                        <thead className="border-b border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[11px] font-medium text-[var(--text-muted)]">
                          <tr>
                            <th className="px-3 py-2 text-left font-medium">Candidate track</th>
                            <th className="px-3 py-2 text-right font-medium">Profiles</th>
                            <th className="px-3 py-2 text-right font-medium">Role Hit@5</th>
                            <th className="px-3 py-2 text-right font-medium">Skill F1</th>
                            <th className="px-3 py-2 text-right font-medium">Forbidden bias</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border-hairline)]">
                          {Object.entries(cvEval.track_summary).map(([track, stats]) => (
                            <tr key={track} className="hover:bg-[var(--bg-elevated)]/50">
                              <td className="px-3 py-2 text-left font-medium text-[var(--text-primary)]">
                                {track}
                              </td>
                              <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--text-muted)]">
                                {stats.num_cvs}
                              </td>
                              <td className="px-3 py-2 text-right font-mono font-medium tabular-nums text-[var(--emerald-text)]">
                                {(stats.role_hit_at_5 * 100).toFixed(1)}%
                              </td>
                              <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--text-primary)]">
                                {(stats.mean_skill_f1 * 100).toFixed(1)}%
                              </td>
                              <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--text-muted)]">
                                {((stats.forbidden_bias_rate ?? 0) * 100).toFixed(1)}%
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </>
              )}
            </section>
          </div>
        )}

        <div className="mt-6 flex justify-end border-t border-[var(--border-hairline)] pt-4">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-4 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--border-strong)] transition-colors"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
};
