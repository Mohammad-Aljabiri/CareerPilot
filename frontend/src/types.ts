export interface HealthResponse {
  status: 'healthy' | 'degraded' | 'unhealthy';
  service: string;
  version: string;
  indexed_jobs?: number | null;
  indexed_chunks?: number | null;
  mode?: 'online' | 'offline';
  llm_configured?: boolean;
  offline_mode?: boolean;
  offline_reason?: string | null;
  error?: string;
}

export interface SourceCitation {
  chunk_id: string;
  job_id: string;
  title: string;
  company_name: string;
  location: string;
  job_posting_url: string;
  application_url?: string;
  content: string;
  work_type?: string;
  remote_allowed?: boolean;
  experience_level?: string;
  min_salary?: number | null;
  max_salary?: number | null;
  currency?: string | null;
  pay_period?: string | null;
  section_type?: string;
  section_title?: string;
  hybrid_score?: number;
  rerank_score?: number;
}

export type QueryIntent = 'cv_matching' | 'counting_analytics' | 'semantic_retrieval';

export interface ToolCallSpec {
  name: string;
  args: Record<string, any>;
}

export interface UnifiedQueryResponse {
  query: string;
  intent: QueryIntent;
  confidence: number;
  reasoning: string;
  target_engine: string;
  summary: string;
  citations: SourceCitation[];
  data: Record<string, any>;
  mode?: 'online' | 'offline';
  offline_reason?: string | null;
  filters_applied?: boolean;
  tool_calls?: ToolCallSpec[];
}

export interface CandidateProfile {
  candidate_name?: string;
  summary: string;
  technical_skills: string[];
  tools_and_frameworks: string[];
  years_of_experience?: number | null;
  experience_level: string;
  education: string[];
  target_roles: string[];
  raw_text?: string;
}

export interface SkillGapAnalysis {
  job_id: string;
  title: string;
  company_name: string;
  location: string;
  job_posting_url: string;
  work_type?: string;
  remote_allowed: boolean;
  experience_level?: string;
  match_score: number;
  fit_percentage: number;
  fit_display_pct?: number;
  required_count?: number;
  seniority_match?: 'match' | 'stretch';
  matched_skills: string[];
  missing_skills: string[];
  required_skills: string[];
  section_snippet: string;
  recommendations: string[];
}

export interface CVMatchReport {
  candidate_profile: CandidateProfile;
  total_jobs_evaluated: number;
  top_matches: SkillGapAnalysis[];
  common_missing_skills: [string, number][];
  mode?: 'online' | 'offline';
  offline_reason?: string | null;
  filters_applied?: boolean;
  skills_evaluated?: boolean;
}

export interface StageLatency {
  encoding_ms: number;
  search_ms: number;
  rerank_ms: number;
  total_ms: number;
}

export interface PairedTestResult {
  delta_mean: number;
  ci_95: [number, number];
  p_value: number;
  statistically_significant: boolean;
}

export interface QualityLatencyEntry {
  config_id: string;
  description: string;
  category: string;
  ndcg_at_10: number;
  mrr_strict: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  unjudged_at_10?: number;
}

export interface AblationSystemMetric {
  system_name: string;
  ndcg_at_10: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  total_queries?: number;
  strict_queries_evaluated?: number;
  mean_p5_lenient: number;
  mean_p5_strict: number;
  mean_ndcg_at_5: number;
  mean_mrr_strict: number;
  mean_recall_at_20_lenient: number;
  mean_recall_at_20_strict: number;
  unjudged_at_10?: number;
  ci_95?: Record<string, [number, number]>;
  stage_latency?: StageLatency;
  device?: string;
  dtype?: string;
  pairs_reranked?: number;
  max_length?: number;
}

export interface SplitResult {
  split_name: string;
  total_queries: number;
  strict_queries_evaluated?: number;
  ablation_table: AblationSystemMetric[];
  paired_tests?: Record<string, Record<string, PairedTestResult>>;
}

export interface RetrievalBenchmark {
  total_queries: number;
  strict_queries_evaluated?: number;
  mean_precision_at_5_lenient?: number;
  mean_precision_at_5_strict?: number;
  mean_recall_at_20_lenient?: number;
  mean_recall_at_20_strict?: number;
  mean_mrr_strict?: number;
  ndcg_at_10?: number;
}

export interface CVTrackSummary {
  num_cvs: number;
  role_hit_at_5: number;
  mean_skill_f1: number;
  forbidden_bias_rate?: number;
}

export interface CVBenchmark {
  evaluated?: boolean;
  status?: string;
  evaluated_at_utc?: string;
  num_cvs?: number;
  total_cvs?: number;
  role_hit_at_5?: number;
  mean_skill_precision?: number;
  mean_skill_recall?: number;
  mean_skill_f1?: number;
  zero_skill_top5_count?: number;
  zero_skill_leak_count?: number;
  zero_skill_leak_rate?: number;
  non_ai_cvs_count?: number;
  forbidden_bias_count?: number;
  forbidden_bias_rate?: number;
  entry_level_cvs_count?: number;
  seniority_mismatch_count?: number;
  seniority_mismatch_total_slots?: number;
  seniority_mismatch_at_5?: number;
  mean_latency_ms?: number;
  p50_latency_ms?: number;
  p95_latency_ms?: number;
  reranker_enabled?: boolean;
  reranker_max_length?: number;
  reranker_dtype?: string;
  device?: string;
  track_summary?: Record<string, CVTrackSummary>;
  note?: string;
}

export interface RuntimeConfig {
  rrf_sparse_weight?: number;
  rrf_dense_weight?: number;
  rerank_max_length?: number;
  rerank_dtype?: string;
  device?: string;
  prefetch_limit?: number;
  max_chunks_per_job?: number;
  top_k?: number;
}

export interface EvalSummary {
  timestamp: string;
  total_queries?: number;
  runtime_config?: RuntimeConfig;
  default_retrieval_config?: string;
  judge_provenance?: {
    total_ratings?: number;
    unique_queries?: number;
    judge_models?: string[];
    inter_judge_agreement?: {
      sample_size?: number;
      exact_agreement_pct?: number;
      quadratic_weighted_kappa?: number;
      original_judge?: string;
      extended_judge?: string;
    };
  };
  ablation_table?: AblationSystemMetric[];
  splits?: Record<string, SplitResult>;
  paired_tests?: Record<string, Record<string, PairedTestResult>>;
  quality_latency_table?: QualityLatencyEntry[];
  reranker_uplift?: {
    definition?: string;
    delta_mrr_strict?: number;
    delta_ndcg_at_10?: number;
    delta_p5_strict?: number;
    delta_p50_latency_ms?: number;
    delta_p95_latency_ms?: number;
  };
  retrieval_benchmark?: RetrievalBenchmark;
  cv_benchmark: CVBenchmark;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: number;
  intent?: QueryIntent;
  citations?: SourceCitation[];
  cvReport?: CVMatchReport;
  analyticsData?: Record<string, any>;
  mode?: 'online' | 'offline';
  offlineReason?: string | null;
  filtersApplied?: boolean;
  toolCalls?: ToolCallSpec[];
  error?: string;
}
