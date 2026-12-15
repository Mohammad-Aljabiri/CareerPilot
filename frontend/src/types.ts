export interface HealthResponse {
  status: 'healthy' | 'degraded' | 'unhealthy';
  service: string;
  version: string;
  indexed_jobs?: number | null;
  indexed_chunks?: number | null;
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

export interface UnifiedQueryResponse {
  query: string;
  intent: QueryIntent;
  confidence: number;
  reasoning: string;
  target_engine: string;
  summary: string;
  citations: SourceCitation[];
  data: Record<string, any>;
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

export interface CVBenchmark {
  evaluated?: boolean;
  total_cvs?: number;
  mean_skill_precision?: number;
  mean_skill_recall?: number;
  mean_skill_f1?: number;
  mean_fit_percentage?: number;
  fit_by_seniority?: Record<string, number>;
  avg_latency_ms?: number;
  top_missing_skills?: [string, number][];
  status?: string;
  pending_re_evaluation?: boolean;
  note?: string;
}

export interface EvalSummary {
  timestamp: string;
  total_queries?: number;
  default_retrieval_config?: string;
  ablation_table?: AblationSystemMetric[];
  splits?: Record<string, SplitResult>;
  paired_tests?: Record<string, Record<string, PairedTestResult>>;
  quality_latency_table?: QualityLatencyEntry[];
  reranker_uplift?: {
    definition?: string;
    delta_mrr?: number;
    delta_ndcg_at_10?: number;
    delta_p_at_5?: number;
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
  error?: string;
}
