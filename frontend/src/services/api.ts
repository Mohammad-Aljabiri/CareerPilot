import type {
  CVMatchReport,
  EvalSummary,
  HealthResponse,
  UnifiedQueryResponse,
} from '../types';

const rawApiBaseUrl =
  import.meta.env.VITE_API_URL ??
  (import.meta.env.DEV ? 'http://127.0.0.1:8000' : '');

export const API_BASE_URL = rawApiBaseUrl.replace(/\/+$/, '');

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, {
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) {
    throw new Error(`Health check failed with status ${res.status}`);
  }
  return res.json();
}

export async function executeUnifiedQuery(
  query: string,
  options?: {
    location?: string;
    remote_allowed?: boolean;
    experience_level?: string;
    top_k?: number;
  }
): Promise<UnifiedQueryResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v1/query`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      query,
      top_k: options?.top_k ?? 5,
      location: options?.location,
      remote_allowed: options?.remote_allowed,
      experience_level: options?.experience_level,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Query failed with status ${res.status}`);
  }
  return res.json();
}

export async function matchCVText(
  text: string,
  top_k: number = 5,
  remote_only: boolean = false
): Promise<CVMatchReport> {
  const res = await fetch(`${API_BASE_URL}/api/v1/cv/match`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      text,
      top_k,
      remote_only,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `CV matching failed with status ${res.status}`);
  }
  return res.json();
}

export async function uploadCVFile(
  file: File,
  top_k: number = 5,
  remote_only: boolean = false
): Promise<CVMatchReport> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('top_k', top_k.toString());
  formData.append('remote_only', remote_only.toString());

  const res = await fetch(`${API_BASE_URL}/api/v1/cv/upload`, {
    method: 'POST',
    headers: {
      Accept: 'application/json',
    },
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `File upload failed with status ${res.status}`);
  }
  return res.json();
}

export async function fetchEvalSummary(): Promise<EvalSummary> {
  const res = await fetch(`${API_BASE_URL}/api/v1/eval/summary`, {
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch benchmark summary: ${res.status}`);
  }
  return res.json();
}
