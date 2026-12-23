import React from 'react';
import { ExternalLink } from 'lucide-react';
import type { CVMatchReport } from '../types';

interface SkillsGapVisualizerProps {
  report: CVMatchReport;
}

const ROLE_ACRONYMS: Record<string, string> = {
  ai: 'AI',
  ml: 'ML',
  nlp: 'NLP',
  qa: 'QA',
  sre: 'SRE',
  'ui/ux': 'UI/UX',
  devops: 'DevOps',
};

function formatRoleTitle(role: string): string {
  return role.replace(
    /\b(ui\/ux|ai|ml|nlp|qa|sre|devops)\b/gi,
    (match) => ROLE_ACRONYMS[match.toLowerCase()] ?? match
  );
}

function getInitials(name?: string): string {
  if (!name || !name.trim()) return 'CP';
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

export const SkillsGapVisualizer: React.FC<SkillsGapVisualizerProps> = ({ report }) => {
  const profile = report.candidate_profile;
  const isOffline = report.mode === 'offline' || report.skills_evaluated === false;
  const technicalSkills = profile.technical_skills || [];
  const toolsAndFrameworks = profile.tools_and_frameworks || [];
  const allSkills = [...technicalSkills, ...toolsAndFrameworks];
  const totalSkillsCount = allSkills.length;
  const initials = getInitials(profile.candidate_name);

  return (
    <div className="flex flex-col gap-5">
      {isOffline ? (
        <div
          role="status"
          className="rounded-xl border border-[var(--amber-border)] bg-[var(--amber-bg)] px-4 py-3 text-xs leading-relaxed text-[var(--amber-text)]"
        >
          Offline CV match — showing top{' '}
          <span className="font-mono tabular-nums">{report.top_matches.length}</span> similar roles via hybrid search + reranker. Profile extraction, skill-gap percentages, and seniority stretch tags require online mode.
        </div>
      ) : (
        /* Top Summary Row */
        <div className="grid grid-cols-1 items-stretch gap-4 lg:grid-cols-12">
        {/* Left: Combined Profile & Skills Card */}
        <section className="flex flex-col justify-between rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 lg:col-span-7">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5 min-w-0">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[var(--bg-elevated)] text-xs font-semibold tracking-tight text-[var(--text-primary)]">
                  {initials}
                </div>
                <div className="min-w-0">
                  <h2 className="truncate text-sm font-semibold tracking-tight text-[var(--text-primary)]">
                    {profile.candidate_name || 'Candidate profile'}
                  </h2>
                  <p className="text-xs text-[var(--text-muted)]">
                    {profile.experience_level}
                    {profile.years_of_experience != null && (
                      <span className="tabular-nums"> · ~{profile.years_of_experience} yrs</span>
                    )}
                  </p>
                </div>
              </div>

              <span className="text-[11px] text-[var(--text-muted)]">
                Evaluated against{' '}
                <span className="font-mono tabular-nums">{report.total_jobs_evaluated}</span> roles
              </span>
            </div>

            {(profile.target_roles?.length > 0 || profile.education?.length > 0) && (
              <dl className="mt-3 grid grid-cols-1 gap-x-4 gap-y-1.5 border-t border-[var(--border-hairline)] pt-2.5 text-xs sm:grid-cols-2">
                {profile.target_roles && profile.target_roles.length > 0 && (
                  <div>
                    <dt className="text-[11px] text-[var(--text-muted)]">Target role</dt>
                    <dd className="text-[var(--text-primary)]">
                      {profile.target_roles.map(formatRoleTitle).join(' · ')}
                    </dd>
                  </div>
                )}

                {profile.education && profile.education.length > 0 && (
                  <div>
                    <dt className="text-[11px] text-[var(--text-muted)]">Education</dt>
                    <dd className="flex flex-col gap-0.5 text-[var(--text-primary)]">
                      {profile.education.map((edu, idx) => (
                        <span key={idx} className="leading-snug">
                          {edu}
                        </span>
                      ))}
                    </dd>
                  </div>
                )}
              </dl>
            )}
          </div>

          {/* Skills directly below inside same card */}
          <div className="mt-3 border-t border-[var(--border-hairline)] pt-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold tracking-tight text-[var(--text-primary)]">
                Skills
              </h3>
              <span className="font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
                {totalSkillsCount}
              </span>
            </div>

            {totalSkillsCount === 0 ? (
              <p className="mt-1.5 text-xs text-[var(--text-muted)]">No technical skills detected.</p>
            ) : (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {allSkills.map((skill, idx) => (
                  <span
                    key={`skill-${idx}`}
                    className="rounded-md bg-[var(--bg-elevated)] px-2 py-0.5 text-[11px] text-[var(--text-primary)]"
                  >
                    {skill}
                  </span>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* Right: Common Skill Gaps Card */}
        <section className="flex flex-col rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 lg:col-span-5">
          <h3 className="text-sm font-semibold tracking-tight text-[var(--text-primary)]">
            Common skill gaps
          </h3>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Requirements most frequently missing across top matches.
          </p>

          {report.common_missing_skills && report.common_missing_skills.length > 0 ? (
            <div className="mt-3 flex flex-wrap content-start gap-1.5">
              {report.common_missing_skills.map(([skill, count], idx) => (
                <span
                  key={idx}
                  className="inline-flex items-center gap-1 rounded-md bg-[var(--amber-bg)] px-2 py-0.5 text-[11px] font-medium text-[var(--amber-text)]"
                >
                  <span>{skill}</span>
                  <span className="font-mono tabular-nums opacity-80">· {count}x</span>
                </span>
              ))}
            </div>
          ) : (
            <p className="mt-3 text-xs text-[var(--text-muted)]">
              No common skill gaps identified across your top matching roles.
            </p>
          )}
        </section>
      </div>
      )}

      {/* Full-Width Matching Roles Section (2-Column Grid) */}
      <section className="flex flex-col gap-3">
        <div className="flex items-center justify-between px-0.5">
          <h3 className="text-sm font-semibold tracking-tight text-[var(--text-primary)]">
            Matching roles
          </h3>
          <span className="font-mono text-xs tabular-nums text-[var(--text-muted)]">
            {report.top_matches.length} {report.top_matches.length === 1 ? 'role' : 'roles'}
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3.5 lg:grid-cols-2">
          {report.top_matches.map((match) => {
            const fit = Math.max(0, Math.min(100, match.fit_display_pct ?? match.fit_percentage));
            const totalRequired = match.required_count ?? match.required_skills.length;

            return (
              <article
                key={match.job_id}
                className="flex flex-col justify-between rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5"
              >
                <div>
                  {/* Header row */}
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <h4 className="text-sm font-semibold leading-snug tracking-tight text-[var(--text-primary)]">
                          {match.title}
                        </h4>
                        {match.remote_allowed && (
                          <span className="rounded bg-[var(--emerald-bg)] px-1.5 py-0.5 text-[10px] font-medium leading-none text-[var(--emerald-text)]">
                            Remote
                          </span>
                        )}
                        {!isOffline && match.seniority_match === 'stretch' && (
                          <span className="rounded bg-[var(--amber-bg)] px-1.5 py-0.5 text-[10px] font-medium leading-none text-[var(--amber-text)]">
                            Stretch
                          </span>
                        )}
                      </div>

                      <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-[var(--text-muted)]">
                        <span className="font-medium text-[var(--text-primary)]">
                          {match.company_name}
                        </span>
                        {match.location && <span>{match.location}</span>}
                        {match.experience_level && <span>{match.experience_level}</span>}
                      </div>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      {!isOffline && (
                        <span className="font-mono text-xs font-semibold tabular-nums text-[var(--text-primary)]">
                          {fit.toFixed(0)}%{' '}
                          <span className="font-normal text-[var(--text-muted)]">
                            ({match.matched_skills.length}/{totalRequired})
                          </span>
                        </span>
                      )}

                      {match.job_posting_url && (
                        <a
                          href={match.job_posting_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2 py-1 text-[11px] font-medium text-[var(--text-primary)] hover:border-[var(--accent-border)] hover:text-[var(--accent)] transition-colors"
                        >
                          <span>LinkedIn</span>
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>
                  </div>

                  {isOffline ? (
                    match.section_snippet && (
                      <p className="mt-2.5 border-t border-[var(--border-hairline)] pt-2.5 text-xs leading-relaxed text-[var(--text-muted)]">
                        {match.section_snippet}
                        {match.section_snippet.length >= 200 ? '…' : ''}
                      </p>
                    )
                  ) : (
                    /* Compact inline Matched & Missing sections */
                    <div className="mt-2.5 grid grid-cols-1 gap-2.5 border-t border-[var(--border-hairline)] pt-2.5 sm:grid-cols-2">
                      <div>
                        <div className="flex items-center gap-1.5 text-[11px] font-medium text-[var(--text-muted)]">
                          <span className="h-1.5 w-1.5 rounded-full bg-[#10B981]" />
                          <span>
                            Matched (<span className="font-mono tabular-nums">{match.matched_skills.length}</span>)
                          </span>
                        </div>
                        <div className="mt-1.5 flex flex-wrap gap-1.5">
                          {match.matched_skills.length > 0 ? (
                            match.matched_skills.map((s, idx) => (
                              <span
                                key={idx}
                                className="rounded-md bg-[var(--bg-elevated)] px-2 py-0.5 text-[11px] text-[var(--text-primary)]"
                              >
                                {s}
                              </span>
                            ))
                          ) : (
                            <span className="text-[11px] text-[var(--text-muted)]">None detected</span>
                          )}
                        </div>
                      </div>

                      <div>
                        <div className="text-[11px] font-medium text-[var(--text-muted)]">
                          Missing (<span className="font-mono tabular-nums">{match.missing_skills.length}</span>)
                        </div>
                        <div className="mt-1.5 flex flex-wrap gap-1.5">
                          {match.missing_skills.length > 0 ? (
                            match.missing_skills.map((s, idx) => (
                              <span
                                key={idx}
                                className="rounded-md bg-[var(--amber-bg)] px-2 py-0.5 text-[11px] text-[var(--amber-text)]"
                              >
                                {s}
                              </span>
                            ))
                          ) : match.matched_skills.length > 0 ? (
                            <span className="text-[11px] text-[var(--emerald-text)]">
                              All listed skills matched
                            </span>
                          ) : (
                            <span className="text-[11px] text-[var(--text-muted)]">
                              No technical skills listed
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                {/* Compact gap advice line */}
                {!isOffline && match.recommendations && match.recommendations.length > 0 && (
                  <div className="mt-2 border-t border-[var(--border-hairline)] pt-2 text-[11px] leading-relaxed text-[var(--text-muted)]">
                    {match.recommendations.map((rec, idx) => (
                      <p key={idx}>{rec}</p>
                    ))}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      </section>
    </div>
  );
};
