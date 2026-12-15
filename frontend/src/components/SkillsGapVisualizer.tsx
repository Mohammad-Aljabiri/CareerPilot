import React from 'react';
import {
  Award,
  CheckCircle2,
  AlertTriangle,
  Lightbulb,
  ExternalLink,
  User,
  Briefcase,
  Layers,
} from 'lucide-react';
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

export const SkillsGapVisualizer: React.FC<SkillsGapVisualizerProps> = ({ report }) => {
  const profile = report.candidate_profile;
  const hasExtractedSkills =
    (profile.technical_skills?.length || 0) + (profile.tools_and_frameworks?.length || 0) > 0;

  return (
    <div className="flex flex-col gap-6">
      {/* Candidate Profile Summary Header Card */}
      <div className="rounded-2xl border border-stone-200/90 bg-white p-6 shadow-2xs dark:border-stone-800 dark:bg-stone-900">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-stone-100 pb-4 dark:border-stone-800">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-stone-100 text-stone-800 dark:bg-stone-800 dark:text-stone-200">
              <User className="h-4 w-4" />
            </div>
            <div>
              <h2 className="font-serif text-lg font-bold text-stone-900 dark:text-stone-100">
                {profile.candidate_name || 'Candidate Profile'}
              </h2>
              <p className="text-xs text-stone-500 dark:text-stone-400 font-mono">
                {profile.experience_level}
                {profile.years_of_experience != null &&
                  ` • ~${profile.years_of_experience} yrs experience`}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5 rounded-lg border border-stone-200 px-2.5 py-1 text-xs font-mono text-stone-600 dark:border-stone-700 dark:text-stone-300">
            <Briefcase className="h-3.5 w-3.5 text-stone-400" />
            <span>Evaluated against {report.total_jobs_evaluated} roles</span>
          </div>
        </div>

        {/* Extracted Skills */}
        <div className="mt-4 flex flex-col gap-3">
          {profile.target_roles && profile.target_roles.length > 0 && (
            <div className="flex items-center gap-2 flex-wrap text-xs font-mono">
              <span className="text-stone-400">Target Roles:</span>
              {profile.target_roles.map((role, idx) => (
                <span
                  key={idx}
                  className="rounded bg-stone-100 px-2 py-0.5 text-stone-800 dark:bg-stone-800 dark:text-stone-200"
                >
                  {formatRoleTitle(role)}
                </span>
              ))}
            </div>
          )}

          {profile.education && profile.education.length > 0 && (
            <div className="flex items-baseline gap-2 flex-wrap text-xs font-mono">
              <span className="text-stone-400">Education:</span>
              {profile.education.map((edu, idx) => (
                <span
                  key={idx}
                  className="rounded bg-stone-100 px-2 py-0.5 text-stone-800 dark:bg-stone-800 dark:text-stone-200"
                >
                  {edu}
                </span>
              ))}
            </div>
          )}

          <div>
            <span className="text-xs font-mono text-stone-400">
              Extracted Technical Skills:
            </span>
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {hasExtractedSkills ? (
                <>
                  {(profile.technical_skills || []).map((skill, idx) => (
                    <span
                      key={`tech-${idx}`}
                      className="rounded border border-stone-200 bg-stone-50 px-2 py-0.5 text-xs font-mono text-stone-800 dark:border-stone-700 dark:bg-stone-800 dark:text-stone-200"
                    >
                      {skill}
                    </span>
                  ))}
                  {(profile.tools_and_frameworks || []).map((tool, idx) => (
                    <span
                      key={`tool-${idx}`}
                      className="rounded border border-stone-200 bg-stone-50 px-2 py-0.5 text-xs font-mono text-stone-700 dark:border-stone-700 dark:bg-stone-800 dark:text-stone-300"
                    >
                      {tool}
                    </span>
                  ))}
                </>
              ) : (
                <span className="text-xs font-mono text-stone-400 italic">None detected</span>
              )}
            </div>
          </div>
        </div>

        {/* Top Market Gaps */}
        {report.common_missing_skills && report.common_missing_skills.length > 0 && (
          <div className="mt-4.5 rounded-xl border border-stone-200 bg-stone-50/70 p-3.5 dark:border-stone-800 dark:bg-stone-800/40">
            <div className="flex items-center gap-2 text-xs font-semibold text-stone-800 dark:text-stone-200">
              <Layers className="h-3.5 w-3.5 text-accent" />
              <span>High-Frequency Market Skill Gaps:</span>
            </div>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {report.common_missing_skills.map(([skill, count], idx) => (
                <span
                  key={idx}
                  className="inline-flex items-center gap-1 rounded border border-stone-300 bg-white px-2 py-0.5 text-xs font-mono text-stone-800 dark:border-stone-700 dark:bg-stone-900 dark:text-stone-200"
                >
                  <span>{skill}</span>
                  <span className="text-stone-400 text-[10px]">({count}x)</span>
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Top Matching Roles */}
      <div className="flex flex-col gap-3.5">
        <h3 className="text-xs font-mono uppercase tracking-wider text-stone-400 dark:text-stone-500">
          Ranked Matching Roles & Gap Analysis
        </h3>

        {report.top_matches.map((match) => {
          const fit = match.fit_display_pct ?? match.fit_percentage;

          return (
            <div
              key={match.job_id}
              className="rounded-xl border border-stone-200 bg-white p-5 dark:border-stone-800 dark:bg-stone-900 shadow-2xs"
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 flex-wrap">
                    <h4 className="font-serif text-base font-bold text-stone-900 dark:text-stone-100">
                      {match.title}
                    </h4>
                    {match.remote_allowed && (
                      <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[11px] font-mono text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300">
                        Remote Allowed
                      </span>
                    )}
                    {match.seniority_match === 'stretch' && (
                      <span className="rounded bg-amber-50 px-1.5 py-0.5 text-[11px] font-mono text-amber-700 dark:bg-amber-950/60 dark:text-amber-300">
                        Stretch role
                      </span>
                    )}
                  </div>
                  <div className="mt-1 flex items-center gap-2 text-xs text-stone-600 dark:text-stone-400 font-mono">
                    <span className="font-semibold text-stone-800 dark:text-stone-200">
                      {match.company_name}
                    </span>
                    {match.location && <span>• {match.location}</span>}
                    {match.experience_level && <span>• {match.experience_level}</span>}
                  </div>
                </div>

                <div className="flex items-center gap-2.5">
                  <div className="flex items-center gap-1.5 rounded-lg border border-stone-200 bg-stone-50 px-2.5 py-1 text-xs font-mono font-semibold text-stone-800 dark:border-stone-700 dark:bg-stone-800 dark:text-stone-100">
                    <Award className="h-3.5 w-3.5 text-accent" />
                    <span>
                      {fit.toFixed(0)}% Skill match ({match.matched_skills.length}/{match.required_count ?? match.required_skills.length})
                    </span>
                  </div>

                  {match.job_posting_url && (
                    <a
                      href={match.job_posting_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="flex items-center gap-1 rounded-lg border border-stone-200 px-2 py-1 text-xs font-mono text-stone-600 hover:text-accent dark:border-stone-700 dark:text-stone-400 dark:hover:text-accent transition-colors"
                    >
                      <span>LinkedIn</span>
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  )}
                </div>
              </div>

              {/* Skills breakdown: Matched vs Missing */}
              <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="rounded-xl border border-stone-200/80 bg-stone-50/70 p-3.5 dark:border-stone-800 dark:bg-stone-800/40">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-stone-800 dark:text-stone-200">
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                    <span>Matching Skills ({match.matched_skills.length})</span>
                  </div>
                  <div className="mt-2 flex flex-wrap gap-1 font-mono text-xs">
                    {match.matched_skills.length > 0 ? (
                      match.matched_skills.map((s, idx) => (
                        <span
                          key={idx}
                          className="rounded border border-stone-200 bg-white px-2 py-0.5 text-stone-800 dark:border-stone-700 dark:bg-stone-900 dark:text-stone-200"
                        >
                          {s}
                        </span>
                      ))
                    ) : (
                      <span className="text-xs text-stone-400 italic">None detected</span>
                    )}
                  </div>
                </div>

                <div className="rounded-xl border border-stone-200/80 bg-stone-50/70 p-3.5 dark:border-stone-800 dark:bg-stone-800/40">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-stone-800 dark:text-stone-200">
                    <AlertTriangle className="h-3.5 w-3.5 text-accent" />
                    <span>Missing Requirements ({match.missing_skills.length})</span>
                  </div>
                  <div className="mt-2 flex flex-wrap gap-1 font-mono text-xs">
                    {match.missing_skills.length > 0 ? (
                      match.missing_skills.map((s, idx) => (
                        <span
                          key={idx}
                          className="rounded border border-stone-200 bg-white px-2 py-0.5 text-accent font-medium dark:border-stone-700 dark:bg-stone-900"
                        >
                          {s}
                        </span>
                      ))
                    ) : match.matched_skills.length > 0 ? (
                      <span className="text-xs text-emerald-600 dark:text-emerald-400">
                        All technical skills matched!
                      </span>
                    ) : (
                      <span className="text-xs text-stone-400 italic">
                        No canonical technical skills listed
                      </span>
                    )}
                  </div>
                </div>
              </div>

              {/* Actionable recommendations */}
              {match.recommendations && match.recommendations.length > 0 && (
                <div className="mt-3.5 flex items-start gap-2.5 rounded-lg border border-stone-200/60 bg-stone-50/60 p-3 text-xs leading-relaxed text-stone-700 dark:border-stone-800/60 dark:bg-stone-800/40 dark:text-stone-300">
                  <Lightbulb className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent" />
                  <div className="flex flex-col gap-1">
                    {match.recommendations.map((rec, idx) => (
                      <span key={idx}>{rec}</span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
