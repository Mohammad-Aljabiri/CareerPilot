"""Deterministic counting and statistical aggregation engine over tech job postings using pandas."""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from careerpilot.retriever import normalize_locations
from careerpilot.router import (
    ANALYTICS_TOOL_NAMES,
    QueryPlan,
    ToolCallSpec,
    normalize_qdrant_experience_level,
    tool_call_to_query_plan,
)

logger = logging.getLogger(__name__)

DEFAULT_JOBS_FILE = (
    Path(__file__).resolve().parent.parent / "knowledge-base" / "data" / "jobs_clean.jsonl"
)

_PAY_PERIOD_MULTIPLIERS: dict[str, float] = {
    "HOURLY": 2080.0,
    "DAILY": 260.0,
    "WEEKLY": 52.0,
    "BIWEEKLY": 26.0,
    "MONTHLY": 12.0,
    "YEARLY": 1.0,
    "ANNUAL": 1.0,
    "ANNUALLY": 1.0,
}

_PAY_PERIOD_RAW_BOUNDS: dict[str, tuple[float, float]] = {
    "HOURLY": (7.25, 500.0),
    "DAILY": (50.0, 3000.0),
    "WEEKLY": (250.0, 15000.0),
    "BIWEEKLY": (500.0, 30000.0),
    "MONTHLY": (1000.0, 40000.0),
    "YEARLY": (15000.0, 1000000.0),
    "ANNUAL": (15000.0, 1000000.0),
    "ANNUALLY": (15000.0, 1000000.0),
}

_MIN_ANNUAL_USD = 15000.0
_MAX_ANNUAL_USD = 1000000.0


class PandasAnalyticsEngine:
    """Performs deterministic counts, salary statistics, and aggregations over cleaned job postings.

    Solves the hallucination pitfall of traditional LLM RAG when answering quantitative questions.
    """

    def __init__(self, data_path: Path | str | None = None) -> None:
        self.data_path = Path(data_path) if data_path else DEFAULT_JOBS_FILE
        self._df: pd.DataFrame | None = None

    @property
    def df(self) -> pd.DataFrame:
        """Lazy load cleaned job postings dataframe."""
        if self._df is None:
            self._df = self._load_data()
        return self._df

    def _load_data(self) -> pd.DataFrame:
        """Load jobs_clean.jsonl into a pandas DataFrame."""
        if not self.data_path.exists():
            logger.warning("Jobs data file '%s' not found. Creating empty DataFrame.", self.data_path)
            return pd.DataFrame()

        records = []
        with self.data_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        df = pd.DataFrame(records)
        logger.info("Loaded %d clean job records into Pandas Analytics Engine", len(df))
        return df

    @staticmethod
    def _canonicalize_skill(skill: str) -> str:
        """Resolve a skill string to its canonical TECHNICAL_SKILLS_TAXONOMY key if known."""
        from careerpilot.cv_matcher import TECHNICAL_SKILLS_TAXONOMY

        stripped = skill.strip()
        if stripped in TECHNICAL_SKILLS_TAXONOMY:
            return stripped
        lowered = stripped.lower()
        for canonical in TECHNICAL_SKILLS_TAXONOMY:
            if canonical.lower() == lowered:
                return canonical
        for canonical, patterns in TECHNICAL_SKILLS_TAXONOMY.items():
            if any(re.fullmatch(p, lowered, re.IGNORECASE) for p in patterns):
                return canonical
        return stripped

    def _skill_mask(self, skill: str, df_subset: pd.DataFrame) -> pd.Series:
        from careerpilot.cv_matcher import TECHNICAL_SKILLS_TAXONOMY

        canonical = self._canonicalize_skill(skill)
        patterns = TECHNICAL_SKILLS_TAXONOMY.get(
            canonical,
            [rf"(?<![a-z0-9]){re.escape(canonical)}(?![a-z0-9])"],
        )
        regex_pattern = "|".join(patterns)
        title_col = df_subset["title"].astype(str) if "title" in df_subset else pd.Series("", index=df_subset.index)
        desc_col = (
            df_subset["description"].astype(str)
            if "description" in df_subset
            else pd.Series("", index=df_subset.index)
        )
        return (
            title_col.str.contains(regex_pattern, case=False, na=False, regex=True)
            | desc_col.str.contains(regex_pattern, case=False, na=False, regex=True)
        )

    def count_skill(self, skill: str, df_subset: pd.DataFrame | None = None) -> int:
        """Count exact number of job postings mentioning a technical skill."""
        target_df = self.df if df_subset is None else df_subset
        if target_df.empty:
            return 0
        return int(self._skill_mask(skill, target_df).sum())

    @staticmethod
    def _extract_skills_from_query(query: str) -> list[str]:
        """Find every skill in TECHNICAL_SKILLS_TAXONOMY mentioned in a query."""
        from careerpilot.router import extract_skills_from_text

        return extract_skills_from_text(query)

    @staticmethod
    def _role_mask(role: str, df_subset: pd.DataFrame) -> pd.Series:
        """Build a boolean mask matching a role query against job titles."""
        if df_subset.empty or "title" not in df_subset:
            return pd.Series(False, index=df_subset.index, dtype=bool)

        normalized = role.strip().lower()
        normalized = re.sub(r"\bengineers\b", "engineer", normalized)
        normalized = re.sub(r"\bdevelopers\b", "developer", normalized)
        normalized = re.sub(r"\bscientists\b", "scientist", normalized)
        normalized = re.sub(r"\banalysts\b", "analyst", normalized)
        normalized = re.sub(r"\barchitects\b", "architect", normalized)
        normalized = re.sub(r"\bmanagers\b", "manager", normalized)
        normalized = re.sub(r"\bspecialists\b", "specialist", normalized)
        normalized = re.sub(r"\binterns\b", "intern", normalized)
        normalized = re.sub(r"\b(?:roles?|jobs?|positions?)\b", "", normalized).strip()

        title_series = df_subset["title"]
        if not normalized:
            return pd.Series(True, index=df_subset.index, dtype=bool)

        if "data scientist" in normalized:
            return title_series.str.contains(r"\bdata\s+scientist\b", case=False, na=False, regex=True)
        if "data engineer" in normalized:
            return title_series.str.contains(r"\bdata\s+engineer\b", case=False, na=False, regex=True)
        if "data analyst" in normalized:
            return title_series.str.contains(r"\bdata\s+analyst\b", case=False, na=False, regex=True)
        if re.search(r"\b(?:ai|machine\s+learning|ml|mlops|artificial\s+intelligence)\b", normalized):
            pattern = r"\b(?:ai|artificial\s+intelligence|machine\s+learning|ml|mlops)\b"
            return title_series.str.contains(pattern, case=False, na=False, regex=True)
        if re.search(r"\b(?:backend|back[- ]end)\b", normalized):
            return title_series.str.contains(r"\b(?:backend|back[- ]end)\b", case=False, na=False, regex=True)
        if re.search(r"\b(?:frontend|front[- ]end)\b", normalized):
            return title_series.str.contains(r"\b(?:frontend|front[- ]end)\b", case=False, na=False, regex=True)
        if re.search(r"\bfull[- ]?stack\b", normalized):
            return title_series.str.contains(r"\bfull[- ]?stack\b", case=False, na=False, regex=True)
        if re.search(r"\b(?:devops|cloud|sre|platform)\b", normalized):
            return title_series.str.contains(
                r"\b(?:devops|cloud|sre|platform)\b", case=False, na=False, regex=True
            )
        if normalized == "data":
            return title_series.str.contains(r"\bdata\b", case=False, na=False, regex=True)

        mask = pd.Series(True, index=df_subset.index, dtype=bool)
        tokens = [tok for tok in normalized.split() if len(tok) >= 3]
        for tok in tokens:
            mask = mask & title_series.str.contains(re.escape(tok), case=False, na=False)
        return mask

    @staticmethod
    def _normalize_experience_level(exp_level: str) -> str:
        """Map informal experience labels to canonical LinkedIn experience levels."""
        return normalize_qdrant_experience_level(exp_level) or exp_level.strip()

    def _apply_plan_filters(
        self,
        df: pd.DataFrame,
        plan: QueryPlan,
        *,
        include_skills: bool = True,
        include_location: bool = True,
        include_remote: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Apply composable QueryPlan filters to the DataFrame and return active filters."""
        if df.empty:
            return df, {}

        sub = df
        active_filters: dict[str, Any] = {}

        if plan.roles:
            role_mask = pd.Series(False, index=sub.index, dtype=bool)
            for role in plan.roles:
                role_mask = role_mask | self._role_mask(role, sub)
            sub = sub[role_mask]
            active_filters["roles"] = list(plan.roles)

        plan_locs = normalize_locations(plan.location, plan.locations)
        if include_location and plan_locs and "location" in sub.columns:
            loc_mask = pd.Series(False, index=sub.index, dtype=bool)
            for loc in plan_locs:
                loc_mask = loc_mask | sub["location"].str.contains(loc, case=False, na=False, regex=False)
            sub = sub[loc_mask]
            if len(plan_locs) == 1:
                active_filters["location"] = plan_locs[0]
            else:
                active_filters["locations"] = plan_locs

        effective_remote = (
            True
            if (plan.analytics_op == "remote_count" and plan.remote_allowed is None)
            else plan.remote_allowed
        )
        if include_remote and effective_remote is not None and "remote_allowed" in sub.columns:
            remote_series = sub["remote_allowed"].fillna(False).astype(bool)
            sub = sub[remote_series] if effective_remote else sub[~remote_series]
            active_filters["remote_allowed"] = effective_remote

        if plan.experience_level:
            exp_col = (
                "formatted_experience_level"
                if "formatted_experience_level" in sub.columns
                else ("experience_level" if "experience_level" in sub.columns else None)
            )
            norm_exp = self._normalize_experience_level(plan.experience_level)
            if exp_col is not None:
                sub = sub[sub[exp_col].astype(str).str.contains(norm_exp, case=False, na=False, regex=False)]
            active_filters["experience_level"] = norm_exp

        if include_skills and plan.skills:
            canonical_skills = [self._canonicalize_skill(s) for s in plan.skills]
            for skill in canonical_skills:
                sub = sub[self._skill_mask(skill, sub)]
            active_filters["skills"] = canonical_skills

        return sub, active_filters

    @staticmethod
    def _format_filters_echo(active_filters: dict[str, Any]) -> str:
        """Render active filters as a concise human-readable string."""
        parts: list[str] = []
        if active_filters.get("roles"):
            parts.append(f"roles={', '.join(active_filters['roles'])}")
        if active_filters.get("skills"):
            parts.append(f"skills={', '.join(active_filters['skills'])}")
        if active_filters.get("locations"):
            parts.append(f"locations={' | '.join(active_filters['locations'])}")
        elif active_filters.get("location"):
            parts.append(f"location={active_filters['location']}")
        if active_filters.get("remote_allowed") is not None:
            parts.append(f"remote_allowed={active_filters['remote_allowed']}")
        if active_filters.get("experience_level"):
            parts.append(f"experience_level={active_filters['experience_level']}")
        return "; ".join(parts)

    def _extract_salary_series(self, sub_df: pd.DataFrame) -> pd.Series:
        """Extract, annualize by pay_period, and filter anomalous/non-USD salary values."""
        if sub_df.empty:
            return pd.Series(dtype=float)

        has_currency = "currency" in sub_df.columns
        has_pay_period = "pay_period" in sub_df.columns

        salaries: list[float] = []
        for _, row in sub_df.iterrows():
            if has_currency:
                curr = row.get("currency")
                if pd.notna(curr) and curr is not None:
                    curr_norm = str(curr).strip().upper()
                    if curr_norm and curr_norm != "USD":
                        continue

            min_s = row.get("min_salary")
            max_s = row.get("max_salary")
            med_s = row.get("med_salary") if "med_salary" in sub_df.columns else None

            def _valid_pos(val: Any) -> float | None:
                if val is None or pd.isna(val):
                    return None
                num = float(val)
                if not math.isfinite(num) or num <= 0:
                    return None
                return num

            min_val = _valid_pos(min_s)
            max_val = _valid_pos(max_s)
            med_val = _valid_pos(med_s)

            # Reject clearly corrupt spread anomalies (e.g. min=50, max=5060 or min=145, max=145150)
            if min_val is not None and max_val is not None and max_val > min_val * 10.0:
                continue

            vals = [v for v in (med_val, min_val, max_val) if v is not None]
            if not vals:
                continue

            avg_val = sum(vals) / len(vals)

            pp_norm: str | None = None
            if has_pay_period:
                pp_raw = row.get("pay_period")
                if pd.notna(pp_raw) and pp_raw is not None and str(pp_raw).strip():
                    pp_norm = str(pp_raw).strip().upper()

            if pp_norm is not None:
                multiplier = _PAY_PERIOD_MULTIPLIERS.get(pp_norm)
                if multiplier is None:
                    continue
                low_bound, high_bound = _PAY_PERIOD_RAW_BOUNDS[pp_norm]
                if not (low_bound <= avg_val <= high_bound):
                    continue
                annual_val = avg_val * multiplier
            else:
                # Heuristic fallback only when pay_period is missing or null
                annual_val = avg_val * 2080.0 if avg_val < 500.0 else avg_val

            if not (_MIN_ANNUAL_USD <= annual_val <= _MAX_ANNUAL_USD):
                continue

            salaries.append(annual_val)

        return pd.Series(salaries, dtype=float)

    def get_salary_stats(
        self,
        title_query: str | None = None,
        location: str | None = None,
        *,
        plan: QueryPlan | None = None,
        include_location: bool = True,
    ) -> dict[str, Any]:
        """Compute min, median, mean, and max annualized salary for filtered postings."""
        if self.df.empty:
            return {
                "total_matching_postings": 0,
                "salary_reported_count": 0,
                "mean": None,
                "median": None,
                "min": None,
                "max": None,
            }

        if plan is not None:
            sub, _ = self._apply_plan_filters(
                self.df,
                plan,
                include_skills=True,
                include_location=include_location,
            )
        else:
            sub = self.df
            if include_location and location and "location" in sub.columns:
                sub = sub[sub["location"].str.contains(location, case=False, na=False, regex=False)]
            if title_query:
                sub = sub[self._role_mask(title_query, sub)]

        salary_col = self._extract_salary_series(sub)

        if salary_col.empty:
            return {
                "total_matching_postings": len(sub),
                "salary_reported_count": 0,
                "mean": None,
                "median": None,
                "min": None,
                "max": None,
            }

        return {
            "total_matching_postings": len(sub),
            "salary_reported_count": len(salary_col),
            "mean": round(float(salary_col.mean()), 2),
            "median": round(float(salary_col.median()), 2),
            "min": round(float(salary_col.min()), 2),
            "max": round(float(salary_col.max()), 2),
        }

    def count_by_criteria(
        self,
        keyword: str | None = None,
        location: str | None = None,
        remote_only: bool = False,
    ) -> int:
        """Count jobs matching combined filtering criteria."""
        if self.df.empty:
            return 0

        sub = self.df
        if keyword:
            pattern = rf"\b{re.escape(keyword)}\b"
            sub = sub[
                sub["title"].str.contains(pattern, case=False, na=False, regex=True)
                | sub["description"].str.contains(pattern, case=False, na=False, regex=True)
            ]
        if location and "location" in sub.columns:
            sub = sub[sub["location"].str.contains(location, case=False, na=False, regex=False)]
        if remote_only and "remote_allowed" in sub.columns:
            sub = sub[sub["remote_allowed"].fillna(False).astype(bool)]

        return len(sub)

    def _execute_top_skills(self, plan: QueryPlan, *, limit: int = 10) -> dict[str, Any]:
        from careerpilot.cv_matcher import TECHNICAL_SKILLS_TAXONOMY

        sub, active_filters = self._apply_plan_filters(self.df, plan, include_skills=False)
        total_matching = len(sub)
        ranked: list[dict[str, Any]] = []
        if total_matching > 0:
            for skill in TECHNICAL_SKILLS_TAXONOMY:
                c = self.count_skill(skill, df_subset=sub)
                if c > 0:
                    pct = round(c / total_matching * 100.0, 1)
                    ranked.append({"skill": skill, "count": c, "percentage": pct})

        ranked.sort(key=lambda x: (-x["count"], x["skill"]))
        top_skills = ranked[: max(1, limit)]

        role_label = ", ".join(plan.roles) if plan.roles else "all tech roles"
        filters_text = self._format_filters_echo(active_filters)
        header = f"Top requested tools & skills across **{total_matching:,}** postings"
        if filters_text:
            header += f" (filters: {filters_text})"
        lines = [header + ":\n"]
        for idx, item in enumerate(top_skills, start=1):
            lines.append(
                f"{idx}. **{item['skill']}**: {item['count']:,} postings ({item['percentage']:.1f}%)"
            )

        return {
            "type": "top_skills",
            "role_filter": role_label,
            "filters": active_filters,
            "total_postings": total_matching,
            "skills": top_skills,
            "summary": "\n".join(lines),
        }

    def _execute_compare_or_multi_skill(
        self,
        plan: QueryPlan,
        *,
        is_comparison: bool,
    ) -> dict[str, Any]:
        sub, base_filters = self._apply_plan_filters(self.df, plan, include_skills=False)
        total_scope = len(sub)
        canonical_skills = [self._canonicalize_skill(s) for s in plan.skills]

        active_filters = dict(base_filters)
        if canonical_skills:
            active_filters["skills"] = canonical_skills

        skill_entries: list[dict[str, Any]] = []
        union_mask = pd.Series(False, index=sub.index) if not sub.empty else pd.Series(dtype=bool)
        for skill in canonical_skills:
            if not sub.empty:
                mask = self._skill_mask(skill, sub)
                union_mask = union_mask | mask
                cnt = int(mask.sum())
            else:
                cnt = 0
            pct = round((cnt / total_scope * 100), 1) if total_scope > 0 else 0.0
            skill_entries.append({"skill": skill, "count": cnt, "percentage": pct})

        skill_entries.sort(key=lambda x: (-x["count"], x["skill"]))
        any_count = int(union_mask.sum()) if not sub.empty else 0
        any_pct = round((any_count / total_scope * 100), 1) if total_scope > 0 else 0.0

        filters_text = self._format_filters_echo(base_filters)
        scope_note = f" (filters: {filters_text})" if filters_text else ""
        header = (
            f"Skill demand comparison across **{total_scope:,}** tech job postings{scope_note}:"
            if is_comparison
            else f"Skill counts across **{total_scope:,}** tech job postings{scope_note}:"
        )
        lines = [header, ""]
        for entry in skill_entries:
            lines.append(
                f"- **{entry['skill']}**: {entry['count']:,} postings ({entry['percentage']:.1f}%)"
            )
        if is_comparison and len(skill_entries) >= 2:
            top_s, second_s = skill_entries[0], skill_entries[1]
            diff = top_s["count"] - second_s["count"]
            ratio = (top_s["count"] / second_s["count"]) if second_s["count"] > 0 else 0.0
            lines.append("")
            lines.append(
                f"**Comparison**: {top_s['skill']} appears in {diff:,} more postings than "
                f"{second_s['skill']} ({ratio:.2f}x)."
            )
        else:
            lines.append("")
            lines.append(
                f"**Combined (any matched skill)**: {any_count:,} postings ({any_pct:.1f}% of filtered scope)."
            )

        return {
            "type": "multi_skill_comparison" if is_comparison else "multi_skill_count",
            "skills": skill_entries,
            "any_match_count": any_count,
            "any_match_percentage": any_pct,
            "total_postings": total_scope,
            "filters": active_filters,
            "summary": "\n".join(lines),
        }

    def _execute_salary_stats(self, plan: QueryPlan) -> dict[str, Any]:
        _, active_filters = self._apply_plan_filters(self.df, plan, include_skills=True)
        stats = self.get_salary_stats(plan=plan, include_location=True)

        role_label = ", ".join(plan.roles) if plan.roles else (
            ", ".join(plan.skills) if plan.skills else "all roles"
        )
        plan_locs = normalize_locations(plan.location, plan.locations)
        loc_display = " or ".join(plan_locs) if plan_locs else None
        loc_label = f" in {loc_display}" if loc_display else ""
        filters_text = self._format_filters_echo(active_filters)
        filter_suffix = f" [Active filters: {filters_text}]" if filters_text else ""

        if stats.get("salary_reported_count", 0) > 0:
            summary = (
                f"Salary statistics for '{role_label}'{loc_label}: "
                f"Median: ${stats['median']:,.0f}, Mean: ${stats['mean']:,.0f} "
                f"(Range: ${stats['min']:,.0f} - ${stats['max']:,.0f}, "
                f"based on {stats['salary_reported_count']} postings with reported salary out of "
                f"{stats['total_matching_postings']} matching).{filter_suffix}"
            )
        elif stats.get("total_matching_postings", 0) > 0:
            us_stats = self.get_salary_stats(plan=plan, include_location=False)
            if us_stats.get("salary_reported_count", 0) > 0:
                summary = (
                    f"Found {stats['total_matching_postings']} postings for '{role_label}'{loc_label}, "
                    f"but none report explicit compensation numbers. "
                    f"Across the broader dataset, '{role_label}' has a median salary of ${us_stats['median']:,.0f} "
                    f"(Mean: ${us_stats['mean']:,.0f}, based on {us_stats['salary_reported_count']} postings).{filter_suffix}"
                )
            else:
                summary = (
                    f"Found {stats['total_matching_postings']} postings for '{role_label}'{loc_label}, "
                    f"but no compensation figures are reported in this historical snapshot.{filter_suffix}"
                )
        else:
            summary = f"No job postings found for '{role_label}'{loc_label} in this dataset snapshot.{filter_suffix}"

        return {
            "type": "salary_stats",
            "role_queried": ", ".join(plan.roles) if plan.roles else None,
            "location_queried": loc_display,
            "filters": active_filters,
            "stats": stats,
            "summary": summary,
        }

    def _execute_count(self, plan: QueryPlan) -> dict[str, Any]:
        total = len(self.df)
        sub, active_filters = self._apply_plan_filters(self.df, plan, include_skills=True)
        count = len(sub)
        pct = round((count / total * 100), 1) if total > 0 else 0.0
        filters_text = self._format_filters_echo(active_filters)

        if plan.analytics_op == "remote_count" and len(active_filters) == 1 and active_filters.get("remote_allowed") is True:
            return {
                "type": "remote_count",
                "count": count,
                "total_postings": total,
                "percentage": pct,
                "filters": active_filters,
                "summary": (
                    f"There are {count:,} fully remote tech job postings ({pct:.1f}% of the tech dataset). "
                    f"Active filters: {filters_text}."
                ),
            }

        if len(plan.skills) == 1:
            canonical_skill = self._canonicalize_skill(plan.skills[0])
            filter_note = f" (active filters: {filters_text})" if filters_text else ""
            return {
                "type": "skill_count",
                "skill": canonical_skill,
                "count": count,
                "total_postings": total,
                "percentage": pct,
                "filters": active_filters,
                "summary": (
                    f"There are {count:,} job postings ({pct:.1f}% of total) matching '{canonical_skill}'"
                    f"{filter_note}."
                ),
            }

        if active_filters:
            return {
                "type": "remote_count" if plan.analytics_op == "remote_count" else "filtered_count",
                "count": count,
                "total_postings": total,
                "percentage": pct,
                "filters": active_filters,
                "summary": (
                    f"There are {count:,} matching job postings ({pct:.1f}% of total {total:,}). "
                    f"Active filters: {filters_text}."
                ),
            }

        return {
            "type": "general_count",
            "count": total,
            "total_postings": total,
            "filters": {},
            "summary": f"The CareerPilot tech dataset contains {total:,} cleaned job postings.",
        }

    def run_tool(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a single validated analytics tool call against the job DataFrame."""
        if name not in ANALYTICS_TOOL_NAMES:
            raise ValueError(f"Unsupported analytics tool: '{name}'.")
        call_args = dict(args or {})
        spec = ToolCallSpec(name=name, args=call_args)  # type: ignore[arg-type]
        plan = tool_call_to_query_plan(spec)
        if name == "top_skills":
            limit = int(call_args.get("limit") or 10)
            return self._execute_top_skills(plan, limit=limit)
        if name == "salary_stats":
            return self._execute_salary_stats(plan)
        if name == "compare_skills":
            return self._execute_compare_or_multi_skill(plan, is_comparison=True)
        if len(plan.skills) >= 2:
            return self._execute_compare_or_multi_skill(plan, is_comparison=False)
        return self._execute_count(plan)

    def execute_tool_calls(self, tool_calls: list[ToolCallSpec | dict[str, Any]]) -> dict[str, Any]:
        """Execute one or more validated analytics tool calls and return a combined result."""
        specs: list[ToolCallSpec] = [
            tc if isinstance(tc, ToolCallSpec) else ToolCallSpec.model_validate(tc)
            for tc in tool_calls
        ]
        if not specs:
            raise ValueError("execute_tool_calls requires at least one tool call.")
        if len(specs) == 1:
            single = self.run_tool(specs[0].name, specs[0].args)
            return {**single, "tool_calls": [specs[0].model_dump()]}

        results: list[dict[str, Any]] = []
        summaries: list[str] = []
        for spec in specs:
            res = self.run_tool(spec.name, spec.args)
            results.append({"tool": spec.name, "args": spec.args, "result": res})
            summaries.append(res.get("summary", ""))

        combined_filters = {
            k: v
            for entry in results
            for k, v in (entry["result"].get("filters") or {}).items()
        }
        return {
            "type": "multi_tool_analytics",
            "tool_calls": [s.model_dump() for s in specs],
            "tool_results": results,
            "filters": combined_filters,
            "summary": "\n\n".join(s for s in summaries if s),
        }

    def execute_analytics_query(
        self,
        query_or_plan: QueryPlan,
        plan: QueryPlan | None = None,
    ) -> dict[str, Any]:
        """Execute deterministic pandas aggregation from a structured QueryPlan."""
        active_plan = query_or_plan if isinstance(query_or_plan, QueryPlan) else plan
        if active_plan is None:
            raise TypeError(
                "execute_analytics_query requires a structured QueryPlan; "
                "use TriModalRouter tool calling to plan natural-language queries."
            )

        op = active_plan.analytics_op or "count"

        if op == "top_skills":
            return self._execute_top_skills(active_plan)
        if op == "compare_skills":
            if len(active_plan.skills) >= 2:
                return self._execute_compare_or_multi_skill(active_plan, is_comparison=True)
            return self._execute_count(active_plan)
        if op == "salary_stats":
            return self._execute_salary_stats(active_plan)
        if op == "count" and len(active_plan.skills) >= 2:
            return self._execute_compare_or_multi_skill(active_plan, is_comparison=False)
        return self._execute_count(active_plan)
