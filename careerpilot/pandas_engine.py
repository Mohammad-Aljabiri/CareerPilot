"""Deterministic counting and statistical aggregation engine over tech job postings using pandas."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_JOBS_FILE = (
    Path(__file__).resolve().parent.parent / "knowledge-base" / "data" / "jobs_clean.jsonl"
)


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

    def count_skill(self, skill: str, df_subset: pd.DataFrame | None = None) -> int:
        """Count exact number of job postings mentioning a technical skill."""
        target_df = self.df if df_subset is None else df_subset
        if target_df.empty:
            return 0
        from careerpilot.cv_matcher import TECHNICAL_SKILLS_TAXONOMY

        patterns = TECHNICAL_SKILLS_TAXONOMY.get(skill, [rf"\b{re.escape(skill)}\b"])
        regex_pattern = "|".join(patterns)

        mask = (
            target_df["title"].str.contains(regex_pattern, case=False, na=False, regex=True)
            | target_df["description"].str.contains(regex_pattern, case=False, na=False, regex=True)
        )
        return int(mask.sum())

    def _skill_mask(self, skill: str, df_subset: pd.DataFrame) -> pd.Series:
        from careerpilot.cv_matcher import TECHNICAL_SKILLS_TAXONOMY

        patterns = TECHNICAL_SKILLS_TAXONOMY.get(skill, [rf"\b{re.escape(skill)}\b"])
        regex_pattern = "|".join(patterns)
        return (
            df_subset["title"].str.contains(regex_pattern, case=False, na=False, regex=True)
            | df_subset["description"].str.contains(regex_pattern, case=False, na=False, regex=True)
        )

    @staticmethod
    def _extract_skills_from_query(query: str) -> list[str]:
        """Find every skill in TECHNICAL_SKILLS_TAXONOMY mentioned in a query."""
        from careerpilot.cv_matcher import TECHNICAL_SKILLS_TAXONOMY

        q_lower = query.lower()
        matched: list[str] = []
        for skill, patterns in TECHNICAL_SKILLS_TAXONOMY.items():
            name_lower = skill.lower()
            # Use lookaround boundaries for symbols like C++, C#, .NET, Node.js
            name_pat = rf"(?<![a-z0-9]){re.escape(name_lower)}(?![a-z0-9])"
            if re.search(name_pat, q_lower):
                matched.append(skill)
                continue
            # Also allow matching explicit taxonomy aliases (except generic single-letter 'R')
            if skill != "R" and any(re.search(p, q_lower) for p in patterns):
                matched.append(skill)
        return matched

    def _extract_salary_series(self, sub_df: pd.DataFrame) -> pd.Series:
        """Extract and annualize salary values from min_salary and max_salary columns."""
        if sub_df.empty:
            return pd.Series(dtype=float)

        salaries: list[float] = []
        for _, row in sub_df.iterrows():
            min_s = row.get("min_salary")
            max_s = row.get("max_salary")
            med_s = row.get("med_salary") if "med_salary" in row else None

            # Collect non-null positive numeric values
            vals = [
                float(v)
                for v in [med_s, min_s, max_s]
                if pd.notna(v) and v is not None and float(v) > 0
            ]
            if not vals:
                continue

            avg_val = sum(vals) / len(vals)
            # If rate is clearly hourly (< 500), convert to standard full-time annual salary (2,080 hours)
            if avg_val < 500:
                avg_val *= 2080.0

            salaries.append(avg_val)

        return pd.Series(salaries, dtype=float)

    def get_salary_stats(
        self,
        title_query: str | None = None,
        location: str | None = None,
    ) -> dict[str, Any]:
        """Compute min, median, mean, and max salary for a given role and/or location."""
        if self.df.empty:
            return {
                "total_matching_postings": 0,
                "salary_reported_count": 0,
                "mean": None,
                "median": None,
                "min": None,
                "max": None,
            }

        sub = self.df
        if location:
            sub = sub[sub["location"].str.contains(re.escape(location), case=False, na=False)]

        if title_query:
            # Normalize title query (stemming plurals like 'engineers' -> 'engineer')
            normalized = title_query.strip().lower()
            normalized = re.sub(r"\bengineers\b", "engineer", normalized)
            normalized = re.sub(r"\bdevelopers\b", "developer", normalized)
            normalized = re.sub(r"\bscientists\b", "scientist", normalized)
            normalized = re.sub(r"\banalysts\b", "analyst", normalized)

            # Check domain role patterns
            if re.search(r"\b(?:ai|machine\s+learning|ml|mlops|artificial\s+intelligence)\b", normalized):
                pattern = r"\b(?:ai|artificial\s+intelligence|machine\s+learning|ml|mlops)\b"
                sub = sub[sub["title"].str.contains(pattern, case=False, na=False, regex=True)]
            elif "backend" in normalized:
                sub = sub[sub["title"].str.contains(r"\b(?:backend|back[- ]end)\b", case=False, na=False, regex=True)]
            elif "frontend" in normalized:
                sub = sub[sub["title"].str.contains(r"\b(?:frontend|front[- ]end)\b", case=False, na=False, regex=True)]
            elif "data engineer" in normalized:
                sub = sub[sub["title"].str.contains(r"\bdata\s+engineer\b", case=False, na=False, regex=True)]
            elif "data scientist" in normalized:
                sub = sub[sub["title"].str.contains(r"\bdata\s+scientist\b", case=False, na=False, regex=True)]
            else:
                # Fallback to direct token contains
                tokens = normalized.split()
                for tok in tokens:
                    if len(tok) >= 3:
                        sub = sub[sub["title"].str.contains(re.escape(tok), case=False, na=False)]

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
        if location:
            sub = sub[sub["location"].str.contains(re.escape(location), case=False, na=False)]
        if remote_only and "remote_allowed" in sub:
            sub = sub[sub["remote_allowed"] == True]

        return len(sub)

    def execute_analytics_query(self, query: str) -> dict[str, Any]:
        """Parse natural language quantitative query and execute deterministic pandas aggregation."""
        q_lower = query.lower()

        # Case 0: Most requested / top skills or tools (optionally filtered by role)
        if re.search(
            r"\b(?:most\s+(?:requested|popular|common|in[- ]demand)|top\s+\d*\s*(?:tools|skills|technologies|languages))\b",
            q_lower,
        ):
            from careerpilot.cv_matcher import TECHNICAL_SKILLS_TAXONOMY

            sub = self.df
            role_label = "all tech roles"
            role_patterns = [
                ("data roles", r"\bdata\b"),
                ("AI / ML roles", r"\b(?:ai|artificial\s+intelligence|machine\s+learning|ml|mlops)\b"),
                ("backend roles", r"\b(?:backend|back[- ]end)\b"),
                ("frontend roles", r"\b(?:frontend|front[- ]end)\b"),
                ("DevOps / cloud roles", r"\b(?:devops|cloud|sre|platform)\b"),
            ]
            for label, pat in role_patterns:
                if re.search(pat, q_lower) and not sub.empty:
                    filtered = sub[sub["title"].str.contains(pat, case=False, na=False, regex=True)]
                    if not filtered.empty:
                        sub = filtered
                        role_label = label
                    break

            total_matching = len(sub)
            ranked: list[dict[str, Any]] = []
            for skill in TECHNICAL_SKILLS_TAXONOMY:
                c = self.count_skill(skill, df_subset=sub)
                if c > 0:
                    pct = round(c / total_matching * 100.0, 1) if total_matching else 0.0
                    ranked.append({"skill": skill, "count": c, "percentage": pct})

            ranked.sort(key=lambda x: (-x["count"], x["skill"]))
            top_skills = ranked[:10]
            lines = [
                f"Top requested tools & skills across **{total_matching:,} {role_label}** postings:\n"
            ]
            for idx, item in enumerate(top_skills, start=1):
                lines.append(
                    f"{idx}. **{item['skill']}**: {item['count']:,} postings ({item['percentage']:.1f}%)"
                )
            return {
                "type": "top_skills",
                "role_filter": role_label,
                "total_postings": total_matching,
                "skills": top_skills,
                "summary": "\n".join(lines),
            }

        # Case 1: Skill count or multi-skill comparison (e.g. "Docker, Kubernetes, or AWS", "Python vs TypeScript")
        matched_skills = self._extract_skills_from_query(query)
        if len(matched_skills) == 1:
            skill = matched_skills[0]
            count = self.count_skill(skill)
            total = len(self.df)
            pct = (count / total * 100) if total > 0 else 0
            return {
                "type": "skill_count",
                "skill": skill,
                "count": count,
                "total_postings": total,
                "percentage": round(pct, 1),
                "summary": f"There are {count:,} job postings ({pct:.1f}% of total) mentioning '{skill}' in the dataset.",
            }
        if len(matched_skills) >= 2:
            total = len(self.df)
            is_comparison = bool(re.search(r"\b(?:vs\.?|versus|compare|comparison)\b", q_lower))
            skill_entries: list[dict[str, Any]] = []
            union_mask = pd.Series(False, index=self.df.index) if not self.df.empty else pd.Series(dtype=bool)
            for skill in matched_skills:
                if not self.df.empty:
                    mask = self._skill_mask(skill, self.df)
                    union_mask = union_mask | mask
                    cnt = int(mask.sum())
                else:
                    cnt = 0
                pct = round((cnt / total * 100), 1) if total > 0 else 0.0
                skill_entries.append({"skill": skill, "count": cnt, "percentage": pct})

            skill_entries.sort(key=lambda x: (-x["count"], x["skill"]))
            any_count = int(union_mask.sum()) if not self.df.empty else 0
            any_pct = round((any_count / total * 100), 1) if total > 0 else 0.0

            header = (
                f"Skill demand comparison across **{total:,}** tech job postings:"
                if is_comparison
                else f"Skill counts across **{total:,}** tech job postings:"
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
                    f"**Combined (any matched skill)**: {any_count:,} postings ({any_pct:.1f}% of dataset)."
                )

            return {
                "type": "multi_skill_comparison" if is_comparison else "multi_skill_count",
                "skills": skill_entries,
                "any_match_count": any_count,
                "any_match_percentage": any_pct,
                "total_postings": total,
                "summary": "\n".join(lines),
            }

        # Case 2: Salary question
        if any(w in q_lower for w in ("salary", "pay", "compensation", "earn", "wage")):
            # Extract location if mentioned (e.g. "in Austin", "in San Francisco", "in Texas")
            loc_match = re.search(r"\bin\s+([a-zA-Z\s,]+?)(?:\s+roles|\s+jobs|\?|$)", q_lower)
            location = loc_match.group(1).strip() if loc_match else None
            if location:
                location = re.sub(r"\b(?:roles|jobs|positions)\b", "", location).strip().title()

            # Extract role (e.g. "for AI engineers", "of backend developers")
            role_match = re.search(
                r"(?:for|of)\s+([a-zA-Z\s]+?)(?:\s+in|\s+roles|\s+jobs|\?|$)", q_lower
            )
            role = role_match.group(1).strip() if role_match else None

            stats = self.get_salary_stats(title_query=role, location=location)

            role_label = role or "all roles"
            loc_label = f" in {location.title()}" if location else ""

            if stats.get("salary_reported_count", 0) > 0:
                summary = (
                    f"Salary statistics for '{role_label}'{loc_label}: "
                    f"Median: ${stats['median']:,.0f}, Mean: ${stats['mean']:,.0f} "
                    f"(Range: ${stats['min']:,.0f} - ${stats['max']:,.0f}, "
                    f"based on {stats['salary_reported_count']} postings with reported salary out of {stats['total_matching_postings']} matching)."
                )
            elif stats.get("total_matching_postings", 0) > 0:
                # Role exists in location, but none report explicit salary -> check national benchmark
                us_stats = self.get_salary_stats(title_query=role)
                if us_stats.get("salary_reported_count", 0) > 0:
                    summary = (
                        f"Found {stats['total_matching_postings']} postings for '{role_label}'{loc_label}, "
                        f"but none report explicit compensation numbers. "
                        f"Across the full US dataset, '{role_label}' has a median salary of ${us_stats['median']:,.0f} "
                        f"(Mean: ${us_stats['mean']:,.0f}, based on {us_stats['salary_reported_count']} postings)."
                    )
                else:
                    summary = (
                        f"Found {stats['total_matching_postings']} postings for '{role_label}'{loc_label}, "
                        f"but no compensation figures are reported in this historical snapshot."
                    )
            else:
                summary = f"No job postings found for '{role_label}'{loc_label} in this dataset snapshot."

            return {
                "type": "salary_stats",
                "role_queried": role,
                "location_queried": location,
                "stats": stats,
                "summary": summary,
            }

        # Case 3: Remote count
        if "remote" in q_lower:
            count = self.count_by_criteria(remote_only=True)
            total = len(self.df)
            pct = (count / total * 100) if total > 0 else 0
            return {
                "type": "remote_count",
                "count": count,
                "total_postings": total,
                "percentage": round(pct, 1),
                "summary": f"There are {count:,} fully remote tech job postings ({pct:.1f}% of the tech dataset).",
            }

        # Generic count
        total = len(self.df)
        return {
            "type": "general_count",
            "total_postings": total,
            "summary": f"The CareerPilot tech dataset contains {total:,} cleaned job postings.",
        }
