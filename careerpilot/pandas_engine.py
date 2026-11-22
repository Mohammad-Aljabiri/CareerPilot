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

    def count_skill(self, skill: str) -> int:
        """Count exact number of job postings mentioning a technical skill."""
        if self.df.empty:
            return 0
        from careerpilot.cv_matcher import TECHNICAL_SKILLS_TAXONOMY

        patterns = TECHNICAL_SKILLS_TAXONOMY.get(skill, [rf"\b{re.escape(skill)}\b"])
        regex_pattern = "|".join(patterns)

        # Check in title and description
        mask = (
            self.df["title"].str.contains(regex_pattern, case=False, na=False, regex=True)
            | self.df["description"].str.contains(regex_pattern, case=False, na=False, regex=True)
        )
        return int(mask.sum())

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

        # Case 1: Skill count (e.g. "how many jobs mention Docker?")
        from careerpilot.cv_matcher import TECHNICAL_SKILLS_TAXONOMY
        for skill in TECHNICAL_SKILLS_TAXONOMY:
            if re.search(rf"\b{re.escape(skill.lower())}\b", q_lower):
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
