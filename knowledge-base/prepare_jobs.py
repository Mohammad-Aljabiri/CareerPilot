import argparse
import html
import re
from pathlib import Path

import pandas as pd

# Columns we want to keep (missing ones are skipped automatically).
KEEP_COLS = [
    "job_id", "title", "company_name", "location", "description",
    "skills_desc", "formatted_experience_level", "formatted_work_type",
    "work_type", "remote_allowed", "min_salary", "max_salary", "pay_period",
    "currency", "listed_time", "job_posting_url", "application_url",
]

INCLUDE = re.compile(
    r"\b(software|developer|programmer|backend|back-end|frontend|front-end|"
    r"full[- ]?stack|machine learning|ml|mlops|ai|artificial intelligence|"
    r"generative|llm|nlp|computer vision|data scientist|data engineer|"
    r"data analyst|analytics engineer|devops|cloud|sre|site reliability|"
    r"python|research engineer|qa engineer|test engineer|security engineer|"
    r"cybersecurity|mobile|android|ios)\b",
    re.IGNORECASE,
)

EXCLUDE = re.compile(
    r"\b(sales|account executive|nurse|nursing|clinical|mechanical|civil|"
    r"electrical|chemical|construction|driver|technician|manufacturing|"
    r"recruiter|marketing|customer service|data entry|teacher)\b",
    re.IGNORECASE,
)

MIN_DESC_CHARS = 300


def clean_text(text) -> str:
    text = html.unescape(str(text))
    text = re.sub(r"</?[a-zA-Z][^>]*>", " ", text)   # strip HTML tags
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)         # collapse spaces
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)            # collapse blank lines
    return text.strip()


def main(src: Path, dst: Path) -> None:
    df = pd.read_csv(src)
    print(f"Loaded {len(df):,} rows, columns: {list(df.columns)}")

    cols = [c for c in KEEP_COLS if c in df.columns]
    df = df[cols].copy()

    # 1) drop rows without title or description
    df = df.dropna(subset=["title", "description"])

    # 2) keep tech/AI titles, drop obvious non-tech ones
    is_tech = df["title"].map(
        lambda t: bool(INCLUDE.search(t)) and not EXCLUDE.search(t)
    )
    df = df[is_tech]
    print(f"After tech/AI title filter: {len(df):,}")

    # 3) clean text
    df["title"] = df["title"].map(clean_text)
    df["description"] = df["description"].map(clean_text)
    if "skills_desc" in df.columns:
        df["skills_desc"] = df["skills_desc"].fillna("").map(clean_text)

    # 4) drop short descriptions
    df = df[df["description"].str.len() >= MIN_DESC_CHARS]
    print(f"After min-length filter: {len(df):,}")

    # 5) remove duplicate / reposted jobs
    key = (
        df["company_name"].fillna("").str.lower().str.strip() + "|"
        + df["title"].str.lower().str.strip() + "|"
        + df["description"].str.lower().str[:500]
    )
    df = df[~key.duplicated()]
    print(f"After dedupe: {len(df):,}")

    # 6) save
    df["job_id"] = df["job_id"].astype(str)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(dst, orient="records", lines=True, force_ascii=False)
    print(f"Saved {len(df):,} jobs to {dst}")

    print("\nTop titles:")
    print(df["title"].str.lower().value_counts().head(15).to_string())
    if "formatted_experience_level" in df.columns:
        print("\nExperience levels:")
        print(df["formatted_experience_level"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path, nargs="?", default=Path("postings.csv"))
    parser.add_argument("dst", type=Path, nargs="?", default=Path("data/jobs_clean.jsonl"))
    args = parser.parse_args()
    main(args.src, args.dst)
