import html
import re
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")
OUT_CSV = Path("data/jobs_10k.csv")
TARGET_N = 10_000
RANDOM_SEED = 42

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Dataset-level cleaning safe for Jaccard, TF-IDF, and BERT."""
    text = html.unescape(text)                  # &amp; -> &, &nbsp; -> space
    text = HTML_TAG_RE.sub(" ", text)           # strip stray HTML tags
    text = URL_RE.sub(" ", text)                # remove raw apply URLs
    text = text.replace("\x00", " ")            # remove null bytes
    text = WHITESPACE_RE.sub(" ", text).strip() # collapse newlines/tabs/spaces
    return text


def join_unique(values: pd.Series) -> str:
    return "|".join(sorted({str(v).strip() for v in values if pd.notna(v)}))


def main():
    print("1. Loading raw postings.csv...")
    postings = pd.read_csv(
        DATA_DIR / "postings.csv",
        usecols=["job_id", "title", "description", "skills_desc"],
        low_memory=False,
    )
    print(f"   Raw rows loaded: {len(postings):,}")

    # Drop duplicate job_ids first
    postings = postings.drop_duplicates(subset=["job_id"]).copy()

    # Clean text columns
    print("2. Cleaning text fields...")
    for col in ("title", "description", "skills_desc"):
        postings[col] = [
            clean_text(x) for x in postings[col].fillna("").astype(str)
        ]

    # Combine title + description + optional skills_desc into one searchable field
    postings["text"] = [
        WHITESPACE_RE.sub(" ", f"{t}. {d} {s}").strip()
        for t, d, s in zip(
            postings["title"], postings["description"], postings["skills_desc"]
        )
    ]

    # Drop rows with missing/very short descriptions (< 25 words)
    postings["word_count"] = [len(t.split()) for t in postings["text"]]
    before_short = len(postings)
    postings = postings[
        (postings["title"] != "") & (postings["word_count"] >= 25)
    ].copy()
    print(f"   Dropped empty/short (<25 words) postings: {before_short - len(postings):,}")

    # Drop exact duplicate job texts (reposted jobs skew top-k Precision/NDCG)
    before_dedup = len(postings)
    postings = postings.drop_duplicates(subset=["title", "description"]).copy()
    print(f"   Dropped duplicate reposts: {before_dedup - len(postings):,}")

    # Join official skill categories
    print("3. Joining skill and industry labels...")
    job_sk = pd.read_csv(DATA_DIR / "jobs" / "job_skills.csv")
    sk_map = pd.read_csv(DATA_DIR / "mappings" / "skills.csv")
    job_sk = job_sk.merge(sk_map, on="skill_abr", how="left")
    sk_grouped = (
        job_sk.dropna(subset=["skill_name"])
        .groupby("job_id", as_index=False)
        .agg(skills=("skill_name", join_unique))
    )

    # Join official industries
    job_ind = pd.read_csv(DATA_DIR / "jobs" / "job_industries.csv")
    ind_map = pd.read_csv(DATA_DIR / "mappings" / "industries.csv")
    job_ind = job_ind.merge(ind_map, on="industry_id", how="left")
    ind_grouped = (
        job_ind.dropna(subset=["industry_name"])
        .groupby("job_id", as_index=False)
        .agg(industries=("industry_name", join_unique))
    )

    df = (
        postings.merge(sk_grouped, on="job_id", how="left")
        .merge(ind_grouped, on="job_id", how="left")
    )
    df["skills"] = df["skills"].fillna("")
    df["industries"] = df["industries"].fillna("")

    # Keep only rows that have ground-truth labels for Precision@k / NDCG@k
    before_labels = len(df)
    df = df[(df["skills"] != "") & (df["industries"] != "")].copy()
    print(f"   Dropped unlabeled rows: {before_labels - len(df):,}")
    print(f"   Clean labeled pool size: {len(df):,}")

    # Reproducible random sample of 10,000 jobs
    # Because it's shuffled, slicing [:100], [:1000], [:10000] gives valid scaling subsets
    sample_n = min(TARGET_N, len(df))
    sample_10k = (
        df[["job_id", "title", "text", "skills", "industries", "word_count"]]
        .sample(n=sample_n, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    sample_10k.to_csv(OUT_CSV, index=False)

    print(f"\nSaved {len(sample_10k):,} cleaned jobs -> {OUT_CSV}")
    print(
        f"Word count stats: min={sample_10k['word_count'].min()}, "
        f"median={sample_10k['word_count'].median():.0f}, "
        f"mean={sample_10k['word_count'].mean():.1f}, "
        f"max={sample_10k['word_count'].max()}"
    )

    top_skills = pd.Series(
        [s for row in sample_10k["skills"] for s in row.split("|")]
    ).value_counts().head(15)
    print(f"\nTop 15 Skill Categories in {OUT_CSV.name}:")
    print(top_skills)

    top_industries = pd.Series(
        [ind for row in sample_10k["industries"] for ind in row.split("|")]
    ).value_counts().head(10)
    print(f"\nTop 10 Industries in {OUT_CSV.name}:")
    print(top_industries)


if __name__ == "__main__":
    main()