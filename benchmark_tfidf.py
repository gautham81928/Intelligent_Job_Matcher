import math
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Set, Tuple, TypedDict

import numpy as np
import pandas as pd

from tfidf_matcher import SparseTFIDFMatcher

DATA_CSV = "data/jobs_10k.csv"
RESULTS_DIR = Path("data")


class ResumeQuery(TypedDict):
    skill_label: str
    title_keywords: List[str]
    text: str


TEST_RESUMES: List[ResumeQuery] = [
    {
        "skill_label": "Information Technology",
        "title_keywords": ["software", "engineer", "developer", "data", "cloud", "python"],
        "text": (
            "Software Engineer with 5 years of experience in Python, Java, SQL, AWS, "
            "Docker, Kubernetes, REST APIs, CI/CD, and distributed backend systems."
        ),
    },
    {
        "skill_label": "Engineering",
        "title_keywords": ["engineer", "mechanical", "electrical", "systems", "manufacturing"],
        "text": (
            "Mechanical and Systems Engineer experienced in CAD, SolidWorks, embedded C++, "
            "hardware testing, reliability engineering, and manufacturing processes."
        ),
    },
    {
        "skill_label": "Finance",
        "title_keywords": ["financial", "finance", "analyst", "treasury", "investment"],
        "text": (
            "Financial Analyst skilled in financial modeling, forecasting, budgeting, "
            "valuation, DCF analysis, Bloomberg, Excel, and variance reporting."
        ),
    },
    {
        "skill_label": "Accounting/Auditing",
        "title_keywords": ["accountant", "accounting", "audit", "tax", "controller", "cpa"],
        "text": (
            "Senior Accountant and CPA experienced in GAAP financial reporting, general ledger "
            "reconciliation, external audits, tax compliance, and QuickBooks."
        ),
    },
    {
        "skill_label": "Health Care Provider",
        "title_keywords": ["nurse", "rn", "clinical", "medical", "therapist", "patient"],
        "text": (
            "Registered Nurse with ICU and acute care experience, clinical documentation, "
            "EHR systems, medication administration, patient triage, and BLS certification."
        ),
    },
    {
        "skill_label": "Marketing",
        "title_keywords": ["marketing", "brand", "seo", "digital", "content", "social media"],
        "text": (
            "Digital Marketing Manager experienced in SEO, SEM, Google Analytics, paid social "
            "campaigns, email automation, content strategy, and brand growth."
        ),
    },
    {
        "skill_label": "Human Resources",
        "title_keywords": ["hr", "human resources", "recruiter", "talent", "people"],
        "text": (
            "Human Resources Specialist skilled in full-cycle recruiting, onboarding, "
            "employee relations, benefits administration, Workday HRIS, and compliance."
        ),
    },
    {
        "skill_label": "Sales",
        "title_keywords": ["sales", "account executive", "business development", "representative"],
        "text": (
            "Account Executive with B2B SaaS sales experience, pipeline management, "
            "Salesforce CRM, contract negotiation, cold outreach, and quota attainment."
        ),
    },
]


def precision_at_k(ranked_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for jid in ranked_ids[:k] if jid in relevant_ids) / k


def ndcg_at_k(ranked_ids: List[int], relevance_map: Dict[int, float], k: int) -> float:
    if k <= 0:
        return 0.0

    def dcg(rels: List[float]) -> float:
        return sum((2.0**r - 1.0) / math.log2(i + 2) for i, r in enumerate(rels))

    actual = [relevance_map.get(jid, 0.0) for jid in ranked_ids[:k]]
    ideal = sorted(relevance_map.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return 0.0 if idcg == 0.0 else dcg(actual) / idcg


def build_relevance(
    titles: List[str],
    skills_list: List[str],
    skill_label: str,
    title_keywords: List[str],
) -> Tuple[Set[int], Dict[int, float]]:
    relevant_ids: Set[int] = set()
    relevance_map: Dict[int, float] = {}

    for idx, (skills_str, title_str) in enumerate(zip(skills_list, titles)):
        if skill_label in skills_str.split("|"):
            relevant_ids.add(idx)
            title_lower = title_str.lower()
            is_exact = any(kw in title_lower for kw in title_keywords)
            relevance_map[idx] = 2.0 if is_exact else 1.0

    return relevant_ids, relevance_map


def run_scaling(jobs_all: List[str], resume_texts: List[str]) -> pd.DataFrame:
    print("\n=== 1. TF-IDF SCALING (Offline Indexing vs Online Query) ===")
    header = (
        f"{'N':>7} | {'Vocab':>7} | {'Index (s)':>9} | {'Index MB':>8} | "
        f"{'Peak MB':>8} | {'Mean Q (ms)':>11} | {'P95 Q (ms)':>10}"
    )
    print(header)
    print("-" * len(header))

    rows: List[Dict[str, float | int]] = []
    for n in (100, 1_000, 10_000):
        jobs = jobs_all[:n]

        matcher = SparseTFIDFMatcher(sublinear_tf=True)
        t0 = time.perf_counter()
        matcher.fit(jobs)
        index_s = time.perf_counter() - t0

        matcher.query(resume_texts[0], k=10)  # warm-up
        latencies_ms: List[float] = []
        for _ in range(5):
            for text in resume_texts:
                tq0 = time.perf_counter()
                matcher.query(text, k=10)
                latencies_ms.append((time.perf_counter() - tq0) * 1000.0)

        tracemalloc.start()
        mem_matcher = SparseTFIDFMatcher(sublinear_tf=True).fit(jobs)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        struct_mb = mem_matcher.index_memory_bytes() / (1024**2)
        peak_mb = peak_bytes / (1024**2)
        mean_q = float(np.mean(latencies_ms))
        p95_q = float(np.percentile(latencies_ms, 95))

        rows.append(
            {
                "N": n,
                "vocab_size": len(matcher.vocab),
                "index_time_s": round(index_s, 4),
                "index_mb": round(struct_mb, 3),
                "peak_mb": round(peak_mb, 3),
                "mean_query_ms": round(mean_q, 4),
                "p95_query_ms": round(p95_q, 4),
            }
        )
        print(
            f"{n:>7} | {len(matcher.vocab):>7} | {index_s:>9.4f} | {struct_mb:>8.3f} | "
            f"{peak_mb:>8.3f} | {mean_q:>11.4f} | {p95_q:>10.4f}"
        )

    return pd.DataFrame(rows)


def run_ablation(
    jobs_all: List[str], titles_all: List[str], skills_all: List[str]
) -> pd.DataFrame:
    print("\n=== 2. TF-IDF PREPROCESSING & RANKING QUALITY (N=10,000) ===")
    ground_truth = [
        build_relevance(titles_all, skills_all, q["skill_label"], q["title_keywords"])
        for q in TEST_RESUMES
    ]

    configs: List[Tuple[str, bool, bool, bool, bool]] = [
        ("Raw whitespace",          False, False, False, False),
        ("Lower + Tech Regex + SW", True,  True,  False, False),
        ("+ Sublinear TF",          True,  True,  True,  False),
        ("+ Bigrams",               True,  True,  True,  True),
    ]

    header = (
        f"{'Config':<25} | {'P@10':>6} | {'NDCG@10':>7} | "
        f"{'Vocab':>8} | {'Index MB':>8} | {'Mean Q (ms)':>11}"
    )
    print(header)
    print("-" * len(header))

    rows: List[Dict[str, float | int | str]] = []
    for name, prep, sw, sub_tf, bigrams in configs:
        matcher = SparseTFIDFMatcher(
            use_preprocessing=prep,
            remove_stopwords=sw,
            sublinear_tf=sub_tf,
            use_bigrams=bigrams,
        ).fit(jobs_all)

        matcher.query(TEST_RESUMES[0]["text"], k=10)

        p10_scores: List[float] = []
        ndcg10_scores: List[float] = []
        latencies_ms: List[float] = []

        for q, (rel_ids, rel_map) in zip(TEST_RESUMES, ground_truth):
            t0 = time.perf_counter()
            ranked = matcher.query(q["text"], k=10)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            ranked_ids = [jid for jid, _ in ranked]
            p10_scores.append(precision_at_k(ranked_ids, rel_ids, k=10))
            ndcg10_scores.append(ndcg_at_k(ranked_ids, rel_map, k=10))

        p10 = float(np.mean(p10_scores))
        ndcg10 = float(np.mean(ndcg10_scores))
        index_mb = matcher.index_memory_bytes() / (1024**2)
        mean_q = float(np.mean(latencies_ms))

        rows.append(
            {
                "config": name,
                "P@10": round(p10, 4),
                "NDCG@10": round(ndcg10, 4),
                "vocab_size": len(matcher.vocab),
                "index_mb": round(index_mb, 3),
                "mean_query_ms": round(mean_q, 4),
            }
        )
        print(
            f"{name:<25} | {p10:>6.4f} | {ndcg10:>7.4f} | "
            f"{len(matcher.vocab):>8} | {index_mb:>8.3f} | {mean_q:>11.4f}"
        )

    return pd.DataFrame(rows)


def run_precomputation_speedup(
    jobs_1k: List[str], resume_texts: List[str]
) -> pd.DataFrame:
    print("\n=== 3. OFFLINE PRECOMPUTATION SPEEDUP (N=1,000) ===")

    t0 = time.perf_counter()
    for text in resume_texts:
        SparseTFIDFMatcher(sublinear_tf=True).fit(jobs_1k).query(text, k=10)
    naive_ms = ((time.perf_counter() - t0) / len(resume_texts)) * 1000.0

    matcher = SparseTFIDFMatcher(sublinear_tf=True).fit(jobs_1k)
    matcher.query(resume_texts[0], k=10)
    t0 = time.perf_counter()
    for text in resume_texts:
        matcher.query(text, k=10)
    precomp_ms = ((time.perf_counter() - t0) / len(resume_texts)) * 1000.0

    speedup = naive_ms / precomp_ms
    print(f"Naive (re-index per query): {naive_ms:.2f} ms/query")
    print(f"Precomputed online query:   {precomp_ms:.4f} ms/query")
    print(f"Online query speedup:       {speedup:.1f}x faster")

    return pd.DataFrame(
        [
            {
                "N": len(jobs_1k),
                "naive_reindex_ms_per_query": round(naive_ms, 2),
                "precomputed_online_ms_per_query": round(precomp_ms, 4),
                "speedup_factor": round(speedup, 1),
            }
        ]
    )


def main() -> None:
    df = pd.read_csv(DATA_CSV)
    jobs_all = [str(x) for x in df["text"].fillna("")]
    titles_all = [str(x) for x in df["title"].fillna("")]
    skills_all = [str(x) for x in df["skills"].fillna("")]
    resume_texts = [q["text"] for q in TEST_RESUMES]

    scaling_df = run_scaling(jobs_all, resume_texts)
    ablation_df = run_ablation(jobs_all, titles_all, skills_all)
    speedup_df = run_precomputation_speedup(jobs_all[:1_000], resume_texts)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scaling_df.to_csv(RESULTS_DIR / "tfidf_scaling_results.csv", index=False)
    ablation_df.to_csv(RESULTS_DIR / "tfidf_ablation_results.csv", index=False)
    speedup_df.to_csv(RESULTS_DIR / "tfidf_precomputation_speedup.csv", index=False)
    print(f"\nSaved CSVs to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()