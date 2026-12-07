"""Paired significance tests over the 8 test resumes.

Reads data/bert_per_query_results.csv (written by benchmark_bert.py) and, for
each comparison A vs B, pairs the per-resume scores by skill_label and reports:

    mean diff   mean of (A - B) over the resumes
    W/T/L       resumes where A wins / ties / loses
    sign_p      exact two-sided sign test (ties dropped)
    wilcoxon_p  exact Wilcoxon signed-rank test: zero differences dropped,
                tied |d| get mid-ranks, p from all 2^n sign patterns
    perm_p      exact sign-flip permutation test on the mean difference
    t_p         paired t-test (not exact; shown for reference)
    holm_p      Holm-adjusted min(exact p) over all comparisons of one metric

With 8 resumes the smallest p any exact test can reach is 2/2^8 = 0.0078.

Usage:  python significance_bert.py   ->  prints tables, writes data/bert_significance.csv
"""

import itertools

import numpy as np
import pandas as pd
from scipy import stats

PER_QUERY_CSV = "data/bert_per_query_results.csv"
OUT_CSV = "data/bert_significance.csv"
METRICS = ("NDCG@10", "P@10")
EPS = 1e-9

FIRSTP = ("strategy", "FirstP (truncate to 256)")
MEANP = ("strategy", "MeanP (average windows)")
MAXP = ("strategy", "MaxP (best window)")
TFIDF = ("reference", "TF-IDF (sublinear TF)")
JACCARD = ("reference", "Jaccard (default preprocessing)")

# (label, A, B): is A better than B?
COMPARISONS = [
    ("all-MiniLM vs vanilla bert-base (256)",
     ("model", "all-MiniLM-L6-v2"), ("model", "bert-base-uncased (vanilla, mean-pooled)")),
    ("FirstP vs TF-IDF", FIRSTP, TFIDF),
    ("MeanP vs TF-IDF", MEANP, TFIDF),
    ("MaxP vs TF-IDF", MAXP, TFIDF),
    ("FirstP vs Jaccard", FIRSTP, JACCARD),
    ("TF-IDF vs Jaccard", TFIDF, JACCARD),
    ("FirstP vs MaxP", FIRSTP, MAXP),
    ("MeanP vs MaxP", MEANP, MAXP),
    ("FirstP vs MeanP", FIRSTP, MEANP),
    ("Raw vs TF-IDF-tokenized (MaxP)",
     ("preprocessing", "Raw text"), ("preprocessing", "Lower + Tech Regex + SW")),
    ("Raw vs + Porter stemming (MaxP)",
     ("preprocessing", "Raw text"), ("preprocessing", "+ Porter stemming")),
    ("all-MiniLM vs multi-qa (256)",
     ("model", "all-MiniLM-L6-v2"), ("model", "multi-qa-MiniLM-L6-cos-v1")),
    ("all-MiniLM vs bge-small (256)",
     ("model", "all-MiniLM-L6-v2"), ("model", "bge-small-en-v1.5 (+query prompt)")),
    ("multi-qa 512 vs 256",
     ("window", "multi-qa-MiniLM-L6-cos-v1 @ 512"), ("model", "multi-qa-MiniLM-L6-cos-v1")),
    ("bge-small 512 vs 256",
     ("window", "bge-small-en-v1.5 (+query prompt) @ 512"),
     ("model", "bge-small-en-v1.5 (+query prompt)")),
    ("bert-base 512 vs 256",
     ("window", "bert-base-uncased @ 512"), ("model", "bert-base-uncased (vanilla, mean-pooled)")),
]


def exact_wilcoxon_p(d: np.ndarray) -> float:
    nz = d[np.abs(d) > EPS]
    if len(nz) == 0:
        return 1.0
    ranks = stats.rankdata(np.abs(nz))
    centre = ranks.sum() / 2
    observed = abs(ranks[nz > 0].sum() - centre)
    sums = np.array([ranks[np.array(signs, dtype=bool)].sum()
                     for signs in itertools.product((0, 1), repeat=len(nz))])
    return float(np.mean(np.abs(sums - centre) >= observed - EPS))


def sign_flip_p(d: np.ndarray) -> float:
    observed = abs(d.mean())
    means = np.array([abs((d * np.array(s)).mean())
                      for s in itertools.product((-1, 1), repeat=len(d))])
    return float(np.mean(means >= observed - EPS))


def paired_tests(a: np.ndarray, b: np.ndarray) -> dict:
    # Round so equal-looking differences (0.9 - 0.8 vs 0.1) count as tied ranks.
    d = np.round(a - b, 9)
    wins, losses = int((d > EPS).sum()), int((d < -EPS).sum())
    ties = len(d) - wins - losses
    sign_p = stats.binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    t_p = stats.ttest_rel(a, b).pvalue if np.std(d) > EPS else float("nan")
    return {
        "mean_diff": round(float(d.mean()), 4),
        "W/T/L": f"{wins}/{ties}/{losses}",
        "sign_p": round(float(sign_p), 4),
        "wilcoxon_p": round(exact_wilcoxon_p(d), 4),
        "perm_p": round(sign_flip_p(d), 4),
        "t_p": round(float(t_p), 4),
    }


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted, running = np.empty(len(pvalues)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def main() -> None:
    df = pd.read_csv(PER_QUERY_CSV)
    rows = []
    for metric in METRICS:
        block = []
        for label, a, b in COMPARISONS:
            sa = df[(df.group == a[0]) & (df.config == a[1])].set_index("skill_label")[metric]
            sb = df[(df.group == b[0]) & (df.config == b[1])].set_index("skill_label")[metric]
            if len(sa) == 0 or len(sb) == 0:
                continue  # e.g. a --quick run without that config
            sa, sb = sa.align(sb, join="inner")
            r = {"metric": metric, "comparison": label, "n": len(sa),
                 **paired_tests(sa.to_numpy(float), sb.to_numpy(float))}
            r["min_exact_p"] = min(r["sign_p"], r["wilcoxon_p"], r["perm_p"])
            block.append(r)
        for r, adj in zip(block, holm(np.array([r["min_exact_p"] for r in block]))):
            r["holm_p"] = round(float(adj), 4)
        rows.extend(block)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for metric in METRICS:
            print(f"\n=== {metric}: A - B over the 8 test resumes ===")
            print(out[out.metric == metric].drop(columns="metric").to_string(index=False))
    print(f"\nSaved {OUT_CSV}")


if __name__ == "__main__":
    main()
