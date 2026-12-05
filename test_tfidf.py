import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from tfidf_matcher import SparseTFIDFMatcher


def test_matches_sklearn():
    jobs = [
        "Senior Python developer with C++ and machine learning experience.",
        "Frontend engineer skilled in React, TypeScript, and Node.js.",
        "Data scientist building NLP pipelines in Python and PyTorch.",
        "",  # Edge case: empty job description
    ]
    resume = "Python engineer experienced in machine learning, C++, and PyTorch."

    for sublinear in (False, True):
        matcher = SparseTFIDFMatcher(sublinear_tf=sublinear).fit(jobs)
        custom_scores = matcher.score_all(resume)

        vec = TfidfVectorizer(
            tokenizer=matcher.tokenize,
            lowercase=False,
            smooth_idf=True,
            sublinear_tf=sublinear,
            norm="l2",
        )
        X_jobs = vec.fit_transform(jobs)
        X_res = vec.transform([resume])
        sklearn_scores = cosine_similarity(X_res, X_jobs).ravel()

        assert np.allclose(custom_scores, sklearn_scores, atol=1e-7), (
            f"Mismatch (sublinear={sublinear}): {custom_scores} vs {sklearn_scores}"
        )


def test_edge_cases():
    jobs = [
        "",                                      # Empty job
        "python " * 50,                          # Repeated-word spam
        "python sql docker kubernetes aws",      # Diverse relevant job
        "culinary pastry chef bakery sourdough", # Completely unrelated
    ]
    resume = "python sql aws engineer"

    # Standard TF vs sublinear TF on repeated words
    m_linear = SparseTFIDFMatcher(sublinear_tf=False).fit(jobs)
    m_sub = SparseTFIDFMatcher(sublinear_tf=True).fit(jobs)

    scores_linear = m_linear.score_all(resume)
    scores_sub = m_sub.score_all(resume)

    assert scores_linear[0] == 0.0  # Empty job -> 0.0, no NaN/ZeroDivisionError
    assert scores_linear[3] == 0.0  # Unrelated job -> 0.0
    assert m_linear.score_all("")[2] == 0.0            # Empty resume -> 0.0
    assert m_linear.score_all("zzzzz_unseen")[2] == 0.0  # OOV resume -> 0.0

    # Notice: diverse job (idx 2) should outrank single-word spam (idx 1)
    assert scores_sub[2] > scores_sub[1]
    print("All correctness and edge-case checks passed.")


if __name__ == "__main__":
    test_matches_sklearn()
    test_edge_cases()