
import numpy as np

from jaccard_matcher import JaccardMatcher


def test_matches_manual_jaccard():
    jobs = [
        "Senior Python developer with C++ and machine learning experience.",
        "Frontend engineer skilled in React, TypeScript, and Node.js.",
        "Data scientist building NLP pipelines in Python and PyTorch.",
        "",  # Edge case: empty job description
    ]

    resume = (
        "Python engineer experienced in machine learning, "
        "C++, and PyTorch."
    )

    matcher = JaccardMatcher().fit(jobs)
    custom_scores = matcher.score_all(resume)

    # Independently calculate expected Jaccard scores.
    resume_tokens = set(matcher.tokenize(resume))

    expected_scores = []

    for job in jobs:
        job_tokens = set(matcher.tokenize(job))

        union = resume_tokens | job_tokens

        expected = (
            len(resume_tokens & job_tokens) / len(union)
            if union else 0.0
        )

        expected_scores.append(expected)

    assert np.allclose(
        custom_scores,
        expected_scores,
        atol=1e-10
    )

    assert custom_scores[0] > 0.0
    assert custom_scores[3] == 0.0


def test_edge_cases():
    jobs = [
        "",                                      # Empty job
        "python " * 50,                          # Repeated-word spam
        "python sql docker kubernetes aws",      # Diverse relevant job
        "culinary pastry chef bakery sourdough", # Unrelated job
    ]

    resume = "python sql aws engineer"

    matcher = JaccardMatcher().fit(jobs)

    scores = matcher.score_all(resume)

    # Empty job returns 0.0.
    assert scores[0] == 0.0

    # Repeated words count only once because Jaccard uses sets.
    assert scores[1] == 1.0 / 4.0

    # Diverse relevant job should have higher similarity.
    assert scores[2] > scores[1]

    # Unrelated job returns 0.0.
    assert scores[3] == 0.0

    # Empty resume returns zero scores.
    assert np.all(matcher.score_all("") == 0.0)

    # Resume with only stopwords produces zero scores.
    assert np.all(
        matcher.score_all("the and is with") == 0.0
    )

    # Empty index returns an empty array.
    empty_matcher = JaccardMatcher().fit([])
    assert len(empty_matcher.score_all(resume)) == 0

    print("All edge-case checks passed.")


def test_tokenization():
    matcher = JaccardMatcher()

    tokens = matcher.tokenize(
        "Python C++ C# .NET Node.js CI/CD"
    )

    assert "python" in tokens
    assert "c++" in tokens
    assert "c#" in tokens
    assert ".net" in tokens
    assert "node.js" in tokens
    assert "ci/cd" in tokens


def test_ranking():
    jobs = [
        "Java backend developer",
        "Python SQL machine learning engineer",
        "Python developer",
        "Graphic designer and illustrator",
    ]

    resume = "Python developer with SQL and machine learning"

    matcher = JaccardMatcher().fit(jobs)

    results = matcher.query(resume, k=3)

    assert len(results) == 3

    # Results should be sorted from highest to lowest score.
    result_scores = [score for _, score in results]

    assert result_scores == sorted(
        result_scores,
        reverse=True
    )

    # The most relevant job should rank first.
    assert results[0][0] == 1


def test_query_edge_cases():
    matcher = JaccardMatcher().fit([
        "Python developer",
        "Java developer",
    ])

    assert matcher.query("Python developer", k=0) == []
    assert matcher.query("Python developer", k=-1) == []

    # Requesting more jobs than available returns all jobs.
    assert len(matcher.query("Python developer", k=10)) == 2


def test_memory_usage():
    matcher = JaccardMatcher().fit([
        "Python developer",
        "Java engineer",
        "Data scientist",
    ])

    memory = matcher.index_memory_bytes()

    assert memory > 0

    print(f"Jaccard index memory: {memory:,} bytes")


if __name__ == "__main__":
    test_matches_manual_jaccard()
    test_edge_cases()
    test_tokenization()
    test_ranking()
    test_query_edge_cases()
    test_memory_usage()

    print("All Jaccard correctness and edge-case checks passed.")
