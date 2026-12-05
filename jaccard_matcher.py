
import re
import sys
from typing import List, Tuple, Set, Optional

import numpy as np


# Same default stopwords as the TF-IDF implementation.
DEFAULT_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with", "we", "you", "your", "our",
}

# Preserve common technical terms such as C++, C#, .NET, Node.js, and CI/CD.
TECH_TOKEN_RE = re.compile(
    r"[a-zA-Z0-9]+(?:[+#./-][a-zA-Z0-9+#]+)*[+#]*|\.net",
    re.IGNORECASE
)


class JaccardMatcher:
    def __init__(
        self,
        use_preprocessing: bool = True,
        remove_stopwords: bool = True,
        use_bigrams: bool = False,
        stopwords: Optional[Set[str]] = None,
    ):
        self.use_preprocessing = use_preprocessing
        self.remove_stopwords = remove_stopwords
        self.use_bigrams = use_bigrams
        self.stopwords = (
            stopwords if stopwords is not None else DEFAULT_STOPWORDS
        )

        # Offline index state.
        self.job_token_sets: List[Set[str]] = []
        self.num_jobs: int = 0

    # --------------------------------------------------------
    # TOKENIZATION
    # --------------------------------------------------------

    def tokenize(self, text: str) -> List[str]:
        """Convert text into normalized tokens."""

        if not text:
            return []

        if not self.use_preprocessing:
            tokens = text.split()
        else:
            text = text.lower()
            tokens = TECH_TOKEN_RE.findall(text)

            if self.remove_stopwords:
                tokens = [
                    token for token in tokens
                    if token not in self.stopwords
                ]

        if self.use_bigrams and len(tokens) > 1:
            bigrams = [
                f"{tokens[i]} {tokens[i + 1]}"
                for i in range(len(tokens) - 1)
            ]
            tokens = tokens + bigrams

        return tokens

    # --------------------------------------------------------
    # JACCARD SIMILARITY
    # --------------------------------------------------------

    @staticmethod
    def similarity(
        resume_tokens: Set[str],
        job_tokens: Set[str]
    ) -> float:
        """
        Jaccard similarity:

        J(A, B) = |A intersection B| / |A union B|

        Returns 0.0 when both sets are empty.
        """

        union = resume_tokens | job_tokens

        if not union:
            return 0.0

        intersection = resume_tokens & job_tokens

        return len(intersection) / len(union)

    # --------------------------------------------------------
    # PHASE 1: OFFLINE INDEXING
    # --------------------------------------------------------

    def fit(self, job_descriptions: List[str]) -> "JaccardMatcher":
        """
        Preprocess all job descriptions and store their unique
        token sets for later resume queries.
        """

        self.num_jobs = len(job_descriptions)

        if self.num_jobs == 0:
            self.job_token_sets = []
            return self

        self.job_token_sets = [
            set(self.tokenize(description))
            for description in job_descriptions
        ]

        return self

    # --------------------------------------------------------
    # PHASE 2: ONLINE QUERY
    # --------------------------------------------------------

    def score_all(self, resume_text: str) -> np.ndarray:
        """
        Calculate Jaccard similarity between a resume and
        every indexed job posting.

        Returns one score per job, in original job order.
        """

        if self.num_jobs == 0:
            return np.array([], dtype=np.float64)

        resume_tokens = set(self.tokenize(resume_text))

        if not resume_tokens:
            return np.zeros(self.num_jobs, dtype=np.float64)

        scores = np.zeros(self.num_jobs, dtype=np.float64)

        for job_id, job_tokens in enumerate(self.job_token_sets):
            scores[job_id] = self.similarity(
                resume_tokens,
                job_tokens
            )

        return scores

    def query(
        self,
        resume_text: str,
        k: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Return the top-k jobs ranked by Jaccard similarity.

        Results contain (job_id, similarity_score).
        Higher scores rank first; ties use lower job IDs.
        """

        scores = self.score_all(resume_text)
        n = len(scores)

        if n == 0 or k <= 0:
            return []

        k = min(k, n)

        if k == n:
            top_indices = np.arange(n)
        else:
            top_indices = np.argpartition(
                -scores, k - 1
            )[:k]

        # Deterministic ordering by score, then job ID.
        top_indices = sorted(
            top_indices,
            key=lambda i: (-scores[i], i)
        )

        return [
            (int(i), float(scores[i]))
            for i in top_indices
        ]

    # --------------------------------------------------------
    # MEMORY USAGE
    # --------------------------------------------------------

    def index_memory_bytes(self) -> int:
        """
        Estimate memory used by the indexed token sets.

        Includes Python set and token-string storage.
        This is an estimate of the index, not total process memory.
        """

        total_bytes = sys.getsizeof(self.job_token_sets)

        for token_set in self.job_token_sets:
            total_bytes += sys.getsizeof(token_set)

            for token in token_set:
                total_bytes += sys.getsizeof(token)

        return total_bytes
