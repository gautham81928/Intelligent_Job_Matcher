import math
import re
from collections import Counter
from typing import List, Tuple, Set, Optional

import numpy as np
from scipy import sparse

# Minimal built-in stopword list (or swap in nltk.corpus.stopwords)
DEFAULT_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with", "we", "you", "your", "our",
}

# Preserves tech terms like c++, c#, .net, node.js, ci/cd
TECH_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[+#./-][a-zA-Z0-9+#]+)*[+#]*")


class SparseTFIDFMatcher:
    def __init__(
        self,
        use_preprocessing: bool = True,
        remove_stopwords: bool = True,
        use_bigrams: bool = False,
        sublinear_tf: bool = False,
        stopwords: Optional[Set[str]] = None,
    ):
        self.use_preprocessing = use_preprocessing
        self.remove_stopwords = remove_stopwords
        self.use_bigrams = use_bigrams
        self.sublinear_tf = sublinear_tf
        self.stopwords = stopwords if stopwords is not None else DEFAULT_STOPWORDS

        # Offline index state
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.array([], dtype=np.float64)
        self.job_matrix_T: Optional[sparse.csr_matrix] = None  # Shape: (V, N)
        self.num_jobs: int = 0

    def tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        if not self.use_preprocessing:
            tokens = text.split()
        else:
            text = text.lower()
            tokens = TECH_TOKEN_RE.findall(text)
            if self.remove_stopwords:
                tokens = [t for t in tokens if t not in self.stopwords]

        if self.use_bigrams and len(tokens) > 1:
            bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
            tokens = tokens + bigrams
        return tokens

    # --- PHASE 1: OFFLINE INDEXING ---
    def fit(self, job_descriptions: List[str]) -> "SparseTFIDFMatcher":
        self.num_jobs = len(job_descriptions)
        if self.num_jobs == 0:
            self.vocab = {}
            self.idf = np.array([], dtype=np.float64)
            self.job_matrix_T = sparse.csr_matrix((0, 0), dtype=np.float64)
            return self

        tokenized_docs = [self.tokenize(doc) for doc in job_descriptions]

        # Build vocabulary and document frequency (df)
        df_counts: Counter = Counter()
        for tokens in tokenized_docs:
            for term in set(tokens):
                df_counts[term] += 1

        self.vocab = {term: idx for idx, term in enumerate(sorted(df_counts.keys()))}
        vocab_size = len(self.vocab)

        if vocab_size == 0:
            self.idf = np.array([], dtype=np.float64)
            self.job_matrix_T = sparse.csr_matrix((0, self.num_jobs), dtype=np.float64)
            return self

        # Smooth IDF matching scikit-learn: log((1 + N) / (1 + df)) + 1
        df_array = np.array([df_counts[t] for t in self.vocab], dtype=np.float64)
        self.idf = np.log((1.0 + self.num_jobs) / (1.0 + df_array)) + 1.0

        # Populate sparse TF-IDF matrix (N x V)
        rows, cols, data = [], [], []
        for doc_idx, tokens in enumerate(tokenized_docs):
            if not tokens:
                continue
            tf_counts = Counter(tokens)
            for term, count in tf_counts.items():
                col_idx = self.vocab[term]
                tf = (1.0 + math.log(count)) if self.sublinear_tf else float(count)
                rows.append(doc_idx)
                cols.append(col_idx)
                data.append(tf * self.idf[col_idx])

        job_matrix = sparse.csr_matrix(
            (data, (rows, cols)),
            shape=(self.num_jobs, vocab_size),
            dtype=np.float64,
        )

       # Pre-normalize each job row offline (guards against zero-norm empty docs)
        row_norms = np.sqrt(np.asarray(job_matrix.multiply(job_matrix).sum(axis=1)).ravel())
        inv_norms = np.divide(
            1.0, row_norms, out=np.zeros_like(row_norms), where=row_norms > 0
        )
        job_matrix.data *= np.repeat(inv_norms, np.diff(job_matrix.indptr))

        # Transpose to (V x N) CSR so row t is the posting list for term t
        self.job_matrix_T = sparse.csr_matrix(job_matrix.T)
        return self

    # --- PHASE 2: ONLINE QUERY ---
    def score_all(self, resume_text: str) -> np.ndarray:
        if self.num_jobs == 0:
            return np.array([], dtype=np.float64)
        if self.job_matrix_T is None or len(self.vocab) == 0:
            return np.zeros(self.num_jobs, dtype=np.float64)

        tokens = self.tokenize(resume_text)
        tf_counts = Counter(t for t in tokens if t in self.vocab)
        if not tf_counts:
            return np.zeros(self.num_jobs, dtype=np.float64)

        cols, weights = [], []
        for term, count in tf_counts.items():
            idx = self.vocab[term]
            tf = (1.0 + math.log(count)) if self.sublinear_tf else float(count)
            cols.append(idx)
            weights.append(tf * self.idf[idx])

        weights_arr = np.array(weights, dtype=np.float64)
        norm = np.linalg.norm(weights_arr)
        if norm == 0.0:
            return np.zeros(self.num_jobs, dtype=np.float64)
        weights_arr /= norm

        # Direct posting-list accumulation: O(sum_{t in q} df(t) + N)
        scores = np.zeros(self.num_jobs, dtype=np.float64)
        indptr = self.job_matrix_T.indptr
        indices = self.job_matrix_T.indices
        data = self.job_matrix_T.data

        for idx, w in zip(cols, weights_arr):
            start, end = indptr[idx], indptr[idx + 1]
            scores[indices[start:end]] += w * data[start:end]

        return scores

    def query(self, resume_text: str, k: int = 10) -> List[Tuple[int, float]]:
        scores = self.score_all(resume_text)
        n = len(scores)
        if n == 0 or k <= 0:
            return []

        k = min(k, n)
        if k == n:
            top_indices = np.arange(n)
        else:
            # O(N) partial selection instead of O(N log N) full sort
            top_indices = np.argpartition(-scores, k - 1)[:k]

        # Deterministic sort by highest score, then lowest job ID
        top_indices = sorted(top_indices, key=lambda i: (-scores[i], i))
        return [(int(i), float(scores[i])) for i in top_indices]

    def index_memory_bytes(self) -> int:
        if self.job_matrix_T is None:
            return 0
        m = self.job_matrix_T
        matrix_bytes = m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
        idf_bytes = self.idf.nbytes
        vocab_bytes = sum(len(k.encode("utf-8")) + 64 for k in self.vocab)
        return matrix_bytes + idf_bytes + vocab_bytes