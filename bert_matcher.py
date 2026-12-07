"""BERT-embedding job matcher (dense retrieval with Sentence-BERT).

Same interface as JaccardMatcher and SparseTFIDFMatcher:

    fit(job_descriptions) -> self    PHASE 1, offline: encode every job once
    score_all(resume_text)           one cosine score per job, in job order
    query(resume_text, k)            top-k [(job_index, score)], best first,
                                     ties broken by the lower job index
    index_memory_bytes()             size of the precomputed index

How it works
------------
Offline, each job posting is split into token windows that fit the encoder,
every window is encoded with a Sentence-BERT model (a BERT network fine-tuned
so that cosine similarity of mean-pooled embeddings reflects meaning), and the
L2-normalised vectors are stored in one float32 matrix. Online, only the resume
is encoded; cosine similarity against every job is then a single
matrix-vector product, followed by an O(N) argpartition for the top-k.

Long postings
-------------
BERT encoders read at most 512 word pieces (all-MiniLM-L6-v2: 256). In
data/jobs_10k.csv the median posting is ~660 word pieces and ~90% are longer
than 256, so plain truncation throws away most of each posting -- usually the
requirements section, since postings open with the title and company blurb.
Three strategies, following the FirstP / MaxP passage-aggregation idea of
Dai & Callan (SIGIR 2019):

    firstp  encode only the first window (= plain truncation)
    meanp   average the window embeddings, re-normalise (1 vector per job)
    maxp    keep every window; job score = best cosine over its windows

Complexity (N jobs, c windows per job on average, d embedding dims,
L tokens per window, P encoder parameters)
    indexing  O(N * c * L * P) time for the encoder forward passes; O(N*c*d) space
    query     O(L_q * P) to encode the resume  +  O(N*c*d) dot products
              + O(N) argpartition + O(k log k) final sort
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
STRATEGIES = ("firstp", "meanp", "maxp")
PREPROCESSING = ("none", "lowercase_stopwords", "lowercase_stopwords_stem")
MAX_BERT_TOKENS = 512  # BERT position embeddings stop at 512


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def pick_device(device: Optional[str] = None) -> str:
    """'cuda' or 'mps' when available, otherwise 'cpu' (unless one is given)."""
    if device and device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; all-zero rows stay zero (no NaN)."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(
        vectors, norms, out=np.zeros_like(vectors), where=norms > 0
    )


def window_spans(
    offsets: Sequence[Tuple[int, int]],
    word_ids: Sequence[Optional[int]],
    window: int,
    overlap: int = 0,
    max_windows: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Split one tokenised text into windows of at most `window` tokens.

    offsets[i] is the (char_start, char_end) of token i in the original text
    and word_ids[i] the word that token belongs to. Window edges are moved
    back to word boundaries, so a word is only cut when it alone is longer
    than the window. Consecutive windows share about `overlap` tokens.
    Returns one (char_start, char_end) span per window.
    """
    if window <= 0:
        raise ValueError("window must be positive")
    n = len(offsets)
    if n == 0:
        return []
    overlap = min(max(int(overlap), 0), window - 1)

    def starts_word(i: int) -> bool:
        return (
            i <= 0
            or i >= n
            or word_ids[i] is None
            or word_ids[i] != word_ids[i - 1]
        )

    spans: List[Tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + window, n)
        if end < n:
            cut = end
            while cut > start and not starts_word(cut):
                cut -= 1
            if cut > start:
                end = cut
        spans.append((int(offsets[start][0]), int(offsets[end - 1][1])))

        if end >= n or (max_windows is not None and len(spans) >= max_windows):
            break

        nxt = end - overlap
        while nxt > start and not starts_word(nxt):
            nxt -= 1
        start = nxt if nxt > start else end

    return spans


@contextlib.contextmanager
def _quiet_transformers():
    """Hide transformers warnings we trigger on purpose: 'sequence longer
    than max length' when tokenizing whole postings (we split them into
    windows ourselves), and the unused-weights report when loading a plain
    BERT checkpoint as an encoder."""
    logger = logging.getLogger("transformers")
    old_level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(old_level)


# ----------------------------------------------------------------------
# Encoder: thin wrapper around a sentence-transformers model
# ----------------------------------------------------------------------

class SentenceTransformerEncoder:
    """Loads a (Sentence-)BERT model once so several matchers can share it."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        max_seq_length: Optional[int] = None,
        batch_size: int = 64,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.device = pick_device(device)
        with _quiet_transformers():  # e.g. bert-base's unused-MLM-head load report
            self.model = SentenceTransformer(model_name, device=self.device)

        native = self.model.max_seq_length or MAX_BERT_TOKENS
        limit = int(max_seq_length) if max_seq_length else int(native)
        self.max_seq_length = max(8, min(limit, MAX_BERT_TOKENS))
        self.model.max_seq_length = self.max_seq_length

        self.tokenizer = self.model.tokenizer
        get_dim = getattr(self.model, "get_embedding_dimension", None) or getattr(
            self.model, "get_sentence_embedding_dimension"
        )
        self.dim = int(get_dim())
        self.batch_size = int(batch_size)
        self.num_special_tokens = int(
            self.tokenizer.num_special_tokens_to_add(pair=False)
        )

    def prompt_token_count(self, prompt: Optional[str]) -> int:
        if not prompt:
            return 0
        return len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])

    def tokenize_with_offsets(self, texts: Sequence[str]):
        """[(offsets, word_ids)] per text, without special tokens or truncation."""
        if not texts:
            return []
        with _quiet_transformers():
            enc = self.tokenizer(
                list(texts),
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
        return [
            (enc["offset_mapping"][i], enc.word_ids(i)) for i in range(len(texts))
        ]

    def encode(self, texts: Sequence[str], prompt: Optional[str] = None) -> np.ndarray:
        """(len(texts), dim) float32, every row L2-normalised."""
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        emb = self.model.encode(
            list(texts),
            prompt=prompt or None,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return l2_normalize(emb)

    def parameter_bytes(self) -> int:
        tensors = list(self.model.parameters()) + list(self.model.buffers())
        return int(sum(t.numel() * t.element_size() for t in tensors))


# ----------------------------------------------------------------------
# Matcher
# ----------------------------------------------------------------------

class BERTMatcher:
    fit_block_size = 1024  # postings tokenized + encoded together in fit()

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        strategy: str = "maxp",
        max_seq_length: Optional[int] = None,
        chunk_overlap: int = 0,
        max_chunks: Optional[int] = None,
        batch_size: int = 64,
        device: Optional[str] = None,
        query_prompt: Optional[str] = None,
        document_prompt: Optional[str] = None,
        preprocessing: str = "none",
        encoder=None,
    ):
        """
        strategy       'firstp' | 'meanp' | 'maxp' (see module docstring)
        max_seq_length encoder window in word pieces (default: model's own, <= 512)
        chunk_overlap  tokens shared by consecutive windows
        max_chunks     cap on windows per job (None = whole posting)
        query_prompt / document_prompt
                       instruction prefixes some models expect, e.g. BGE's
                       "Represent this sentence for searching relevant passages: "
        preprocessing  'none' (recommended for BERT), 'lowercase_stopwords'
                       (the TF-IDF tokenizer: lowercase + tech-term regex +
                       stopword removal) or 'lowercase_stopwords_stem' (+ Porter)
        encoder        an already-loaded encoder to share between matchers;
                       when given, model_name/max_seq_length/batch_size/device
                       are taken from it
        """
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if preprocessing not in PREPROCESSING:
            raise ValueError(f"preprocessing must be one of {PREPROCESSING}")
        if max_chunks is not None and max_chunks < 1:
            raise ValueError("max_chunks must be >= 1 or None")

        self.encoder = encoder if encoder is not None else SentenceTransformerEncoder(
            model_name, device=device, max_seq_length=max_seq_length,
            batch_size=batch_size,
        )
        self.model_name = self.encoder.model_name
        self.strategy = strategy
        self.chunk_overlap = int(chunk_overlap)
        self.max_chunks = max_chunks
        self.query_prompt = query_prompt
        self.document_prompt = document_prompt
        self.preprocessing = preprocessing

        budget = self.encoder.max_seq_length - self.encoder.num_special_tokens
        self.doc_window = budget - self.encoder.prompt_token_count(document_prompt)
        self.query_window = budget - self.encoder.prompt_token_count(query_prompt)
        if self.doc_window <= 0 or self.query_window <= 0:
            raise ValueError("prompt leaves no room for text in the window")

        self._tokenize_like_tfidf = None
        self._stem = None

        # Offline index state. index_matrix holds one L2-normalised row per job
        # (firstp/meanp) or per window (maxp); job i owns rows
        # doc_offsets[i]:doc_offsets[i+1]. Every job owns at least one row
        # (an empty posting gets a zero row, so it scores 0.0).
        self.index_matrix = np.zeros((0, self.encoder.dim), dtype=np.float32)
        self.doc_offsets = np.zeros(1, dtype=np.int64)
        self.num_jobs = 0
        self.num_chunks = 0  # text windows actually encoded

    # --------------------------------------------------------
    # PREPROCESSING + CHUNKING
    # --------------------------------------------------------

    def preprocess(self, text) -> str:
        if text is None or (isinstance(text, float) and math.isnan(text)):
            return ""
        text = str(text)
        if self.preprocessing == "none":
            return text

        if self._tokenize_like_tfidf is None:
            from tfidf_matcher import SparseTFIDFMatcher

            self._tokenize_like_tfidf = SparseTFIDFMatcher(
                use_preprocessing=True, remove_stopwords=True
            ).tokenize
        tokens = self._tokenize_like_tfidf(text)

        if self.preprocessing == "lowercase_stopwords_stem":
            if self._stem is None:
                from nltk.stem.porter import PorterStemmer

                self._stem = PorterStemmer().stem
            tokens = [self._stem(t) for t in tokens]
        return " ".join(tokens)

    def split_into_windows(
        self, texts: Sequence[str], window: int, max_windows: Optional[int]
    ) -> List[List[str]]:
        tokenized = self.encoder.tokenize_with_offsets(texts)
        return [
            [text[a:b] for a, b in window_spans(
                offsets, word_ids, window, self.chunk_overlap, max_windows
            )]
            for text, (offsets, word_ids) in zip(texts, tokenized)
        ]

    # --------------------------------------------------------
    # PHASE 1: OFFLINE INDEXING
    # --------------------------------------------------------

    def fit(self, job_descriptions: List[str]) -> "BERTMatcher":
        jobs = list(job_descriptions)
        n = len(jobs)
        dim = self.encoder.dim
        max_windows = 1 if self.strategy == "firstp" else self.max_chunks

        # Postings are tokenized and encoded a block at a time, so the
        # tokenizer's per-token offset lists exist for one block only and
        # indexing memory stays ~flat in N (beyond the index itself).
        counts = np.zeros(n, dtype=np.int64)
        blocks = []
        for start in range(0, n, self.fit_block_size):
            texts = [self.preprocess(t) for t in jobs[start:start + self.fit_block_size]]
            windows = self.split_into_windows(texts, self.doc_window, max_windows)
            counts[start:start + len(texts)] = [len(w) for w in windows]
            flat = [w for job_windows in windows for w in job_windows]
            blocks.append(self.encoder.encode(flat, prompt=self.document_prompt))
        emb = np.concatenate(blocks) if blocks else np.zeros((0, dim), dtype=np.float32)

        self.num_jobs = n
        self.num_chunks = len(emb)
        first_row = np.cumsum(counts) - counts  # where each job starts in `emb`

        if self.strategy == "maxp":
            rows = np.maximum(counts, 1)
            offsets = np.zeros(n + 1, dtype=np.int64)
            offsets[1:] = np.cumsum(rows)
            matrix = np.zeros((int(offsets[-1]), dim), dtype=np.float32)
            if len(emb):
                owner = np.repeat(np.arange(n), counts)
                local = np.arange(len(emb)) - first_row[owner]
                matrix[offsets[owner] + local] = emb
        else:
            # firstp has <= 1 window per job, so its "mean" is that window.
            sums = np.zeros((n, dim), dtype=np.float32)
            has_text = counts > 0
            if has_text.any():
                sums[has_text] = np.add.reduceat(emb, first_row[has_text], axis=0)
            matrix = l2_normalize(sums)
            offsets = np.arange(n + 1, dtype=np.int64)

        self.index_matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        self.doc_offsets = offsets
        return self

    # --------------------------------------------------------
    # PHASE 2: ONLINE QUERY
    # --------------------------------------------------------

    def encode_query(self, resume_text: str) -> np.ndarray:
        """L2-normalised resume embedding (zero vector for an empty resume).

        A resume longer than one window is split the same way as a posting
        and its window embeddings are averaged.
        """
        text = self.preprocess(resume_text)
        windows = self.split_into_windows([text], self.query_window, None)[0]
        if not windows:
            return np.zeros(self.encoder.dim, dtype=np.float32)
        emb = self.encoder.encode(windows, prompt=self.query_prompt)
        return l2_normalize(emb.mean(axis=0))

    def score_embedding(self, query_vector: np.ndarray) -> np.ndarray:
        """Cosine score of every job against an already-encoded resume."""
        if self.num_jobs == 0:
            return np.array([], dtype=np.float64)
        q = np.asarray(query_vector, dtype=np.float32).ravel()
        if not np.any(q):
            return np.zeros(self.num_jobs, dtype=np.float64)

        scores = self.index_matrix @ q  # rows are unit vectors -> cosine
        if self.strategy == "maxp":
            scores = np.maximum.reduceat(scores, self.doc_offsets[:-1])
        return scores.astype(np.float64)

    def score_all(self, resume_text: str) -> np.ndarray:
        if self.num_jobs == 0:
            return np.array([], dtype=np.float64)
        return self.score_embedding(self.encode_query(resume_text))

    @staticmethod
    def top_k(scores: np.ndarray, k: int) -> List[Tuple[int, float]]:
        n = len(scores)
        if n == 0 or k <= 0:
            return []
        k = min(k, n)
        if k == n:
            top = np.arange(n)
        else:
            # O(N) partial selection finds the k-th best score. argpartition
            # picks arbitrarily among jobs tied at that score, so keep every
            # job above it plus the lowest-index jobs that tie with it.
            kth = scores[np.argpartition(-scores, k - 1)[k - 1]]
            above = np.flatnonzero(scores > kth)
            tied = np.flatnonzero(scores == kth)[: k - len(above)]
            top = np.concatenate([above, tied])
        top = sorted(top, key=lambda i: (-scores[i], i))
        return [(int(i), float(scores[i])) for i in top]

    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Tuple[int, float]]:
        """Online search only (no encoding): used to time the two parts apart."""
        return self.top_k(self.score_embedding(query_vector), k)

    def query(self, resume_text: str, k: int = 10) -> List[Tuple[int, float]]:
        if self.num_jobs == 0 or k <= 0:
            return []
        return self.top_k(self.score_all(resume_text), k)

    # --------------------------------------------------------
    # MEMORY + PERSISTENCE
    # --------------------------------------------------------

    def index_memory_bytes(self) -> int:
        """Bytes of the precomputed index (embedding matrix + job offsets)."""
        return int(self.index_matrix.nbytes + self.doc_offsets.nbytes)

    def model_memory_bytes(self) -> int:
        """Bytes of encoder weights: a fixed cost, independent of N."""
        return self.encoder.parameter_bytes()

    def _index_config(self) -> dict:
        return {
            "model_name": self.model_name,
            "max_seq_length": int(self.encoder.max_seq_length),
            "strategy": self.strategy,
            "chunk_overlap": self.chunk_overlap,
            "max_chunks": self.max_chunks,
            "preprocessing": self.preprocessing,
            "document_prompt": self.document_prompt,
        }

    def save_index(self, path) -> None:
        """Store the offline index so query servers can load it instead of
        re-encoding every posting."""
        meta = dict(self._index_config(), num_jobs=self.num_jobs,
                    num_chunks=self.num_chunks)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            np.savez(
                f,
                index_matrix=self.index_matrix,
                doc_offsets=self.doc_offsets,
                meta=np.array(json.dumps(meta)),
            )

    def load_index(self, path) -> "BERTMatcher":
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            expected = self._index_config()
            stored = {key: meta.get(key) for key in expected}
            if stored != expected:
                raise ValueError(
                    f"index was built with {stored}, matcher is {expected}"
                )
            matrix = data["index_matrix"].astype(np.float32, copy=False)
            if matrix.shape[1] != self.encoder.dim:
                raise ValueError("index embedding size does not match the encoder")
            self.index_matrix = np.ascontiguousarray(matrix)
            self.doc_offsets = data["doc_offsets"].astype(np.int64, copy=False)
        self.num_jobs = int(meta["num_jobs"])
        self.num_chunks = int(meta["num_chunks"])
        return self
