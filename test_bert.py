"""Correctness and edge-case tests for bert_matcher.py.

Two layers:
  * FakeEncoder tests check the matcher's own logic (windowing, FirstP /
    MeanP / MaxP aggregation, top-k, edge cases, save/load) exactly and fast.
  * Real-model tests run all-MiniLM-L6-v2 on CPU and compare against
    sentence-transformers and scikit-learn, plus semantic sanity checks.
    They are skipped if the model cannot be loaded (e.g. offline, no cache).

Run with:  python -m pytest -q test_bert.py   (or: python test_bert.py)
"""

import functools
import re

import numpy as np
import pytest

from bert_matcher import (
    BERTMatcher,
    SentenceTransformerEncoder,
    l2_normalize,
    window_spans,
)


# ----------------------------------------------------------------------
# A deterministic stand-in for BERT: one token per whitespace word,
# embedding = L2-normalised bag of words over a fixed vocabulary.
# ----------------------------------------------------------------------

class FakeEncoder:
    model_name = "fake-bag-of-words"
    num_special_tokens = 2

    def __init__(self, vocab, max_seq_length=6):
        self.vocab = {w: i for i, w in enumerate(vocab)}
        self.dim = len(vocab) + 1  # last column = out-of-vocabulary bucket
        self.max_seq_length = max_seq_length  # window = max_seq_length - 2
        self.encoded_batches = []

    def prompt_token_count(self, prompt):
        return len(prompt.split()) if prompt else 0

    def tokenize_with_offsets(self, texts):
        out = []
        for text in texts:
            matches = list(re.finditer(r"\S+", text))
            out.append(([(m.start(), m.end()) for m in matches],
                        list(range(len(matches)))))
        return out

    def raw_vector(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for w in text.lower().split():
            v[self.vocab.get(w, self.dim - 1)] += 1.0
        return v

    def encode(self, texts, prompt=None):
        self.encoded_batches.append(list(texts))
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self.raw_vector(t) for t in texts]))

    def parameter_bytes(self):
        return 0


VOCAB = ["python", "sql", "aws", "java", "chef", "baker", "cook", "cake",
         "nurse", "icu", "filler"]


def cos(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na == 0 or nb == 0 else float(a @ b / (na * nb))


# ----------------------------------------------------------------------
# Windowing
# ----------------------------------------------------------------------

def test_window_spans_cover_text_in_order():
    text = "a b c d e f g h i j"
    enc = FakeEncoder(VOCAB)
    offsets, word_ids = enc.tokenize_with_offsets([text])[0]

    spans = window_spans(offsets, word_ids, window=4)
    assert [text[a:b] for a, b in spans] == ["a b c d", "e f g h", "i j"]

    # Overlap: each window starts `overlap` tokens before the previous end.
    spans = window_spans(offsets, word_ids, window=4, overlap=2)
    assert [text[a:b] for a, b in spans] == [
        "a b c d", "c d e f", "e f g h", "g h i j"]

    # A cap on windows (FirstP uses max_windows=1 = truncation).
    spans = window_spans(offsets, word_ids, window=4, max_windows=1)
    assert [text[a:b] for a, b in spans] == ["a b c d"]

    assert window_spans([], [], window=4) == []
    with pytest.raises(ValueError):
        window_spans(offsets, word_ids, window=0)


def test_window_spans_respect_word_boundaries():
    # Tokens 0-1 form word 0, tokens 2-4 form word 1, token 5 is word 2.
    text = "abcdefghij"
    offsets = [(0, 2), (2, 3), (3, 5), (5, 6), (6, 8), (8, 10)]
    word_ids = [0, 0, 1, 1, 1, 2]

    # A 4-token window would cut word 1 -> it backs off to the word boundary;
    # the second window then holds word 1 (3 tokens) + word 2 (1 token).
    spans = window_spans(offsets, word_ids, window=4)
    assert spans == [(0, 3), (3, 10)]

    # A word longer than the window still has to be cut (no infinite loop).
    spans = window_spans(offsets, word_ids, window=1)
    assert spans[0] == (0, 2) and spans[-1] == (8, 10)
    assert len(spans) == 6

    # Overlap that would land mid-word backs off to a word start.
    spans = window_spans(offsets, word_ids, window=5, overlap=1)
    assert spans[0] == (0, 8)          # words 0-1 (5 tokens)
    assert spans[1][0] == 3            # restarts at the start of word 1


# ----------------------------------------------------------------------
# Aggregation strategies (exact, with the fake encoder)
# ----------------------------------------------------------------------

LONG_JOB = "python sql aws java chef baker cook cake"   # 2 windows of 4 words
SHORT_JOB = "nurse icu"
JOBS = [LONG_JOB, SHORT_JOB, ""]


def test_maxp_is_best_window_cosine():
    enc = FakeEncoder(VOCAB)
    m = BERTMatcher(encoder=enc, strategy="maxp").fit(JOBS)
    assert m.num_chunks == 3
    assert m.index_matrix.shape == (4, enc.dim)    # 2 + 1 + zero row for ""
    assert list(m.doc_offsets) == [0, 2, 3, 4]

    for resume in ["chef cake", "python", "nurse", "python chef"]:
        q = enc.raw_vector(resume)
        expected = [
            max(cos(q, enc.raw_vector("python sql aws java")),
                cos(q, enc.raw_vector("chef baker cook cake"))),
            cos(q, enc.raw_vector(SHORT_JOB)),
            0.0,
        ]
        assert np.allclose(m.score_all(resume), expected, atol=1e-6), resume


def test_meanp_is_cosine_with_mean_of_windows():
    enc = FakeEncoder(VOCAB)
    m = BERTMatcher(encoder=enc, strategy="meanp").fit(JOBS)
    assert m.index_matrix.shape == (3, enc.dim)
    w1 = l2_normalize(enc.raw_vector("python sql aws java"))
    w2 = l2_normalize(enc.raw_vector("chef baker cook cake"))
    mean_vec = (w1 + w2) / 2

    resume = "python chef"
    q = enc.raw_vector(resume)
    expected = [cos(q, mean_vec), cos(q, enc.raw_vector(SHORT_JOB)), 0.0]
    assert np.allclose(m.score_all(resume), expected, atol=1e-6)


def test_firstp_is_truncation():
    enc = FakeEncoder(VOCAB)
    m = BERTMatcher(encoder=enc, strategy="firstp").fit(JOBS)
    assert m.num_chunks == 2                       # only the first window
    # Everything after the first window is invisible to FirstP ...
    assert m.score_all("chef cake")[0] == 0.0
    # ... but MaxP and MeanP still see it.
    for strategy in ("maxp", "meanp"):
        other = BERTMatcher(encoder=enc, strategy=strategy).fit(JOBS)
        assert other.score_all("chef cake")[0] > 0.0


def test_scores_match_sklearn_cosine():
    from sklearn.metrics.pairwise import cosine_similarity

    enc = FakeEncoder(VOCAB, max_seq_length=64)    # every job fits one window
    jobs = ["python sql aws", "chef cake baker", "nurse icu nurse", "java python"]
    resume = "python aws nurse"
    expected = cosine_similarity(
        enc.raw_vector(resume)[None, :],
        np.stack([enc.raw_vector(j) for j in jobs]),
    ).ravel()
    for strategy in ("firstp", "meanp", "maxp"):
        got = BERTMatcher(encoder=enc, strategy=strategy).fit(jobs).score_all(resume)
        assert np.allclose(got, expected, atol=1e-6), strategy


def test_long_resume_is_split_and_averaged():
    enc = FakeEncoder(VOCAB)
    m = BERTMatcher(encoder=enc).fit(["python chef"])
    q = m.encode_query("python python python python chef chef chef chef")
    expected = l2_normalize(
        (l2_normalize(enc.raw_vector("python python python python"))
         + l2_normalize(enc.raw_vector("chef chef chef chef"))) / 2
    )
    assert np.allclose(q, expected, atol=1e-6)


def test_max_chunks_caps_windows_per_job():
    enc = FakeEncoder(VOCAB)
    m = BERTMatcher(encoder=enc, strategy="maxp", max_chunks=1).fit(JOBS)
    assert m.num_chunks == 2
    assert m.score_all("chef cake")[0] == 0.0
    with pytest.raises(ValueError):
        BERTMatcher(encoder=enc, max_chunks=0)


@pytest.mark.parametrize("strategy", ["firstp", "meanp", "maxp"])
def test_fit_in_blocks_matches_single_block(strategy):
    # Blocks of 2 postings, including empty ones that straddle block edges,
    # must give exactly the same index as encoding everything at once.
    jobs = ["", "python sql aws java chef baker cook cake", "nurse icu", "",
            "   ", "cook cake chef baker python sql aws java nurse icu", "sql"]
    whole = BERTMatcher(encoder=FakeEncoder(VOCAB), strategy=strategy)
    whole.fit_block_size = 1000
    whole.fit(jobs)
    blocked = BERTMatcher(encoder=FakeEncoder(VOCAB), strategy=strategy)
    blocked.fit_block_size = 2
    blocked.fit(jobs)
    assert len(blocked.encoder.encoded_batches) == 4
    assert blocked.num_chunks == whole.num_chunks
    np.testing.assert_array_equal(blocked.doc_offsets, whole.doc_offsets)
    np.testing.assert_array_equal(blocked.index_matrix, whole.index_matrix)


def test_prompts_shrink_the_window():
    enc = FakeEncoder(VOCAB, max_seq_length=8)
    m = BERTMatcher(encoder=enc, document_prompt="passage :", query_prompt="query")
    assert m.doc_window == 8 - 2 - 2
    assert m.query_window == 8 - 2 - 1
    with pytest.raises(ValueError):
        BERTMatcher(encoder=enc, document_prompt="a b c d e f g h")


# ----------------------------------------------------------------------
# Edge cases (same ones the Jaccard / TF-IDF tests cover)
# ----------------------------------------------------------------------

def test_edge_cases_fake():
    enc = FakeEncoder(VOCAB)
    jobs = ["", "   ", "python " * 50, "python sql aws java",
            "chef baker cook cake", None, float("nan")]
    for strategy in ("firstp", "meanp", "maxp"):
        m = BERTMatcher(encoder=enc, strategy=strategy).fit(jobs)
        scores = m.score_all("python sql aws")
        assert scores.shape == (len(jobs),) and scores.dtype == np.float64
        assert np.all(np.isfinite(scores))
        assert scores[0] == scores[1] == scores[5] == scores[6] == 0.0  # empty
        assert scores[4] == 0.0                                       # unrelated
        assert scores[3] > scores[2] > 0.0      # diverse beats repeated-word spam

        assert np.all(m.score_all("") == 0.0)                         # empty resume
        assert np.all(m.score_all("   \n\t") == 0.0)
        assert np.all(m.score_all(None) == 0.0)

    empty = BERTMatcher(encoder=enc).fit([])
    assert empty.num_jobs == 0
    assert len(empty.score_all("python")) == 0
    assert empty.query("python") == []
    assert empty.index_memory_bytes() > 0 or empty.index_matrix.size == 0


def test_query_ranking_and_ties():
    enc = FakeEncoder(VOCAB, max_seq_length=64)
    jobs = ["chef cake", "python sql", "python sql", "python", "nurse"]
    m = BERTMatcher(encoder=enc).fit(jobs)

    results = m.query("python sql", k=3)
    assert [i for i, _ in results] == [1, 2, 3]       # tie 1/2 -> lower id first
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)

    assert m.query("python", k=0) == []
    assert m.query("python", k=-1) == []
    assert len(m.query("python", k=100)) == len(jobs)

    # query() is score_all() + top-k; search() is the same without encoding.
    q = m.encode_query("python sql")
    assert m.search(q, k=3) == results


def test_query_matches_full_sort():
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 5, size=200).astype(np.float64)  # many ties
    expected = sorted(range(200), key=lambda i: (-scores[i], i))[:17]
    assert [i for i, _ in BERTMatcher.top_k(scores, 17)] == expected


def test_index_memory_and_persistence(tmp_path):
    enc = FakeEncoder(VOCAB)
    m = BERTMatcher(encoder=enc, strategy="maxp").fit(JOBS)
    assert m.index_memory_bytes() == m.index_matrix.nbytes + m.doc_offsets.nbytes
    assert m.index_matrix.dtype == np.float32

    path = tmp_path / "index.npz"
    m.save_index(path)
    loaded = BERTMatcher(encoder=enc, strategy="maxp").load_index(path)
    for resume in ["python chef", "nurse", ""]:
        assert np.array_equal(loaded.score_all(resume), m.score_all(resume))
    assert loaded.num_jobs == 3 and loaded.num_chunks == 3

    # An index built with a different configuration is refused.
    with pytest.raises(ValueError):
        BERTMatcher(encoder=enc, strategy="meanp").load_index(path)


def test_invalid_options():
    enc = FakeEncoder(VOCAB)
    with pytest.raises(ValueError):
        BERTMatcher(encoder=enc, strategy="sump")
    with pytest.raises(ValueError):
        BERTMatcher(encoder=enc, preprocessing="lemmatize")


def test_preprocessing_matches_tfidf_tokenizer():
    from tfidf_matcher import SparseTFIDFMatcher

    enc = FakeEncoder(VOCAB)
    text = "The Senior C++ and .NET Engineer, with CI/CD and Node.js experience"
    tfidf_tokens = SparseTFIDFMatcher().tokenize(text)

    m = BERTMatcher(encoder=enc, preprocessing="lowercase_stopwords")
    assert m.preprocess(text) == " ".join(tfidf_tokens)

    m = BERTMatcher(encoder=enc, preprocessing="lowercase_stopwords_stem")
    assert "engin" in m.preprocess(text).split()        # Porter stem
    assert BERTMatcher(encoder=enc).preprocess(text) == text  # default: raw


# ----------------------------------------------------------------------
# Real BERT model (all-MiniLM-L6-v2 on CPU)
# ----------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _load_real_encoder():
    try:
        return SentenceTransformerEncoder(device="cpu")
    except Exception as exc:  # pragma: no cover - depends on network/cache
        return exc


def real_encoder():
    enc = _load_real_encoder()
    if isinstance(enc, Exception):
        pytest.skip(f"BERT model unavailable: {enc}")
    return enc


def test_real_scores_match_sentence_transformers_and_sklearn():
    from sentence_transformers import util
    from sklearn.metrics.pairwise import cosine_similarity

    enc = real_encoder()
    jobs = [
        "Senior Python developer with C++ and machine learning experience.",
        "Frontend engineer skilled in React, TypeScript, and Node.js.",
        "Data scientist building NLP pipelines in Python and PyTorch.",
        "Registered nurse for a busy emergency department.",
    ]
    resume = "Python engineer experienced in machine learning, C++, and PyTorch."

    raw_jobs = enc.model.encode(jobs, normalize_embeddings=False)
    raw_resume = enc.model.encode([resume], normalize_embeddings=False)
    expected_st = util.cos_sim(raw_resume, raw_jobs).numpy().ravel()
    expected_sk = cosine_similarity(raw_resume, raw_jobs).ravel()
    assert np.allclose(expected_st, expected_sk, atol=1e-5)

    # Short jobs fit in one window, so all three strategies equal plain cosine.
    for strategy in ("firstp", "meanp", "maxp"):
        got = BERTMatcher(encoder=enc, strategy=strategy).fit(jobs).score_all(resume)
        assert np.allclose(got, expected_st, atol=1e-5), strategy

    # Deterministic: the same query twice gives identical scores.
    m = BERTMatcher(encoder=enc).fit(jobs)
    assert np.array_equal(m.score_all(resume), m.score_all(resume))


def test_real_window_split_reproduces_model_truncation():
    """FirstP's first window == what model.encode() sees after truncation."""
    enc = real_encoder()
    long_job = ("Our company values teamwork and growth. " * 60
                + "We need a Python developer.")
    m = BERTMatcher(encoder=enc, strategy="firstp").fit([long_job])
    truncated = l2_normalize(enc.model.encode([long_job]))[0]
    assert cos(m.index_matrix[0], truncated) > 0.999


def test_real_semantic_match_without_shared_words():
    """BERT ranks a synonym match first where Jaccard sees no overlap at all."""
    from jaccard_matcher import JaccardMatcher

    enc = real_encoder()
    jobs = [
        "Backend software engineer writing Go microservices",
        "Medical doctor for hospital inpatients",
        "Pastry chef baking sourdough bread",
    ]
    resume = "Physician treating sick people"
    assert np.all(JaccardMatcher().fit(jobs).score_all(resume) == 0.0)

    results = BERTMatcher(encoder=enc).fit(jobs).query(resume, k=3)
    assert results[0][0] == 1


def test_real_maxp_finds_requirements_after_the_truncation_point():
    """Postings that share a long boilerplate opening look identical to FirstP."""
    enc = real_encoder()
    boilerplate = ("We are an equal opportunity employer and value diversity "
                   "at our company. ") * 30          # ~390 word pieces
    jobs = [
        boilerplate + "We need a forklift operator for the warehouse.",
        boilerplate + "We need a registered nurse for the intensive care unit.",
    ]
    resume = "ICU registered nurse"

    firstp = BERTMatcher(encoder=enc, strategy="firstp").fit(jobs).score_all(resume)
    assert abs(firstp[0] - firstp[1]) < 1e-6           # cannot tell them apart

    for strategy in ("maxp", "meanp"):
        scores = BERTMatcher(encoder=enc, strategy=strategy).fit(jobs).score_all(resume)
        assert scores[1] > scores[0] + 0.1, strategy


def test_real_edge_cases():
    enc = real_encoder()
    jobs = [
        "",
        "python " * 50,
        "python sql docker kubernetes aws",
        "culinary pastry chef bakery sourdough",
    ]
    m = BERTMatcher(encoder=enc).fit(jobs)
    scores = m.score_all("python sql aws engineer")
    assert scores[0] == 0.0                              # empty job
    assert np.all(np.abs(scores) <= 1.0 + 1e-5)          # valid cosines
    assert scores[2] > scores[1] > scores[3]             # diverse > spam > unrelated
    assert np.all(m.score_all("") == 0.0)                # empty resume


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
