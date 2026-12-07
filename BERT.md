# BERT embeddings matcher

This is the dense-retrieval (BERT) part of the Intelligent Job Matcher. It has
the same interface as `JaccardMatcher` and `SparseTFIDFMatcher`, and it is
evaluated on the same jobs, test resumes and ground truth as those two
methods.

| File | What it is |
|---|---|
| `bert_matcher.py` | `BERTMatcher`: offline indexing, online query, save/load of the index |
| `test_bert.py` | Correctness and robustness tests (fast fake-encoder tests plus real-model tests) |
| `benchmark_bert.py` | Scaling, ranking quality with ablations, and precomputation speedup |
| `significance_bert.py` | Paired exact significance tests over the 8 test resumes |
| `data/bert_*.csv` | Benchmark results |
| `requirements.txt` | Package versions for all three methods |

## Problem (shared by all three methods)

The input is a resume and N job postings. The task is to return the k postings
most relevant to the resume, best first.

Each method has two phases:

- **Offline (indexing):** turn every posting into a representation once.
- **Online (query):** turn the resume into the same kind of representation,
  score it against every indexed posting, and keep the top k.

The methods differ only in the representation and the score:

| Method | Representation | Score |
|---|---|---|
| Jaccard | Set of word tokens | Size of the intersection over size of the union |
| TF-IDF | Sparse weighted term vector | Cosine similarity |
| BERT | Dense 384-d embedding from a pretrained Transformer | Cosine similarity |

We compare the three on four things:

- Ranking quality: P@k and NDCG@k against labelled relevance.
- Offline indexing time, measured separately from online query latency.
- Memory.
- How each of these grows with N (100 / 1,000 / 10,000).

## Setup and usage

Everything runs inside a virtual environment:

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate && pip install -r requirements.txt
```

```python
from bert_matcher import BERTMatcher

matcher = BERTMatcher()            # all-MiniLM-L6-v2, MaxP, raw text
matcher.fit(job_texts)             # offline: encode every posting once
matcher.query(resume_text, k=10)   # online: [(job_index, cosine), ...] best first
matcher.save_index("data/cache/bert_index.npz")   # reuse without re-encoding
```

```bash
python -m pytest -q test_bert.py
```

```bash
python benchmark_bert.py
```

```bash
python benchmark_bert.py --quick
```

```bash
python significance_bert.py
```

`--quick` is a smoke run: N ≤ 1,000 and the strategy ablation only.

The first run downloads the models from Hugging Face. After that they load
from the local cache.

## Design

### Model

The default model is `sentence-transformers/all-MiniLM-L6-v2`. It is a
6-layer BERT network fine-tuned so that the cosine similarity of its
mean-pooled embeddings reflects meaning.

- 384-d embeddings
- 22.7M parameters
- Reads at most 256 word pieces

Every embedding is L2-normalised. Cosine similarity is then a plain dot
product, so scoring all N jobs is one matrix-vector product.

### Long postings

A BERT encoder reads at most 512 word pieces, and MiniLM reads at most 256. In
`data/jobs_10k.csv` the median posting is about 660 word pieces, and 90.3% are
longer than 256 (90.6% once [CLS] and [SEP] are counted). Plain truncation therefore keeps only the opening of most
postings: the title and the company blurb. It drops the requirements, which is
the part that matches a resume.

Each posting is therefore cut into token windows that fit the model. The
windows follow the tokenizer's offsets and end on word boundaries. The windows
are then combined in one of three ways (see Dai & Callan, SIGIR 2019):

| Strategy | Index | Score of a job |
|---|---|---|
| `firstp` | 1 vector per job (first window only, i.e. truncation) | cosine with that window |
| `meanp` | 1 vector per job (mean of its window vectors, re-normalised) | cosine with the mean |
| `maxp` (default) | 1 vector per window | best cosine over the job's windows |

MaxP is the default for two reasons:

- It is the strategy recommended in the literature for passage-level evidence.
- A requirement buried in the middle of a long posting can still decide the
  match.

We chose it before looking at test-set numbers. It was not tuned on the 8
test resumes.

A resume longer than one window is split the same way, and its window
embeddings are averaged into one query vector.

### Online query

1. Encode the resume.
2. Compute `index_matrix @ q`. For MaxP, also take the max over each job's
   rows with `np.maximum.reduceat`.
3. Find the k-th best score with `argpartition`, in O(N).
4. Sort the k winners. Ties go to the lower job index, so results are
   deterministic.

### Preprocessing decision (professor's point 4)

BERT gets **raw text**. The default `preprocessing="none"` leaves the text as
it is.

Lowercasing, stopword removal and stemming help bag-of-words methods. A
Transformer instead reads the sentence and relies on function words and
morphology for context. The MiniLM tokenizer also lowercases by itself.

The preprocessing ablation below tests this choice. It feeds the encoder the
text produced by the TF-IDF tokenizer (lowercase, tech-term regex, stopword
removal), and then the same text after Porter stemming.

### Precomputation and persistence

`fit()` tokenizes and encodes postings in blocks of 1,024, so tokenizer state
does not grow with N. Only index-sized arrays do: about 3× the index at the
peak for MaxP.

`save_index()` / `load_index()` store the matrix and the job offsets in a
`.npz` file together with the settings that built them. `load_index()` refuses
an index built with a different model, window, strategy or preprocessing.

## Complexity

N is the number of jobs, c the average number of windows per job, L the
tokens per window, d = 384, and P the encoder parameters.

| Phase | Time | Space |
|---|---|---|
| Offline indexing | O(N · c · L · P): one encoder pass per window | O(N · c · d) floats |
| Online: encode the resume | O(L_q · P), independent of N | O(d) |
| Online: score and top-k | O(N · c · d) dot products + O(N) argpartition + O(k log k) | O(N · c) scores (one per window, before MaxP takes the max) |

So indexing should grow linearly in N. Resume encoding should stay flat. The
search step should grow linearly, but with a tiny constant: at N = 10,000 and
MaxP it is about 33k × 384 multiply-adds.

## Results

The tables come from one run of `python benchmark_bert.py` on an Apple
Silicon Mac, and the significance tests come from `python significance_bert.py`
on that run's per-resume CSV. The FirstP-vs-MaxP analysis further down used
separate diagnostic scripts that are not part of the repo. The setup was:

- 12 torch CPU threads, plus the MPS GPU.
- Python 3.13, torch 2.15, sentence-transformers 6.3.
- Model all-MiniLM-L6-v2 and the MaxP strategy, unless a row says otherwise.
- N is always the first N rows of `data/jobs_10k.csv`, the same nested
  subsets the TF-IDF benchmark uses.

The CSVs in `data/` hold every measured column.

### Offline indexing vs online query (professor's point 3)

Each (device, N) cell runs in a fresh process. The fixed costs are reported
apart from indexing time:

- Library import: about 5 s.
- Model load and warm-up: 0.6–0.9 s.

Query latency is split into two parts: encoding the resume, and search plus
top-k.

| Device | N | Windows | Index time (s) | Jobs/s | Index MB | Mean query (ms) | p95 (ms) | Encode (ms) | Search (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 100 | 326 | 1.21 | 83 | 0.48 | 4.42 | 4.83 | 4.35 | 0.043 |
| CPU | 1,000 | 3,272 | 11.60 | 86 | 4.80 | 5.11 | 6.10 | 5.02 | 0.125 |
| CPU | 10,000 | 33,088 | 116.00 | 86 | 48.55 | 5.02 | 5.50 | 4.29 | 0.719 |
| MPS | 100 | 326 | 0.32 | 309 | 0.48 | 4.03 | 4.16 | 3.95 | 0.026 |
| MPS | 1,000 | 3,272 | 2.93 | 341 | 4.80 | 4.03 | 4.14 | 4.00 | 0.059 |
| MPS | 10,000 | 33,088 | 44.79 | 223 | 48.55 | 5.06 | 5.83 | 4.32 | 0.707 |

These line up with the complexity analysis:

- **Indexing is linear in N.** Its log-log slope is 0.99 on CPU, and the
  throughput stays at a constant ~86 jobs/s.
- **The index is exactly linear.** It is 33,088 × 384 float32 values = 48.5
  MiB (50.8 million bytes). All MB figures here are 2^20 bytes.
- **Query latency is almost flat.** About 85–99% of it is encoding the resume,
  which does not depend on N.
- **Search grows with N but stays under 1 ms at 10k.** Its slope is 0.76 on CPU
  between 1k and 10k. Below that, fixed overheads dominate.

On MPS, throughput drops between 1k and 10k (341 → 223 jobs/s). CPU
throughput stays flat, so the algorithm is not the cause. The likely cause is
GPU clock or thermal state over a 45 s run. That was not measured, but the same
1k encode ran at only ~230 jobs/s in the later speedup run.

**Memory.** Memory is what macOS charges the process (`phys_footprint`). Unlike
RSS, it includes MPS/Metal buffers.

| | CPU, N=10k | MPS, N=10k |
|---|---:|---:|
| After import + model load | 500 MB | 1,723 MB (Metal reserves ~1 GB up front) |
| Extra while indexing | +890 MB | +328 MB |
| Process peak | 1,390 MB | 2,051 MB |
| Model weights | 86.7 MB | 86.7 MB |
| Index | 48.5 MB | 48.5 MB |

`fit()` tokenizes and encodes 1,024 postings at a time, so the tokenizer's
memory does not grow with N. Only index-sized arrays grow: for MaxP, `fit()`
briefly holds the per-block embeddings, their concatenation and the final
matrix at once. The extra memory during indexing is therefore nearly flat in
N: +781 MB at 1k and +890 MB at 10k.
Before blocking, at 10k, tokenization alone added about 2 GB.

These process-level numbers include Python, torch and the model. They are not
comparable with the tracemalloc `peak_mb` in `tfidf_scaling_results.csv`,
which counts only Python-heap allocations. Compare index sizes instead.

### Cross-method cost at N = 10,000 (same machine, same run)

| Method | Index time | Index size | Mean query | Fixed cost |
|---|---:|---:|---:|---|
| Jaccard | 1.4 s | 289.7 MB | 75.9 ms | – |
| TF-IDF (sublinear) | 2.4 s | 43.3 MB | 0.20 ms | – |
| BERT MaxP, CPU | 116 s | 48.5 MB | 5.0 ms | 86.7 MB model, ~6 s import + load |
| BERT MaxP, MPS | 45 s | 48.5 MB | 5.1 ms | same |

The Jaccard and TF-IDF rows were re-measured in the same run as the BERT
rows. They match the teammates' own CSVs in kind: TF-IDF 3.2 s and 43.3 MB;
Jaccard 2.8 s and 290 MB.

- **Indexing:** BERT is 19× (MPS) to 49× (CPU) slower than TF-IDF.
- **Queries:** BERT is about 25× slower than TF-IDF, but about 15× faster than
  Jaccard, which compares token sets job by job in Python.
- **Index size:** BERT's MaxP index is about the same size as TF-IDF's.

### Precomputation (offline index) speedup

Setup: N = 1,000, MaxP, the model loaded once in both modes.

- **Naive:** re-encode every posting for every query.
- **Precomputed:** encode the resume and search the stored index.

| Device | Naive (ms/query) | Precomputed (ms/query) | Speedup | Index save / load |
|---|---:|---:|---:|---|
| CPU | 12,310 | 4.35 | 2,828× | 11.6 ms / 12.1 ms (4.8 MB `.npz`) |
| MPS | 4,370 | 4.10 | 1,067× | 11.1 ms / 7.4 ms |

For comparison, TF-IDF's speedup is 3,737×.

Without an offline phase, BERT cannot answer interactively, even at N = 1,000.
With one, a query costs about one resume encoding, and a stored index loads in
milliseconds.

(The naive MPS time here is higher than the 2.9 s index time in the scaling
table for the same N. This run came after the ~20-minute quality run, and GPU
throughput varies between runs; clocks were not measured. The factor is about
10³ either way.)

### Ranking quality (professor's point 2)

**Setup:**

- N = 10,000 jobs.
- The 8 test resumes and the ground truth are the same as in
  `benchmark_tfidf.py`:
  - A job is **relevant** if its skill labels include the resume's category.
  - It gets **grade 2** if its title also contains one of the category's
    keywords, and grade 1 otherwise.
- Metrics are averaged over the 8 resumes. Per-resume values are in
  `data/bert_per_query_results.csv`.
- Jaccard and TF-IDF were re-run on the same queries in the same run. The
  TF-IDF row equals the teammate's own `+ Sublinear TF` result.
- BERT ran on the GPU (MPS). An independent CPU re-run of the three
  all-MiniLM strategies produced identical top-10 lists. Device noise in the scores (< 7e-7) is about 100× smaller than
  the smallest score gap at rank 10, so the metrics do not depend on the
  device.

| Group | Config | Window | P@5 | P@10 | NDCG@5 | NDCG@10 | Windows | Index (s, MPS) | Index MB | Query (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | Jaccard (default preprocessing) | – | 0.850 | 0.825 | 0.809 | 0.783 | – | 1.4 (CPU) | 289.7 | 75.9 |
| reference | TF-IDF (sublinear TF) | – | 0.850 | 0.863 | 0.814 | 0.823 | – | 2.4 (CPU) | 43.3 | 0.2 |
| strategy | FirstP (truncate to 256) | 256 | 0.975 | 0.938 | 0.958 | 0.927 | 10,000 | 16.0 | 14.7 | 5.0 |
| strategy | MeanP (average windows) | 256 | 0.950 | 0.938 | 0.934 | 0.918 | 33,088 | 42.5 | 14.7 | 5.0 |
| strategy | **MaxP (best window, default)** | 256 | 0.925 | 0.925 | 0.865 | 0.876 | 33,088 | 41.2 | 48.5 | 5.4 |
| model | all-MiniLM-L6-v2 (= MaxP above) | 256 | 0.925 | 0.925 | 0.865 | 0.876 | 33,088 | 41.2 | 48.5 | 5.4 |
| model | multi-qa-MiniLM-L6-cos-v1 | 256 | 0.750 | 0.825 | 0.801 | 0.831 | 33,088 | 41.2 | 48.5 | 5.8 |
| model | bge-small-en-v1.5 (+query prompt) | 256 | 0.875 | 0.850 | 0.832 | 0.811 | 33,088 | 76.4 | 48.5 | 8.6 |
| model | bert-base-uncased (vanilla, mean-pooled) | 256 | 0.750 | 0.713 | 0.685 | 0.660 | 33,088 | 362.6 | 97.0 | 10.9 |
| window | multi-qa-MiniLM-L6-cos-v1 | 512 | 0.900 | 0.900 | 0.906 | 0.893 | 18,989 | 56.3 | 27.9 | 5.2 |
| window | bge-small-en-v1.5 (+query prompt) | 512 | 0.925 | 0.863 | 0.913 | 0.852 | 18,989 | 91.9 | 27.9 | 8.3 |
| window | bert-base-uncased | 512 | 0.650 | 0.662 | 0.543 | 0.568 | 18,989 | 352.6 | 55.7 | 10.2 |
| preprocessing | Raw text (= MaxP above) | 256 | 0.925 | 0.925 | 0.865 | 0.876 | 33,088 | 41.2 | 48.5 | 5.4 |
| preprocessing | Lower + Tech Regex + SW | 256 | 0.925 | 0.850 | 0.855 | 0.793 | 23,897 | 54.2 | 35.1 | 5.7 |
| preprocessing | + Porter stemming | 256 | 0.900 | 0.838 | 0.829 | 0.811 | 31,161 | 69.5 | 45.7 | 6.0 |

The model rows all use the same 256-token window, so they compare encoders
only. The window rows repeat three of those models at their own 512-token
limit. (all-MiniLM-L6-v2 stops at 256. multi-qa-MiniLM was trained on at most
250 word pieces.)

#### How much these numbers can carry

There are only 8 test resumes. One relevant job more or less in a top-10 moves
mean P@10 by 0.0125.

`python significance_bert.py` runs paired exact tests on the per-resume
values: a sign test, a Wilcoxon signed-rank test and a sign-flip permutation
test. It writes the results for 16 comparisons on NDCG@10 and P@10 to
`data/bert_significance.csv`. The main ones:

| Comparison (NDCG@10) | Mean diff | Resumes won/tied/lost | Exact p (lowest of the 3 tests) | Verdict |
|---|---:|---:|---:|---|
| all-MiniLM vs vanilla bert-base (both 256) | +0.216 | 8 / 0 / 0 | 0.008 | Sentence-BERT fine-tuning clearly matters |
| FirstP vs TF-IDF (sublinear) | +0.104 | 7 / 0 / 1 | 0.031 (sign test 0.070) | Suggestive only: FirstP was picked as the best strategy after the fact |
| MaxP vs TF-IDF (sublinear) | +0.053 | 5 / 0 / 3 | 0.38 | Not distinguishable |
| FirstP vs MaxP | +0.051 | 3 / 2 / 3 | 0.375 | Noise |
| MeanP vs MaxP | +0.042 | 4 / 2 / 2 | 0.125 | Noise |
| Raw vs TF-IDF-tokenized text (MaxP) | +0.083 | 5 / 0 / 3 | 0.17 | Same direction in both preprocessing rows, not significant |
| all-MiniLM vs multi-qa / bge (256) | +0.045 / +0.065 | 6/0/2, 5/0/3 | 0.29 / 0.36 | Noise |

The smallest p-value any exact test can reach with 8 resumes is 0.0078.

- With 16 comparisons per metric, nothing survives a Holm correction. The
  strongest result has an adjusted p of 0.12.
- The only other nominal result is on P@10: multi-qa at 512 tokens beats
  multi-qa at 256 (6/2/0, p = 0.031).
- "Noise" here means the test cannot see a difference this small (it needs
  roughly 0.07–0.2 NDCG@10). It does not mean the methods are equal.

**What we can say:**

- **Sentence-BERT vs vanilla BERT.** Every Sentence-BERT model beats vanilla
  BERT by a wide margin on NDCG@10 (0.81–0.89 vs 0.57–0.66). The only non-win
  is P@5 at 256 tokens, where multi-qa ties it (0.750). Embedding similarity is
  learned during fine-tuning, not inherited from pretraining.
- **all-MiniLM vs TF-IDF and Jaccard.** all-MiniLM-L6-v2 on raw text (any of
  the three strategies) scores above sublinear TF-IDF and Jaccard on average.
  Under the exact tests, only FirstP's NDCG@10 lead over TF-IDF is even
  nominally significant.
- **Not every BERT setup wins.** bge-small at 256 tokens and both preprocessed
  variants score below sublinear TF-IDF on NDCG@10.
- **TF-IDF + bigrams.** No BERT setup is far ahead of the teammate's best
  TF-IDF config (+bigrams, NDCG@10 0.856). FirstP is +0.07 on average,
  winning 4, tying 1 and losing 3 of the 8 resumes in a separate per-resume
  check.

**Preprocessing (professor's point 4).** Raw text scored higher than both
preprocessed variants on every metric. The one exception is P@5 against the
TF-IDF tokenizer, which tied. The gap was
0.065–0.083 NDCG@10. It is not significant, but it points the same way as the
reasoning above, so BERT keeps raw text.

Preprocessing removes the function words and word forms that the Transformer
uses for context. It does not make the input much shorter either. Stop-word
removal cuts the windows by 28% (24k vs 33k), at a cost in accuracy. Stemmed
text produces almost as many windows as raw text (31k vs 33k).

#### FirstP vs MaxP

MaxP was chosen as the default before any results were in. At N = 10,000 it
has the lowest NDCG@10 of the three strategies.

At N = 1,000 the three were within 0.003 NDCG@10 of each other (MeanP 0.713,
MaxP 0.711, FirstP 0.710). That came from a separate `--quick` run, which is
not in `data/`. In that run MaxP led on P@5 (0.900, vs 0.825 for MeanP and
0.700 for FirstP).

A per-job, per-window analysis found the following. It was cross-checked by a
second, independent analysis.

- **Mostly one resume.** Most of the 0.051 gap comes from the Sales resume.
  There, a "Strategic Customer Success Manager" posting labelled *Other* moves
  from FirstP rank 3,773 to MaxP rank 1. Its first window is a company blurb
  (cosine 0.33). Its third window ("8+ years B2B experience in account
  management, sales …") scores 0.69. Health Care and
  Marketing also favour FirstP. IT favours MaxP, as do Finance and Human
  Resources by small margins (0.017 and 0.003).
- **Error counts are nearly the same.** In total, MaxP puts only one more
  non-relevant job in the top 10 than FirstP does (6 vs 5 out of 80). The rest
  of the gap comes from where those errors rank and from grade-1 vs grade-2
  hits.
- **Title anchoring.** Every posting starts with its title, so FirstP always
  scores the title. The grade-2 rule is a title-keyword rule. In MaxP's top 10,
  hits that win on a later window are less often grade 2 (79% vs 92%).
- **Extra windows add noise as well as signal.** MaxP's gain over the first
  window grows with the number of windows (+0.04 at 2 windows, +0.12 at 8).
  Part of that gain is real signal and part is length-linked noise, and the
  noise lets a few long, adjacent-role postings into the top 10.
- **Boilerplate is not the cause.** In a manual reading, none of the winning
  windows of MaxP's false positives were EEO, benefits or pay text. They were
  qualification lines from adjacent roles.
- **Label noise.** 4 of MaxP's 6 "false positives" are plainly mislabelled:
  - a Travel Nurse RN labelled *Management | Manufacturing*,
  - a Financial Analyst without *Finance*,
  - an accounting role without *Accounting*,
  - a marketing manager without *Marketing*.

  Two of these sit at the same ranks in FirstP's top 10. The grade-2 rule also
  misses titles with "nursing" and "Human Resource".
- **Deeper in the ranking, MaxP finds more relevant jobs, but not
  better-graded ones.**
  - On the full corpus it is better by P@100 (0.778 vs 0.753) and AUC (0.847
    vs 0.832).
  - Graded NDCG@50 (0.795 vs 0.807) and NDCG@100 (0.730 vs 0.728) do not
    favour it.
  - On random 1,000-job subsets MaxP is slightly ahead on NDCG@10 (0.731 vs
    0.715). On 2,500- and 5,000-job subsets FirstP is ahead (0.817 vs 0.805,
    and 0.880 vs 0.863).

**Conclusion.** The 8 resumes cannot separate the three strategies. MaxP stays
the default because it was chosen a priori, and the evidence does not overturn
it.

FirstP is a fair alternative when cost matters: 3.3× fewer windows to encode,
2.6× faster indexing and a 3.3× smaller index. MaxP and FirstP each win somewhere: FirstP at the
very top of the ranking at 10k, and MaxP deeper down by P@100 and AUC (but not
by graded NDCG@50/100).

Blending the two (score = ½ first window + ½ best window) recovered most of the
NDCG@10 loss in an exploratory check: 0.917, vs 0.876 for MaxP and 0.927 for
FirstP. P@10 stayed at 0.925. We chose that variant after seeing these
8 queries, so it would need a separate validation set before anyone uses it.

## Correctness and robustness

`test_bert.py` has 23 tests and runs in about 10 s.

**Exact logic tests (fake encoder).** A deterministic bag-of-words stand-in
for the encoder makes the matcher's own logic exactly checkable:

- Window spans, word boundaries and overlap.
- MaxP = best window cosine; MeanP = cosine with the mean window.
- FirstP = truncation.
- Scores equal scikit-learn's `cosine_similarity`.
- Blocked `fit()` gives the same index as a single pass.
- Top-k equals a full stable sort, even with many ties.
- `save_index` / `load_index` round-trip, including rejecting a mismatched
  index.

**Real-model tests (all-MiniLM-L6-v2 on CPU):**

- Scores equal `sentence_transformers.util.cos_sim` and scikit-learn, and are
  deterministic.
- The first window reproduces the model's own truncation.
- A resume with no shared words still finds the right posting. "Physician
  treating sick people" ranks "Medical doctor for hospital inpatients" first,
  where Jaccard scores every job 0.
- MaxP finds requirements that sit past the truncation point.

**Proposal edge cases:**

- Empty, whitespace-only, `None` and NaN postings score 0.0, with no NaN or
  division errors.
- A posting that repeats one word is ranked below a varied posting that
  matches the resume.
- Unrelated documents score near 0.
- An empty resume gives all zeros.
- An empty index returns `[]`.
- A resume longer than one window is split and averaged.

## How the professor's comments are addressed

1. **Clearer problem description.** See "Problem" above. It is written for all
   three methods, so the team can reuse it.
2. **Ranking-quality metrics.** We report P@5, P@10, NDCG@5 and NDCG@10 on the
   shared labelled benchmark. Per-resume results are in
   `data/bert_per_query_results.csv`, and paired significance tests are in
   `significance_bert.py`.
3. **Indexing time vs query latency.** These are measured separately. Library
   import and model load are measured separately again, and query latency is
   split into encoding and search, on CPU and GPU.
4. **Preprocessing decision.** BERT gets raw text. The ablation compares raw
   text with the TF-IDF tokenizer, with and without stemming. Raw text scores
   highest on every metric except P@5, where it ties with the TF-IDF tokenizer.
   The gap is not significant.

## Limitations

- **Only 8 test resumes.** Most differences between BERT variants, and between
  MaxP and TF-IDF, are within noise. A larger query set (for example one
  resume per skill category, or several per category) would be needed to rank
  strategies or models.
- **Ground truth comes from job metadata, not from human judgments.**
  - Labels are sometimes wrong.
  - The title-keyword grading matches substrings. "rn" matches "PRN", and
    "nurse" does not match "nursing".
  - At N = 10,000 each category has 217–2,132 relevant jobs, so P@10 is close
    to its ceiling for every strong method. That is also why every method
    scores higher at 10k than at 1k.
- **Memory is not comparable across methods.** BERT memory is measured at the
  process level; TF-IDF's `peak_mb` comes from tracemalloc. Only index sizes
  compare like for like.
- **Timings come from one Apple Silicon machine.** GPU timings vary with
  clocks and temperature. CPU timings use torch's default 12 threads.

## Notes for the rest of the team

These are left for the teammates; their files were not changed.

- **Tie-breaking in `JaccardMatcher.query` and `SparseTFIDFMatcher.query`.**
  `argpartition` picks arbitrarily among jobs tied at the k-th score. When many
  jobs tie, the top-k is not the "lower index wins" order.

  Example: with 30 identical postings, `query(..., k=5)` returns jobs
  `[18, 19, 20, 22, 24]` instead of `[0, 1, 2, 3, 4]`. The Jaccard docstring
  says "ties use lower job IDs", and the TF-IDF code comment says "then lowest
  job ID".

  On this benchmark it changes no result. The benchmarks call `query(k=10)`,
  and no resume has a score tie across ranks 10/11, so every Jaccard and TF-IDF
  top 10 equals the full stable sort. Jaccard does have exact ties inside its
  top 10 (four resumes at 10k), but the final sort already puts the lower index
  first there. `BERTMatcher.top_k` shows
  the three-line fix: keep the jobs above the k-th score, plus the
  lowest-index jobs tied with it.
- **`benchmark_jaccard.py` shuffles the dataset again**
  (`sample(frac=1, random_state=42)`) before taking `[:100]` and `[:1000]`. Its
  small-N subsets are therefore different jobs from the ones the TF-IDF and
  BERT benchmarks use. The file is already shuffled, so plain `[:n]` would line
  the three up.
- `requirements.txt` is a new shared file listing the packages for all three
  methods.
- The shared `.gitignore` was left unchanged. Consider adding `.venv/`,
  `data/cache/` (saved BERT indexes), `__pycache__/` and `.pytest_cache/` to
  it.
