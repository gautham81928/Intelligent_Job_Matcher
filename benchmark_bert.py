"""Benchmarks for the BERT matcher, laid out like benchmark_tfidf.py.

  1. scaling  offline indexing time vs online query latency at
              N = 100 / 1,000 / 10,000, per device. Query latency is also
              split into resume encoding vs similarity search + top-k.
              Each (device, N) runs in a fresh process so memory is clean.
  2. quality  P@k / NDCG@k on the 8 test resumes and ground truth shared with
              benchmark_tfidf.py (N = 10,000), with ablations over
              - long-posting strategy (firstp / meanp / maxp)
              - encoder model (vanilla BERT vs Sentence-BERT variants), all
                with the same 256-token windows
              - window length (each model at its own 512-token limit)
              - text preprocessing (raw vs TF-IDF tokenizer vs + stemming)
              and Jaccard / TF-IDF run on the same queries for reference.
              The metrics do not depend on the device; the timing columns do
              (see the device column).
  3. speedup  re-encoding every job per query vs querying a precomputed
              index (N = 1,000), plus saving/loading the index, per device.

Memory is what the OS charges the process: phys_footprint on macOS (the
Activity Monitor number, which includes MPS/Metal buffers that RSS misses),
RSS elsewhere. It includes Python, torch and the model, so it is not
comparable with the tracemalloc (Python-heap only) peak in benchmark_tfidf.py;
index_mb is the like-for-like index size.

Usage:
    python benchmark_bert.py                    # everything
    python benchmark_bert.py --only quality     # one experiment
    python benchmark_bert.py --quick            # small smoke run
"""

import argparse
import ctypes
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # before transformers loads

import numpy as np
import pandas as pd
import psutil

from benchmark_tfidf import TEST_RESUMES, build_relevance, ndcg_at_k, precision_at_k
from bert_matcher import (
    DEFAULT_MODEL,
    STRATEGIES,
    BERTMatcher,
    SentenceTransformerEncoder,
    pick_device,
)

DATA_CSV = "data/jobs_10k.csv"
RESULTS_DIR = Path("data")
CACHE_DIR = Path("data/cache")
SIZES = (100, 1_000, 10_000)
QUERY_REPEATS = 5
BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "

WINDOW = 256  # tokens per window for every model in the model ablation

# (group, label, model, max_seq_length, matcher options)
QUALITY_CONFIGS = [
    ("strategy", "FirstP (truncate to 256)", DEFAULT_MODEL, WINDOW, {"strategy": "firstp"}),
    ("strategy", "MeanP (average windows)", DEFAULT_MODEL, WINDOW, {"strategy": "meanp"}),
    ("strategy", "MaxP (best window)", DEFAULT_MODEL, WINDOW, {"strategy": "maxp"}),
    ("model", "all-MiniLM-L6-v2", DEFAULT_MODEL, WINDOW, {"strategy": "maxp"}),
    ("model", "multi-qa-MiniLM-L6-cos-v1",
     "sentence-transformers/multi-qa-MiniLM-L6-cos-v1", WINDOW, {"strategy": "maxp"}),
    ("model", "bge-small-en-v1.5 (+query prompt)", "BAAI/bge-small-en-v1.5", WINDOW,
     {"strategy": "maxp", "query_prompt": BGE_QUERY_PROMPT}),
    ("model", "bert-base-uncased (vanilla, mean-pooled)", "bert-base-uncased", WINDOW,
     {"strategy": "maxp"}),
    # Same models at their own 512-token limit (all-MiniLM-L6-v2 stops at 256).
    # multi-qa-MiniLM was trained on inputs of at most 250 word pieces.
    ("window", "multi-qa-MiniLM-L6-cos-v1 @ 512",
     "sentence-transformers/multi-qa-MiniLM-L6-cos-v1", 512, {"strategy": "maxp"}),
    ("window", "bge-small-en-v1.5 (+query prompt) @ 512", "BAAI/bge-small-en-v1.5", 512,
     {"strategy": "maxp", "query_prompt": BGE_QUERY_PROMPT}),
    ("window", "bert-base-uncased @ 512", "bert-base-uncased", 512, {"strategy": "maxp"}),
    ("preprocessing", "Raw text", DEFAULT_MODEL, WINDOW,
     {"strategy": "maxp", "preprocessing": "none"}),
    ("preprocessing", "Lower + Tech Regex + SW", DEFAULT_MODEL, WINDOW,
     {"strategy": "maxp", "preprocessing": "lowercase_stopwords"}),
    ("preprocessing", "+ Porter stemming", DEFAULT_MODEL, WINDOW,
     {"strategy": "maxp", "preprocessing": "lowercase_stopwords_stem"}),
]


def load_jobs():
    df = pd.read_csv(DATA_CSV)
    jobs = [str(x) for x in df["text"].fillna("")]
    titles = [str(x) for x in df["title"].fillna("")]
    skills = [str(x) for x in df["skills"].fillna("")]
    return jobs, titles, skills


MB = 2**20

if sys.platform == "darwin":
    _libproc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

    class _RusageInfoV4(ctypes.Structure):  # <sys/resource.h> rusage_info_v4
        _fields_ = [("uuid", ctypes.c_uint8 * 16), ("fields", ctypes.c_uint64 * 40)]

    # uint64 fields after the uuid
    _FOOTPRINT, _LIFETIME_MAX_FOOTPRINT, _INTERVAL_MAX_FOOTPRINT = 7, 28, 33

    def _rusage_mb(field: int) -> float:
        info = _RusageInfoV4()
        if _libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
            raise OSError("proc_pid_rusage failed")
        return info.fields[field] / MB


def memory_mb() -> float:
    """Memory the OS charges this process right now."""
    if sys.platform == "darwin":
        return _rusage_mb(_FOOTPRINT)
    return psutil.Process().memory_info().rss / MB


def lifetime_peak_mb() -> float:
    if sys.platform == "darwin":
        return _rusage_mb(_LIFETIME_MAX_FOOTPRINT)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10  # KiB on Linux


class PeakMemory:
    """Peak of memory_mb() while the with-block runs: kernel-tracked on
    macOS, sampled every 2 ms elsewhere."""

    def __enter__(self):
        self.before = memory_mb()
        if sys.platform == "darwin":
            _libproc.proc_reset_footprint_interval(os.getpid())
        else:
            self._peak, self._stop = self.before, threading.Event()

            def sample():
                while not self._stop.wait(0.002):
                    self._peak = max(self._peak, memory_mb())

            self._thread = threading.Thread(target=sample, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if sys.platform == "darwin":
            self.peak = _rusage_mb(_INTERVAL_MAX_FOOTPRINT)
        else:
            self._stop.set()
            self._thread.join()
            self.peak = max(self._peak, memory_mb())
        self.extra = self.peak - self.before
        return False


def accelerator_mb(device: str) -> float:
    """Memory held by the GPU driver for torch (NaN on CPU)."""
    import torch

    if device == "mps":
        return torch.mps.driver_allocated_memory() / MB
    if device == "cuda":
        return torch.cuda.max_memory_reserved() / MB
    return float("nan")


def torch_threads() -> int:
    import torch

    return torch.get_num_threads()


def free_accelerator(device: str) -> None:
    import gc

    import torch

    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def sync(device: str) -> None:
    import torch

    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def ms(seconds: float) -> float:
    return seconds * 1000.0


# ----------------------------------------------------------------------
# 1. Scaling (one fresh process per device and N)
# ----------------------------------------------------------------------

def scaling_worker(cfg: Dict) -> Dict:
    n, device, strategy = cfg["n"], cfg["device"], cfg["strategy"]
    jobs = load_jobs()[0][:n]
    resumes = [q["text"] for q in TEST_RESUMES]
    mem_start = memory_mb()

    t0 = time.perf_counter()
    import sentence_transformers  # noqa: F401  (library import, not model load)
    import torch  # noqa: F401
    import_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    encoder = SentenceTransformerEncoder(DEFAULT_MODEL, device=device)
    encoder.encode(["warm-up so kernel setup is not counted as indexing"])
    sync(device)
    load_s = time.perf_counter() - t0
    mem_model = memory_mb()

    matcher = BERTMatcher(encoder=encoder, strategy=strategy)
    with PeakMemory() as fit_mem:
        t0 = time.perf_counter()
        matcher.fit(jobs)
        sync(device)
        index_s = time.perf_counter() - t0

    matcher.query(resumes[0], k=10)  # warm-up
    total, encode, search = [], [], []
    for _ in range(QUERY_REPEATS):
        for text in resumes:
            t0 = time.perf_counter()
            matcher.query(text, k=10)
            total.append(ms(time.perf_counter() - t0))

            t0 = time.perf_counter()
            q = matcher.encode_query(text)
            encode.append(ms(time.perf_counter() - t0))

            t0 = time.perf_counter()
            matcher.search(q, k=10)
            search.append(ms(time.perf_counter() - t0))

    return {
        "N": n,
        "device": device,
        "torch_threads": torch_threads(),
        "strategy": strategy,
        "num_windows": matcher.num_chunks,
        "import_s": round(import_s, 3),
        "model_load_s": round(load_s, 3),
        "index_time_s": round(index_s, 4),
        "jobs_per_s": round(n / index_s, 1),
        "index_mb": round(matcher.index_memory_bytes() / MB, 3),
        "model_mb": round(matcher.model_memory_bytes() / MB, 1),
        "mem_metric": "phys_footprint" if sys.platform == "darwin" else "rss",
        "mem_start_mb": round(mem_start, 1),
        "mem_after_model_mb": round(mem_model, 1),
        "fit_peak_mb": round(fit_mem.peak, 1),
        "fit_extra_mb": round(fit_mem.extra, 1),
        "process_peak_mb": round(lifetime_peak_mb(), 1),
        "accelerator_mb": round(accelerator_mb(device), 1),
        "mean_query_ms": round(float(np.mean(total)), 4),
        "p95_query_ms": round(float(np.percentile(total, 95)), 4),
        "mean_encode_ms": round(float(np.mean(encode)), 4),
        "mean_search_ms": round(float(np.mean(search)), 4),
    }


def run_scaling(devices: List[str], sizes, strategy: str) -> pd.DataFrame:
    print("\n=== 1. BERT SCALING (Offline Indexing vs Online Query) ===")
    header = (
        f"{'Device':>6} | {'N':>6} | {'Windows':>7} | {'Index (s)':>9} | "
        f"{'Index MB':>8} | {'Fit +MB':>7} | {'Peak MB':>8} | {'Mean Q (ms)':>11} | "
        f"{'Encode':>7} | {'Search':>7}"
    )
    print(header)
    print("-" * len(header))
    rows = []
    for device in devices:
        for n in sizes:
            cfg = json.dumps({"n": n, "device": device, "strategy": strategy})
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", cfg],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                print(proc.stderr[-2000:])
                raise RuntimeError(f"scaling worker failed for {cfg}")
            r = json.loads(proc.stdout.strip().splitlines()[-1])
            rows.append(r)
            print(
                f"{device:>6} | {n:>6} | {r['num_windows']:>7} | "
                f"{r['index_time_s']:>9.3f} | {r['index_mb']:>8.3f} | "
                f"{r['fit_extra_mb']:>7.1f} | {r['process_peak_mb']:>8.1f} | "
                f"{r['mean_query_ms']:>11.3f} | "
                f"{r['mean_encode_ms']:>7.3f} | {r['mean_search_ms']:>7.3f}"
            )
    df = pd.DataFrame(rows)
    print("(Fit +MB: memory added while indexing; Peak MB: whole process incl. "
          "Python, torch and the model)")

    # Empirical growth rate: slope of log(time) vs log(N) (theory: index ~1,
    # encode ~0, search ~1 once N is large enough to dominate overheads).
    if len(sizes) > 1:
        cols = ("index_time_s", "mean_encode_ms", "mean_search_ms", "index_mb")
        print("\nLog-log slope vs N (1 = linear, 0 = constant):")
        for device, part in df.groupby("device"):
            part = part.sort_values("N")
            for label, sub in [("all N", part), ("two largest N", part.tail(2))]:
                logn = np.log10(sub["N"].to_numpy(dtype=float))
                slope = {
                    col: np.polyfit(logn, np.log10(sub[col].to_numpy(dtype=float)), 1)[0]
                    for col in cols
                }
                print(f"  {device:>4} ({label}): "
                      + ", ".join(f"{k}={v:.2f}" for k, v in slope.items()))
    return df


# ----------------------------------------------------------------------
# 2. Ranking quality + ablations
# ----------------------------------------------------------------------

def evaluate(matcher, ground_truth, per_query: List[Dict]):
    """Mean P@k / NDCG@k over the shared test resumes; appends one row per
    resume to `per_query`."""
    matcher.query(TEST_RESUMES[0]["text"], k=10)  # warm-up
    metrics = {"P@5": [], "P@10": [], "NDCG@5": [], "NDCG@10": []}
    latencies = []
    for q, (rel_ids, rel_map) in zip(TEST_RESUMES, ground_truth):
        t0 = time.perf_counter()
        ranked = [jid for jid, _ in matcher.query(q["text"], k=10)]
        latencies.append(ms(time.perf_counter() - t0))
        row = {
            "P@5": precision_at_k(ranked, rel_ids, 5),
            "P@10": precision_at_k(ranked, rel_ids, 10),
            "NDCG@5": ndcg_at_k(ranked, rel_map, 5),
            "NDCG@10": ndcg_at_k(ranked, rel_map, 10),
        }
        for key, value in row.items():
            metrics[key].append(value)
        per_query.append({"skill_label": q["skill_label"],
                          **{k: round(v, 4) for k, v in row.items()}})
    summary = {k: round(float(np.mean(v)), 4) for k, v in metrics.items()}
    summary["mean_query_ms"] = round(float(np.mean(latencies)), 3)
    return summary


def run_quality(jobs, titles, skills, device: str, configs) -> tuple:
    print(f"\n=== 2. BERT RANKING QUALITY & ABLATIONS (N={len(jobs):,}, device={device}) ===")
    ground_truth = [
        build_relevance(titles, skills, q["skill_label"], q["title_keywords"])
        for q in TEST_RESUMES
    ]
    header = (
        f"{'Group':<13} | {'Config':<42} | {'Len':>3} | {'P@10':>6} | {'NDCG@10':>7} | "
        f"{'Windows':>7} | {'Index (s)':>9} | {'Index MB':>8} | {'Mean Q (ms)':>11}"
    )
    print(header)
    print("-" * len(header))

    rows, per_query_rows = [], []
    encoders: Dict[tuple, SentenceTransformerEncoder] = {}
    last_use = {(model, length): i for i, (_, _, model, length, _) in enumerate(configs)}
    done: Dict[str, tuple] = {}  # matcher config -> (summary row, per-query rows)

    def emit(row, per_query):
        rows.append(row)
        per_query_rows.extend(
            {"group": row["group"], "config": row["config"], **p} for p in per_query
        )
        print(
            f"{row['group']:<13} | {row['config']:<42} | {row['max_seq_length']:>3} | "
            f"{row['P@10']:>6.4f} | {row['NDCG@10']:>7.4f} | {row['num_windows']:>7} | "
            f"{row['index_time_s']:>9.2f} | {row['index_mb']:>8.3f} | "
            f"{row['mean_query_ms']:>11.3f}"
        )

    # Reference rows: the two other methods on exactly the same queries.
    from jaccard_matcher import JaccardMatcher
    from tfidf_matcher import SparseTFIDFMatcher

    for label, factory in [
        ("Jaccard (default preprocessing)", lambda: JaccardMatcher()),
        ("TF-IDF (sublinear TF)", lambda: SparseTFIDFMatcher(sublinear_tf=True)),
    ]:
        matcher = factory()
        t0 = time.perf_counter()
        matcher.fit(jobs)
        index_s = time.perf_counter() - t0
        per_query: List[Dict] = []
        summary = evaluate(matcher, ground_truth, per_query)
        emit({"group": "reference", "config": label, "device": "cpu", "model": "-",
              "strategy": "-", "max_seq_length": 0, "preprocessing": "default",
              **summary, "num_windows": 0, "index_time_s": round(index_s, 3),
              "index_mb": round(matcher.index_memory_bytes() / MB, 3)}, per_query)

    for i, (group, label, model, length, options) in enumerate(configs):
        enc_key = (model, length)
        if enc_key not in encoders:
            encoders[enc_key] = SentenceTransformerEncoder(
                model, device=device, max_seq_length=length)
            encoders[enc_key].encode(["warm-up"])
        matcher = BERTMatcher(encoder=encoders[enc_key], **options)
        # Key on the resolved settings, so e.g. {"preprocessing": "none"} and
        # the default are recognised as the same index and measured once.
        key = json.dumps([matcher._index_config(), matcher.query_prompt], sort_keys=True)
        if key not in done:
            t0 = time.perf_counter()
            matcher.fit(jobs)
            sync(device)
            index_s = time.perf_counter() - t0
            per_query = []
            summary = evaluate(matcher, ground_truth, per_query)
            done[key] = ({
                "device": device,
                "model": model.split("/")[-1],
                "strategy": matcher.strategy,
                "max_seq_length": matcher.encoder.max_seq_length,
                "preprocessing": matcher.preprocessing,
                **summary,
                "num_windows": matcher.num_chunks,
                "index_time_s": round(index_s, 3),
                "index_mb": round(matcher.index_memory_bytes() / MB, 3),
            }, per_query)
        del matcher
        if last_use[enc_key] == i:  # free each model once no later row needs it
            del encoders[enc_key]
            free_accelerator(device)
        summary_row, per_query = done[key]
        emit({"group": group, "config": label, **summary_row}, per_query)

    return pd.DataFrame(rows), pd.DataFrame(per_query_rows)


# ----------------------------------------------------------------------
# 3. Precomputation speedup + index persistence
# ----------------------------------------------------------------------

def run_speedup(jobs_1k: List[str], device: str, strategy: str) -> Dict:
    print(f"\n--- {device} ---")
    resumes = [q["text"] for q in TEST_RESUMES]
    encoder = SentenceTransformerEncoder(DEFAULT_MODEL, device=device)
    encoder.encode(["warm-up"])

    # Naive: no offline phase, every query re-encodes all jobs. The model is
    # loaded once (startup cost) in both cases so only the index is compared.
    t0 = time.perf_counter()
    for text in resumes:
        BERTMatcher(encoder=encoder, strategy=strategy).fit(jobs_1k).query(text, k=10)
    sync(device)
    naive_ms = ms(time.perf_counter() - t0) / len(resumes)

    matcher = BERTMatcher(encoder=encoder, strategy=strategy).fit(jobs_1k)
    matcher.query(resumes[0], k=10)
    t0 = time.perf_counter()
    for _ in range(QUERY_REPEATS):
        for text in resumes:
            matcher.query(text, k=10)
    precomp_ms = ms(time.perf_counter() - t0) / (len(resumes) * QUERY_REPEATS)

    path = CACHE_DIR / f"bert_index_{len(jobs_1k)}_{strategy}_{device}.npz"
    t0 = time.perf_counter()
    matcher.save_index(path)
    save_ms = ms(time.perf_counter() - t0)
    t0 = time.perf_counter()
    loaded = BERTMatcher(encoder=encoder, strategy=strategy).load_index(path)
    load_ms = ms(time.perf_counter() - t0)
    assert np.array_equal(loaded.score_all(resumes[0]), matcher.score_all(resumes[0]))

    speedup = naive_ms / precomp_ms
    print(f"Naive (re-encode all jobs per query): {naive_ms:.1f} ms/query")
    print(f"Precomputed online query:             {precomp_ms:.3f} ms/query")
    print(f"Online query speedup:                 {speedup:.1f}x faster")
    print(f"Index save / load from disk:          {save_ms:.2f} ms / {load_ms:.2f} ms "
          f"({path.stat().st_size / MB:.2f} MB)")
    row = {
        "N": len(jobs_1k),
        "device": device,
        "torch_threads": torch_threads(),
        "strategy": strategy,
        "num_windows": matcher.num_chunks,
        "naive_reencode_ms_per_query": round(naive_ms, 2),
        "precomputed_online_ms_per_query": round(precomp_ms, 4),
        "speedup_factor": round(speedup, 1),
        "index_save_ms": round(save_ms, 2),
        "index_load_ms": round(load_ms, 2),
        "index_file_mb": round(path.stat().st_size / MB, 3),
    }
    del encoder, matcher, loaded
    free_accelerator(device)
    return row


# ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=["scaling", "quality", "speedup"])
    parser.add_argument("--devices", nargs="+",
                        help="devices for scaling/speedup (default: cpu + accelerator)")
    parser.add_argument("--device", help="device for the quality run (default: auto)")
    parser.add_argument("--strategy", default="maxp", choices=STRATEGIES,
                        help="strategy for scaling/speedup")
    parser.add_argument("--quick", action="store_true",
                        help="smoke run: N <= 1,000 and only the strategy ablation")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        print(json.dumps(scaling_worker(json.loads(args.worker))))
        return

    experiments = args.only or ["scaling", "quality", "speedup"]
    device = pick_device(args.device)
    devices = args.devices or sorted({"cpu", pick_device()}, key=lambda d: d != "cpu")
    sizes = SIZES[:2] if args.quick else SIZES
    suffix = "_quick" if args.quick else ""

    jobs, titles, skills = load_jobs()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if "scaling" in experiments:
        scaling = run_scaling(devices, sizes, args.strategy)
        scaling.to_csv(RESULTS_DIR / f"bert_scaling_results{suffix}.csv", index=False)

    if "quality" in experiments:
        n = 1_000 if args.quick else len(jobs)
        configs = [c for c in QUALITY_CONFIGS if c[0] == "strategy"] if args.quick \
            else QUALITY_CONFIGS
        quality, per_query = run_quality(jobs[:n], titles[:n], skills[:n], device, configs)
        quality.to_csv(RESULTS_DIR / f"bert_ablation_results{suffix}.csv", index=False)
        per_query.to_csv(RESULTS_DIR / f"bert_per_query_results{suffix}.csv", index=False)

    if "speedup" in experiments:
        print(f"\n=== 3. OFFLINE PRECOMPUTATION SPEEDUP (N=1,000, strategy={args.strategy}) ===")
        speedup = pd.DataFrame([run_speedup(jobs[:1_000], d, args.strategy) for d in devices])
        speedup.to_csv(RESULTS_DIR / f"bert_precomputation_speedup{suffix}.csv", index=False)

    print(f"\nSaved CSVs to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
