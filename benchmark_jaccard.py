
import pandas as pd
import time
import statistics

from jaccard_matcher import JaccardMatcher


# Load the cleaned dataset
df = pd.read_csv("data/jobs_10k.csv")

# Use the same text column as the TF-IDF implementation
df["text"] = df["text"].fillna("")

# Shuffle once so the 100, 1,000, and 10,000 datasets
# are nested and reproducible.
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Example resume used for every benchmark
resume = """
Computer Science student with experience in Python,
Java, SQL, machine learning, data analysis,
software development, and cloud computing.
"""

dataset_sizes = [100, 1000, 10000]

benchmark_results = []

for size in dataset_sizes:

    if size > len(df):
        print(f"Skipping {size}: only {len(df)} jobs available.")
        continue

    # Select the first N jobs
    subset = df.head(size)
    job_descriptions = subset["text"].tolist()

    # Create matcher
    matcher = JaccardMatcher()

    # Measure indexing time
    start = time.perf_counter()
    matcher.fit(job_descriptions)
    indexing_time = time.perf_counter() - start

    # Measure query latency over multiple runs
    query_times = []

    for _ in range(30):
        start = time.perf_counter()
        matcher.query(resume, k=10)
        query_times.append(time.perf_counter() - start)

    average_query_time = statistics.mean(query_times)
    median_query_time = statistics.median(query_times)

    # Measure estimated index memory
    memory_bytes = matcher.index_memory_bytes()

    benchmark_results.append({
        "Dataset Size": size,
        "Indexing Time (seconds)": indexing_time,
        "Average Query Latency (seconds)": average_query_time,
        "Median Query Latency (seconds)": median_query_time,
        "Index Memory (bytes)": memory_bytes
    })

    print(f"\nDataset Size: {size}")
    print(f"Indexing Time: {indexing_time:.6f} seconds")
    print(f"Average Query Latency: {average_query_time:.6f} seconds")
    print(f"Median Query Latency: {median_query_time:.6f} seconds")
    print(f"Index Memory: {memory_bytes:,} bytes")

    # Display top 10 matches for the largest dataset
    if size == 10000:
        results = matcher.query(resume, k=10)

        print("\nTop 10 Jaccard Matches:")

        for index, score in results:
            job = subset.iloc[index]

            print(
                f"Job ID: {job['job_id']} | "
                f"Title: {job['title']} | "
                f"Score: {score:.4f}"
            )

# Save results
results_df = pd.DataFrame(benchmark_results)
results_df.to_csv("data/jaccard_benchmark_results.csv", index=False)

print("\nBenchmark results saved to data/jaccard_benchmark_results.csv")
