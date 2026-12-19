import json
import time
import math
from pathlib import Path
from collections import defaultdict

from sentence_transformers import CrossEncoder

from src.data_loader import load_and_preprocess_data
from src.vector_db import RestaurantVectorDB
from src.config import CSV_PATH, EMBEDDING_MODEL


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "evals" / "datasets" / "retrieval_dataset.json"
REPORT_PATH = BASE_DIR / "reports" / "reranking_evaluation.json"

TOP_K = 5
CANDIDATE_K = 10

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# =========================================================
# LOAD DATASET
# =========================================================

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

cases = [
    case for case in dataset
    if case["category"] in ("cuisine", "location")
]

print("=" * 65)
print("DEDICATED RERANKING EVALUATION")
print("=" * 65)

print("Total retrieval queries:", len(cases))
print("Top K:", TOP_K)
print("RRF candidate K:", CANDIDATE_K)


# =========================================================
# BUILD VECTOR DATABASE
# =========================================================

print("\nLoading restaurant dataset...")

df = load_and_preprocess_data(CSV_PATH)

db = RestaurantVectorDB(EMBEDDING_MODEL)
db.build_from_dataframe(df)

print("Indexed restaurants:", len(db.metadata))


# =========================================================
# LOAD CROSS-ENCODER
# =========================================================

print("\nLoading CrossEncoder...")

reranker = CrossEncoder(RERANKER_MODEL)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_names(results):

    return [
        str(result.get("names", "")).strip()
        for result in results
        if result.get("names")
    ]


def calculate_metrics(results, expected):

    retrieved = get_names(results)[:TOP_K]

    expected_set = set(expected)
    retrieved_set = set(retrieved)

    relevant_count = len(retrieved_set & expected_set)

    precision = relevant_count / TOP_K if TOP_K else 0

    recall = (
        relevant_count / len(expected_set)
        if expected_set else 0
    )

    reciprocal_rank = 0

    for rank, name in enumerate(retrieved, start=1):
        if name in expected_set:
            reciprocal_rank = 1 / rank
            break

    hit = 1 if relevant_count else 0

    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, name in enumerate(retrieved, start=1)
        if name in expected_set
    )

    ideal_relevant = min(TOP_K, len(expected_set))

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    ndcg = dcg / idcg if idcg else 0

    return {
        "precision_at_5": precision,
        "recall_at_5": recall,
        "mrr_at_5": reciprocal_rank,
        "hit_at_5": hit,
        "ndcg_at_5": ndcg
    }


def rerank_with_cross_encoder(query, candidates):

    if not candidates:
        return []

    pairs = []

    for result in candidates:

        document = (
            f"Restaurant: {result.get('names', '')}. "
            f"Cuisine: {result.get('cuisine', '')}. "
            f"Location: {result.get('location', '')}. "
            f"Rating: {result.get('rating_value', '')}. "
            f"Price: {result.get('price_value', '')}."
        )

        pairs.append((query, document))

    scores = reranker.predict(pairs)

    reranked = []

    for result, score in zip(candidates, scores):

        updated = dict(result)
        updated["_rerank_score"] = float(score)

        reranked.append(updated)

    reranked.sort(
        key=lambda item: item["_rerank_score"],
        reverse=True
    )

    return reranked[:TOP_K]


# =========================================================
# EVALUATION
# =========================================================

method_names = [
    "RRF Before Reranking",
    "CrossEncoder After Reranking"
]

all_metrics = defaultdict(lambda: defaultdict(list))
query_reports = []

print("\nStarting reranking evaluation...\n")


for index, case in enumerate(cases, start=1):

    query = case["query"]
    expected = case["expected"]
    category = case["category"]

    print("-" * 65)
    print(f"Query {index}/{len(cases)}: {query}")

    # Retrieve candidates once so both methods use identical input.
    vector_candidates = db.search_hnsw(
        query,
        top_k=CANDIDATE_K
    )

    bm25_candidates = db.search_bm25(
        query,
        top_k=CANDIDATE_K
    )

    candidates = db.reciprocal_rank_fusion(
        [vector_candidates, bm25_candidates],
        top_k=CANDIDATE_K
    )

    # BEFORE: Original RRF ordering.
    before_results = candidates[:TOP_K]

    # AFTER: CrossEncoder reranking.
    start = time.perf_counter()

    after_results = rerank_with_cross_encoder(
        query,
        candidates
    )

    reranking_latency = time.perf_counter() - start

    results_by_method = {
        "RRF Before Reranking": before_results,
        "CrossEncoder After Reranking": after_results
    }

    query_report = {
        "query": query,
        "category": category,
        "expected": expected,
        "candidate_count": len(candidates),
        "methods": {},
        "reranking_latency_seconds": reranking_latency
    }

    for method, results in results_by_method.items():

        metrics = calculate_metrics(results, expected)

        for metric, value in metrics.items():
            all_metrics[method][metric].append(value)

        query_report["methods"][method] = {
            "retrieved": get_names(results),
            "metrics": metrics
        }

        print(
            f"{method:32} "
            f"MRR={metrics['mrr_at_5']:.2f} "
            f"NDCG={metrics['ndcg_at_5']:.2f} "
            f"Recall={metrics['recall_at_5']:.2f}"
        )

    before_names = get_names(before_results)
    after_names = get_names(after_results)

    query_report["ranking_changed"] = (
        before_names != after_names
    )

    print(
        "Ranking changed:",
        query_report["ranking_changed"],
        "| Reranking latency:",
        f"{reranking_latency * 1000:.2f} ms"
    )

    query_reports.append(query_report)


# =========================================================
# AGGREGATE METRICS
# =========================================================

metric_names = [
    "precision_at_5",
    "recall_at_5",
    "mrr_at_5",
    "hit_at_5",
    "ndcg_at_5"
]

summary = {}

print("\n")
print("=" * 75)
print("OVERALL RERANKING RESULTS")
print("=" * 75)

for method in method_names:

    summary[method] = {}

    print("\n" + method)

    for metric in metric_names:

        values = all_metrics[method][metric]
        average = sum(values) / len(values) if values else 0

        summary[method][metric] = average

        print(f"  {metric}: {average:.4f}")


# =========================================================
# CATEGORY-WISE METRICS
# =========================================================

category_summary = {}

for category in ("cuisine", "location"):

    category_summary[category] = {}

    category_queries = [
        report for report in query_reports
        if report["category"] == category
    ]

    for method in method_names:

        category_summary[category][method] = {}

        for metric in metric_names:

            values = [
                report["methods"][method]["metrics"][metric]
                for report in category_queries
            ]

            category_summary[category][method][metric] = (
                sum(values) / len(values) if values else 0
            )


# =========================================================
# LATENCY AND RANKING CHANGES
# =========================================================

latencies = [
    report["reranking_latency_seconds"]
    for report in query_reports
]

ranking_changes = sum(
    report["ranking_changed"]
    for report in query_reports
)

latency_summary = {
    "average_seconds": (
        sum(latencies) / len(latencies) if latencies else 0
    ),
    "average_milliseconds": (
        sum(latencies) / len(latencies) * 1000 if latencies else 0
    ),
    "total_seconds": sum(latencies)
}


# =========================================================
# SAVE REPORT
# =========================================================

report = {
    "dataset": str(DATASET_PATH),
    "evaluated_cases": len(cases),
    "top_k": TOP_K,
    "candidate_k": CANDIDATE_K,
    "reranker_model": RERANKER_MODEL,
    "methods": method_names,
    "overall_metrics": summary,
    "category_metrics": category_summary,
    "latency": latency_summary,
    "ranking_changed_queries": ranking_changes,
    "query_results": query_reports
}

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4, ensure_ascii=False)

print("\n" + "=" * 65)
print("RERANKING EVALUATION COMPLETE")
print("=" * 65)

print("Evaluated queries:", len(cases))
print("Ranking changed:", ranking_changes, "/", len(cases))
print(
    "Average reranking latency:",
    f"{latency_summary['average_milliseconds']:.2f} ms"
)
print("Report saved:", REPORT_PATH)
