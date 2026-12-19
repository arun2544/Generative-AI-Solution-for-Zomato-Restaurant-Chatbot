import json
import time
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
REPORT_PATH = BASE_DIR / "reports" / "retrieval_evaluation.json"

TOP_K = 5
CANDIDATE_K = 10

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# =========================================================
# LOAD DATASET
# =========================================================

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

retrieval_cases = [
    case for case in dataset
    if case["category"] in ("cuisine", "location")
]

excluded_cases = [
    case for case in dataset
    if case["category"] not in ("cuisine", "location")
]

print("=" * 65)
print("RETRIEVAL EVALUATION")
print("=" * 65)

print("Total dataset cases:", len(dataset))
print("Retrieval cases:", len(retrieval_cases))
print("Excluded structured cases:", len(excluded_cases))
print("Top K:", TOP_K)


# =========================================================
# BUILD VECTOR DATABASE
# =========================================================

print("\nLoading restaurant dataset...")

df = load_and_preprocess_data(CSV_PATH)

db = RestaurantVectorDB(EMBEDDING_MODEL)
db.build_from_dataframe(df)

print("Indexed restaurants:", len(db.metadata))


# =========================================================
# INITIALIZE CROSS-ENCODER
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


def calculate_metrics(results, expected, k=5):

    retrieved = get_names(results)[:k]

    expected_set = set(expected)
    retrieved_set = set(retrieved)

    relevant_count = len(retrieved_set & expected_set)

    precision = relevant_count / k if k else 0

    recall = (
        relevant_count / len(expected_set)
        if expected_set else 0
    )

    reciprocal_rank = 0

    for rank, name in enumerate(retrieved, start=1):
        if name in expected_set:
            reciprocal_rank = 1 / rank
            break

    hit = 1 if relevant_count > 0 else 0

    # Binary relevance NDCG
    dcg = sum(
        1 / __import__("math").log2(rank + 1)
        for rank, name in enumerate(retrieved, start=1)
        if name in expected_set
    )

    ideal_relevant = min(k, len(expected_set))

    idcg = sum(
        1 / __import__("math").log2(rank + 1)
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
# EVALUATION METHODS
# =========================================================

method_names = [
    "FAISS Exact",
    "FAISS HNSW",
    "BM25",
    "RRF Hybrid",
    "CrossEncoder"
]

all_metrics = defaultdict(list)
category_metrics = defaultdict(lambda: defaultdict(list))

query_reports = []

print("\nStarting evaluation...\n")


for index, case in enumerate(retrieval_cases, start=1):

    query = case["query"]
    expected = case["expected"]
    category = case["category"]

    print("-" * 65)
    print(f"Query {index}/{len(retrieval_cases)}: {query}")

    # -----------------------------------------------------
    # 1. FAISS EXACT
    # -----------------------------------------------------

    start = time.perf_counter()

    exact_results = db.search_exact(
        query,
        top_k=TOP_K
    )

    exact_time = time.perf_counter() - start

    # -----------------------------------------------------
    # 2. FAISS HNSW
    # -----------------------------------------------------

    start = time.perf_counter()

    hnsw_results = db.search_hnsw(
        query,
        top_k=TOP_K
    )

    hnsw_time = time.perf_counter() - start

    # -----------------------------------------------------
    # 3. BM25
    # -----------------------------------------------------

    start = time.perf_counter()

    bm25_results = db.search_bm25(
        query,
        top_k=TOP_K
    )

    bm25_time = time.perf_counter() - start

    # -----------------------------------------------------
    # 4. RRF HYBRID
    # -----------------------------------------------------

    start = time.perf_counter()

    vector_candidates = db.search_hnsw(
        query,
        top_k=CANDIDATE_K
    )

    bm25_candidates = db.search_bm25(
        query,
        top_k=CANDIDATE_K
    )

    rrf_results = db.reciprocal_rank_fusion(
        [vector_candidates, bm25_candidates],
        top_k=TOP_K
    )

    rrf_time = time.perf_counter() - start

    # -----------------------------------------------------
    # 5. CROSS-ENCODER
    # -----------------------------------------------------

    start = time.perf_counter()

    rerank_candidates = db.reciprocal_rank_fusion(
        [vector_candidates, bm25_candidates],
        top_k=CANDIDATE_K
    )

    crossencoder_results = rerank_with_cross_encoder(
        query,
        rerank_candidates
    )

    crossencoder_time = time.perf_counter() - start

    # -----------------------------------------------------
    # COLLECT RESULTS
    # -----------------------------------------------------

    results_by_method = {
        "FAISS Exact": (exact_results, exact_time),
        "FAISS HNSW": (hnsw_results, hnsw_time),
        "BM25": (bm25_results, bm25_time),
        "RRF Hybrid": (rrf_results, rrf_time),
        "CrossEncoder": (
            crossencoder_results,
            crossencoder_time
        )
    }

    query_report = {
        "query": query,
        "category": category,
        "expected": expected,
        "methods": {}
    }

    for method, (results, latency) in results_by_method.items():

        metrics = calculate_metrics(
            results,
            expected,
            TOP_K
        )

        for metric_name, value in metrics.items():
            all_metrics[method].append(value)
            category_metrics[category][method].append(value)

        query_report["methods"][method] = {
            "retrieved": get_names(results),
            "metrics": metrics,
            "latency_seconds": latency
        }

        print(
            f"{method:16} "
            f"Precision={metrics['precision_at_5']:.2f} "
            f"Recall={metrics['recall_at_5']:.2f} "
            f"MRR={metrics['mrr_at_5']:.2f} "
            f"NDCG={metrics['ndcg_at_5']:.2f}"
        )

    query_reports.append(query_report)


# =========================================================
# AGGREGATE RESULTS
# =========================================================

summary = {}

print("\n")
print("=" * 90)
print("OVERALL RESULTS")
print("=" * 90)

metric_names = [
    "precision_at_5",
    "recall_at_5",
    "mrr_at_5",
    "hit_at_5",
    "ndcg_at_5"
]

for method in method_names:

    summary[method] = {}

    print(f"\n{method}")

    for metric_name in metric_names:

        values = all_metrics[method]
        metric_index = metric_names.index(metric_name)

        average = sum(
            # Values are stored in the same metric order.
            query["methods"][method]["metrics"][metric_name]
            for query in query_reports
        ) / len(query_reports)

        summary[method][metric_name] = average

        print(f"  {metric_name}: {average:.4f}")


# =========================================================
# CATEGORY-WISE RESULTS
# =========================================================

category_summary = {}

for category, methods in category_metrics.items():

    category_summary[category] = {}

    category_query_count = sum(
        1 for query in query_reports
        if query["category"] == category
    )

    for method, values in methods.items():

        category_summary[category][method] = {
            metric: sum(
                query["methods"][method]["metrics"][metric]
                for query in query_reports
                if query["category"] == category
            ) / category_query_count
            for metric in metric_names
        }


# =========================================================
# SAVE REPORT
# =========================================================

report = {
    "dataset": str(DATASET_PATH),
    "total_dataset_cases": len(dataset),
    "evaluated_cases": len(retrieval_cases),
    "excluded_structured_cases": [
        {
            "query": case["query"],
            "category": case["category"]
        }
        for case in excluded_cases
    ],
    "top_k": TOP_K,
    "candidate_k": CANDIDATE_K,
    "methods": method_names,
    "overall_metrics": summary,
    "category_metrics": category_summary,
    "query_results": query_reports
}

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4, ensure_ascii=False)

print("\n" + "=" * 65)
print("EVALUATION COMPLETE")
print("=" * 65)

print("Evaluated queries:", len(retrieval_cases))
print("Methods compared:", len(method_names))
print("Report saved:", REPORT_PATH)
