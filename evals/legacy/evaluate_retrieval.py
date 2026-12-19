from src.data_loader import load_and_preprocess_data
from src.vector_db import RestaurantVectorDB
from src.rag_pipeline import RAGSystem
from src.config import CSV_PATH, EMBEDDING_MODEL, SYSTEM_PROMPT


# ==========================================
# 1. LOAD DATA AND BUILD INDEXES
# ==========================================

df = load_and_preprocess_data(CSV_PATH)

db = RestaurantVectorDB(EMBEDDING_MODEL)
db.build_from_dataframe(df)

rag = RAGSystem(db, SYSTEM_PROMPT)


# ==========================================
# 2. EVALUATION DATASET
# ==========================================

evaluation_data = [
    {
        "query": "Which restaurants serve biryani?",
        "expected": [
            "Amritsari Haveli",
            "Aviary Cocktail Nest",
            "Romeo Lane",
            "Biryani By Kilo",
            "Tamarind By Pristine",
            "Punjab Grill"
        ]
    },
    {
        "query": "Find restaurants serving Italian cuisine",
        "expected": [
            "Sidewalk Bakehouse & Cafe",
            "Aviary Cocktail Nest",
            "Romeo Lane"
        ]
    },
    {
        "query": "Find restaurants serving Mughlai cuisine",
        "expected": [
            "Amritsari Haveli",
            "Tamarind By Pristine",
            "Punjab Grill"
        ]
    },
    {
        "query": "Find restaurants serving Chinese cuisine",
        "expected": [
            "Amritsari Haveli",
            "Molecule Air Bar and Kitchen",
            "Romeo Lane",
            "Bella",
            "Waterside - The Landmark Hotel",
            "Tamarind By Pristine"
        ]
    }
]


# ==========================================
# 3. EVALUATION METRICS
# ==========================================

def calculate_metrics(results, expected, k=5):

    expected = set(name.lower() for name in expected)

    retrieved = [
        result["names"]
        for result in results[:k]
    ]

    relevant = [
        name for name in retrieved
        if name.lower() in expected
    ]

    precision = len(relevant) / k
    recall = len(relevant) / len(expected)

    reciprocal_rank = 0

    for rank, name in enumerate(retrieved, start=1):
        if name.lower() in expected:
            reciprocal_rank = 1 / rank
            break

    hit = 1 if relevant else 0

    return precision, recall, reciprocal_rank, hit


# ==========================================
# 4. RUN EVALUATION
# ==========================================

methods = [
    "HNSW",
    "BM25",
    "RRF",
    "CrossEncoder"
]

total_metrics = {
    method: [0, 0, 0, 0]
    for method in methods
}

for test in evaluation_data:

    query = test["query"]
    expected = test["expected"]

    print("\n" + "=" * 65)
    print("QUERY:", query)
    print("EXPECTED RELEVANT:", len(expected))

    # HNSW
    hnsw_results = db.search_hnsw(query, top_k=10)

    # BM25
    bm25_results = db.search_bm25(query, top_k=10)

    # RRF
    rrf_results = db.reciprocal_rank_fusion(
        [hnsw_results, bm25_results],
        top_k=10
    )

    # CrossEncoder
    reranked_results = rag.rerank_results(
        query,
        rrf_results,
        top_k=5
    )

    result_sets = {
        "HNSW": hnsw_results,
        "BM25": bm25_results,
        "RRF": rrf_results,
        "CrossEncoder": reranked_results
    }

    for method, results in result_sets.items():

        metrics = calculate_metrics(
            results,
            expected,
            k=5
        )

        for i, value in enumerate(metrics):
            total_metrics[method][i] += value

        print(f"\n{method} TOP RESULTS:")

        for rank, result in enumerate(results[:5], start=1):
            print(f"{rank}. {result['names']}")

        print(
            f"Precision@5: {metrics[0]:.2f} | "
            f"Recall@5: {metrics[1]:.2f} | "
            f"MRR@5: {metrics[2]:.2f} | "
            f"Hit@5: {metrics[3]}"
        )


# ==========================================
# 5. FINAL AVERAGE METRICS
# ==========================================

print("\n" + "=" * 65)
print("FINAL EVALUATION SUMMARY")
print("=" * 65)

number_of_queries = len(evaluation_data)

print(
    f"{'Method':<15}"
    f"{'Precision@5':<15}"
    f"{'Recall@5':<15}"
    f"{'MRR@5':<15}"
    f"{'Hit Rate@5':<15}"
)

for method in methods:

    values = total_metrics[method]

    averages = [
        value / number_of_queries
        for value in values
    ]

    print(
        f"{method:<15}"
        f"{averages[0]:<15.2f}"
        f"{averages[1]:<15.2f}"
        f"{averages[2]:<15.2f}"
        f"{averages[3]:<15.2f}"
    )

print("\nEVALUATION COMPLETED.")
