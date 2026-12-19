
import time

from src.data_loader import load_and_preprocess_data
from src.vector_db import RestaurantVectorDB
from src.config import CSV_PATH, EMBEDDING_MODEL


# 1. Load dataset
df = load_and_preprocess_data(CSV_PATH)

# 2. Build vector database
db = RestaurantVectorDB(EMBEDDING_MODEL)
db.build_from_dataframe(df)


queries = [
    "North Indian restaurants",
    "affordable restaurants",
    "restaurants with Chinese cuisine",
    "highly rated restaurants",
    "restaurants with Italian cuisine",
]


exact_total = 0
hnsw_total = 0
recall_total = 0

print("\n========== RETRIEVAL BENCHMARK ==========")

for query in queries:

    # Exact search timing
    start = time.perf_counter()
    exact = db.search_exact(query, top_k=5)
    exact_time = (time.perf_counter() - start) * 1000

    # HNSW search timing
    start = time.perf_counter()
    hnsw = db.search_hnsw(query, top_k=5)
    hnsw_time = (time.perf_counter() - start) * 1000

    exact_names = {x["names"] for x in exact}
    hnsw_names = {x["names"] for x in hnsw}

    recall = (
        len(exact_names.intersection(hnsw_names))
        / len(exact_names)
        if exact_names else 0
    )

    exact_total += exact_time
    hnsw_total += hnsw_time
    recall_total += recall

    print("\nQuery:", query)

    print("Exact results:")
    for item in exact:
        print(f"  {item['names']} | {item['_score']:.4f}")

    print("HNSW results:")
    for item in hnsw:
        print(f"  {item['names']} | {item['_score']:.4f}")

    print(f"Exact latency: {exact_time:.3f} ms")
    print(f"HNSW latency: {hnsw_time:.3f} ms")
    print(f"Recall@5: {recall:.2f}")


count = len(queries)

print("\n========== SUMMARY ==========")
print(f"Average exact latency: {exact_total/count:.3f} ms")
print(f"Average HNSW latency: {hnsw_total/count:.3f} ms")
print(f"Average Recall@5: {recall_total/count:.2f}")
