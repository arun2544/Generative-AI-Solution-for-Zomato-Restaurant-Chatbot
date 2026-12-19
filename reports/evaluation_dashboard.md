# Kanpur Restaurant RAG Chatbot — Evaluation Dashboard

> Automatically generated from the retrieval and reranking JSON reports.

## 1. Evaluation overview

- Dataset: `retrieval_dataset.json`
- Restaurant records indexed: 10
- Total golden dataset cases: 20
- Retrieval queries evaluated: 14
- Structured cases excluded from retrieval evaluation: 6
- Retrieval top K: 5
- RRF candidate K: 10
- Reranking queries evaluated: 14
- Structured-search tests: 7
- Structured-search passed: 7
- Structured-search accuracy: 100.00%
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`

## 2. Overall retrieval performance

| Method | Precision@5 | Recall@5 | MRR@5 | Hit@5 | NDCG@5 |
|---|---:|---:|---:|---:|---:|
| FAISS Exact | 47.14% | 85.32% | 94.64% | 100.00% | 88.07% |
| FAISS HNSW | 47.14% | 85.32% | 94.64% | 100.00% | 88.07% |
| BM25 | 52.86% | 92.06% | 95.24% | 100.00% | 95.75% |
| RRF Hybrid | 52.86% | 92.06% | 96.43% | 100.00% | 96.06% |
| CrossEncoder | 54.29% | 93.25% | 100.00% | 100.00% | 100.00% |

![Overall retrieval comparison](graphs/retrieval_comparison.png)

## 3. Category-wise retrieval performance

### Cuisine queries

| Method | Precision@5 | Recall@5 | MRR@5 | Hit@5 | NDCG@5 |
|---|---:|---:|---:|---:|---:|
| FAISS Exact | 65.71% | 70.63% | 100.00% | 100.00% | 86.37% |
| FAISS HNSW | 65.71% | 70.63% | 100.00% | 100.00% | 86.37% |
| BM25 | 77.14% | 84.13% | 90.48% | 100.00% | 91.49% |
| RRF Hybrid | 77.14% | 84.13% | 92.86% | 100.00% | 92.12% |
| CrossEncoder | 80.00% | 86.51% | 100.00% | 100.00% | 100.00% |

### Location queries

| Method | Precision@5 | Recall@5 | MRR@5 | Hit@5 | NDCG@5 |
|---|---:|---:|---:|---:|---:|
| FAISS Exact | 28.57% | 100.00% | 89.29% | 100.00% | 89.77% |
| FAISS HNSW | 28.57% | 100.00% | 89.29% | 100.00% | 89.77% |
| BM25 | 28.57% | 100.00% | 100.00% | 100.00% | 100.00% |
| RRF Hybrid | 28.57% | 100.00% | 100.00% | 100.00% | 100.00% |
| CrossEncoder | 28.57% | 100.00% | 100.00% | 100.00% | 100.00% |

![Category performance](graphs/category_performance.png)

## 4. Reranking evaluation

| Method | Precision@5 | Recall@5 | MRR@5 | Hit@5 | NDCG@5 |
|---|---:|---:|---:|---:|---:|
| RRF Before Reranking | 52.86% | 92.06% | 96.43% | 100.00% | 96.06% |
| CrossEncoder After Reranking | 54.29% | 93.25% | 100.00% | 100.00% | 100.00% |

![Reranking comparison](graphs/reranking_comparison.png)

- Queries where ranking changed: 13 / 14
- Average reranking latency: 162.06 ms
- Total measured reranking time: 2.269 seconds

![Reranking latency](graphs/reranking_latency.png)

## 5. Retrieval latency

| Retrieval method | Average latency per query |
|---|---:|
| FAISS Exact | 23.154 ms |
| FAISS HNSW | 22.426 ms |
| BM25 | 0.339 ms |
| RRF Hybrid | 22.272 ms |
| CrossEncoder | 146.655 ms |

![Retrieval latency](graphs/retrieval_latency.png)

## 6. Query-level retrieval results

The following table shows the expected restaurant count and the top retrieved results for each method.

| Query | Category | Expected count | Method | Retrieved restaurants |
|---|---|---:|---|---|
| Which restaurants serve Biryani? | cuisine | 6 | FAISS Exact | Biryani By Kilo, Aviary Cocktail Nest, Punjab Grill, Amritsari Haveli, Romeo Lane |
| Which restaurants serve Biryani? | cuisine | 6 | FAISS HNSW | Biryani By Kilo, Aviary Cocktail Nest, Punjab Grill, Amritsari Haveli, Romeo Lane |
| Which restaurants serve Biryani? | cuisine | 6 | BM25 | Biryani By Kilo, Punjab Grill, Amritsari Haveli, Aviary Cocktail Nest, Romeo Lane |
| Which restaurants serve Biryani? | cuisine | 6 | RRF Hybrid | Biryani By Kilo, Punjab Grill, Aviary Cocktail Nest, Amritsari Haveli, Romeo Lane |
| Which restaurants serve Biryani? | cuisine | 6 | CrossEncoder | Biryani By Kilo, Punjab Grill, Amritsari Haveli, Aviary Cocktail Nest, Romeo Lane |
| Which restaurants serve Italian cuisine? | cuisine | 3 | FAISS Exact | Romeo Lane, Bella, Sidewalk Bakehouse & Cafe, Amritsari Haveli, Waterside - The Landmark Hotel |
| Which restaurants serve Italian cuisine? | cuisine | 3 | FAISS HNSW | Romeo Lane, Bella, Sidewalk Bakehouse & Cafe, Amritsari Haveli, Waterside - The Landmark Hotel |
| Which restaurants serve Italian cuisine? | cuisine | 3 | BM25 | Aviary Cocktail Nest, Romeo Lane, Sidewalk Bakehouse & Cafe, Bella, Punjab Grill |
| Which restaurants serve Italian cuisine? | cuisine | 3 | RRF Hybrid | Romeo Lane, Bella, Sidewalk Bakehouse & Cafe, Aviary Cocktail Nest, Amritsari Haveli |
| Which restaurants serve Italian cuisine? | cuisine | 3 | CrossEncoder | Romeo Lane, Sidewalk Bakehouse & Cafe, Aviary Cocktail Nest, Amritsari Haveli, Tamarind By Pristine |
| Find restaurants serving Mughlai food | cuisine | 3 | FAISS Exact | Amritsari Haveli, Punjab Grill, Bella, Romeo Lane, Waterside - The Landmark Hotel |
| Find restaurants serving Mughlai food | cuisine | 3 | FAISS HNSW | Amritsari Haveli, Punjab Grill, Bella, Romeo Lane, Waterside - The Landmark Hotel |
| Find restaurants serving Mughlai food | cuisine | 3 | BM25 | Bella, Waterside - The Landmark Hotel, Punjab Grill, Amritsari Haveli, Tamarind By Pristine |
| Find restaurants serving Mughlai food | cuisine | 3 | RRF Hybrid | Bella, Amritsari Haveli, Punjab Grill, Waterside - The Landmark Hotel, Tamarind By Pristine |
| Find restaurants serving Mughlai food | cuisine | 3 | CrossEncoder | Amritsari Haveli, Punjab Grill, Tamarind By Pristine, Romeo Lane, Aviary Cocktail Nest |
| Which restaurants serve Chinese cuisine? | cuisine | 6 | FAISS Exact | Bella, Waterside - The Landmark Hotel, Amritsari Haveli, Romeo Lane, Sidewalk Bakehouse & Cafe |
| Which restaurants serve Chinese cuisine? | cuisine | 6 | FAISS HNSW | Bella, Waterside - The Landmark Hotel, Amritsari Haveli, Romeo Lane, Sidewalk Bakehouse & Cafe |
| Which restaurants serve Chinese cuisine? | cuisine | 6 | BM25 | Bella, Amritsari Haveli, Molecule Air Bar and Kitchen, Romeo Lane, Waterside - The Landmark Hotel |
| Which restaurants serve Chinese cuisine? | cuisine | 6 | RRF Hybrid | Bella, Amritsari Haveli, Waterside - The Landmark Hotel, Romeo Lane, Molecule Air Bar and Kitchen |
| Which restaurants serve Chinese cuisine? | cuisine | 6 | CrossEncoder | Bella, Amritsari Haveli, Molecule Air Bar and Kitchen, Waterside - The Landmark Hotel, Romeo Lane |
| Find North Indian restaurants | cuisine | 9 | FAISS Exact | Punjab Grill, Bella, Waterside - The Landmark Hotel, Sidewalk Bakehouse & Cafe, Amritsari Haveli |
| Find North Indian restaurants | cuisine | 9 | FAISS HNSW | Punjab Grill, Bella, Waterside - The Landmark Hotel, Sidewalk Bakehouse & Cafe, Amritsari Haveli |
| Find North Indian restaurants | cuisine | 9 | BM25 | Bella, Punjab Grill, Molecule Air Bar and Kitchen, Amritsari Haveli, Aviary Cocktail Nest |
| Find North Indian restaurants | cuisine | 9 | RRF Hybrid | Punjab Grill, Bella, Amritsari Haveli, Molecule Air Bar and Kitchen, Waterside - The Landmark Hotel |
| Find North Indian restaurants | cuisine | 9 | CrossEncoder | Punjab Grill, Amritsari Haveli, Bella, Aviary Cocktail Nest, Tamarind By Pristine |
| Which restaurants offer Continental food? | cuisine | 6 | FAISS Exact | Sidewalk Bakehouse & Cafe, Waterside - The Landmark Hotel, Molecule Air Bar and Kitchen, Bella, Romeo Lane |
| Which restaurants offer Continental food? | cuisine | 6 | FAISS HNSW | Sidewalk Bakehouse & Cafe, Waterside - The Landmark Hotel, Molecule Air Bar and Kitchen, Bella, Romeo Lane |
| Which restaurants offer Continental food? | cuisine | 6 | BM25 | Waterside - The Landmark Hotel, Bella, Molecule Air Bar and Kitchen, Amritsari Haveli, Sidewalk Bakehouse & Cafe |
| Which restaurants offer Continental food? | cuisine | 6 | RRF Hybrid | Waterside - The Landmark Hotel, Sidewalk Bakehouse & Cafe, Bella, Molecule Air Bar and Kitchen, Romeo Lane |
| Which restaurants offer Continental food? | cuisine | 6 | CrossEncoder | Sidewalk Bakehouse & Cafe, Molecule Air Bar and Kitchen, Romeo Lane, Waterside - The Landmark Hotel, Amritsari Haveli |
| Find restaurants serving Kebab | cuisine | 2 | FAISS Exact | Punjab Grill, Biryani By Kilo, Waterside - The Landmark Hotel, Sidewalk Bakehouse & Cafe, Bella |
| Find restaurants serving Kebab | cuisine | 2 | FAISS HNSW | Punjab Grill, Biryani By Kilo, Waterside - The Landmark Hotel, Sidewalk Bakehouse & Cafe, Bella |
| Find restaurants serving Kebab | cuisine | 2 | BM25 | Punjab Grill, Biryani By Kilo |
| Find restaurants serving Kebab | cuisine | 2 | RRF Hybrid | Punjab Grill, Biryani By Kilo, Waterside - The Landmark Hotel, Sidewalk Bakehouse & Cafe, Bella |
| Find restaurants serving Kebab | cuisine | 2 | CrossEncoder | Punjab Grill, Biryani By Kilo, Romeo Lane, Tamarind By Pristine, Amritsari Haveli |
| Find restaurants in Mall Road | location | 3 | FAISS Exact | Waterside - The Landmark Hotel, Sidewalk Bakehouse & Cafe, Romeo Lane, Molecule Air Bar and Kitchen, Punjab Grill |
| Find restaurants in Mall Road | location | 3 | FAISS HNSW | Waterside - The Landmark Hotel, Sidewalk Bakehouse & Cafe, Romeo Lane, Molecule Air Bar and Kitchen, Punjab Grill |
| Find restaurants in Mall Road | location | 3 | BM25 | Punjab Grill, Molecule Air Bar and Kitchen, Waterside - The Landmark Hotel |
| Find restaurants in Mall Road | location | 3 | RRF Hybrid | Waterside - The Landmark Hotel, Punjab Grill, Molecule Air Bar and Kitchen, Sidewalk Bakehouse & Cafe, Romeo Lane |
| Find restaurants in Mall Road | location | 3 | CrossEncoder | Waterside - The Landmark Hotel, Punjab Grill, Molecule Air Bar and Kitchen, Sidewalk Bakehouse & Cafe, Romeo Lane |
| Which restaurants are in Tilak Nagar? | location | 2 | FAISS Exact | Bella, Romeo Lane, Sidewalk Bakehouse & Cafe, Amritsari Haveli, Waterside - The Landmark Hotel |
| Which restaurants are in Tilak Nagar? | location | 2 | FAISS HNSW | Bella, Romeo Lane, Sidewalk Bakehouse & Cafe, Amritsari Haveli, Waterside - The Landmark Hotel |
| Which restaurants are in Tilak Nagar? | location | 2 | BM25 | Bella, Romeo Lane, Amritsari Haveli, Aviary Cocktail Nest, Sidewalk Bakehouse & Cafe |
| Which restaurants are in Tilak Nagar? | location | 2 | RRF Hybrid | Bella, Romeo Lane, Amritsari Haveli, Sidewalk Bakehouse & Cafe, Aviary Cocktail Nest |
| Which restaurants are in Tilak Nagar? | location | 2 | CrossEncoder | Romeo Lane, Bella, Amritsari Haveli, Sidewalk Bakehouse & Cafe, Aviary Cocktail Nest |
| Find restaurants in Swaroop Nagar | location | 1 | FAISS Exact | Sidewalk Bakehouse & Cafe, Romeo Lane, Bella, Waterside - The Landmark Hotel, Amritsari Haveli |
| Find restaurants in Swaroop Nagar | location | 1 | FAISS HNSW | Sidewalk Bakehouse & Cafe, Romeo Lane, Bella, Waterside - The Landmark Hotel, Amritsari Haveli |
| Find restaurants in Swaroop Nagar | location | 1 | BM25 | Sidewalk Bakehouse & Cafe, Bella, Amritsari Haveli, Aviary Cocktail Nest, Romeo Lane |
| Find restaurants in Swaroop Nagar | location | 1 | RRF Hybrid | Sidewalk Bakehouse & Cafe, Bella, Romeo Lane, Amritsari Haveli, Aviary Cocktail Nest |
| Find restaurants in Swaroop Nagar | location | 1 | CrossEncoder | Sidewalk Bakehouse & Cafe, Romeo Lane, Aviary Cocktail Nest, Amritsari Haveli, Bella |
| Which restaurants are in Fazalganj? | location | 1 | FAISS Exact | Biryani By Kilo, Bella, Romeo Lane, Amritsari Haveli, Sidewalk Bakehouse & Cafe |
| Which restaurants are in Fazalganj? | location | 1 | FAISS HNSW | Biryani By Kilo, Bella, Romeo Lane, Amritsari Haveli, Sidewalk Bakehouse & Cafe |
| Which restaurants are in Fazalganj? | location | 1 | BM25 | Biryani By Kilo |
| Which restaurants are in Fazalganj? | location | 1 | RRF Hybrid | Biryani By Kilo, Bella, Romeo Lane, Amritsari Haveli, Sidewalk Bakehouse & Cafe |
| Which restaurants are in Fazalganj? | location | 1 | CrossEncoder | Biryani By Kilo, Romeo Lane, Aviary Cocktail Nest, Amritsari Haveli, Sidewalk Bakehouse & Cafe |
| Find restaurants in Shastri Nagar | location | 1 | FAISS Exact | Aviary Cocktail Nest, Sidewalk Bakehouse & Cafe, Bella, Amritsari Haveli, Waterside - The Landmark Hotel |
| Find restaurants in Shastri Nagar | location | 1 | FAISS HNSW | Aviary Cocktail Nest, Sidewalk Bakehouse & Cafe, Bella, Amritsari Haveli, Waterside - The Landmark Hotel |
| Find restaurants in Shastri Nagar | location | 1 | BM25 | Aviary Cocktail Nest, Bella, Amritsari Haveli, Romeo Lane, Sidewalk Bakehouse & Cafe |
| Find restaurants in Shastri Nagar | location | 1 | RRF Hybrid | Aviary Cocktail Nest, Bella, Sidewalk Bakehouse & Cafe, Amritsari Haveli, Romeo Lane |
| Find restaurants in Shastri Nagar | location | 1 | CrossEncoder | Aviary Cocktail Nest, Romeo Lane, Amritsari Haveli, Bella, Sidewalk Bakehouse & Cafe |
| Which restaurants are in Ashok Nagar? | location | 1 | FAISS Exact | Sidewalk Bakehouse & Cafe, Amritsari Haveli, Romeo Lane, Tamarind By Pristine, Waterside - The Landmark Hotel |
| Which restaurants are in Ashok Nagar? | location | 1 | FAISS HNSW | Sidewalk Bakehouse & Cafe, Amritsari Haveli, Romeo Lane, Tamarind By Pristine, Waterside - The Landmark Hotel |
| Which restaurants are in Ashok Nagar? | location | 1 | BM25 | Tamarind By Pristine, Bella, Amritsari Haveli, Aviary Cocktail Nest, Sidewalk Bakehouse & Cafe |
| Which restaurants are in Ashok Nagar? | location | 1 | RRF Hybrid | Tamarind By Pristine, Amritsari Haveli, Sidewalk Bakehouse & Cafe, Bella, Romeo Lane |
| Which restaurants are in Ashok Nagar? | location | 1 | CrossEncoder | Tamarind By Pristine, Romeo Lane, Amritsari Haveli, Sidewalk Bakehouse & Cafe, Aviary Cocktail Nest |
| Find restaurants in Lajpat Nagar | location | 1 | FAISS Exact | Amritsari Haveli, Bella, Sidewalk Bakehouse & Cafe, Aviary Cocktail Nest, Romeo Lane |
| Find restaurants in Lajpat Nagar | location | 1 | FAISS HNSW | Amritsari Haveli, Bella, Sidewalk Bakehouse & Cafe, Aviary Cocktail Nest, Romeo Lane |
| Find restaurants in Lajpat Nagar | location | 1 | BM25 | Amritsari Haveli, Bella, Aviary Cocktail Nest, Romeo Lane, Sidewalk Bakehouse & Cafe |
| Find restaurants in Lajpat Nagar | location | 1 | RRF Hybrid | Amritsari Haveli, Bella, Aviary Cocktail Nest, Sidewalk Bakehouse & Cafe, Romeo Lane |
| Find restaurants in Lajpat Nagar | location | 1 | CrossEncoder | Amritsari Haveli, Sidewalk Bakehouse & Cafe, Romeo Lane, Aviary Cocktail Nest, Bella |

## 7. Structured-search evaluation

- Total tests: 7
- Passed: 7
- Failed: 0
- Exact-match accuracy: 100.00%
- Formatting checks passed: 7 / 7
- Average precision: 1.0000
- Average recall: 1.0000

| Query | Expected type | Actual type | Expected count | Actual count | Precision | Recall | Formatting | Status |
|---|---|---|---:|---:|---:|---:|---|---|
| Find restaurants in Mall Road | location | location | 3 | 3 | 1.00 | 1.00 | PASS | PASS |
| Find North Indian restaurants | cuisine | cuisine | 9 | 9 | 1.00 | 1.00 | PASS | PASS |
| Which is the cheapest restaurant? | single | single | 1 | 1 | 1.00 | 1.00 | PASS | PASS |
| Which are the highest rated restaurants? | ranked | ranked | 5 | 5 | 1.00 | 1.00 | PASS | PASS |
| Find restaurants rated above 4.5 | filter | filter | 1 | 1 | 1.00 | 1.00 | PASS | PASS |
| Find restaurants below Rs. 1500 | filter | filter | 3 | 3 | 1.00 | 1.00 | PASS | PASS |
| Find restaurants in Swaroop Nagar | location | location | 1 | 1 | 1.00 | 1.00 | PASS | PASS |

Structured evaluation checks deterministic routing, exact result matching and formatting.

## 8. Metric definitions

- **Precision@5:** Fraction of the top five retrieved results that are relevant.
- **Recall@5:** Fraction of all expected relevant restaurants retrieved in the top five.
- **MRR@5:** Reciprocal rank of the first relevant result, averaged across queries.
- **Hit@5:** Whether at least one relevant restaurant appears in the top five.
- **NDCG@5:** Ranking quality that rewards relevant results appearing higher in the result list.

## 8. Interpretation

- BM25 and RRF outperform the standalone FAISS methods on several retrieval metrics in this evaluation.
- RRF combines semantic and keyword retrieval rankings.
- CrossEncoder reranking improves the aggregate MRR and NDCG in the dedicated reranking evaluation.
- Location queries achieve full recall in the current test set with BM25, RRF and CrossEncoder.
- Retrieval latency and reranking latency measure different stages and should not be added or compared as if they were the same operation.

## 9. Limitations

1. The dataset contains only 10 restaurant records.
2. Retrieval evaluation covers 14 queries; six structured cases are excluded from that retrieval comparison.
3. The results depend on the current golden dataset and its relevance labels.
4. These metrics evaluate retrieval and ranking, not the factual correctness of the final Groq-generated response.
5. The CrossEncoder results do not prove performance will generalize to larger restaurant collections or unseen queries.
6. A high MRR or NDCG does not guarantee that every expected restaurant was retrieved; examine precision and recall too.
7. Pytest unit-test coverage has not yet been established.

## 10. Reproducing this dashboard

Run the retrieval and reranking evaluations, then execute:

```powershell
python -m evals.retrieval_eval
python -m evals.reranking_eval
python evaluate_structured.py
python -m evals.generate_dashboard
```

---

*Generated by `evals/generate_dashboard.py`.*
