
import re

import faiss
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


class RestaurantVectorDB:

    def __init__(self, model_name):

        self.model = SentenceTransformer(model_name)

        self.embeddings = None
        self.metadata = []

        # FAISS indexes
        self.index_flat = None
        self.index_hnsw = None

        # BM25 index
        self.bm25_index = None
        self.tokenized_corpus = []

        # HNSW configuration
        self.hnsw_m = 16
        self.ef_construction = 200
        self.ef_search = 64

        # RRF configuration
        self.rrf_k = 60

    # =====================================================
    # TOKENIZATION
    # =====================================================

    def tokenize(self, text):

        if not isinstance(text, str):
            text = str(text)

        return re.findall(r"\b\w+\b", text.lower())

    # =====================================================
    # REAL RESTAURANT FILTER
    # =====================================================

    def is_real_restaurant(self, result):

        name = str(result.get("names", "")).strip()

        return (
            name != ""
            and not name.lower().startswith("synthetic")
        )

    # =====================================================
    # BUILD BM25
    # =====================================================

    def build_bm25_index(self, texts):

        self.tokenized_corpus = [
            self.tokenize(text)
            for text in texts
        ]

        if not self.tokenized_corpus:
            raise ValueError("Empty BM25 dataset.")

        self.bm25_index = BM25Okapi(
            self.tokenized_corpus
        )

        print("BM25 index created successfully.")
        print("BM25 documents:", len(self.tokenized_corpus))

    # =====================================================
    # BUILD ALL INDEXES
    # =====================================================

    def build_from_dataframe(self, df):

        # Index only real restaurants
        df = df[
            ~df["names"]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.startswith("synthetic")
        ].copy()

        print("Records selected for indexing:", len(df))

        texts = (
            df["search_text"]
            .fillna("")
            .astype(str)
            .tolist()
        )

        self.metadata = df.to_dict("records")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        self.embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        dimension = self.embeddings.shape[1]

        # FAISS Flat
        self.index_flat = faiss.IndexFlatIP(dimension)
        self.index_flat.add(self.embeddings)

        # FAISS HNSW
        self.index_hnsw = faiss.IndexHNSWFlat(
            dimension,
            self.hnsw_m,
            faiss.METRIC_INNER_PRODUCT
        )

        self.index_hnsw.hnsw.efConstruction = (
            self.ef_construction
        )

        self.index_hnsw.hnsw.efSearch = self.ef_search

        self.index_hnsw.add(self.embeddings)

        # BM25
        self.build_bm25_index(texts)

        real_count = sum(
            self.is_real_restaurant(item)
            for item in self.metadata
        )

        print("\nAll retrieval indexes created successfully.")
        print("Total documents:", len(self.metadata))
        print("Real restaurants:", real_count)
        print("Synthetic records:", len(self.metadata) - real_count)
        print("Embedding dimension:", dimension)
        print("FAISS Flat:", self.index_flat.ntotal)
        print("FAISS HNSW:", self.index_hnsw.ntotal)
        print("BM25:", len(self.tokenized_corpus))

    # =====================================================
    # ENCODE QUERY
    # =====================================================

    def _encode_query(self, query):

        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

    # =====================================================
    # FORMAT FAISS RESULTS
    # =====================================================

    def _format_results(self, scores, indices):

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            result = dict(self.metadata[index])

            result["_score"] = float(score)

            results.append(result)

        return results

    # =====================================================
    # EXACT VECTOR SEARCH
    # =====================================================

    def search_exact(self, query, top_k=5):

        if self.index_flat is None:
            raise ValueError("Vector database not built.")

        if top_k <= 0:
            return []

        query_embedding = self._encode_query(query)

        top_k = min(top_k, len(self.metadata))

        scores, indices = self.index_flat.search(
            query_embedding,
            top_k
        )

        return self._format_results(scores, indices)

    # =====================================================
    # HNSW SEARCH
    # =====================================================

    def search_hnsw(self, query, top_k=5):

        if self.index_hnsw is None:
            raise ValueError("Vector database not built.")

        if top_k <= 0:
            return []

        query_embedding = self._encode_query(query)

        top_k = min(top_k, len(self.metadata))

        scores, indices = self.index_hnsw.search(
            query_embedding,
            top_k
        )

        return self._format_results(scores, indices)

    # =====================================================
    # BM25 SEARCH
    # =====================================================

    def search_bm25(self, query, top_k=5):

        if self.bm25_index is None:
            raise ValueError("BM25 index not built.")

        if top_k <= 0:
            return []

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25_index.get_scores(query_tokens)

        ranked_indices = np.argsort(scores)[::-1]

        results = []

        for index in ranked_indices:

            score = float(scores[index])

            if score <= 0:
                continue

            result = dict(self.metadata[index])

            result["_score"] = score
            result["_bm25_score"] = score

            results.append(result)

            if len(results) >= top_k:
                break

        return results

    # =====================================================
    # RECIPROCAL RANK FUSION
    # =====================================================

    def reciprocal_rank_fusion(
        self,
        result_lists,
        top_k=5
    ):

        fused_scores = {}
        document_map = {}

        for results in result_lists:

            for rank, result in enumerate(results, start=1):

                name = str(result.get("names", "")).strip()

                if not name:
                    continue

                # Use restaurant name as document identifier
                doc_id = name.lower()

                if doc_id not in document_map:
                    document_map[doc_id] = dict(result)

                fused_scores[doc_id] = (
                    fused_scores.get(doc_id, 0)
                    + 1 / (self.rrf_k + rank)
                )

        fused_results = []

        for doc_id, score in fused_scores.items():

            result = dict(document_map[doc_id])

            result["_rrf_score"] = score
            result["_score"] = score

            fused_results.append(result)

        fused_results.sort(
            key=lambda item: item["_rrf_score"],
            reverse=True
        )

        return fused_results[:top_k]

    # =====================================================
    # HYBRID SEARCH
    # =====================================================

    def search_hybrid(self, query, top_k=5, candidate_k=10):

        if top_k <= 0 or candidate_k <= 0:
            return []

        # 1. Semantic retrieval
        vector_results = self.search_hnsw(
            query,
            top_k=candidate_k
        )

        # 2. Keyword retrieval
        bm25_results = self.search_bm25(
            query,
            top_k=candidate_k
        )

        # 3. Exclude synthetic records
        vector_results = [
            result for result in vector_results
            if self.is_real_restaurant(result)
        ]

        bm25_results = [
            result for result in bm25_results
            if self.is_real_restaurant(result)
        ]

        # 4. Fuse rankings
        fused_results = self.reciprocal_rank_fusion(
            [vector_results, bm25_results],
            top_k=top_k
        )

        return fused_results

    # =====================================================
    # DEFAULT SEARCH
    # =====================================================

    def search(self, query, top_k=5):

       return self.search_hybrid(
         query,
         top_k=50,
         candidate_k=50
        )