import numpy as np

from sentence_transformers import SentenceTransformer


class RestaurantVectorDB:

    def __init__(self, model_name):

        self.model = SentenceTransformer(
            model_name
        )

        self.embeddings = None

        self.metadata = []


    # =====================================================
    # BUILD VECTOR DATABASE
    # =====================================================

    def build_from_dataframe(self, df):

        texts = (
            df["search_text"]
            .fillna("")
            .tolist()
        )

        self.metadata = df.to_dict(
            "records"
        )

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        self.embeddings = embeddings


    # =====================================================
    # VECTOR SEARCH
    # =====================================================

    def search(
        self,
        query,
        top_k=5
    ):

        if self.embeddings is None:

            raise ValueError(
                "Vector database has not been built."
            )

        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Because both vectors are normalized,
        # dot product = cosine similarity.

        scores = np.dot(
            self.embeddings,
            query_embedding
        )

        top_k = min(
            top_k,
            len(self.metadata)
        )

        top_indices = np.argsort(
            scores
        )[-top_k:][::-1]

        results = []

        for index in top_indices:

            result = dict(
                self.metadata[index]
            )

            result["_score"] = float(
                scores[index]
            )

            results.append(result)

        return results