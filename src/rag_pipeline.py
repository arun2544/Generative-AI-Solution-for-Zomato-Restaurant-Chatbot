
from typing import List, Dict
from pathlib import Path

import os
import re
import pandas as pd

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import CrossEncoder


# =========================================================
# LOAD ENVIRONMENT
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


# =========================================================
# RAG SYSTEM
# =========================================================

class RAGSystem:

    def __init__(self, vector_db, system_prompt):

        self.vector_db = vector_db
        self.system_prompt = system_prompt

        # -------------------------------------------------
        # Initialize CrossEncoder reranker
        # -------------------------------------------------

        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        # -------------------------------------------------
        # Initialize Groq
        # -------------------------------------------------

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY environment variable is not set."
            )

        self.client = Groq(api_key=api_key)

                # Dataframe from vector database metadata
        self.df = pd.DataFrame(
            self.vector_db.metadata
        )

        # Remove synthetic restaurants from structured search
        self.df = self.df[
            ~self.df["names"]
            .astype(str)
            .str.startswith("Synthetic -")
        ].copy()

        self.df.reset_index(drop=True, inplace=True)

        print("Structured search records:", len(self.df))

    # =====================================================
    # FORMAT CONTEXT
    # =====================================================

    def format_context(self, results: List[Dict]):

        context = "Available restaurant information:\n\n"

        for res in results:

            context += (
                f"Restaurant: {res.get('names', 'Unknown')}\n"
                f"Rating: {res.get('rating_value', 'Unknown')}\n"
                f"Price: ₹{res.get('price_value', 'Unknown')} for two\n"
                f"Cuisine: {res.get('cuisine', 'Unknown')}\n"
                f"Location: {res.get('location', 'Unknown')}\n"
                f"Zomato URL: {res.get('links', '')}\n\n"
            )

        return context

    # =====================================================
    # CROSS-ENCODER RERANKING
    # =====================================================

    def rerank_results(self, query, results, top_k=5):

        if not results:
            return []

        # -------------------------------------------------
        # Create query-document pairs
        # -------------------------------------------------

        pairs = []

        for result in results:

            document = (
                f"Restaurant: {result.get('names', '')}. "
                f"Cuisine: {result.get('cuisine', '')}. "
                f"Location: {result.get('location', '')}. "
                f"Rating: {result.get('rating_value', '')}. "
                f"Price for two: {result.get('price_value', '')}."
            )

            pairs.append(
                (query, document)
            )

        # -------------------------------------------------
        # Predict relevance scores
        # -------------------------------------------------

        scores = self.reranker.predict(pairs)

        # -------------------------------------------------
        # Attach reranking scores
        # -------------------------------------------------

        reranked_results = []

        for result, score in zip(results, scores):

            updated_result = dict(result)

            updated_result["_rerank_score"] = float(score)

            reranked_results.append(updated_result)

        # -------------------------------------------------
        # Sort by CrossEncoder relevance score
        # -------------------------------------------------

        reranked_results.sort(
            key=lambda x: x["_rerank_score"],
            reverse=True
        )

        return reranked_results[:top_k]

    # =====================================================
    # GET ALL CUISINES
    # =====================================================

    def get_all_cuisines(self):

        cuisines = set()

        for value in self.df["cuisine"].dropna():

            for cuisine in str(value).split(","):

                cuisine = cuisine.strip()

                if cuisine:
                    cuisines.add(cuisine)

        return sorted(
            cuisines,
            key=str.lower
        )

    # =====================================================
    # SEARCH BY CUISINE
    # =====================================================

    def search_by_cuisine(self, cuisine):

        mask = (
            self.df["cuisine"]
            .astype(str)
            .str.contains(
                cuisine,
                case=False,
                na=False
            )
        )

        results = self.df[mask].copy()

        return results.to_dict("records")

    # =====================================================
    # SEARCH BY LOCATION
    # =====================================================

    def search_by_location(self, location):

        mask = (
            self.df["location"]
            .astype(str)
            .str.contains(
                location,
                case=False,
                na=False
            )
        )

        results = self.df[mask].copy()

        return results.to_dict("records")

    # =====================================================
    # SEARCH RESTAURANT BY NAME
    # =====================================================

    def search_restaurant(self, query):

        query_lower = query.lower()

        for name in self.df["names"]:

            if str(name).lower() in query_lower:

                result = self.df[
                    self.df["names"] == name
                ]

                return result.to_dict("records")

        return None

    # =====================================================
    # CHECK UNSUPPORTED INFORMATION
    # =====================================================

    def unsupported_query(self, query):

        q = query.lower()

        # -------------------------------------------------
        # DISH / MENU QUESTIONS
        # -------------------------------------------------

        dish_words = [
            "dish",
            "dishes",
            "food",
            "meal",
            "specialty",
            "speciality",
            "recommend a dish",
            "recommended dish",
            "famous dish",
            "signature dish",
            "best dish"
        ]

        if any(word in q for word in dish_words):

            return (
                "I don't have dish-level information in the "
                "provided restaurant data. The dataset only "
                "contains restaurant names, ratings, prices, "
                "cuisines and locations."
            )

        # -------------------------------------------------
        # OPENING HOURS
        # -------------------------------------------------

        hour_words = [
            "opening hours",
            "open now",
            "opens",
            "closes",
            "closing time",
            "timing",
            "timings"
        ]

        if any(word in q for word in hour_words):

            return (
                "I don't have opening-hour information in "
                "the provided restaurant data."
            )

        # -------------------------------------------------
        # PHONE / CONTACT
        # -------------------------------------------------

        contact_words = [
            "phone number",
            "contact number",
            "mobile number",
            "telephone",
            "contact details",
            "phone"
        ]

        if any(word in q for word in contact_words):

            return (
                "I don't have phone or contact information "
                "in the provided restaurant data."
            )

        # -------------------------------------------------
        # EXACT ADDRESS
        # -------------------------------------------------

        address_words = [
            "exact address",
            "street address",
            "full address",
            "complete address",
            "exact location",
            "house number",
            "street"
        ]

        if any(word in q for word in address_words):

            normalized_query = q.replace("&", "and")

            for _, row in self.df.iterrows():
                restaurant_name = str(row["names"])
                normalized_name = restaurant_name.lower().replace("&", "and")

                if normalized_name in normalized_query:
                    return (
                        f"I don't have the exact street address for "
                        f"{restaurant_name}. The dataset only provides "
                        f"the area: {row['location']}."
                    )

            return (
                "I don't have exact street-address information "
                "in the provided data. I only have the restaurant "
                "area/location."
            )


        # FACILITIES / AMBIENCE
        # -------------------------------------------------

        facility_words = [
            "live music", "live band", "rooftop",
            "outdoor seating", "swimming pool",
            "rooftop pool", "pool", "dj",
            "dance floor", "ambience", "atmosphere",
            "valet parking", "parking facility"
        ]

        if any(word in q for word in facility_words):
            return (
                "I don't have information about restaurant "
                "facilities or ambience in the provided data. "
                "The dataset only contains restaurant names, "
                "ratings, prices, cuisines and locations."
            )


        # -------------------------------------------------
        # OUT-OF-SCOPE: WEATHER
        # -------------------------------------------------

        weather_words = [
            "weather",
            "forecast",
            "temperature",
            "rainfall",
            "will it rain"
        ]

        if any(word in q for word in weather_words):
            return (
                "I can only answer questions about the "
                "restaurants in my dataset. Weather forecasts "
                "are outside my current capabilities."
            )

        return None

    # =====================================================
    # STRUCTURED SEARCH
    # =====================================================

    def structured_search(self, query):

        query_lower = query.lower()

        # -------------------------------------------------
        # UNSUPPORTED QUESTIONS
        # -------------------------------------------------

        unsupported = self.unsupported_query(query)

        if unsupported:

            return {
                "type": "unsupported",
                "message": unsupported
            }

        # -------------------------------------------------
        # -------------------------------------------------
        # CUISINES OF A SPECIFIC RESTAURANT
        # -------------------------------------------------

        if "cuisine" in query_lower:
            normalized_query = query_lower.replace("&", "and")

            for _, row in self.df.iterrows():
                restaurant_name = str(row["names"])
                normalized_name = restaurant_name.lower().replace("&", "and")

                if normalized_name in normalized_query:
                    return {
                        "type": "restaurant_cuisines",
                        "restaurant": row.to_dict()
                    }

        # -------------------------------------------------
        # BALANCED PRICE + RATING RECOMMENDATION
        # -------------------------------------------------

        value_phrases = [
            "relatively low price",
            "low price and a good rating",
            "low price with a good rating",
            "good rating and low price",
            "affordable and highly rated",
            "value for money"
        ]

        if any(phrase in query_lower for phrase in value_phrases):
            data = self.df.copy()

            min_price = float(data["price_value"].min())
            max_price = float(data["price_value"].max())
            min_rating = float(data["rating_value"].min())
            max_rating = float(data["rating_value"].max())

            price_range = max_price - min_price
            rating_range = max_rating - min_rating

            data["_affordability"] = (
                (max_price - data["price_value"]) / price_range
                if price_range else 1.0
            )

            data["_rating_score"] = (
                (data["rating_value"] - min_rating) / rating_range
                if rating_range else 1.0
            )

            data["_value_score"] = (
                0.5 * data["_affordability"]
                + 0.5 * data["_rating_score"]
            )

            result = data.sort_values(
                "_value_score",
                ascending=False
            ).iloc[0].to_dict()

            return {
                "type": "single",
                "intent": "balanced_value",
                "results": [result]
            }

        # ALL CUISINES
        # -------------------------------------------------

        all_cuisine_phrases = [
            "all cuisines",
            "all cuisine",
            "what cuisines",
            "which cuisines",
            "list cuisines",
            "cuisines available"
        ]

        if any(
            phrase in query_lower
            for phrase in all_cuisine_phrases
        ):

            return {
                "type": "all_cuisines",
                "cuisines": self.get_all_cuisines()
            }

        # -------------------------------------------------
        # NUMERIC FILTERS: RATING AND PRICE
        # -------------------------------------------------

        rating_match = re.search(
            r"\b(?:rating|ratings|rated)\s*(?:of\s*)?"
            r"(?:above|over|greater than|more than)\s*"
            r"(\d+(?:\.\d+)?)",
            query_lower
        )

        if rating_match:

            threshold = float(rating_match.group(1))

            results = self.df[
                self.df["rating_value"].notna()
                & (self.df["rating_value"] > threshold)
            ].sort_values(
                by="rating_value",
                ascending=False
            )

            return {
                "type": "filter",
                "filter_label": "Rating Filter",
                "filter_description": f"Rating above {threshold}",
                "results": results.to_dict("records")
            }

        price_match = re.search(
            r"\b(?:under|below|less than)\s*"
            r"(?:\u20b9|rs\.?|inr)?\s*"
            r"([\d,]+)",
            query_lower
        )

        if price_match:

            threshold = float(
                price_match.group(1).replace(",", "")
            )

            results = self.df[
                self.df["price_value"].notna()
                & (self.df["price_value"] < threshold)
            ].sort_values(
                by="price_value",
                ascending=True
            )

            return {
                "type": "filter",
                "filter_label": "Price Filter",
                "filter_description": f"Price below Rs. {threshold:,.0f} for two",
                "results": results.to_dict("records")
            }

        # -------------------------------------------------
        # CHEAPEST + MOST EXPENSIVE
        # -------------------------------------------------

        if (
            "cheapest" in query_lower
            and
            (
                "most expensive" in query_lower
                or "expensive" in query_lower
            )
        ):

            cheapest = self.df.loc[
                self.df["price_value"].idxmin()
            ]

            expensive = self.df.loc[
                self.df["price_value"].idxmax()
            ]

            return {
                "type": "comparison",
                "cheapest": cheapest.to_dict(),
                "most_expensive": expensive.to_dict()
            }

        # -------------------------------------------------
        # CHEAPEST
        # -------------------------------------------------

        if any(
            word in query_lower
            for word in [
                "cheapest",
                "lowest price",
                "least expensive",
                "most affordable"
            ]
        ):

            result = self.df.loc[
                self.df["price_value"].idxmin()
            ]

            return {
                "type": "single",
                "intent": "cheapest",
                "results": [
                    result.to_dict()
                ]
            }

        # -------------------------------------------------
        # MOST EXPENSIVE
        # -------------------------------------------------

        if any(
            phrase in query_lower
            for phrase in [
                "most expensive",
                "highest price",
                "costliest"
            ]
        ):

            result = self.df.loc[
                self.df["price_value"].idxmax()
            ]

            return {
                "type": "single",
                "intent": "most_expensive",
                "results": [
                    result.to_dict()
                ]
            }

        # -------------------------------------------------
        # HIGHEST RATED
        # -------------------------------------------------

        if any(
            phrase in query_lower
            for phrase in [
                "highest rated",
                "highest rating",
                "best rated",
                "top rated",
                "highly rated"
            ]
        ):

            results = self.df.sort_values(
                by="rating_value",
                ascending=False
            ).head(5)

            return {
                "type": "ranked",
                "intent": "highest_rated",
                "results": results.to_dict("records")
            }

        # -------------------------------------------------
        # LOCATION SEARCH
        # -------------------------------------------------

        locations = [
            "mall road",
            "shastri nagar",
            "fazalganj",
            "ashok nagar",
            "tilak nagar",
            "lajpat nagar",
            "swaroop nagar"
        ]

        for location in locations:

            if location in query_lower:

                results = self.search_by_location(
                    location
                )

                if results:

                    return {
                        "type": "location",
                        "location": location,
                        "results": results
                    }

        # -------------------------------------------------
        # COMPARE TWO NAMED RESTAURANTS
        # -------------------------------------------------

        comparison_requested = any(
            word in query_lower
            for word in ["compare", "comparison", "versus", " vs "]
        )

        if comparison_requested:

            matched_restaurants = []

            for _, row in self.df.iterrows():
                name = str(row["names"])

                if name.lower() in query_lower:
                    matched_restaurants.append(row.to_dict())

            if len(matched_restaurants) >= 2:
                return {
                    "type": "comparison",
                    "restaurants": matched_restaurants[:2]
                }

        # -------------------------------------------------
        # RESTAURANT NAME
        # -------------------------------------------------

        restaurant_results = (
            self.search_restaurant(query)
        )

        if restaurant_results:

            return {
                "type": "restaurant",
                "results": restaurant_results
            }


        # -------------------------------------------------
        # CUISINE SEARCH
        # -------------------------------------------------

        cuisines = [
            "north indian",
            "biryani",
            "chinese",
            "italian",
            "continental",
            "mughlai",
            "asian",
            "kebab",
            "sushi",
            "salad",
            "desserts",
            "cafe",
            "fast food",
            "hyderabadi",
            "seafood",
            "mexican",
            "bakery",
            "coffee",
            "beverages",
            "pizza",
            "ice cream"
        ]

        for cuisine in cuisines:

            if cuisine in query_lower:

                results = self.search_by_cuisine(
                    cuisine
                )

                if results:

                    if any(
                        word in query_lower
                        for word in [
                            "famous",
                            "popular",
                            "best",
                            "highly rated"
                        ]
                    ):

                        results = sorted(
                            results,
                            key=lambda x: x.get(
                                "rating_value",
                                0
                            ),
                            reverse=True
                        )

                    return {
                        "type": "cuisine",
                        "cuisine": cuisine,
                        "results": results
                    }

        return None

    # =====================================================
    # FORMAT STRUCTURED RESULT
    # =====================================================

    def format_structured_result(self, structured):

        result_type = structured["type"]

        # -------------------------------------------------
        # UNSUPPORTED
        # -------------------------------------------------

        if result_type == "unsupported":

            return structured["message"]

        # -------------------------------------------------
        # ALL CUISINES
        # -------------------------------------------------

        if result_type == "restaurant_cuisines":

            restaurant = structured["restaurant"]

            return (
                f"### Cuisines at {restaurant['names']}\\n\\n"
                f"{restaurant['cuisine']}"
            )

        if result_type == "all_cuisines":

            cuisines = structured["cuisines"]

            return (
                "### 🍴 Available Cuisines\n\n"
                + ", ".join(cuisines)
            )

        # -------------------------------------------------
        # COMPARISON
        # -------------------------------------------------

        if result_type == "comparison":

            if "restaurants" in structured:

                response = "### Restaurant Comparison\n\n"

                for restaurant in structured["restaurants"]:
                    response += (
                        f"**{restaurant['names']}**\n\n"
                        f"Rating: {restaurant['rating_value']}\n\n"
                        f"Price: Rs. {restaurant['price_value']:.0f} for two\n\n"
                        f"Cuisine: {restaurant['cuisine']}\n\n"
                        f"Area: {restaurant['location']}\n\n"
                        "---\n\n"
                    )

                return response

            cheapest = structured["cheapest"]
            expensive = structured["most_expensive"]

            return (
                "### Price Comparison\n\n"
                f"**Cheapest:** {cheapest['names']} — "
                f"Rs. {cheapest['price_value']:.0f} for two\n\n"
                f"**Most expensive:** {expensive['names']} — "
                f"Rs. {expensive['price_value']:.0f} for two"
            )

                # FILTER RESULTS
        # -------------------------------------------------

        if result_type == "filter":

            results = structured["results"]

            if not results:
                return (
                    "No restaurants matched this filter: "
                    + structured["filter_description"]
                )

            response = (
                f"### {structured['filter_label']}\n\n"
                f"{structured['filter_description']}\n\n"
            )

            for i, result in enumerate(results, start=1):

                response += (
                    f"**{i}. {result['names']}**\n\n"
                    f"Rating: {result['rating_value']}\n\n"
                    f"Price: Rs. {result['price_value']:.0f} for two\n\n"
                    f"Cuisine: {result['cuisine']}\n\n"
                    f"Area: {result['location']}\n\n"
                )

            return response

        # -------------------------------------------------
        # SINGLE RESULT
        # -------------------------------------------------

        if result_type == "single":

            result = structured["results"][0]

            intent = structured["intent"]

            if intent == "cheapest":

                heading = "💰 Cheapest Restaurant"

            elif intent == "balanced_value":

                heading = "Best Price-Rating Balance"

            elif intent == "most_expensive":

                heading = "💰 Most Expensive Restaurant"

            else:

                heading = "⭐ Highest Rated Restaurant"

            return (
                f"### {heading}\n\n"

                f"**{result['names']}**\n\n"

                f"⭐ Rating: "
                f"{result['rating_value']}\n\n"

                f"💰 Price: "
                f"₹{result['price_value']:.0f} "
                f"for two\n\n"

                f"🍴 Cuisine: "
                f"{result['cuisine']}\n\n"

                f"📍 Area: "
                f"{result['location']}"
            )

        # -------------------------------------------------
        # RANKED RESULTS
        # -------------------------------------------------

        if result_type == "ranked":

            results = structured["results"]

            response = (
                "### ⭐ Highly Rated Restaurants\n\n"
                "Ratings are used as the ranking signal; "
                "the dataset does not measure fame or popularity.\n\n"
            )

            for i, result in enumerate(
                results,
                start=1
            ):

                response += (
                    f"**{i}. {result['names']}**\n\n"

                    f"⭐ Rating: "
                    f"{result['rating_value']}\n\n"

                    f"💰 Price: "
                    f"₹{result['price_value']:.0f} "
                    f"for two\n\n"

                    f"🍴 Cuisine: "
                    f"{result['cuisine']}\n\n"

                    f"📍 Area: "
                    f"{result['location']}\n\n"
                )

            return response

        # -------------------------------------------------
        # LOCATION RESULTS
        # -------------------------------------------------

        if result_type == "location":

            results = structured["results"]

            response = (
                f"### 📍 Restaurants in "
                f"{structured['location'].title()}\n\n"
            )

            for i, result in enumerate(
                results,
                start=1
            ):

                response += (
                    f"**{i}. {result['names']}**\n\n"
                    f"⭐ Rating: {result['rating_value']}\n\n"
                    f"💰 Price: ₹"
                    f"{result['price_value']:.0f} for two\n\n"
                    f"🍴 Cuisine: {result['cuisine']}\n\n"
                )

            return response

        # -------------------------------------------------
        # CUISINE RESULTS
        # -------------------------------------------------

        if result_type == "cuisine":

            results = structured["results"]

            response = (
                f"### 🍴 {structured['cuisine'].title()} "
                f"Restaurants\n\n"
            )

            for i, result in enumerate(
                results,
                start=1
            ):

                response += (
                    f"**{i}. {result['names']}**\n\n"

                    f"⭐ Rating: "
                    f"{result['rating_value']}\n\n"

                    f"💰 Price: "
                    f"₹{result['price_value']:.0f} "
                    f"for two\n\n"

                    f"📍 Area: "
                    f"{result['location']}\n\n"
                )

            return response

        # -------------------------------------------------
        # RESTAURANT DETAILS
        # -------------------------------------------------

        if result_type == "restaurant":

            result = structured["results"][0]

            return (
                f"### 🍴 {result['names']}\n\n"

                f"⭐ **Rating:** "
                f"{result['rating_value']}\n\n"

                f"💰 **Price:** "
                f"₹{result['price_value']:.0f} "
                f"for two\n\n"

                f"🍴 **Cuisine:** "
                f"{result['cuisine']}\n\n"

                f"📍 **Area:** "
                f"{result['location']}\n\n"

                f"🔗 [View on Zomato]"
                f"({result['links']})"
            )

        return None

    # =====================================================
    # GENERATE RESPONSE
    # =====================================================

    # =====================================================
    # GENERATE RESPONSE
    # =====================================================

    # =====================================================
    # GENERATE RESPONSE
    # =====================================================


    def generate_response(self, query, return_trace=False):

        import time
        started_at = time.perf_counter()

        def make_trace(answer, route, context="", results=None,
                       candidate_count=0):

            restaurants = []

            for result in results or []:
                restaurants.append({
                    "name": str(result.get("names", "Unknown")),
                    "rating": str(result.get("rating_value", "Unknown")),
                    "price": str(result.get("price_value", "Unknown")),
                    "cuisine": str(result.get("cuisine", "Unknown")),
                    "location": str(result.get("location", "Unknown"))
                })

            return {
                "query": query,
                "answer": answer,
                "route": route,
                "context": context,
                "retrieved_restaurants": restaurants,
                "retrieved_candidate_count": candidate_count,
                "reranked_count": len(restaurants),
                "total_latency_ms": round(
                    (time.perf_counter() - started_at) * 1000, 2
                )
            }

        # STEP 1: Structured search

        structured = self.structured_search(query)

        if structured is not None:
            answer = self.format_structured_result(structured)

            if return_trace:
                return make_trace(
                    answer=answer,
                    route="structured"
                )

            return answer

        # STEP 2: Hybrid retrieval

        results = self.vector_db.search(
            query,
            top_k=50
        )

        candidate_count = len(results)

        print("\n========== HYBRID RETRIEVAL ==========")
        print("Retrieved candidates:", candidate_count)

        # STEP 3: Exclude synthetic restaurants

        results = [
            result for result in results
            if not str(
                result.get("names", "")
            ).startswith("Synthetic -")
        ]

        print("Real candidates:", len(results))

        # STEP 4: CrossEncoder reranking

        results = self.rerank_results(
            query,
            results,
            top_k=5
        )

        print("\n========== CROSS-ENCODER RESULTS ==========")

        for rank, result in enumerate(results, start=1):
            print(
                rank,
                result.get("names", "Unknown"),
                "Score:",
                round(result.get("_rerank_score", 0), 4)
            )

        # STEP 5: Check results

        if not results:
            answer = (
                "I couldn't find relevant information "
                "in the provided restaurant data."
            )

            if return_trace:
                return make_trace(
                    answer=answer,
                    route="retrieval_fallback",
                    candidate_count=candidate_count
                )

            return answer

        context = self.format_context(results)

        # STEP 6: LLM prompt

        prompt = f"""
You are answering questions about restaurants in Kanpur.

Use ONLY the restaurant information provided below.

RESTAURANT INFORMATION:
{context}

USER QUESTION:
{query}

STRICT RULES:

1. Do not invent information.
2. Do not invent dishes.
3. Do not invent menus.
4. Do not invent opening hours.
5. Do not invent phone numbers.
6. Do not invent exact street addresses.
7. Cuisine is NOT the same thing as a specific dish.
8. If requested information is unavailable, clearly say so.
9. Do not claim actual popularity. Ratings may be used
   as a ranking signal, with that limitation explained.
10. Keep the answer concise.
11. Use ₹ for prices.
12. Prefer bullet points over large tables.
13. Do not return HTML, SVG, or code.

Answer naturally.
"""

        # STEP 7: Groq response generation

        response = self.client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": self.system_prompt
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0
        )

        answer = response.choices[0].message.content.strip()

        if return_trace:
            return make_trace(
                answer=answer,
                route="llm",
                context=context,
                results=results,
                candidate_count=candidate_count
            )

        return answer
