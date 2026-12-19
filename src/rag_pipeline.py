from typing import List, Dict
from pathlib import Path

import os
import pandas as pd

from dotenv import load_dotenv
from groq import Groq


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

            return (
                "I don't have exact street-address information "
                "in the provided data. I only have the restaurant "
                "area/location."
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
            "lajpat nagar"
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

                    # Ranking signal for "famous",
                    # "popular" or "best"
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

            cheapest = structured["cheapest"]
            expensive = structured["most_expensive"]

            return (
                "### 💰 Price Comparison\n\n"

                f"**Cheapest:** "
                f"{cheapest['names']} — "
                f"₹{cheapest['price_value']:.0f} "
                f"for two\n\n"

                f"**Most expensive:** "
                f"{expensive['names']} — "
                f"₹{expensive['price_value']:.0f} "
                f"for two"
            )

        # -------------------------------------------------
        # SINGLE RESULT
        # -------------------------------------------------

        if result_type == "single":

            result = structured["results"][0]

            intent = structured["intent"]

            if intent == "cheapest":

                heading = "💰 Cheapest Restaurant"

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

    def generate_response(self, query):

        # =================================================
        # STEP 1
        # Try deterministic / structured search first
        # =================================================

        structured = self.structured_search(query)

        if structured is not None:

            return self.format_structured_result(
                structured
            )

        # =================================================
        # STEP 2
        # Semantic RAG search
        # =================================================

        results = self.vector_db.search(
            query,
            top_k=5
        )

        # =================================================
        # STEP 3
        # If nothing relevant was retrieved
        # =================================================

        if not results:

            return (
                "I couldn't find relevant information "
                "in the provided restaurant data."
            )

        context = self.format_context(results)

        # =================================================
        # STEP 4
        # LLM prompt
        # =================================================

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

8. If the requested information is not present
   in the restaurant information, clearly say that
   the information is not available.

9. If the user asks for "famous", "popular", or "best",
   do not claim actual popularity. You may use rating
   as a ranking signal and explain that rating is only
   the available ranking signal.

10. Keep the answer concise.

11. Use ₹ for prices.

12. Prefer bullet points over large tables.

13. Do not return HTML.

14. Do not return SVG.

15. Do not return code.

Answer naturally.
"""

        # =================================================
        # STEP 5
        # Groq
        # =================================================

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

        return (
            response
            .choices[0]
            .message
            .content
            .strip()
        )