import re


CUISINE_VOCABULARY = [
    "north indian", "south indian", "mughlai", "hyderabadi",
    "biryani", "kebab", "continental", "italian", "chinese",
    "sushi", "salad", "desserts", "asian", "pizza", "seafood",
    "mexican", "bakery", "coffee", "beverages", "fast food",
    "ice cream", "cafe", "thai", "french", "japanese",
    "korean", "american", "afghan", "lebanese", "mediterranean",
    "greek", "spanish", "turkish", "vietnamese", "bengali",
    "punjabi", "gujarati", "rajasthani", "maharashtrian",
    "western"
]


def normalize(value):
    value = str(value).lower().replace("&", "and")
    return re.sub(r"\s+", " ", value).strip()


def contains_phrase(text, phrase):
    pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def make_check(passed, detail, mentioned=None, unsupported=None):
    if passed is None:
        status = "NOT_APPLICABLE"
    else:
        status = "PASS" if passed else "FAIL"

    result = {
        "status": status,
        "passed": passed,
        "detail": detail
    }

    if mentioned is not None:
        result["mentioned"] = mentioned

    if unsupported is not None:
        result["unsupported"] = unsupported

    return result


def evaluate_answer(answer, retrieved_restaurants):
    """
    Deterministic factual checker, version 2.

    Checks:
    - Cuisine support
    - Numeric support
    - Restaurant-specific rating claims
    - Restaurant-specific price claims
    - Restaurant-specific location claims
    - Suspicious unknown business names

    This checks supported claim patterns, not every possible
    natural-language factual statement.
    """

    restaurants = retrieved_restaurants or []
    answer_normalized = normalize(answer)

    supported_names = {
        normalize(r.get("name", "")): r
        for r in restaurants
        if r.get("name")
    }

    supported_cuisines = set()
    supported_numbers = set()

    for restaurant in restaurants:
        for cuisine in str(restaurant.get("cuisine", "")).split(","):
            cuisine = normalize(cuisine)
            if cuisine:
                supported_cuisines.add(cuisine)

        for field in ("rating", "price"):
            try:
                supported_numbers.add(float(restaurant.get(field)))
            except (TypeError, ValueError):
                pass

    # --------------------------------------------------
    # Cuisine claims
    # --------------------------------------------------

    mentioned_cuisines = [
        cuisine for cuisine in CUISINE_VOCABULARY
        if contains_phrase(answer_normalized, cuisine)
    ]

    unsupported_cuisines = [
        cuisine for cuisine in mentioned_cuisines
        if cuisine not in supported_cuisines
    ]

    cuisine_check = make_check(
        bool(mentioned_cuisines) and not unsupported_cuisines
        if mentioned_cuisines else None,
        "Cuisine claims checked against retrieved cuisine data.",
        sorted(mentioned_cuisines),
        sorted(unsupported_cuisines)
    )

    # --------------------------------------------------
    # General decimal number check
    # --------------------------------------------------

    numeric_strings = re.findall(
        r"(?<!\w)\d+\.\d+(?!\w)",
        answer
    )

    unsupported_numbers = [
        value for value in numeric_strings
        if not any(
            abs(float(value) - supported) < 0.0001
            for supported in supported_numbers
        )
    ]

    numeric_check = make_check(
        bool(numeric_strings) and not unsupported_numbers
        if numeric_strings else None,
        "Decimal numbers checked against retrieved ratings and prices.",
        numeric_strings,
        unsupported_numbers
    )

    # --------------------------------------------------
    # Restaurant-specific claims
    # --------------------------------------------------

    specific_claims = {
        "rating_claims": [],
        "price_claims": [],
        "location_claims": []
    }

    unsupported_specific = {
        "rating_claims": [],
        "price_claims": [],
        "location_claims": []
    }

    for name, restaurant in supported_names.items():

        escaped_name = re.escape(name)

        # Rating: "Aviary Cocktail Nest has a 5.0 rating"
        rating_patterns = [
            rf"{escaped_name}.{{0,70}}?(?:rating|rated|score)"
            rf"\s*(?:is|of|:)?\s*(\d+(?:\.\d+)?)",

            rf"{escaped_name}.{{0,50}}?(?:has|with)\s+"
            rf"(?:a\s+)?(\d+(?:\.\d+)?)\s*(?:rating|stars?)"
        ]

        for pattern in rating_patterns:
            for match in re.finditer(pattern, answer, re.IGNORECASE):
                claimed = float(match.group(1))
                actual = float(restaurant["rating"])

                claim = {
                    "restaurant": restaurant["name"],
                    "claimed": claimed,
                    "actual": actual
                }

                specific_claims["rating_claims"].append(claim)

                if abs(claimed - actual) > 0.0001:
                    unsupported_specific["rating_claims"].append(claim)

        # Price: "Biryani By Kilo costs ₹1,500"
        price_patterns = [
            rf"{escaped_name}.{{0,70}}?(?:costs?|priced at)"
            rf"\s*(?:₹|rs\.?\s*)?([\d,]+)",

            rf"{escaped_name}.{{0,70}}?price"
            rf".{{0,20}}?(?:₹|rs\.?\s*)?([\d,]+)"
        ]

        for pattern in price_patterns:
            for match in re.finditer(pattern, answer, re.IGNORECASE):
                claimed = float(match.group(1).replace(",", ""))
                actual = float(restaurant["price"])

                claim = {
                    "restaurant": restaurant["name"],
                    "claimed": claimed,
                    "actual": actual
                }

                specific_claims["price_claims"].append(claim)

                if abs(claimed - actual) > 0.01:
                    unsupported_specific["price_claims"].append(claim)

        # Location: "Punjab Grill is located in Swaroop Nagar"
        location_pattern = (
            rf"{escaped_name}.{{0,70}}?"
            rf"(?:located|situated)\s+in\s+"
            rf"([A-Za-z][A-Za-z ]*)"
        )

        for match in re.finditer(
            location_pattern, answer, re.IGNORECASE
        ):
            claimed = normalize(match.group(1))
            actual = normalize(restaurant.get("location", ""))

            # Remove trailing punctuation and common sentence endings.
            claimed = re.split(
                r"\b(?:and|with|which|where)\b|[.!?,]",
                claimed
            )[0].strip()

            claim = {
                "restaurant": restaurant["name"],
                "claimed": claimed,
                "actual": actual
            }

            specific_claims["location_claims"].append(claim)

            if claimed != actual:
                unsupported_specific["location_claims"].append(claim)

    def specific_check(field, description):
        claims = specific_claims[field]
        failures = unsupported_specific[field]

        return make_check(
            not failures if claims else None,
            description,
            claims,
            failures
        )

    rating_check = specific_check(
        "rating_claims",
        "Restaurant-specific ratings checked against retrieved data."
    )

    price_check = specific_check(
        "price_claims",
        "Restaurant-specific prices checked against retrieved data."
    )

    location_check = specific_check(
        "location_claims",
        "Restaurant-specific locations checked against retrieved data."
    )

    # --------------------------------------------------
    # Suspicious unknown business names
    # --------------------------------------------------

    business_pattern = (
        r"\b(?:[A-Z][A-Za-z&'-]*\s+){1,4}"
        r"(?:Restaurant|Cafe|Café|Bistro|Grill|Kitchen|Hotel)\b"
    )

    candidates = re.findall(business_pattern, answer)

    unknown_names = [
        candidate.strip()
        for candidate in candidates
        if normalize(candidate.strip()) not in supported_names
    ]

    unknown_name_check = make_check(
        not unknown_names if candidates else None,
        "Business-name patterns checked against retrieved restaurant names.",
        candidates,
        unknown_names
    )

    # --------------------------------------------------
    # Aggregate result
    # --------------------------------------------------

    checks = {
        "cuisine_claims": cuisine_check,
        "numeric_claims": numeric_check,
        "rating_claims": rating_check,
        "price_claims": price_check,
        "location_claims": location_check,
        "unknown_restaurant_names": unknown_name_check
    }

    applicable = [
        check for check in checks.values()
        if check["passed"] is not None
    ]

    passed = sum(
        check["passed"] is True
        for check in applicable
    )

    total = len(applicable)

    return {
        "version": 2,
        "passed": passed == total if total else None,
        "passed_checks": passed,
        "total_checks": total,
        "not_applicable_checks": len(checks) - total,
        "score": round(passed / total, 3) if total else None,
        "checks": checks,
        "specific_claim_details": specific_claims
    }


if __name__ == "__main__":
    import json

    report_path = Path("reports/golden_evaluation.json")
    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    case = next(
        item for item in report["results"]
        if item["id"] == "RAG036"
    )

    result = evaluate_answer(
        case["answer"],
        case["retrieved_restaurants"]
    )

    print("========== RAG036 FACTUAL EVALUATION V2 ==========")
    print(json.dumps(result, indent=2, ensure_ascii=False))
