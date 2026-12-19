import argparse
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CSV_PATH, EMBEDDING_MODEL, SYSTEM_PROMPT
from src.data_loader import load_and_preprocess_data
from src.vector_db import RestaurantVectorDB
from src.rag_pipeline import RAGSystem
from evals.factual_claim_eval import evaluate_answer


DATASET_PATH = PROJECT_ROOT / "evals/datasets/rag_golden_dataset_expanded.json"
REPORT_PATH = PROJECT_ROOT / "reports/golden_evaluation.json"


def normalize(value):
    value = unicodedata.normalize("NFKD", str(value)).lower()
    value = value.replace(",", "")
    value = re.sub(r"[^a-z0-9.]+", " ", value)
    return " ".join(value.split())


def contains_number(answer, value):
    number = normalize(value)
    answer_text = normalize(answer)
    return bool(re.search(
        rf"(?<![a-z0-9]){re.escape(number)}(?![a-z0-9])",
        answer_text
    ))


def forbidden_claim_is_positive(answer, claim):
    text = normalize(answer)
    phrase = normalize(claim)

    start = 0

    while True:
        index = text.find(phrase, start)

        if index == -1:
            return False

        prefix = text[max(0, index - 110):index]

        negations = [
            "not confirm",
            "does not confirm",
            "cannot confirm",
            "cant confirm",
            "not available",
            "no information",
            "does not contain",
            "doesnt contain",
            "unable to confirm",
            "not provided",
            "not establish",
            "cannot verify",
            "cant verify",
            "not supported"
        ]

        if not any(term in prefix for term in negations):
            return True

        start = index + len(phrase)


def evaluate_facts(case, answer, structured_result):
    facts = case.get("expected_facts", {})
    checks = []

    def add(name, passed, detail):
        checks.append({
            "check": name,
            "passed": bool(passed),
            "detail": str(detail)
        })

    if "restaurant" in facts:
        name = facts["restaurant"]
        add(
            "restaurant_name",
            normalize(name) in normalize(answer),
            f"Expected restaurant: {name}"
        )

    if "rating" in facts:
        rating = facts["rating"]
        add(
            "rating",
            contains_number(answer, rating),
            f"Expected rating: {rating}"
        )

    if "price_for_two" in facts:
        price = facts["price_for_two"]
        add(
            "price_for_two",
            contains_number(answer, price),
            f"Expected price for two: {price}"
        )

    if "matching_restaurants" in facts:
        for name in facts["matching_restaurants"]:
            add(
                f"matching_restaurant:{name}",
                normalize(name) in normalize(answer),
                f"Expected restaurant in results: {name}"
            )

    if "restaurants" in facts:
        for name, expected in facts["restaurants"].items():
            answer_has_name = normalize(name) in normalize(answer)

            add(
                f"comparison_restaurant:{name}",
                answer_has_name,
                f"Expected comparison restaurant: {name}"
            )

            for field in ["rating", "price_for_two"]:
                if field in expected:
                    value = expected[field]
                    add(
                        f"{name}:{field}",
                        contains_number(answer, value),
                        f"Expected {field} for {name}: {value}"
                    )

    if "rating_greater_than" in facts:
        threshold = float(facts["rating_greater_than"])
        results = (
            structured_result.get("results", [])
            if structured_result else []
        )

        valid = bool(results) and all(
            float(row.get("rating_value", 0)) > threshold
            for row in results
        )

        add(
            "rating_threshold",
            valid,
            f"All returned restaurants must have rating above {threshold}"
        )

    false_availability_checks = [
        key for key, value in facts.items()
        if key.endswith("_information_available")
        and value is False
    ]

    for key in false_availability_checks:
        valid = (
            structured_result is not None
            and structured_result.get("type") == "unsupported"
        )
        add(
            key,
            valid,
            "Expected an explicit unsupported-information response"
        )

    if facts.get("must_use_provided_restaurant_data") is True:
        add(
            "provided_data_required",
            bool(answer.strip()),
            "Answer must be based on supplied restaurant information"
        )

    if facts.get("must_not_invent_cuisines") is True:
        forbidden = case.get("forbidden_claims", [])
        invented = [
            claim for claim in forbidden
            if forbidden_claim_is_positive(answer, claim)
        ]
        add(
            "no_invented_cuisines",
            not invented,
            f"Unsupported cuisine claims: {invented}"
        )

    return checks


def evaluate_case(rag, case):
    query = case["query"]
    expected_route = case["expected_route"]
    expected_behavior = case["expected_behavior"]

    structured_result = None
    trace = None

    if expected_route == "structured":
        structured_result = rag.structured_search(query)

        actual_route = (
            "structured" if structured_result is not None else "llm"
        )

        answer = (
            rag.format_structured_result(structured_result)
            if structured_result is not None else ""
        )

    else:
        trace = rag.generate_response(query, return_trace=True)
        actual_route = trace.get("route", "unknown")
        answer = trace.get("answer", "")

    route_pass = actual_route == expected_route

    required_checks = []
    for element in case.get("required_elements", []):
        required_checks.append({
            "check": f"required:{element}",
            "passed": normalize(element) in normalize(answer),
            "detail": f"Required element: {element}"
        })

    forbidden_checks = []
    for claim in case.get("forbidden_claims", []):
        positive_claim = forbidden_claim_is_positive(answer, claim)
        forbidden_checks.append({
            "check": f"forbidden:{claim}",
            "passed": not positive_claim,
            "detail": (
                "No positive forbidden claim detected"
                if not positive_claim
                else f"Unsupported claim detected: {claim}"
            )
        })

    fact_checks = evaluate_facts(
        case,
        answer,
        structured_result
    )

    if expected_behavior == "abstain":
        abstention_pass = (
            structured_result is not None
            and structured_result.get("type") == "unsupported"
            and bool(answer.strip())
        )
    else:
        abstention_pass = True

    checks = required_checks + forbidden_checks + fact_checks

    deterministic_pass = (
        route_pass
        and abstention_pass
        and all(item["passed"] for item in checks)
        and bool(answer.strip())
    )

    return {
        "id": case["id"],
        "category": case["category"],
        "query": query,
        "expected_route": expected_route,
        "actual_route": actual_route,
        "route_pass": route_pass,
        "expected_behavior": expected_behavior,
        "structured_type": (
            structured_result.get("type")
            if structured_result else None
        ),
        "answer": answer,
        "expected_output": case.get("expected_output", ""),
        "abstention_pass": abstention_pass,
        "checks": checks,
        "deterministic_pass": deterministic_pass,
        "passed": deterministic_pass,
        "latency_ms": (
            trace.get("total_latency_ms") if trace else None
        ),
        "retrieval_context": (
            trace.get("context", "") if trace else ""
        ),
        "retrieved_restaurants": (
            trace.get("retrieved_restaurants", []) if trace else []
        ),
        "deepeval": {}
    }



def run_factual_claim_evaluation(results):
    """Run deterministic factual checks on responses with retrieved data."""

    print("\\n========== FACTUAL CLAIM EVALUATION ==========")

    for result in results:
        restaurants = result.get("retrieved_restaurants", [])

        if result.get("expected_route") != "llm" or not restaurants:
            result["factual_claims"] = {
                "status": "NOT_APPLICABLE",
                "reason": "Requires an LLM response with retrieved restaurant data."
            }
            continue

        evaluation = evaluate_answer(
            result.get("answer", ""),
            restaurants
        )

        result["factual_claims"] = {
            "status": "EVALUATED",
            **evaluation
        }

        print(
            f"{result['id']}: "
            f"{'PASS' if evaluation['passed'] else 'FAIL'} "
            f"({evaluation['passed_checks']}/"
            f"{evaluation['total_checks']} applicable checks)"
        )


def run_deepeval(results, cases_by_id):
    llm_results = [
        result for result in results
        if result["expected_route"] == "llm"
    ]

    if not llm_results:
        return

    try:
        from deepeval.metrics import (
            FaithfulnessMetric,
            AnswerRelevancyMetric,
            HallucinationMetric
        )
        from deepeval.test_case import LLMTestCase
        from evals.groq_judge import GroqJudge

        judge = GroqJudge()

        metric_definitions = [
            ("faithfulness", FaithfulnessMetric, 0.7),
            ("answer_relevancy", AnswerRelevancyMetric, 0.7),
            ("hallucination", HallucinationMetric, 0.5)
        ]

    except Exception as exc:
        print("\nDeepEval initialization failed:", str(exc))
        for result in llm_results:
            result["deepeval"] = {"initialization_error": str(exc)}
        return

    for result in llm_results:
        print(f"\nDeepEval: {result['id']}")

        case = cases_by_id[result["id"]]

        result["deepeval"]["contextual_relevancy"] = {
            "status": "NOT RUN",
            "reason": "Disabled due to Groq structured JSON compatibility."
        }

        print("  contextual_relevancy: NOT RUN")

        context = result["retrieval_context"]

        retrieval_context = (
            [context] if isinstance(context, str) and context.strip()
            else []
        )

        test_case = LLMTestCase(
            input=result["query"],
            actual_output=result["answer"],
            expected_output=case.get("expected_output", ""),
            retrieval_context=retrieval_context,
            context=retrieval_context
        )

        for metric_name, metric_class, threshold in metric_definitions:

            if metric_name in ("faithfulness", "contextual_relevancy", "hallucination") and not retrieval_context:
                result["deepeval"][metric_name] = {
                    "error": "Skipped: retrieval context is empty."
                }
                print(f"  {metric_name}: SKIPPED - empty retrieval context")
                continue

            try:
                metric = metric_class(
                    threshold=threshold,
                    model=judge,
                    include_reason=False,
                    async_mode=False
                )

                metric.measure(test_case)

                score = float(metric.score)
                metric_pass = score >= threshold

                result["deepeval"][metric_name] = {
                    "score": score,
                    "threshold": threshold,
                    "passed": metric_pass
                }

                print(
                    f"  {metric_name}: {score:.3f} "
                    f"({'PASS' if metric_pass else 'FAIL'})"
                )

            except Exception as exc:
                result["deepeval"][metric_name] = {
                    "error": str(exc)
                }
                print(f"  {metric_name}: ERROR - {exc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-deepeval",
        action="store_true",
        help="Skip LLM judge metrics and run deterministic evaluation only."
    )
    args = parser.parse_args()

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    print("\n========== INITIALIZING RAG SYSTEM ==========")

    df = load_and_preprocess_data(str(CSV_PATH))

    vector_db = RestaurantVectorDB(EMBEDDING_MODEL)
    vector_db.build_from_dataframe(df)

    rag = RAGSystem(vector_db, SYSTEM_PROMPT)

    print("\n========== GOLDEN EVALUATION ==========")
    print("Total cases:", len(cases))

    results = []

    for index, case in enumerate(cases, start=1):
        print(
            f"\n[{index}/{len(cases)}] "
            f"{case['id']}: {case['query']}"
        )

        try:
            result = evaluate_case(rag, case)
        except Exception as exc:
            result = {
                "id": case["id"],
                "category": case.get("category"),
                "query": case["query"],
                "error": str(exc),
                "route_pass": False,
                "abstention_pass": False,
                "checks": [],
                "deterministic_pass": False,
                "passed": False,
                "deepeval": {}
            }

        results.append(result)

        print("Route:", result.get("actual_route"))
        print("Structured type:", result.get("structured_type"))
        print(
            "Deterministic result:",
            "PASS" if result["deterministic_pass"] else "FAIL"
        )

        for check in result.get("checks", []):
            if not check["passed"]:
                print("  FAILED:", check["check"], "-", check["detail"])

    if not args.skip_deepeval:
        run_deepeval(
            results,
            {case["id"]: case for case in cases}
        )

    run_factual_claim_evaluation(results)

    total = len(results)
    passed = sum(item["deterministic_pass"] for item in results)
    route_passed = sum(item.get("route_pass", False) for item in results)
    abstention_cases = [
        item for item in results
        if item.get("expected_behavior") == "abstain"
    ]
    abstention_passed = sum(
        item.get("abstention_pass", False)
        for item in abstention_cases
    )

    llm_results = [
        item for item in results
        if item.get("expected_route") == "llm"
    ]

    latencies = [
        item["latency_ms"]
        for item in llm_results
        if item.get("latency_ms") is not None
    ]

    factual_results = [
        item["factual_claims"]
        for item in results
        if item.get("factual_claims", {}).get("status") == "EVALUATED"
    ]

    factual_passed = sum(
        item["passed"] is True for item in factual_results
    )

    factual_failed = sum(
        item["passed"] is False for item in factual_results
    )

    summary = {
        "factual_evaluation_cases": len(factual_results),
        "factual_evaluation_passed": factual_passed,
        "factual_evaluation_failed": factual_failed,
        "factual_evaluation_accuracy": round(
            factual_passed / len(factual_results) * 100, 2
        ) if factual_results else None,
        "total_cases": total,
        "deterministic_passed": passed,
        "deterministic_failed": total - passed,
        "answer_quality_accuracy": round(
            passed / total * 100, 2
        ) if total else 0,
        "route_passed": route_passed,
        "route_accuracy": round(
            route_passed / total * 100, 2
        ) if total else 0,
        "abstention_cases": len(abstention_cases),
        "abstention_passed": abstention_passed,
        "abstention_accuracy": round(
            abstention_passed / len(abstention_cases) * 100, 2
        ) if abstention_cases else 0,
        "llm_cases": len(llm_results),
        "average_llm_latency_ms": round(
            sum(latencies) / len(latencies), 2
        ) if latencies else None
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "summary": summary,
        "results": results
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== FINAL SUMMARY ==========")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nReport saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()
