from src.data_loader import load_and_preprocess_data
from src.vector_db import RestaurantVectorDB
from src.rag_pipeline import RAGSystem
from src.config import CSV_PATH, EMBEDDING_MODEL, SYSTEM_PROMPT
import json
from pathlib import Path


# 1. Build the existing system
df = load_and_preprocess_data(CSV_PATH)

db = RestaurantVectorDB(EMBEDDING_MODEL)
db.build_from_dataframe(df)

rag = RAGSystem(db, SYSTEM_PROMPT)


# 2. Structured evaluation cases
evaluation_data = [
    {
        "query": "Find restaurants in Mall Road",
        "expected_type": "location",
        "expected": [
            "Molecule Air Bar and Kitchen",
            "Waterside - The Landmark Hotel",
            "Punjab Grill"
        ]
    },
    {
        "query": "Find North Indian restaurants",
        "expected_type": "cuisine",
        "expected": [
            "Amritsari Haveli",
            "Molecule Air Bar and Kitchen",
            "Aviary Cocktail Nest",
            "Romeo Lane",
            "Bella",
            "Waterside - The Landmark Hotel",
            "Biryani By Kilo",
            "Tamarind By Pristine",
            "Punjab Grill"
        ]
    },
    {
        "query": "Which is the cheapest restaurant?",
        "expected_type": "single",
        "expected": [
            "Biryani By Kilo"
        ]
    },
    {
        "query": "Which are the highest rated restaurants?",
        "expected_type": "ranked",
        "expected": [
            "Aviary Cocktail Nest",
            "Biryani By Kilo",
            "Punjab Grill",
            "Molecule Air Bar and Kitchen",
            "Waterside - The Landmark Hotel"
        ]
    },
    {
        "query": "Find restaurants rated above 4.5",
        "expected_type": "filter",
        "expected": [
            "Aviary Cocktail Nest"
        ]
    },
    {
        "query": "Find restaurants below Rs. 1500",
        "expected_type": "filter",
        "expected": [
            "Biryani By Kilo",
            "Sidewalk Bakehouse & Cafe",
            "Bella"
        ]
    },
    {
        "query": "Find restaurants in Swaroop Nagar",
        "expected_type": "location",
        "expected": [
            "Sidewalk Bakehouse & Cafe"
        ]
    }
]


# 3. Run evaluation
passed = 0
failed = 0
test_results = []

print("\\n========== STRUCTURED SEARCH EVALUATION ==========")

for test in evaluation_data:

    query = test["query"]
    expected = set(test["expected"])

    result = rag.structured_search(query)

    print("\\n" + "=" * 60)
    print("QUERY:", query)

    if result is None:
        print("STATUS: No structured result")
        failed += 1

        test_results.append({
            "query": query,
            "expected_type": test["expected_type"],
            "actual_type": None,
            "expected": sorted(expected),
            "actual": [],
            "precision": 0,
            "recall": 0,
            "formatting_ok": False,
            "missing": sorted(expected),
            "unexpected": [],
            "status": "FAIL"
        })
        continue

    actual_type = result["type"]

    if actual_type in [
        "location",
        "cuisine",
        "ranked",
        "single",
        "filter"
    ]:
        actual_results = result["results"]
    else:
        actual_results = []

    actual = {
        item["names"]
        for item in actual_results
    }

    correct = actual & expected
    missing = expected - actual
    unexpected = actual - expected

    precision = len(correct) / len(actual) if actual else 0
    recall = len(correct) / len(expected) if expected else 0

    # Check formatted response too
    formatted = rag.format_structured_result(result)

    formatting_ok = (
        isinstance(formatted, str)
        and len(formatted) > 0
    )

    success = (
        actual_type == test["expected_type"]
        and actual == expected
        and formatting_ok
    )

    test_results.append({
        "query": query,
        "expected_type": test["expected_type"],
        "actual_type": actual_type,
        "expected": sorted(expected),
        "actual": sorted(actual),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "formatting_ok": formatting_ok,
        "missing": sorted(missing),
        "unexpected": sorted(unexpected),
        "status": "PASS" if success else "FAIL"
    })

    print("RESULT TYPE:", actual_type)
    print("EXPECTED COUNT:", len(expected))
    print("ACTUAL COUNT:", len(actual))

    print("\\nACTUAL RESTAURANTS:")
    for name in sorted(actual):
        print("-", name)

    print("\\nPRECISION:", round(precision, 2))
    print("RECALL:", round(recall, 2))
    print("FORMATTING:", "PASS" if formatting_ok else "FAIL")

    print("MISSING:", sorted(missing))
    print("UNEXPECTED:", sorted(unexpected))

    if success:
        print("\\nSTATUS: PASS")
        passed += 1
    else:
        print("\\nSTATUS: FAIL")
        failed += 1


# 4. Final summary
print("\\n" + "=" * 60)
print("FINAL SUMMARY")
print("Total tests:", len(evaluation_data))
print("Passed:", passed)
print("Failed:", failed)

accuracy = round(passed / len(evaluation_data) * 100, 2)

print("Accuracy:", accuracy, "%")

report = {
    "evaluation_type": "structured_search",
    "total_tests": len(evaluation_data),
    "passed": passed,
    "failed": failed,
    "accuracy_percent": accuracy,
    "formatting_passed": sum(
        1 for item in test_results if item["formatting_ok"]
    ),
    "average_precision": round(
        sum(item["precision"] for item in test_results) / len(test_results), 4
    ),
    "average_recall": round(
        sum(item["recall"] for item in test_results) / len(test_results), 4
    ),
    "test_results": test_results
}

reports_dir = Path("reports")
reports_dir.mkdir(exist_ok=True)

report_path = reports_dir / "structured_evaluation.json"
report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("JSON report saved:", report_path)
