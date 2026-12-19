import json
from pathlib import Path
import sys

# Add project root to Python import path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag_pipeline import RAGSystem
from src.data_loader import load_and_preprocess_data
from src.config import CSV_PATH


# Load golden dataset
dataset_path = Path("evals/datasets/rag_golden_dataset_expanded.json")

with open(dataset_path, "r", encoding="utf-8-sig") as file:
    cases = json.load(file)


# Create RAGSystem without running __init__
# This avoids loading CrossEncoder and initializing Groq.
rag = RAGSystem.__new__(RAGSystem)

# Load and filter real restaurant data
rag.df = load_and_preprocess_data(CSV_PATH)

rag.df = rag.df[
    ~rag.df["names"]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.startswith("synthetic")
].copy()

rag.df.reset_index(drop=True, inplace=True)


print("\n========== RAG ROUTE VALIDATION ==========")
print("Golden test cases:", len(cases))
print("Restaurant records:", len(rag.df))


results = []
passed = 0

for case in cases:

    query = case["query"]
    expected_route = case["expected_route"]

    structured_result = rag.structured_search(query)

    actual_route = (
        "structured"
        if structured_result is not None
        else "llm"
    )

    route_pass = actual_route == expected_route

    if route_pass:
        passed += 1

    result_type = (
        structured_result.get("type", "unknown")
        if structured_result is not None
        else "not_applicable"
    )

    results.append({
        "id": case["id"],
        "query": query,
        "expected_route": expected_route,
        "actual_route": actual_route,
        "structured_type": result_type,
        "passed": route_pass
    })

    status = "PASS" if route_pass else "FAIL"

    print(f"\n{case['id']} [{status}]")
    print("Query:", query)
    print("Expected route:", expected_route)
    print("Actual route:", actual_route)
    print("Structured result type:", result_type)


# Summary
total = len(cases)
failed = total - passed
accuracy = (passed / total * 100) if total else 0

print("\n========== SUMMARY ==========")
print("Total cases:", total)
print("Passed:", passed)
print("Failed:", failed)
print(f"Route accuracy: {accuracy:.2f}%")


# Save detailed report
report_path = Path("reports/route_validation_expanded.json")
report_path.parent.mkdir(parents=True, exist_ok=True)

report = {
    "total_cases": total,
    "passed": passed,
    "failed": failed,
    "route_accuracy": round(accuracy, 2),
    "results": results
}

with open(report_path, "w", encoding="utf-8-sig") as file:
    json.dump(report, file, indent=4, ensure_ascii=False)

print("\nReport saved to:", report_path)
