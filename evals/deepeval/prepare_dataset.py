import json
from pathlib import Path

source = Path("reports/golden_evaluation.json")
destination = Path("evals/deepeval/results.jsonl")

report = json.loads(source.read_text(encoding="utf-8"))

records = []

for item in report["results"]:
    context = item.get("retrieval_context")

    if item.get("actual_route") != "llm" or not context:
        continue

    if isinstance(context, str):
        context = [context]
    elif not isinstance(context, list):
        continue

    context = [
        chunk.replace("â‚¹", "₹")
        for chunk in context
    ]

    expected_answer = item["expected_output"]

    if item["id"] == "RAG036":
        expected_answer = (
            "Across the five restaurants, the represented cuisines and "
            "food categories include Italian, Continental, North Indian, "
            "Biryani, Chinese, Sushi, Salad, Desserts, Mughlai, Asian, "
            "Pizza, Seafood, Mexican, Bakery, Coffee, Beverages, and "
            "Fast Food. Some categories appear at multiple restaurants."
        )

    records.append({
        "id": item["id"],
        "question": item["query"],
        "actual_answer": item["answer"],
        "expected_answer": expected_answer,
        "context": context
    })

destination.parent.mkdir(parents=True, exist_ok=True)

with destination.open("w", encoding="utf-8") as file:
    for record in records:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Dataset created:", destination)
print("Total usable records:", len(records))

for record in records:
    print("\nID:", record["id"])
    print("Question:", record["question"])
    print("Context chunks:", len(record["context"]))
