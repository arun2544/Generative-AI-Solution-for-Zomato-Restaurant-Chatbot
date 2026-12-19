import json
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "evaluated_results.jsonl"
OUTPUT_FILE = BASE_DIR / "evaluation_summary.json"


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"{INPUT_FILE} not found. Run eval_all_metrics.py first."
        )

    records = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    if not records:
        raise ValueError("No evaluated records found.")

    metrics = defaultdict(list)

    for record in records:
        for name, result in record.get("metrics", {}).items():
            metrics[name].append(result)

    summary = {
        "total_records": len(records),
        "total_metrics": len(metrics),
        "metrics": {}
    }

    for name, results in metrics.items():
        valid_scores = [
            result["score"]
            for result in results
            if isinstance(result.get("score"), (int, float))
            and not isinstance(result.get("score"), bool)
        ]

        passed = sum(result.get("passed") is True for result in results)
        failed = sum(result.get("passed") is False for result in results)
        not_scored = len(results) - passed - failed
        evaluated = passed + failed

        summary["metrics"][name] = {
            "average_score": (
                round(sum(valid_scores) / len(valid_scores), 4)
                if valid_scores else None
            ),
            "passed": passed,
            "failed": failed,
            "not_scored": not_scored,
            "pass_percentage": (
                round(passed / evaluated * 100, 2)
                if evaluated else None
            )
        }

    OUTPUT_FILE.write_text(
        json.dumps(summary, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== EVALUATION SUMMARY ==========")
    print("Total records:", summary["total_records"])

    for name, result in summary["metrics"].items():
        print(f"\n{name}")
        print("  Average score:", result["average_score"])
        print("  Passed:", result["passed"])
        print("  Failed:", result["failed"])
        print("  Not scored:", result["not_scored"])
        print("  Pass percentage:", result["pass_percentage"])

    print("\nSummary saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
