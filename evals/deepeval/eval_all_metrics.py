import json
from pathlib import Path

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    GEval
)
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.models import GeminiModel


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "results.jsonl"
OUTPUT_FILE = BASE_DIR / "evaluated_results.jsonl"

THRESHOLD = 0.7


def load_records():
    records = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            required = [
                "id", "question", "actual_answer",
                "expected_answer", "context"
            ]

            missing = [key for key in required if key not in record]
            if missing:
                raise ValueError(
                    f"Line {line_number} missing fields: {missing}"
                )

            context = record["context"]
            if isinstance(context, str):
                context = [context]

            if not context or not all(
                isinstance(item, str) and item.strip()
                for item in context
            ):
                raise ValueError(
                    f"Invalid retrieval context in {record['id']}"
                )

            record["context"] = context
            records.append(record)

    if not records:
        raise ValueError("No evaluation records found.")

    return records


def load_existing_results():
    existing = {}

    if OUTPUT_FILE.exists():
        with OUTPUT_FILE.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    record = json.loads(line)
                    existing[record["id"]] = record

    return existing


def save_results(results):
    temp_file = OUTPUT_FILE.with_suffix(".tmp")

    with temp_file.open("w", encoding="utf-8") as file:
        for record in results.values():
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    temp_file.replace(OUTPUT_FILE)


def build_metrics(judge):
    return [
        (
            "AnswerRelevancyMetric",
            AnswerRelevancyMetric(
                threshold=THRESHOLD,
                model=judge,
                async_mode=False
            )
        ),
        (
            "FaithfulnessMetric",
            FaithfulnessMetric(
                threshold=THRESHOLD,
                model=judge,
                async_mode=False
            )
        ),
        (
            "Correctness",
            GEval(
                name="Correctness",
                criteria=(
                    "Evaluate whether the actual answer is factually correct "
                    "and complete compared with the expected answer. "
                    "Penalize incorrect claims, missing important information, "
                    "and contradictions. Do not reward irrelevant extra details."
                ),
                evaluation_params=[
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.EXPECTED_OUTPUT
                ],
                threshold=THRESHOLD,
                model=judge,
                async_mode=False
            )
        )
    ]


def main():
    records = load_records()
    saved_results = load_existing_results()

    judge = GeminiModel(
        model="gemini-3.5-flash-lite",
        api_key=__import__("os").getenv("GOOGLE_API_KEY"),
        temperature=0
    )
    metrics = build_metrics(judge)

    print(f"Records: {len(records)}")
    print(f"Metrics: {len(metrics)}")
    print(f"Threshold: {THRESHOLD}")

    for record in records:
        record_id = record["id"]

        if record_id not in saved_results:
            saved_results[record_id] = {
                **record,
                "metrics": {}
            }

        saved = saved_results[record_id]

        test_case = LLMTestCase(
            input=record["question"],
            actual_output=record["actual_answer"],
            expected_output=record["expected_answer"],
            retrieval_context=record["context"]
        )

        for metric_name, metric in metrics:
            if metric_name in saved["metrics"]:
                print(f"SKIP {record_id}: {metric_name} already saved")
                continue

            print(f"Running {record_id}: {metric_name}")

            try:
                metric.measure(test_case)

                saved["metrics"][metric_name] = {
                    "score": metric.score,
                    "passed": metric.success,
                    "reason": metric.reason
                }

                save_results(saved_results)

                print(
                    f"SAVED {metric_name}: "
                    f"score={metric.score}, passed={metric.success}"
                )

            except Exception as error:
                save_results(saved_results)
                print(f"\nFAILED: {record_id} / {metric_name}")
                print(f"Reason: {error}")
                print("Completed results have been preserved.")
                raise

    print("\nEvaluation completed.")
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()



