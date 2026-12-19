import json
from pathlib import Path
import statistics
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
GRAPHS = REPORTS / "graphs"

RETRIEVAL_FILE = REPORTS / "retrieval_evaluation.json"
RERANKING_FILE = REPORTS / "reranking_evaluation.json"
STRUCTURED_FILE = REPORTS / "structured_evaluation.json"

DASHBOARD_FILE = REPORTS / "evaluation_dashboard.md"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing evaluation report: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def percentage(value):
    return f"{value * 100:.2f}%"


def metric_table(metrics):
    lines = [
        "| Method | Precision@5 | Recall@5 | MRR@5 | Hit@5 | NDCG@5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for method, values in metrics.items():
        lines.append(
            f"| {method} "
            f"| {percentage(values['precision_at_5'])} "
            f"| {percentage(values['recall_at_5'])} "
            f"| {percentage(values['mrr_at_5'])} "
            f"| {percentage(values['hit_at_5'])} "
            f"| {percentage(values['ndcg_at_5'])} |"
        )

    return "\n".join(lines)


def save_retrieval_comparison(data):
    metrics = data["overall_metrics"]
    methods = list(metrics.keys())
    metric_names = [
        ("precision_at_5", "Precision@5"),
        ("recall_at_5", "Recall@5"),
        ("mrr_at_5", "MRR@5"),
        ("ndcg_at_5", "NDCG@5"),
    ]

    x = list(range(len(methods)))
    width = 0.19

    plt.figure(figsize=(13, 6))

    for index, (key, label) in enumerate(metric_names):
        values = [metrics[m][key] for m in methods]
        positions = [v + (index - 1.5) * width for v in x]

        plt.bar(positions, values, width, label=label)

    plt.xticks(x, methods, rotation=15, ha="right")
    plt.ylabel("Score")
    plt.ylim(0, 1.08)
    plt.title("Overall Retrieval Performance")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(GRAPHS / "retrieval_comparison.png", dpi=160)
    plt.close()


def save_category_performance(data):
    categories = data["category_metrics"]
    metric_names = [
        ("precision_at_5", "Precision@5"),
        ("recall_at_5", "Recall@5"),
        ("mrr_at_5", "MRR@5"),
        ("ndcg_at_5", "NDCG@5"),
    ]

    fig, axes = plt.subplots(1, len(categories), figsize=(15, 5))

    if len(categories) == 1:
        axes = [axes]

    for ax, (category, methods) in zip(axes, categories.items()):
        method_names = list(methods.keys())
        x = list(range(len(method_names)))
        width = 0.19

        for index, (key, label) in enumerate(metric_names):
            values = [methods[m][key] for m in method_names]
            positions = [v + (index - 1.5) * width for v in x]
            ax.bar(positions, values, width, label=label)

        ax.set_title(category.title())
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.08)
        ax.set_xticks(x)
        ax.set_xticklabels(method_names, rotation=65, ha="right")
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4)
    fig.suptitle("Retrieval Performance by Query Category", y=1.05)
    fig.tight_layout()

    plt.savefig(GRAPHS / "category_performance.png",
                dpi=160, bbox_inches="tight")
    plt.close()


def save_reranking_comparison(data):
    metrics = data["overall_metrics"]
    methods = list(metrics.keys())

    metric_names = [
        ("precision_at_5", "Precision@5"),
        ("recall_at_5", "Recall@5"),
        ("mrr_at_5", "MRR@5"),
        ("ndcg_at_5", "NDCG@5"),
    ]

    x = list(range(len(metric_names)))
    width = 0.34

    plt.figure(figsize=(10, 6))

    for index, method in enumerate(methods):
        values = [metrics[method][key] for key, _ in metric_names]
        positions = [v + (index - 0.5) * width for v in x]
        plt.bar(positions, values, width, label=method)

    plt.xticks(x, [label for _, label in metric_names])
    plt.ylabel("Score")
    plt.ylim(0, 1.08)
    plt.title("RRF vs CrossEncoder Reranking")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(GRAPHS / "reranking_comparison.png", dpi=160)
    plt.close()


def save_reranking_latency(data):
    latency = data["latency"]

    plt.figure(figsize=(7, 5))
    plt.bar(
        ["Average CrossEncoder reranking"],
        [latency["average_milliseconds"]],
    )
    plt.ylabel("Milliseconds")
    plt.title("Average Reranking Latency")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(GRAPHS / "reranking_latency.png", dpi=160)
    plt.close()


def save_retrieval_latency(data):
    methods = list(data["overall_metrics"].keys())
    results = data["query_results"]

    averages = {}

    for method in methods:
        values = []

        for query in results:
            method_result = query.get("methods", {}).get(method, {})
            latency = method_result.get("latency_seconds")

            if latency is not None:
                values.append(latency * 1000)

        averages[method] = statistics.mean(values) if values else 0

    plt.figure(figsize=(10, 5))
    plt.bar(list(averages.keys()), list(averages.values()))
    plt.ylabel("Average milliseconds per query")
    plt.title("Average Retrieval Latency by Method")
    plt.xticks(rotation=15, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(GRAPHS / "retrieval_latency.png", dpi=160)
    plt.close()

    return averages


def build_dashboard(retrieval, reranking, structured, retrieval_latency):
    lines = []

    lines.extend([
        "# Kanpur Restaurant RAG Chatbot — Evaluation Dashboard",
        "",
        "> Automatically generated from the retrieval and reranking JSON reports.",
        "",
        "## 1. Evaluation overview",
        "",
        f"- Dataset: `{Path(retrieval['dataset']).name}`",
        f"- Restaurant records indexed: 10",
        f"- Total golden dataset cases: {retrieval['total_dataset_cases']}",
        f"- Retrieval queries evaluated: {retrieval['evaluated_cases']}",
        f"- Structured cases excluded from retrieval evaluation: "
        f"{len(retrieval['excluded_structured_cases'])}",
        f"- Retrieval top K: {retrieval['top_k']}",
        f"- RRF candidate K: {retrieval['candidate_k']}",
        f"- Reranking queries evaluated: {reranking['evaluated_cases']}",
        f"- Structured-search tests: {structured['total_tests']}",
        f"- Structured-search passed: {structured['passed']}",
        f"- Structured-search accuracy: {structured['accuracy_percent']:.2f}%",
        f"- Reranker: `{reranking['reranker_model']}`",
        "",
        "## 2. Overall retrieval performance",
        "",
        metric_table(retrieval["overall_metrics"]),
        "",
        "![Overall retrieval comparison](graphs/retrieval_comparison.png)",
        "",
        "## 3. Category-wise retrieval performance",
        "",
    ])

    for category, methods in retrieval["category_metrics"].items():
        lines.extend([
            f"### {category.title()} queries",
            "",
            metric_table(methods),
            "",
        ])

    lines.extend([
        "![Category performance](graphs/category_performance.png)",
        "",
        "## 4. Reranking evaluation",
        "",
        metric_table(reranking["overall_metrics"]),
        "",
        "![Reranking comparison](graphs/reranking_comparison.png)",
        "",
        f"- Queries where ranking changed: "
        f"{reranking['ranking_changed_queries']} / "
        f"{reranking['evaluated_cases']}",
        f"- Average reranking latency: "
        f"{reranking['latency']['average_milliseconds']:.2f} ms",
        f"- Total measured reranking time: "
        f"{reranking['latency']['total_seconds']:.3f} seconds",
        "",
        "![Reranking latency](graphs/reranking_latency.png)",
        "",
        "## 5. Retrieval latency",
        "",
        "| Retrieval method | Average latency per query |",
        "|---|---:|",
    ])

    for method, milliseconds in retrieval_latency.items():
        lines.append(f"| {method} | {milliseconds:.3f} ms |")

    lines.extend([
        "",
        "![Retrieval latency](graphs/retrieval_latency.png)",
        "",
        "## 6. Query-level retrieval results",
        "",
        "The following table shows the expected restaurant count and the "
        "top retrieved results for each method.",
        "",
        "| Query | Category | Expected count | Method | Retrieved restaurants |",
        "|---|---|---:|---|---|",
    ])

    for query in retrieval["query_results"]:
        for method, result in query["methods"].items():
            retrieved = ", ".join(result["retrieved"])
            lines.append(
                f"| {query['query']} "
                f"| {query['category']} "
                f"| {len(query['expected'])} "
                f"| {method} "
                f"| {retrieved} |"
            )

    lines.extend([
        "",
        "## 7. Structured-search evaluation",
        "",
        f"- Total tests: {structured['total_tests']}",
        f"- Passed: {structured['passed']}",
        f"- Failed: {structured['failed']}",
        f"- Exact-match accuracy: {structured['accuracy_percent']:.2f}%",
        f"- Formatting checks passed: {structured['formatting_passed']} / {structured['total_tests']}",
        f"- Average precision: {structured['average_precision']:.4f}",
        f"- Average recall: {structured['average_recall']:.4f}",
        "",
        "| Query | Expected type | Actual type | Expected count | Actual count | Precision | Recall | Formatting | Status |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ])

    for test in structured["test_results"]:
        lines.append(
            f"| {test['query']} "
            f"| {test['expected_type']} "
            f"| {test['actual_type'] or 'None'} "
            f"| {len(test['expected'])} "
            f"| {len(test['actual'])} "
            f"| {test['precision']:.2f} "
            f"| {test['recall']:.2f} "
            f"| {'PASS' if test['formatting_ok'] else 'FAIL'} "
            f"| {test['status']} |"
        )

    lines.extend([
        "",
        "Structured evaluation checks deterministic routing, exact result matching and formatting.",
        "",
        "## 8. Metric definitions",
        "",
        "- **Precision@5:** Fraction of the top five retrieved results "
        "that are relevant.",
        "- **Recall@5:** Fraction of all expected relevant restaurants "
        "retrieved in the top five.",
        "- **MRR@5:** Reciprocal rank of the first relevant result, "
        "averaged across queries.",
        "- **Hit@5:** Whether at least one relevant restaurant appears "
        "in the top five.",
        "- **NDCG@5:** Ranking quality that rewards relevant results "
        "appearing higher in the result list.",
        "",
        "## 8. Interpretation",
        "",
        "- BM25 and RRF outperform the standalone FAISS methods on "
        "several retrieval metrics in this evaluation.",
        "- RRF combines semantic and keyword retrieval rankings.",
        "- CrossEncoder reranking improves the aggregate MRR and NDCG "
        "in the dedicated reranking evaluation.",
        "- Location queries achieve full recall in the current test set "
        "with BM25, RRF and CrossEncoder.",
        "- Retrieval latency and reranking latency measure different "
        "stages and should not be added or compared as if they were "
        "the same operation.",
        "",
        "## 9. Limitations",
        "",
        "1. The dataset contains only 10 restaurant records.",
        "2. Retrieval evaluation covers 14 queries; six structured "
        "cases are excluded from that retrieval comparison.",
        "3. The results depend on the current golden dataset and its "
        "relevance labels.",
        "4. These metrics evaluate retrieval and ranking, not the factual "
        "correctness of the final Groq-generated response.",
        "5. The CrossEncoder results do not prove performance will "
        "generalize to larger restaurant collections or unseen queries.",
        "6. A high MRR or NDCG does not guarantee that every expected "
        "restaurant was retrieved; examine precision and recall too.",
        "7. Pytest unit-test coverage has not yet been established.",
        "",
        "## 10. Reproducing this dashboard",
        "",
        "Run the retrieval and reranking evaluations, then execute:",
        "",
        "```powershell",
        "python -m evals.retrieval_eval",
        "python -m evals.reranking_eval",
        "python evaluate_structured.py",
        "python -m evals.generate_dashboard",
        "```",
        "",
        "---",
        "",
        "*Generated by `evals/generate_dashboard.py`.*",
    ])

    DASHBOARD_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    GRAPHS.mkdir(parents=True, exist_ok=True)

    print("Loading evaluation reports...")
    retrieval = load_json(RETRIEVAL_FILE)
    reranking = load_json(RERANKING_FILE)
    structured = load_json(STRUCTURED_FILE)

    print("Generating graphs...")
    save_retrieval_comparison(retrieval)
    save_category_performance(retrieval)
    save_reranking_comparison(reranking)
    save_reranking_latency(reranking)
    retrieval_latency = save_retrieval_latency(retrieval)

    print("Generating Markdown dashboard...")
    build_dashboard(retrieval, reranking, structured, retrieval_latency)

    print("\nDashboard generation completed.")
    print("Dashboard:", DASHBOARD_FILE)
    print("Graphs:", GRAPHS)
    print("Retrieval queries:", retrieval["evaluated_cases"])
    print("Reranking queries:", reranking["evaluated_cases"])
    print("Structured tests:", structured["total_tests"])
    print("Structured accuracy:", structured["accuracy_percent"], "%")


if __name__ == "__main__":
    main()
