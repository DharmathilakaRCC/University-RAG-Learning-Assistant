
import sys
import json
import csv
import time

from pathlib import Path
from datetime import datetime
from collections import defaultdict

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
EVALUATION_DIR = PROJECT_DIR / "evaluation"
DATASET_PATH = EVALUATION_DIR / "evaluation_dataset.json"
RESULTS_DIR = EVALUATION_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Allow importing the existing retrieval.py
sys.path.insert(0, str(PROJECT_DIR))

from retrieval import (
    initialize_vectorstore,
    initialize_reranker,
    remove_duplicates,
    quality_filter,
    rerank_documents
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CANDIDATES_PER_QUESTION = 8
EVALUATION_K_VALUES = [3, 5, 8]


# --------------------------------------------------
# LOAD EVALUATION DATASET
# --------------------------------------------------

def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    questions = data.get("questions") if isinstance(data, dict) else data

    if not isinstance(questions, list):
        raise ValueError("Dataset must contain a list of questions.")

    return questions


# --------------------------------------------------
# CHECK WHETHER A RESULT IS RELEVANT
# --------------------------------------------------

def is_relevant(document, expected_source, expected_pages):

    actual_source = Path(
        str(document.metadata.get("source", ""))
    ).name

    expected_source = Path(
        str(expected_source)
    ).name

    actual_page = document.metadata.get("page")

    try:
        actual_page = int(actual_page)
        expected_pages = [int(page) for page in expected_pages]
    except (TypeError, ValueError):
        return False

    return (
        actual_source.lower() == expected_source.lower()
        and actual_page in expected_pages
    )


# --------------------------------------------------
# CALCULATE RETRIEVAL METRICS
# --------------------------------------------------

def calculate_metrics(ranked_results, expected_source, expected_pages):

    relevant_ranks = []

    for rank, result in enumerate(ranked_results, start=1):

        document = result["document"]

        if is_relevant(
            document,
            expected_source,
            expected_pages
        ):
            relevant_ranks.append(rank)

    total_relevant_pages = len(set(expected_pages))

    metrics = {}

    for k in EVALUATION_K_VALUES:

        top_k = ranked_results[:k]

        relevant_found = sum(
            1
            for result in top_k
            if is_relevant(
                result["document"],
                expected_source,
                expected_pages
            )
        )

        precision = relevant_found / k

        recall = (
            relevant_found / total_relevant_pages
            if total_relevant_pages > 0
            else 0
        )

        hit_rate = 1 if relevant_found > 0 else 0

        metrics[f"precision@{k}"] = precision
        metrics[f"recall@{k}"] = recall
        metrics[f"hit_rate@{k}"] = hit_rate

    # Reciprocal rank of the first relevant result
    mrr = (
        1 / relevant_ranks[0]
        if relevant_ranks
        else 0
    )

    metrics["mrr"] = mrr

    return metrics, relevant_ranks


# --------------------------------------------------
# EVALUATE ONE QUESTION
# --------------------------------------------------

def evaluate_question(
    question_data,
    vectorstore,
    reranker
):

    question_id = question_data["question_id"]
    question = question_data["question"]
    answerable = question_data["answerable"]

    print(f"\nEvaluating: {question_id}")
    print("-" * 60)

    start_time = time.perf_counter()

    # 1. Retrieve candidates from ChromaDB
    candidates = vectorstore.similarity_search(
        question,
        k=CANDIDATES_PER_QUESTION
    )

    retrieval_time = time.perf_counter() - start_time

    # 2. Remove duplicate source pages
    candidates = remove_duplicates(candidates)

    # 3. Apply existing quality filter
    candidates = quality_filter(candidates)

    # 4. Cross-Encoder reranking
    rerank_start = time.perf_counter()

    ranked_results = rerank_documents(
        reranker,
        question,
        candidates
    )

    reranking_time = time.perf_counter() - rerank_start

    # 5. Prepare retrieved document details
    retrieved_documents = []

    for rank, result in enumerate(ranked_results, start=1):

        document = result["document"]

        retrieved_documents.append({
            "rank": rank,
            "source": document.metadata.get("source", "unknown"),
            "page": document.metadata.get("page", "unknown"),
            "reranker_score": result["score"],
            "content": document.page_content
        })

    output = {
        "question_id": question_id,
        "question": question,
        "week": question_data["week"],
        "answerable": answerable,
        "retrieval_time_seconds": round(retrieval_time, 4),
        "reranking_time_seconds": round(reranking_time, 4),
        "retrieved_count": len(ranked_results),
        "retrieved_documents": retrieved_documents
    }

    # 6. Calculate metrics only for answerable questions
    if answerable:

        expected_source = question_data["source_document"]
        expected_pages = question_data["source_pages"]

        metrics, relevant_ranks = calculate_metrics(
            ranked_results,
            expected_source,
            expected_pages
        )

        output["expected_source"] = expected_source
        output["expected_pages"] = expected_pages
        output["relevant_ranks"] = relevant_ranks
        output["metrics"] = metrics

        print(
            f"MRR: {metrics['mrr']:.4f} | "
            f"Hit@3: {metrics['hit_rate@3']}"
        )

    else:

        # These questions are outside the indexed lecture corpus.
        output["metrics"] = None
        output["note"] = "Unanswerable from the indexed lecture corpus."

        print("Unanswerable question: retrieval metrics excluded.")

    return output


# --------------------------------------------------
# SAVE DETAILED JSON RESULTS
# --------------------------------------------------

def save_json_results(results, output_path):

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nDetailed results saved: {output_path}")


# --------------------------------------------------
# SAVE SUMMARY CSV
# --------------------------------------------------

def save_summary_csv(results, output_path):

    rows = []

    for result in results:

        if not result["answerable"]:
            continue

        row = {
            "question_id": result["question_id"],
            "week": result["week"],
            "retrieved_count": result["retrieved_count"],
            "retrieval_time_seconds": result["retrieval_time_seconds"],
            "reranking_time_seconds": result["reranking_time_seconds"],
            "mrr": result["metrics"]["mrr"]
        }

        row.update(result["metrics"])

        rows.append(row)

    if not rows:
        print("No answerable questions available for CSV summary.")
        return

    with open(output_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Summary CSV saved: {output_path}")


# --------------------------------------------------
# DISPLAY AGGREGATE RESULTS
# --------------------------------------------------

def display_summary(results):

    answerable_results = [
        result for result in results
        if result["answerable"]
    ]

    unanswerable_results = [
        result for result in results
        if not result["answerable"]
    ]

    print("\n")
    print("=" * 70)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 70)

    print(f"\nTotal questions: {len(results)}")
    print(f"Answerable questions: {len(answerable_results)}")
    print(f"Unanswerable questions: {len(unanswerable_results)}")

    if not answerable_results:
        print("\nNo answerable questions to calculate metrics.")
        return

    print("\nAGGREGATE RETRIEVAL METRICS")
    print("-" * 70)

    metric_names = [
        "precision@3",
        "recall@3",
        "hit_rate@3",
        "precision@5",
        "recall@5",
        "hit_rate@5",
        "precision@8",
        "recall@8",
        "hit_rate@8",
        "mrr"
    ]

    for metric_name in metric_names:

        average = sum(
            result["metrics"][metric_name]
            for result in answerable_results
        ) / len(answerable_results)

        print(f"{metric_name:<15}: {average:.4f}")

    print("\nEVALUATION COMPLETED")
    print("=" * 70)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 70)
    print("UNIVERSITY RAG - RETRIEVAL EVALUATION")
    print("=" * 70)

    # 1. Load questions
    questions = load_dataset()

    print(f"\nLoaded {len(questions)} evaluation questions.")

    # 2. Initialize existing components
    print("\nInitializing vector database...")
    vectorstore = initialize_vectorstore()

    print("\nInitializing Cross-Encoder...")
    reranker = initialize_reranker()

    # 3. Evaluate all questions
    results = []

    for question_data in questions:

        result = evaluate_question(
            question_data,
            vectorstore,
            reranker
        )

        results.append(result)

    # 4. Create timestamped output files
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = RESULTS_DIR / f"retrieval_results_{timestamp}.json"
    csv_path = RESULTS_DIR / f"retrieval_summary_{timestamp}.csv"

    # 5. Save results
    save_json_results(results, json_path)
    save_summary_csv(results, csv_path)

    # 6. Display final summary
    display_summary(results)


if __name__ == "__main__":
    main()
