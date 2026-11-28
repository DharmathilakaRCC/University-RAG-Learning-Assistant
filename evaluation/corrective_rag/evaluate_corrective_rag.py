
"""
Corrective RAG Evaluation
University AI Learning Assistant

Evaluates:
- Answerable questions
- Unanswerable questions
- Partial-evidence questions

Separates retrieval failures from classification failures.
"""

import json
import csv
import re
import sys

from pathlib import Path

# ==================================================
# 1. PROJECT IMPORT CONFIGURATION
# ==================================================

# Find the main project directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Add the main project directory to Python's import path.
# This allows this script to import rag_pipeline.py.
sys.path.insert(0, str(PROJECT_ROOT))


# ==================================================
# 2. IMPORT LIBRARIES
# ==================================================

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

from rag_pipeline import (
    initialize_models,
    initialize_vectorstore,
    retrieve_documents,
    rerank_documents,
    check_evidence_relevance
)


# ==================================================
# 3. PATH CONFIGURATION
# ==================================================

EVALUATION_DIR = PROJECT_ROOT / "evaluation"

MAIN_DATASET = EVALUATION_DIR / "evaluation_dataset.json"

PARTIAL_DATASET = (
    EVALUATION_DIR
    / "corrective_rag"
    / "partial_questions.json"
)

RESULTS_DIR = (
    EVALUATION_DIR
    / "corrective_rag"
    / "experiment_2"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_CSV = RESULTS_DIR / "corrective_rag_results.csv"

SUMMARY_JSON = RESULTS_DIR / "corrective_rag_summary.json"


# ==================================================
# 4. CLASSIFICATION CONFIGURATION
# ==================================================

LABELS = [
    "SUFFICIENT",
    "PARTIAL",
    "INSUFFICIENT"
]

CATEGORIES = [
    "answerable",
    "unanswerable",
    "partial"
]


# ==================================================
# 5. LOAD DATASETS
# ==================================================

def load_datasets():

    with open(MAIN_DATASET, "r", encoding="utf-8") as file:
        main_data = json.load(file)

    with open(PARTIAL_DATASET, "r", encoding="utf-8") as file:
        partial_data = json.load(file)

    answerable = [
        q for q in main_data
        if q.get("answerable") is True
    ]

    unanswerable = [
        q for q in main_data
        if q.get("answerable") is False
    ]

    print("\nDATASET SUMMARY")
    print("=" * 55)

    print("Answerable questions:", len(answerable))
    print("Unanswerable questions:", len(unanswerable))
    print("Partial questions:", len(partial_data))

    total = (
        len(answerable)
        + len(unanswerable)
        + len(partial_data)
    )

    print("Total questions:", total)

    return answerable, unanswerable, partial_data


# ==================================================
# 6. EXTRACT MODEL DECISION
# ==================================================

def extract_decision(explanation):

    if not explanation:
        return "INVALID"

    patterns = [
        r"^\s*DECISION:\s*(SUFFICIENT|PARTIAL|INSUFFICIENT)\b",
        r"^\s*(SUFFICIENT|PARTIAL|INSUFFICIENT)\s*:"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            explanation,
            flags=re.IGNORECASE | re.MULTILINE
        )

        if match:
            return match.group(1).upper()

    return "INVALID"


# ==================================================
# 7. CHECK GOLD EVIDENCE
# ==================================================

def check_gold_evidence(ranked_documents, question_data):

    """
    Compare retrieved source and page metadata with
    the expected source and pages in the evaluation dataset.

    ingest.py stores page numbers starting from 1.
    Therefore, direct page-number matching is used.

    All expected pages must be retrieved for the question
    to qualify for classification evaluation.
    """

    expected_source = question_data.get("source_document")

    expected_pages = question_data.get("source_pages", [])

    if not expected_source or not expected_pages:

        return {
            "checked": False,
            "complete": False,
            "matched_pages": [],
            "missing_pages": []
        }

    expected_source = Path(expected_source).name

    expected_pages = sorted({
        int(page) for page in expected_pages
    })

    retrieved_pages = set()

    for result in ranked_documents:

        document = result["document"]

        actual_source = Path(
            document.metadata.get("source", "")
        ).name

        actual_page = document.metadata.get("page")

        if actual_source != expected_source:
            continue

        if actual_page is None:
            continue

        try:
            actual_page = int(actual_page)

        except (TypeError, ValueError):
            continue

        retrieved_pages.add(actual_page)

    matched_pages = sorted(
        set(expected_pages) & retrieved_pages
    )

    missing_pages = sorted(
        set(expected_pages) - retrieved_pages
    )

    complete = len(missing_pages) == 0

    return {
        "checked": True,
        "complete": complete,
        "matched_pages": matched_pages,
        "missing_pages": missing_pages
    }


# ==================================================
# 8. EVALUATE ONE QUESTION
# ==================================================

def evaluate_question(
    question_data,
    category,
    expected_decision,
    vectorstore,
    reranker,
    llm
):

    question_id = question_data["question_id"]

    question = question_data["question"]

    print("\n" + "=" * 65)
    print("Question:", question_id)
    print(question)

    result = {
        "question_id": question_id,
        "category": category,
        "question": question,
        "expected_decision": expected_decision,
        "predicted_decision": "NOT_EVALUATED",
        "is_correct": False,
        "retrieval_status": None,
        "retrieved_count": 0,
        "retrieved_pages": "",
        "gold_pages_matched": "",
        "gold_pages_missing": "",
        "answerable_for_classification": False,
        "explanation": ""
    }

    try:

        # ------------------------------------------
        # STEP 1: RETRIEVE DOCUMENTS
        # ------------------------------------------

        documents = retrieve_documents(
            vectorstore,
            question
        )

        if not documents:

            result["retrieval_status"] = "NO_DOCUMENTS"

            result["explanation"] = (
                "No lecture documents were retrieved."
            )

            if category == "unanswerable":

                result["predicted_decision"] = "INSUFFICIENT"

                result["answerable_for_classification"] = True

                result["is_correct"] = (
                    expected_decision == "INSUFFICIENT"
                )

            print("No documents retrieved.")

            return result

        # ------------------------------------------
        # STEP 2: RERANK DOCUMENTS
        # ------------------------------------------

        ranked_documents = rerank_documents(
            reranker,
            question,
            documents
        )

        result["retrieved_count"] = len(ranked_documents)

        page_details = []

        for item in ranked_documents:

            document = item["document"]

            source = Path(
                document.metadata.get("source", "Unknown")
            ).name

            page = document.metadata.get("page", "Unknown")

            page_details.append(
                f"{source}:Page {page}"
            )

        result["retrieved_pages"] = " | ".join(page_details)

        if not ranked_documents:

            result["retrieval_status"] = "NO_RERANKED_DOCUMENTS"

            result["explanation"] = (
                "No documents remained after reranking."
            )

            if category == "unanswerable":

                result["predicted_decision"] = "INSUFFICIENT"

                result["answerable_for_classification"] = True

                result["is_correct"] = (
                    expected_decision == "INSUFFICIENT"
                )

            return result

        # ------------------------------------------
        # STEP 3: VERIFY GOLD EVIDENCE
        # ------------------------------------------

        if category in ["answerable", "partial"]:

            gold_result = check_gold_evidence(
                ranked_documents,
                question_data
            )

            result["gold_pages_matched"] = ", ".join(
                str(page)
                for page in gold_result["matched_pages"]
            )

            result["gold_pages_missing"] = ", ".join(
                str(page)
                for page in gold_result["missing_pages"]
            )

            if not gold_result["checked"]:

                result["retrieval_status"] = "GOLD_METADATA_MISSING"

                result["explanation"] = (
                    "Expected source or page information "
                    "is missing from the evaluation dataset."
                )

                return result

            if gold_result["complete"]:

                result["retrieval_status"] = "GOLD_EVIDENCE_RETRIEVED"

                result["answerable_for_classification"] = True

            else:

                result["retrieval_status"] = "GOLD_EVIDENCE_NOT_RETRIEVED"

                result["answerable_for_classification"] = False

        else:

            result["retrieval_status"] = "UNANSWERABLE_QUESTION"

            result["answerable_for_classification"] = True

        # ------------------------------------------
        # STEP 4: RUN EVIDENCE CHECKER
        # ------------------------------------------

        is_sufficient, explanation = check_evidence_relevance(
            llm,
            question,
            ranked_documents
        )

        result["explanation"] = explanation

        decision = extract_decision(explanation)

        result["predicted_decision"] = decision

        # ------------------------------------------
        # STEP 5: RECORD CLASSIFICATION RESULT
        # ------------------------------------------

        if decision == "INVALID":

            result["retrieval_status"] += "_INVALID_DECISION"

        if result["answerable_for_classification"]:

            result["is_correct"] = (
                decision == expected_decision
            )

        print("Expected:", expected_decision)
        print("Predicted:", decision)
        print("Retrieval:", result["retrieval_status"])
        print("Correct:", result["is_correct"])

    except Exception as error:

        result["predicted_decision"] = "ERROR"

        result["explanation"] = str(error)

        result["retrieval_status"] = "EVALUATION_ERROR"

        result["answerable_for_classification"] = False

        print("ERROR:", error)

    return result


# ==================================================
# 9. SAVE RESULTS TO CSV
# ==================================================

def save_results(results):

    if not results:

        print("No results to save.")

        return

    fieldnames = list(results[0].keys())

    with open(
        RESULTS_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(results)

    print("\nResults saved:", RESULTS_CSV)


# ==================================================
# 10. CALCULATE CLASSIFICATION METRICS
# ==================================================

def calculate_metrics(results):

    # Only questions with sufficient gold evidence
    # (or unanswerable questions) enter classifier metrics.

    eligible = [
        r for r in results
        if r["answerable_for_classification"]
    ]

    valid = [
        r for r in eligible
        if r["predicted_decision"] in LABELS
    ]

    y_true = [
        r["expected_decision"]
        for r in valid
    ]

    y_pred = [
        r["predicted_decision"]
        for r in valid
    ]

    invalid_count = len(eligible) - len(valid)

    correct_count = sum(
        1 for r in valid
        if r["is_correct"]
    )

    eligible_count = len(eligible)

    valid_accuracy = (
        accuracy_score(y_true, y_pred)
        if valid else None
    )

    # Retrieval failures are unsuccessful for this
    # overall end-to-end pipeline metric.

    end_to_end_accuracy = (
        correct_count / len(results)
        if results else None
    )

    if valid:

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=LABELS,
                zero_division=0
            )
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=LABELS
        ).tolist()

        report = classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0,
            output_dict=True
        )

    else:

        precision = [0, 0, 0]
        recall = [0, 0, 0]
        f1 = [0, 0, 0]
        support = [0, 0, 0]

        matrix = [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ]

        report = {}

    # ----------------------------------------------
    # RETRIEVAL FAILURE COUNT
    # ----------------------------------------------

    retrieval_failures = sum(
        1 for r in results
        if (
            r["retrieval_status"] in [
                "GOLD_EVIDENCE_NOT_RETRIEVED",
                "NO_DOCUMENTS",
                "NO_RERANKED_DOCUMENTS",
                "GOLD_METADATA_MISSING",
                "EVALUATION_ERROR"
            ]
            or (
                r["retrieval_status"] is not None
                and r["retrieval_status"].endswith(
                    "_INVALID_DECISION"
                )
            )
        )
    )

    # ----------------------------------------------
    # CATEGORY METRICS
    # ----------------------------------------------

    category_metrics = {}

    for category in CATEGORIES:

        category_results = [
            r for r in eligible
            if r["category"] == category
        ]

        category_correct = sum(
            1 for r in category_results
            if r["is_correct"]
        )

        category_metrics[category] = {
            "eligible_questions": len(category_results),
            "correct_questions": category_correct,
            "accuracy": (
                category_correct / len(category_results)
                if category_results else None
            )
        }

    # ----------------------------------------------
    # GOLD EVIDENCE RETRIEVAL RATE
    # ----------------------------------------------

    evidence_questions = [
        r for r in results
        if r["category"] in ["answerable", "partial"]
    ]

    evidence_retrieved = sum(
        1 for r in evidence_questions
        if r["retrieval_status"] == "GOLD_EVIDENCE_RETRIEVED"
    )

    evidence_retrieval_rate = (
        evidence_retrieved / len(evidence_questions)
        if evidence_questions else None
    )

    # ----------------------------------------------
    # FINAL SUMMARY
    # ----------------------------------------------

    summary = {

        "total_questions": len(results),

        "eligible_for_classification": eligible_count,

        "valid_classifications": len(valid),

        "invalid_or_error_decisions": invalid_count,

        "retrieval_failures": retrieval_failures,

        "gold_evidence_retrieval_rate": evidence_retrieval_rate,

        "valid_classification_accuracy": valid_accuracy,

        "end_to_end_accuracy": end_to_end_accuracy,

        "precision_recall_f1": {

            label: {

                "precision": float(precision[i]),

                "recall": float(recall[i]),

                "f1_score": float(f1[i]),

                "support": int(support[i])

            }

            for i, label in enumerate(LABELS)
        },

        "confusion_matrix": {
            "labels": LABELS,
            "matrix": matrix
        },

        "classification_report": report,

        "category_metrics": category_metrics
    }

    return summary


# ==================================================
# 11. MAIN EVALUATION
# ==================================================

def main():

    print("\nCORRECTIVE RAG EVALUATION")

    print("=" * 65)

    # LOAD DATASETS

    answerable, unanswerable, partial = load_datasets()

    # INITIALIZE MODELS

    print("\nInitializing models...")

    embeddings, llm, reranker = initialize_models()

    vectorstore = initialize_vectorstore(embeddings)

    print("\nModels initialized successfully.")

    # START EVALUATION

    print("\nStarting evaluation...")

    results = []

    # ----------------------------------------------
    # ANSWERABLE QUESTIONS
    # ----------------------------------------------

    print("\n\nEVALUATING ANSWERABLE QUESTIONS")

    for question_data in answerable:

        result = evaluate_question(
            question_data,
            "answerable",
            "SUFFICIENT",
            vectorstore,
            reranker,
            llm
        )

        results.append(result)

    # ----------------------------------------------
    # UNANSWERABLE QUESTIONS
    # ----------------------------------------------

    print("\n\nEVALUATING UNANSWERABLE QUESTIONS")

    for question_data in unanswerable:

        result = evaluate_question(
            question_data,
            "unanswerable",
            "INSUFFICIENT",
            vectorstore,
            reranker,
            llm
        )

        results.append(result)

    # ----------------------------------------------
    # PARTIAL-EVIDENCE QUESTIONS
    # ----------------------------------------------

    print("\n\nEVALUATING PARTIAL-EVIDENCE QUESTIONS")

    for question_data in partial:

        result = evaluate_question(
            question_data,
            "partial",
            "PARTIAL",
            vectorstore,
            reranker,
            llm
        )

        results.append(result)

    # SAVE DETAILED RESULTS

    save_results(results)

    # CALCULATE METRICS

    summary = calculate_metrics(results)

    with open(
        SUMMARY_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # DISPLAY SUMMARY

    print("\n" + "=" * 65)

    print("CORRECTIVE RAG EVALUATION SUMMARY")

    print("=" * 65)

    print(
        "Total questions:",
        summary["total_questions"]
    )

    print(
        "Eligible for classification:",
        summary["eligible_for_classification"]
    )

    print(
        "Valid classifications:",
        summary["valid_classifications"]
    )

    print(
        "Invalid decisions:",
        summary["invalid_or_error_decisions"]
    )

    print(
        "Retrieval failures:",
        summary["retrieval_failures"]
    )

    print(
        "Gold evidence retrieval rate:",
        summary["gold_evidence_retrieval_rate"]
    )

    print(
        "Valid classification accuracy:",
        summary["valid_classification_accuracy"]
    )

    print(
        "End-to-end accuracy:",
        summary["end_to_end_accuracy"]
    )

    print("\nCONFUSION MATRIX")

    print(summary["confusion_matrix"])

    print("\nCATEGORY METRICS")

    for category, metrics in summary["category_metrics"].items():

        print(category.upper(), metrics)

    print("\nEvaluation completed!")

    print("CSV:", RESULTS_CSV)

    print("Summary:", SUMMARY_JSON)


# ==================================================
# 12. RUN PROGRAM
# ==================================================

if __name__ == "__main__":

    main()
