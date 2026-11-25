
import json
from pathlib import Path
from collections import Counter

# Dataset location
DATASET_PATH = Path(__file__).parent / "evaluation_dataset.json"

EXPECTED_TOTAL = 65
EXPECTED_PER_WEEK = 10
EXPECTED_UNANSWERABLE = 5

REQUIRED_FIELDS = [
    "question_id",
    "week",
    "question",
    "expected_answer",
    "source_document",
    "source_pages",
    "question_type",
    "difficulty",
    "answerable",
]


def main():
    print("\nEVALUATION DATASET VALIDATION")
    print("=" * 45)

    # 1. Check whether the file exists
    if not DATASET_PATH.exists():
        print("ERROR: evaluation_dataset.json was not found.")
        return

    # 2. Load JSON
    try:
        with open(DATASET_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as error:
        print(f"JSON ERROR: {error}")
        return

    # Support either a list or {"questions": [...]}
    questions = data.get("questions") if isinstance(data, dict) else data

    if not isinstance(questions, list):
        print("ERROR: Dataset must be a list of questions.")
        return

    errors = []
    warnings = []

    print(f"Total questions found: {len(questions)}")

    # 3. Check total question count
    if len(questions) != EXPECTED_TOTAL:
        errors.append(
            f"Expected {EXPECTED_TOTAL} questions, found {len(questions)}."
        )

    # 4. Check required fields and question IDs
    question_ids = []
    week_counts = Counter()
    answerable_count = 0
    unanswerable_count = 0

    for index, item in enumerate(questions, start=1):
        if not isinstance(item, dict):
            errors.append(f"Question {index} is not a JSON object.")
            continue

        missing = [field for field in REQUIRED_FIELDS if field not in item]

        if missing:
            errors.append(
                f"Question {index}: missing fields {missing}"
            )
            continue

        question_id = item["question_id"]
        question_ids.append(question_id)

        if not item["question"]:
            errors.append(f"{question_id}: question text is empty.")

        if item["answerable"] is True:
            answerable_count += 1

            week = str(item["week"]).strip().lower()
            week_counts[week] += 1

            if not item["expected_answer"]:
                errors.append(f"{question_id}: expected answer is missing.")

            if not item["source_document"]:
                errors.append(f"{question_id}: source document is missing.")

            if not isinstance(item["source_pages"], list) or not item["source_pages"]:
                errors.append(f"{question_id}: source pages are missing.")

        elif item["answerable"] is False:
            unanswerable_count += 1

            if item["expected_answer"] is not None:
                warnings.append(
                    f"{question_id}: unanswerable question has an expected answer."
                )

            if item["source_document"] is not None:
                warnings.append(
                    f"{question_id}: unanswerable question has a source document."
                )

            if item["source_pages"] not in (None, []):
                warnings.append(
                    f"{question_id}: unanswerable question has source pages."
                )

        else:
            errors.append(
                f"{question_id}: answerable must be true or false."
            )

    # 5. Check duplicate IDs
    duplicates = [
        question_id
        for question_id, count in Counter(question_ids).items()
        if count > 1
    ]

    if duplicates:
        errors.append(f"Duplicate question IDs: {duplicates}")

    # 6. Check answerable/unanswerable totals
    print(f"Answerable questions: {answerable_count}")
    print(f"Unanswerable questions: {unanswerable_count}")

    if unanswerable_count != EXPECTED_UNANSWERABLE:
        errors.append(
            f"Expected {EXPECTED_UNANSWERABLE} unanswerable questions, "
            f"found {unanswerable_count}."
        )

    if answerable_count != EXPECTED_TOTAL - EXPECTED_UNANSWERABLE:
        errors.append(
            "Unexpected number of answerable questions."
        )

    # 7. Check weekly distribution
    print("\nWEEKLY QUESTION DISTRIBUTION")

    for week, count in sorted(week_counts.items()):
        print(f"{week}: {count}")

        if count != EXPECTED_PER_WEEK:
            errors.append(
                f"{week}: expected {EXPECTED_PER_WEEK} questions, found {count}."
            )

    # 8. Final report
    print("\n" + "=" * 45)

    for warning in warnings:
        print("WARNING:", warning)

    if errors:
        print("\nVALIDATION FAILED")
        for error in errors:
            print("ERROR:", error)
    else:
        print("\nVALIDATION PASSED")
        print("The dataset structure and expected counts are valid.")

    print("=" * 45)


if __name__ == "__main__":
    main()
