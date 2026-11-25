
import json
import csv
from pathlib import Path
from collections import defaultdict

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_DIR / "evaluation" / "evaluation_dataset.json"
RESULTS_DIR = PROJECT_DIR / "evaluation" / "results"
VECTORSTORE_DIR = PROJECT_DIR / "vectorstore"

COLLECTION_NAME = "university_documents"

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVAL_K = 12
FINAL_K = 5

K_VALUES = [1, 3, 5]


# --------------------------------------------------
# LOAD EVALUATION DATASET
# --------------------------------------------------

def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    questions = data.get("questions") if isinstance(data, dict) else data

    if not isinstance(questions, list):
        raise ValueError("Evaluation dataset must contain a list of questions.")

    print(f"Loaded {len(questions)} evaluation questions.")

    return questions


# --------------------------------------------------
# INITIALIZE MODELS
# --------------------------------------------------

def initialize_models():

    print("\nInitializing Qwen embeddings...")

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    print("Loading Cross-Encoder...")

    reranker = CrossEncoder(RERANKER_MODEL)

    print("Models initialized successfully!")

    return embeddings, reranker


# --------------------------------------------------
# CONNECT TO VECTOR DATABASE
# --------------------------------------------------

def initialize_vectorstore(embeddings):

    if not VECTORSTORE_DIR.exists():
        raise FileNotFoundError("Vector database directory not found.")

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTORSTORE_DIR)
    )

    count = vectorstore._collection.count()

    if count == 0:
        raise ValueError("Vector database is empty.")

    print(f"Connected to ChromaDB. Documents: {count}")

    return vectorstore


# --------------------------------------------------
# FILTER IRRELEVANT DOCUMENTS
# --------------------------------------------------

def filter_irrelevant_documents(documents):

    filtered = []

    closing_phrases = [
        "thank you for your attention",
        "thank you",
        "any questions?",
        "see you next week",
    ]

    for doc in documents:

        content = doc.page_content.strip().lower()

        is_closing_slide = (
            len(content) < 600
            and any(
                phrase in content
                for phrase in closing_phrases
            )
        )

        if not is_closing_slide:
            filtered.append(doc)

    return filtered


# --------------------------------------------------
# REMOVE DUPLICATE PAGES
# --------------------------------------------------

def remove_duplicates(documents):

    unique_documents = {}

    for doc in documents:

        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "unknown")

        key = (source, page)

        if key not in unique_documents:
            unique_documents[key] = doc

    return list(unique_documents.values())


# --------------------------------------------------
# RETRIEVE DOCUMENTS
# --------------------------------------------------

def retrieve_documents(vectorstore, question):

    documents = vectorstore.similarity_search(
        question,
        k=RETRIEVAL_K
    )

    documents = filter_irrelevant_documents(documents)

    documents = remove_duplicates(documents)

    return documents


# --------------------------------------------------
# CROSS-ENCODER RERANKING
# --------------------------------------------------

def rerank_documents(reranker, question, documents):

    if not documents:
        return []

    pairs = [
        [question, doc.page_content]
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    ranked_documents = []

    for doc, score in zip(documents, scores):

        ranked_documents.append({
            "document": doc,
            "score": float(score)
        })

    ranked_documents.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return ranked_documents[:FINAL_K]


# --------------------------------------------------
# EXTRACT SOURCE INFORMATION
# --------------------------------------------------

def get_source_information(doc):

    source = Path(
        doc.metadata.get("source", "unknown")
    ).name

    page = doc.metadata.get("page")

    if page is not None:
        page = int(page)

    return source, page


# --------------------------------------------------
# CHECK DOCUMENT RELEVANCE
# --------------------------------------------------

def is_relevant(doc, question_data):

    retrieved_source, retrieved_page = get_source_information(doc)

    expected_source = Path(
        question_data["source_document"]
    ).name

    expected_pages = [
        int(page)
        for page in question_data["source_pages"]
    ]

    return (
        retrieved_source == expected_source
        and retrieved_page in expected_pages
    )


# --------------------------------------------------
# CALCULATE RETRIEVAL METRICS
# --------------------------------------------------

def calculate_metrics(ranked_results, question_data):

    relevant_ranks = []

    for rank, result in enumerate(ranked_results, start=1):

        doc = result["document"]

        if is_relevant(doc, question_data):
            relevant_ranks.append(rank)

    total_relevant_pages = len(set(
        int(page)
        for page in question_data["source_pages"]
    ))

    metrics = {}

    for k in K_VALUES:

        retrieved_at_k = ranked_results[:k]

        relevant_at_k = sum(
            1
            for result in retrieved_at_k
            if is_relevant(result["document"], question_data)
        )

        precision = (
            relevant_at_k / len(retrieved_at_k)
            if retrieved_at_k else 0
        )

        recall = (
            relevant_at_k / total_relevant_pages
            if total_relevant_pages else 0
        )

        hit_rate = 1 if relevant_at_k > 0 else 0

        metrics[f"precision@{k}"] = precision
        metrics[f"recall@{k}"] = recall
        metrics[f"hit_rate@{k}"] = hit_rate

    # Mean Reciprocal Rank
    metrics["mrr"] = (
        1 / relevant_ranks[0]
        if relevant_ranks else 0
    )

    return metrics, relevant_ranks


# --------------------------------------------------
# EVALUATE ALL QUESTIONS
# --------------------------------------------------

def evaluate_dataset(questions, vectorstore, reranker):

    results = []
    unanswerable_results = []

    answerable_questions = [
        q for q in questions
        if q.get("answerable") is True
    ]

    unanswerable_questions = [
        q for q in questions
        if q.get("answerable") is False
    ]

    print("\nSTARTING RETRIEVAL EVALUATION")
    print("=" * 60)

    for index, question_data in enumerate(
        answerable_questions, start=1
    ):

        question_id = question_data["question_id"]
        question = question_data["question"]

        print(
            f"\n[{index}/{len(answerable_questions)}] "
            f"Evaluating {question_id}"
        )

        documents = retrieve_documents(
            vectorstore,
            question
        )

        ranked_results = rerank_documents(
            reranker,
            question,
            documents
        )

        metrics, relevant_ranks = calculate_metrics(
            ranked_results,
            question_data
        )

        retrieved_pages = []

        for result in ranked_results:

            source, page = get_source_information(
                result["document"]
            )

            retrieved_pages.append(
                f"{source}:Page {page}"
            )

        row = {
            "question_id": question_id,
            "week": question_data["week"],
            "question": question,
            "expected_source": question_data["source_document"],
            "expected_pages": ",".join(
                map(str, question_data["source_pages"])
            ),
            "retrieved_pages": " | ".join(retrieved_pages),
            "relevant_ranks": ",".join(
                map(str, relevant_ranks)
            ),
            "num_relevant_retrieved": len(relevant_ranks),
            **metrics
        }

        results.append(row)

        print(
            f"Hit Rate@5: {metrics['hit_rate@5']:.2f} | "
            f"MRR: {metrics['mrr']:.3f}"
        )

    # Evaluate unanswerable questions separately.
    # These results measure retrieval behaviour, NOT
    # whether the generated answer correctly abstains.

    print("\nEVALUATING UNANSWERABLE QUESTIONS")

    for question_data in unanswerable_questions:

        documents = retrieve_documents(
            vectorstore,
            question_data["question"]
        )

        ranked_results = rerank_documents(
            reranker,
            question_data["question"],
            documents
        )

        unanswerable_results.append({
            "question_id": question_data["question_id"],
            "question": question_data["question"],
            "retrieved_count": len(ranked_results),
            "retrieved_pages": " | ".join(
                f"{get_source_information(r['document'])[0]}:"
                f"Page {get_source_information(r['document'])[1]}"
                for r in ranked_results
            )
        })

        print(
            f"{question_data['question_id']}: "
            f"{len(ranked_results)} pages retrieved"
        )

    return results, unanswerable_results


# --------------------------------------------------
# SAVE RESULTS TO CSV
# --------------------------------------------------

def save_results(results, unanswerable_results):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if results:

        with open(
            RESULTS_DIR / "retrieval_results.csv",
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

    if unanswerable_results:

        with open(
            RESULTS_DIR / "unanswerable_results.csv",
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=unanswerable_results[0].keys()
            )

            writer.writeheader()
            writer.writerows(unanswerable_results)

    print("\nResults saved successfully!")


# --------------------------------------------------
# GENERATE SUMMARY
# --------------------------------------------------

def generate_summary(results):

    if not results:
        raise ValueError("No answerable evaluation results found.")

    metric_names = [
        "precision@1", "precision@3", "precision@5",
        "recall@1", "recall@3", "recall@5",
        "hit_rate@1", "hit_rate@3", "hit_rate@5",
        "mrr"
    ]

    summary = {
        "total_answerable_questions": len(results),
        "metrics": {}
    }

    for metric in metric_names:

        average = sum(
            row[metric] for row in results
        ) / len(results)

        summary["metrics"][metric] = round(
            average, 4
        )

    with open(
        RESULTS_DIR / "evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 60)

    for metric, value in summary["metrics"].items():
        print(f"{metric}: {value:.4f}")

    print("=" * 60)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    questions = load_dataset()

    embeddings, reranker = initialize_models()

    vectorstore = initialize_vectorstore(embeddings)

    results, unanswerable_results = evaluate_dataset(
        questions,
        vectorstore,
        reranker
    )

    save_results(
        results,
        unanswerable_results
    )

    generate_summary(results)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
