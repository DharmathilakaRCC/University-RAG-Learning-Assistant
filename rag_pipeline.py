
"""
University AI Learning Assistant
Corrective Retrieval-Augmented Generation Pipeline

Components:
- Qwen3 Embeddings
- ChromaDB
- Cross-Encoder Reranking
- Llama 3.2
- Lecture Selection
- Evidence Relevance Checking
- Partial Evidence Handling
- Grounded Answer Generation
- Source-Based Citations
"""

import re
from pathlib import Path

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder


# ==================================================
# 1. CONFIGURATION
# ==================================================

VECTORSTORE_DIR = "vectorstore"
COLLECTION_NAME = "university_documents"

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2:3b"

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVAL_K = 12
FINAL_K = 5


# ==================================================
# 2. INITIALIZE MODELS
# ==================================================

def initialize_models():

    print("Initializing RAG components...")

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0.1
    )

    print("Loading Cross-Encoder...")

    reranker = CrossEncoder(
        RERANKER_MODEL
    )

    print("Models initialized successfully!")

    return embeddings, llm, reranker


# ==================================================
# 3. CONNECT TO CHROMADB
# ==================================================

def initialize_vectorstore(embeddings):

    if not Path(VECTORSTORE_DIR).exists():

        raise FileNotFoundError(
            "Vector database not found. Run ingest.py first."
        )

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=VECTORSTORE_DIR
    )

    count = vectorstore._collection.count()

    if count == 0:

        raise ValueError(
            "The vector database is empty."
        )

    print(f"Connected to ChromaDB. Total chunks: {count}")

    return vectorstore


# ==================================================
# 4. GET AVAILABLE LECTURE SOURCES
# ==================================================

def get_available_sources(vectorstore):

    collection = vectorstore._collection

    stored_data = collection.get(
        include=["metadatas"]
    )

    sources = set()

    for metadata in stored_data.get("metadatas", []):

        if metadata and metadata.get("source"):

            sources.add(
                Path(metadata["source"]).name
            )

    return sorted(sources)


# ==================================================
# 5. FILTER IRRELEVANT DOCUMENTS
# ==================================================

def filter_irrelevant_documents(documents):

    filtered = []

    closing_phrases = [
        "thank you for your attention",
        "thank you",
        "any questions?",
        "see you next week"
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


# ==================================================
# 6. REMOVE DUPLICATE PAGES
# ==================================================

def remove_duplicates(documents):

    unique_documents = {}

    for doc in documents:

        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "unknown")

        key = (source, page)

        if key not in unique_documents:

            unique_documents[key] = doc

    return list(unique_documents.values())


# ==================================================
# 7. RETRIEVE LECTURE DOCUMENTS
# ==================================================

def retrieve_documents(
    vectorstore,
    question,
    selected_sources=None
):

    print("\nSearching lecture documents...")

    if selected_sources:

        search_filter = {
            "source": {
                "$in": list(selected_sources)
            }
        }

        documents = vectorstore.similarity_search(
            question,
            k=RETRIEVAL_K,
            filter=search_filter
        )

        print(f"Selected lectures: {selected_sources}")

    else:

        documents = vectorstore.similarity_search(
            question,
            k=RETRIEVAL_K
        )

        print("Searching all available lectures.")

    print(f"Retrieved {len(documents)} candidate documents.")

    documents = filter_irrelevant_documents(documents)

    documents = remove_duplicates(documents)

    print(f"After filtering: {len(documents)} documents.")

    return documents


# ==================================================
# 8. CROSS-ENCODER RERANKING
# ==================================================

def rerank_documents(
    reranker,
    question,
    documents
):

    if not documents:

        return []

    print("\nReranking retrieved documents...")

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

    selected = ranked_documents[:FINAL_K]

    print(f"Selected {len(selected)} documents.")

    return selected


# ==================================================
# 9. PREPARE LECTURE CONTEXT
# ==================================================

def prepare_context(ranked_documents):

    context_parts = []

    for index, result in enumerate(
        ranked_documents,
        start=1
    ):

        doc = result["document"]

        source = Path(
            doc.metadata.get("source", "Unknown")
        ).name

        page = doc.metadata.get("page", "Unknown")

        context_parts.append(
            f"""
[EVIDENCE {index}]
[SOURCE: {source}]
[PAGE: {page}]

LECTURE CONTENT:
{doc.page_content}
"""
        )

    return "\n".join(context_parts)


# ==================================================
# 10. CORRECTIVE RAG - EVIDENCE RELEVANCE CHECKER
# ==================================================

def check_evidence_relevance(
    llm,
    question,
    ranked_documents
):

    """
    Evaluates whether retrieved lecture evidence supports
    all, some, or none of the student's question.

    Returns:
        (True, explanation) for SUFFICIENT evidence.
        (True, explanation) for PARTIAL evidence.
        (False, explanation) for INSUFFICIENT evidence.
    """

    if not ranked_documents:

        return (
            False,
            "INSUFFICIENT: No lecture evidence was retrieved."
        )

    evidence_parts = []

    for index, result in enumerate(
        ranked_documents,
        start=1
    ):

        doc = result["document"]

        source = Path(
            doc.metadata.get("source", "Unknown")
        ).name

        page = doc.metadata.get("page", "Unknown")

        evidence_parts.append(
            f"""
EVIDENCE {index}
Source: {source}
Page: {page}

Content:
{doc.page_content}
"""
        )

    evidence_text = "\n".join(evidence_parts)

    grading_prompt = f"""
You are a strict evidence evaluator for a
University AI Learning Assistant.

Your task is to evaluate whether the retrieved
university lecture passages support the student's question.

STUDENT QUESTION:
{question}

RETRIEVED LECTURE EVIDENCE:
{evidence_text}


IMPORTANT EVALUATION PROCESS:

STEP 1: BREAK DOWN THE QUESTION

Identify every individual question or information request.

For example:

Question:
"What are the key components of a Transformer in NLP,
and how much does ChatGPT cost per month?"

There are TWO separate parts:

PART A:
What are the key components of a Transformer in NLP?

PART B:
How much does ChatGPT cost per month?


STEP 2: EVALUATE EACH PART SEPARATELY

For every part, determine whether the retrieved lecture
evidence directly supports an answer.

Accept equivalent meanings, synonyms, abbreviations,
and different wording.

Do not consider a topic supported merely because
the same keywords appear in the evidence.

The actual meaning must support the answer.


STEP 3: SELECT THE CORRECT CLASSIFICATION

SUFFICIENT:

Use SUFFICIENT only when ALL parts of the student's
question are supported by the lecture evidence.

PARTIAL:

Use PARTIAL when AT LEAST ONE part is supported
and AT LEAST ONE other part is unsupported.

IMPORTANT:
If the lecture supports the Transformer components
but does not contain ChatGPT pricing information,
the correct decision is PARTIAL.

Do NOT classify this situation as INSUFFICIENT.

INSUFFICIENT:

Use INSUFFICIENT only when NONE of the student's
question parts are meaningfully supported.

A question with one supported part and one unsupported
part MUST be classified as PARTIAL.


EXAMPLE 1:

Question:
"What are Transformer components, and what is
the monthly price of ChatGPT?"

Evidence:
The lecture explains Transformer components.
It does not discuss ChatGPT subscription prices.

Correct decision:
PARTIAL

Reason:
Transformer components are supported.
ChatGPT subscription pricing is not covered.


EXAMPLE 2:

Question:
"What is tokenization and what is NLP?"

Evidence:
The lecture explains both concepts.

Correct decision:
SUFFICIENT


EXAMPLE 3:

Question:
"What is the weather in Colombo tomorrow?"

Evidence:
The lecture contains information about Transformers
and Natural Language Processing only.

Correct decision:
INSUFFICIENT


FINAL RULES:

1. Evaluate every part separately.
2. Do not use general knowledge to fill missing information.
3. Accept equivalent meanings and terminology.
4. Do not reject relevant evidence because of different wording.
5. Do not classify partially supported questions as insufficient.
6. Base your decision only on the supplied lecture evidence.


OUTPUT FORMAT:

DECISION: SUFFICIENT
REASON: Explain why all question parts are supported.

OR

DECISION: PARTIAL
REASON: Identify the supported and unsupported parts.

OR

DECISION: INSUFFICIENT
REASON: Explain why none of the question is supported.

Return exactly one decision and one reason.
Do not include additional decisions.
"""

    try:

        print("\nChecking evidence relevance...")

        response = llm.invoke(grading_prompt)

        result = response.content.strip()

        print("\nEVIDENCE RELEVANCE CHECK")
        print("=" * 55)
        print(result)

        match = re.search(
            r"^\s*DECISION:\s*(SUFFICIENT|PARTIAL|INSUFFICIENT)\s*$",
            result,
            flags=re.IGNORECASE | re.MULTILINE
        )

        if not match:

            return (
                False,
                "INSUFFICIENT: The evidence checker "
                "could not produce a valid decision."
            )

        decision = match.group(1).upper()

        reason_match = re.search(
            r"^\s*REASON:\s*(.*?)(?=\n\s*DECISION:|\Z)",
            result,
            flags=re.IGNORECASE | re.MULTILINE | re.DOTALL
        )

        if reason_match:

            reason = reason_match.group(1).strip()

        else:

            reason = "No explanation was provided."

        explanation = f"{decision}: {reason}"

        if decision in ["SUFFICIENT", "PARTIAL"]:

            return True, explanation

        return False, explanation

    except Exception as error:

        print("Evidence checking failed:", error)

        return (
            False,
            "INSUFFICIENT: The evidence checking process failed. "
            "Please try again."
        )


# ==================================================
# 11. GENERATE GROUNDED ANSWER WITH CITATIONS
# ==================================================

def generate_answer(
    llm,
    question,
    context
):

    # Build a mapping between evidence numbers
    # and their actual lecture filenames and pages.

    evidence_map = {}

    evidence_pattern = (
        r"\[EVIDENCE (\d+)\]\s*"
        r"\[SOURCE: (.*?)\]\s*"
        r"\[PAGE: (.*?)\]"
    )

    matches = re.findall(
        evidence_pattern,
        context,
        flags=re.IGNORECASE
    )

    for evidence_number, source, page in matches:

        evidence_map[evidence_number] = {
            "source": source.strip(),
            "page": page.strip()
        }

    prompt = f"""
You are a University AI Learning Assistant.

Answer the student's question using ONLY
the university lecture evidence provided below.

STRICT RULES:

1. Use only information supported by the lecture evidence.
2. Never invent facts, explanations, examples or definitions.
3. Do not introduce unsupported outside knowledge.
4. Answer supported parts of the question.
5. Clearly identify information missing from the lectures.
6. Explain concepts in simple, student-friendly language.
7. Do not invent formulas or mathematical values.

IMPORTANT CITATION RULES:

8. Every factual explanation must have a citation.

9. Use the exact source filename and page number
   provided in the evidence.

10. Citations MUST follow this format:

    [Week 3.pdf, Page 10]

11. Do NOT write citations like:
    (Evidence 1, Page 10)
    [Evidence 1]
    (Source 1)

12. Do not invent filenames or page numbers.

13. Place citations immediately after the
    factual statements they support.

14. If multiple sources support a statement,
    include the relevant citations.

15. Do not cite information that is not
    supported by the lecture evidence.

LECTURE EVIDENCE:

{context}

STUDENT QUESTION:

{question}

Provide a clear, accurate and lecture-grounded answer.
"""

    print("\nGenerating answer with Llama 3.2...")

    response = llm.invoke(prompt)

    answer = response.content.strip()

    # ----------------------------------------------
    # POST-PROCESS CITATIONS
    # ----------------------------------------------

    # Convert common evidence-number citations
    # into actual lecture citations.

    def replace_evidence_citation(match):

        evidence_number = match.group(1)

        if evidence_number not in evidence_map:

            return match.group(0)

        source_details = evidence_map[evidence_number]

        source = source_details["source"]
        page = source_details["page"]

        return f"[{source}, Page {page}]"

    answer = re.sub(
        r"(?:\[|\()?Evidence\s+(\d+)"
        r"(?:,\s*Page\s+\S+)?(?:\]|\))?",
        replace_evidence_citation,
        answer,
        flags=re.IGNORECASE
    )

    return answer


# ==================================================
# 12. DISPLAY RETRIEVED SOURCES
# ==================================================

def display_sources(ranked_documents):

    print("\n" + "=" * 60)
    print("RETRIEVED SOURCES")
    print("=" * 60)

    for index, result in enumerate(
        ranked_documents,
        start=1
    ):

        doc = result["document"]

        source = Path(
            doc.metadata.get("source", "Unknown")
        ).name

        page = doc.metadata.get("page", "Unknown")

        print(
            f"{index}. {source} | Page {page} | "
            f"Score: {result['score']:.4f}"
        )


# ==================================================
# 13. COMPLETE RAG QUESTION FUNCTION
# ==================================================

def answer_question(
    question,
    vectorstore,
    reranker,
    llm,
    selected_sources=None
):

    if not question.strip():

        print("Please enter a question.")

        return None

    # STEP 1: RETRIEVE DOCUMENTS

    documents = retrieve_documents(
        vectorstore,
        question,
        selected_sources
    )

    if not documents:

        print("No relevant lecture documents were retrieved.")

        return None

    # STEP 2: RERANK DOCUMENTS

    ranked_documents = rerank_documents(
        reranker,
        question,
        documents
    )

    if not ranked_documents:

        print("No suitable lecture evidence was found.")

        return None

    # STEP 3: CHECK EVIDENCE RELEVANCE

    is_answerable, explanation = check_evidence_relevance(
        llm,
        question,
        ranked_documents
    )

    if not is_answerable:

        print("\nINSUFFICIENT LECTURE EVIDENCE")
        print(explanation)

        return {
            "answer": None,
            "is_sufficient": False,
            "explanation": explanation,
            "sources": ranked_documents
        }

    # STEP 4: PREPARE CONTEXT

    context = prepare_context(ranked_documents)

    # STEP 5: GENERATE GROUNDED ANSWER

    answer = generate_answer(
        llm,
        question,
        context
    )

    print("\nUNIVERSITY RAG ASSISTANT ANSWER")
    print("=" * 60)

    print(answer)

    # STEP 6: DISPLAY SOURCES

    display_sources(ranked_documents)

    return {
        "answer": answer,
        "is_sufficient": True,
        "explanation": explanation,
        "sources": ranked_documents
    }


# ==================================================
# 14. MAIN PROGRAM
# ==================================================

def main():

    print("=" * 60)
    print("UNIVERSITY RAG LEARNING ASSISTANT")
    print("=" * 60)

    try:

        embeddings, llm, reranker = initialize_models()

        vectorstore = initialize_vectorstore(embeddings)

        print("\nAssistant is ready!")
        print("\nType 'exit' to stop.")

        while True:

            question = input(
                "\nAsk your university question: "
            )

            if question.strip().lower() in ["exit", "quit"]:

                print(
                    "Thank you for using the assistant!"
                )

                break

            answer_question(
                question,
                vectorstore,
                reranker,
                llm
            )

    except Exception as error:

        print("\nERROR:")
        print(error)


if __name__ == "__main__":

    main()
