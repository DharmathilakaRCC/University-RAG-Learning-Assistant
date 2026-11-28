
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
- Grounded Answer Generation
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
            "Vector database not found. "
            "Run ingest.py first."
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

    print(
        f"Connected to ChromaDB. Total chunks: {count}"
    )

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

        source = doc.metadata.get(
            "source",
            "unknown"
        )

        page = doc.metadata.get(
            "page",
            "unknown"
        )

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

        print(
            f"Selected lectures: {selected_sources}"
        )

    else:

        documents = vectorstore.similarity_search(
            question,
            k=RETRIEVAL_K
        )

        print("Searching all available lectures.")

    print(
        f"Retrieved {len(documents)} candidate documents."
    )

    documents = filter_irrelevant_documents(
        documents
    )

    documents = remove_duplicates(
        documents
    )

    print(
        f"After filtering: {len(documents)} documents."
    )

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

    print(
        f"Selected {len(selected)} documents."
    )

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
            doc.metadata.get(
                "source",
                "Unknown"
            )
        ).name

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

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
    Evaluates whether retrieved lecture evidence
    supports all, some, or none of the student's question.

    Returns:
        (True, explanation) for SUFFICIENT evidence.
        (True, explanation) for PARTIAL evidence.
        (False, explanation) for INSUFFICIENT evidence.

    PARTIAL evidence is allowed to continue to answer
    generation so supported parts can be answered.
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
You are an evidence evaluator for a University AI Learning Assistant.

Your task is to determine whether the retrieved university lecture
passages contain enough information to answer the student's actual question.

STUDENT QUESTION:
{question}

RETRIEVED LECTURE EVIDENCE:
{evidence_text}

EVALUATION INSTRUCTIONS:

STEP 1: UNDERSTAND THE QUESTION

Identify the specific information the student is requesting.

Break the question into separate parts only when it genuinely asks
for multiple independent pieces of information.

Do not invent additional requirements, subquestions, or details
that the student did not request.

STEP 2: ASSESS THE EVIDENCE

Evaluate whether the retrieved lecture passages provide relevant
information that answers each requested part.

Apply these rules:

- Accept equivalent meanings, synonyms, abbreviations,
  and different wording.
- Consider information across ALL retrieved passages together.
- A relevant explanation does not need to use exactly the same
  words as the question.
- A general question can be answered by a sufficiently relevant
  general explanation.
- Do not demand additional examples, applications, advantages,
  disadvantages, or technical details unless the student asks for them.
- Do not assume information that is not supported by the passages.
- Do not use general knowledge to fill gaps.
- Do not treat keyword overlap alone as evidence of support.
- Do not reject evidence simply because it explains a concept
  using different terminology.

STEP 3: CLASSIFY THE EVIDENCE

SUFFICIENT:

Choose SUFFICIENT when the retrieved lecture evidence adequately
answers all the information requested in the question.

The evidence does not need to contain every possible detail
about the topic. It only needs to address what the student asked.

PARTIAL:

Choose PARTIAL when the evidence adequately answers at least
one requested part but does not adequately answer another part.

Clearly identify which parts are supported and which are missing.

INSUFFICIENT:

Choose INSUFFICIENT when none of the requested information
can be meaningfully answered using the retrieved lecture evidence.

Irrelevant passages and keyword matches do not count as support.

STEP 4: CHECK YOUR DECISION

Before selecting a classification, verify:

1. Did I understand what the student actually asked?
2. Did I consider all retrieved evidence together?
3. Did I avoid adding requirements that were not requested?
4. Does the evidence genuinely support the answer?
5. Have I selected the correct classification?

EXAMPLES:

Example 1:

Question:
"What is a Transformer?"

Evidence:
The lecture explains the Transformer architecture and its purpose.

Decision:
SUFFICIENT

Reason:
The lecture provides a relevant explanation of the Transformer.

Example 2:

Question:
"What are the Transformer components, and what is the monthly price of ChatGPT?"

Evidence:
The lecture explains Transformer components but does not discuss
ChatGPT pricing.

Decision:
PARTIAL

Reason:
Transformer components are supported, but ChatGPT pricing is not covered.

Example 3:

Question:
"What is the weather in Colombo tomorrow?"

Evidence:
The lecture discusses Transformers and Natural Language Processing.

Decision:
INSUFFICIENT

Reason:
The retrieved lecture evidence does not address the requested weather information.

FINAL REQUIREMENTS:

- Evaluate the actual question, not an expanded version of it.
- Use only the supplied lecture evidence.
- Consider all retrieved passages together.
- Be consistent and objective.
- Never invent missing information.
- Never classify a genuinely partially supported question as INSUFFICIENT.

OUTPUT FORMAT:

DECISION: SUFFICIENT
REASON: Briefly explain how the evidence supports the requested information.

OR

DECISION: PARTIAL
REASON: Identify the supported and unsupported information.

OR

DECISION: INSUFFICIENT
REASON: Explain why the retrieved evidence does not support the requested information.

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
# 11. GENERATE GROUNDED ANSWER
# ==================================================

def generate_answer(
    llm,
    question,
    context
):

    prompt = f"""
You are a University AI Learning Assistant.

Answer the student's question using ONLY
the university lecture evidence below.

STRICT RULES:

1. Use only information supported by the evidence.
2. Never invent facts or examples.
3. Do not introduce unsupported outside knowledge.
4. If the evidence does not contain enough
   information, clearly explain what is missing.
5. If only part of the question is supported,
   answer that part and identify the unsupported part.
6. Do not invent formulas or mathematical values.
7. Explain concepts in simple student-friendly language.

CITATION RULES:

8. Support factual claims with citations.
9. Use the actual source filename and page number.
10. Use this citation format:

    [Week 1.pdf, Page 14]

11. Never use EVIDENCE numbers as final citations.
12. Never invent source filenames or page numbers.

LECTURE EVIDENCE:

{context}

STUDENT QUESTION:

{question}

Provide a clear, accurate and lecture-grounded answer.
"""

    print(
        "\nGenerating answer with Llama 3.2..."
    )

    response = llm.invoke(prompt)

    return response.content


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
            doc.metadata.get(
                "source",
                "Unknown"
            )
        ).name

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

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

    # Step 1: Retrieve documents.

    documents = retrieve_documents(
        vectorstore,
        question,
        selected_sources
    )

    if not documents:

        print(
            "No relevant lecture documents were retrieved."
        )

        return None

    # Step 2: Rerank retrieved documents.

    ranked_documents = rerank_documents(
        reranker,
        question,
        documents
    )

    if not ranked_documents:

        print(
            "No suitable lecture evidence was found."
        )

        return None

    # Step 3: Corrective RAG evidence check.

    is_sufficient, explanation = (
        check_evidence_relevance(
            llm,
            question,
            ranked_documents
        )
    )

    if not is_sufficient:

        print("\nINSUFFICIENT LECTURE EVIDENCE")
        print(explanation)

        return {
            "answer": None,
            "is_sufficient": False,
            "explanation": explanation,
            "sources": ranked_documents
        }

    # Step 4: Prepare context.

    context = prepare_context(
        ranked_documents
    )

    # Step 5: Generate grounded answer.

    answer = generate_answer(
        llm,
        question,
        context
    )

    print("\nUNIVERSITY RAG ASSISTANT ANSWER")
    print("=" * 60)

    print(answer)

    # Step 6: Display sources.

    display_sources(
        ranked_documents
    )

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

        embeddings, llm, reranker = (
            initialize_models()
        )

        vectorstore = initialize_vectorstore(
            embeddings
        )

        print("\nAssistant is ready!")

        print("\nType 'exit' to stop.")

        while True:

            question = input(
                "\nAsk your university question: "
            )

            if question.strip().lower() in [
                "exit",
                "quit"
            ]:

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
