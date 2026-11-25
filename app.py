
import streamlit as st
from pathlib import Path

from ingest import add_uploaded_pdfs

from rag_pipeline import (
    initialize_models,
    initialize_vectorstore,
    get_available_sources,
    retrieve_documents,
    rerank_documents,
    prepare_context,
    generate_answer,
    check_evidence_relevance
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="University AI Learning Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. DARK MODE STYLING
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #E5E7EB;
}

[data-testid="stAppViewContainer"] {
    background-color: #0B1120;
}

[data-testid="stHeader"] {
    background-color: #0B1120;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #E5E7EB !important;
}

h1, h2, h3 {
    color: #C4B5FD !important;
}

p, label, li, .stMarkdown {
    color: #E5E7EB;
}

.stTextArea textarea {
    background-color: #1E293B !important;
    color: #FFFFFF !important;
    border: 1px solid #6366F1 !important;
    border-radius: 10px !important;
}

.stTextArea textarea::placeholder {
    color: #94A3B8 !important;
}

.stButton button {
    background-color: #6366F1 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

.stButton button:hover {
    background-color: #8B5CF6 !important;
}

[data-testid="stAlert"] {
    border-radius: 10px !important;
}

[data-testid="stExpander"] {
    background-color: #1E293B !important;
    border: 1px solid #475569 !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploader"] {
    background-color: #1E293B;
    border: 1px dashed #6366F1;
    border-radius: 12px;
    padding: 12px;
}

hr {
    border-color: #334155 !important;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. SESSION STATE
# ==================================================

if "upload_success" not in st.session_state:
    st.session_state.upload_success = False


# ==================================================
# 4. INITIALIZE RAG COMPONENTS
# ==================================================

@st.cache_resource(show_spinner=False)
def load_rag_components():

    embeddings, llm, reranker = initialize_models()

    vectorstore = initialize_vectorstore(embeddings)

    return vectorstore, reranker, llm


# ==================================================
# 5. APPLICATION HEADER
# ==================================================

st.title("🎓 University AI Learning Assistant")

st.write(
    "Your personal university learning assistant. "
    "Upload lecture materials and ask questions "
    "to receive answers supported by lecture sources."
)

st.divider()


# ==================================================
# 6. LOAD MODELS
# ==================================================

try:

    with st.spinner(
        "Loading AI models and connecting to ChromaDB..."
    ):

        vectorstore, reranker, llm = load_rag_components()

    st.success("AI Assistant is ready!")

except Exception as error:

    st.error(
        f"Could not initialize the assistant: {error}"
    )

    st.info(
        "Check that Ollama is running, the required "
        "models are installed, and the vector database exists."
    )

    st.stop()


# ==================================================
# 7. LEFT SIDEBAR - LECTURE LIBRARY
# ==================================================

with st.sidebar:

    st.title("📚 Lecture Library")

    st.write(
        "Upload university lecture PDFs and select "
        "which materials the assistant should search."
    )

    st.divider()

    # ----------------------------------------------
    # PDF UPLOAD
    # ----------------------------------------------

    st.subheader("📄 Upload Materials")

    uploaded_files = st.file_uploader(
        "Choose lecture PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more university lecture PDFs."
    )

    if uploaded_files:

        st.info(
            f"{len(uploaded_files)} PDF file(s) selected."
        )

        if st.button(
            "📥 Process Documents",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Processing PDFs and updating ChromaDB..."
            ):

                try:

                    chunks_added = add_uploaded_pdfs(
                        uploaded_files
                    )

                    if chunks_added > 0:

                        st.session_state.upload_success = True

                        st.success(
                            f"Successfully processed "
                            f"{chunks_added} chunks!"
                        )

                        st.rerun()

                    else:

                        st.warning(
                            "No readable content was found "
                            "in the uploaded PDFs."
                        )

                except Exception as error:

                    st.error(
                        f"Document processing failed: {error}"
                    )

    if st.session_state.upload_success:

        st.success("Lecture materials are ready!")

    st.divider()

    # ----------------------------------------------
    # LECTURE SELECTION
    # ----------------------------------------------

    st.subheader("📖 Select Lecture Materials")

    try:

        available_sources = get_available_sources(vectorstore)

        if available_sources:

            selected_sources = st.multiselect(
                "Choose lectures to search:",
                options=available_sources,
                default=available_sources,
                key="selected_lectures",
                help=(
                    "All lectures are selected by default. "
                    "Deselect lectures you do not want to search."
                )
            )

            st.caption(
                f"{len(selected_sources)} of "
                f"{len(available_sources)} lectures selected."
            )

            if st.button(
                "Select All Lectures",
                use_container_width=True
            ):

                st.session_state.selected_lectures = (
                    available_sources
                )

                st.rerun()

        else:

            selected_sources = []

            st.warning(
                "No lecture documents found in ChromaDB."
            )

    except Exception as error:

        selected_sources = []

        st.error(
            f"Could not load lecture list: {error}"
        )

    st.divider()

    # ----------------------------------------------
    # ABOUT THE SYSTEM
    # ----------------------------------------------

    st.subheader("About the System")

    st.caption("📄 PDF document processing")
    st.caption("🧠 Qwen3 Embeddings")
    st.caption("🗄️ ChromaDB Vector Database")
    st.caption("🔎 Cross-Encoder Reranking")
    st.caption("🛡️ Evidence Relevance Checking")
    st.caption("🤖 Llama 3.2 Answer Generation")

    st.divider()

    st.caption("Supported format: PDF")
    st.caption("University AI Learning Assistant")


# ==================================================
# 8. MAIN CHAT INTERFACE
# ==================================================

st.header("💬 Ask a Question")

st.write(
    "Ask anything related to your selected "
    "university lecture materials."
)

question = st.text_area(
    "Enter your question:",
    placeholder="Example: What is tokenization in NLP?",
    height=110,
    key="student_question"
)


# ==================================================
# 9. GENERATE ANSWER
# ==================================================

if st.button(
    "✨ Generate Answer",
    type="primary"
):

    if not question.strip():

        st.warning("Please enter a question first.")

    elif not selected_sources:

        st.warning("Please select at least one lecture PDF.")

    else:

        with st.spinner("Searching lecture materials..."):

            try:

                # ----------------------------------
                # STEP 1: DOCUMENT RETRIEVAL
                # ----------------------------------

                documents = retrieve_documents(
                    vectorstore,
                    question,
                    selected_sources
                )

                if not documents:

                    st.warning(
                        "No lecture passages were retrieved "
                        "from the selected materials."
                    )

                    st.stop()

                # ----------------------------------
                # STEP 2: CROSS-ENCODER RERANKING
                # ----------------------------------

                ranked_documents = rerank_documents(
                    reranker,
                    question,
                    documents
                )

                if not ranked_documents:

                    st.warning(
                        "No suitable lecture evidence was found."
                    )

                    st.stop()

                # ----------------------------------
                # STEP 3: CORRECTIVE RAG
                # EVIDENCE RELEVANCE CHECK
                # ----------------------------------

                with st.spinner(
                    "Checking whether the lecture evidence "
                    "supports your question..."
                ):

                    is_sufficient, explanation = (
                        check_evidence_relevance(
                            llm,
                            question,
                            ranked_documents
                        )
                    )

                st.divider()

                st.subheader("🛡️ Evidence Relevance Check")

                # ----------------------------------
                # INSUFFICIENT EVIDENCE
                # ----------------------------------

                if not is_sufficient:

                    st.error(
                        "Insufficient Lecture Evidence"
                    )

                    st.write(explanation)

                    st.info(
                        "The assistant has stopped answer "
                        "generation because the retrieved "
                        "lecture evidence is insufficient."
                    )

                    st.caption(
                        "Try rephrasing your question or "
                        "selecting different lecture materials."
                    )

                    st.stop()

                # ----------------------------------
                # PARTIAL OR SUFFICIENT EVIDENCE
                # ----------------------------------

                if explanation.startswith("PARTIAL:"):

                    st.warning(
                        "Partially Supported Lecture Evidence"
                    )

                    st.write(explanation)

                    st.info(
                        "The assistant will answer the supported "
                        "parts and identify information missing "
                        "from the lectures."
                    )

                else:

                    st.success(
                        "Relevant lecture evidence found!"
                    )

                    st.write(explanation)

                # ----------------------------------
                # STEP 4: PREPARE CONTEXT
                # ----------------------------------

                context = prepare_context(
                    ranked_documents
                )

                # ----------------------------------
                # STEP 5: GENERATE ANSWER
                # ----------------------------------

                with st.spinner(
                    "Generating your lecture-based answer..."
                ):

                    answer = generate_answer(
                        llm,
                        question,
                        context
                    )

                # ----------------------------------
                # STEP 6: DISPLAY ANSWER
                # ----------------------------------

                st.divider()

                st.subheader("✨ Generated Answer")

                st.markdown(answer)

                # ----------------------------------
                # STEP 7: DISPLAY SOURCES
                # ----------------------------------

                st.divider()

                st.subheader("📚 Retrieved Lecture Sources")

                st.write(
                    "These passages were retrieved and "
                    "reranked to support the answer."
                )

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

                    score = result["score"]

                    with st.expander(
                        f"Source {index}: {source} | Page {page}"
                    ):

                        st.markdown(
                            f"**Document:** {source}"
                        )

                        st.markdown(
                            f"**Page:** {page}"
                        )

                        st.markdown(
                            f"**Reranking score:** {score:.4f}"
                        )

                        st.divider()

                        st.write(doc.page_content)

            except Exception as error:

                st.error(
                    f"An error occurred while generating "
                    f"the answer: {error}"
                )


# ==================================================
# 10. FOOTER
# ==================================================

st.divider()

st.caption(
    "University AI Learning Assistant | "
    "Powered by Corrective Retrieval-Augmented Generation | "
    "Llama 3.2 + Qwen3 + ChromaDB"
)
