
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


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="University Learning Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 2. DARK ACADEMIC THEME
# ==========================================================

st.markdown("""
<style>

/*=========================================
   GLOBAL DARK MODE
========================================= */

.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #101B2D !important;
    color: #E2E8F0 !important;
}

[data-testid="stHeader"] {
    background-color: #101B2D !important;
    height: 3.5rem !important;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* =========================================
   MAIN HEADINGS AND TEXT
========================================= */

h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 650 !important;
}

p, label, li {
    color: #CBD5E1;
}

/* =========================================
   SIDEBAR
========================================= */

[data-testid="stSidebar"] {
    background-color: #172C49 !important;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stCaption {
    color: #CBD5E1 !important;
}

[data-testid="stSidebar"] hr {
    border-color: #475569 !important;
}

/* Sidebar buttons */

[data-testid="stSidebar"] .stButton > button {
    background-color: #315B85 !important;
    color: #FFFFFF !important;
    border: 1px solid #4776A5 !important;
}

/* Sidebar uploader */

[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background-color: #1E293B !important;
    border: 1px dashed #64748B !important;
    border-radius: 10px;
}

/* =========================================
   INPUT FIELDS
========================================= */

.stTextArea textarea,
.stTextInput input {
    background-color: #334155 !important;
    color: #FFFFFF !important;
    border: 1px solid #64748B !important;
    border-radius: 10px !important;
}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #CBD5E1 !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: #60A5FA !important;
    box-shadow: 0 0 0 1px #60A5FA !important;
}

/* =========================================
   SELECT BOXES
========================================= */

[data-baseweb="select"] > div {
    background-color: #334155 !important;
    color: #FFFFFF !important;
    border-color: #64748B !important;
}

/* Dropdown options */

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #1E293B !important;
}

[data-baseweb="menu"] * {
    color: #FFFFFF !important;
}

/* =========================================
   BUTTONS
========================================= */

.stButton > button {
    background-color: #315B85 !important;
    color: #FFFFFF !important;
    border: 1px solid #4776A5 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1rem;
}

.stButton > button:hover {
    background-color: #4776A5 !important;
    border-color: #8FAECC !important;
}

/* =========================================
   WELCOME AND INFORMATION CARDS
========================================= */

.welcome-panel,
.info-panel,
.answer-panel {
    background-color: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 12px;
    padding: 22px;
}

.welcome-panel {
    border-left: 5px solid #60A5FA !important;
    margin-bottom: 22px;
}

.welcome-title {
    color: #F8FAFC !important;
    font-size: 25px;
    font-weight: 650;
    margin-bottom: 8px;
}

.welcome-description {
    color: #CBD5E1 !important;
    font-size: 15px;
    line-height: 1.6;
}

.info-panel *,
.answer-panel * {
    color: #E2E8F0 !important;
}

/* =========================================
   FILE UPLOADER
========================================= */

[data-testid="stFileUploader"] {
    background-color: #1E293B !important;
    border: 1px dashed #64748B !important;
    border-radius: 10px;
    padding: 12px;
}

[data-testid="stFileUploader"] * {
    color: #E2E8F0 !important;
}

/* =========================================
   EXPANDERS
========================================= */

[data-testid="stExpander"] {
    background-color: #1E293B !important;
    border: 1px solid #475569 !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] * {
    color: #E2E8F0 !important;
}

/* =========================================
   ALERTS
========================================= */

[data-testid="stAlert"] {
    border-radius: 9px !important;
}

/* =========================================
   DIVIDERS AND CAPTIONS
========================================= */

hr {
    border-color: #475569 !important;
}

.stCaption {
    color: #94A3B8 !important;
}

/* =========================================
   FOOTER
========================================= */

.footer-text {
    color: #94A3B8 !important;
    font-size: 12px;
    text-align: center;
}

/* REMOVE STREAMLIT TOP HEADER SPACE */

[data-testid="stHeader"] {
    height: 0px !important;
    min-height: 0px !important;
    background: transparent !important;
}

[data-testid="stMainBlockContainer"]{
    padding-top: 0.5rem !important;
}

.block-container {
    padding-top: 0.5rem !important;
    margin-top: 0 !important;
}

[data-testid="stMainBlockContainer"] {
    padding-top: 0.5rem !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. SESSION STATE
# ==========================================================

if "upload_success" not in st.session_state:
    st.session_state.upload_success = False


# ==========================================================
# 4. INITIALIZE RAG COMPONENTS
# ==========================================================

@st.cache_resource(show_spinner=False)
def load_rag_components():

    embeddings, llm, reranker = initialize_models()

    vectorstore = initialize_vectorstore(embeddings)

    return vectorstore, reranker, llm


# ==========================================================
# 5. LOAD MODELS
# ==========================================================

try:

    with st.spinner("Initializing the learning assistant..."):

        vectorstore, reranker, llm = load_rag_components()

except Exception as error:

    st.error(f"Could not initialize the assistant: {error}")

    st.info(
        "Please check that Ollama is running, the required "
        "models are installed, and the vector database exists."
    )

    st.stop()


# ==========================================================
# 6. SIDEBAR - LECTURE LIBRARY
# ==========================================================

with st.sidebar:

    # SIDEBAR BRANDING

    st.markdown(
    '<div style="padding:8px 0 15px 0;">'
    '<div style="font-size:13px;letter-spacing:2px;color:#94A3B8;">UNIVERSITY PORTAL</div>'
    '<div style="font-size:22px;font-weight:700;color:#F8FAFC;margin-top:7px;">Learning Assistant</div>'
    '<div style="font-size:12px;color:#CBD5E1;margin-top:5px;">Academic Knowledge Centre</div>'
    '</div>',
    unsafe_allow_html=True)

    st.divider()

    # LECTURE MATERIALS

    st.markdown("### Lecture Materials")

    st.caption(
        "Add university lecture documents to your knowledge base."
    )

    uploaded_files = st.file_uploader(
        "Upload lecture PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more university lecture PDF files."
    )

    if uploaded_files:

        st.caption(
            f"{len(uploaded_files)} document(s) selected."
        )

        if st.button(
            "Process Documents",
            type="primary",
            use_container_width=True,
            key="process_documents"
        ):

            with st.spinner("Processing lecture documents..."):

                try:

                    chunks_added = add_uploaded_pdfs(uploaded_files)

                    if chunks_added > 0:

                        st.session_state.upload_success = True

                        st.success(
                            f"{chunks_added} document chunks processed."
                        )

                        st.rerun()

                    else:

                        st.warning(
                            "No readable content was found "
                            "in the uploaded documents."
                        )

                except Exception as error:

                    st.error(
                        f"Document processing failed: {error}"
                    )

    if st.session_state.upload_success:
        st.success("Lecture materials are ready.")

    st.divider()

    # SEARCH PREFERENCES

    st.markdown("### Search Preferences")

    try:

        available_sources = get_available_sources(vectorstore)

        if available_sources:

            selected_sources = st.multiselect(
                "Select lecture documents",
                options=available_sources,
                default=available_sources,
                key="selected_lectures",
                help="Choose which lecture documents the assistant should search."
            )

            st.caption(
                f"{len(selected_sources)} of "
                f"{len(available_sources)} documents selected."
            )

            if st.button(
                "Select All Documents",
                use_container_width=True,
                key="select_all_documents"
            ):

                st.session_state.selected_lectures = available_sources
                st.rerun()

        else:

            selected_sources = []

            st.info(
                "No lecture documents found. Upload PDFs to get started."
            )

    except Exception as error:

        selected_sources = []

        st.error(
            f"Could not load lecture documents: {error}"
        )

    st.divider()

    # SYSTEM INFORMATION

    st.markdown("### System Information")

    st.caption("Document processing: PyMuPDF")
    st.caption("Embedding model: Qwen3 0.6B")
    st.caption("Vector database: ChromaDB")
    st.caption("Retrieval: Similarity-based search")
    st.caption("Reranking: Cross-Encoder")
    st.caption("Evidence checking: Corrective RAG")
    st.caption("Language model: Llama 3.2 3B")

    st.divider()

    st.caption("Supported format: PDF")
    st.caption("University AI Learning Assistant")


# ==========================================================
# 7. MAIN APPLICATION HEADER
# ==========================================================

st.markdown(
    '<div style="margin-bottom:8px;">'
    '<div style="font-size:12px;'
    'color:#94A3B8;'
    'letter-spacing:1.5px;'
    'font-weight:600;">'
    'EDUCATION | LEARNING SUPPORT'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================================
# 8. WELCOME PANEL
# ==========================================================

st.markdown(
    '<div class="welcome-panel">'
    '<div class="welcome-title">Welcome to your learning space</div>'
    '<div class="welcome-description">'
    'Explore your university lecture materials, ask academic questions '
    'and receive explanations supported by relevant lecture evidence.'
    '</div></div>',
    unsafe_allow_html=True
)


# ==========================================================
# 9. INFORMATION CARDS
# ==========================================================

col1, col2 = st.columns(2)

with col1:

    st.markdown(
    '<div class="info-panel">'
    '<div style="font-size:12px;color:#94A3B8;">LEARNING RESOURCE</div>'
    '<div style="font-size:19px;font-weight:650;color:#F8FAFC;margin-top:5px;">Lecture-based learning</div>'
    '<div style="font-size:13px;color:#CBD5E1;margin-top:5px;">Answers grounded in your uploaded materials.</div>'
    '</div>',
    unsafe_allow_html=True
)

with col2:

    st.markdown(
    '<div class="info-panel">'
    '<div style="font-size:12px;color:#94A3B8;">RESPONSE APPROACH</div>'
    '<div style="font-size:19px;font-weight:650;color:#F8FAFC;margin-top:5px;">Evidence-supported answers</div>'
    '<div style="font-size:13px;color:#CBD5E1;margin-top:5px;">Retrieved sources are checked before generation.</div>'
    '</div>',
    unsafe_allow_html=True
)


st.divider()


# ==========================================================
# 10. QUESTION INPUT
# ==========================================================

st.header("Ask an Academic Question")

st.write(
    "Enter a question related to your selected university "
    "lecture materials."
)

question = st.text_area(
    "Your question",
    placeholder=(
        "Example: What is tokenization in Natural Language Processing?"
    ),
    height=110,
    key="student_question"
)


# ==========================================================
# 11. GENERATE ANSWER
# ==========================================================

if st.button(
    "Submit Question",
    type="primary",
    use_container_width=True,
    key="generate_answer"
):

    if not question.strip():

        st.warning(
            "Please enter a question before continuing."
        )

    elif not selected_sources:

        st.warning(
            "Please select at least one lecture document."
        )

    else:

        with st.spinner(
            "Searching your selected lecture materials..."
        ):

            try:

                # STEP 1: RETRIEVAL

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

                # STEP 2: CROSS-ENCODER RERANKING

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

                # STEP 3: EVIDENCE CHECKING

                with st.spinner(
                    "Evaluating the retrieved lecture evidence..."
                ):

                    is_sufficient, explanation = (
                        check_evidence_relevance(
                            llm,
                            question,
                            ranked_documents
                        )
                    )

                st.divider()

                st.header("Evidence Assessment")

                # INSUFFICIENT EVIDENCE

                if not is_sufficient:

                    st.error("Insufficient lecture evidence")

                    st.write(explanation)

                    st.info(
                        "Answer generation has been stopped because "
                        "the retrieved lecture evidence is insufficient."
                    )

                    st.caption(
                        "Try rephrasing your question or selecting "
                        "different lecture materials."
                    )

                    st.stop()

                # PARTIAL EVIDENCE

                if explanation.startswith("PARTIAL:"):

                    st.warning("Partially supported evidence")

                    st.write(explanation)

                    st.info(
                        "The answer will cover supported information "
                        "and identify information missing from the lectures."
                    )

                # SUFFICIENT EVIDENCE

                else:

                    st.success(
                        "Relevant lecture evidence identified."
                    )

                    st.write(explanation)

                # STEP 4: PREPARE CONTEXT

                context = prepare_context(ranked_documents)

                # STEP 5: GENERATE ANSWER

                with st.spinner(
                    "Preparing your lecture-based explanation..."
                ):

                    answer = generate_answer(
                        llm,
                        question,
                        context
                    )

                # STEP 6: DISPLAY ANSWER

                st.divider()

                st.header("Academic Explanation")

                with st.container(border=True):

                    st.markdown(answer)

                # STEP 7: DISPLAY SOURCES

                st.divider()

                st.header("Supporting Lecture Sources")

                st.caption(
                    "The following passages were retrieved and "
                    "reranked to support the generated explanation."
                )

                for index, result in enumerate(
                    ranked_documents,
                    start=1
                ):

                    doc = result["document"]

                    source = Path(
                        doc.metadata.get("source", "Unknown")
                    ).name

                    page = doc.metadata.get("page", "Unknown")

                    score = result["score"]

                    with st.expander(
                        f"Source {index} | {source} | Page {page}"
                    ):

                        st.markdown(f"**Document:** {source}")

                        st.markdown(f"**Page:** {page}")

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


