# 🎓 University AI Learning Assistant

An AI-powered university learning assistant that uses **Retrieval-Augmented Generation (RAG)** to answer student questions using university lecture materials.

The system retrieves relevant information from lecture documents, reranks candidate passages, evaluates evidence sufficiency using a Corrective RAG approach, and generates answers grounded in the available learning materials.

The application runs locally using Ollama, providing an interactive learning-support environment for university students.

## 📌 Project Overview

The University AI Learning Assistant aims to help university students understand lecture content through a locally running AI assistant.

Unlike a general-purpose chatbot, this application uses uploaded university lecture materials as its knowledge source. It combines embedding-based retrieval, Cross-Encoder reranking and evidence assessment to reduce unsupported responses.

The system follows a Retrieval-Augmented Generation pipeline rather than relying entirely on the language model's pretrained knowledge.

## ✨ Key Features

- **PDF Document Ingestion** – extracts and processes university lecture materials using PyMuPDF.
- **Embedding-Based Retrieval** – uses Qwen3 embeddings and ChromaDB similarity search to retrieve relevant passages.
- **Candidate Filtering** – removes irrelevant and duplicate retrieved passages.
- **Cross-Encoder Reranking** – reorders candidate passages according to their relevance to the question.
- **Corrective RAG Evidence Checking** – classifies retrieved evidence as `SUFFICIENT`, `PARTIAL` or `INSUFFICIENT`.
- **Evidence-Based Answer Generation** – generates responses using retrieved lecture context.
- **Insufficient Evidence Handling** – stops answer generation when the evidence is classified as insufficient.
- **Source Presentation** – displays supporting lecture documents and page information.
- **Local AI Processing** – uses Ollama for local language-model inference and embeddings.
- **Interactive Interface** – provides a Streamlit-based student interface.

## 🏗️ System Architecture

The application consists of two main processes: document ingestion and question answering.

### 1. Document Ingestion

1. University lecture PDFs are uploaded.
2. PyMuPDF extracts the document text.
3. Extracted text is divided into smaller chunks.
4. Qwen3 Embedding generates vector representations.
5. The embeddings and document information are stored in ChromaDB.

### 2. Question Answering

1. The student submits an academic question.
2. The question is converted into an embedding.
3. ChromaDB performs similarity-based retrieval.
4. Up to 12 candidate passages are retrieved.
5. Irrelevant documents and duplicate pages are filtered.
6. A Cross-Encoder reranks the retrieved passages.
7. The top 5 passages are selected.
8. The Corrective RAG evidence checker assesses the available evidence.
9. If evidence is `SUFFICIENT` or `PARTIAL`, the retrieved context is passed to Llama 3.2 3B.
10. If evidence is `INSUFFICIENT`, answer generation is stopped.
11. The application displays the response and supporting sources, or an insufficient-evidence message.

### Architecture Diagram

```mermaid
flowchart TD
    A["University Lecture PDFs"] --> B["Document Ingestion"]
    B --> C["Text Extraction and Chunking"]
    C --> D["Qwen3 Embeddings"]
    D --> E[("ChromaDB Vector Database")]

    F["Student Question"] --> G["Qwen3 Query Embedding"]
    G --> H["ChromaDB Similarity Search"]
    E --> H

    H --> I["Retrieve Up to 12 Candidates"]
    I --> J["Filter Irrelevant and Duplicate Passages"]
    J --> K["Cross-Encoder Reranking"]
    K --> L["Select Top 5 Passages"]
    L --> M["Corrective RAG Evidence Checker"]

    M --> N{"Evidence Classification"}

    N -->|SUFFICIENT| O["Prepare Lecture Context"]
    N -->|PARTIAL| O
    N -->|INSUFFICIENT| P["Stop Answer Generation"]

    O --> Q["Llama 3.2 3B"]
    Q --> R["Generate Grounded Answer"]
    R --> S["Display Answer and Sources"]
    P --> T["Display Insufficient Evidence Message"]
```

For a more detailed architecture, see [`docs/system_architecture.md`](docs/system_architecture.md).

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.12 |
| User Interface | Streamlit |
| Language Model | Llama 3.2 3B |
| Embedding Model | Qwen3 Embedding 0.6B |
| Vector Database | ChromaDB |
| LLM Integration | LangChain |
| Model Runtime | Ollama |
| Document Processing | PyMuPDF |
| Retrieval Method | ChromaDB Similarity Search |
| Reranking | Sentence Transformers Cross-Encoder |
| Evidence Assessment | Corrective RAG |
| Evaluation | Python, pandas and scikit-learn |

## 🤖 Models Used

The application uses the following models:

### 1. Llama 3.2 3B

- Used for generating academic explanations.
- Runs locally through Ollama.
- Receives the retrieved lecture context during answer generation.

Ollama model:

```text
llama3.2:3b
```

### 2. Qwen3 Embedding 0.6B

- Generates embeddings for lecture document chunks.
- Converts student questions into vector representations.
- Supports similarity-based retrieval through ChromaDB.

Ollama model:

```text
qwen3-embedding:0.6b
```

### 3. Cross-Encoder

- Used to rerank retrieved candidate passages.
- Evaluates the relevance between a question and each retrieved passage.

Model:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

The Cross-Encoder is loaded through the Sentence Transformers library, not through Ollama.

## 📂 Project Structure

```text
University RAG Learning Assistant/
│
├── app.py
├── ingest.py
├── rag_pipeline.py
├── test_models.py
├── requirements.txt
├── README.md
│
├── docs/
│   └── system_architecture.md
│
├── screenshots/
│   ├── 01_main_application.png
│   ├── 02_partial_evidence_assessment.png
│   ├── 03_partial_evidence_answer.png
│   ├── 04_partial_evidence_sources.png
│   ├── 05_insufficient_evidence.png
│   ├── 06_retrieval_evaluation_results.png
│   ├── 07_experiment_1_confusion_matrix.png
│   ├── 08_experiment_2_summary.png
│   ├── 09_experiment_2_confusion_matrix.png
│   ├── 10_evaluation_dataset.png
│   ├── 11a_system_architecture.png
│   └── 11b_question_answering.png
│
├── data/
│   └── documents/                 # Private lecture PDFs (not committed)
│
├── vectorstore/                   # Local ChromaDB data (not committed)
│
└── evaluation/
    ├── evaluation_dataset.json
    ├── evaluate_retrieval.py
    ├── run_evaluation.py
    ├── validate_dataset.py
    │
    └── corrective_rag/
        ├── evaluate_corrective_rag.py
        ├── partial_questions.json
        │
        └── experiment_1/
            ├── corrective_rag_results.csv
            └── corrective_rag_summary.json
```

*Note: The structure shows the main project files and the newly committed documentation, evaluation and screenshot files. Local databases, private lecture materials and excluded experiment outputs are not included in the public repository.*

## 🚀 Getting Started

### 1. Prerequisites

Install the following:

- Python 3.12
- Git
- Ollama
- Visual Studio Code (recommended)

### 2. Clone the Repository

```powershell
git clone https://github.com/DharmathilakaRCC/university-rag-assistant.git

cd university-rag-assistant
```

### 3. Create a Virtual Environment

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate the environment again.

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Download the Required Ollama Models

Make sure Ollama is installed and running.

Download the language model:

```powershell
ollama pull llama3.2:3b
```

Download the embedding model:

```powershell
ollama pull qwen3-embedding:0.6b
```

The Cross-Encoder model is downloaded automatically through Sentence Transformers when it is first loaded, provided the required model files are available.

### 6. Add University Lecture Documents

Place authorised university lecture PDF files inside:

```text
data/documents/
```

Private lecture documents are intentionally excluded from the public GitHub repository.

### 7. Process Lecture Documents

Run the ingestion script:

```powershell
python ingest.py
```

This extracts the text, creates document chunks, generates embeddings and stores the processed information in ChromaDB.

### 8. Run the Application

```powershell
streamlit run app.py
```

The application will open in your browser.

## 📊 Evaluation

The Corrective RAG implementation was evaluated using a dataset of **75 questions**:

| Question Category | Number of Questions |
|---|---:|
| Answerable | 60 |
| Partial Evidence | 10 |
| Unanswerable | 5 |
| **Total** | **75** |

Two experiments were conducted to evaluate the evidence classification component.

### Experiment 1 – Baseline

| Evaluation Measure | Result |
|---|---:|
| Total Questions | 75 |
| Eligible for Classification | 71 |
| Valid Classifications | 71 |
| Retrieval Failures | 4 |
| Gold Evidence Retrieval Rate | 94.29% |
| Valid Classification Accuracy | 23.94% |
| End-to-End Accuracy | 22.67% |

Classification performance:

| Question Category | Correct Predictions | Accuracy |
|---|---:|---:|
| Answerable | 4 / 56 | 7.14% |
| Partial Evidence | 9 / 10 | 90.00% |
| Unanswerable | 4 / 5 | 80.00% |

### Experiment 2 – Revised Evidence Checking

The second experiment used a revised evidence-checking prompt and a corrected gold-page annotation for one evaluation question.

| Evaluation Measure | Result |
|---|---:|
| Total Questions | 75 |
| Eligible for Classification | 73 |
| Valid Classifications | 73 |
| Retrieval Failures | 2 |
| Gold Evidence Retrieval Rate | 97.14% |
| Valid Classification Accuracy | 26.03% |
| End-to-End Accuracy | 25.33% |

Classification performance:

| Question Category | Correct Predictions | Accuracy |
|---|---:|---:|
| Answerable | 4 / 58 | 6.90% |
| Partial Evidence | 10 / 10 | 100% |
| Unanswerable | 5 / 5 | 100% |

**Important:** Experiment 2 involved both a revised prompt and a corrected evaluation annotation. Therefore, the observed improvement cannot be attributed solely to the prompt revision.

### Evaluation Interpretation

The experiments demonstrated that the retrieval pipeline could locate annotated supporting evidence for most evaluated questions.

Experiment 2 achieved a gold evidence retrieval rate of 97.14%. However, the evidence checker continued to struggle to distinguish fully sufficient evidence from partially sufficient evidence.

In particular, many answerable questions were classified as `PARTIAL`, indicating that the classifier was overly conservative.

These findings demonstrate that strong retrieval performance does not automatically guarantee accurate evidence classification or correct generated answers.

Further evaluation and calibration are necessary before drawing conclusions about answer quality or real-world educational effectiveness.

## 📸 Application Screenshots

### Main Application

![Main application](screenshots/01_main_application.png)

### Partial Evidence Assessment

![Partial evidence assessment](screenshots/02_partial_evidence_assessment.png)

### Generated Answer

![Partial evidence answer](screenshots/03_partial_evidence_answer.png)

### Supporting Lecture Sources

![Supporting sources](screenshots/04_partial_evidence_sources.png)

### Insufficient Evidence Handling

![Insufficient evidence](screenshots/05_insufficient_evidence.png)

### System Architecture

![System architecture](screenshots/11a_system_architecture.png)

### Question Answering Pipeline

![Question answering pipeline](screenshots/11b_question_answering.png)

Additional evaluation screenshots are available in the [`screenshots`](screenshots/) directory.

## ⚠️ Limitations and Future Improvements

The current implementation has several limitations that provide opportunities for future development:

- Improve the distinction between `SUFFICIENT` and `PARTIAL` evidence.
- Investigate the remaining retrieval failures.
- Expand and diversify the evaluation dataset.
- Evaluate generated answers for factual correctness and faithfulness to lecture sources.
- Improve source attribution and citation presentation.
- Test performance across different lecture formats and document structures.
- Investigate the impact of retrieval and evidence-checking parameters.
- Conduct broader evaluation with additional university learning materials.

## 🔐 Privacy and Responsible Use

The application is designed to process lecture materials locally using Ollama for language-model inference and embedding generation.

Users should only upload documents they are authorised to use.

The following items are intentionally excluded from the public repository:

- Private university lecture PDFs.
- Local ChromaDB vector database files.
- Virtual environment files.
- Credentials and API secrets.
- Local execution logs and temporary files.

The assistant is intended as a supplementary learning-support tool. Students should verify important information against their original lecture materials and official university resources.

## 👩‍💻 Author

**Chandalee Dharmathilaka**

BSc (Hons) Data Science Undergraduate

GitHub: [DharmathilakaRCC](https://github.com/DharmathilakaRCC)

Repository: [University RAG Learning Assistant](https://github.com/DharmathilakaRCC/university-rag-assistant)

---

*Developed as an individual academic project for PUSL3205 – Large Language Models and Generative AI.*
