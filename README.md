# University AI Learning Assistant

An AI-powered university learning assistant that uses **Retrieval-Augmented Generation (RAG)** to answer student questions using university lecture materials.

The system retrieves relevant information from uploaded lecture documents, reranks the retrieved passages, evaluates evidence sufficiency, and generates answers grounded in the available learning materials.

## Project Overview

The University AI Learning Assistant aims to help students understand university lecture content through a locally running AI assistant.

Unlike a general-purpose chatbot, this application uses university learning materials as its knowledge source and is designed to reduce unsupported answers through evidence-based retrieval and checking.

## Key Features

- **PDF document ingestion** – extracts and processes university lecture materials.
- **Semantic search** – retrieves relevant document passages using vector embeddings.
- **Multi-query retrieval** – generates alternative queries to improve retrieval coverage.
- **Cross-Encoder reranking** – reorders retrieved passages according to relevance.
- **Corrective RAG evidence checking** – classifies retrieved evidence as SUFFICIENT, PARTIAL, or INSUFFICIENT.
- **Grounded answer generation** – generates responses using retrieved lecture content.
- **Local AI processing** – uses Ollama models for local language-model inference and embeddings.
- **Streamlit interface** – provides an interactive interface for students.

## System Architecture

```text
University Lecture PDFs
          |
          v
    Document Ingestion
          |
          v
    Text Extraction
          |
          v
     Text Chunking
          |
          v
    Embedding Model
          |
          v
       ChromaDB
          |
          v
      User Query
          |
          v
    Multi-Query Retrieval
          |
          v
   Cross-Encoder Reranking
          |
          v
    Evidence Sufficiency Check
          |
     +----+----------------+
     |         |           |
 SUFFICIENT  PARTIAL   INSUFFICIENT
     |         |           |
     +---------+           |
           |               |
           v               v
     Answer Generation  Refusal / Guidance
           |
           v
      Student Response
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| User interface | Streamlit |
| Language model | Llama 3.2 3B |
| Embedding model | Qwen3 Embedding 0.6B |
| Vector database | ChromaDB |
| LLM integration | LangChain |
| Model runtime | Ollama |
| Document processing | PyMuPDF |
| Retrieval reranking | Cross-Encoder |
| Evaluation | Python, scikit-learn |

## Models

The application uses locally hosted models through Ollama:

- `llama3.2:3b` – response generation.
- `qwen3-embedding:0.6b` – document and query embeddings.
- `cross-encoder/ms-marco-MiniLM-L-6-v2` – retrieval reranking.

## Project Structure

```text
University-RAG-Learning-Assistant/
│
├── app.py
├── ingest.py
├── rag_pipeline.py
├── test_models.py
├── requirements.txt
├── README.md
│
├── data/
│   └── documents/              # Private lecture PDFs (not committed)
│
├── vectorstore/                # Local ChromaDB data (not committed)
│
└── evaluation/
    ├── evaluation_dataset.json
    ├── evaluate_retrieval.py
    ├── run_evaluation.py
    ├── validate_dataset.py
    │
    └── corrective_rag/
        ├── evaluate_corrective_rag.py
        └── partial_questions.json
```

## Getting Started

### 1. Prerequisites

Install the following:

- Python 3.12
- Git
- Ollama
- Visual Studio Code (recommended)

### 2. Clone the repository

```bash
git clone https://github.com/DharmathilakaRCC/University-RAG-Learning-Assistant.git
cd University-RAG-Learning-Assistant
```

### 3. Create a virtual environment

On Windows PowerShell:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, use the following command for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

### 5. Download the required Ollama models

Start Ollama, then run:

```powershell
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

The Cross-Encoder model is downloaded through its model library when first loaded.

### 6. Add lecture documents

Place your authorised lecture PDF files inside:

```text
data/documents/
```

The lecture PDFs and their extracted vector database are intentionally excluded from this public repository.

### 7. Process lecture documents

```powershell
python ingest.py
```

### 8. Run the application

```powershell
streamlit run app.py
```

The application should open in your browser.

## Evaluation

The Corrective RAG implementation was evaluated using a dataset of **75 questions**:

- 60 answerable questions.
- 10 partial-evidence questions.
- 5 unanswerable questions.

### Experiment 2 results

| Evaluation measure | Result |
|---|---:|
| Total questions | 75 |
| Eligible for classification | 73 |
| Valid classifications | 73 |
| Retrieval failures | 2 |
| Gold evidence retrieval rate | 97.14% |
| Valid classification accuracy | 26.03% |
| End-to-end accuracy | 25.33% |

### Classification performance

| Question category | Correct predictions | Accuracy |
|---|---:|---:|
| Answerable | 4 / 58 | 6.90% |
| Partial evidence | 10 / 10 | 100% |
| Unanswerable | 5 / 5 | 100% |

### Interpretation

The experiment achieved a 97.14% gold evidence retrieval rate, indicating that the retrieval pipeline located the annotated supporting evidence for most evaluated questions.

However, the evidence sufficiency classifier struggled to distinguish fully sufficient evidence from partially sufficient evidence. It classified many answerable questions as PARTIAL.

This demonstrates that strong retrieval performance does not automatically guarantee accurate evidence assessment or answer generation. Further calibration and evaluation of the evidence-checking component are required.

## Limitations and Future Improvements

- Improve the distinction between SUFFICIENT and PARTIAL evidence.
- Investigate the remaining retrieval failures.
- Expand and diversify the evaluation dataset.
- Evaluate generated answers for factual correctness and faithfulness to lecture sources.
- Improve source attribution and citation presentation.
- Test performance across different lecture formats and document structures.

## Privacy and Responsible Use

The application is designed to process lecture materials locally using Ollama. Users should only add documents they are authorised to use.

Private lecture PDFs, generated vector databases, credentials and local environment files should not be committed to the public repository.

The system is intended as a learning-support tool. Students should verify important information against their original lecture materials.

## Author

**Chandalee Dharmathilaka**

BSc (Hons) Data Science Undergraduate

GitHub: [DharmathilakaRCC](https://github.com/DharmathilakaRCC)

---

*Developed as an individual academic project for PUSL3205 – Large Language Models and Generative AI.*