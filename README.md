# University AI Learning Assistant

An AI-powered University Learning Assistant built using **Retrieval-Augmented Generation (RAG)**, Large Language Models (LLMs), semantic search and Corrective RAG techniques.

The system allows university students to ask questions about lecture materials and receive context-based answers supported by relevant lecture content and source references.

This project explores how locally hosted AI models and retrieval-based techniques can improve access to university learning resources.

---

## Project Overview

University students often need to search through multiple lecture documents to find information relevant to their studies.

This project aims to simplify that process by developing an AI-powered learning assistant that retrieves relevant information from lecture materials and generates answers using a local Large Language Model.

The system combines:

- Document ingestion and text processing
- Semantic search and vector embeddings
- Vector database storage
- Cross-Encoder reranking
- Retrieval-Augmented Generation
- Evidence relevance checking
- Corrective RAG evaluation

The application is developed using Python and Streamlit, with locally hosted models through Ollama.

## Key Features

### 1. PDF Document Ingestion
- Extracts text from university lecture PDFs.
- Processes and splits documents into smaller text chunks.
- Preserves document source and page metadata.
- Generates embeddings for document chunks.

### 2. Semantic Document Retrieval
- Converts student questions into embeddings.
- Searches for relevant lecture content.
- Retrieves candidate documents using ChromaDB.

### 3. Cross-Encoder Reranking
- Uses a Cross-Encoder model to evaluate query-document relevance.
- Reranks retrieved documents.
- Selects the most relevant evidence for answer generation.

### 4. Retrieval-Augmented Generation (RAG)
- Uses retrieved lecture content as context.
- Generates answers using a locally hosted LLM.
- Grounds responses in available lecture materials.
- Provides supporting document and page references.

### 5. Corrective RAG
- Evaluates the relevance and sufficiency of retrieved evidence.
- Identifies whether a question is fully supported, partially supported or unsupported.
- Uses three evidence classification categories:

| Classification | Description |
|---|---|
| SUFFICIENT | Retrieved evidence supports the question. |
| PARTIAL | Retrieved evidence supports only part of the question. |
| INSUFFICIENT | Retrieved evidence does not adequately support the question. |

### 6. Evaluation Framework
- Evaluates answerable questions.
- Evaluates unanswerable questions.
- Evaluates partial-evidence questions.
- Measures retrieval and classification performance.
- Generates evaluation results in CSV and JSON formats.

---

## System Architecture

The system follows a Retrieval-Augmented Generation workflow.

```text
             Student Question
                    |
                    v
          Question Embedding
                    |
                    v
          Semantic Retrieval
                    |
                    v
               ChromaDB
                    |
                    v
          Retrieved Documents
                    |
                    v
          Cross-Encoder Reranking
                    |
                    v
           Evidence Evaluation
                    |
          +---------+---------+
          |         |         |
          v         v         v
      SUFFICIENT  PARTIAL  INSUFFICIENT
          |         |         |
          v         v         v
       Generate  Generate   No unsupported
        Answer    Answer       answer
          |         |
          +----+----+
               |
               v
        Student Response
```

The evidence checker evaluates retrieved lecture content before the system generates its response.

---

## Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| LangChain | RAG pipeline development |
| Ollama | Local LLM and embedding model integration |
| Llama 3.2 (3B) | Answer generation and evidence checking |
| Qwen3 Embedding (0.6B) | Text embedding generation |
| ChromaDB | Vector database |
| Sentence Transformers | Cross-Encoder reranking |
| PyMuPDF | PDF text extraction |
| Scikit-learn | Evaluation metrics |
| VS Code | Development environment |
| Git and GitHub | Version control and source code management |

---

## Models Used

### Language Model
**Llama 3.2 (3B)**

Used for:
- Generating answers.
- Evaluating retrieved evidence.
- Classifying evidence sufficiency.

### Embedding Model
**Qwen3 Embedding (0.6B)**

Used to:
- Convert lecture text into vector embeddings.
- Convert student questions into embeddings.
- Support semantic document retrieval.

### Reranking Model
**Cross-Encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2`**

Used to:
- Evaluate query-document relevance.
- Rerank retrieved documents.
- Improve the relevance of selected evidence.

---

## Project Structure

```text
University-RAG-Learning-Assistant/
│
├── app.py
├── ingest.py
├── rag_pipeline.py
├── test_models.py
│
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── documents/
│       └── Lecture PDFs (local only)
│
├── vectorstore/
│   └── ChromaDB files (local only)
│
└── evaluation/
    │
    ├── evaluation_dataset.json
    ├── evaluate_retrieval.py
    ├── run_evaluation.py
    ├── validate_dataset.py
    │
    ├── results/
    │   └── Generated evaluation results (local only)
    │
    └── corrective_rag/
        ├── evaluate_corrective_rag.py
        ├── partial_questions.json
        └── results/
            └── Generated evaluation results (local only)
```

### Main Files

| File | Description |
|---|---|
| `app.py` | Streamlit application and user interface |
| `ingest.py` | PDF extraction, text splitting and vector database ingestion |
| `rag_pipeline.py` | Core RAG pipeline, retrieval, reranking and evidence evaluation |
| `test_models.py` | Local model testing |
| `requirements.txt` | Python dependencies |
| `evaluation_dataset.json` | Main evaluation question dataset |
| `evaluate_retrieval.py` | Retrieval evaluation |
| `run_evaluation.py` | Retrieval evaluation execution |
| `validate_dataset.py` | Evaluation dataset validation |
| `evaluate_corrective_rag.py` | Corrective RAG evaluation |
| `partial_questions.json` | Partial-evidence evaluation questions |

---

## Installation and Setup

### Prerequisites

Before running the project, install:

- Python 3.12
- Git
- Ollama
- Visual Studio Code

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL

cd University-RAG-Learning-Assistant
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the actual repository URL.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama Models

Download Ollama:

https://ollama.com/

Pull the required models:

```bash
ollama pull llama3.2:3b
```

```bash
ollama pull qwen3-embedding:0.6b
```

### 5. Add Lecture Documents

Place the permitted lecture PDF files inside:

```text
data/documents/
```

The lecture documents are not included in this public repository.

### 6. Build the Vector Database

Run the document ingestion script:

```bash
python ingest.py
```

This extracts lecture text, splits it into chunks, generates embeddings and stores the documents in ChromaDB.

### 7. Run the Application

```bash
streamlit run app.py
```

The Streamlit application will open in your browser.

---

## Evaluation Framework

The project includes a dedicated evaluation framework to assess document retrieval and Corrective RAG evidence classification.

### Evaluation Categories

| Category | Number of Questions |
|---|---:|
| Answerable | 60 |
| Unanswerable | 5 |
| Partial-evidence | 10 |
| **Total** | **75** |

### Retrieval Evaluation Metrics

- Precision@K
- Recall@K
- Hit Rate@K
- Mean Reciprocal Rank (MRR)

### Classification Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

### Run Retrieval Evaluation

```bash
python evaluation/run_evaluation.py
```

### Run Corrective RAG Evaluation

```bash
python evaluation/corrective_rag/evaluate_corrective_rag.py
```

The evaluation scripts produce detailed CSV and JSON results in their respective results directories.

---

## Development Progress

The project is being developed incrementally.

- [x] Project environment setup
- [x] Streamlit application development
- [x] PDF document ingestion
- [x] Text extraction and chunking
- [x] Qwen embedding integration
- [x] ChromaDB integration
- [x] Semantic document retrieval
- [x] Cross-Encoder reranking
- [x] Evidence relevance checking
- [x] Retrieval evaluation dataset
- [x] Retrieval evaluation framework
- [x] Corrective RAG evaluation dataset
- [x] Corrective RAG evaluation framework
- [ ] Complete Corrective RAG evaluation
- [ ] Analyse and interpret evaluation results
- [ ] Improve evidence classification performance
- [ ] Final system testing and documentation

---

## Future Improvements

Potential future enhancements include:

- Improving partial-evidence detection.
- Optimizing retrieval and reranking performance.
- Improving answer quality and source attribution.
- Expanding the evaluation dataset.
- Adding conversation history.
- Improving the Streamlit user interface.
- Supporting additional document formats.
- Evaluating different embedding models and LLMs.

---

## Repository Information

**Project:** University AI Learning Assistant

**Domain:** Artificial Intelligence / Natural Language Processing

**Main Approach:** Retrieval-Augmented Generation and Corrective RAG

**Development Language:** Python

**Interface:** Streamlit

**Model Runtime:** Ollama

**Version Control:** Git and GitHub

---

## Author

**Chandalee Dharmathilaka**

BSc (Hons) Data Science Undergraduate

GitHub: https://github.com/DharmathilakaRCC

LinkedIn: https://www.linkedin.com/in/chandalee-dharmathilaka-9699642b1

---

*This project is developed as part of university academic work, exploring the application of Large Language Models and Retrieval-Augmented Generation in educational environments.*