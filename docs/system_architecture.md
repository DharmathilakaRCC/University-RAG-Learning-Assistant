
# University AI Learning Assistant
## Corrective Retrieval-Augmented Generation Architecture

```mermaid
flowchart LR
    A["Student submits academic question"] --> B["Streamlit application"]
    B --> C["Qwen3 Embedding 0.6B"]
    C --> D["ChromaDB similarity search"]
    D --> E["Retrieve up to 12 candidate passages"]
    E --> F["Filter irrelevant documents and duplicate pages"]
    F --> G["Cross-Encoder reranking"]
    G --> H["Select top 5 passages"]
    H --> I["Corrective RAG evidence checker"]

    I --> J{"Evidence classification"}

    J -->|SUFFICIENT| K["Prepare lecture context"]
    J -->|PARTIAL| K
    J -->|INSUFFICIENT| L["Stop answer generation"]

    K --> M["Llama 3.2 3B"]
    M --> N["Generate grounded academic answer"]
    N --> O["Display answer and supporting sources"]
    L --> P["Display insufficient-evidence message"]

    O --> Q["Student interface"]
    P --> Q

    R["University lecture PDFs"] --> S["Document ingestion and chunking"]
    S --> T["Qwen3 Embeddings"]
    T --> U[("ChromaDB vector database")]
    U --> D
```
