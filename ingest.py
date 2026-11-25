
import pymupdf
import hashlib

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# ==========================================
# CONFIGURATION
# ==========================================

DOCUMENTS_DIR = Path("data/documents")
VECTORSTORE_DIR = "vectorstore"

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
COLLECTION_NAME = "university_documents"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MIN_PAGE_LENGTH = 100


# ==========================================
# INITIALIZE EMBEDDINGS
# ==========================================

def initialize_embeddings():

    return OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )


# ==========================================
# CONNECT TO CHROMADB
# ==========================================

def connect_vectorstore(embeddings=None):

    if embeddings is None:
        embeddings = initialize_embeddings()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=VECTORSTORE_DIR
    )

    return vectorstore


# ==========================================
# 1. LOAD PDF DOCUMENTS FROM DATA FOLDER
# ==========================================

def load_pdf_documents():

    documents = []

    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:

        print("No PDF files found!")

        return documents

    print(f"Found {len(pdf_files)} PDF files.")

    for pdf_path in pdf_files:

        print(f"\nReading: {pdf_path.name}")

        pdf = pymupdf.open(pdf_path)

        try:

            for page_number, page in enumerate(pdf, start=1):

                text = page.get_text("text").strip()

                if len(text) < MIN_PAGE_LENGTH:

                    print(
                        f"Page {page_number}: Skipped "
                        f"({len(text)} characters)"
                    )

                    continue

                document = Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number
                    }
                )

                documents.append(document)

        finally:

            pdf.close()

    print(f"\nTotal pages extracted: {len(documents)}")

    return documents


# ==========================================
# 2. SPLIT DOCUMENTS INTO CHUNKS
# ==========================================

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    print(f"\nTotal chunks created: {len(chunks)}")

    return chunks


# ==========================================
# 3. GENERATE UNIQUE CHUNK IDS
# ==========================================

def generate_chunk_ids(chunks):

    ids = []

    for chunk in chunks:

        content = chunk.page_content

        source = chunk.metadata["source"]

        page = chunk.metadata["page"]

        unique_text = f"{source}_{page}_{content}"

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    return ids


# ==========================================
# 4. REMOVE OLD CHUNKS FOR SELECTED SOURCES
# ==========================================

def remove_existing_sources(vectorstore, source_names):

    if not source_names:
        return 0

    collection = vectorstore._collection

    existing_data = collection.get(
        where={
            "source": {
                "$in": list(source_names)
            }
        },
        include=[]
    )

    existing_ids = existing_data["ids"]

    if existing_ids:

        collection.delete(ids=existing_ids)

        print(
            f"Removed {len(existing_ids)} previous chunks "
            f"from selected PDF sources."
        )

    return len(existing_ids)


# ==========================================
# 5. STORE DOCUMENTS IN CHROMADB
# ==========================================

def store_in_vector_database(chunks):

    if not chunks:
        return 0

    print("\nConnecting to Qwen embedding model...")

    embeddings = initialize_embeddings()

    print("Connecting to ChromaDB...")

    vectorstore = connect_vectorstore(embeddings)

    # Replace only the sources being processed.
    source_names = {
        chunk.metadata["source"]
        for chunk in chunks
    }

    remove_existing_sources(
        vectorstore,
        source_names
    )

    # Generate unique chunk IDs.
    chunk_ids = generate_chunk_ids(chunks)

    # Store new chunks.
    vectorstore.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    total_chunks = vectorstore._collection.count()

    print("\nDocuments stored successfully!")

    print("Total chunks in database:", total_chunks)

    return len(chunks)


# ==========================================
# 6. PROCESS STUDENT-UPLOADED PDFS
# ==========================================

def add_uploaded_pdfs(uploaded_files):

    if not uploaded_files:
        return 0

    documents = []

    for uploaded_file in uploaded_files:

        filename = Path(uploaded_file.name).name

        if not filename.lower().endswith(".pdf"):

            raise ValueError(
                f"{filename} is not a PDF file."
            )

        print(f"\nProcessing uploaded PDF: {filename}")

        try:

            pdf_bytes = uploaded_file.getvalue()

            if not pdf_bytes.startswith(b"%PDF"):

                raise ValueError(
                    "The uploaded file does not appear to be a valid PDF."
                )

            pdf = pymupdf.open(
                stream=pdf_bytes,
                filetype="pdf"
            )

            try:

                for page_number, page in enumerate(pdf, start=1):

                    text = page.get_text("text").strip()

                    if len(text) < MIN_PAGE_LENGTH:

                        print(
                            f"Page {page_number}: Skipped "
                            f"({len(text)} characters)"
                        )

                        continue

                    document = Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": page_number
                        }
                    )

                    documents.append(document)

            finally:

                pdf.close()

        except Exception as error:

            raise ValueError(
                f"Could not process {filename}: {error}"
            ) from error

    if not documents:

        print("No readable PDF content found.")

        return 0

    # Split extracted pages into chunks.
    chunks = split_documents(documents)

    if not chunks:
        return 0

    # Connect to existing ChromaDB.
    print("\nConnecting to Qwen embeddings...")

    embeddings = initialize_embeddings()

    vectorstore = connect_vectorstore(embeddings)

    # Replace only uploaded PDF sources.
    source_names = {
        chunk.metadata["source"]
        for chunk in chunks
    }

    remove_existing_sources(
        vectorstore,
        source_names
    )

    # Generate IDs.
    chunk_ids = generate_chunk_ids(chunks)

    # Store new chunks.
    vectorstore.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    total_chunks = vectorstore._collection.count()

    print("\nUploaded documents processed successfully!")

    print(f"New chunks added: {len(chunks)}")

    print(f"Total chunks in database: {total_chunks}")

    return len(chunks)


# ==========================================
# 7. MAIN INGESTION FUNCTION
# ==========================================

def main():

    print("=" * 60)

    print("UNIVERSITY RAG - DOCUMENT INGESTION")

    print("=" * 60)

    # Load PDFs from the data/documents folder.
    documents = load_pdf_documents()

    if not documents:

        print("\nNo readable PDF content found.")

        return

    # Split documents.
    chunks = split_documents(documents)

    if not chunks:

        print("\nNo text chunks were created.")

        return

    # Store documents.
    store_in_vector_database(chunks)

    print("\n" + "=" * 60)

    print("DOCUMENT INGESTION COMPLETED!")

    print("=" * 60)


# ==========================================
# 8. RUN PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
