
import ollama

# TEST 1: Generate an answer using Llama

print("TEST 1: Llama 3.2")

response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "user",
            "content": (
                "Explain Retrieval-Augmented Generation (RAG), "
                "the AI technique that retrieves information from "
                "documents before generating an answer. "
                "Do not explain real-time graphics."
            )
        }
    ]
)

print(response["message"]["content"])


# TEST 2: Generate an embedding using Qwen

print("\nTEST 2: Qwen3 Embedding")

embedding_response = ollama.embed(
    model="qwen3-embedding:0.6b",
    input="What is Retrieval-Augmented Generation?"
)

embedding = embedding_response["embeddings"][0]

print("Embedding generated successfully!")
print("Vector dimensions:", len(embedding))
print("First 5 values:", embedding[:5])
