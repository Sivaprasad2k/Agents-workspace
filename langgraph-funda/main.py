import os
from pathlib import Path

from dotenv import load_dotenv

from llama_index.core import (
    Settings,
    StorageContext,
    load_index_from_storage,
)

from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Gemini API key is missing.")

os.environ["GOOGLE_API_KEY"] = api_key
os.environ.pop("GEMINI_API_KEY", None)



Settings.llm = GoogleGenAI(
    model="gemini-3.5-flash-lite",
    temperature=0.1,
)

Settings.embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
)

def load_index():

    if not STORAGE_DIR.exists():
        raise FileNotFoundError(
            "Saved index not found. Run the ingestion pipeline first."
        )

    print("\nLoading saved vector index...")

    storage_context = StorageContext.from_defaults(
        persist_dir=str(STORAGE_DIR)
    )

    index = load_index_from_storage(storage_context)

    print("Vector index loaded successfully.")

    return index


def create_query_engine(index):

    return index.as_query_engine(
        similarity_top_k=2,
        response_mode="compact",
    )



def ask_question(query_engine, question):

    print("\n" + "=" * 60)
    print(f"QUESTION: {question}")
    print("=" * 60)

    response = query_engine.query(question)

    print("\nANSWER:")
    print(response)

    print("\nRETRIEVED SOURCE NODES:")

    for number, source in enumerate(response.source_nodes, start=1):

        print(f"\nSource {number}")
        print(f"Similarity score: {source.score}")
        print(f"Metadata: {source.node.metadata}")
        print(f"Content: {source.node.text[:300]}")

    return response


def main():

    print("\n========== LLAMAINDEX RETRIEVAL SYSTEM ==========")

    index = load_index()

    query_engine = create_query_engine(index)

    questions = [
        "What are the main components of a RAG system?",
        "How does Agentic AI differ from a basic question-answering system?",
        "What is the relationship between Machine Learning and Deep Learning?",
    ]

    for question in questions:
        ask_question(query_engine, question)

    print("\n========== RETRIEVAL TEST COMPLETED ==========")


if __name__ == "__main__":
    main()