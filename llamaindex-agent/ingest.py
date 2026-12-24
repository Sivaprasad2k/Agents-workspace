import os
from pathlib import Path

from dotenv import load_dotenv

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter

from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding


BASE_DIR = Path(__file__).resolve().parent
DOCUMENT_DIR = BASE_DIR / "data" / "documents"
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

splitter = SentenceSplitter(
    chunk_size=120,
    chunk_overlap=20,
)


def main():

    print("\n========== DOCUMENT INGESTION ==========")

    reader = SimpleDirectoryReader(
        input_dir=str(DOCUMENT_DIR),
        required_exts=[".txt", ".pdf", ".md"],
        recursive=True,
    )

    documents = reader.load_data()

    print(f"\nDocuments loaded: {len(documents)}")

    index = VectorStoreIndex.from_documents(
        documents,
        transformations=[splitter],
        show_progress=True,
    )

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    index.storage_context.persist(
        persist_dir=str(STORAGE_DIR)
    )

    print("\nVector index created and persisted.")
    print(f"Storage location: {STORAGE_DIR}")

    print("\n========== INGESTION COMPLETED ==========")


if __name__ == "__main__":
    main()