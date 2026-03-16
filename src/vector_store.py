# src/vector_store.py
import os
from typing import List, Optional
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()


def get_embeddings(model: str = "nomic-embed-text"):
    print(f"  Loading embeddings: {model}")
    return OllamaEmbeddings(model=model)


class VectorStore:
    """
    Stores and retrieves chunks using Pinecone (cloud)
    + Ollama embeddings (local).
    """

    def __init__(
        self,
        index_name: str = None,
        embedding_model: str = "nomic-embed-text",
        top_k: int = 5,
    ):
        self.top_k = top_k
        self.index_name = index_name or os.getenv("PINECONE_INDEX", "docmind")

        # Init Pinecone client
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise ValueError("PINECONE_API_KEY not set in .env")

        self.pc = Pinecone(api_key=api_key)
        self._ensure_index_exists()

        self.embeddings = get_embeddings(embedding_model)

        self.db = PineconeVectorStore(
            index=self.pc.Index(self.index_name),
            embedding=self.embeddings,
        )

    def _ensure_index_exists(self):
        """Create the Pinecone index if it doesn't exist yet."""
        existing = [i.name for i in self.pc.list_indexes()]

        if self.index_name not in existing:
            print(f"  Creating Pinecone index: {self.index_name}")
            self.pc.create_index(
                name=self.index_name,
                dimension=768,          # nomic-embed-text output size
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"  # free tier region
                )
            )
            print(f"  Index created.")
        else:
            print(f"  Using existing Pinecone index: {self.index_name}")

    def add_chunks(self, chunks: List[Document]) -> None:
        """
        Embed and upload chunks to Pinecone in batches.
        Pinecone doesn't have a simple 'already exists' check like
        ChromaDB so we check count first.
        """
        stats = self.pc.Index(self.index_name).describe_index_stats()
        existing = stats.total_vector_count

        if existing > 0:
            print(f"  Pinecone has {existing} vectors — skipping embed.")
            print(f"  Delete the index on pinecone.io to force re-embed.")
            return

        batch_size = 50
        total = len(chunks)
        print(f"  Embedding {total} chunks in batches of {batch_size}...")

        for i in range(0, total, batch_size):
            batch = chunks[i:i + batch_size]
            self.db.add_documents(batch)
            done = min(i + batch_size, total)
            print(f"  Progress: {done}/{total} chunks uploaded to Pinecone")

        print(f"  Done — {total} chunks stored in Pinecone index '{self.index_name}'")

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> List[Document]:
        k = top_k or self.top_k
        return self.db.similarity_search(query, k=k)

    def retrieve_with_scores(
        self, query: str, top_k: Optional[int] = None
    ) -> List[tuple[Document, float]]:
        k = top_k or self.top_k
        return self.db.similarity_search_with_relevance_scores(query, k=k)

    def get_all_chunks(self) -> List[Document]:
        """
        Pinecone doesn't support fetching all vectors easily —
        we keep a local cache of chunks in memory after indexing.
        """
        return self._cached_chunks if hasattr(self, "_cached_chunks") else []

    def count(self) -> int:
        stats = self.pc.Index(self.index_name).describe_index_stats()
        return stats.total_vector_count


# Quick test
if __name__ == "__main__":
    from parser import PDFParser
    from chunking import DocumentChunker

    parser = PDFParser(
        pdf_path="data/raw/infosys_annual_report.pdf",
        describe_images=False,
    )
    docs = parser.parse()

    chunker = DocumentChunker()
    chunks = chunker.chunk_documents(docs)

    print("\n=== Vector Store (Pinecone) ===")
    store = VectorStore()
    store.add_chunks(chunks)
    print(f"  Total vectors: {store.count()}")

    # Test retrieval
    queries = [
        "What was Infosys revenue in fiscal 2025?",
        "What are the main risk factors?",
        "How many employees does Infosys have?",
    ]

    for q in queries:
        print(f"\nQ: {q}")
        results = store.retrieve(q, top_k=2)
        for i, doc in enumerate(results, 1):
            print(
                f"  [{i}] Page {doc.metadata.get('page')} "
                f"({doc.metadata.get('content_type')}) "
                f"— {doc.page_content[:120]}..."
            )