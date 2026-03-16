# src/pipeline.py
import sys
import pickle
from typing import Iterator
from pathlib import Path
from parser import PDFParser
from chunking import DocumentChunker
from vector_store import VectorStore
from retriever import HybridRetriever, ReRanker
from generator import RAGGenerator


class DocMindPipeline:
    def __init__(
        self,
        pdf_path: str = None,
        describe_images: bool = False,
        cache_dir: str = "data/cache",
    ):
        print("=== Initialising DocMind ===")
        self.pdf_path = pdf_path
        self.describe_images = describe_images
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "chunks.pkl"

        self.parser = PDFParser(
            pdf_path=pdf_path,
            describe_images=describe_images,
        ) if pdf_path else None

        self.chunker = DocumentChunker()
        self.store = VectorStore()
        self.generator = RAGGenerator()
        self.reranker = ReRanker()
        self.chunks = []

    def _save_chunks_cache(self, chunks: list) -> None:
        with open(self.cache_file, "wb") as f:
            pickle.dump(chunks, f)
        print(f"  Chunks cached to {self.cache_file}")

    def _load_chunks_cache(self) -> list:
        with open(self.cache_file, "rb") as f:
            chunks = pickle.load(f)
        print(f"  Loaded {len(chunks)} chunks from cache")
        return chunks

    def index(self) -> None:
        """Full pipeline — parse, chunk, embed, store. Run once."""
        if not self.parser:
            raise ValueError("No PDF path provided.")
        docs = self.parser.parse()
        self.chunks = self.chunker.chunk_documents(docs)
        self._save_chunks_cache(self.chunks)
        self.store.add_chunks(self.chunks)
        print(f"  Ready — {self.store.count()} vectors in Pinecone")

    def load_existing(self) -> None:
        """
        Fast startup — no PDF parsing.
        Loads chunks from disk cache for BM25,
        connects to existing Pinecone index.
        """
        print("  Checking Pinecone...")
        count = self.store.count()
        if count == 0:
            raise ValueError(
                "Pinecone is empty. Run pipeline.index() first."
            )
        print(f"  Pinecone has {count} vectors")

        if self.cache_file.exists():
            self.chunks = self._load_chunks_cache()
        elif self.parser:
            print("  No cache found — parsing PDF once to build BM25 index...")
            docs = self.parser.parse()
            self.chunks = self.chunker.chunk_documents(docs)
            self._save_chunks_cache(self.chunks)
        else:
            print("  WARNING: No chunks available for BM25")

        print(f"  Ready — {len(self.chunks)} chunks loaded")

    def _get_retriever(self) -> HybridRetriever:
        return HybridRetriever(
            vector_db=self.store,
            chunks=self.chunks,
        )

    def query(self, question: str, top_k: int = 5) -> dict:
        retriever = self._get_retriever()
        candidates = retriever.retrieve(question, top_k=top_k * 3)
        final_chunks = self.reranker.rerank(question, candidates, top_k=top_k)
        return self.generator.generate(question, final_chunks)

    def stream(self, question: str, top_k: int = 5) -> Iterator[str]:
        retriever = self._get_retriever()
        candidates = retriever.retrieve(question, top_k=top_k * 3)
        final_chunks = self.reranker.rerank(question, candidates, top_k=top_k)
        return self.generator.generate_stream(question, final_chunks)

    def ask(self, question: str) -> None:
        print(f"\nQ: {question}")
        result = self.query(question)
        print(f"A: {result['answer']}")
        print(f"   Sources: {result['sources']}")


if __name__ == "__main__":
    pipeline = DocMindPipeline(
        pdf_path="data/raw/infosys_annual_report.pdf",
    )
    # First time: builds cache + uploads to Pinecone
    pipeline.index()

    # Test
    pipeline.ask("What was Infosys revenue in fiscal 2025?")