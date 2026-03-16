# src/pipeline.py
import os
from typing import Iterator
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
    ):
        print("=== Initialising DocMind ===")
        self.pdf_path = pdf_path
        self.describe_images = describe_images

        self.parser = PDFParser(
            pdf_path=pdf_path,
            describe_images=describe_images,
        ) if pdf_path else None

        self.chunker = DocumentChunker()
        self.store = VectorStore()
        self.generator = RAGGenerator()
        self.reranker = ReRanker()
        self.chunks = []

    def index(self) -> None:
        """Parse → chunk → embed → store. Skips if already indexed."""
        if not self.parser:
            raise ValueError("No PDF path provided.")
        
         # Parse + chunk once, keep in memory
        docs = self.parser.parse()
        self.chunks = self.chunker.chunk_documents(docs)

        # Upload to Pinecone (skips if already there)
        self.store.add_chunks(self.chunks)

        print(f"  Ready — {self.store.count()} vectors in Pinecone")

        # docs = self.parser.parse()
        # self.chunks = self.chunker.chunk_documents(docs)
        # self.store.add_chunks(self.chunks)

        # # Always reload from store so chunks are available
        # self.chunks = self.store.get_all_chunks()
        # if not self.chunks:
        #     # Pinecone doesn't support get_all — rebuild from parsing
        #     docs = self.parser.parse()
        #     self.chunks = self.chunker.chunk_documents(docs)

        #print(f"  Ready — {self.store.count()} vectors in Pinecone")

    def _get_retriever(self) -> HybridRetriever:
        return HybridRetriever(
            vector_db=self.store,
            chunks=self.chunks,
        )

    def query(self, question: str, top_k: int = 5) -> dict:
        """Retrieve + re-rank + generate. Returns full result dict."""
        retriever = self._get_retriever()
        candidates = retriever.retrieve(question, top_k=top_k * 3)
        final_chunks = self.reranker.rerank(question, candidates, top_k=top_k)
        return self.generator.generate(question, final_chunks)

    def stream(self, question: str, top_k: int = 5) -> Iterator[str]:
        """Same as query() but streams tokens for the UI."""
        retriever = self._get_retriever()
        candidates = retriever.retrieve(question, top_k=top_k * 3)
        final_chunks = self.reranker.rerank(question, candidates, top_k=top_k)
        return self.generator.generate_stream(question, final_chunks)

    def ask(self, question: str) -> None:
        """Pretty-print a Q&A for testing."""
        print(f"\nQ: {question}")
        result = self.query(question)
        print(f"A: {result['answer']}")
        print(f"   Sources: {result['sources']}")


if __name__ == "__main__":
    pipeline = DocMindPipeline(
        pdf_path="data/raw/infosys_annual_report.pdf",
    )
    pipeline.index()

    pipeline.ask("What was Infosys total revenue in fiscal 2025?")
    pipeline.ask("How many employees does Infosys have?")
    pipeline.ask("What are the key risk factors mentioned?")
    pipeline.ask("What is the dividend per share?")