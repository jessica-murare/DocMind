# src/chunking.py
from typing import List
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import text
import tiktoken


class DocumentChunker:
    """
    Chunks documents differently based on content type:
    - Text: standard recursive splitting with overlap
    - Tables: kept whole if small, split by row if huge
    - Images: never split (already a single description)
    """

    def __init__(
        self,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        min_chunk_length: int = 80,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_length = min_chunk_length

        self.tokenizer = tiktoken.get_encoding("gpt2")

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self._token_count,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # Tables split on row boundaries only
        self.table_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=20,
            length_function=self._token_count,
            separators=["\n"],   # only split on newlines (rows)
        )

    def _token_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def _is_junk_table(self, text: str) -> bool:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if len(lines) < 4:   # header + separator + 2 data rows
            return True
        return False

    def _is_valid_chunk(self, text: str) -> bool:
        """Filter out chunks that are too short or meaningless."""
        stripped = text.strip()
        if len(stripped) < self.min_chunk_length:
            return False
        if len(stripped.split()) < 15:
            return False
        newline_ratio = stripped.count("\n") / max(len(stripped), 1)
        if newline_ratio > 0.4:
            return False
        return True

    def _chunk_text(self, doc: Document) -> List[Document]:
        """Split a text document into overlapping chunks."""
        chunks = self.text_splitter.split_documents([doc])
        valid = []
        for i, chunk in enumerate(chunks):
            if not self._is_valid_chunk(chunk.page_content):
                continue
            chunk.metadata.update({
                "chunk_index": i,
                "token_count": self._token_count(chunk.page_content),
                "content_type": "text",
            })
            valid.append(chunk)
        return valid

    def _chunk_table(self, doc: Document) -> List[Document]:
        """
        Keep small tables whole — they lose meaning when split.
        Only split very large tables on row boundaries.
        """
        if self._is_junk_table(doc.page_content):
            return []

        token_count = self._token_count(doc.page_content)

        # Small enough to keep whole
        if token_count <= self.chunk_size:
            doc.metadata.update({
                "chunk_index": 0,
                "token_count": token_count,
                "content_type": "table",
            })
            return [doc]

        # Large table — split on rows but keep header on every chunk
        lines = doc.page_content.splitlines()
        header_lines = lines[:2]  # markdown header + separator
        header = "\n".join(header_lines)

        # Split the data rows
        data_rows = "\n".join(lines[2:])
        row_chunks = self.table_splitter.split_text(data_rows)

        result = []
        for i, rows in enumerate(row_chunks):
            content = f"{header}\n{rows}"
            if not self._is_valid_chunk(content):
                continue
            chunk_doc = Document(
                page_content=content,
                metadata={
                    **doc.metadata,
                    "chunk_index": i,
                    "token_count": self._token_count(content),
                    "content_type": "table",
                }
            )
            result.append(chunk_doc)
        return result

    def _chunk_image(self, doc: Document) -> List[Document]:
        """Image descriptions are kept whole — never split."""
        if not self._is_valid_chunk(doc.page_content):
            return []
        doc.metadata.update({
            "chunk_index": 0,
            "token_count": self._token_count(doc.page_content),
            "content_type": "image",
        })
        return [doc]

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Main entry point. Routes each document to the right
        chunking strategy based on content_type metadata.
        """
        print(f"\n=== Chunking {len(documents)} documents ===")
        all_chunks = []
        text_chunks = table_chunks = image_chunks = 0

        for doc in documents:
            content_type = doc.metadata.get("content_type", "text")

            if content_type == "table":
                chunks = self._chunk_table(doc)
                table_chunks += len(chunks)
            elif content_type == "image":
                chunks = self._chunk_image(doc)
                image_chunks += len(chunks)
            else:
                chunks = self._chunk_text(doc)
                text_chunks += len(chunks)

            all_chunks.extend(chunks)

        token_counts = [c.metadata.get("token_count", 0) for c in all_chunks]
        avg = sum(token_counts) // max(len(token_counts), 1)

        print(f"  Text chunks  : {text_chunks}")
        print(f"  Table chunks : {table_chunks}")
        print(f"  Image chunks : {image_chunks}")
        print(f"  Total chunks : {len(all_chunks)}")
        print(f"  Avg tokens   : {avg}")

        return all_chunks


# Quick test
if __name__ == "__main__":
    from parser import PDFParser

    parser = PDFParser(
        pdf_path="data/raw/infosys_annual_report.pdf",
        describe_images=False,  # skip images for speed
    )
    docs = parser.parse()

    # table_docs = [d for d in docs if d.metadata["content_type"] == "table"]
    # print(f"\nTotal raw tables: {len(table_docs)}")
    # print("\n--- First 5 raw tables ---")
    # for i, doc in enumerate(table_docs[:5]):
    #     print(f"\nTable {i+1} (page {doc.metadata['page']}):")
    #     print(repr(doc.page_content[:400]))
    #     print()

    chunker = DocumentChunker()
    chunks = chunker.chunk_documents(docs)

    # Show sample text chunk
    text_chunks = [c for c in chunks if c.metadata["content_type"] == "text"]
    print(f"\nSample text chunk (page {text_chunks[10].metadata['page']}):")
    print(f"  Tokens: {text_chunks[10].metadata['token_count']}")
    print(f"  {text_chunks[10].page_content[:200]}...")

    # Show sample table chunk
    table_chunks = [c for c in chunks if c.metadata["content_type"] == "table"]
    if table_chunks:
        print(f"\nSample table chunk (page {table_chunks[0].metadata['page']}):")
        print(f"  {table_chunks[0].page_content[:300]}...")
    else:
        print("\nNo table chunks found — check junk filter")