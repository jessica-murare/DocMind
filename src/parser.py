import os
import json
from pathlib import Path
from typing import List, Dict
from urllib import response
import pdfplumber
import ollama
from PIL import Image
from langchain_core.documents import Document

class PDFParser:
    '''
    Production-grade PDF parser that handles:
    - Text blocks (normal extraction)
    - Tables (converted to markdown, structure preserved)
    - Images/charts (described by LLaVA vision model)
    
    Returns a flat list of LangChain Documents with rich metadata
    so you always know exactly where each piece came from.

    '''
    def __init__(
        self,
        pdf_path: str,
        output_dir: str ="data/processed",
        vision_model: str = "llava",
        describe_images: bool = True,
        max_image_pages: int = 50 #describe only the first N pages
    ):
        self.pdf_path = Path(pdf_path)
        self.output_dir = Path(output_dir)
        self.image_dir = self.output_dir / "images"
        self.vision_model = vision_model
        self.describe_images = describe_images
        self.max_image_pages = max_image_pages

        Path(self.output_dir).mkdir(parents=True, exist_ok=True)   
        Path(self.image_dir).mkdir(parents=True, exist_ok=True)  

        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")
        
    def _table_to_markdown(self, table: list) -> str:
        if not table or not table[0]:
            return ""

        # Need at least 3 rows of actual data to be worth keeping
        non_empty_rows = [
            row for row in table
            if any(cell and str(cell).strip() for cell in row)
        ]
        if len(non_empty_rows) < 4:   # header + separator + 2 data rows minimum
            return ""

        cleaned = [
            [str(cell).strip() if cell else "" for cell in row]
            for row in non_empty_rows
        ]

        header = "| " + " | ".join(cleaned[0]) + " |"
        separator = "| " + " | ".join(["---"] * len(cleaned[0])) + " |"
        rows = [
            "| " + " | ".join(row) + " |"
            for row in cleaned[1:]
            if any(cell.strip() for cell in row)
        ]

        if len(rows) < 2:
            return ""

        return "\n".join([header, separator] + rows)
    
    def _describe_image(self, image_path: str, page_num: int) -> str:
        '''
        Use LLaVA to generate a text description of a chart or image.
        Falls back gracefully if LLaVA is not available.

        '''
        try:
            reponse = ollama.chat(
                model=self.vision_model,
                messages=[{
                    "role": "user",
                    "content": (
                        "This image is from an Infosys annual report. "
                        "Describe what you see in detail — if it's a chart, "
                        "extract the key numbers and trends. If it's a table, "
                        "describe the data. If it's a diagram, explain what it shows. "
                        "Be specific and include any numbers or labels visible."
                    ),
                    "images": image_path
                }]
            )
            return  response["message"]["content"]
        except Exception as e:
            print(f" Warning: LLaVA vision model failed to describe image {image_path} on page {page_num}. Error: {e}")
            return f"Image on page {page_num} (description unavailable)"
        

    def extract_images_from_page(self, page, page_num: int) -> List[Document]:
        '''
        Extract images from a PDF page, save them, and generate descriptions using LLaVA.
        
        '''
        docs = []
        images = page.images

        for i, img in enumerate(images):
            #Skip tiny images (like icons or logos) that are unlikely to be informative
            if img["width"] < 100 or img["height"] < 100:
                continue

            try:
                #Crop the image region from the page
                bbox = (img["x0"], img["top"], img["x1"], img["bottom"])
                cropped = page.within_bbox(bbox).to_image(resolution=150)
                img_path = str(self.image_dir / f"page_{page_num}_img_{i}.png")
                cropped.save(img_path)

                #Describe with llava
                description = self._describe_image(img_path, page_num)

                docs.append(Document(
                    page_content=f"[Visual content from page {page_num}]\n{description}",
                    metadata={
                        "source": str(self.pdf_path),
                        "page": page_num,
                        "content_type": "image",
                        "image_path": img_path,
                        "source_type": "pdf_image"
                    }
                ))
            except Exception as e:
                print(f" Warning: Failed to extract or describe image on page {page_num}. Error: {e}")
                continue   

        return docs   

    def parse(self) -> List[Document]:
        '''
        Main entry point. Parses the entire PDF and returns
        all text, table, and image content as Documents.

        '''

        print(f"\n=== Starting PDF parsing: {self.pdf_path} ===\n")
        all_docs = []
        text_count = 0
        table_count = 0
        image_count = 0

        with pdfplumber.open(self.pdf_path) as pdf:
            total_pages = len(pdf.pages)
            print(f" Total pages in PDF: {total_pages}\n")

            for page_num, page in enumerate(pdf.pages, start=1):
                if page_num % 50 == 0:
                    print(f" Processing page {page_num}/{total_pages}...")

                # --- Extract Tables first ---
                tables = page.extract_tables()
                table_bboxes = []

                for table in tables:
                    md = self._table_to_markdown(table)
                    if len(md.strip()) < 20:
                        continue

                    all_docs.append(Document(
                        page_content=f"[Table from page {page_num}]\n{md}",
                        metadata={
                            "source": str(self.pdf_path),
                            "page": page_num,
                            "content_type": "table",
                            "source_type": "pdf_table"
                        }
                    ))
                    table_count += 1

                # --- Extract Text excluding tables ---
                text = page.extract_text()
                if text and len(text.strip()) > 50:
                    all_docs.append(Document(
                        page_content=text.strip(),
                        metadata={
                            "source": str(self.pdf_path),
                            "page": page_num,
                            "content_type": "text",
                            "source_type": "pdf_text"
                        }
                    ))
                    text_count += 1


                # --- Extract and Describe Images(for first N pages) --- 
                if self.describe_images and page_num <= self.max_image_pages:
                    image_docs = self.extract_images_from_page(page, page_num)
                    all_docs.extend(image_docs)
                    image_count += len(image_docs)

            print(f"\n  Extraction complete:")
            print(f"  Text pages : {text_count}")
            print(f"  Tables     : {table_count}")
            print(f"  Images     : {image_count}")
            print(f"  Total docs : {len(all_docs)}")

            return all_docs           


# Quick test
if __name__ == "__main__":
    parser = PDFParser(
        pdf_path="data/raw/infosys_annual_report.pdf",
        describe_images=True,
        max_image_pages=10,   # only first 10 pages for test
    )
    docs = parser.parse()

    print("\nSample text doc:")
    text_docs = [d for d in docs if d.metadata["content_type"] == "text"]
    if text_docs:
        print(f"  Page: {text_docs[5].metadata['page']}")
        print(f"  Preview: {text_docs[5].page_content[:200]}")

    print("\nSample table doc:")
    table_docs = [d for d in docs if d.metadata["content_type"] == "table"]
    if table_docs:
        print(f"  Page: {table_docs[0].metadata['page']}")
        print(f"  Preview: {table_docs[0].page_content[:300]}")

    print("\nSample image doc:")
    image_docs = [d for d in docs if d.metadata["content_type"] == "image"]
    if image_docs:
        print(f"  Page: {image_docs[0].metadata['page']}")
        print(f"  Preview: {image_docs[0].page_content[:200]}")