# src/generator.py
from typing import Iterator, List
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a precise financial analyst assistant. Answer questions strictly based on the provided context from the Infosys annual report.

CONTEXT:
{context}

RULES:
- Answer ONLY using information from the context above
- If the context does not contain enough information, respond with:
  "I cannot answer this based on the available documents."
- For financial figures, always mention the fiscal year
- Cite the page number when possible
- Be concise and factual

QUESTION: {question}

ANSWER:"""
)


class RAGGenerator:
    def __init__(
        self,
        model: str = "llama3.2",
        temperature: float = 0.0,
        prompt_template: str = None,
    ):
        print(f"  Loading LLM: {model}")
        self.llm = OllamaLLM(model=model, temperature=temperature)
        template = prompt_template or RAG_PROMPT.template
        self.prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=template,
        )

    def _format_context(self, chunks: List[Document]) -> str:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            page = chunk.metadata.get("page", "?")
            ctype = chunk.metadata.get("content_type", "text")
            parts.append(
                f"[{i}] (Page {page}, {ctype})\n{chunk.page_content}"
            )
        return "\n\n---\n\n".join(parts)

    def generate(self, question: str, chunks: List[Document]) -> dict:
        if not chunks:
            return {
                "answer": "I cannot answer this — no relevant documents were retrieved.",
                "sources": [],
                "num_chunks": 0,
            }

        context = self._format_context(chunks)
        chain = self.prompt | self.llm
        answer = chain.invoke({"context": context, "question": question})

        if hasattr(answer, "content"):
            answer = answer.content

        sources = list({
            f"Page {c.metadata.get('page', '?')} ({c.metadata.get('content_type', 'text')})"
            for c in chunks
        })

        return {
            "answer": answer.strip(),
            "sources": sources,
            "num_chunks": len(chunks),
        }

    def generate_stream(
        self, question: str, chunks: List[Document]
    ) -> Iterator[str]:
        """Yields tokens one by one for streaming UI."""
        if not chunks:
            yield "I cannot answer this — no relevant documents were retrieved."
            return

        context = self._format_context(chunks)
        chain = self.prompt | self.llm

        for token in chain.stream({"context": context, "question": question}):
            yield token