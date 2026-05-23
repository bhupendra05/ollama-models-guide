"""Simple RAG (Retrieval-Augmented Generation) with Ollama embeddings."""
import sys
import math
from typing import List, Tuple
from ollama_client import OllamaClient, ChatMessage

sys.path.insert(0, "..")


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


class SimpleRAG:
    """In-memory RAG system using Ollama embeddings and chat."""

    def __init__(
        self,
        embed_model: str = "nomic-embed-text",
        chat_model: str = "llama3.2",
    ):
        self.client = OllamaClient()
        self.embed_model = embed_model
        self.chat_model = chat_model
        self.documents: List[str] = []
        self.embeddings: List[List[float]] = []

    def add_documents(self, docs: List[str]) -> None:
        """Add documents to the knowledge base."""
        print(f"Embedding {len(docs)} documents...")
        for doc in docs:
            emb = self.client.embed(self.embed_model, doc)
            self.documents.append(doc)
            self.embeddings.append(emb)
        print(f"Knowledge base now has {len(self.documents)} documents.")

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve top-k most relevant documents for a query."""
        query_emb = self.client.embed(self.embed_model, query)
        scores = [
            (doc, cosine_similarity(query_emb, emb))
            for doc, emb in zip(self.documents, self.embeddings)
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def answer(self, question: str, top_k: int = 3) -> str:
        """Answer a question using retrieved context."""
        relevant = self.retrieve(question, top_k)
        context = "\n\n".join(
            f"[Doc {i+1}] {doc}" for i, (doc, _) in enumerate(relevant)
        )

        prompt = f"""Answer the question using ONLY the provided context.
If the answer is not in the context, say "I don't have information about that."

Context:
{context}

Question: {question}

Answer:"""

        return self.client.generate(self.chat_model, prompt)


# Demo with Python documentation snippets
PYTHON_DOCS = [
    "Python lists are ordered, mutable sequences. They support indexing, slicing, and methods like append(), extend(), insert(), remove(), pop(), and sort().",
    "Python dictionaries store key-value pairs. Keys must be hashable. Common methods: get(), keys(), values(), items(), update(), pop(). Dict comprehensions use {k: v for k, v in ...} syntax.",
    "Python generators use yield to produce values lazily. They save memory for large sequences. Created with generator functions or generator expressions like (x**2 for x in range(10)).",
    "Python decorators are functions that modify other functions. @functools.wraps preserves the original function's metadata. Common decorators: @property, @staticmethod, @classmethod, @lru_cache.",
    "Python async/await is used for concurrent I/O operations. async def defines a coroutine. await pauses execution until the coroutine completes. asyncio.run() starts the event loop.",
    "Python context managers implement __enter__ and __exit__ for resource management. The with statement calls these automatically. Use @contextmanager decorator for simpler creation.",
    "Python dataclasses (from dataclasses import dataclass) automatically generate __init__, __repr__, and __eq__. Use field() for default factories and post_init for validation.",
    "Python type hints use : for variables and -> for return types. typing module provides List, Dict, Optional, Union, Tuple. Use from __future__ import annotations for forward references.",
]

if __name__ == "__main__":
    client = OllamaClient()
    if not client.is_running():
        print("Ollama not running. Start with: ollama serve")
        sys.exit(1)

    models = [m["name"] for m in client.list_models()]
    embed_models = [m for m in models if "embed" in m.lower() or "nomic" in m.lower()]
    chat_models = [m for m in models if "embed" not in m.lower()]

    if not models:
        print("No models. Run: ollama pull llama3.2 && ollama pull nomic-embed-text")
        sys.exit(1)

    embed_model = embed_models[0] if embed_models else models[0]
    chat_model = chat_models[0] if chat_models else models[0]

    print(f"Using embed model: {embed_model}")
    print(f"Using chat model: {chat_model}")

    rag = SimpleRAG(embed_model=embed_model, chat_model=chat_model)
    rag.add_documents(PYTHON_DOCS)

    questions = [
        "How do I sort a Python list?",
        "What is the difference between generators and lists?",
        "How does async/await work?",
        "What is machine learning?",  # Not in context
    ]

    for q in questions:
        print(f"\nQ: {q}")
        answer = rag.answer(q)
        print(f"A: {answer}")
        print("-" * 60)
