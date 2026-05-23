"""Ollama REST API client — chat, generate, embeddings, model management."""
import json
import requests
from dataclasses import dataclass
from typing import Iterator, List, Optional, Dict, Any

BASE_URL = "http://localhost:11434"


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


class OllamaClient:
    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url.rstrip("/")

    def chat(
        self,
        model: str,
        messages: List[ChatMessage],
        stream: bool = False,
        **kwargs: Any,
    ):
        """Chat completion. messages = list of ChatMessage.

        Args:
            model: Model name (e.g. "llama3.2", "mistral")
            messages: Conversation history as ChatMessage objects
            stream: If True, yields tokens as they arrive
            **kwargs: Extra options (temperature, top_p, etc.)

        Returns:
            Generator[str] if stream=True, else full response str
        """
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": stream,
            **kwargs,
        }
        r = requests.post(f"{self.base_url}/api/chat", json=payload, stream=stream)
        r.raise_for_status()
        if stream:
            for line in r.iter_lines():
                if line:
                    chunk = json.loads(line)
                    if not chunk.get("done"):
                        yield chunk["message"]["content"]
        else:
            return r.json()["message"]["content"]

    def generate(
        self,
        model: str,
        prompt: str,
        stream: bool = False,
        system: str = "",
        **kwargs: Any,
    ):
        """Raw text generation (no chat history).

        Args:
            model: Model name
            prompt: Input text
            stream: If True, yields tokens
            system: Optional system prompt
            **kwargs: temperature, top_p, seed, etc.
        """
        payload = {
            "model": model,
            "prompt": prompt,
            "system": system,
            "stream": stream,
            **kwargs,
        }
        r = requests.post(
            f"{self.base_url}/api/generate", json=payload, stream=stream
        )
        r.raise_for_status()
        if stream:
            for line in r.iter_lines():
                if line:
                    chunk = json.loads(line)
                    if not chunk.get("done"):
                        yield chunk["response"]
        else:
            return r.json()["response"]

    def embed(self, model: str, text: str) -> List[float]:
        """Generate embeddings for text.

        Args:
            model: Embedding model (e.g. "nomic-embed-text")
            text: Input text to embed

        Returns:
            List of floats (embedding vector)
        """
        r = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": model, "prompt": text},
        )
        r.raise_for_status()
        return r.json()["embedding"]

    def embed_batch(self, model: str, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts (sequential for Ollama compatibility)."""
        return [self.embed(model, text) for text in texts]

    def list_models(self) -> List[Dict[str, Any]]:
        """List all locally installed models."""
        r = requests.get(f"{self.base_url}/api/tags")
        r.raise_for_status()
        return r.json()["models"]

    def pull(self, model: str, stream: bool = True) -> None:
        """Pull/download a model from Ollama registry.

        Args:
            model: Model name (e.g. "llama3.2", "mistral:7b")
            stream: Show download progress
        """
        r = requests.post(
            f"{self.base_url}/api/pull", json={"name": model}, stream=stream
        )
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                status = json.loads(line)
                msg = status.get("status", "")
                total = status.get("total", 0)
                completed = status.get("completed", 0)
                if total and completed:
                    pct = completed / total * 100
                    print(f"\r{msg}: {pct:.1f}%", end="", flush=True)
                else:
                    print(msg)
        print()

    def show(self, model: str) -> Dict[str, Any]:
        """Show model details: parameters, template, system prompt.

        Args:
            model: Model name

        Returns:
            Dict with modelfile, parameters, template, details
        """
        r = requests.post(f"{self.base_url}/api/show", json={"name": model})
        r.raise_for_status()
        return r.json()

    def copy(self, source: str, destination: str) -> None:
        """Copy a model to a new name (useful for creating aliases)."""
        r = requests.post(
            f"{self.base_url}/api/copy",
            json={"source": source, "destination": destination},
        )
        r.raise_for_status()

    def delete(self, model: str) -> None:
        """Delete a model from local storage."""
        r = requests.delete(
            f"{self.base_url}/api/delete", json={"name": model}
        )
        r.raise_for_status()

    def is_running(self) -> bool:
        """Check if Ollama server is running and reachable."""
        try:
            requests.get(f"{self.base_url}/api/tags", timeout=2)
            return True
        except Exception:
            return False

    def version(self) -> str:
        """Get Ollama server version."""
        r = requests.get(f"{self.base_url}/api/version")
        r.raise_for_status()
        return r.json().get("version", "unknown")


# ─────────────────────────── Demo ────────────────────────────
if __name__ == "__main__":
    client = OllamaClient()

    if not client.is_running():
        print("Ollama not running. Start with: ollama serve")
        exit(1)

    print(f"Ollama version: {client.version()}")

    models = client.list_models()
    print(f"Available models: {[m['name'] for m in models]}")

    if not models:
        print("No models installed. Run: ollama pull llama3.2")
        exit(0)

    model = models[0]["name"]
    print(f"\nChatting with {model}...")
    for token in client.chat(
        model,
        [ChatMessage("user", "What is 2+2? One word.")],
        stream=True,
    ):
        print(token, end="", flush=True)
    print()

    print(f"\nGenerating with {model}...")
    response = client.generate(model, "Name the planets in one line.")
    print(response)
