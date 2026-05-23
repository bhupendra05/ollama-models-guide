# ollama-models-guide

A practical Python toolkit for working with [Ollama](https://ollama.com) — run LLMs locally with a clean REST API wrapper, benchmarking tools, and runnable examples.

## Quick Start

```bash
# 1. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama serve

# 2. Pull a model
ollama pull llama3.2
ollama pull nomic-embed-text  # for embeddings/RAG

# 3. Install Python deps
pip install -r requirements.txt

# 4. Run the demo
python ollama_client.py
```

## Files

| File | Description |
|------|-------------|
| `ollama_client.py` | Full Ollama REST API wrapper (chat, generate, embed, model management) |
| `benchmark.py` | Benchmark models on speed (tokens/sec) and factual accuracy |
| `models.md` | Comparison table of 20+ models with VRAM, speed, and use cases |
| `examples/chat_app.py` | Interactive CLI chat with history and commands |
| `examples/rag_example.py` | Retrieval-Augmented Generation with cosine similarity search |

## OllamaClient API

```python
from ollama_client import OllamaClient, ChatMessage

client = OllamaClient()  # default: http://localhost:11434

# Check if server is running
client.is_running()  # → True/False

# List installed models
models = client.list_models()
# → [{'name': 'llama3.2:latest', 'size': 2019393189, ...}]

# Chat (streaming)
for token in client.chat(
    "llama3.2",
    [ChatMessage("user", "What is Python?")],
    stream=True,
):
    print(token, end="", flush=True)

# Chat (blocking)
response = client.chat(
    "llama3.2",
    [
        ChatMessage("system", "You are a helpful assistant."),
        ChatMessage("user", "Explain decorators in Python."),
    ],
)
print(response)

# Raw generation (no chat format)
text = client.generate("llama3.2", "Complete this: The capital of France is")

# Embeddings (for RAG / semantic search)
vector = client.embed("nomic-embed-text", "Python is great for data science")
# → [0.123, -0.456, ...] (768-dim vector)

# Streaming generation
for token in client.generate("llama3.2", "Tell me a joke", stream=True):
    print(token, end="", flush=True)

# Pull a model
client.pull("mistral:7b")

# Model info
info = client.show("llama3.2")
print(info["parameters"])  # Model parameters
print(info["template"])    # Prompt template

# Delete a model
client.delete("old-model:7b")
```

## Model Comparison

| Model | Size | VRAM | Best For |
|-------|------|------|----------|
| `llama3.2:1b` | 1.3 GB | 2 GB | Edge devices, fast answers |
| `llama3.2:3b` | 2.0 GB | 4 GB | General chat |
| `llama3.1:8b` | 4.7 GB | 8 GB | Complex reasoning |
| `mistral:7b` | 4.1 GB | 8 GB | Instruction following |
| `qwen2.5:7b` | 4.4 GB | 8 GB | Multilingual, coding |
| `qwen2.5-coder:7b` | 4.4 GB | 8 GB | Code generation |
| `phi3:mini` | 2.2 GB | 4 GB | Efficient reasoning |
| `deepseek-r1:7b` | 4.7 GB | 8 GB | Chain-of-thought |
| `codellama:7b` | 3.8 GB | 8 GB | Code completion |
| `nomic-embed-text` | 274 MB | 1 GB | Embeddings (RAG) |
| `llava:7b` | 4.5 GB | 8 GB | Vision + text |

See [models.md](models.md) for the full comparison with 20+ models.

## Benchmarking

```bash
# Benchmark all installed models
python benchmark.py
```

Output:
```
Benchmarking 3 model(s): ['llama3.2:latest', 'mistral:7b', 'phi3:mini']

Model                               Tokens/sec   First token    Quality
------------------------------------------------------------------------
llama3.2:latest                           47.3          312ms      100%
mistral:7b                                38.1          445ms       67%
phi3:mini                                 52.8          280ms       67%
```

## Interactive Chat

```bash
# Auto-select first installed model
python examples/chat_app.py

# Specify model
python examples/chat_app.py --model llama3.2

# Custom system prompt
python examples/chat_app.py --model mistral:7b --system "You are a Python expert."
```

Chat commands:
- `/clear` — Reset conversation history
- `/system <prompt>` — Change system prompt
- `/model` — Switch to a different model
- `/history` — Show conversation history
- `/exit` — Quit

## RAG Example

```bash
# Requires nomic-embed-text + a chat model
ollama pull nomic-embed-text
python examples/rag_example.py
```

## Generation Parameters

```python
# Control output quality and creativity
client.chat(
    "llama3.2",
    messages,
    temperature=0.7,   # 0.0=deterministic, 1.0+=creative
    top_p=0.9,         # Nucleus sampling
    num_predict=500,   # Max tokens
    seed=42,           # Reproducible output
)
```

## Requirements

- Python 3.9+
- [Ollama](https://ollama.com) installed and running (`ollama serve`)
- At least one model pulled (`ollama pull llama3.2`)

```
pip install -r requirements.txt  # just: requests>=2.31.0
```

## License

MIT
