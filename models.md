# Ollama Models Guide

A comprehensive comparison of popular Ollama models for different use cases.

## Model Comparison Table

| Model | Size | VRAM Required | Speed (tok/s) | Best For | Context Window |
|-------|------|---------------|---------------|----------|----------------|
| `llama3.2:1b` | 1.3 GB | 2 GB | ~60-120 | Quick answers, edge devices | 128K |
| `llama3.2:3b` | 2.0 GB | 4 GB | ~40-80 | General chat, coding basics | 128K |
| `llama3.1:8b` | 4.7 GB | 8 GB | ~25-50 | General purpose, coding | 128K |
| `llama3.1:70b` | 40 GB | 48 GB | ~5-15 | Complex reasoning | 128K |
| `mistral:7b` | 4.1 GB | 8 GB | ~30-60 | Instruction following | 32K |
| `mistral-nemo:12b` | 7.1 GB | 12 GB | ~20-40 | Advanced reasoning | 128K |
| `qwen2.5:7b` | 4.4 GB | 8 GB | ~30-55 | Multilingual, coding | 128K |
| `qwen2.5:14b` | 8.2 GB | 16 GB | ~15-30 | High quality multilingual | 128K |
| `qwen2.5-coder:7b` | 4.4 GB | 8 GB | ~30-55 | Code generation/completion | 128K |
| `codellama:7b` | 3.8 GB | 8 GB | ~30-60 | Code completion, infill | 16K |
| `codellama:13b` | 7.4 GB | 14 GB | ~15-35 | Complex code generation | 16K |
| `phi3:mini` | 2.2 GB | 4 GB | ~40-80 | Efficient reasoning | 128K |
| `phi3:medium` | 7.9 GB | 12 GB | ~20-45 | High quality reasoning | 128K |
| `phi4:14b` | 8.2 GB | 16 GB | ~15-30 | State-of-art small model | 16K |
| `deepseek-r1:7b` | 4.7 GB | 8 GB | ~25-50 | Chain-of-thought reasoning | 64K |
| `deepseek-coder:6.7b` | 3.8 GB | 8 GB | ~30-60 | Code generation | 16K |
| `gemma2:2b` | 1.6 GB | 3 GB | ~50-100 | Fast, efficient tasks | 8K |
| `gemma2:9b` | 5.4 GB | 10 GB | ~25-45 | Balanced performance | 8K |
| `nomic-embed-text` | 274 MB | 1 GB | ~500+ | Text embeddings (RAG) | 8K |
| `mxbai-embed-large` | 669 MB | 1.5 GB | ~300+ | High-quality embeddings | 512 |
| `llava:7b` | 4.5 GB | 8 GB | ~20-40 | Vision (image+text) | 4K |
| `llava:13b` | 8.0 GB | 14 GB | ~10-25 | High-quality vision | 4K |

## Model Categories

### General Purpose Chat
Best balance of quality and speed for everyday tasks:
- **Fast (≤4 GB RAM)**: `llama3.2:1b`, `phi3:mini`, `gemma2:2b`
- **Balanced (4-8 GB RAM)**: `llama3.2:3b`, `mistral:7b`, `qwen2.5:7b`
- **High Quality (8-16 GB RAM)**: `llama3.1:8b`, `phi3:medium`, `qwen2.5:14b`
- **Maximum Quality (≥48 GB RAM)**: `llama3.1:70b`

### Code Generation
Specialized for programming tasks:
- **Lightweight**: `deepseek-coder:6.7b`, `codellama:7b`
- **Powerful**: `qwen2.5-coder:7b`, `codellama:13b`
- **Full context awareness**: `llama3.1:8b` (good general coder)

### Embeddings (for RAG/Vector Search)
Use these with `client.embed()` — do NOT use for chat:
- **Fast**: `nomic-embed-text` (274 MB, 768 dimensions)
- **High Quality**: `mxbai-embed-large` (669 MB, 1024 dimensions)
- **Multilingual**: `bge-m3` (1.2 GB, 1024 dimensions)

### Vision / Multimodal
Models that accept image inputs:
- `llava:7b` — Describe images, answer visual questions
- `llava:13b` — Higher accuracy on complex images
- `moondream:latest` — Tiny vision model (1.8 GB)

### Reasoning / Chain-of-Thought
For complex multi-step problems:
- `deepseek-r1:7b` — Shows reasoning steps
- `phi4:14b` — Excellent reasoning for its size

## Quick Start Commands

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Start server
ollama serve

# Pull recommended starter models
ollama pull llama3.2          # General chat (2 GB)
ollama pull nomic-embed-text  # Embeddings for RAG
ollama pull qwen2.5-coder:7b  # Code generation

# List installed models
ollama list

# Chat from terminal
ollama run llama3.2

# Remove a model
ollama rm mistral:7b
```

## Hardware Recommendations

| RAM | Recommended Models |
|-----|-------------------|
| 4 GB | `llama3.2:1b`, `phi3:mini`, `gemma2:2b` |
| 8 GB | `llama3.2:3b`, `mistral:7b`, `qwen2.5:7b` |
| 16 GB | `llama3.1:8b`, `phi3:medium`, `qwen2.5:14b` |
| 32 GB | `llama3.1:8b` + embedding model simultaneously |
| 64 GB | `llama3.1:70b` (quantized), multiple models |

## Model Parameters

Control generation with these parameters:

```python
client.chat(
    "llama3.2",
    messages,
    temperature=0.7,    # 0.0 = deterministic, 1.0+ = creative
    top_p=0.9,          # Nucleus sampling (0.1-1.0)
    top_k=40,           # Top-k sampling
    num_predict=500,    # Max tokens to generate
    seed=42,            # For reproducible output
    stop=["</s>", "\n\n"],  # Stop sequences
)
```

## Modelfile Customization

Create custom model variants with a `Modelfile`:

```dockerfile
FROM llama3.2

SYSTEM """
You are an expert Python developer. Always provide:
1. Type hints
2. Docstrings
3. Error handling
Answer concisely with code examples.
"""

PARAMETER temperature 0.2
PARAMETER top_p 0.9
```

```bash
ollama create python-expert -f Modelfile
ollama run python-expert
```
