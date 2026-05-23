"""Benchmark Ollama models — tokens/sec, first token latency, quality."""
import time
import statistics
import json
from typing import List, Dict, Any
from ollama_client import OllamaClient, ChatMessage

PROMPTS = [
    "What is the capital of France? Answer in one word.",
    "Write a Python function to compute fibonacci numbers recursively.",
    "Explain async/await in Python in exactly 2 sentences.",
    "List 5 sorting algorithms and their average time complexity.",
    "What is the difference between TCP and UDP?",
]

QUALITY_PROMPTS = [
    {
        "question": "What is 15% of 240?",
        "expected_keywords": ["36"],
        "category": "math",
    },
    {
        "question": "What language is Django written in?",
        "expected_keywords": ["python"],
        "category": "factual",
    },
    {
        "question": "What does HTTP stand for?",
        "expected_keywords": ["hypertext", "transfer", "protocol"],
        "category": "factual",
    },
]


def benchmark_model(
    client: OllamaClient,
    model_name: str,
    num_runs: int = 2,
    prompts: List[str] = None,
) -> Dict[str, Any]:
    """Benchmark a single model on speed metrics.

    Returns dict with avg_tokens_per_sec, avg_first_token_ms, runs detail.
    """
    if prompts is None:
        prompts = PROMPTS[:2]

    results = {"model": model_name, "runs": []}

    for prompt in prompts:
        for _ in range(num_runs):
            start = time.perf_counter()
            tokens = 0
            first_token_time = None
            full_response = ""

            try:
                for token in client.chat(
                    model_name,
                    [ChatMessage("user", prompt)],
                    stream=True,
                ):
                    if first_token_time is None:
                        first_token_time = time.perf_counter() - start
                    full_response += token
                    tokens += 1

                elapsed = time.perf_counter() - start
                results["runs"].append(
                    {
                        "prompt": prompt[:40],
                        "tokens": tokens,
                        "elapsed": elapsed,
                        "tokens_per_sec": tokens / elapsed if elapsed > 0 else 0,
                        "first_token_ms": (first_token_time or 0) * 1000,
                        "response_preview": full_response[:80],
                    }
                )
            except Exception as e:
                results["runs"].append({"error": str(e)})

    valid_runs = [r for r in results["runs"] if "error" not in r]
    if valid_runs:
        results["avg_tokens_per_sec"] = statistics.mean(
            r["tokens_per_sec"] for r in valid_runs
        )
        results["avg_first_token_ms"] = statistics.mean(
            r["first_token_ms"] for r in valid_runs
        )
        results["avg_elapsed"] = statistics.mean(r["elapsed"] for r in valid_runs)
        results["total_tokens"] = sum(r["tokens"] for r in valid_runs)
    else:
        results["avg_tokens_per_sec"] = 0
        results["avg_first_token_ms"] = 0

    return results


def quality_benchmark(
    client: OllamaClient, model_name: str
) -> Dict[str, Any]:
    """Test factual accuracy with keyword matching."""
    results = []
    for q in QUALITY_PROMPTS:
        try:
            response = client.chat(
                model_name,
                [ChatMessage("user", q["question"])],
            )
            response_lower = response.lower()
            correct = all(kw in response_lower for kw in q["expected_keywords"])
            results.append(
                {
                    "category": q["category"],
                    "question": q["question"],
                    "correct": correct,
                    "response": response[:100],
                }
            )
        except Exception as e:
            results.append({"category": q["category"], "correct": False, "error": str(e)})

    accuracy = sum(1 for r in results if r.get("correct")) / len(results) * 100
    return {"accuracy": accuracy, "results": results}


def print_benchmark_report(
    benchmarks: List[Dict[str, Any]], quality_results: Dict[str, Dict]
) -> None:
    """Print a formatted benchmark report."""
    print("\n" + "=" * 80)
    print("OLLAMA MODEL BENCHMARK REPORT")
    print("=" * 80)

    # Speed table
    print(f"\n{'Model':<35} {'Tokens/sec':>12} {'First token':>13} {'Quality':>8}")
    print("-" * 72)

    for b in benchmarks:
        model = b["model"]
        tps = b.get("avg_tokens_per_sec", 0)
        ftms = b.get("avg_first_token_ms", 0)
        qual = quality_results.get(model, {}).get("accuracy", 0)
        print(f"{model:<35} {tps:>11.1f} {ftms:>12.0f}ms {qual:>7.0f}%")

    # Detailed quality results
    print("\n" + "-" * 72)
    print("QUALITY DETAILS")
    print("-" * 72)
    for model, qr in quality_results.items():
        print(f"\n{model}:")
        for r in qr.get("results", []):
            status = "✓" if r.get("correct") else "✗"
            print(f"  {status} [{r['category']}] {r['question']}")
            if not r.get("correct") and "response" in r:
                print(f"      Response: {r['response'][:60]}...")


def save_results(benchmarks: List[Dict], output_file: str = "benchmark_results.json") -> None:
    """Save benchmark results to JSON."""
    with open(output_file, "w") as f:
        json.dump(benchmarks, f, indent=2)
    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    import sys

    client = OllamaClient()

    if not client.is_running():
        print("Ollama not running. Start with: ollama serve")
        sys.exit(1)

    models = [m["name"] for m in client.list_models()]
    if not models:
        print("No models installed. Run: ollama pull llama3.2")
        sys.exit(1)

    # Limit to 5 models for reasonable benchmark time
    models_to_bench = models[:5]
    print(f"Benchmarking {len(models_to_bench)} model(s): {models_to_bench}")
    print("This may take a few minutes...\n")

    benchmarks = []
    quality_results = {}

    for model in models_to_bench:
        print(f"  Benchmarking {model}...", end="", flush=True)
        try:
            b = benchmark_model(client, model, num_runs=2)
            benchmarks.append(b)
            q = quality_benchmark(client, model)
            quality_results[model] = q
            print(f" {b.get('avg_tokens_per_sec', 0):.1f} tok/s")
        except Exception as e:
            print(f" ERROR: {e}")
            benchmarks.append({"model": model, "error": str(e)})

    print_benchmark_report(benchmarks, quality_results)
    save_results(benchmarks)
