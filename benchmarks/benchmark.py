
import requests
import psutil
import time
import csv
import os
from datetime import datetime

OLLAMA_URL = "http://localhost:11434/api/generate"

MODELS = [
    "qwen2.5:1.5b",
    "llama3.2:1b"
]

PROMPTS = [
    "Explain artificial intelligence in simple language.",
    "Explain how RAG works in an enterprise AI platform.",
    "What are three ways to protect confidential company documents?",
]

OUTPUT_DIR = "benchmarks/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

results = []

print("\nENTERPRISE AI MODEL BENCHMARK")
print("=" * 50)

for model in MODELS:
    print(f"\nTesting model: {model}")

    for index, prompt in enumerate(PROMPTS, 1):
        print(f"Test {index}/{len(PROMPTS)}...")

        memory_before = psutil.virtual_memory().used / (1024 ** 3)
        start = time.perf_counter()

        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0}
                },
                timeout=300
            )
            response.raise_for_status()

            data = response.json()
            elapsed = time.perf_counter() - start

            memory_after = psutil.virtual_memory().used / (1024 ** 3)

            generated = data.get("eval_count", 0)
            generation_time = data.get("eval_duration", 0) / 1e9

            tokens_per_second = (
                generated / generation_time
                if generation_time > 0 else 0
            )

            results.append({
                "timestamp": datetime.now().isoformat(),
                "model": model,
                "prompt": prompt,
                "latency_seconds": round(elapsed, 3),
                "tokens_generated": generated,
                "tokens_per_second": round(tokens_per_second, 3),
                "ram_before_gb": round(memory_before, 3),
                "ram_after_gb": round(memory_after, 3),
                "ram_change_gb": round(memory_after - memory_before, 3),
                "status": "success",
                "response": data.get("response", "")
            })

            print(f"Latency: {elapsed:.2f}s")
            print(f"Tokens/sec: {tokens_per_second:.2f}")

        except Exception as error:
            results.append({
                "timestamp": datetime.now().isoformat(),
                "model": model,
                "prompt": prompt,
                "latency_seconds": "",
                "tokens_generated": "",
                "tokens_per_second": "",
                "ram_before_gb": "",
                "ram_after_gb": "",
                "ram_change_gb": "",
                "status": f"failed: {error}",
                "response": ""
            })
            print(f"FAILED: {error}")

        time.sleep(2)

filename = os.path.join(
    OUTPUT_DIR,
    "benchmark_results.csv"
)

with open(filename, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 50)
print("BENCHMARK COMPLETED")
print(f"Results saved to: {filename}")
print(f"Successful tests: {sum(r['status'] == 'success' for r in results)}")
print(f"Total tests: {len(results)}")
