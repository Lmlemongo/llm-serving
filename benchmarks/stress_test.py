"""
高并发压测脚本

测试 vLLM 在不同并发下的性能表现
衡量: QPS, Throughput, Latency P50/P95/P99, TTFT
"""

import time
import json
import statistics
import concurrent.futures
import requests

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "qwen2.5-1.5b"

PROMPTS = [
    "Explain the transformer architecture in detail.",
    "Write a Python function to sort a list using merge sort.",
    "What are the differences between TCP and UDP?",
    "Explain how attention mechanism works in neural networks.",
    "What is the difference between supervised and unsupervised learning?",
    "Describe the HTTP request lifecycle from browser to server.",
    "How does garbage collection work in Python?",
    "Explain the CAP theorem in distributed systems.",
    "What is Docker and how does containerization work?",
    "Describe the differences between SQL and NoSQL databases.",
    "How does the Linux kernel manage memory?",
    "Explain the concept of dependency injection in software engineering.",
    "What are microservices and their advantages over monoliths?",
    "How does HTTPS encryption work?",
    "Explain the difference between processes and threads.",
    "What is a neural network and how does backpropagation work?",
]


def single_request(prompt, max_tokens=150):
    """发送单个请求"""
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    start = time.perf_counter()
    try:
        resp = requests.post(URL, json=payload, timeout=120)
        elapsed = time.perf_counter() - start
        data = resp.json()
        tokens = data.get("usage", {}).get("completion_tokens", 0)
        return {"ok": True, "latency": elapsed, "tokens": tokens, "tps": tokens / elapsed if elapsed > 0 else 0}
    except Exception as e:
        return {"ok": False, "latency": time.perf_counter() - start, "error": str(e)}


def run_stress_test(concurrency, num_requests, max_tokens=150):
    """运行压测"""
    prompts = (PROMPTS * ((num_requests // len(PROMPTS)) + 1))[:num_requests]

    print(f"\n{'='*60}")
    print(f"Stress Test: concurrency={concurrency}, requests={num_requests}")
    print(f"{'='*60}")

    results = []
    total_start = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(single_request, p, max_tokens) for p in prompts]
        for i, f in enumerate(concurrent.futures.as_completed(futures)):
            results.append(f.result())
            if (i + 1) % 20 == 0:
                print(f"  Completed: {i+1}/{num_requests}")

    total_time = time.perf_counter() - total_start

    ok_results = [r for r in results if r["ok"]]
    if not ok_results:
        print("  All requests failed!")
        return None

    latencies = [r["latency"] for r in ok_results]
    tps_list = [r["tps"] for r in ok_results]
    total_tokens = sum(r["tokens"] for r in ok_results)

    def pct(data, p):
        s = sorted(data)
        return s[min(int(len(s) * p / 100), len(s) - 1)]

    stats = {
        "concurrency": concurrency,
        "total_requests": num_requests,
        "successful": len(ok_results),
        "failed": num_requests - len(ok_results),
        "total_time_s": round(total_time, 2),
        "qps": round(len(ok_results) / total_time, 2),
        "total_tokens": total_tokens,
        "system_tps": round(total_tokens / total_time, 2),
        "latency_p50": round(pct(latencies, 50), 3),
        "latency_p95": round(pct(latencies, 95), 3),
        "latency_p99": round(pct(latencies, 99), 3),
        "tps_p50": round(pct(tps_list, 50), 1),
        "tps_mean": round(statistics.mean(tps_list), 1),
    }

    print(f"  QPS:         {stats['qps']}")
    print(f"  System TPS:  {stats['system_tps']} tokens/s")
    print(f"  Latency P50: {stats['latency_p50']}s")
    print(f"  Latency P95: {stats['latency_p95']}s")
    print(f"  Latency P99: {stats['latency_p99']}s")
    print(f"  TPS/req P50: {stats['tps_p50']}")
    print(f"  Failed:      {stats['failed']}")

    return stats


def main():
    print("vLLM Stress Test")
    print(f"Model: {MODEL}")
    print(f"URL: {URL}")

    all_stats = []
    for concurrency in [1, 4, 8, 16, 32, 64]:
        num_requests = max(concurrency * 3, 20)
        stats = run_stress_test(concurrency, num_requests, max_tokens=100)
        if stats:
            all_stats.append(stats)
        time.sleep(2)

    # 汇总表
    print(f"\n{'='*80}")
    print(f"{'Conc':>6} {'QPS':>8} {'SysTPS':>10} {'LatP50':>8} {'LatP95':>8} {'LatP99':>8} {'TPS50':>8} {'Fail':>6}")
    print(f"{'='*80}")
    for s in all_stats:
        print(f"{s['concurrency']:>6} {s['qps']:>8} {s['system_tps']:>10} "
              f"{s['latency_p50']:>8} {s['latency_p95']:>8} {s['latency_p99']:>8} "
              f"{s['tps_p50']:>8} {s['failed']:>6}")

    # 保存
    with open("/home/ms/lm/code/v/llm-serving/benchmarks/stress_results.json", "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\nResults saved to stress_results.json")


if __name__ == "__main__":
    main()
