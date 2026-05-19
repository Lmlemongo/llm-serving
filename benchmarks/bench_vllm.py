"""
vLLM Benchmark 脚本

衡量指标：
- TTFT (Time To First Token): 从请求发出到第一个 token 返回的延迟
- TPS (Tokens Per Second): 每秒生成的 token 数（吞吐）
- Latency: 端到端延迟
- Throughput: 系统整体吞吐（tokens/s）
- QPS: 每秒处理的请求数

工业界关键指标：
- P50/P95/P99 延迟分布
- 并发下的吞吐变化
- KV Cache 利用率
"""

import time
import json
import statistics
import argparse
import concurrent.futures
import requests
from typing import List, Dict


def send_request(url: str, prompt: str, max_tokens: int = 100, stream: bool = False) -> Dict:
    """发送一个请求并测量延迟"""
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": "qwen2.5-1.5b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }

    start = time.perf_counter()

    if stream:
        response = requests.post(url, headers=headers, json=payload, stream=True)
        ttft = None
        tokens = []
        for line in response.iter_lines():
            if line:
                line = line.decode("utf-8")
                if line.startswith("data: ") and line != "data: [DONE]":
                    data = json.loads(line[6:])
                    delta = data["choices"][0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        if ttft is None:
                            ttft = time.perf_counter() - start
                        tokens.append(content)
        total_time = time.perf_counter() - start
        return {
            "ttft": ttft or total_time,
            "latency": total_time,
            "tokens": len(tokens),
            "tps": len(tokens) / total_time if total_time > 0 else 0,
        }
    else:
        response = requests.post(url, headers=headers, json=payload)
        total_time = time.perf_counter() - start
        data = response.json()
        usage = data.get("usage", {})
        completion_tokens = usage.get("completion_tokens", 0)
        return {
            "ttft": total_time,  # Non-streaming: TTFT = full latency
            "latency": total_time,
            "tokens": completion_tokens,
            "tps": completion_tokens / total_time if total_time > 0 else 0,
        }


def run_benchmark(
    url: str,
    prompts: List[str],
    max_tokens: int = 100,
    concurrency: int = 1,
    stream: bool = False,
    label: str = "",
) -> Dict:
    """运行基准测试"""
    print(f"\n{'='*60}")
    print(f"Benchmark: {label}")
    print(f"  Concurrency: {concurrency}")
    print(f"  Requests: {len(prompts)}")
    print(f"  Max tokens: {max_tokens}")
    print(f"  Stream: {stream}")
    print(f"{'='*60}")

    results = []
    total_start = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []
        for i, prompt in enumerate(prompts):
            future = executor.submit(send_request, url, prompt, max_tokens, stream)
            futures.append(future)

        for i, future in enumerate(concurrent.futures.as_completed(futures)):
            result = future.result()
            results.append(result)
            if (i + 1) % 10 == 0:
                print(f"  Completed: {i+1}/{len(prompts)}")

    total_time = time.perf_counter() - total_start

    # 计算统计
    latencies = [r["latency"] for r in results]
    ttfts = [r["ttft"] for r in results]
    tps_list = [r["tps"] for r in results]
    total_tokens = sum(r["tokens"] for r in results)

    def percentile(data, p):
        sorted_data = sorted(data)
        idx = int(len(sorted_data) * p / 100)
        return sorted_data[min(idx, len(sorted_data) - 1)]

    stats = {
        "label": label,
        "concurrency": concurrency,
        "total_requests": len(prompts),
        "total_time_s": round(total_time, 2),
        "qps": round(len(prompts) / total_time, 2),
        "total_tokens": total_tokens,
        "system_throughput_tps": round(total_tokens / total_time, 2),
        "latency": {
            "p50": round(percentile(latencies, 50), 3),
            "p95": round(percentile(latencies, 95), 3),
            "p99": round(percentile(latencies, 99), 3),
            "mean": round(statistics.mean(latencies), 3),
        },
        "ttft": {
            "p50": round(percentile(ttfts, 50), 3),
            "p95": round(percentile(ttfts, 95), 3),
            "p99": round(percentile(ttfts, 99), 3),
            "mean": round(statistics.mean(ttfts), 3),
        },
        "tps_per_request": {
            "p50": round(percentile(tps_list, 50), 1),
            "p95": round(percentile(tps_list, 95), 1),
            "mean": round(statistics.mean(tps_list), 1),
        },
    }

    print(f"\n--- Results ---")
    print(f"  QPS:              {stats['qps']}")
    print(f"  System TPS:       {stats['system_throughput_tps']} tokens/s")
    print(f"  Latency P50:      {stats['latency']['p50']}s")
    print(f"  Latency P95:      {stats['latency']['p95']}s")
    print(f"  Latency P99:      {stats['latency']['p99']}s")
    print(f"  TTFT P50:         {stats['ttft']['p50']}s")
    print(f"  TTFT P95:         {stats['ttft']['p95']}s")
    print(f"  TPS/request P50:  {stats['tps_per_request']['p50']}")

    return stats


def main():
    parser = argparse.ArgumentParser(description="vLLM Benchmark")
    parser.add_argument("--url", default="http://localhost:8000/v1/chat/completions")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--num-requests", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--output", default="/home/ms/lm/code/v/llm-serving/benchmarks/results.json")
    args = parser.parse_args()

    # 测试 prompts（混合长度，模拟真实场景）
    base_prompts = [
        "What is machine learning?",
        "Explain the difference between TCP and UDP in networking.",
        "Write a Python function to calculate fibonacci numbers.",
        "What are the main components of a transformer architecture?",
        "Explain PagedAttention and why it reduces memory fragmentation.",
        "What is continuous batching in LLM serving?",
        "How does KV cache work in autoregressive language models?",
        "What is the difference between prefill and decode phases?",
        "Explain tensor parallelism in distributed inference.",
        "What is speculative decoding and how does it improve throughput?",
        "Write a binary search algorithm in Python.",
        "Explain the attention mechanism in transformers.",
        "What is FlashAttention and why is it faster?",
        "How does GQA (Grouped Query Attention) reduce memory usage?",
        "What is the role of a scheduler in vLLM?",
    ]

    all_stats = []
    for concurrency in args.concurrency:
        # 重复 prompts 以满足请求数
        prompts = (base_prompts * ((args.num_requests // len(base_prompts)) + 1))[:args.num_requests]
        stats = run_benchmark(
            url=args.url,
            prompts=prompts,
            max_tokens=args.max_tokens,
            concurrency=concurrency,
            stream=args.stream,
            label=f"c{concurrency}",
        )
        all_stats.append(stats)

    # 保存结果
    with open(args.output, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\nResults saved to {args.output}")

    # 打印汇总表
    print(f"\n{'='*80}")
    print(f"{'Concurrency':>12} {'QPS':>8} {'Sys TPS':>10} {'Lat P50':>10} {'Lat P95':>10} {'TTFT P50':>10}")
    print(f"{'='*80}")
    for s in all_stats:
        print(f"{s['concurrency']:>12} {s['qps']:>8} {s['system_throughput_tps']:>10} "
              f"{s['latency']['p50']:>10} {s['latency']['p95']:>10} {s['ttft']['p50']:>10}")


if __name__ == "__main__":
    main()
