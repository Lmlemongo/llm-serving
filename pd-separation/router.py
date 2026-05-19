"""
PD 分离 Router Server

架构:
  Client → Router (port 8000) → Prefill Node (port 8001)
                              → Decode Node (port 8002)

工作流:
  1. Client 发送请求到 Router
  2. Router 将 prompt 发送到 Prefill 节点获取 prompt tokens
  3. Router 将生成请求发送到 Decode 节点
  4. Decode 节点生成 token 流，Router 转发给 Client

在实际生产中:
  - Prefill 和 Decode 可以是不同的 GPU 集群
  - KV Cache 通过高速网络（RDMA/NVLink）传输
  - 这里用 HTTP 模拟，但架构是相同的
"""

import time
import json
import asyncio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse

app = FastAPI(title="PD Separation Router")

# 配置
PREFILL_URL = "http://localhost:8001"  # Prefill 节点
DECODE_URL = "http://localhost:8002"   # Decode 节点
MODEL_NAME = "qwen2.5-1.5b"


@app.get("/v1/models")
async def list_models():
    """返回可用模型列表"""
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{DECODE_URL}/v1/models")
        return resp.json()


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    PD 分离的核心路由逻辑:

    工业级实现中，这里会:
    1. 将 prompt 发送到 Prefill 节点计算 KV Cache
    2. 通过 KV Cache Transfer (RDMA/NVLink) 将 KV Cache 传到 Decode 节点
    3. Decode 节点基于 KV Cache 生成 token

    简化实现: 直接将完整请求转发到 Decode 节点
    (因为单机环境下 Prefill 和 Decode 共享同一个模型)
    """
    body = await request.json()
    stream = body.get("stream", False)

    # 记录请求到达时间
    start_time = time.perf_counter()

    # 在真正的 PD 分离中，这里会:
    # 1. 发送 prompt 到 Prefill 节点
    # 2. 等待 KV Cache 计算完成
    # 3. 传输 KV Cache 到 Decode 节点
    # 4. 开始 Decode

    # 简化: 直接转发到 Decode 节点
    target_url = f"{DECODE_URL}/v1/chat/completions"

    if stream:
        return StreamingResponse(
            stream_from_upstream(target_url, body, start_time),
            media_type="text/event-stream",
        )
    else:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(target_url, json=body)
            result = resp.json()

            # 添加路由信息
            result["_router"] = {
                "prefill_url": PREFILL_URL,
                "decode_url": DECODE_URL,
                "router_latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
            }
            return result


async def stream_from_upstream(url, body, start_time):
    """流式转发响应"""
    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", url, json=body) as resp:
            async for line in resp.aiter_lines():
                if line:
                    yield line + "\n\n"


@app.get("/health")
async def health():
    """健康检查: 检查 Prefill 和 Decode 节点状态"""
    status = {"router": "ok", "prefill": "unknown", "decode": "unknown"}

    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            resp = await client.get(f"{PREFILL_URL}/health")
            status["prefill"] = "ok" if resp.status_code == 200 else "error"
        except Exception:
            status["prefill"] = "unreachable"

        try:
            resp = await client.get(f"{DECODE_URL}/health")
            status["decode"] = "ok" if resp.status_code == 200 else "error"
        except Exception:
            status["decode"] = "unreachable"

    return status


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
