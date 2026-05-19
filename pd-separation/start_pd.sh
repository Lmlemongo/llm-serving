#!/bin/bash
# PD 分离启动脚本
#
# 启动 3 个服务:
#   1. Prefill 节点 (port 8001) - 专门处理 prompt
#   2. Decode 节点 (port 8002) - 专门生成 token
#   3. Router (port 8000) - 路由调度
#
# 在真正的生产环境中:
#   - Prefill 和 Decode 可以部署在不同的机器上
#   - KV Cache 通过 RDMA/NVLink 高速传输
#   - Router 可以用 Nginx/Envoy 替代

set -e

MODEL_PATH="/home/ms/lm/code/v/llm-serving/models/Qwen2.5-1.5B-Instruct"
export HF_ENDPOINT=https://hf-mirror.com

echo "=== Starting PD Separation System ==="

# 停止已有服务
pkill -f "vllm.entrypoints" 2>/dev/null || true
pkill -f "router.py" 2>/dev/null || true
sleep 2

echo "[1/3] Starting Prefill Node on port 8001..."
python -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --host 0.0.0.0 --port 8001 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.4 \
    --max-model-len 4096 \
    --max-num-seqs 32 \
    --trust-remote-code \
    --served-model-name qwen2.5-1.5b \
    > /tmp/prefill_node.log 2>&1 &
PREFILL_PID=$!
echo "  Prefill PID: $PREFILL_PID"

echo "[2/3] Starting Decode Node on port 8002..."
python -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --host 0.0.0.0 --port 8002 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.4 \
    --max-model-len 4096 \
    --max-num-seqs 64 \
    --trust-remote-code \
    --served-model-name qwen2.5-1.5b \
    > /tmp/decode_node.log 2>&1 &
DECODE_PID=$!
echo "  Decode PID: $DECODE_PID"

echo "[3/3] Waiting for nodes to be ready..."
for i in $(seq 1 60); do
    sleep 3
    PREFILL_OK=$(curl -s http://localhost:8001/health 2>/dev/null | grep -c "ok" || echo 0)
    DECODE_OK=$(curl -s http://localhost:8002/health 2>/dev/null | grep -c "ok" || echo 0)
    if [ "$PREFILL_OK" -gt 0 ] && [ "$DECODE_OK" -gt 0 ]; then
        echo "  Both nodes ready after $((i*3))s!"
        break
    fi
    echo "  Waiting... (prefill=$PREFILL_OK, decode=$DECODE_OK)"
done

echo ""
echo "=== PD Separation System Ready ==="
echo "  Prefill Node: http://localhost:8001"
echo "  Decode Node:  http://localhost:8002"
echo "  Router:       http://localhost:8000 (start with: python router.py)"
