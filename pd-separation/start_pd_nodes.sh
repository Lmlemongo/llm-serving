#!/bin/bash
# PD 分离节点启动脚本

export SITE=/home/ms/anaconda3/envs/llm_serving/lib/python3.10/site-packages
export LD_LIBRARY_PATH="${SITE}/nvidia/nvjitlink/lib:${SITE}/nvidia/cublas/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cudnn/lib:${SITE}/nvidia/cufft/lib:${SITE}/nvidia/curand/lib:${SITE}/nvidia/cusolver/lib:${SITE}/nvidia/cusparse/lib"
export HF_ENDPOINT=https://hf-mirror.com
PYTHON=/home/ms/anaconda3/envs/llm_serving/bin/python
MODEL="/home/ms/lm/code/v/llm-serving/models/Qwen2.5-1.5B-Instruct"

# 停止已有
pkill -f "vllm.entrypoints" 2>/dev/null || true
pkill -f "router.py" 2>/dev/null || true
sleep 2

echo "Starting Prefill node on GPU 0, port 8001..."
CUDA_VISIBLE_DEVICES=0 $PYTHON -m vllm.entrypoints.openai.api_server \
    --model $MODEL --host 0.0.0.0 --port 8001 --dtype bfloat16 \
    --gpu-memory-utilization 0.5 --max-model-len 4096 --max-num-seqs 32 \
    --trust-remote-code --served-model-name qwen2.5-1.5b \
    > /tmp/prefill.log 2>&1 &
echo "Prefill PID=$!"

echo "Starting Decode node on GPU 1, port 8002..."
CUDA_VISIBLE_DEVICES=1 $PYTHON -m vllm.entrypoints.openai.api_server \
    --model $MODEL --host 0.0.0.0 --port 8002 --dtype bfloat16 \
    --gpu-memory-utilization 0.5 --max-model-len 4096 --max-num-seqs 64 \
    --trust-remote-code --served-model-name qwen2.5-1.5b \
    > /tmp/decode.log 2>&1 &
echo "Decode PID=$!"

echo "Waiting for nodes..."
sleep 50

echo "Checking Prefill..."
curl -s http://localhost:8001/v1/models | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null || echo "Prefill not ready"

echo "Checking Decode..."
curl -s http://localhost:8002/v1/models | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null || echo "Decode not ready"
