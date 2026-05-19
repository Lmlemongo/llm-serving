#!/bin/bash
# vLLM OpenAI API Server 启动脚本
#
# 架构：
#   Client → OpenAI API (FastAPI) → vLLM Engine → Scheduler → Worker → GPU
#
# 关键参数解释：
#   --model: 模型路径（本地或 HuggingFace Hub）
#   --host/--port: API 监听地址
#   --tensor-parallel-size: Tensor Parallel 并行度（几张 GPU）
#   --gpu-memory-utilization: GPU 显存使用比例（0.0-1.0）
#   --max-num-seqs: 最大并发序列数（影响吞吐）
#   --max-num-batched-tokens: 每批最大 token 数
#   --dtype: 数据类型（auto/float16/bfloat16）
#   --enforce-eager: 禁用 CUDA Graph（调试用）
#   --max-model-len: 最大序列长度（受显存限制）

export HF_ENDPOINT=https://hf-mirror.com

MODEL_PATH="/home/ms/lm/code/v/llm-serving/models/Qwen2.5-1.5B-Instruct"

python -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --max-num-seqs 64 \
    --trust-remote-code \
    --served-model-name qwen2.5-1.5b
