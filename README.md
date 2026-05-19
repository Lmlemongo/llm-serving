# 生产级 LLM Serving 系统

> Ubuntu 22.04 / 4x RTX 4090 24GB / CUDA 12.4 / Python 3.10

从零搭建生产级 LLM 推理系统的完整记录，包含 vLLM 部署、量化、PD 分离、压测优化等。

## 环境

- PyTorch 2.5.1+cu124
- vLLM 0.6.6.post1
- transformers 4.45.2
- autoawq 0.2.9

## 快速开始

```bash
conda activate llm_serving
export HF_ENDPOINT=https://hf-mirror.com

# 启动 vLLM
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --host 0.0.0.0 --port 8000 --dtype bfloat16 \
    --gpu-memory-utilization 0.85 --trust-remote-code
```

## 目录结构

```
├── benchmarks/          # 压测脚本
├── configs/             # 配置与优化指南
├── pd-separation/       # PD 分离系统
├── scripts/             # 启动脚本
└── record_debug_lm.md   # 完整搭建记录
```

## 详细文档

完整搭建过程、踩坑记录、原理分析见 [record_debug_lm.md](record_debug_lm.md)

## 相关项目

- [vLLM](https://github.com/vllm-project/vllm)
- [Qwen](https://github.com/QwenLM/Qwen2.5)
- [SGLang](https://github.com/sgl-project/sglang)
- [AutoAWQ](https://github.com/casper-hansen/AutoAWQ)
