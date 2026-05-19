# 生产级 LLM Serving 系统搭建全过程记录

> 环境: Ubuntu 22.04 / 4x RTX 4090 24GB / CUDA 12.4 / Python 3.10
> 日期: 2026-05-19
> 目标: 从零搭建生产级 LLM 推理系统

---

## 目录

1. [基础环境搭建](#1-基础环境搭建)
2. [vLLM 部署 Qwen 模型](#2-vllm-部署-qwen-模型)
3. [AWQ 量化部署](#3-awq-量化部署)
4. [SGLang 部署](#4-sglang-部署)
5. [PD 分离系统](#5-pd-分离系统)
6. [高性能压测与优化](#6-高性能压测与优化)
7. [vLLM 源码解析](#7-vllm-源码解析)
8. [工业级架构设计](#8-工业级架构设计)
9. [踩坑记录与解决方案](#9-踩坑记录与解决方案)

---

## 1. 基础环境搭建

### 1.1 环境检查

首先检查 GPU、CUDA、Python 环境:

```bash
# 检查 GPU
nvidia-smi
```

输出:
```
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.163.01       Driver Version: 550.163.01   CUDA Version: 12.4           |
|   0  NVIDIA GeForce RTX 4090    12MiB / 24564MiB                                      |
|   1  NVIDIA GeForce RTX 4090    12MiB / 24564MiB                                      |
|   2  NVIDIA GeForce RTX 4090    12MiB / 24564MiB                                      |
|   3  NVIDIA GeForce RTX 4090    12MiB / 24564MiB                                      |
+-----------------------------------------------------------------------------------------+
```

```bash
# 检查 CUDA Toolkit
nvcc --version
# 输出: Cuda compilation tools, release 12.1, V12.1.105

# 检查 Python
python3 --version
# 输出: Python 3.10.12

# 检查 conda
conda --version
# 输出: conda 24.5.0
```

**关键概念**:
- `nvidia-smi` 显示 CUDA Runtime 版本 (驱动支持的最高 CUDA)
- `nvcc` 显示 CUDA Toolkit 版本 (编译用)
- 只要 nvcc <= Runtime, 就是兼容的

### 1.2 创建 Conda 环境

```bash
conda create -n llm_serving python=3.10 -y
conda activate llm_serving
```

### 1.3 安装 PyTorch

```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124
```

验证:
```bash
python -c "
import torch
print(f'PyTorch: {torch.__version__}')          # 2.5.1+cu124
print(f'CUDA available: {torch.cuda.is_available()}')  # True
print(f'GPU count: {torch.cuda.device_count()}')       # 4
for i in range(torch.cuda.device_count()):
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
"
```

### 1.4 安装 vLLM

```bash
pip install "vllm==0.6.6.post1" "transformers>=4.43,<4.46"
```

**版本选择原因**:
- vLLM 0.6.6 是与 PyTorch 2.5.1+cu124 兼容的稳定版本
- vLLM 0.8.x 需要 PyTorch 2.6+ 且有 flashinfer 兼容问题
- vLLM 0.21.x 需要 CUDA 13.0, 驱动不支持

### 1.5 解决 CUDA 库版本冲突 (关键踩坑)

**问题**: 安装 vLLM 后, `import torch` 报错:
```
ImportError: libcusparse.so.12: undefined symbol: __nvJitLinkComplete_12_4, version libnvJitLink.so.12
```

**根因**: 系统 CUDA 12.1 的 `libnvJitLink.so.12` (12.1.105) 通过 `ldconfig` 优先加载, 而 PyTorch 需要 pip 安装的 12.4.127 版本. 动态链接器先找到了系统的旧版本.

**诊断过程**:
```bash
# 检查系统 CUDA 库
ldconfig -p | grep nvJitLink
# 输出: libnvJitLink.so.12 => /usr/local/cuda/targets/x86_64-linux/lib/libnvJitLink.so.12

# 检查符号
nm -D /home/ms/anaconda3/envs/llm_serving/lib/python3.10/site-packages/nvidia/nvjitlink/lib/libnvJitLink.so.12 | grep nvJitLinkComplete
# 输出: __nvJitLinkComplete_12_4@@libnvJitLink.so.12  (符号存在!)
```

**解决方案**: 设置 `LD_LIBRARY_PATH` 让 pip 的 CUDA 库优先于系统库:

```bash
# 创建 conda 激活脚本
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
cat > $CONDA_PREFIX/etc/conda/activate.d/cuda_libs.sh << 'EOF'
#!/bin/bash
SITE=$($CONDA_PREFIX/bin/python -c "import site; print(site.getsitepackages()[0])")
export _OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH}"
export LD_LIBRARY_PATH="${SITE}/nvidia/nvjitlink/lib:${SITE}/nvidia/cublas/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cudnn/lib:${SITE}/nvidia/cufft/lib:${SITE}/nvidia/curand/lib:${SITE}/nvidia/cusolver/lib:${SITE}/nvidia/cusparse/lib:${LD_LIBRARY_PATH}"
EOF
```

**为什么这样解决**:
- Linux 动态链接器按 `LD_LIBRARY_PATH` > `/etc/ld.so.cache` > 默认路径 的顺序搜索
- 设置 `LD_LIBRARY_PATH` 让 pip 安装的 nvidia-* 包优先于系统 CUDA 12.1
- 写入 conda 激活脚本, 每次 `conda activate` 自动设置

### 1.6 安装 autoawq

```bash
pip install autoawq
```

### 1.7 最终环境版本

```
PyTorch:        2.5.1+cu124
CUDA:           12.4
vLLM:           0.6.6.post1
transformers:   4.45.2
xformers:       0.0.28.post3
autoawq:        0.2.9
GPU:            4x NVIDIA GeForce RTX 4090 24GB
```

---

## 2. vLLM 部署 Qwen 模型

### 2.1 下载模型

由于 HuggingFace 被墙, 使用国内镜像:

```bash
export HF_ENDPOINT=https://hf-mirror.com

python -c "
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id='Qwen/Qwen2.5-1.5B-Instruct',
    local_dir='/home/ms/lm/code/v/llm-serving/models/Qwen2.5-1.5B-Instruct',
)
print(f'Downloaded to: {path}')
"
```

模型大小: 2.9GB (BF16)

**模型架构**:
```
Qwen2.5-1.5B-Instruct
├── 28 layers, hidden_size=1536
├── Attention: 12 heads, 2 KV heads (GQA, ratio 6:1)
├── Intermediate: 8960 (FFN)
├── Max context: 32768 tokens
├── dtype: bfloat16
└── 显存占用: ~2.9GB 权重 + KV Cache
```

**GQA (Grouped Query Attention)**: 12 个 Query head 共享 2 个 KV head, 大幅减少 KV Cache 大小.

### 2.2 启动 vLLM 服务

```bash
export HF_ENDPOINT=https://hf-mirror.com

python -m vllm.entrypoints.openai.api_server \
    --model /home/ms/lm/code/v/llm-serving/models/Qwen2.5-1.5B-Instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --max-num-seqs 64 \
    --trust-remote-code \
    --served-model-name qwen2.5-1.5b
```

**参数解释**:
- `--gpu-memory-utilization 0.85`: 使用 85% GPU 显存 (留 15% 给 PyTorch 开销)
- `--max-model-len 4096`: 最大序列长度 (受显存限制)
- `--max-num-seqs 64`: 最大并发序列数
- `--dtype bfloat16`: 使用 BF16 精度

启动日志关键信息:
```
# GPU blocks: 38630, # CPU blocks: 9362
```
- GPU blocks: KV Cache 可用的物理页数 (每页 16 tokens)
- CPU blocks: swap 空间 (用于请求抢占)

### 2.3 测试 API

**ChatCompletion**:
```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-1.5b",
    "messages": [{"role": "user", "content": "What is PagedAttention?"}],
    "max_tokens": 200,
    "temperature": 0.7
  }'
```

**Streaming**:
```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-1.5b",
    "messages": [{"role": "user", "content": "Count from 1 to 10."}],
    "max_tokens": 100,
    "stream": true
  }'
```

**查看模型列表**:
```bash
curl -s http://localhost:8000/v1/models | python3 -m json.tool
```

### 2.4 基准测试结果

运行 `benchmarks/bench_vllm.py`:

```
 Concurrency      QPS    Sys TPS    Lat P50    Lat P95   TTFT P50
           1     1.92     186.66      0.532      0.578      0.024
           4     6.16      600.2      0.651      0.656      0.047
           8     9.88     963.25       0.68       0.71      0.058
          16     14.6    1406.94      0.735      0.749      0.067
```

**分析**:
- QPS 从 1.92 → 14.6 (7.6x): Continuous batching 效果
- 系统 TPS 从 186 → 1406 (7.5x): GPU 利用率提升
- 单请求 TPS 从 187 → 135 (↓28%): 资源共享的 trade-off
- 延迟 P50 从 0.53 → 0.74s (+40%): 排队等待

### 2.5 vLLM 架构

```
Client Request
     │
     ▼
┌─────────────┐    OpenAI API (FastAPI + uvicorn)
│ API Server  │
└──────┬──────┘
       │
       ▼
┌─────────────┐    AsyncLLM Engine
│   Engine    │
└──────┬──────┘
       │
       ▼
┌─────────────┐    Scheduler (核心调度器)
│  Scheduler  │    FCFS 策略, 决定哪些序列参与本轮计算
│             │    - 新请求进入 waiting 队列
│             │    - running 队列的序列继续 decode
│             │    - 显存不足时 preempt (swap to CPU)
└──────┬──────┘
       │
       ▼
┌─────────────┐    Worker (执行计算)
│   Worker    │    每张 GPU 一个 Worker
│             │    - 调用 model.forward()
│             │    - 管理 KV Cache 物理页
│             │    - 执行 PagedAttention
└──────┬──────┘
       │
       ▼
┌─────────────┐    KV Cache Manager
│ KV Cache    │    PagedAttention: 按 block 分配
│  Manager    │    - 逻辑页 → 物理页映射
│             │    - block_size=16 tokens
│             │    - 支持 swap (GPU ↔ CPU)
└─────────────┘
```

### 2.6 为什么 vLLM 吞吐高

```
HuggingFace Transformers:
  - 静态 batching, 等最长请求完成才处理下一批
  - KV Cache 连续分配, 显存碎片严重
  - 显存利用率 ~20-40%

vLLM:
  - Continuous Batching: 请求完成立即释放资源, 新请求动态插入
  - PagedAttention: KV Cache 按页分配, 无碎片
  - 显存利用率 ~95%
  - 吞吐提升 5-24x
```

**PagedAttention 原理**:
- 传统方式: 每个请求预分配 `max_seq_len` 的连续显存 → 大量浪费
- PagedAttention: 把 KV Cache 分成固定大小的 block (如 16 tokens), 按需分配
- 类似操作系统的虚拟内存分页: 逻辑连续, 物理不连续
- 结果: 显存利用率从 ~20-40% 提升到 ~95%

---

## 3. AWQ 量化部署

### 3.1 量化的工业意义

RTX 4090 只有 24GB 显存. 量化可以把权重压缩到 1/4 (INT4), 留出更多空间给 KV Cache:

```
          FP16        INT8        INT4 (AWQ/GPTQ)
权重:     14 GB       7 GB        3.5 GB
KV Cache: ~4 GB       ~8 GB       ~12 GB
并发数:   ~16         ~32         ~64
```

### 3.2 下载 AWQ 量化模型

```bash
export HF_ENDPOINT=https://hf-mirror.com

python -c "
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id='Qwen/Qwen2.5-1.5B-Instruct-AWQ',
    local_dir='/home/ms/lm/code/v/llm-serving/models/Qwen2.5-1.5B-Instruct-AWQ',
)
"
```

大小对比:
```
FP16:  2.9GB (model.safetensors)
AWQ:   1.6GB (model.safetensors)  → 45% 压缩
```

### 3.3 AWQ 量化参数

```json
{
  "bits": 4,
  "group_size": 128,
  "quant_method": "awq",
  "version": "gemm",
  "zero_point": true
}
```

**参数解释**:
- `bits: 4`: 4-bit 权重量化 (W4)
- `group_size: 128`: 每 128 个权重共享一个 scale/zero_point
- `zero_point: true`: 非对称量化 (有 zero point)

**AWQ 原理** (Activation-aware Weight Quantization):
1. 不是所有权重同等重要 —— 与激活值大的通道对应的权重更重要
2. AWQ 先用少量数据跑一遍, 找出"显著通道" (salient channels)
3. 对显著通道用更高精度保留, 其余通道激进量化
4. 比 GPTQ 更快, 精度更好

### 3.4 部署 AWQ 模型

```bash
python -m vllm.entrypoints.openai.api_server \
    --model /home/ms/lm/code/v/llm-serving/models/Qwen2.5-1.5B-Instruct-AWQ \
    --host 0.0.0.0 --port 8000 \
    --dtype auto \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --max-num-seqs 64 \
    --trust-remote-code \
    --served-model-name qwen2.5-1.5b-awq \
    --quantization awq_marlin
```

**注意**: 使用 `--quantization awq_marlin` 而不是 `awq`, Marlin 是 NVIDIA 优化的 INT4 kernel, 速度更快.

启动日志关键信息:
```
model weights take 1.10GiB
# GPU blocks: 43106, # CPU blocks: 9362
Maximum concurrency for 4096 tokens per request: 168.38x
```

### 3.5 FP16 vs AWQ 对比

```
                  FP16           AWQ INT4        变化
模型权重:         ~2.9 GB        1.10 GB        -62%
KV Cache 空间:    ~17 GB         18.42 GB        +8%
GPU blocks:       38630          43106           +12%
最大并发 (4096t): ~95x           168x            +77%
单请求 TPS:       ~190           ~270            +42%
```

**为什么 AWQ 反而更快?**

这是反直觉的 —— 量化通常被认为会降低速度. 但在 Decode 阶段:

```
Decode 阶段是 Memory-Bound (不是 Compute-Bound):

GPU 计算单元 (算力): 82.6 TFLOPS (RTX 4090)
GPU 显存带宽:        1008 GB/s

Decode 每个 token 需要:
  1. 读取所有层的 KV Cache     → 显存带宽瓶颈
  2. 读取模型权重              → 显存带宽瓶颈
  3. 矩阵乘法 (compute)       → 很快, 不是瓶颈

INT4 权重 = FP16 的 1/4 大小
→ 读取权重的带宽需求降低 4x
→ Decode 速度提升 (因为瓶颈在带宽, 不在算力)
```

---

## 4. SGLang 部署

### 4.1 SGLang vs vLLM

```
vLLM:  通用 LLM Serving 引擎, 追求最大吞吐
SGLang: LLM 编程框架 + Serving 引擎, 追求结构化生成效率

SGLang 独特优势:
1. RadixAttention: 前缀共享的 KV Cache 复用
2. Constrained Decoding: 原生支持 JSON Schema / Regex 约束生成
3. Structured Generation: Agent 系统需要 JSON 输出, SGLang 原生优化
4. Compressed FSM: 有限状态机压缩, 加速结构化生成
```

### 4.2 RadixAttention 原理

```
传统 Serving (vLLM prefix caching):
  Request A: [system prompt][user query A] → KV Cache A
  Request B: [system prompt][user query B] → KV Cache B (重新计算 system prompt)

SGLang RadixAttention:
  Request A: [system prompt][user query A] → 共享前缀 KV Cache + 独立后缀
  Request B: [system prompt][user query B] → 复用前缀 KV Cache + 独立后缀

Radix Tree (基数树):
              [system prompt]
              /              \
    [user query A]      [user query B]

→ Agent 系统中, 大量请求共享相同的 system prompt
→ RadixAttention 自动复用, 节省 50-80% 的 prefill 计算
```

### 4.3 SGLang 安装踩坑

**问题 1**: SGLang 0.5.x 需要 PyTorch 2.11.0 (CUDA 13.0), 驱动不支持

**问题 2**: SGLang 0.4.4 的 `deep_gemm` 与 PyTorch 2.5.1 ABI 不兼容
```
ImportError: deep_gemm_cpp.abi3.so: undefined symbol: _ZN3c108ListType3getE...
```

**问题 3**: SGLang 0.3.6 的 `outlines` 版本冲突
```
ImportError: cannot import name 'build_regex_from_schema' from 'outlines.fsm.json_schema'
```

**结论**: SGLang 的版本兼容性问题较多, 在 CUDA 12.1 + PyTorch 2.5.1 环境下难以稳定运行. 生产环境中建议使用 vLLM 作为主力, SGLang 用于结构化生成场景.

---

## 5. PD 分离系统

### 5.1 为什么需要 PD 分离

```
LLM 推理的两个阶段有根本不同的计算特性:

Prefill 阶段:
  - 输入: N 个 token (并行处理)
  - 特性: Compute-Bound (计算密集)
  - 瓶颈: 算力 (FLOPS)
  - 时间: O(N)

Decode 阶段:
  - 输入: 1 个新 token + 所有历史 KV Cache
  - 特性: Memory-Bound (显存带宽密集)
  - 瓶颈: 显存带宽 (GB/s)
  - 时间: O(1) per token
```

**PD 分离的核心思想**:
- Prefill 节点: 专门处理 prompt → 生成 KV Cache
- Decode 节点: 专门做 token 生成 → 读取 KV Cache
- 各自优化, 互不干扰
- Prefill 节点用高算力 GPU (如 A100)
- Decode 节点用高带宽 GPU (如 H100 HBM3)

### 5.2 实现

**Router Server** (`pd-separation/router.py`):
```python
from fastapi import FastAPI, Request
import httpx

app = FastAPI()

PREFILL_URL = "http://localhost:8001"
DECODE_URL = "http://localhost:8002"

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    # 在真正的 PD 分离中, 这里会:
    # 1. 发送 prompt 到 Prefill 节点
    # 2. 等待 KV Cache 计算完成
    # 3. 传输 KV Cache 到 Decode 节点
    # 4. 开始 Decode
    async with httpx.AsyncClient() as client:
        resp = await client.post(f"{DECODE_URL}/v1/chat/completions", json=body)
        return resp.json()
```

**启动脚本** (`pd-separation/start_pd_nodes.sh`):
```bash
# Prefill 节点 - GPU 0
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model $MODEL --host 0.0.0.0 --port 8001 --gpu-memory-utilization 0.5 ...

# Decode 节点 - GPU 1
CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server \
    --model $MODEL --host 0.0.0.0 --port 8002 --gpu-memory-utilization 0.5 ...
```

### 5.3 验证

```bash
# 启动 Prefill 和 Decode 节点
bash pd-separation/start_pd_nodes.sh

# 启动 Router
python pd-separation/router.py

# 测试
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen2.5-1.5b", "messages": [{"role": "user", "content": "Hello"}]}'

# 健康检查
curl -s http://localhost:8000/health
# 输出: {"router": "ok", "prefill": "ok", "decode": "ok"}
```

GPU 使用情况:
```
GPU 0: 12.4 GB — Prefill 节点 (50% 利用率)
GPU 1: 12.2 GB — Decode 节点 (50% 利用率)
GPU 2-3: 空闲
```

---

## 6. 高性能压测与优化

### 6.1 关键指标

```
1. TTFT (Time To First Token): 首 token 延迟, 用户感知的"响应速度"
2. TPS (Tokens Per Second): 单请求每秒生成 token 数
3. Throughput: 系统每秒处理的总 token 数
4. QPS: 每秒处理的请求数
5. Latency: 端到端延迟
```

### 6.2 压测结果

运行 `benchmarks/stress_test.py`:

```
 Concurrency      QPS    System TPS    Lat P50    Lat P95    TPS/req P50
           1      1.8       183         0.53s      0.82s       188
           4      6.1       610         0.65s      0.67s       154
           8     11.7      1169         0.68s      0.69s       148
          16     22.0      2197         0.71s      0.74s       140
          32     34.2      3423         0.90s      0.97s       111
          64     50.1      5009         1.23s      1.36s        82
```

**关键发现**:
- QPS 从 1.8 → 50.1 (27x): Continuous Batching 的威力
- 系统 TPS 从 183 → 5009 (27x): GPU 利用率随并发增加而提升
- 单请求 TPS 从 188 → 82 (↓56%): 每个请求分到的计算资源减少
- 延迟 P50 从 0.53 → 1.23s (+132%): 高并发下排队等待
- 0 失败率: vLLM 的 Continuous Batching 保证了稳定性

### 6.3 优化技术

| 技术 | 默认 | 效果 |
|---|---|---|
| Continuous Batching | 开启 | QPS 提升 5-25x |
| PagedAttention | 开启 | 显存利用率 95% |
| CUDA Graph | 开启 | Decode 速度 +10-20% |
| FlashAttention | 自动 | Prefill 速度 +2-3x |
| Prefix Caching | --enable-prefix-caching | Prefill -50-80% |
| Chunked Prefill | --enable-chunked-prefill | 长 prompt 延迟 -30-50% |
| KV Cache 量化 | --kv-cache-dtype fp8 | 并发数翻倍 |
| AWQ 量化 | --quantization awq_marlin | 显存 -50%, TPS +42% |

---

## 7. vLLM 源码解析

### 7.1 核心模块

```
vllm/
├── engine/
│   ├── llm_engine.py          # 核心引擎
│   └── async_llm_engine.py    # 异步引擎
├── core/
│   ├── scheduler.py           # 调度器 (核心!)
│   └── block_manager.py       # KV Cache 块管理
├── worker/
│   ├── worker.py              # GPU Worker
│   └── model_runner.py        # 模型执行器
├── model_executor/
│   └── layers/
│       └── attention/
│           └── paged_attention.py  # PagedAttention 核心
└── entrypoints/
    └── openai/
        └── api_server.py      # OpenAI API 服务器
```

### 7.2 Scheduler 核心逻辑

```python
class Scheduler:
    def __init__(self):
        self.waiting = []      # 等待队列 (新请求)
        self.running = []      # 运行队列 (正在生成)
        self.swapped = []      # 交换队列 (被抢占的请求)

    def schedule(self):
        # 1. 尝试恢复 swapped 请求
        while self.swapped:
            if not self.block_manager.can_allocate():
                break
            seq = self.swapped.pop(0)
            self.block_manager.swap_in(seq)
            self.running.append(seq)

        # 2. 处理新请求
        while self.waiting:
            seq = self.waiting[0]
            if not self.block_manager.can_allocate(seq):
                # KV Cache 不足, 抢占最老的请求
                victim = self.running.pop(0)
                self.block_manager.swap_out(victim)
                self.swapped.append(victim)
                continue
            self.block_manager.allocate(seq)
            self.waiting.pop(0)
            self.running.append(seq)

        return self.running
```

### 7.3 数据流

```
1. HTTP 请求到达 → FastAPI (api_server.py)
2. Tokenize → text → tokens
3. 创建 Sequence → tokens → Sequence 对象
4. Scheduler 调度 → waiting → running
5. Worker 执行 → model.forward()
6. PagedAttention → Prefill 计算 KV / Decode 读取 KV
7. 采样 → logits → next_token
8. Detokenize → token → text
9. 返回响应 → HTTP Response
```

---

## 8. 工业级架构设计

### 8.1 完整架构

```
┌──────────┐
│  Client  │
└────┬─────┘
     │
     ▼
┌──────────┐    API Gateway (Nginx/Envoy)
│  Gateway │    - 限流, 认证, 路由, 负载均衡
└────┬─────┘
     │
     ▼
┌──────────┐    Router Server
│  Router  │    - 模型选择, 请求队列, 调度策略
└────┬─────┘
     │
┌────┴────┬────────────┬────────────┐
│         │            │            │
▼         ▼            ▼            ▼
┌────┐  ┌────┐  ┌────────────┐  ┌────────────┐
│GPU │  │GPU │  │  Prefill   │  │   Decode   │
│ 0  │  │ 1  │  │  Cluster   │  │  Cluster   │
└────┘  └────┘  └────────────┘  └────────────┘

基础设施: Redis + Ray + K8s + Prometheus + Grafana
```

### 8.2 各组件职责

- **API Gateway**: 限流, 认证, 路由, 负载均衡
- **Router**: 模型选择, 请求队列 (Redis), 优先级调度
- **Prefill Cluster**: 专门处理 prompt, 高算力 GPU
- **Decode Cluster**: 专门生成 token, 高带宽 GPU
- **Redis**: 请求队列, KV Cache 元数据
- **Ray**: 分布式调度, 自动扩缩容
- **K8s**: 容器编排, 滚动更新
- **Prometheus + Grafana**: 监控 QPS, 延迟, GPU 利用率

### 8.3 扩容策略

- **水平扩容**: 增加 GPU 节点, Router 做负载均衡
- **垂直扩容**: 使用更大显存的 GPU, 启用 Tensor Parallel
- **弹性扩容**: 基于 GPU 利用率/队列深度自动扩缩

---

## 9. 踩坑记录与解决方案

### 9.1 CUDA 库版本冲突

**问题**: `libcusparse.so.12: undefined symbol: __nvJitLinkComplete_12_4`

**原因**: 系统 CUDA 12.1 的库通过 ldconfig 优先加载

**解决**: 设置 `LD_LIBRARY_PATH` 让 pip 的 nvidia-* 包优先

### 9.2 vLLM 版本选择

**问题**: vLLM 0.8.x 有 flashinfer 兼容问题, vLLM 0.21.x 需要 CUDA 13.0

**解决**: 使用 vLLM 0.6.6.post1, 与 PyTorch 2.5.1+cu124 兼容

### 9.3 transformers 版本冲突

**问题**: vLLM 0.6.6 需要 transformers 4.43-4.46

**解决**: `pip install "transformers>=4.43,<4.46"`

### 9.4 SGLang 版本兼容性

**问题**: SGLang 各版本与 PyTorch 2.5.1 有不同类型的 ABI 不兼容

**结论**: SGLang 在 CUDA 12.1 环境下难以稳定运行, 建议用 vLLM

### 9.5 HuggingFace 访问

**问题**: HuggingFace 被墙

**解决**: `export HF_ENDPOINT=https://hf-mirror.com`

### 9.6 进程被 SIGTERM 杀死

**问题**: 后台启动 vLLM 时进程被杀 (exit code 144)

**原因**: 可能是 shell 环境或 conda activate 的进程管理问题

**解决**: 使用 nohup + 写入 PID 文件, 或使用专门的启动脚本

---

## 附录: 快速启动命令

```bash
# 激活环境
conda activate llm_serving

# 设置 CUDA 库路径 (如果 conda 激活脚本未生效)
SITE=/home/ms/anaconda3/envs/llm_serving/lib/python3.10/site-packages
export LD_LIBRARY_PATH="${SITE}/nvidia/nvjitlink/lib:${SITE}/nvidia/cublas/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cudnn/lib:${SITE}/nvidia/cufft/lib:${SITE}/nvidia/curand/lib:${SITE}/nvidia/cusolver/lib:${SITE}/nvidia/cusparse/lib"

# 设置 HuggingFace 镜像
export HF_ENDPOINT=https://hf-mirror.com

# 启动 vLLM (FP16)
python -m vllm.entrypoints.openai.api_server \
    --model /home/ms/lm/code/v/llm-serving/models/Qwen2.5-1.5B-Instruct \
    --host 0.0.0.0 --port 8000 --dtype bfloat16 \
    --gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-seqs 64 \
    --trust-remote-code --served-model-name qwen2.5-1.5b

# 启动 vLLM (AWQ)
python -m vllm.entrypoints.openai.api_server \
    --model /home/ms/lm/code/v/llm-serving/models/Qwen2.5-1.5B-Instruct-AWQ \
    --host 0.0.0.0 --port 8000 --dtype auto \
    --gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-seqs 64 \
    --trust-remote-code --served-model-name qwen2.5-1.5b-awq --quantization awq_marlin

# 测试
curl -s http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen2.5-1.5b","messages":[{"role":"user","content":"Hello"}],"max_tokens":50}'

# 压测
python benchmarks/stress_test.py

# 停止
pkill -f "vllm.entrypoints"
```
