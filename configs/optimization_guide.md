# vLLM 性能优化指南

## 1. Continuous Batching
- 默认开启
- 请求完成立即释放资源，新请求动态插入
- 效果：QPS 提升 5-25x

## 2. PagedAttention
- 默认开启
- KV Cache 按页分配，消除显存碎片
- 效果：显存利用率从 20-40% 提升到 95%

## 3. CUDA Graph
- 默认开启 (--enforce-eager=False)
- 预编译计算图，减少 kernel launch 开销
- 效果：Decode 速度提升 10-20%

## 4. FlashAttention
- 通过 xformers 自动启用
- IO-aware attention 实现，减少 HBM 访问
- 效果：Prefill 速度提升 2-3x

## 5. Prefix Caching
- --enable-prefix-caching
- 共享前缀的请求复用 KV Cache
- 效果：Agent 系统中 Prefill 时间减少 50-80%

## 6. Chunked Prefill
- --enable-chunked-prefill
- 长 prompt 分块处理，避免阻塞 Decode
- 效果：长 prompt 场景延迟降低 30-50%

## 7. KV Cache 量化
- --kv-cache-dtype fp8
- KV Cache 用 FP8 存储，显存减半
- 效果：并发数翻倍

## 8. Tensor Parallel
- --tensor-parallel-size N
- 模型切分到多张 GPU
- 效果：大模型部署，延迟降低

## 9. 量化 (AWQ/GPTQ)
- --quantization awq_marlin
- INT4 权重量化
- 效果：显存减半，Decode 速度提升 40%
