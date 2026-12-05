# inference-acceleration

An experimental C++20 and CUDA kernel suite exploring memory- and compute-efficient Large Language Model (LLM) inference.

## Overview

Built from scratch with zero deep learning framework dependencies (no `libtorch`, cuDNN, or FlashAttention wrappers), this project investigates both exact and approximate GPU kernel optimizations across prefill and decode inference regimes:

1. **Naive Multi-Head Self-Attention (Baseline)**: Standard multi-pass attention ($Q K^T \rightarrow \text{Softmax} \rightarrow P V$) that materializes the $O(N^2)$ attention score matrix in global GPU memory (HBM).
2. **Fused FlashAttention & Experimental Online-Softmax Tile Pruning**: Tiled, single-pass attention using on-chip Shared Memory (SRAM), warp-level reductions, and online softmax—augmented with **CTA-uniform dynamic KV-tile pruning** (inspired by power-law attention sparsity / SpargeAttn) to explore the accuracy vs. HBM-traffic / speedup Pareto frontier.
3. **Tensor Core (`nvcuda::wmma`) & INT4 Quantized GEMM**: Hardware-accelerated FP16 matrix multiplication via Tensor Cores and a weight-only INT4 (`W4A16`) GEMM kernel with on-the-fly register dequantization for memory-bound LLM decoding.
4. **Benchmark, Pareto & Nsight Compute Profiling Suite**: Standalone C++ harness and profiling scripts measuring latency, TFLOPs, HBM read/bandwidth reduction, warp execution efficiency, shared memory bank conflicts, SM occupancy, Roofline utilization, and Accuracy-vs-Speedup Pareto curves against cuBLAS baselines.

## Documentation

- See [PLAN.md](./PLAN.md) for the full architecture specification, implementation milestones, and build/profiling workflow.
