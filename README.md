# inference-acceleration

A bare-metal C++20 and CUDA kernel library built from scratch to accelerate the core compute and memory-bandwidth bottlenecks of Large Language Model (LLM) inference.

## Overview

This project implements and profiles custom GPU kernels without relying on high-level deep learning frameworks (no `libtorch`, cuDNN, or FlashAttention wrappers):

1. **Naive Multi-Head Self-Attention (Baseline)**: Standard multi-pass attention ($Q K^T \rightarrow \text{Softmax} \rightarrow P V$) that materializes the $O(N^2)$ attention score matrix in global GPU memory (HBM).
2. **Fused FlashAttention**: Tiled, single-pass attention using on-chip Shared Memory (SRAM), warp-level reductions, and numerically stable online softmax to eliminate intermediate $O(N^2)$ HBM traffic.
3. **Tensor Core (`nvcuda::wmma`) & INT4 Quantized GEMM**: Hardware-accelerated FP16 matrix multiplication via Tensor Cores and a weight-only INT4 (`W4A16`) GEMM kernel with on-the-fly register dequantization for memory-bound LLM decoding.
4. **Benchmark & Nsight Compute Profiling Suite**: Standalone C++ harness and profiling scripts measuring latency, TFLOPs, HBM bandwidth saturation, shared memory bank conflicts, SM occupancy, and roofline utilization against cuBLAS baselines.

## Documentation

- See [PLAN.md](./PLAN.md) for the full architecture specification, implementation milestones, and build/profiling workflow.
