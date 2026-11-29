# Project Plan: Bare-Metal CUDA LLM Inference Kernels

## 1. Goals & Architectural Philosophy

### 1.1 Core Objectives
- **Bare-Metal C++20 / CUDA**: Zero runtime dependency on PyTorch (`libtorch`), cuDNN, or external FlashAttention libraries. Only standard CUDA Toolkit headers (`cuda_runtime.h`, `cuda_fp16.h`, `mma.h`, `cublas_v2.h` for baseline comparison) and C++20 STL.
- **Cover Both LLM Inference Regimes**:
  1. **Prefill / Long-Context (Memory- & Compute-Bound)**: Fused FlashAttention avoiding $O(N^2)$ HBM materialization.
  2. **Decode / Token Generation (HBM Bandwidth-Bound)**: INT4 Weight-Only Quantized GEMM (`W4A16`) with on-the-fly register dequantization.
- **Measurable Performance & Profiling**: Every optimization claim is backed by NVIDIA Nsight Compute (`ncu`) hardware counters and a Roofline model comparison against naive CUDA and cuBLAS baselines.

### 1.2 Hardware & Development Workflow Constraint (M5 MacBook Pro)
The primary development machine is an **Apple Silicon (M5) MacBook Pro** with **no physical NVIDIA GPU**.
- **Local (macOS)**:
  - Edit all C++/CUDA code, CMake configuration, and Python analysis scripts.
  - Build and run the **CPU-only C++20 target** (`-DBUILD_CUDA=OFF`) containing CPU reference implementations, unit tests (GoogleTest or lightweight header-only test harness), tensor generators, and roofline math.
  - Optional: Syntax-check `.cu` files via an x86_64 Linux Docker container with `nvidia/cuda:12.4-devel-ubuntu22.04` (`nvcc -c` only; no kernel execution).
- **Remote (Cloud NVIDIA GPU)**:
  - Sync repository (`rsync` / `git`) to a cloud GPU instance (e.g., RunPod, Lambda Labs, Vast.ai, or Modal) with **Compute Capability >= 8.0** (Ampere A10/A100 or Ada Lovelace L4/RTX 4090) so Tensor Cores (`wmma`) and modern shared memory capacities are available.
  - **Important for Nsight Compute (`ncu`)**: Some virtualized cloud containers disable GPU performance counters by default. Prefer bare-metal or RunPod/Lambda instances where `ncu` has counter permissions (`NVreg_RestrictProfilingToAdminUsers=0` or root/privileged container).

---

## 2. Repository Structure

```text
inference-acceleration/
├── CMakeLists.txt                  # Top-level CMake; supports BUILD_CUDA=ON|OFF
├── PLAN.md                         # This specification
├── README.md                       # Brief project overview
├── include/
│   └── llm_kernels/
│       ├── types.hpp               # Tensor descriptors, shapes, status codes
│       ├── cpu_reference.hpp       # Exact CPU FP32/FP16 reference ops
│       ├── cuda_utils.cuh          # CUDA_CHECK, CUBLAS_CHECK, CudaBuffer RAII
│       ├── attention.cuh           # Host launch APIs for all attention variants
│       └── quant_gemm.cuh          # Host launch APIs for INT4 W4A16 GEMM
├── src/
│   ├── cpu/
│   │   └── cpu_reference.cpp       # CPU Naive Attention, Online Softmax check, INT4 GEMM
│   ├── cuda/
│   │   ├── naive_attention.cu      # M1: 3-pass Q@K^T, Softmax, P@V
│   │   ├── flash_attention_fp32.cu # M2: Tiled SRAM + Online Softmax (FP32)
│   │   ├── flash_attention_wmma.cu # M3: Tensor Core (nvcuda::wmma FP16) + bank-conflict opt
│   │   ├── cublas_baseline.cu      # cuBLAS + custom softmax baseline for comparison
│   │   └── int4_gemm.cu            # M4: Packed INT4 W4A16 GEMM with register dequant
│   └── main_bench.cpp              # CLI benchmark runner (latency, TFLOPs, bandwidth)
├── tests/
│   ├── test_main.cpp               # Lightweight test runner
│   ├── test_cpu_reference.cpp      # Runs locally on macOS & Linux
│   └── test_cuda_kernels.cu        # Runs on NVIDIA GPU; compares CUDA vs CPU ref
└── scripts/
    ├── sync_and_run.sh             # Rsync + remote CMake build + test/bench helper
    ├── profile_ncu.sh              # Nsight Compute metric collection script
    └── plot_roofline.py            # Generates roofline & speedup charts from CSV output
```

---

## 3. Shared Data Contracts & Conventions

All implementing agents MUST adhere to these tensor layouts and API conventions:

### 3.1 Tensor Shapes & Memory Layout
- **Attention Inputs (`Q`, `K`, `V`, `O`)**:
  - Contiguous Row-Major `[B, H, N, D]` where:
    - `B` = batch size
    - `H` = number of attention heads
    - `N` = sequence length (e.g., `512, 1024, 2048, 4096, 8192`)
    - `D` = head dimension (`64` or `128` for initial milestones)
  - Stride to next head: `N * D`. Stride to next batch: `H * N * D`.
  - Scaling factor: $\text{scale} = \frac{1}{\sqrt{D}}$.
- **INT4 Quantized GEMM (`C = A * dequant(W)`)**:
  - `A`: `[M, K]` in FP16 (`half`), row-major.
  - `W_packed`: `[K / 8, N]` or `[N, K / 8]` in `uint32_t` (8 x 4-bit unsigned/signed weights packed per 32-bit word; exact packing order documented in `quant_gemm.cuh` and mirrored in `cpu_reference.cpp`).
  - Group-wise quantization (`group_size = 128`):
    - `scales`: `[K / group_size, N]` in FP16.
    - `zeros`: `[K / group_size, N]` in FP16 (or packed INT4).
  - `C`: `[M, N]` in FP16 (or FP32 accumulator output).

### 3.2 Numerical Correctness Tolerances
- **FP32 Kernels vs. CPU FP32 Reference**:
  - Max absolute error `<= 1e-4`, relative error `<= 1e-3`.
- **FP16 / WMMA Kernels vs. CPU FP32 Reference**:
  - Max absolute error `<= 1e-2`, mean absolute error `<= 1e-3` (accounting for FP16 mantissa precision).
- **INT4 W4A16 GEMM vs. CPU Dequant+GEMM Reference**:
  - Max absolute error `<= 1e-2` (comparing against exact same quantized/dequantized math in CPU reference).

---

## 4. Implementation Milestones

### Milestone 0: Project Skeleton, CMake & CPU Reference (Local M5 Mac)
**Goal**: Establish a clean C++20/CUDA build system and verify all mathematical reference implementations locally on macOS before touching a GPU.
- **Deliverables**:
  - `CMakeLists.txt` with `option(BUILD_CUDA "Build CUDA kernels" ON)`. When `OFF`, compiles only `cpu_reference.cpp` and `test_cpu_reference.cpp` using Apple Clang / GCC.
  - `include/llm_kernels/types.hpp` (shapes, `AttentionConfig`, `GemmConfig`, `BenchmarkResult`).
  - `include/llm_kernels/cpu_reference.hpp` & `src/cpu/cpu_reference.cpp`:
    - Naive FP32 attention ($Q K^T \rightarrow \text{softmax} \rightarrow P V$).
    - CPU simulation of **online softmax** (single-pass tiled) to verify the algorithm mathematically.
    - INT4 pack/unpack + group-wise dequantized GEMM reference.
  - `tests/test_cpu_reference.cpp`: Verifies online softmax matches naive softmax to `1e-6`, and INT4 pack/unpack round-trips cleanly.
- **Acceptance Criteria**:
  - `cmake -B build -DBUILD_CUDA=OFF && cmake --build build && ctest --test-dir build` passes 100% locally on M5 MacBook Pro.

---

### Milestone 1: Naive CUDA Attention & cuBLAS Baseline
**Goal**: Get comfortable with CUDA fundamentals (grid/block/thread indexing, `cudaMalloc`, `cudaEvent_t`, error checking, `cublas_v2.h`) and establish a real $O(N^2)$ HBM baseline.
- **Deliverables**:
  - `include/llm_kernels/cuda_utils.cuh`: `CUDA_CHECK`, `CUBLAS_CHECK`, RAII `DeviceBuffer<T>`, `CudaTimer`.
  - `src/cuda/naive_attention.cu`:
    - Kernel 1: Tiled or naive `Q @ K^T * scale` writing `[B, H, N, N]` score matrix `S` to HBM.
    - Kernel 2: Row-wise numerically stable Softmax (`max` -> `exp` -> `sum` -> normalize) reading/writing `S` / `P` in HBM (using warp shuffle `__shfl_down_sync` or block reduction).
    - Kernel 3: `P @ V` reading `P` from HBM and writing `O`.
  - `src/cuda/cublas_baseline.cu`: Uses `cublasGemmStridedBatchedEx` for `Q@K^T` and `P@V` + the row-wise softmax kernel.
  - `tests/test_cuda_kernels.cu`: Tests correctness across `N in {64, 256, 1024}` and `D in {64, 128}`.
- **Acceptance Criteria**:
  - Compiles with `nvcc -std=c++20` and passes all correctness tests against CPU reference.
  - Demonstrates $O(N^2)$ HBM memory failure or severe bandwidth bottleneck at `N >= 4096`.

---

### Milestone 2: Fused FlashAttention Kernel (FP32 Shared Memory + Online Softmax)
**Goal**: Implement the core FlashAttention algorithm on CUDA cores (FP32) first, isolating Shared Memory tiling and online softmax correctness from Tensor Core fragment complexity.
- **Algorithm Spec**:
  - Tile sizes: e.g., $B_r = 32$ (or $64$), $B_c = 32$ (or $64$), tuned to fit `Q_tile`, `K_tile`, `V_tile`, and `S_tile` inside 48 KB static shared memory.
  - Each thread block owns one `(batch, head, Q_row_tile)`.
  - Outer loop over $K, V$ column blocks $j = 0 \dots \lceil N / B_c \rceil - 1$:
    1. Cooperatively load $K_j, V_j$ from HBM into Shared Memory (`__syncthreads()`).
    2. Compute $S_{ij} = Q_i K_j^T \cdot \text{scale}$ in Shared Memory / registers.
    3. Compute row-wise online softmax update:
       - $m_{\text{new}} = \max(m_{\text{old}}, \text{rowmax}(S_{ij}))$
       - $P_{ij} = \exp(S_{ij} - m_{\text{new}})$
       - $\ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}} + \text{rowsum}(P_{ij})$
       - Rescale running output accumulator $O_i \leftarrow e^{m_{\text{old}} - m_{\text{new}}} O_i + P_{ij} V_j$
    4. After loop, normalize $O_i \leftarrow O_i / \ell$ and write to HBM.
  - Optional causal mask flag (`bool causal`): mask out $j > i$ positions with $-\infty$ before `exp`.
- **Acceptance Criteria**:
  - Zero $N \times N$ intermediate allocation in HBM (constant $O(N)$ extra memory).
  - Passes correctness tests up to `N = 8192` within `1e-4` of CPU/Naive baseline.
  - Measurable speedup and dramatic HBM traffic reduction over Milestone 1.

---

### Milestone 3: Tensor Core (`nvcuda::wmma`) & Bank-Conflict Optimization
**Goal**: Upgrade the inner tile multiplications ($Q_i K_j^T$ and $P_{ij} V_j$) to FP16 hardware Tensor Cores using `nvcuda::wmma` and eliminate Shared Memory bank conflicts.
- **Deliverables**:
  - `src/cuda/flash_attention_wmma.cu`:
    - Uses `nvcuda::wmma::fragment` (`16x16x16` matrix_a, matrix_b, accumulator in FP32).
    - Warp-level tiling: multiple warps per block collaborate on $B_r \times B_c$ tiles.
    - Bank-conflict mitigation: Shared memory padding (`+8` half elements per row) or XOR swizzling on `Q/K/V` shared memory tiles.
    - Asynchronous global-to-shared copy (`cp.async` on Ampere+ SM80+) as an optional stretch optimization.
- **Acceptance Criteria**:
  - Passes FP16 vs CPU FP32 tolerance (`max_abs_err <= 1e-2`).
  - Nsight Compute (`ncu`) shows active Tensor Core pipe utilization (`sm__pipe_tensor_cycles_active`) and reduced `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld/st`.

---

### Milestone 4: INT4 Weight-Only Quantized GEMM (`W4A16`)
**Goal**: Implement a memory-bandwidth-optimized `W4A16` GEMM kernel for LLM decoding (`M` small, e.g., `M in {1, 4, 16, 32}`, `N, K` large, e.g., `4096, 11008`).
- **Deliverables**:
  - `include/llm_kernels/quant_gemm.cuh` & `src/cuda/int4_gemm.cu`:
    - Vectorized 128-bit (`uint4` / `int4`) loads from HBM for packed weights and activations.
    - Fast bit-manipulation dequantization in registers (unpacking 8x INT4 values from `uint32_t`, applying group-wise `scale` and `zero_point` to `half2` without branching).
    - Warp-level reduction / Tensor Core or FMA accumulation.
- **Acceptance Criteria**:
  - Matches CPU quantized GEMM reference within FP16 tolerance.
  - Achieves higher effective memory throughput / lower latency than cuBLAS FP16 GEMM (`cublasGemmEx`) at decode batch sizes (`M = 1..8`).

---

### Milestone 5: Nsight Compute Profiling & Roofline Benchmark Suite
**Goal**: Automate rigorous hardware profiling and produce concrete numbers for the project report and resume.
- **Deliverables**:
  - `src/main_bench.cpp`: Outputs structured CSV with `(kernel, B, H, N, D, M, K, latency_ms, tflops, hbm_bw_gbps, speedup)`.
  - `scripts/profile_ncu.sh`: Runs `ncu` with targeted sections/metrics:
    - `sm__warps_active.avg.pct_of_peak_sustained_active` (Achieved Occupancy)
    - `dram__bytes.sum.per_second` (HBM Bandwidth)
    - `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` (Shared Memory Bank Conflicts)
    - `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` (Tensor Core Utilization)
  - `scripts/plot_roofline.py`: Plots achieved GFLOP/s vs. Arithmetic Intensity (FLOPs/Byte) against the target GPU's hardware ceiling (Memory Bandwidth slope & Peak Tensor/FP32 TFLOPs roof).

---

## 5. Open Decisions & Iteration Log

- **v1.0 (Initial Plan)**:
  - Decided on bare-metal C++20 + CUDA (no `libtorch` dependency) for clean build, systems rigor, and portability.
  - Decided on FP32 FlashAttention (M2) before `wmma` FP16 FlashAttention (M3) to separate online softmax math from Tensor Core fragment layout debugging.
  - Added CPU-only CMake mode (`BUILD_CUDA=OFF`) so development and unit testing of math/reference logic work natively on the M5 MacBook Pro.
