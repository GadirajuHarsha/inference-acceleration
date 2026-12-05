#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace llm_kernels {

// status codes shared across cpu reference and cuda wrappers
enum class Status {
    Ok = 0,
    InvalidArgument,
    DimensionMismatch,
    NotImplemented,
    RuntimeError
};

inline const char* status_to_string(Status s) {
    switch (s) {
        case Status::Ok:
            return "Ok";
        case Status::InvalidArgument:
            return "InvalidArgument";
        case Status::DimensionMismatch:
            return "DimensionMismatch";
        case Status::NotImplemented:
            return "NotImplemented";
        case Status::RuntimeError:
            return "RuntimeError";
    }
    return "Unknown";
}

// config for [b, h, n, d] row-major attention
struct AttentionConfig {
    int B = 1;
    int H = 1;
    int N = 0;
    int D = 0;
    bool causal = false;
    float scale = 0.0f; // if <= 0, falls back to 1 / sqrt(d)
};

// config for int4 weight-only quantized gemm: c[m, n] = a[m, k] * dequant(w[k, n])
struct GemmConfig {
    int M = 0;
    int N = 0;
    int K = 0;
    int group_size = 128;
};

// output row for benchmark csv logging in milestone 5
struct BenchmarkResult {
    std::string kernel_name;
    int B = 0;
    int H = 0;
    int N = 0;
    int D = 0;
    int M = 0;
    int K = 0;
    double latency_ms = 0.0;
    double tflops = 0.0;
    double hbm_bw_gbps = 0.0;
    double speedup = 1.0;
};

// flat offset into a contiguous [b, h, n, d] attention tensor
inline constexpr std::size_t attn_index(int b, int h, int n, int d, int H, int N, int D) {
    return (((static_cast<std::size_t>(b) * static_cast<std::size_t>(H) +
              static_cast<std::size_t>(h)) * static_cast<std::size_t>(N) +
             static_cast<std::size_t>(n)) * static_cast<std::size_t>(D)) +
           static_cast<std::size_t>(d);
}

inline constexpr std::size_t attn_numel(const AttentionConfig& cfg) {
    return static_cast<std::size_t>(cfg.B) *
           static_cast<std::size_t>(cfg.H) *
           static_cast<std::size_t>(cfg.N) *
           static_cast<std::size_t>(cfg.D);
}

inline float resolve_attention_scale(const AttentionConfig& cfg) {
    if (cfg.scale > 0.0f) {
        return cfg.scale;
    }
    if (cfg.D <= 0) {
        return 0.0f;
    }
    return 1.0f / std::sqrt(static_cast<float>(cfg.D));
}

// ieee-754 binary16 bit helpers so cpu code doesn't need cuda_fp16.h
std::uint16_t float_to_fp16_bits(float value);
float fp16_bits_to_float(std::uint16_t bits);

} // namespace llm_kernels
