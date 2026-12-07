#pragma once

#include "llm_kernels/types.hpp"

#include <cstdint>

namespace llm_kernels::cpu {

constexpr int kInt4PackFactor = 8;

// naive 3-pass fp32 attention: s = q * k^t * scale, p = softmax(s), o = p * v
// q, k, v, o are contiguous row-major [b, h, n, d]
Status naive_attention_fp32(
    const AttentionConfig& cfg,
    const float* Q,
    const float* K,
    const float* V,
    float* O);

// single-pass tiled online softmax attention on cpu (simulates flashattention)
// br and bc control the q row tile and k/v column tile sizes
Status online_softmax_attention_fp32(
    const AttentionConfig& cfg,
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int Br = 32,
    int Bc = 32);

// pack 8 unsigned 4-bit weights (0..15) into one uint32_t
// element 0 goes into bits [3:0], element 7 goes into bits [31:28]
std::uint32_t pack_int4x8(const std::uint8_t vals[8]);
void unpack_int4x8(std::uint32_t packed, std::uint8_t out[8]);

// pack/unpack a [k, n] row-major uint8 matrix (values 0..15) to/from [k / 8, n] uint32_t
Status pack_int4_matrix(
    const std::uint8_t* unpacked_kn,
    std::uint32_t* packed_k8n,
    int K,
    int N);

Status unpack_int4_matrix(
    const std::uint32_t* packed_k8n,
    std::uint8_t* unpacked_kn,
    int K,
    int N);

// group-wise asymmetric int4 quantization along k (groups of size group_size)
// packed_k8n is [k / 8, n], scales_gn and zeros_gn are [k / group_size, n] in fp16 bits
Status quantize_int4_groupwise(
    const float* weights_kn,
    int K,
    int N,
    int group_size,
    std::uint32_t* packed_k8n,
    std::uint16_t* scales_gn,
    std::uint16_t* zeros_gn);

// dequantize packed int4 weights back to dense fp32 [k, n] using w = (q - zero) * scale
Status dequantize_int4_groupwise(
    const std::uint32_t* packed_k8n,
    const std::uint16_t* scales_gn,
    const std::uint16_t* zeros_gn,
    int K,
    int N,
    int group_size,
    float* weights_kn_out);

// w4a16 reference gemm: c = a * dequant(w)
// a is [m, k] fp16 bits, w_packed is [k / 8, n], scales/zeros are [k / group_size, n] fp16 bits, c is [m, n] fp16 bits
Status gemm_w4a16_ref(
    const GemmConfig& cfg,
    const std::uint16_t* A_mk_fp16,
    const std::uint32_t* W_packed_k8n,
    const std::uint16_t* scales_gn_fp16,
    const std::uint16_t* zeros_gn_fp16,
    std::uint16_t* C_mn_fp16);

// dense fp16-x-fp32 gemm helper used to cross-check dequantized w4a16 math in tests
Status gemm_fp16_ref(
    int M,
    int N,
    int K,
    const std::uint16_t* A_mk_fp16,
    const float* B_kn_fp32,
    std::uint16_t* C_mn_fp16);

} // namespace llm_kernels::cpu
