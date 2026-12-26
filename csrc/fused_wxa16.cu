// Copyright 2026 JoaoZaokk
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Universal pure extern "C" ABI fused WxA16 GEMV & LLM elementwise CUDA kernels.
// Zero libtorch/C++ ABI dependency: loadable from any PyTorch / CUDA / Python version.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fp8_e4m3fn_to_f32_fast(uint8_t byte_val) {
    uint32_t b = static_cast<uint32_t>(byte_val);
    uint32_t sign = (b & 0x80u) << 24;
    uint32_t exp = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    float norm = __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
    float sub_mag = static_cast<float>(mant) * 0.001953125f;  // 2^-9 exact
    float sub = (b & 0x80u) ? -sub_mag : sub_mag;
    float val = (exp == 0u) ? sub : norm;
    return ((exp == 15u) & (mant == 7u)) ? __uint_as_float(0x7FC00000u) : val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint16_t e2m1_to_bf16_bits(uint32_t c) {
    uint16_t sign = static_cast<uint16_t>((c & 8u) << 12);
    uint32_t mag = c & 7u;
    static const uint16_t mag_lut[8] = {
        0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0
    };
    return sign | mag_lut[mag];
}

__device__ __forceinline__ void init_fp8_lut(float s_fp8[256]) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_fp8[i] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(i));
    }
}

__device__ __forceinline__ void init_e2m1_bf162_lut(uint32_t s_lut[256]) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint32_t lo = e2m1_to_bf16_bits(static_cast<uint32_t>(i) & 0x0Fu);
        uint32_t hi = e2m1_to_bf16_bits(static_cast<uint32_t>(i) >> 4);
        s_lut[i] = lo | (hi << 16);
    }
}

__device__ __forceinline__ float dot_bf16_16_f32(
    const __nv_bfloat16* xm,
    const float w[16]
) {
    uint4 v0 = *reinterpret_cast<const uint4*>(xm);
    uint4 v1 = *reinterpret_cast<const uint4*>(xm + 8);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.w));
    float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.x));
    float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.y));
    float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.z));
    float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.w));
    float s = fmaf(w[0], f0.x, 0.0f);
    s = fmaf(w[1], f0.y, s);
    s = fmaf(w[2], f1.x, s);
    s = fmaf(w[3], f1.y, s);
    s = fmaf(w[4], f2.x, s);
    s = fmaf(w[5], f2.y, s);
    s = fmaf(w[6], f3.x, s);
    s = fmaf(w[7], f3.y, s);
    s = fmaf(w[8], f4.x, s);
    s = fmaf(w[9], f4.y, s);
    s = fmaf(w[10], f5.x, s);
    s = fmaf(w[11], f5.y, s);
    s = fmaf(w[12], f6.x, s);
    s = fmaf(w[13], f6.y, s);
    s = fmaf(w[14], f7.x, s);
    s = fmaf(w[15], f7.y, s);
    return s;
}

__device__ __forceinline__ void dot_and_sum_bf16_16_f32(
    const __nv_bfloat16* xm,
    const float w[16],
    float& dot_out,
    float& xsum_out
) {
    uint4 v0 = *reinterpret_cast<const uint4*>(xm);
    uint4 v1 = *reinterpret_cast<const uint4*>(xm + 8);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.w));
    float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.x));
    float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.y));
    float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.z));
    float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.w));
    float s = fmaf(w[0], f0.x, 0.0f);
    s = fmaf(w[1], f0.y, s);
    s = fmaf(w[2], f1.x, s);
    s = fmaf(w[3], f1.y, s);
    s = fmaf(w[4], f2.x, s);
    s = fmaf(w[5], f2.y, s);
    s = fmaf(w[6], f3.x, s);
    s = fmaf(w[7], f3.y, s);
    s = fmaf(w[8], f4.x, s);
    s = fmaf(w[9], f4.y, s);
    s = fmaf(w[10], f5.x, s);
    s = fmaf(w[11], f5.y, s);
    s = fmaf(w[12], f6.x, s);
    s = fmaf(w[13], f6.y, s);
    s = fmaf(w[14], f7.x, s);
    s = fmaf(w[15], f7.y, s);
    float xs = (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y) +
               (f4.x + f4.y) + (f5.x + f5.y) + (f6.x + f6.y) + (f7.x + f7.y);
    dot_out = s;
    xsum_out = xs;
}

__device__ __forceinline__ float dot_nvfp4_group_w_loaded(
    const __nv_bfloat16* xm,
    const __nv_bfloat162 w[8]
) {
    uint4 v0 = *reinterpret_cast<const uint4*>(xm);
    uint4 v1 = *reinterpret_cast<const uint4*>(xm + 8);
    __nv_bfloat162 acc = __hmul2(w[0], *reinterpret_cast<const __nv_bfloat162*>(&v0.x));
    acc = __hfma2(w[1], *reinterpret_cast<const __nv_bfloat162*>(&v0.y), acc);
    acc = __hfma2(w[2], *reinterpret_cast<const __nv_bfloat162*>(&v0.z), acc);
    acc = __hfma2(w[3], *reinterpret_cast<const __nv_bfloat162*>(&v0.w), acc);
    acc = __hfma2(w[4], *reinterpret_cast<const __nv_bfloat162*>(&v1.x), acc);
    acc = __hfma2(w[5], *reinterpret_cast<const __nv_bfloat162*>(&v1.y), acc);
    acc = __hfma2(w[6], *reinterpret_cast<const __nv_bfloat162*>(&v1.z), acc);
    acc = __hfma2(w[7], *reinterpret_cast<const __nv_bfloat162*>(&v1.w), acc);
    float2 f = __bfloat1622float2(acc);
    return f.x + f.y;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    // Exact tanh approximation used by Gemma / GPT / PyTorch gelu(approximate="tanh")
    constexpr float kBeta = 0.7978845608028654f;  // sqrt(2 / pi)
    constexpr float kKappa = 0.044715f;
    float inner = kBeta * (x + kKappa * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

#define DISPATCH_M(LAUNCH_FN, M_VAL) \
    switch (M_VAL) { \
        case 1: LAUNCH_FN(1); break; \
        case 2: LAUNCH_FN(2); break; \
        case 3: LAUNCH_FN(3); break; \
        case 4: LAUNCH_FN(4); break; \
        case 5: LAUNCH_FN(5); break; \
        case 6: LAUNCH_FN(6); break; \
        case 7: LAUNCH_FN(7); break; \
        case 8: LAUNCH_FN(8); break; \
        default: return -1; \
    }

// ---------------------------------------------------------------------------
// 1. fused_gemv_int8_per_ch (BF16 I/O, M=1..8)
//    q: [N, K] int8, scale: [N] fp32
// ---------------------------------------------------------------------------
template <int M, int WARPS_PER_CTA>
__global__ void fused_gemv_int8_per_ch_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const int8_t* __restrict__ q_ptr,
    const float* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (row >= N) return;

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    const int K_vec = K >> 4;
    const int4* q_row = reinterpret_cast<const int4*>(q_ptr + static_cast<size_t>(row) * K);

    for (int kv = lane; kv < K_vec; kv += 32) {
        int4 qv = __ldcs(q_row + kv);
        const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
        float w[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = static_cast<float>(qb[i]);
        int k_off = kv << 4;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += dot_bf16_16_f32(x_ptr + static_cast<size_t>(m) * K + k_off, w);
        }
    }

    float sc = __ldg(scale_ptr + row);
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            out_ptr[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(sum * sc);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. fused_gemv_fp8_e4m3_per_ch (BF16 I/O, M=1..8)
//    q: [N, K] uint8 (float8_e4m3fn), scale: [N] fp32
//    Shared-memory 256-entry LUT gives exact IEEE decode on sm_80/86/89/90/120.
// ---------------------------------------------------------------------------
template <int M, int WARPS_PER_CTA>
__global__ void fused_gemv_fp8_per_ch_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ q_ptr,
    const float* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int N,
    int K
) {
    __shared__ float s_fp8[256];
    init_fp8_lut(s_fp8);
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (row >= N) return;

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    const int K_vec = K >> 4;
    const uint4* q_row = reinterpret_cast<const uint4*>(q_ptr + static_cast<size_t>(row) * K);

    for (int kv = lane; kv < K_vec; kv += 32) {
        uint4 qv = __ldcs(q_row + kv);
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);
        float w[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = s_fp8[qb[i]];
        int k_off = kv << 4;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += dot_bf16_16_f32(x_ptr + static_cast<size_t>(m) * K + k_off, w);
        }
    }

    float sc = __ldg(scale_ptr + row);
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            out_ptr[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(sum * sc);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. fused_gemv_nvfp4_g16 (BF16 I/O, M=1..8, E2M1 + FP8 E4M3FN group scale)
//    qp: [N, K/2] uint8, sb: [N, K/16] uint8, sg: [1] fp32
// ---------------------------------------------------------------------------
template <int M, int WARPS_PER_CTA>
__global__ void fused_gemv_nvfp4_g16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ qp_ptr,
    const uint8_t* __restrict__ sb_ptr,
    const float* __restrict__ sg_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int N,
    int K_half,
    int ng
) {
    __shared__ uint32_t s_e2m1[256];
    __shared__ float s_fp8[256];
    init_e2m1_bf162_lut(s_e2m1);
    init_fp8_lut(s_fp8);
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (row >= N) return;

    const int K = K_half << 1;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    const uint4* qp_vec = reinterpret_cast<const uint4*>(qp_ptr + static_cast<size_t>(row) * K_half);
    const ushort* sb_vec = reinterpret_cast<const ushort*>(sb_ptr + static_cast<size_t>(row) * ng);
    const int ng_pairs = ng >> 1;

    for (int gp = lane; gp < ng_pairs; gp += 32) {
        uint4 pv = __ldcs(qp_vec + gp);
        ushort sb2 = __ldcs(sb_vec + gp);
        float sb0 = fmaxf(s_fp8[sb2 & 0xFFu], 1e-6f);
        float sb1 = fmaxf(s_fp8[sb2 >> 8], 1e-6f);
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pv);

        int k_off = gp << 5;
        __nv_bfloat162 w[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = *reinterpret_cast<const __nv_bfloat162*>(&s_e2m1[pb[i]]);
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = dot_nvfp4_group_w_loaded(x_ptr + static_cast<size_t>(m) * K + k_off, w);
            acc[m] = fmaf(s, sb0, acc[m]);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = *reinterpret_cast<const __nv_bfloat162*>(&s_e2m1[pb[8 + i]]);
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = dot_nvfp4_group_w_loaded(x_ptr + static_cast<size_t>(m) * K + k_off + 16, w);
            acc[m] = fmaf(s, sb1, acc[m]);
        }
    }

    if ((ng & 1) && lane == 0) {
        int g = ng - 1;
        uint2 pv = *reinterpret_cast<const uint2*>(
            qp_ptr + static_cast<size_t>(row) * K_half + (g << 3)
        );
        float sb = fmaxf(s_fp8[sb_ptr[static_cast<size_t>(row) * ng + g]], 1e-6f);
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pv);
        __nv_bfloat162 w[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = *reinterpret_cast<const __nv_bfloat162*>(&s_e2m1[pb[i]]);
        }
        int k_off = g << 4;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = dot_nvfp4_group_w_loaded(x_ptr + static_cast<size_t>(m) * K + k_off, w);
            acc[m] = fmaf(s, sb, acc[m]);
        }
    }

    float sg = (sg_ptr != nullptr) ? __ldg(sg_ptr) : 1.0f;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            out_ptr[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(sum * sg);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. fused_gemv_int4_g32_sym (BF16 I/O, M=1..8, group_size=32, zero_point=8)
//    qp: [N, K/2] uint8 (lo=even, hi=odd), sb: [N, K/32] fp16, sg: [1] fp32
// ---------------------------------------------------------------------------
template <int M, int WARPS_PER_CTA>
__global__ void fused_gemv_int4_g32_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ qp_ptr,
    const __half* __restrict__ sb_ptr,
    const float* __restrict__ sg_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int N,
    int K_half,
    int ng
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (row >= N) return;

    const int K = K_half << 1;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    const uint4* qp_row = reinterpret_cast<const uint4*>(qp_ptr + static_cast<size_t>(row) * K_half);
    const __half* sb_row = sb_ptr + static_cast<size_t>(row) * ng;

    for (int g = lane; g < ng; g += 32) {
        uint4 pv = __ldcs(qp_row + g);
        float sb = fmaxf(__half2float(__ldcs(sb_row + g)), 1e-6f);
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pv);
        int k_off = g << 5;

        float w[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t b = pb[i];
            w[2 * i] = static_cast<float>(b & 0x0Fu) - 8.0f;
            w[2 * i + 1] = static_cast<float>(b >> 4) - 8.0f;
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = dot_bf16_16_f32(x_ptr + static_cast<size_t>(m) * K + k_off, w);
            acc[m] = fmaf(s, sb, acc[m]);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t b = pb[8 + i];
            w[2 * i] = static_cast<float>(b & 0x0Fu) - 8.0f;
            w[2 * i + 1] = static_cast<float>(b >> 4) - 8.0f;
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = dot_bf16_16_f32(x_ptr + static_cast<size_t>(m) * K + k_off + 16, w);
            acc[m] = fmaf(s, sb, acc[m]);
        }
    }

    float sg = (sg_ptr != nullptr) ? __ldg(sg_ptr) : 1.0f;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            out_ptr[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(sum * sg);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. fused_gemv_int4_g128_sym (BF16 I/O, M=1..8, group_size=128, zero_point=8)
//    qp: [N, K/2] uint8 (lo=even, hi=odd), sb: [N, K/128] fp16, sg: optional [1] fp32
//    Coalesced 4-lanes-per-group traversal (each warp reads 512B contiguous per wave).
//    Signed scales preserved (no clamp) for AutoRound / GPTQ / AWQ compatibility.
// ---------------------------------------------------------------------------
template <int M, int WARPS_PER_CTA>
__global__ void fused_gemv_int4_g128_sym_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ qp_ptr,
    const __half* __restrict__ sb_ptr,
    const float* __restrict__ sg_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int N,
    int K_half,
    int ng
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (row >= N) return;

    const int K = K_half << 1;
    const int n_chunks = ng << 2;  // 4 uint4 (16B each = 32 weights each) per 128-elem group
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    const uint4* qp_vec = reinterpret_cast<const uint4*>(qp_ptr + static_cast<size_t>(row) * K_half);
    const __half* sb_row = sb_ptr + static_cast<size_t>(row) * ng;

    for (int idx = lane; idx < n_chunks; idx += 32) {
        int g = idx >> 2;
        uint4 pv = __ldcs(qp_vec + idx);
        float sb = __half2float(__ldg(sb_row + g));
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pv);
        int k_off = idx << 5;  // 32 weights per uint4

        float w[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t b = pb[i];
            w[2 * i] = static_cast<float>(b & 0x0Fu) - 8.0f;
            w[2 * i + 1] = static_cast<float>(b >> 4) - 8.0f;
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = dot_bf16_16_f32(x_ptr + static_cast<size_t>(m) * K + k_off, w);
            acc[m] = fmaf(s, sb, acc[m]);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t b = pb[8 + i];
            w[2 * i] = static_cast<float>(b & 0x0Fu) - 8.0f;
            w[2 * i + 1] = static_cast<float>(b >> 4) - 8.0f;
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = dot_bf16_16_f32(x_ptr + static_cast<size_t>(m) * K + k_off + 16, w);
            acc[m] = fmaf(s, sb, acc[m]);
        }
    }

    float sg = (sg_ptr != nullptr) ? __ldg(sg_ptr) : 1.0f;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            out_ptr[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(sum * sg);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. fused_gemv_int4_g128_asym (BF16 I/O, M=1..8, group_size=128, per-group uint8 zp)
//    qp: [N, K/2] uint8 (lo=even, hi=odd), sb: [N, K/128] fp16, zp: [N, K/128] uint8
//    Dequant formula: w = (nibble - zp) * sb * sg
// ---------------------------------------------------------------------------
template <int M, int WARPS_PER_CTA>
__global__ void fused_gemv_int4_g128_asym_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ qp_ptr,
    const __half* __restrict__ sb_ptr,
    const uint8_t* __restrict__ zp_ptr,
    const float* __restrict__ sg_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int N,
    int K_half,
    int ng
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (row >= N) return;

    const int K = K_half << 1;
    const int n_chunks = ng << 2;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    const uint4* qp_vec = reinterpret_cast<const uint4*>(qp_ptr + static_cast<size_t>(row) * K_half);
    const __half* sb_row = sb_ptr + static_cast<size_t>(row) * ng;
    const uint8_t* zp_row = zp_ptr + static_cast<size_t>(row) * ng;

    for (int idx = lane; idx < n_chunks; idx += 32) {
        int g = idx >> 2;
        uint4 pv = __ldcs(qp_vec + idx);
        float sb = __half2float(__ldg(sb_row + g));
        float zp = static_cast<float>(__ldg(zp_row + g));
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pv);
        int k_off = idx << 5;

        float w0[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t b = pb[i];
            w0[2 * i] = static_cast<float>(b & 0x0Fu);
            w0[2 * i + 1] = static_cast<float>(b >> 4);
        }
        float w1[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t b = pb[8 + i];
            w1[2 * i] = static_cast<float>(b & 0x0Fu);
            w1[2 * i + 1] = static_cast<float>(b >> 4);
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* xm = x_ptr + static_cast<size_t>(m) * K + k_off;
            float dq0, xs0, dq1, xs1;
            dot_and_sum_bf16_16_f32(xm, w0, dq0, xs0);
            dot_and_sum_bf16_16_f32(xm + 16, w1, dq1, xs1);
            float group_val = (dq0 + dq1) - zp * (xs0 + xs1);
            acc[m] = fmaf(group_val, sb, acc[m]);
        }
    }

    float sg = (sg_ptr != nullptr) ? __ldg(sg_ptr) : 1.0f;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            out_ptr[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(sum * sg);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. fused_gemv_int4_g128_gptq (zero-repack AutoRound / GPTQ [K/8, N] int32)
//    qweight: [K/8, N] int32, scales: [ng, N] fp16, qzeros: optional [ng, N/8] int32
//    Each thread owns one output column n -> 100% coalesced 128B global reads!
//    Activations are staged per 128-element group in shared memory (broadcast).
//    zp_offset: 1 for GPTQ v1 (qzeros stores zp-1), 0 for GPTQ v2.
// ---------------------------------------------------------------------------
template <int M, int BLOCK_N>
__global__ void fused_gemv_int4_g128_gptq_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint32_t* __restrict__ qweight_ptr,
    const __half* __restrict__ scales_ptr,
    const uint32_t* __restrict__ qzeros_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int N,
    int K,
    int ng,
    int sym,
    int zp_offset
) {
    __shared__ float s_x[2][M * 128];

    const int tid = threadIdx.x;
    const int n = blockIdx.x * BLOCK_N + tid;
    const bool valid = (n < N);
    const int n_zeros_cols = (N + 7) >> 3;

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    // Preload group 0 activations
    for (int i = tid; i < M * 128; i += BLOCK_N) {
        int m = i >> 7;
        int kk = i & 127;
        s_x[0][i] = __bfloat162float(x_ptr[static_cast<size_t>(m) * K + kk]);
    }
    __syncthreads();

    for (int g = 0; g < ng; ++g) {
        int cur = g & 1;
        int nxt = cur ^ 1;
        // Prefetch next group activations while computing current group
        if (g + 1 < ng) {
            const int nxt_k = (g + 1) << 7;
            for (int i = tid; i < M * 128; i += BLOCK_N) {
                int m = i >> 7;
                int kk = i & 127;
                s_x[nxt][i] = __bfloat162float(x_ptr[static_cast<size_t>(m) * K + nxt_k + kk]);
            }
        }

        if (valid) {
            float sc = __half2float(__ldg(scales_ptr + static_cast<size_t>(g) * N + n));
            float zp = 8.0f;
            if (!sym && qzeros_ptr != nullptr) {
                uint32_t qz_word = __ldg(
                    qzeros_ptr + static_cast<size_t>(g) * n_zeros_cols + (n >> 3)
                );
                uint32_t z_raw = (qz_word >> ((n & 7) << 2)) & 0x0Fu;
                zp = static_cast<float>(static_cast<int>(z_raw) + zp_offset);
            }

            float g_dot[M];
            float g_xsum[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                g_dot[m] = 0.0f;
                g_xsum[m] = 0.0f;
            }

            const int kp_base = g << 4;
            #pragma unroll 4
            for (int p = 0; p < 16; ++p) {
                uint32_t qw = __ldcs(qweight_ptr + static_cast<size_t>(kp_base + p) * N + n);
                int x_off = p << 3;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    float w = static_cast<float>((qw >> (b << 2)) & 0x0Fu);
                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        float xv = s_x[cur][(m << 7) + x_off + b];
                        g_dot[m] = fmaf(w, xv, g_dot[m]);
                        g_xsum[m] += xv;
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = fmaf(g_dot[m] - zp * g_xsum[m], sc, acc[m]);
            }
        }
        // Single barrier per group (overlaps prefetch with compute!)
        __syncthreads();
    }

    if (valid) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            out_ptr[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(acc[m]);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. fused_rmsnorm_bf16
//    Supports: standard (w), Gemma (w + 1.0f), unscaled (with_scale=0),
//    and both BF16 and FP32 weight dtypes.
// ---------------------------------------------------------------------------
template <bool WITH_SCALE, bool WEIGHT_IS_F32, bool ADD_UNIT_OFFSET>
__global__ void fused_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const void* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int cols,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    const __nv_bfloat16* xr = x_ptr + static_cast<size_t>(row) * cols;
    __nv_bfloat16* yr = out_ptr + static_cast<size_t>(row) * cols;

    float sum_sq = 0.0f;
    bool use_vec = ((cols & 7) == 0) &&
                   (((reinterpret_cast<uintptr_t>(xr) | reinterpret_cast<uintptr_t>(yr)) & 15u) == 0u);
    int cols_vec = use_vec ? (cols >> 3) : 0;
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    for (int i = tid; i < cols_vec; i += blockDim.x) {
        uint4 v = xv[i];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        sum_sq = fmaf(f0.x, f0.x, sum_sq);
        sum_sq = fmaf(f0.y, f0.y, sum_sq);
        sum_sq = fmaf(f1.x, f1.x, sum_sq);
        sum_sq = fmaf(f1.y, f1.y, sum_sq);
        sum_sq = fmaf(f2.x, f2.x, sum_sq);
        sum_sq = fmaf(f2.y, f2.y, sum_sq);
        sum_sq = fmaf(f3.x, f3.x, sum_sq);
        sum_sq = fmaf(f3.y, f3.y, sum_sq);
    }
    for (int i = (cols_vec << 3) + tid; i < cols; i += blockDim.x) {
        float fx = __bfloat162float(xr[i]);
        sum_sq = fmaf(fx, fx, sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        int nwarps = blockDim.x >> 5;
        float val = (lane < nwarps) ? s_warp[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) s_warp[0] = rsqrtf(val / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];

    uint4* yv = reinterpret_cast<uint4*>(yr);
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w_ptr);
    const float* wf = reinterpret_cast<const float*>(w_ptr);
    for (int i = tid; i < cols_vec; i += blockDim.x) {
        uint4 v = xv[i];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        float a0 = f0.x * inv_rms, a1 = f0.y * inv_rms;
        float a2 = f1.x * inv_rms, a3 = f1.y * inv_rms;
        float a4 = f2.x * inv_rms, a5 = f2.y * inv_rms;
        float a6 = f3.x * inv_rms, a7 = f3.y * inv_rms;
        if constexpr (WITH_SCALE) {
            int base = i << 3;
            constexpr float unit = ADD_UNIT_OFFSET ? 1.0f : 0.0f;
            if constexpr (WEIGHT_IS_F32) {
                a0 *= (wf[base + 0] + unit);
                a1 *= (wf[base + 1] + unit);
                a2 *= (wf[base + 2] + unit);
                a3 *= (wf[base + 3] + unit);
                a4 *= (wf[base + 4] + unit);
                a5 *= (wf[base + 5] + unit);
                a6 *= (wf[base + 6] + unit);
                a7 *= (wf[base + 7] + unit);
            } else {
                uint4 wv = *reinterpret_cast<const uint4*>(wb + base);
                float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                a0 *= (w0.x + unit);
                a1 *= (w0.y + unit);
                a2 *= (w1.x + unit);
                a3 *= (w1.y + unit);
                a4 *= (w2.x + unit);
                a5 *= (w2.y + unit);
                a6 *= (w3.x + unit);
                a7 *= (w3.y + unit);
            }
        }
        uint4 outv;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
        outv.x = *reinterpret_cast<uint32_t*>(&b0);
        outv.y = *reinterpret_cast<uint32_t*>(&b1);
        outv.z = *reinterpret_cast<uint32_t*>(&b2);
        outv.w = *reinterpret_cast<uint32_t*>(&b3);
        yv[i] = outv;
    }
    for (int i = (cols_vec << 3) + tid; i < cols; i += blockDim.x) {
        float fx = __bfloat162float(xr[i]) * inv_rms;
        if constexpr (WITH_SCALE) {
            float fw = WEIGHT_IS_F32 ? wf[i] : __bfloat162float(wb[i]);
            fx *= ADD_UNIT_OFFSET ? (fw + 1.0f) : fw;
        }
        yr[i] = __float2bfloat16_rn(fx);
    }
}

// ---------------------------------------------------------------------------
// 9. fused_swiglu_bf16: out = silu(gate) * up
// ---------------------------------------------------------------------------
template <bool IS_GEGLU>
__global__ void fused_gated_act_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_ptr,
    const __nv_bfloat16* __restrict__ up_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t numel
) {
    int64_t vec_n = numel >> 3;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        uint4 gv = reinterpret_cast<const uint4*>(gate_ptr)[idx];
        uint4 uv = reinterpret_cast<const uint4*>(up_ptr)[idx];

        float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
        float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
        float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.z));
        float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.w));
        float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
        float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
        float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.z));
        float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.w));

        auto act = [](float g) -> float {
            return IS_GEGLU ? gelu_tanh_f32(g) : silu_f32(g);
        };

        __nv_bfloat162 b0 = __floats2bfloat162_rn(act(g0.x) * u0.x, act(g0.y) * u0.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(act(g1.x) * u1.x, act(g1.y) * u1.y);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(act(g2.x) * u2.x, act(g2.y) * u2.y);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(act(g3.x) * u3.x, act(g3.y) * u3.y);

        uint4 ov;
        ov.x = *reinterpret_cast<uint32_t*>(&b0);
        ov.y = *reinterpret_cast<uint32_t*>(&b1);
        ov.z = *reinterpret_cast<uint32_t*>(&b2);
        ov.w = *reinterpret_cast<uint32_t*>(&b3);
        reinterpret_cast<uint4*>(out_ptr)[idx] = ov;
    } else {
        int64_t tail_base = vec_n << 3;
        int64_t t_idx = tail_base + (idx - vec_n);
        if (t_idx < numel) {
            float g = __bfloat162float(gate_ptr[t_idx]);
            float u = __bfloat162float(up_ptr[t_idx]);
            float a = IS_GEGLU ? gelu_tanh_f32(g) : silu_f32(g);
            out_ptr[t_idx] = __float2bfloat16_rn(a * u);
        }
    }
}

// ---------------------------------------------------------------------------
// 10. fused_rope_neox_bf16: in-place NeoX (rotate_half) RoPE on Q + K
//     Q: [B, Hq, S, D], K: [B, Hk, S, D] (contiguous; either may be nullptr)
//     cos/sin: [S, rot_dim] or [B, S, rot_dim] (BF16 or FP32)
//     Supports partial rotary dimension: rot_dim <= D (even).
// ---------------------------------------------------------------------------
template <bool CS_IS_F32>
__global__ void fused_rope_neox_bf16_kernel(
    __nv_bfloat16* __restrict__ q_ptr,
    __nv_bfloat16* __restrict__ k_ptr,
    const void* __restrict__ cos_ptr,
    const void* __restrict__ sin_ptr,
    int B,
    int Hq,
    int Hk,
    int S,
    int D,
    int rot_dim,
    int64_t cos_batch_stride
) {
    int half_rot = rot_dim >> 1;
    int total_heads = Hq + Hk;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_work = static_cast<int64_t>(B) * total_heads * S * half_rot;
    if (idx >= total_work) return;

    int d = static_cast<int>(idx % half_rot);
    int64_t t = idx / half_rot;
    int s = static_cast<int>(t % S);
    t /= S;
    int h = static_cast<int>(t % total_heads);
    int b = static_cast<int>(t / total_heads);

    __nv_bfloat16* base = nullptr;
    if (h < Hq) {
        if (q_ptr == nullptr) return;
        base = q_ptr + ((static_cast<int64_t>(b) * Hq + h) * S + s) * D;
    } else {
        if (k_ptr == nullptr) return;
        int hk = h - Hq;
        base = k_ptr + ((static_cast<int64_t>(b) * Hk + hk) * S + s) * D;
    }

    int64_t cs_off = static_cast<int64_t>(b) * cos_batch_stride + static_cast<int64_t>(s) * rot_dim;
    float c0, c1, s0, s1;
    if constexpr (CS_IS_F32) {
        const float* cp = reinterpret_cast<const float*>(cos_ptr) + cs_off;
        const float* sp = reinterpret_cast<const float*>(sin_ptr) + cs_off;
        c0 = cp[d];
        c1 = cp[d + half_rot];
        s0 = sp[d];
        s1 = sp[d + half_rot];
    } else {
        const __nv_bfloat16* cp = reinterpret_cast<const __nv_bfloat16*>(cos_ptr) + cs_off;
        const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(sin_ptr) + cs_off;
        c0 = __bfloat162float(cp[d]);
        c1 = __bfloat162float(cp[d + half_rot]);
        s0 = __bfloat162float(sp[d]);
        s1 = __bfloat162float(sp[d + half_rot]);
    }

    float x0 = __bfloat162float(base[d]);
    float x1 = __bfloat162float(base[d + half_rot]);
    // Exact HuggingFace rotate_half convention:
    //   out[d]          = x[d] * cos[d]          + (-x[d + half]) * sin[d]
    //   out[d + half]   = x[d + half] * cos[d+h] + x[d] * sin[d + half]
    base[d] = __float2bfloat16_rn(fmaf(x0, c0, -x1 * s0));
    base[d + half_rot] = __float2bfloat16_rn(fmaf(x1, c1, x0 * s1));
}

// ---------------------------------------------------------------------------
// 11. fused_hadamard_bf16: normalized block Walsh-Hadamard transform
//     Supports power-of-2 block_size in {2, 4, 8, 16, 32, 64, 128, 256}.
//     Safe for both in-place (out == x) and out-of-place (out != x).
// ---------------------------------------------------------------------------
template <int BLOCK_SZ>
__global__ void fused_hadamard_warp_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t n_blocks,
    float inv_sqrt
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int64_t global_tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    int64_t blk = global_tid / BLOCK_SZ;
    bool valid = (blk < n_blocks);

    int local_i = lane & (BLOCK_SZ - 1);
    float v = valid ? __bfloat162float(x_ptr[global_tid]) : 0.0f;

    #pragma unroll
    for (int stride = 1; stride < BLOCK_SZ; stride <<= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        v = ((local_i & stride) == 0) ? (v + other) : (other - v);
    }
    if (valid) {
        out_ptr[global_tid] = __float2bfloat16_rn(v * inv_sqrt);
    }
}

// Register + warp-shuffle Hadamard for block sizes 64 (E=2), 128 (E=4), 256 (E=8).
// ZERO shared memory, ZERO __syncthreads(), vectorized loads/stores!
template <int ELEMS_PER_LANE, int WARPS_PER_CTA>
__global__ void fused_hadamard_reg_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t n_blocks,
    float inv_sqrt
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t blk = static_cast<int64_t>(blockIdx.x) * WARPS_PER_CTA + warp_id;
    bool valid = (blk < n_blocks);
    constexpr int BLOCK_SZ = 32 * ELEMS_PER_LANE;
    int64_t off = blk * BLOCK_SZ + lane * ELEMS_PER_LANE;

    float v[ELEMS_PER_LANE];
    if (valid) {
        if constexpr (ELEMS_PER_LANE == 2) {
            uint32_t raw = *reinterpret_cast<const uint32_t*>(x_ptr + off);
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
            v[0] = f.x;
            v[1] = f.y;
        } else if constexpr (ELEMS_PER_LANE == 4) {
            uint2 raw = *reinterpret_cast<const uint2*>(x_ptr + off);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            v[0] = f0.x;
            v[1] = f0.y;
            v[2] = f1.x;
            v[3] = f1.y;
        } else if constexpr (ELEMS_PER_LANE == 8) {
            uint4 raw = *reinterpret_cast<const uint4*>(x_ptr + off);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
            v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; ++i) v[i] = 0.0f;
    }

    // Intra-thread butterfly (strides 1, 2, ..., ELEMS_PER_LANE / 2)
    #pragma unroll
    for (int stride = 1; stride < ELEMS_PER_LANE; stride <<= 1) {
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; ++i) {
            if ((i & stride) == 0) {
                float a = v[i];
                float b = v[i + stride];
                v[i] = a + b;
                v[i + stride] = a - b;
            }
        }
    }

    // Inter-lane butterfly via warp shuffles (all 32 lanes active, ZERO barriers!)
    #pragma unroll
    for (int xor_mask = 1; xor_mask < 32; xor_mask <<= 1) {
        bool upper = (lane & xor_mask) != 0;
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; ++i) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, v[i], xor_mask);
            v[i] = upper ? (other - v[i]) : (v[i] + other);
        }
    }

    if (valid) {
        if constexpr (ELEMS_PER_LANE == 2) {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0] * inv_sqrt, v[1] * inv_sqrt);
            *reinterpret_cast<uint32_t*>(out_ptr + off) = *reinterpret_cast<const uint32_t*>(&b0);
        } else if constexpr (ELEMS_PER_LANE == 4) {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0] * inv_sqrt, v[1] * inv_sqrt);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2] * inv_sqrt, v[3] * inv_sqrt);
            uint2 outv;
            outv.x = *reinterpret_cast<const uint32_t*>(&b0);
            outv.y = *reinterpret_cast<const uint32_t*>(&b1);
            *reinterpret_cast<uint2*>(out_ptr + off) = outv;
        } else if constexpr (ELEMS_PER_LANE == 8) {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0] * inv_sqrt, v[1] * inv_sqrt);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2] * inv_sqrt, v[3] * inv_sqrt);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4] * inv_sqrt, v[5] * inv_sqrt);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6] * inv_sqrt, v[7] * inv_sqrt);
            uint4 outv;
            outv.x = *reinterpret_cast<const uint32_t*>(&b0);
            outv.y = *reinterpret_cast<const uint32_t*>(&b1);
            outv.z = *reinterpret_cast<const uint32_t*>(&b2);
            outv.w = *reinterpret_cast<const uint32_t*>(&b3);
            *reinterpret_cast<uint4*>(out_ptr + off) = outv;
        }
    }
}

// ---------------------------------------------------------------------------
// Public C ABI
// ---------------------------------------------------------------------------
extern "C" {

int launch_fused_int8_per_ch(
    const void* x,
    const void* q,
    const void* scale,
    void* out,
    int M,
    int N,
    int K,
    uintptr_t stream_ptr
) {
    if ((K & 15) != 0 || M < 1 || M > 8 || N <= 0) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int W = 4;
    int grid = (N + W - 1) / W;
    int threads = W * 32;
    #define L_I8(MV) fused_gemv_int8_per_ch_kernel<MV, W><<<grid, threads, 0, s>>>( \
        reinterpret_cast<const __nv_bfloat16*>(x), \
        reinterpret_cast<const int8_t*>(q), \
        reinterpret_cast<const float*>(scale), \
        reinterpret_cast<__nv_bfloat16*>(out), N, K)
    DISPATCH_M(L_I8, M);
    #undef L_I8
    return 0;
}

int launch_fused_fp8_per_ch(
    const void* x,
    const void* q,
    const void* scale,
    void* out,
    int M,
    int N,
    int K,
    uintptr_t stream_ptr
) {
    if ((K & 15) != 0 || M < 1 || M > 8 || N <= 0) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int W = 4;
    int grid = (N + W - 1) / W;
    int threads = W * 32;
    #define L_F8(MV) fused_gemv_fp8_per_ch_kernel<MV, W><<<grid, threads, 0, s>>>( \
        reinterpret_cast<const __nv_bfloat16*>(x), \
        reinterpret_cast<const uint8_t*>(q), \
        reinterpret_cast<const float*>(scale), \
        reinterpret_cast<__nv_bfloat16*>(out), N, K)
    DISPATCH_M(L_F8, M);
    #undef L_F8
    return 0;
}

int launch_fused_nvfp4_g16(
    const void* x,
    const void* qp,
    const void* sb,
    const void* sg,
    void* out,
    int M,
    int N,
    int K_half,
    int ng,
    uintptr_t stream_ptr
) {
    if ((K_half & 7) != 0 || M < 1 || M > 8 || N <= 0 || ng <= 0) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int W = 4;
    int grid = (N + W - 1) / W;
    int threads = W * 32;
    #define L_NF4(MV) fused_gemv_nvfp4_g16_kernel<MV, W><<<grid, threads, 0, s>>>( \
        reinterpret_cast<const __nv_bfloat16*>(x), \
        reinterpret_cast<const uint8_t*>(qp), \
        reinterpret_cast<const uint8_t*>(sb), \
        reinterpret_cast<const float*>(sg), \
        reinterpret_cast<__nv_bfloat16*>(out), N, K_half, ng)
    DISPATCH_M(L_NF4, M);
    #undef L_NF4
    return 0;
}

int launch_fused_int4_g32(
    const void* x,
    const void* qp,
    const void* sb,
    const void* sg,
    void* out,
    int M,
    int N,
    int K_half,
    int ng,
    uintptr_t stream_ptr
) {
    if ((K_half & 15) != 0 || M < 1 || M > 8 || N <= 0 || ng <= 0) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int W = 4;
    int grid = (N + W - 1) / W;
    int threads = W * 32;
    #define L_I4_32(MV) fused_gemv_int4_g32_kernel<MV, W><<<grid, threads, 0, s>>>( \
        reinterpret_cast<const __nv_bfloat16*>(x), \
        reinterpret_cast<const uint8_t*>(qp), \
        reinterpret_cast<const __half*>(sb), \
        reinterpret_cast<const float*>(sg), \
        reinterpret_cast<__nv_bfloat16*>(out), N, K_half, ng)
    DISPATCH_M(L_I4_32, M);
    #undef L_I4_32
    return 0;
}

int launch_fused_int4_g128_sym(
    const void* x,
    const void* qp,
    const void* sb,
    const void* sg,
    void* out,
    int M,
    int N,
    int K_half,
    int ng,
    uintptr_t stream_ptr
) {
    if ((K_half & 63) != 0 || M < 1 || M > 8 || N <= 0 || ng <= 0) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int W = 4;
    int grid = (N + W - 1) / W;
    int threads = W * 32;
    #define L_I4_128S(MV) fused_gemv_int4_g128_sym_kernel<MV, W><<<grid, threads, 0, s>>>( \
        reinterpret_cast<const __nv_bfloat16*>(x), \
        reinterpret_cast<const uint8_t*>(qp), \
        reinterpret_cast<const __half*>(sb), \
        reinterpret_cast<const float*>(sg), \
        reinterpret_cast<__nv_bfloat16*>(out), N, K_half, ng)
    DISPATCH_M(L_I4_128S, M);
    #undef L_I4_128S
    return 0;
}

int launch_fused_int4_g128_asym(
    const void* x,
    const void* qp,
    const void* sb,
    const void* zp,
    const void* sg,
    void* out,
    int M,
    int N,
    int K_half,
    int ng,
    uintptr_t stream_ptr
) {
    if ((K_half & 63) != 0 || M < 1 || M > 8 || N <= 0 || ng <= 0 || zp == nullptr) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int W = 4;
    int grid = (N + W - 1) / W;
    int threads = W * 32;
    #define L_I4_128A(MV) fused_gemv_int4_g128_asym_kernel<MV, W><<<grid, threads, 0, s>>>( \
        reinterpret_cast<const __nv_bfloat16*>(x), \
        reinterpret_cast<const uint8_t*>(qp), \
        reinterpret_cast<const __half*>(sb), \
        reinterpret_cast<const uint8_t*>(zp), \
        reinterpret_cast<const float*>(sg), \
        reinterpret_cast<__nv_bfloat16*>(out), N, K_half, ng)
    DISPATCH_M(L_I4_128A, M);
    #undef L_I4_128A
    return 0;
}

int launch_fused_int4_g128_gptq(
    const void* x,
    const void* qweight,
    const void* scales,
    const void* qzeros,
    void* out,
    int M,
    int N,
    int K,
    int sym,
    int zp_offset,
    uintptr_t stream_ptr
) {
    if ((K & 127) != 0 || M < 1 || M > 8 || N <= 0 || K <= 0) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int BN = 128;
    int grid = (N + BN - 1) / BN;
    int ng = K >> 7;
    #define L_GPTQ(MV) fused_gemv_int4_g128_gptq_kernel<MV, BN><<<grid, BN, 0, s>>>( \
        reinterpret_cast<const __nv_bfloat16*>(x), \
        reinterpret_cast<const uint32_t*>(qweight), \
        reinterpret_cast<const __half*>(scales), \
        reinterpret_cast<const uint32_t*>(qzeros), \
        reinterpret_cast<__nv_bfloat16*>(out), N, K, ng, sym, zp_offset)
    DISPATCH_M(L_GPTQ, M);
    #undef L_GPTQ
    return 0;
}

int launch_fused_rmsnorm_bf16(
    const void* x,
    const void* w,
    void* out,
    int rows,
    int cols,
    float eps,
    int with_scale,
    int weight_is_f32,
    int add_unit_offset,
    uintptr_t stream_ptr
) {
    if (rows <= 0 || cols <= 0) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = (cols <= 512) ? 64 : ((cols <= 1024) ? 128 : 256);
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x);
    auto* op = reinterpret_cast<__nv_bfloat16*>(out);
    if (with_scale) {
        if (weight_is_f32) {
            if (add_unit_offset) {
                fused_rmsnorm_bf16_kernel<true, true, true><<<rows, threads, 0, s>>>(xp, w, op, cols, eps);
            } else {
                fused_rmsnorm_bf16_kernel<true, true, false><<<rows, threads, 0, s>>>(xp, w, op, cols, eps);
            }
        } else {
            if (add_unit_offset) {
                fused_rmsnorm_bf16_kernel<true, false, true><<<rows, threads, 0, s>>>(xp, w, op, cols, eps);
            } else {
                fused_rmsnorm_bf16_kernel<true, false, false><<<rows, threads, 0, s>>>(xp, w, op, cols, eps);
            }
        }
    } else {
        fused_rmsnorm_bf16_kernel<false, false, false><<<rows, threads, 0, s>>>(xp, nullptr, op, cols, eps);
    }
    return 0;
}

int launch_fused_swiglu_bf16(
    const void* gate,
    const void* up,
    void* out,
    int64_t numel,
    uintptr_t stream_ptr
) {
    if (numel <= 0) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int64_t vec_n = numel >> 3;
    int64_t tail = numel & 7;
    int64_t total_threads = vec_n + tail;
    int threads = 256;
    int grid = static_cast<int>((total_threads + threads - 1) / threads);
    fused_gated_act_bf16_kernel<false><<<grid, threads, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<const __nv_bfloat16*>(up),
        reinterpret_cast<__nv_bfloat16*>(out),
        numel
    );
    return 0;
}

int launch_fused_geglu_bf16(
    const void* gate,
    const void* up,
    void* out,
    int64_t numel,
    uintptr_t stream_ptr
) {
    if (numel <= 0) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int64_t vec_n = numel >> 3;
    int64_t tail = numel & 7;
    int64_t total_threads = vec_n + tail;
    int threads = 256;
    int grid = static_cast<int>((total_threads + threads - 1) / threads);
    fused_gated_act_bf16_kernel<true><<<grid, threads, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<const __nv_bfloat16*>(up),
        reinterpret_cast<__nv_bfloat16*>(out),
        numel
    );
    return 0;
}

int launch_fused_rope_neox_bf16(
    void* q,
    void* k,
    const void* cos_ptr,
    const void* sin_ptr,
    int B,
    int Hq,
    int Hk,
    int S,
    int D,
    int rot_dim,
    int64_t cos_batch_stride,
    int cs_is_f32,
    uintptr_t stream_ptr
) {
    if (B <= 0 || S <= 0 || D <= 0 || rot_dim <= 0 || (rot_dim & 1) != 0 || rot_dim > D) return -1;
    int total_heads = Hq + Hk;
    if (total_heads <= 0) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int64_t total_work = static_cast<int64_t>(B) * total_heads * S * (rot_dim >> 1);
    int threads = 256;
    int grid = static_cast<int>((total_work + threads - 1) / threads);
    if (cs_is_f32) {
        fused_rope_neox_bf16_kernel<true><<<grid, threads, 0, s>>>(
            reinterpret_cast<__nv_bfloat16*>(q),
            reinterpret_cast<__nv_bfloat16*>(k),
            cos_ptr, sin_ptr,
            B, Hq, Hk, S, D, rot_dim, cos_batch_stride
        );
    } else {
        fused_rope_neox_bf16_kernel<false><<<grid, threads, 0, s>>>(
            reinterpret_cast<__nv_bfloat16*>(q),
            reinterpret_cast<__nv_bfloat16*>(k),
            cos_ptr, sin_ptr,
            B, Hq, Hk, S, D, rot_dim, cos_batch_stride
        );
    }
    return 0;
}

int launch_fused_hadamard_bf16(
    const void* x,
    void* out,
    int64_t numel,
    int block_size,
    uintptr_t stream_ptr
) {
    if (numel <= 0 || block_size < 2 || block_size > 256) return -1;
    if ((block_size & (block_size - 1)) != 0) return -1;
    if ((numel % block_size) != 0) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int64_t n_blocks = numel / block_size;
    float inv_sqrt = 1.0f / sqrtf(static_cast<float>(block_size));
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x);
    auto* op = reinterpret_cast<__nv_bfloat16*>(out);

    int threads = 256;
    int grid = static_cast<int>((numel + threads - 1) / threads);
    switch (block_size) {
        case 2:
            fused_hadamard_warp_bf16_kernel<2><<<grid, threads, 0, s>>>(xp, op, n_blocks, inv_sqrt);
            break;
        case 4:
            fused_hadamard_warp_bf16_kernel<4><<<grid, threads, 0, s>>>(xp, op, n_blocks, inv_sqrt);
            break;
        case 8:
            fused_hadamard_warp_bf16_kernel<8><<<grid, threads, 0, s>>>(xp, op, n_blocks, inv_sqrt);
            break;
        case 16:
            fused_hadamard_warp_bf16_kernel<16><<<grid, threads, 0, s>>>(xp, op, n_blocks, inv_sqrt);
            break;
        case 32:
            fused_hadamard_warp_bf16_kernel<32><<<grid, threads, 0, s>>>(xp, op, n_blocks, inv_sqrt);
            break;
        case 64: {
            constexpr int W = 4;
            int g64 = static_cast<int>((n_blocks + W - 1) / W);
            fused_hadamard_reg_bf16_kernel<2, W><<<g64, W * 32, 0, s>>>(xp, op, n_blocks, inv_sqrt);
            break;
        }
        case 128: {
            constexpr int W = 4;
            int g128 = static_cast<int>((n_blocks + W - 1) / W);
            fused_hadamard_reg_bf16_kernel<4, W><<<g128, W * 32, 0, s>>>(xp, op, n_blocks, inv_sqrt);
            break;
        }
        case 256: {
            constexpr int W = 4;
            int g256 = static_cast<int>((n_blocks + W - 1) / W);
            fused_hadamard_reg_bf16_kernel<8, W><<<g256, W * 32, 0, s>>>(xp, op, n_blocks, inv_sqrt);
            break;
        }
        default:
            return -1;
    }
    return 0;
}

}  // extern "C"
