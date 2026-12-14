// Dual-variant abliteration kernels (v1 rank-1 and v2 per-layer rank-2 + row-norm preserving + shexp delta).
//
// v1: y <- y - lam * m * (r . y) * r on wo_b partials.
// v2:
//   - ablit_rows_v2: y <- g * (y - lam * ( (b0 . y) * b0 + (b1 . y) * b1 )) on bf16 wo_b partials / shout.
//   - ablit_shexp_delta: ymoe += -lam * ( (P0 . h_sh) * b0 + (P1 . h_sh) * b1 ) on fp32 ymoe after moe_routed,
//     where P = B^T W_2 for this rank's columns and h_sh is the quantised shared-expert activation (e4m3 + ue8m0).
//
// All kernels check the row's session slot variant on-device (CUDA-graph-safe): stock rows return immediately
// (bitwise no-op). Linear in partials, so every hook commutes with the TP=4 all-reduce.
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstring>

#include "dsk.h"

namespace dsk {
namespace {

__device__ __forceinline__ int row_variant(const int* __restrict__ slot_var, const int32_t* __restrict__ slot,
                                           int row, int nslots, int all_var) {
  if (!slot) return all_var;
  const int s = slot[row];
  return (s >= 0 && s < nslots) ? slot_var[s] : 0;
}

__device__ __forceinline__ float ue8m0_f32(uint32_t e) {
  return e ? __uint_as_float(e << 23) : 0.f;
}

__device__ __forceinline__ float e4m3_f32(uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return static_cast<float>(v);
}

__global__ void k_ablit_rows(__nv_bfloat16* __restrict__ y, int K, const float* __restrict__ r,
                             float lam, const int* __restrict__ slot_var,
                             const int32_t* __restrict__ slot, int R, int nslots, int all_var) {
  const int row = blockIdx.x;
  if (row >= R) return;
  if (row_variant(slot_var, slot, row, nslots, all_var) == 0) return;
  __nv_bfloat16* p = y + (size_t)row * K;
  float acc = 0.f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) acc += __bfloat162float(p[i]) * r[i];
  __shared__ float sdot[256];
  sdot[threadIdx.x] = acc;
  __syncthreads();
  for (int o = 128; o > 0; o >>= 1) {
    if (threadIdx.x < o) sdot[threadIdx.x] += sdot[threadIdx.x + o];
    __syncthreads();
  }
  __shared__ float c;
  if (threadIdx.x == 0) c = lam * sdot[0];
  __syncthreads();
  for (int i = threadIdx.x; i < K; i += blockDim.x)
    p[i] = __float2bfloat16(__bfloat162float(p[i]) - c * r[i]);
}

__global__ void k_ablit_rows_v2(__nv_bfloat16* __restrict__ y, int K, const float* __restrict__ basis,
                                const float* __restrict__ g, float lam, const int* __restrict__ slot_var,
                                const int32_t* __restrict__ slot, int R, int nslots, int all_var) {
  const int row = blockIdx.x;
  if (row >= R) return;
  if (row_variant(slot_var, slot, row, nslots, all_var) == 0) return;
  __nv_bfloat16* p = y + (size_t)row * K;
  const float* b0 = basis;
  const float* b1 = basis + K;
  float a0 = 0.f, a1 = 0.f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    const float v = __bfloat162float(p[i]);
    a0 += v * b0[i];
    a1 += v * b1[i];
  }
  __shared__ float s0[256], s1[256];
  s0[threadIdx.x] = a0;
  s1[threadIdx.x] = a1;
  __syncthreads();
  for (int o = 128; o > 0; o >>= 1) {
    if (threadIdx.x < o) {
      s0[threadIdx.x] += s0[threadIdx.x + o];
      s1[threadIdx.x] += s1[threadIdx.x + o];
    }
    __syncthreads();
  }
  __shared__ float c0, c1;
  if (threadIdx.x == 0) c0 = lam * s0[0], c1 = lam * s1[0];
  __syncthreads();
  if (g) {
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
      const float v = (__bfloat162float(p[i]) - c0 * b0[i] - c1 * b1[i]) * g[i];
      p[i] = __float2bfloat16(v);
    }
  } else {
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
      const float v = __bfloat162float(p[i]) - c0 * b0[i] - c1 * b1[i];
      p[i] = __float2bfloat16(v);
    }
  }
}

__global__ void k_ablit_shexp_delta(float* __restrict__ ymoe, int K, const uint8_t* __restrict__ hq_sh,
                                    const uint8_t* __restrict__ hs_sh, int inter, const float* __restrict__ P,
                                    const float* __restrict__ basis, float lam, const int* __restrict__ slot_var,
                                    const int32_t* __restrict__ slot, int R, int nslots, int all_var) {
  const int row = blockIdx.x;
  if (row >= R) return;
  if (row_variant(slot_var, slot, row, nslots, all_var) == 0) return;
  const int jb = inter >> 5;
  const uint8_t* hq = hq_sh + (size_t)row * inter;
  const uint8_t* hs = hs_sh + (size_t)row * jb;
  const float* p0 = P;
  const float* p1 = P + inter;
  float u0 = 0.f, u1 = 0.f;
  for (int j = threadIdx.x; j < inter; j += blockDim.x) {
    const float h = e4m3_f32(hq[j]) * ue8m0_f32(hs[j >> 5]);
    u0 += p0[j] * h;
    u1 += p1[j] * h;
  }
  __shared__ float s0[256], s1[256];
  s0[threadIdx.x] = u0;
  s1[threadIdx.x] = u1;
  __syncthreads();
  for (int o = 128; o > 0; o >>= 1) {
    if (threadIdx.x < o) {
      s0[threadIdx.x] += s0[threadIdx.x + o];
      s1[threadIdx.x] += s1[threadIdx.x + o];
    }
    __syncthreads();
  }
  __shared__ float c0, c1;
  if (threadIdx.x == 0) c0 = lam * s0[0], c1 = lam * s1[0];
  __syncthreads();
  float* out = ymoe + (size_t)row * K;
  const float* b0 = basis;
  const float* b1 = basis + K;
  for (int i = threadIdx.x; i < K; i += blockDim.x)
    out[i] -= c0 * b0[i] + c1 * b1[i];
}

float host_e4m3_f32(uint8_t b) {
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 0xF;
  const int man = b & 0x7;
  if (exp == 15 && man == 7) return NAN;
  float v = (exp == 0) ? std::ldexp((float)man / 8.0f, -6) : std::ldexp(1.0f + (float)man / 8.0f, exp - 7);
  return sign ? -v : v;
}

float host_ue8m0_f32(uint8_t e) {
  if (e == 0) return 0.f;
  uint32_t bits = (uint32_t)e << 23;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

}  // namespace

void ablit_rows(__nv_bfloat16* y, int K, const float* r, float lam, const int* slot_var, const int32_t* slot, int R,
                int nslots, int all_var, cudaStream_t st) {
  if (R <= 0 || lam == 0.f || (slot == nullptr && all_var == 0)) return;
  k_ablit_rows<<<R, 256, 0, st>>>(y, K, r, lam, slot_var, slot, R, nslots, all_var);
}

void ablit_row_reference(float* y, int K, const float* r, float lam) {
  float d = 0.f;
  for (int i = 0; i < K; i++) d += y[i] * r[i];
  for (int i = 0; i < K; i++) y[i] -= lam * d * r[i];
}

void ablit_rows_v2(__nv_bfloat16* y, int K, const float* basis, const float* g, float lam,
                   const int* slot_var, const int32_t* slot, int R, int nslots, int all_var, cudaStream_t st) {
  if (R <= 0 || lam == 0.f || (slot == nullptr && all_var == 0)) return;
  k_ablit_rows_v2<<<R, 256, 0, st>>>(y, K, basis, g, lam, slot_var, slot, R, nslots, all_var);
}

void ablit_row_v2_reference(float* y, int K, const float* basis, const float* g, float lam) {
  const float *b0 = basis, *b1 = basis + K;
  double d0 = 0.0, d1 = 0.0;
  for (int i = 0; i < K; i++) d0 += (double)y[i] * b0[i], d1 += (double)y[i] * b1[i];
  const float c0 = (float)(lam * d0), c1 = (float)(lam * d1);
  for (int i = 0; i < K; i++) {
    float v = y[i] - c0 * b0[i] - c1 * b1[i];
    if (g) v *= g[i];
    y[i] = v;
  }
}

void ablit_shexp_delta(float* ymoe, int K, const uint8_t* hq_sh, const uint8_t* hs_sh, int inter,
                       const float* P, const float* basis, float lam,
                       const int* slot_var, const int32_t* slot, int R, int nslots, int all_var, cudaStream_t st) {
  if (R <= 0 || lam == 0.f || (slot == nullptr && all_var == 0)) return;
  k_ablit_shexp_delta<<<R, 256, 0, st>>>(ymoe, K, hq_sh, hs_sh, inter, P, basis, lam, slot_var, slot, R, nslots,
                                         all_var);
}

void ablit_shexp_delta_reference(float* ymoe, int K, const uint8_t* hq_sh, const uint8_t* hs_sh, int inter,
                                 const float* P, const float* basis, float lam) {
  const float *p0 = P, *p1 = P + inter;
  double u0 = 0.0, u1 = 0.0;
  for (int j = 0; j < inter; j++) {
    const float h = host_e4m3_f32(hq_sh[j]) * host_ue8m0_f32(hs_sh[j >> 5]);
    u0 += (double)p0[j] * h;
    u1 += (double)p1[j] * h;
  }
  const float c0 = (float)(lam * u0), c1 = (float)(lam * u1);
  const float *b0 = basis, *b1 = basis + K;
  for (int i = 0; i < K; i++) ymoe[i] -= c0 * b0[i] + c1 * b1[i];
}

}  // namespace dsk
