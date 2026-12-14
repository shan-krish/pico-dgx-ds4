// Standalone unit tests for ABLT v1 (rank-1) and ABLT v2 (rank-2 + row-norm + shexp FP8 delta).
// Allocates a few MB on GPU 0; safe beside a live serving engine.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "dsk.h"

static void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

int main() {
  constexpr int K = 5120, R = 8, NSLOTS = 4, INTER = 576, JB = INTER / 32;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 0.5f);

  // Orthonormal basis b0, b1
  std::vector<float> basis(2 * K);
  for (int i = 0; i < 2 * K; i++) basis[i] = nd(rng);
  auto norm = [&](float* v) {
    double s = 0;
    for (int i = 0; i < K; i++) s += (double)v[i] * v[i];
    float inv = (float)(1.0 / std::sqrt(s));
    for (int i = 0; i < K; i++) v[i] *= inv;
  };
  norm(&basis[0]);
  double dot01 = 0;
  for (int i = 0; i < K; i++) dot01 += (double)basis[i] * basis[K + i];
  for (int i = 0; i < K; i++) basis[K + i] -= (float)dot01 * basis[i];
  norm(&basis[K]);

  std::vector<float> g(K);
  for (int i = 0; i < K; i++) g[i] = 1.0f + 0.02f * nd(rng);

  std::vector<int32_t> slot(R), slot_var(NSLOTS, 0);
  slot_var[0] = 1;
  slot_var[1] = 0;
  for (int i = 0; i < R; i++) slot[i] = i % 2;

  std::vector<__nv_bfloat16> hy(R * K);
  for (int i = 0; i < R * K; i++) hy[i] = __float2bfloat16(nd(rng));

  __nv_bfloat16 *dy = nullptr;
  float *db = nullptr, *dg = nullptr, *dymoe = nullptr, *dP = nullptr;
  uint8_t *dhq = nullptr, *dhs = nullptr;
  int32_t *dvar = nullptr, *dslot = nullptr;

  check(cudaMalloc(&dy, sizeof(__nv_bfloat16) * R * K), "malloc dy");
  check(cudaMalloc(&db, sizeof(float) * 2 * K), "malloc db");
  check(cudaMalloc(&dg, sizeof(float) * K), "malloc dg");
  check(cudaMalloc(&dvar, sizeof(int32_t) * NSLOTS), "malloc dvar");
  check(cudaMalloc(&dslot, sizeof(int32_t) * R), "malloc dslot");
  check(cudaMalloc(&dymoe, sizeof(float) * R * K), "malloc dymoe");
  check(cudaMalloc(&dP, sizeof(float) * 2 * INTER), "malloc dP");
  check(cudaMalloc(&dhq, R * INTER), "malloc dhq");
  check(cudaMalloc(&dhs, R * JB), "malloc dhs");

  check(cudaMemcpy(db, basis.data(), sizeof(float) * 2 * K, cudaMemcpyHostToDevice), "h2d db");
  check(cudaMemcpy(dg, g.data(), sizeof(float) * K, cudaMemcpyHostToDevice), "h2d dg");
  check(cudaMemcpy(dvar, slot_var.data(), sizeof(int32_t) * NSLOTS, cudaMemcpyHostToDevice), "h2d dvar");
  check(cudaMemcpy(dslot, slot.data(), sizeof(int32_t) * R, cudaMemcpyHostToDevice), "h2d dslot");

  int bad = 0;

  // Test 1: v1 backward compatibility
  {
    const float lam = 1.85f;
    check(cudaMemcpy(dy, hy.data(), sizeof(__nv_bfloat16) * R * K, cudaMemcpyHostToDevice), "h2d y v1");
    dsk::ablit_rows(dy, K, db, lam, dvar, dslot, R, NSLOTS, 0, 0);
    check(cudaDeviceSynchronize(), "v1 sync");
    std::vector<__nv_bfloat16> got(R * K);
    check(cudaMemcpy(got.data(), dy, sizeof(__nv_bfloat16) * R * K, cudaMemcpyDeviceToHost), "d2h v1");
    double worst = 0;
    for (int r = 0; r < R; r++) {
      if (!slot_var[slot[r]]) {
        for (int i = 0; i < K; i++)
          if (got[r * K + i] != hy[r * K + i]) { std::printf("v1 stock changed row %d\n", r); bad++; break; }
      } else {
        std::vector<float> ref(K);
        for (int i = 0; i < K; i++) ref[i] = __bfloat162float(hy[r * K + i]);
        dsk::ablit_row_reference(ref.data(), K, basis.data(), lam);
        for (int i = 0; i < K; i++) {
          double e = std::fabs(__bfloat162float(got[r * K + i]) - ref[i]);
          if (e > worst) worst = e;
        }
      }
    }
    std::printf("v1 rank-1 mixed batch: max |err|=%.6f\n", worst);
    if (worst > 0.01) bad++;
  }

  // Test 2: v2 rank-2 + row-norm-preserving g (mixed batch + uniform stock no-op)
  {
    const float lam = 1.92f;
    check(cudaMemcpy(dy, hy.data(), sizeof(__nv_bfloat16) * R * K, cudaMemcpyHostToDevice), "h2d y v2");
    dsk::ablit_rows_v2(dy, K, db, dg, lam, dvar, dslot, R, NSLOTS, 0, 0);
    check(cudaDeviceSynchronize(), "v2 sync");
    std::vector<__nv_bfloat16> got(R * K);
    check(cudaMemcpy(got.data(), dy, sizeof(__nv_bfloat16) * R * K, cudaMemcpyDeviceToHost), "d2h v2");
    double worst = 0;
    for (int r = 0; r < R; r++) {
      if (!slot_var[slot[r]]) {
        for (int i = 0; i < K; i++)
          if (got[r * K + i] != hy[r * K + i]) { std::printf("v2 stock changed row %d\n", r); bad++; break; }
      } else {
        std::vector<float> ref(K);
        for (int i = 0; i < K; i++) ref[i] = __bfloat162float(hy[r * K + i]);
        dsk::ablit_row_v2_reference(ref.data(), K, basis.data(), g.data(), lam);
        for (int i = 0; i < K; i++) {
          double e = std::fabs(__bfloat162float(got[r * K + i]) - ref[i]);
          if (e > worst) worst = e;
        }
      }
    }
    std::printf("v2 rank-2+np mixed batch: max |err|=%.6f\n", worst);
    if (worst > 0.01) bad++;

    // Uniform all_var=0 must be bitwise no-op
    check(cudaMemcpy(dy, hy.data(), sizeof(__nv_bfloat16) * R * K, cudaMemcpyHostToDevice), "h2d y v2 noop");
    dsk::ablit_rows_v2(dy, K, db, dg, lam, nullptr, nullptr, R, NSLOTS, 0, 0);
    check(cudaDeviceSynchronize(), "v2 noop sync");
    check(cudaMemcpy(got.data(), dy, sizeof(__nv_bfloat16) * R * K, cudaMemcpyDeviceToHost), "d2h v2 noop");
    if (std::memcmp(got.data(), hy.data(), sizeof(__nv_bfloat16) * R * K) != 0) {
      std::printf("v2 all_var=0 modified output!\n");
      bad++;
    }
  }

  // Test 3: v2 shexp FP8 delta on fp32 ymoe (mixed batch)
  {
    const float lam = 1.74f;
    std::vector<float> ymoe0(R * K), P(2 * INTER);
    for (auto& v : ymoe0) v = nd(rng);
    for (auto& v : P) v = nd(rng);
    std::vector<uint8_t> hq(R * INTER), hs(R * JB);
    std::uniform_int_distribution<int> bdist(0, 255), sdist(118, 126);
    for (auto& b : hq) {
      int v = bdist(rng);
      if ((v & 0x7F) == 0x7F) v = 0;  // avoid NaN
      b = (uint8_t)v;
    }
    for (auto& s : hs) s = (uint8_t)sdist(rng);

    check(cudaMemcpy(dymoe, ymoe0.data(), sizeof(float) * R * K, cudaMemcpyHostToDevice), "h2d ymoe");
    check(cudaMemcpy(dP, P.data(), sizeof(float) * 2 * INTER, cudaMemcpyHostToDevice), "h2d P");
    check(cudaMemcpy(dhq, hq.data(), hq.size(), cudaMemcpyHostToDevice), "h2d hq");
    check(cudaMemcpy(dhs, hs.data(), hs.size(), cudaMemcpyHostToDevice), "h2d hs");

    dsk::ablit_shexp_delta(dymoe, K, dhq, dhs, INTER, dP, db, lam, dvar, dslot, R, NSLOTS, 0, 0);
    check(cudaDeviceSynchronize(), "shexp sync");

    std::vector<float> got(R * K);
    check(cudaMemcpy(got.data(), dymoe, sizeof(float) * R * K, cudaMemcpyDeviceToHost), "d2h ymoe");
    double worst = 0;
    for (int r = 0; r < R; r++) {
      if (!slot_var[slot[r]]) {
        if (std::memcmp(&got[r * K], &ymoe0[r * K], sizeof(float) * K) != 0) {
          std::printf("shexp stock changed row %d\n", r);
          bad++;
        }
      } else {
        std::vector<float> ref(ymoe0.begin() + r * K, ymoe0.begin() + (r + 1) * K);
        dsk::ablit_shexp_delta_reference(ref.data(), K, &hq[r * INTER], &hs[r * JB], INTER, P.data(), basis.data(), lam);
        for (int i = 0; i < K; i++) {
          double e = std::fabs(got[r * K + i] - ref[i]) / std::max(1.0, std::fabs((double)ref[i]));
          if (e > worst) worst = e;
        }
      }
    }
    std::printf("v2 shexp FP8 delta mixed batch: max rel err=%.2e\n", worst);
    if (worst > 1e-5) bad++;
  }

  std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
  return bad == 0 ? 0 : 1;
}
