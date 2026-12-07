#pragma once

#include "mlx/fast.h"
#include "mlx/mlx.h"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <string>

namespace emlx {

inline const std::string small_qmm_header = R"(
#include <metal_simdgroup_matrix>

inline half4 bf16x4_to_half4(ushort4 bits) {
  return half4(as_type<float>(uint(bits.x) << 16), as_type<float>(uint(bits.y) << 16),
               as_type<float>(uint(bits.z) << 16), as_type<float>(uint(bits.w) << 16));
}
)";

inline const std::string small_qmm_source = R"(
  constexpr uint KS = 8u;
  constexpr uint K = uint(K_IN);
  constexpr uint N = uint(N_COLS);
  constexpr uint M = uint(M_ROWS);
  constexpr uint KW = K >> 3;
  constexpr uint G = K >> 6;
  constexpr uint SPLITS = uint(SK);
  constexpr uint PER_SPLIT = (G + SPLITS - 1u) / SPLITS;

  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint n0 = threadgroup_position_in_grid.x * (8u * TN);
  const uint split = threadgroup_position_in_grid.z;
  const uint g_start = split * PER_SPLIT;
  const uint g_end = min(G, g_start + PER_SPLIT);

  const uint qid = lane >> 2;
  const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
  const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
  const uint b = fn >> 1;
  const uint sb = fm >> 1;
  const uint se = fm & 1u;

  float ct[TN][2];
  for (uint t = 0; t < TN; t++) {
    ct[t][0] = 0.0f;
    ct[t][1] = 0.0f;
  }

  const bool m0ok = fn < M;
  const bool m1ok = (fn + 1u) < M;
  const device ushort* x_bits = (const device ushort*)x;
  const device ushort* xr0 = x_bits + ulong(m0ok ? fn : 0u) * K;
  const device ushort* xr1 = x_bits + ulong(m1ok ? fn + 1u : 0u) * K;
  const device ushort* scale_bits = (const device ushort*)scales;
  const device ushort* bias_bits = (const device ushort*)biases;

  for (uint g0 = g_start + sg * UG; g0 < g_end; g0 += KS * UG) {
    uint2 wqs[UG][TN];
    float scs[UG][TN];
    float bis[UG][TN];
    for (uint u = 0; u < UG; u++) {
      const uint gl = min(g0 + u, g_end - 1u);
      for (uint t = 0; t < TN; t++) {
        const uint n = min(n0 + 8u * t + fm, N - 1u);
        const ulong word = ulong(n) * KW + 8u * gl + 2u * b;
        wqs[u][t] = uint2(w[word], w[word + 1]);
        scs[u][t] = as_type<float>(uint(scale_bits[ulong(n) * G + gl]) << 16);
        bis[u][t] = as_type<float>(uint(bias_bits[ulong(n) * G + gl]) << 16);
      }
    }

    for (uint u = 0; u < UG; u++) {
    const uint g = g0 + u;
    if (g >= g_end) {
      break;
    }
    const uint kx = 64u * g + 16u * sb + 4u * se;
    const half4 a0 = m0ok ? bf16x4_to_half4(*(const device ushort4*)(xr0 + kx)) : half4(0.0h);
    const half4 a1 = m0ok ? bf16x4_to_half4(*(const device ushort4*)(xr0 + kx + 8u)) : half4(0.0h);
    const half4 c0 = m1ok ? bf16x4_to_half4(*(const device ushort4*)(xr1 + kx)) : half4(0.0h);
    const half4 c1 = m1ok ? bf16x4_to_half4(*(const device ushort4*)(xr1 + kx + 8u)) : half4(0.0h);

    float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w)) +
               (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
    float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w)) +
               (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
    s0 += simd_shuffle_xor(s0, 2);
    s1 += simd_shuffle_xor(s1, 2);
    s0 += simd_shuffle_xor(s0, 4);
    s1 += simd_shuffle_xor(s1, 4);
    s0 += simd_shuffle_xor(s0, 16);
    s1 += simd_shuffle_xor(s1, 16);

    simdgroup_half8x8 Bm[8];
    Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
    Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
    Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
    Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
    Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
    Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
    Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
    Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

    for (uint t = 0; t < TN; t++) {
      const uint2 wq = wqs[u][t];
      const float sc = scs[u][t];
      const float bi = bis[u][t] - 1024.0f * sc;
      simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint i = 0; i < 2u; i++) {
        const uint wv = (i == 0u) ? wq.x : wq.y;
        for (uint tt = 0; tt < 4u; tt++) {
          simdgroup_half8x8 A;
          const half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
          A.thread_elements()[0] = h.x;
          A.thread_elements()[1] = h.y;
          simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
        }
      }
      ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
      ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
    }
    }
  }

  threadgroup float red[KS][TN][64];
  for (uint t = 0; t < TN; t++) {
    red[sg][t][fm * 8u + fn] = ct[t][0];
    red[sg][t][fm * 8u + fn + 1u] = ct[t][1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = lane + 32u * sg; e < TN * 64u; e += 32u * KS) {
    const uint t = e >> 6;
    const uint r = (e >> 3) & 7u;
    const uint m = e & 7u;
    const uint gn = n0 + 8u * t + r;
    if (m < M && gn < N) {
      float acc = 0.0f;
      for (uint k = 0; k < KS; k++) {
        acc += red[k][t][r * 8u + m];
      }
      out[(ulong(split) * M + m) * N + gn] = OutT(acc);
    }
  }
)";

inline const std::string small_qmm_reduce_source = R"(
  const uint index = thread_position_in_grid.x;
  if (index >= uint(TOTAL)) {
    return;
  }
  float acc = 0.0f;
  for (uint split = 0; split < uint(SK); split++) {
    acc += parts[ulong(split) * uint(TOTAL) + index];
  }
  out[index] = OutT(acc);
)";

inline bool small_qmm_enabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("EMLX_SMALL_QMM");
    return value == nullptr || std::string(value) != "0";
  }();
  return enabled;
}

inline int small_qmm_min_rows() {
  static const int rows = [] {
    const char *value = std::getenv("EMLX_SMALL_QMM_MIN_ROWS");
    return value == nullptr ? 4 : std::max(1, std::atoi(value));
  }();
  return rows;
}

inline const mlx::core::fast::CustomKernelFunction &small_qmm_kernel() {
  static const auto kernel = mlx::core::fast::metal_kernel(
      "emlx_small_qmm_q4_g64", {"x", "w", "scales", "biases"}, {"out"}, small_qmm_source,
      small_qmm_header);
  return kernel;
}

inline const mlx::core::fast::CustomKernelFunction &small_qmm_reduce_kernel() {
  static const auto kernel = mlx::core::fast::metal_kernel(
      "emlx_small_qmm_reduce", {"parts"}, {"out"}, small_qmm_reduce_source);
  return kernel;
}

inline std::optional<mlx::core::array>
small_quantized_matmul(const mlx::core::array &x, const mlx::core::array &w,
                       const mlx::core::array &scales,
                       const std::optional<mlx::core::array> &biases, bool transpose,
                       int group_size, int bits, const std::string &mode) {
  using namespace mlx::core;
  if (!small_qmm_enabled() || !transpose || bits != 4 || group_size != 64 ||
      mode != "affine" || !biases.has_value() || x.ndim() < 1 || w.ndim() != 2 ||
      w.dtype() != uint32 || scales.dtype() != bfloat16 || biases->dtype() != bfloat16 ||
      default_device() != Device::gpu) {
    return std::nullopt;
  }
  const int k = x.shape(-1);
  const int n = w.shape(0);
  if (k % 64 != 0 || w.shape(1) * 8 != k || scales.ndim() != 2 || scales.shape(0) != n ||
      scales.shape(1) != k / 64 || biases->shape() != scales.shape()) {
    return std::nullopt;
  }
  const int64_t rows64 = x.size() / k;
  if (rows64 < small_qmm_min_rows() || rows64 > 8) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 && x.dtype() != float16 && x.dtype() != float32) {
    return std::nullopt;
  }
  const int rows = static_cast<int>(rows64);
  const auto stream = default_stream(default_device());
  const array flat = astype(reshape(x, {rows, k}, stream), bfloat16, stream);
  const int tile = 4;
  const int unroll = 2;
  const int column_groups = (n + 8 * tile - 1) / (8 * tile);
  const int groups = k / 64;
  int splits = 1;
  while (column_groups * splits < 640 && groups / (splits * 2) >= 16) {
    splits *= 2;
  }
  const Dtype part_type = splits == 1 ? x.dtype() : float32;
  array product = small_qmm_kernel()(
      {flat, w, scales, *biases}, {{splits, rows, n}}, {part_type},
      {column_groups * 256, 1, splits}, {256, 1, 1},
      {{"M_ROWS", rows}, {"N_COLS", n}, {"K_IN", k}, {"TN", tile}, {"UG", unroll}, {"SK", splits},
       {"OutT", part_type}},
      std::nullopt, false, stream)[0];
  if (splits > 1) {
    const int total = rows * n;
    product = small_qmm_reduce_kernel()(
        {product}, {{rows, n}}, {x.dtype()}, {((total + 255) / 256) * 256, 1, 1}, {256, 1, 1},
        {{"TOTAL", total}, {"SK", splits}, {"OutT", x.dtype()}}, std::nullopt, false, stream)[0];
  }
  Shape shape = x.shape();
  shape.back() = n;
  return reshape(product, shape, stream);
}

}
