#pragma once

#include "mlx/fast.h"
#include "mlx/mlx.h"

#include <optional>
#include <string>
#include <vector>

namespace emlx {

inline const std::string chunked_top_k_header = R"(
inline float ranked_value(float value) {
  return isnan(value) ? INFINITY : value;
}

inline bool ranks_above(float value, uint id, float best, uint best_id) {
  return value > best || (value == best && id < best_id);
}
)";

inline const std::string chunked_top_k_chunks_source = R"(
  const uint chunk = threadgroup_position_in_grid.x;
  const uint row = threadgroup_position_in_grid.y;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint base = chunk * 2048u + sg * 256u;
  const ulong row_base = ulong(row) * uint(V);

  float vals[8];
  uint ids[8];
  float my_v = -INFINITY;
  uint my_slot = 0u;
  uint my_id = 0xFFFFFFFFu;
  for (uint i = 0u; i < 8u; ++i) {
    const uint idx = base + (i < 4u ? lane * 4u + i : 128u + lane * 4u + (i - 4u));
    const bool inside = idx < uint(V);
    vals[i] = inside ? ranked_value(float(logits[row_base + idx])) : -INFINITY;
    ids[i] = inside ? idx : 0xFFFFFFFFu;
    if (ids[i] != 0xFFFFFFFFu && (my_id == 0xFFFFFFFFu || ranks_above(vals[i], ids[i], my_v, my_id))) {
      my_v = vals[i];
      my_slot = i;
      my_id = ids[i];
    }
  }

  threadgroup float sm_v[8][32];
  threadgroup uint sm_id[8][32];
  for (uint k = 0u; k < uint(K); ++k) {
    const float sg_v = simd_max(my_id == 0xFFFFFFFFu ? -INFINITY : my_v);
    const uint sg_id = simd_min((my_id != 0xFFFFFFFFu && my_v == sg_v) ? my_id : 0xFFFFFFFFu);
    if (lane == 0u) {
      sm_v[sg][k] = sg_v;
      sm_id[sg][k] = sg_id;
    }
    if (my_id == sg_id && my_id != 0xFFFFFFFFu) {
      ids[my_slot] = 0xFFFFFFFFu;
      my_v = -INFINITY;
      my_slot = 0u;
      my_id = 0xFFFFFFFFu;
      for (uint i = 0u; i < 8u; ++i) {
        if (ids[i] != 0xFFFFFFFFu && (my_id == 0xFFFFFFFFu || ranks_above(vals[i], ids[i], my_v, my_id))) {
          my_v = vals[i];
          my_slot = i;
          my_id = ids[i];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float mv[8];
    uint mi[8];
    float b_v = -INFINITY;
    uint b_s = 0u;
    uint b_i = 0xFFFFFFFFu;
    for (uint i = 0u; i < 8u; ++i) {
      const uint pos = i * 32u + lane;
      const bool inside = pos < 8u * uint(K);
      mv[i] = inside ? sm_v[pos / uint(K)][pos % uint(K)] : -INFINITY;
      mi[i] = inside ? sm_id[pos / uint(K)][pos % uint(K)] : 0xFFFFFFFFu;
      if (mi[i] != 0xFFFFFFFFu && (b_i == 0xFFFFFFFFu || ranks_above(mv[i], mi[i], b_v, b_i))) {
        b_v = mv[i];
        b_s = i;
        b_i = mi[i];
      }
    }
    const ulong out_base = (ulong(row) * uint(CHUNKS) + chunk) * uint(K);
    for (uint k = 0u; k < uint(K); ++k) {
      const float wv = simd_max(b_i == 0xFFFFFFFFu ? -INFINITY : b_v);
      const uint wid = simd_min((b_i != 0xFFFFFFFFu && b_v == wv) ? b_i : 0xFFFFFFFFu);
      if (lane == 0u) {
        part_values[out_base + k] = wv;
        part_ids[out_base + k] = wid;
      }
      if (b_i == wid && b_i != 0xFFFFFFFFu) {
        mi[b_s] = 0xFFFFFFFFu;
        b_v = -INFINITY;
        b_s = 0u;
        b_i = 0xFFFFFFFFu;
        for (uint i = 0u; i < 8u; ++i) {
          if (mi[i] != 0xFFFFFFFFu && (b_i == 0xFFFFFFFFu || ranks_above(mv[i], mi[i], b_v, b_i))) {
            b_v = mv[i];
            b_s = i;
            b_i = mi[i];
          }
        }
      }
    }
  }
)";

inline const std::string chunked_top_k_merge_source = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint tid = thread_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  constexpr uint TOTAL = uint(CHUNKS) * uint(K);
  constexpr uint PER_THREAD = (TOTAL + 255u) / 256u;
  const ulong src = ulong(row) * TOTAL;

  float vals[PER_THREAD];
  uint ids[PER_THREAD];
  float my_v = -INFINITY;
  uint my_slot = 0u;
  uint my_id = 0xFFFFFFFFu;
  for (uint i = 0u; i < PER_THREAD; ++i) {
    const uint pos = i * 256u + tid;
    const bool inside = pos < TOTAL;
    vals[i] = inside ? part_values[src + pos] : -INFINITY;
    ids[i] = inside ? part_ids[src + pos] : 0xFFFFFFFFu;
    if (ids[i] != 0xFFFFFFFFu && (my_id == 0xFFFFFFFFu || ranks_above(vals[i], ids[i], my_v, my_id))) {
      my_v = vals[i];
      my_slot = i;
      my_id = ids[i];
    }
  }

  threadgroup float sm_v[8][32];
  threadgroup uint sm_id[8][32];
  for (uint k = 0u; k < uint(K); ++k) {
    const float sg_v = simd_max(my_id == 0xFFFFFFFFu ? -INFINITY : my_v);
    const uint sg_id = simd_min((my_id != 0xFFFFFFFFu && my_v == sg_v) ? my_id : 0xFFFFFFFFu);
    if (lane == 0u) {
      sm_v[sg][k] = sg_v;
      sm_id[sg][k] = sg_id;
    }
    if (my_id == sg_id && my_id != 0xFFFFFFFFu) {
      ids[my_slot] = 0xFFFFFFFFu;
      my_v = -INFINITY;
      my_slot = 0u;
      my_id = 0xFFFFFFFFu;
      for (uint i = 0u; i < PER_THREAD; ++i) {
        if (ids[i] != 0xFFFFFFFFu && (my_id == 0xFFFFFFFFu || ranks_above(vals[i], ids[i], my_v, my_id))) {
          my_v = vals[i];
          my_slot = i;
          my_id = ids[i];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float mv[8];
    uint mi[8];
    float b_v = -INFINITY;
    uint b_s = 0u;
    uint b_i = 0xFFFFFFFFu;
    for (uint i = 0u; i < 8u; ++i) {
      const uint pos = i * 32u + lane;
      const bool inside = pos < 8u * uint(K);
      mv[i] = inside ? sm_v[pos / uint(K)][pos % uint(K)] : -INFINITY;
      mi[i] = inside ? sm_id[pos / uint(K)][pos % uint(K)] : 0xFFFFFFFFu;
      if (mi[i] != 0xFFFFFFFFu && (b_i == 0xFFFFFFFFu || ranks_above(mv[i], mi[i], b_v, b_i))) {
        b_v = mv[i];
        b_s = i;
        b_i = mi[i];
      }
    }
    for (uint k = 0u; k < uint(K); ++k) {
      const float wv = simd_max(b_i == 0xFFFFFFFFu ? -INFINITY : b_v);
      const uint wid = simd_min((b_i != 0xFFFFFFFFu && b_v == wv) ? b_i : 0xFFFFFFFFu);
      if (lane == 0u) {
        out[ulong(row) * uint(K) + k] = int(wid);
      }
      if (b_i == wid && b_i != 0xFFFFFFFFu) {
        mi[b_s] = 0xFFFFFFFFu;
        b_v = -INFINITY;
        b_s = 0u;
        b_i = 0xFFFFFFFFu;
        for (uint i = 0u; i < 8u; ++i) {
          if (mi[i] != 0xFFFFFFFFu && (b_i == 0xFFFFFFFFu || ranks_above(mv[i], mi[i], b_v, b_i))) {
            b_v = mv[i];
            b_s = i;
            b_i = mi[i];
          }
        }
      }
    }
  }
)";

inline const mlx::core::fast::CustomKernelFunction &chunked_top_k_chunks_kernel() {
  static const auto kernel = mlx::core::fast::metal_kernel(
      "emlx_chunked_top_k_chunks", {"logits"}, {"part_values", "part_ids"},
      chunked_top_k_chunks_source, chunked_top_k_header);
  return kernel;
}

inline const mlx::core::fast::CustomKernelFunction &chunked_top_k_merge_kernel() {
  static const auto kernel = mlx::core::fast::metal_kernel(
      "emlx_chunked_top_k_merge", {"part_values", "part_ids"}, {"out"},
      chunked_top_k_merge_source, chunked_top_k_header);
  return kernel;
}

inline std::optional<std::vector<mlx::core::array>>
chunked_top_k(const mlx::core::array &t, int axis, int k) {
  using namespace mlx::core;
  if (t.ndim() < 1 || axis != static_cast<int>(t.ndim()) - 1 || k < 1 || k > 32 ||
      default_device() != Device::gpu ||
      (t.dtype() != float32 && t.dtype() != bfloat16 && t.dtype() != float16)) {
    return std::nullopt;
  }
  const int vocabulary = t.shape(-1);
  if (vocabulary < 8192) {
    return std::nullopt;
  }
  const int64_t rows64 = t.size() / vocabulary;
  if (rows64 < 1 || rows64 > 65535) {
    return std::nullopt;
  }
  const int rows = static_cast<int>(rows64);
  const int chunks = (vocabulary + 2047) / 2048;
  if (chunks * k > 256 * 64) {
    return std::nullopt;
  }
  const auto stream = default_stream(default_device());
  const array flat = reshape(t, {rows, vocabulary}, stream);
  auto parts = chunked_top_k_chunks_kernel()(
      {flat}, {{rows, chunks * k}, {rows, chunks * k}}, {float32, uint32},
      {chunks * 256, rows, 1}, {256, 1, 1},
      {{"V", vocabulary}, {"K", k}, {"CHUNKS", chunks}}, std::nullopt, false, stream);
  array ids = chunked_top_k_merge_kernel()(
      {parts[0], parts[1]}, {{rows, k}}, {int32}, {256, rows, 1}, {256, 1, 1},
      {{"K", k}, {"CHUNKS", chunks}}, std::nullopt, false, stream)[0];
  Shape shape = t.shape();
  shape.back() = k;
  array indices = reshape(ids, shape, stream);
  return std::vector<array>{take_along_axis(t, indices, axis, stream), indices};
}

}
