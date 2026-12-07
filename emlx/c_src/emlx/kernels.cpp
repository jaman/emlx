#include "emlx/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace emlx {
namespace kernels {

using namespace mlx::core;

namespace {

constexpr int partial_threads = 256;
constexpr int finalize_threads = 256;
constexpr int elementwise_threads = 256;
constexpr int target_partial_groups = 256;

const std::string moments_header = R"(
inline void merge_moments(thread float &count, thread float &mean,
                          thread float &m2, float other_count,
                          float other_mean, float other_m2) {
  if (other_count == 0.0f) {
    return;
  }
  float total = count + other_count;
  float delta = other_mean - mean;
  float other_share = other_count / total;
  mean += delta * other_share;
  m2 += other_m2 + delta * delta * count * other_share;
  count = total;
}
)";

const std::string partials_source = R"(
  const uint lane = thread_position_in_threadgroup.x;
  const uint row_lane = thread_position_in_threadgroup.y;
  const uint vector_index = thread_position_in_grid.x;
  const uint chunk = threadgroup_position_in_grid.y;
  const uint batch = threadgroup_position_in_grid.z;
  const uint first_row = chunk * ROWS;
  const uint row_count = min(uint(ROWS), uint(N) - first_row);
  const bool active = vector_index < uint(C / V);
  const uint channel = vector_index * V;

  threadgroup float lane_means[TY * TX * V];
  threadgroup float lane_m2s[TY * TX * V];

  float shift[V];
  float sums[V];
  float squares[V];
  for (int v = 0; v < V; v++) {
    shift[v] = 0.0f;
    sums[v] = 0.0f;
    squares[v] = 0.0f;
  }

  const uint batch_offset = uint(batch) * uint(N) * uint(C);
  float count = 0.0f;
  uint row = row_lane;
  if (active && row < row_count) {
    const uint start = batch_offset + uint(first_row + row) * uint(C) + channel;
    for (int v = 0; v < V; v++) {
      shift[v] = float(x[start + v]);
    }
  }
  for (; active && row < row_count; row += TY) {
    const uint start = batch_offset + uint(first_row + row) * uint(C) + channel;
    for (int v = 0; v < V; v++) {
      float deviation = float(x[start + v]) - shift[v];
      sums[v] += deviation;
      squares[v] += deviation * deviation;
    }
    count += 1.0f;
  }

  const uint slot = (row_lane * TX + lane) * V;
  for (int v = 0; v < V; v++) {
    float mean = count > 0.0f ? shift[v] + sums[v] / count : 0.0f;
    float m2 = count > 0.0f ? max(squares[v] - sums[v] * sums[v] / count, 0.0f) : 0.0f;
    lane_means[slot + v] = mean;
    lane_m2s[slot + v] = m2;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (active && row_lane == 0) {
    for (int v = 0; v < V; v++) {
      float total = 0.0f;
      float mean = 0.0f;
      float m2 = 0.0f;
      for (uint other = 0; other < uint(TY); other++) {
        float other_count = other < row_count ? float((row_count - other + TY - 1) / TY) : 0.0f;
        uint other_slot = (other * TX + lane) * V + v;
        merge_moments(total, mean, m2, other_count, lane_means[other_slot], lane_m2s[other_slot]);
      }
      const uint out = (uint(batch) * CHUNKS + chunk) * 2 * uint(C) + channel + v;
      partials[out] = mean;
      partials[out + C] = m2;
    }
  }
)";

const std::string finalize_source = R"(
  const uint lane = thread_position_in_threadgroup.x;
  const uint group = threadgroup_position_in_grid.y;
  const uint batch = threadgroup_position_in_grid.z;
  const uint per_group = uint(C / G);

  threadgroup float lane_counts[TF];
  threadgroup float lane_means[TF];
  threadgroup float lane_m2s[TF];

  float count = 0.0f;
  float mean = 0.0f;
  float m2 = 0.0f;
  for (uint item = lane; item < uint(CHUNKS) * per_group; item += TF) {
    const uint chunk = item / per_group;
    const uint channel = group * per_group + item % per_group;
    const float item_count = float(min(uint(ROWS), uint(N) - chunk * uint(ROWS)));
    const uint at = (uint(batch) * CHUNKS + chunk) * 2 * uint(C) + channel;
    merge_moments(count, mean, m2, item_count, partials[at], partials[at + C]);
  }
  lane_counts[lane] = count;
  lane_means[lane] = mean;
  lane_m2s[lane] = m2;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint stride = TF / 2; stride > 0; stride /= 2) {
    if (lane < stride) {
      merge_moments(count, mean, m2, lane_counts[lane + stride], lane_means[lane + stride],
                    lane_m2s[lane + stride]);
      lane_counts[lane] = count;
      lane_means[lane] = mean;
      lane_m2s[lane] = m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float group_mean = lane_means[0];
  const float variance = lane_m2s[0] / lane_counts[0];
  const float inverse_std = metal::precise::rsqrt(variance + as_type<float>(EPS_BITS));
  for (uint offset = lane; offset < per_group; offset += TF) {
    const uint channel = group * per_group + offset;
    const uint at = batch * uint(C) + channel;
    means[at] = group_mean;
    scales[at] = inverse_std * float(weight[channel]);
  }
)";

const std::string upsample_source = R"(
  const uint index = uint(thread_position_in_grid.x) * V;
  if (index >= uint(TOTAL) * 4) {
    return;
  }
  const uint channel = index % uint(C);
  const uint pixel = index / uint(C);
  const uint out_column = pixel % uint(2 * W);
  const uint out_image_row = pixel / uint(2 * W);
  const uint out_row = out_image_row % uint(2 * H);
  const uint batch = out_image_row / uint(2 * H);
  const uint source = ((batch * uint(H) + out_row / 2) * uint(W) + out_column / 2) * uint(C) + channel;
  for (int v = 0; v < V; v++) {
    out[index + v] = x[source + v];
  }
)";

const std::string gated_delta_body = R"(
  const uint lane = thread_position_in_threadgroup.x;
  const uint column = thread_position_in_grid.y;
  const uint head_row = thread_position_in_grid.z;
  const uint batch = head_row / uint(H);
  const uint head = head_row % uint(H);
  float memory[PER];
  for (int i = 0; i < PER; i++) {
    const uint row = lane * uint(PER) + uint(i);
    memory[i] = row < uint(DK) ? float(state[(head_row * uint(DK) + row) * uint(DV) + column]) : 0.0f;
  }
  for (int t = 0; t < T; t++) {
    const uint token = (batch * uint(T) + uint(t)) * uint(H) + head;
    const float decay = metal::exp(float(g[token]));
    const float strength = float(beta[token]);
    float recalled = 0.0f;
    for (int i = 0; i < PER; i++) {
      const uint row = lane * uint(PER) + uint(i);
      memory[i] *= decay;
      if (row < uint(DK)) {
        recalled += memory[i] * float(k[token * uint(DK) + row]);
      }
    }
    recalled = simd_sum(recalled);
    const float delta = (float(v[token * uint(DV) + column]) - recalled) * strength;
    float read = 0.0f;
    for (int i = 0; i < PER; i++) {
      const uint row = lane * uint(PER) + uint(i);
      if (row < uint(DK)) {
        memory[i] += float(k[token * uint(DK) + row]) * delta;
        read += memory[i] * float(q[token * uint(DK) + row]);
      }
    }
    read = simd_sum(read);
    if (lane == 0) {
      y[token * uint(DV) + column] = read;
    }
    STEP_WRITE
  }
  for (int i = 0; i < PER; i++) {
    const uint row = lane * uint(PER) + uint(i);
    if (row < uint(DK)) {
      final_state[(head_row * uint(DK) + row) * uint(DV) + column] = memory[i];
    }
  }
)";

const std::string gated_delta_step_write = R"(
    for (int i = 0; i < PER; i++) {
      const uint row = lane * uint(PER) + uint(i);
      if (row < uint(DK)) {
        states[(token * uint(DK) + row) * uint(DV) + column] = memory[i];
      }
    }
)";

const std::string gated_delta_projections_body = R"(
  const uint lane = thread_position_in_threadgroup.x;
  const uint column = thread_position_in_grid.y;
  const uint head_row = thread_position_in_grid.z;
  const uint batch = head_row / uint(H);
  const uint head = head_row % uint(H);
  const uint key_head = head / uint(H / KH);
  const float query_factor = metal::rsqrt(float(DK));
  const float rate = float(decay_rate[head]);
  const float bias = float(dt_bias[head]);
  float memory[PER];
  float keys[PER];
  float queries[PER];
  for (int i = 0; i < PER; i++) {
    const uint row = lane * uint(PER) + uint(i);
    memory[i] = row < uint(DK) ? float(state[(head_row * uint(DK) + row) * uint(DV) + column]) : 0.0f;
  }
  for (int t = 0; t < T; t++) {
    const uint token = (batch * uint(T) + uint(t)) * uint(H) + head;
    const uint key_token = (batch * uint(T) + uint(t)) * uint(KH) + key_head;
    float key_squares = 0.0f;
    float query_squares = 0.0f;
    for (int i = 0; i < PER; i++) {
      const uint row = lane * uint(PER) + uint(i);
      keys[i] = row < uint(DK) ? float(k[key_token * uint(DK) + row]) : 0.0f;
      queries[i] = row < uint(DK) ? float(q[key_token * uint(DK) + row]) : 0.0f;
      key_squares += keys[i] * keys[i];
      query_squares += queries[i] * queries[i];
    }
    const float key_scale = metal::rsqrt(simd_sum(key_squares) + 1.0e-6f);
    const float query_scale = metal::rsqrt(simd_sum(query_squares) + 1.0e-6f) * query_factor;
    const float shifted = float(a[token]) + bias;
    const float grown = 1.0f + metal::exp(shifted);
    const float softplus = shifted > 20.0f
        ? shifted
        : metal::log(grown) - ((grown - 1.0f) - metal::exp(shifted)) / grown;
    const float decay = metal::exp(rate * softplus);
    const float strength = 1.0f / (1.0f + metal::exp(-float(b[token])));
    float recalled = 0.0f;
    for (int i = 0; i < PER; i++) {
      keys[i] *= key_scale;
      memory[i] *= decay;
      recalled += memory[i] * keys[i];
    }
    recalled = simd_sum(recalled);
    const float delta = (float(v[token * uint(DV) + column]) - recalled) * strength;
    float read = 0.0f;
    for (int i = 0; i < PER; i++) {
      memory[i] += keys[i] * delta;
      read += memory[i] * queries[i] * query_scale;
    }
    read = simd_sum(read);
    if (lane == 0) {
      y[token * uint(DV) + column] = read;
    }
    STEP_WRITE
  }
  for (int i = 0; i < PER; i++) {
    const uint row = lane * uint(PER) + uint(i);
    if (row < uint(DK)) {
      final_state[(head_row * uint(DK) + row) * uint(DV) + column] = memory[i];
    }
  }
)";

const std::string gated_delta_prep_body = R"(
  const uint lane = thread_position_in_threadgroup.x;
  const uint key_head = thread_position_in_grid.y;
  const uint token = thread_position_in_grid.z;
  const uint groups = uint(H / KH);
  const uint key_token = token * uint(KH) + key_head;
  float queries[PER];
  float keys[PER];
  float query_squares = 0.0f;
  float key_squares = 0.0f;
  for (int i = 0; i < PER; i++) {
    const uint row = lane * uint(PER) + uint(i);
    queries[i] = row < uint(DK) ? float(q[key_token * uint(DK) + row]) : 0.0f;
    keys[i] = row < uint(DK) ? float(k[key_token * uint(DK) + row]) : 0.0f;
    query_squares += queries[i] * queries[i];
    key_squares += keys[i] * keys[i];
  }
  const float query_scale = metal::rsqrt(simd_sum(query_squares) + 1.0e-6f) * metal::rsqrt(float(DK));
  const float key_scale = metal::rsqrt(simd_sum(key_squares) + 1.0e-6f);
  for (int i = 0; i < PER; i++) {
    const uint row = lane * uint(PER) + uint(i);
    if (row < uint(DK)) {
      query_normed[key_token * uint(DK) + row] = queries[i] * query_scale;
      key_normed[key_token * uint(DK) + row] = keys[i] * key_scale;
    }
  }
  for (uint group = lane; group < groups; group += 32) {
    const uint head = key_head * groups + group;
    const uint at = token * uint(H) + head;
    const float shifted = float(a[at]) + float(dt_bias[head]);
    const float grown = 1.0f + metal::exp(shifted);
    const float softplus = shifted > 20.0f
        ? shifted
        : metal::log(grown) - ((grown - 1.0f) - metal::exp(shifted)) / grown;
    decay[at] = metal::exp(float(decay_rate[head]) * softplus);
    strength[at] = 1.0f / (1.0f + metal::exp(-float(b[at])));
  }
)";

const std::string gated_delta_columns_body = R"(
  const uint lane = thread_position_in_threadgroup.x % 32;
  const uint simdgroup = thread_position_in_threadgroup.x / 32;
  const uint column = (thread_position_in_grid.y * 4 + simdgroup) * 4;
  const uint head_row = thread_position_in_grid.z;
  const uint batch = head_row / uint(H);
  const uint head = head_row % uint(H);
  const uint key_head = head / uint(H / KH);
  const uint row = lane * 4;
  if (column >= uint(DV)) {
    return;
  }
  float4 memory[4];
  for (int c = 0; c < 4; c++) {
    for (int i = 0; i < 4; i++) {
      memory[c][i] = float(state[(head_row * uint(DK) + row + uint(i)) * uint(DV) + column + uint(c)]);
    }
  }
  for (int t = 0; t < T; t++) {
    const uint token = batch * uint(T) + uint(t);
    const uint at = token * uint(H) + head;
    const uint key_at = (token * uint(KH) + key_head) * uint(DK) + row;
    const float step_decay = decay[at];
    const float step_strength = strength[at];
    const float4 key = *reinterpret_cast<const device float4*>(key_normed + key_at);
    const float4 query = *reinterpret_cast<const device float4*>(query_normed + key_at);
    for (int c = 0; c < 4; c++) {
      memory[c] *= step_decay;
    }
    const float4 recalled = simd_sum(float4(dot(memory[0], key), dot(memory[1], key), dot(memory[2], key), dot(memory[3], key)));
    const uint value_at = at * uint(DV) + column;
    const float4 values = float4(float(v[value_at]), float(v[value_at + 1]), float(v[value_at + 2]), float(v[value_at + 3]));
    const float4 delta = (values - recalled) * step_strength;
    for (int c = 0; c < 4; c++) {
      memory[c] += key * delta[c];
    }
    const float4 read = simd_sum(float4(dot(memory[0], query), dot(memory[1], query), dot(memory[2], query), dot(memory[3], query)));
    if (lane == 0) {
      for (int c = 0; c < 4; c++) {
        y[value_at + uint(c)] = read[c];
      }
    }
  }
  for (int c = 0; c < 4; c++) {
    for (int i = 0; i < 4; i++) {
      final_state[(head_row * uint(DK) + row + uint(i)) * uint(DV) + column + uint(c)] = memory[c][i];
    }
  }
)";

std::string with_steps(std::string source, bool keep_steps) {
  const std::string marker = "STEP_WRITE";
  source.replace(source.find(marker), marker.size(),
                 keep_steps ? gated_delta_step_write : "");
  return source;
}

const fast::CustomKernelFunction &gated_delta_projections_kernel(bool keep_steps) {
  static const auto kernel = fast::metal_kernel(
      "emlx_gated_delta_projections",
      {"q", "k", "v", "a", "b", "decay_rate", "dt_bias", "state"},
      {"y", "final_state"}, with_steps(gated_delta_projections_body, false));
  static const auto steps_kernel = fast::metal_kernel(
      "emlx_gated_delta_projections_steps",
      {"q", "k", "v", "a", "b", "decay_rate", "dt_bias", "state"},
      {"y", "final_state", "states"},
      with_steps(gated_delta_projections_body, true));
  return keep_steps ? steps_kernel : kernel;
}

const fast::CustomKernelFunction &gated_delta_prep_kernel() {
  static const auto kernel = fast::metal_kernel(
      "emlx_gated_delta_prep", {"q", "k", "a", "b", "decay_rate", "dt_bias"},
      {"query_normed", "key_normed", "decay", "strength"},
      gated_delta_prep_body);
  return kernel;
}

const fast::CustomKernelFunction &gated_delta_columns_kernel() {
  static const auto kernel = fast::metal_kernel(
      "emlx_gated_delta_columns",
      {"query_normed", "key_normed", "v", "decay", "strength", "state"},
      {"y", "final_state"}, gated_delta_columns_body);
  return kernel;
}

std::vector<array> gated_delta_projections_columns(
    const array &q, const array &k, const array &v, const array &a,
    const array &b, const array &decay_rate, const array &dt_bias,
    const array &state, Stream stream) {
  int batch = q.shape(0);
  int length = q.shape(1);
  int key_heads = q.shape(2);
  int key_dim = q.shape(3);
  int heads = v.shape(2);
  int value_dim = v.shape(3);
  auto prepared = gated_delta_prep_kernel()(
      {q, k, a, b, decay_rate, dt_bias},
      {{batch, length, key_heads, key_dim},
       {batch, length, key_heads, key_dim},
       {batch, length, heads},
       {batch, length, heads}},
      {float32, float32, float32, float32}, {32, key_heads, batch * length},
      {32, 1, 1},
      {{"H", heads},
       {"KH", key_heads},
       {"DK", key_dim},
       {"PER", (key_dim + 31) / 32}},
      std::nullopt, false, stream);
  return gated_delta_columns_kernel()(
      {prepared[0], prepared[1], v, prepared[2], prepared[3],
       astype(state, float32, stream)},
      {{batch, length, heads, value_dim}, {batch, heads, key_dim, value_dim}},
      {float32, float32}, {128, value_dim / 16, batch * heads}, {128, 1, 1},
      {{"T", length},
       {"H", heads},
       {"KH", key_heads},
       {"DK", key_dim},
       {"DV", value_dim}},
      std::nullopt, false, stream);
}

std::string gated_delta_source(bool keep_steps) {
  return with_steps(gated_delta_body, keep_steps);
}

const fast::CustomKernelFunction &gated_delta_kernel() {
  static const auto kernel = fast::metal_kernel(
      "emlx_gated_delta", {"q", "k", "v", "g", "beta", "state"},
      {"y", "final_state"}, gated_delta_source(false));
  return kernel;
}

const fast::CustomKernelFunction &gated_delta_steps_kernel() {
  static const auto kernel = fast::metal_kernel(
      "emlx_gated_delta_steps", {"q", "k", "v", "g", "beta", "state"},
      {"y", "final_state", "states"}, gated_delta_source(true));
  return kernel;
}

const fast::CustomKernelFunction &partials_kernel() {
  static const auto kernel = fast::metal_kernel(
      "emlx_group_norm_partials", {"x"}, {"partials"}, partials_source,
      moments_header);
  return kernel;
}

const fast::CustomKernelFunction &finalize_kernel() {
  static const auto kernel = fast::metal_kernel(
      "emlx_group_norm_finalize", {"partials", "weight"}, {"means", "scales"},
      finalize_source, moments_header);
  return kernel;
}

const fast::CustomKernelFunction &upsample_kernel() {
  static const auto kernel = fast::metal_kernel(
      "emlx_nearest_upsample_2x", {"x"}, {"out"}, upsample_source);
  return kernel;
}

int vector_width(int channels) {
  if (channels % 4 == 0) {
    return 4;
  }
  if (channels % 2 == 0) {
    return 2;
  }
  return 1;
}

int to_int(int64_t value, const char *what) {
  if (value > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(std::string(what) + " is too large");
  }
  return static_cast<int>(value);
}

int float_bits(float value) {
  int bits;
  std::memcpy(&bits, &value, sizeof(float));
  return bits;
}

int ceil_div(int64_t numerator, int64_t denominator) {
  return to_int((numerator + denominator - 1) / denominator, "a grid size");
}

void check_group_norm(const array &x, const array &weight, const array &bias,
                      int groups) {
  if (x.ndim() < 2) {
    throw std::invalid_argument(
        "[group_norm] input must have a batch axis and a channel axis");
  }
  if (!issubdtype(x.dtype(), floating)) {
    throw std::invalid_argument("[group_norm] input must be a float type");
  }
  int channels = x.shape(-1);
  if (groups <= 0 || channels % groups != 0) {
    throw std::invalid_argument(
        "[group_norm] the channel count must be a multiple of the groups");
  }
  if (weight.size() != static_cast<size_t>(channels) ||
      bias.size() != static_cast<size_t>(channels)) {
    throw std::invalid_argument(
        "[group_norm] weight and bias must hold one value per channel");
  }
}

array normalize(const array &x, const array &mean, const array &scale,
                const array &bias, Stream stream) {
  auto centered = subtract(astype(x, float32, stream), mean, stream);
  auto shifted = add(multiply(centered, scale, stream), astype(bias, float32, stream), stream);
  return astype(shifted, x.dtype(), stream);
}

Shape channel_coefficient_shape(const array &x) {
  Shape shape(x.ndim(), 1);
  shape.front() = x.shape(0);
  shape.back() = x.shape(-1);
  return shape;
}

array group_norm_composite(const array &x, const array &weight,
                           const array &bias, int groups, float eps,
                           Stream stream) {
  int batch = x.shape(0);
  int per_group = x.shape(-1) / groups;
  auto grouped = reshape(astype(x, float32, stream),
                         {batch, -1, groups, per_group}, stream);
  std::vector<int> group_axes = {1, 3};
  auto first = slice(grouped, {0, 0, 0, 0}, {batch, 1, groups, 1}, stream);
  auto shifted = subtract(grouped, first, stream);
  auto shifted_mean = mean(shifted, group_axes, true, stream);
  auto deviation = subtract(shifted, shifted_mean, stream);
  auto variance = mean(square(deviation, stream), group_axes, true, stream);
  auto group_mean = add(first, shifted_mean, stream);
  auto inverse_std = rsqrt(add(variance, array(eps), stream), stream);
  auto coefficient_shape = channel_coefficient_shape(x);
  auto per_channel = [&](const array &per_group_value) {
    return reshape(broadcast_to(per_group_value, {batch, 1, groups, per_group}, stream),
                   coefficient_shape, stream);
  };
  auto scale = multiply(per_channel(inverse_std), astype(weight, float32, stream), stream);
  return normalize(x, per_channel(group_mean), scale, bias, stream);
}

array group_norm_metal(const array &x, const array &weight, const array &bias,
                       int groups, float eps, Stream stream) {
  int batch = x.shape(0);
  int channels = x.shape(-1);
  int positions = to_int(x.size() / (static_cast<size_t>(batch) * channels),
                         "the position count");
  int width = vector_width(channels);
  int lanes = channels / width;
  int lane_threads = std::min(lanes, partial_threads);
  int row_threads = std::max(1, partial_threads / lane_threads);
  int lane_groups = ceil_div(lanes, lane_threads);
  int wanted_chunks = std::max(
      1, target_partial_groups / std::max(1, batch * lane_groups));
  int chunk_limit = ceil_div(positions, row_threads);
  int chunks = std::min(wanted_chunks, chunk_limit);
  int rows = ceil_div(positions, chunks);
  chunks = ceil_div(positions, rows);

  auto partials = partials_kernel()(
      {x}, {{batch, chunks, 2, channels}}, {float32},
      {lanes, row_threads * chunks, batch}, {lane_threads, row_threads, 1},
      {{"C", channels},
       {"V", width},
       {"N", positions},
       {"ROWS", rows},
       {"CHUNKS", chunks},
       {"TX", lane_threads},
       {"TY", row_threads}},
      std::nullopt, false, stream)[0];

  auto coefficient_shape = channel_coefficient_shape(x);

  auto coefficients = finalize_kernel()(
      {partials, weight}, {coefficient_shape, coefficient_shape},
      {float32, float32},
      {finalize_threads, groups, batch}, {finalize_threads, 1, 1},
      {{"C", channels},
       {"G", groups},
       {"N", positions},
       {"ROWS", rows},
       {"CHUNKS", chunks},
       {"TF", finalize_threads},
       {"EPS_BITS", float_bits(eps)}},
      std::nullopt, false, stream);

  return normalize(x, coefficients[0], coefficients[1], bias, stream);
}

std::vector<array> gated_delta_metal(const array &q, const array &k,
                                     const array &v, const array &g,
                                     const array &beta, const array &state,
                                     bool keep_steps, Stream stream) {
  int batch = q.shape(0);
  int length = q.shape(1);
  int heads = q.shape(2);
  int key_dim = q.shape(3);
  int value_dim = v.shape(3);
  int per_lane = ceil_div(key_dim, 32);
  std::vector<array> inputs = {
      astype(q, float32, stream),    astype(k, float32, stream),
      astype(v, float32, stream),    astype(g, float32, stream),
      astype(beta, float32, stream), astype(state, float32, stream)};
  std::vector<Shape> shapes = {{batch, length, heads, value_dim},
                               {batch, heads, key_dim, value_dim}};
  std::vector<Dtype> types = {float32, float32};
  if (keep_steps) {
    shapes.push_back({batch, length, heads, key_dim, value_dim});
    types.push_back(float32);
  }
  const auto &kernel = keep_steps ? gated_delta_steps_kernel() : gated_delta_kernel();
  return kernel(inputs, shapes, types, {32, value_dim, batch * heads},
                {32, 1, 1},
                {{"T", length},
                 {"H", heads},
                 {"DK", key_dim},
                 {"DV", value_dim},
                 {"PER", per_lane}},
                std::nullopt, false, stream);
}

std::vector<array> gated_delta_composite(const array &q, const array &k,
                                         const array &v, const array &g,
                                         const array &beta, const array &state,
                                         bool keep_steps, Stream stream) {
  int batch = q.shape(0);
  int length = q.shape(1);
  int heads = q.shape(2);
  int key_dim = q.shape(3);
  int value_dim = v.shape(3);
  auto memory = astype(state, float32, stream);
  std::vector<array> reads;
  std::vector<array> states;
  auto token = [&](const array &tensor, int t) {
    auto start = Shape(tensor.ndim(), 0);
    auto stop = tensor.shape();
    start[1] = t;
    stop[1] = t + 1;
    return squeeze(astype(slice(tensor, start, stop, stream), float32, stream), 1, stream);
  };
  for (int t = 0; t < length; t++) {
    auto q_t = token(q, t);
    auto k_t = token(k, t);
    auto v_t = token(v, t);
    auto decay = exp(token(g, t), stream);
    auto strength = token(beta, t);
    memory = multiply(memory, reshape(decay, {batch, heads, 1, 1}, stream), stream);
    auto keys = reshape(k_t, {batch, heads, key_dim, 1}, stream);
    auto recalled = sum(multiply(memory, keys, stream), 2, false, stream);
    auto delta = multiply(subtract(v_t, recalled, stream),
                          reshape(strength, {batch, heads, 1}, stream), stream);
    memory = add(memory, multiply(keys, reshape(delta, {batch, heads, 1, value_dim}, stream), stream),
                 stream);
    auto queries = reshape(q_t, {batch, heads, key_dim, 1}, stream);
    reads.push_back(sum(multiply(memory, queries, stream), 2, false, stream));
    if (keep_steps) {
      states.push_back(memory);
    }
  }
  std::vector<array> outputs = {stack(reads, 1, stream), memory};
  if (keep_steps) {
    outputs.push_back(stack(states, 1, stream));
  }
  return outputs;
}

std::vector<array> gated_delta_projections_metal(
    const array &q, const array &k, const array &v, const array &a,
    const array &b, const array &decay_rate, const array &dt_bias,
    const array &state, bool keep_steps, Stream stream) {
  int batch = q.shape(0);
  int length = q.shape(1);
  int key_heads = q.shape(2);
  int key_dim = q.shape(3);
  int heads = v.shape(2);
  int value_dim = v.shape(3);
  if (!keep_steps && key_dim == 128 && value_dim % 16 == 0) {
    return gated_delta_projections_columns(q, k, v, a, b, decay_rate, dt_bias,
                                           state, stream);
  }
  std::vector<array> inputs = {q, k, v, a, b, decay_rate, dt_bias,
                               astype(state, float32, stream)};
  std::vector<Shape> shapes = {{batch, length, heads, value_dim},
                               {batch, heads, key_dim, value_dim}};
  std::vector<Dtype> types = {float32, float32};
  if (keep_steps) {
    shapes.push_back({batch, length, heads, key_dim, value_dim});
    types.push_back(float32);
  }
  return gated_delta_projections_kernel(keep_steps)(
      inputs, shapes, types, {32, value_dim, batch * heads}, {32, 1, 1},
      {{"T", length},
       {"H", heads},
       {"KH", key_heads},
       {"DK", key_dim},
       {"DV", value_dim},
       {"PER", ceil_div(key_dim, 32)}},
      std::nullopt, false, stream);
}

std::vector<array> gated_delta_projections_composite(
    const array &q, const array &k, const array &v, const array &a,
    const array &b, const array &decay_rate, const array &dt_bias,
    const array &state, bool keep_steps, Stream stream) {
  int repeats = v.shape(2) / q.shape(2);
  auto normalized = [&](const array &x) {
    auto values = astype(x, float32, stream);
    auto squares = sum(multiply(values, values, stream), -1, true, stream);
    auto scaled = multiply(values, rsqrt(add(squares, array(1.0e-6f), stream), stream), stream);
    return repeat(scaled, repeats, 2, stream);
  };
  auto query = multiply(normalized(q), array(1.0f / std::sqrt(float(q.shape(3)))), stream);
  auto shifted = add(astype(a, float32, stream), astype(dt_bias, float32, stream), stream);
  auto softplus = where(greater(shifted, array(20.0f), stream), shifted,
                        log1p(exp(shifted, stream), stream), stream);
  auto g = multiply(astype(decay_rate, float32, stream), softplus, stream);
  auto beta = sigmoid(astype(b, float32, stream), stream);
  return gated_delta_composite(query, normalized(k), v, g, beta, state, keep_steps, stream);
}

array nearest_upsample_2x_composite(const array &x, Stream stream) {
  int batch = x.shape(0);
  int height = x.shape(1);
  int width = x.shape(2);
  int channels = x.shape(3);
  auto expanded = reshape(x, {batch, height, 1, width, 1, channels}, stream);
  auto repeated = broadcast_to(expanded, {batch, height, 2, width, 2, channels}, stream);
  return reshape(contiguous(repeated, false, stream),
                 {batch, height * 2, width * 2, channels}, stream);
}

array nearest_upsample_2x_metal(const array &x, Stream stream) {
  int batch = x.shape(0);
  int height = x.shape(1);
  int width = x.shape(2);
  int channels = x.shape(3);
  int vector = vector_width(channels);
  int64_t total = static_cast<int64_t>(x.size());
  to_int(total * 4, "the output element count");
  return upsample_kernel()(
      {x}, {{batch, height * 2, width * 2, channels}}, {x.dtype()},
      {ceil_div(total * 4, vector), 1, 1}, {elementwise_threads, 1, 1},
      {{"H", height},
       {"W", width},
       {"C", channels},
       {"V", vector},
       {"TOTAL", to_int(total, "the element count")}},
      std::nullopt, false, stream)[0];
}

}

array group_norm(const array &x, const array &weight, const array &bias,
                 int groups, float eps, StreamOrDevice s) {
  check_group_norm(x, weight, bias, groups);
  if (x.size() == 0) {
    return x;
  }
  Stream stream = to_stream(s);
  if (stream.device == Device::gpu) {
    return group_norm_metal(x, weight, bias, groups, eps, stream);
  }
  return group_norm_composite(x, weight, bias, groups, eps, stream);
}

array nearest_upsample_2x(const array &x, StreamOrDevice s) {
  if (x.ndim() != 4) {
    throw std::invalid_argument(
        "[nearest_upsample_2x] input must be {batch, height, width, channels}");
  }
  if (x.size() == 0) {
    return zeros({x.shape(0), x.shape(1) * 2, x.shape(2) * 2, x.shape(3)},
                 x.dtype(), s);
  }
  Stream stream = to_stream(s);
  if (stream.device == Device::gpu) {
    return nearest_upsample_2x_metal(x, stream);
  }
  return nearest_upsample_2x_composite(x, stream);
}

std::vector<array> gated_delta(const array &q, const array &k, const array &v,
                               const array &g, const array &beta,
                               const array &state, bool keep_steps,
                               StreamOrDevice s) {
  if (q.ndim() != 4 || k.shape() != q.shape() || v.ndim() != 4 ||
      g.ndim() != 3 || beta.shape() != g.shape() || state.ndim() != 4) {
    throw std::invalid_argument(
        "[gated_delta] expected q and k {batch, length, heads, key_dim}, v "
        "{batch, length, heads, value_dim}, g and beta {batch, length, heads} "
        "and state {batch, heads, key_dim, value_dim}");
  }
  Stream stream = to_stream(s);
  if (stream.device == Device::gpu) {
    return gated_delta_metal(q, k, v, g, beta, state, keep_steps, stream);
  }
  return gated_delta_composite(q, k, v, g, beta, state, keep_steps, stream);
}

std::vector<array> gated_delta_projections(
    const array &q, const array &k, const array &v, const array &a,
    const array &b, const array &decay_rate, const array &dt_bias,
    const array &state, bool keep_steps, StreamOrDevice s) {
  if (q.ndim() != 4 || k.shape() != q.shape() || v.ndim() != 4 ||
      a.ndim() != 3 || b.shape() != a.shape() || state.ndim() != 4 ||
      v.shape(2) % q.shape(2) != 0 || a.shape(2) != v.shape(2) ||
      decay_rate.size() != v.shape(2) || dt_bias.size() != v.shape(2)) {
    throw std::invalid_argument(
        "[gated_delta_projections] expected q and k {batch, length, "
        "key_heads, key_dim}, v {batch, length, heads, value_dim} with heads "
        "a multiple of key_heads, a and b {batch, length, heads}, decay_rate "
        "and dt_bias {heads} and state {batch, heads, key_dim, value_dim}");
  }
  Stream stream = to_stream(s);
  if (stream.device == Device::gpu) {
    return gated_delta_projections_metal(q, k, v, a, b, decay_rate, dt_bias,
                                         state, keep_steps, stream);
  }
  return gated_delta_projections_composite(q, k, v, a, b, decay_rate, dt_bias,
                                           state, keep_steps, stream);
}

}
}
