// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// build.py extracts the exact final selection from the installed AITER
// sources at build time. See AITER-LICENSE for their MIT license and notices.
#include "exact.hpp"

namespace {
constexpr int kWidth = 1 << 20;
constexpr int kTop = 2048;
constexpr int kSample = 8192;
constexpr unsigned kCapacity = 12288;

struct alignas(256) Workspace {
  uint32_t threshold;
  float cutoff;
  unsigned count;
  unsigned overflow;
  alignas(256) uint64_t records[kCapacity];
};
static_assert(sizeof(Workspace) == 98560);

// Fold the sampled scores into descending bins. Saturate extreme
// exponents while preserving a conservative lower bound for every bin.
constexpr unsigned kBins = 8192;
__device__ __forceinline__ unsigned bin_for(float x) {
  constexpr int half = kBins / 2;
  constexpr int bias = 112 * 128;
  const unsigned bits = __float_as_uint(x);
  const int slot = min(half - 1, max(0, int((bits & 0x7fffffffu) >> 16) - bias));
  return (bits >> 31) ? half + slot : half - 1 - slot;
}
__device__ __forceinline__ unsigned bound(unsigned bin) {
  constexpr unsigned half = kBins / 2;
  constexpr unsigned bias = 112 * 128;
  if (bin == kBins - 1) return 0x007fffffu;  // -inf
  if (bin == half - 1) return 0x7fffffffu;  // -0
  if (bin < half) return 0x80000000u + ((bias + half - 1u - bin) << 16);
  return 0x80000000u - ((bias + bin - half + 1u) << 16);
}

// Map two aligned float4 reads per lane to the same 512 stratified runs as
// the staged 6.5-margin pilot. One histogram covers both admission bytes.
// Scores outside the represented exponent range saturate the edge bins.
__global__ __launch_bounds__(1024, 1)
void pilot(const float* logits, const int* ends, Workspace* ws) {
  constexpr int per = kBins / 1024;
  const int n = min(kWidth, max(0, *ends));
  const int tid = threadIdx.x;
  if (tid == 0) {
    ws->count = 0;
    ws->overflow = 0;
    if (n < kSample) {
      ws->threshold = 0;
      ws->cutoff = __builtin_inff();
    }
  }
  if (n < kSample) return;
  const float expected = float(kTop * kSample) / n;
  const unsigned rank = min(unsigned(kSample), unsigned(expected + 6.5f * sqrtf(expected) + 2.f));
  const unsigned n4 = unsigned(n) / 4;
  const unsigned run = unsigned(tid) / 4;
  auto sample = [&](unsigned r) {
    const unsigned start = (r * n4) / 512u;
    const unsigned end = ((r + 1) * n4) / 512u;
    const unsigned col = start + (end - start - 3u) / 2 + unsigned(tid % 4);
    return reinterpret_cast<const vfloat4*>(logits)[col];
  };
  const auto x = sample(run);
  const auto y = sample(run + 256);
  __shared__ __align__(16) unsigned counts[kBins];
  __shared__ unsigned totals[16];
#pragma unroll
  for (int i = 0; i < per; ++i) counts[i * 1024 + tid] = 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    atomicAdd(&counts[bin_for(x[i])], 1u);
    atomicAdd(&counts[bin_for(y[i])], 1u);
  }
  __syncthreads();
  unsigned local[per] = {};
  unsigned group = 0;
#pragma unroll
  for (int i = 0; i < per; ++i) {
    local[i] = counts[tid * per + i];
    group += local[i];
  }
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const unsigned sum = aiter::wave_inclusive_sum_dpp(group);
  if (lane == 63) totals[wave] = sum;
  __syncthreads();
  const unsigned subtotal = lane < wave ? totals[lane] : 0u;
  const unsigned carry = aiter::wave_inclusive_sum_dpp(subtotal);
  const unsigned before = sum - group + __shfl(carry, 15);
  if (before < rank && before + group >= rank) {
    unsigned offset = 0;
    unsigned prefix = before;
#pragma unroll
    for (int i = 0; i < per - 1; ++i) {
      prefix += local[i];
      offset += prefix < rank;
    }
    const unsigned threshold = bound(tid * per + offset);
    ws->threshold = threshold;
    ws->cutoff = key_to_fp32<false>(threshold);
  }
}
// Scan a 4096-element tile with four float4 loads per thread. Store the
// admitted records in LDS and make one global reservation per nonempty
// workgroup. The final selector sees an overflow flag if any reservation
// failed. In that case it ignores the candidate buffer and rescans the row.
__global__ __launch_bounds__(256) void compact4(const float* __restrict__ in,
                                               const int* ends, Workspace* ws) {
  constexpr int stride = 256 * 4;
  constexpr int tile = 4 * stride;
  const int n = min(kWidth, *ends);
  const int start = int(blockIdx.x) * tile;
  if (start >= n || n <= kTop) return;

  __shared__ uint64_t records[tile];
  __shared__ unsigned used;
  __shared__ unsigned base;
  if (threadIdx.x == 0) used = 0;
  const float cutoff = ws->cutoff;
  const int first = start + int(threadIdx.x) * 4;
  // kWidth is a whole number of tiles. Ignore invalid suffixes even if
  // previous launches left high logits there.
  vfloat4 data[4];
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    data[v] = *reinterpret_cast<const vfloat4*>(in + first + v * stride);
  }
  __syncthreads();
#pragma unroll
  for (int v = 0; v < 4; ++v) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int pos = first + stride * v + j;
      const float x = data[v][j];
      if (!(x < cutoff) && pos < n) {
        const unsigned slot = atomicAdd(&used, 1u);
        records[slot] = (uint64_t(__float_as_uint(x)) << 32) | uint32_t(pos);
      }
    }
  }
  __syncthreads();
  const unsigned total = used;
  if (total == 0) return;
  if (threadIdx.x == 0) {
    const unsigned off = atomicAdd(&ws->count, total);
    base = off;
    if (off + total > kCapacity) atomicExch(&ws->overflow, 1u);
  }
  __syncthreads();
  if (base + total <= kCapacity) {
    for (unsigned i = threadIdx.x; i < total; i += 256) {
      ws->records[base + i] = records[i];
    }
  }
}
}  // namespace

extern "C" size_t k31_mid16h8_workspace_size() { return sizeof(Workspace); }

extern "C" int k31_mid16h8(const float* in, const int* ends, int* out,
                            Workspace* ws, hipStream_t stream) {
  // build.py specializes RowExtents to start at zero on every invocation.
  const RowExtents<true> ext{nullptr, ends};
  pilot<<<1, 1024, 0, stream>>>(in, ends, ws);
  compact4<<<kWidth / 4096, 256, 0, stream>>>(in, ends, ws);
  constexpr size_t dyn = kCapacity * 8 + 2 * WIDE_WORDS * 4;
  phase_c_select_contig<true, false, false, false><<<1, 1024, dyn, stream>>>(
      in, kWidth, ext, ws->records, &ws->count, &ws->overflow, kCapacity, kTop,
      TopkOut<false>{out}, RADIX_PASSES, false, 2, &ws->threshold);
  return static_cast<int>(hipPeekAtLastError());
}

// In the TP8 K2 variant each rank publishes just its selected row. The
// simultaneous tag and payload use one relaxed atomic per aligned word.
// Signed 21-bit payloads encode -1 and every index up to 1,048,575.
namespace {
constexpr unsigned kLastTag = 2046;
static_assert(kWidth <= 1 << 20);

__global__ __launch_bounds__(1024, 1)
void publish_indices(const float* in, const int* ends, Workspace* ws,
                     unsigned* rows, unsigned* seq) {
  const int tid = threadIdx.x;
  __shared__ __align__(16) int indices[kTop];
  __shared__ unsigned current;
  if (tid == 0) {
    const unsigned old = *seq;
    const unsigned next = old == kLastTag ? 1u : old + 1u;
    current = next;
    *seq = next;
  }
  const RowExtents<true> ext{nullptr, ends};
  k31_select_lds<true, false, false, false>(
      in, kWidth, ext, ws->records, &ws->count, &ws->overflow, kCapacity, kTop,
      TopkOut<false>{indices}, RADIX_PASSES, false, 2, &ws->threshold);
  __syncthreads();
  const unsigned tag = current;
  unsigned* dst = rows + (tag & 1u) * kTop;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int col = tid + 1024 * i;
    const unsigned word = (tag << 21) | (unsigned(indices[col]) & 0x1fffffu);
    __scoped_atomic_store_n(dst + col, word, __ATOMIC_RELAXED,
                            __MEMORY_SCOPE_SYSTEM);
  }
}
}  // namespace

extern "C" int k31_mid16h8_publish(const float* in, const int* ends,
                                    unsigned* rows, unsigned* seq,
                                    Workspace* ws, hipStream_t stream) {
  pilot<<<1, 1024, 0, stream>>>(in, ends, ws);
  compact4<<<kWidth / 4096, 256, 0, stream>>>(in, ends, ws);
  constexpr size_t dyn = kCapacity * 8 + 2 * WIDE_WORDS * 4;
  publish_indices<<<1, 1024, dyn, stream>>>(in, ends, ws, rows, seq);
  return static_cast<int>(hipPeekAtLastError());
}
