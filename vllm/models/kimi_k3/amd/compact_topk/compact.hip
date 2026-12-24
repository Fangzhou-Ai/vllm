// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// build.py extracts the pilot and final selection from the installed AITER
// sources at build time. See AITER-LICENSE for their MIT license and notices.
#include "pilot.hpp"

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

extern "C" size_t k31_mid16_workspace_size() { return sizeof(Workspace); }

extern "C" int k31_mid16(const float* in, const int* ends, int* out,
                            Workspace* ws, hipStream_t stream) {
  // build.py specializes RowExtents to start at zero on every invocation.
  const RowExtents<true> ext{nullptr, ends};
  // Two coarse radix passes estimate the admission threshold. All four
  // passes are used in final selection, including the exact fallback.
  phase_a_threshold<true, kSample / 1024, false><<<1, 1024, 0, stream>>>(
      in, kWidth, ext, 0, kSample, 2, 0, &ws->threshold, &ws->cutoff,
      &ws->count, &ws->overflow, kTop, 0);
  compact4<<<kWidth / 4096, 256, 0, stream>>>(in, ends, ws);
  constexpr size_t dyn = kCapacity * 8 + 2 * WIDE_WORDS * 4;
  phase_c_select_contig<true, false, false, false><<<1, 1024, dyn, stream>>>(
      in, kWidth, ext, ws->records, &ws->count, &ws->overflow, kCapacity, kTop,
      TopkOut<false>{out}, RADIX_PASSES, false, 2, &ws->threshold);
  return static_cast<int>(hipPeekAtLastError());
}
