# Optional Kimi K3.1 compact top-k on MI355X

This experiment specializes a sharded DSA indexer for TP8, DCP1 and one
eight-token decode. It is off by default. Use a writable source checkout
that is on the workers' Python path. Build manually from the repository root
with ROCm hipcc and the kernel sources included in amd-aiter 0.1.29.post1.

```sh
python vllm/models/kimi_k3/amd/compact_topk/build.py
python -m pytest -q tests/models/kimi_k3/test_amd_compact_topk.py
```

The builder checks the installed source hashes before compilation. An
unsupported source version fails the build. The local binary `_gfx950.so`
is ignored by Git. Rebuild when changing ROCm or AITER. Restart workers
after replacing the binary or changing the flags.

Set the following variables in the serving environment.

```sh
export K31_INDEX_TP8=1
export K31_INDEX_DIRECT=1
export K31_COMPACT_TOPK=1
```

Use the specialized decode path with the sampled top-k lever enabled,
MXFP4 indexer inputs and a maximum model length of 1,048,576. Look for
`TP8 mid16h8 top-k active at pitch` in the server log. Direct IPC gather
is optional. Set `K31_COMPACT_TOPK=0` to compare with the original selector.

Dispatch requires one contiguous FP32 score row with either 1,048,576 or
1,049,600 columns, one int32 end and 2,048 int32 output indices. All phases
limit the causal window to the first 1,048,576 columns. Valid logits should
be finite. If the binary is missing or a shape is unsupported, vLLM keeps
its usual selection path. Serialize replays sharing a capture stream.

The mid16 pilot samples 16 adjacent scores near the center of each of 512
equal regions in the valid prefix. This avoids always including the first
64 positions, which can dominate attention. For E = 2,048 × 8,192 / length,
the pilot uses rank min(8,192, floor(E + 6.5 × sqrt(E) + 2)).

The mid16h8 kernel builds one 8,192-bin histogram of these samples.
It keeps the top seven fraction bits and 32 exponent values for each
sign. Biased exponents outside 112–143 map to the corresponding edge
bins. Each bin provides a conservative lower bound for filtering.
A wide bin can admit extra candidates and trigger a full rescan.
Each workgroup scans 4,096 scores and reserves space for its candidates.

The final selector uses all 32 bits. It rescans the full valid row for
fewer than 2,048 or more than 12,288 candidates. The existing short-row
path handles lengths below 8,192 without sampling. Scratch storage is
98,560 bytes per device and stream. Output order can vary, as can
membership at tied scores. Validate acceptance and interactivity on the
intended workload.

The build extracts AITER's exact final selector from the installed sources into
a temporary directory. The original notices are retained. See
[AITER-LICENSE](AITER-LICENSE) for the MIT license and copyright notice.
Include this notice with any distribution of the compiled library.
