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

## Read the selected rows in K2

For TP8, DCP1 and a single request with seven speculative tokens, set
`K31_K2_PULL=1` alongside all three flags above. Rebuild the library to
include the publisher and restart all ranks together. Use D1a indexer
preparation, folded attention with 16 splits, ibatch 3 and K2's OPT_WAITS.
Each layer must produce its own top-k. At setup, check for
`TP8 K2 index pull prepared`. During graph capture check for
`TP8 folded K2 reads tagged top-k rows from peers`. The usual gather
remains available for eager execution, other shapes and unavailable
builds. Set `K31_K2_PULL=0` and restart to disable direct reads.

The publisher fuses the exact selector's last stage with a write to a
16 KiB region in each runner's uncached peer allocation. K2 reads the
indices directly, with no separate gather kernel. Each aligned 32-bit
atomic holds a signed 21-bit index and a generation cycling through
1–2,046. Two slots alternate. A rank must consume its peers' next
generation before overwriting a slot. Every peer must have finished
reading that slot before it could publish the next generation.

Keep the runner alive for every captured graph. Serialize all replays
using that runner and submit matching work in the same order on all
eight ranks. After publication a timeout traps instead of consuming
partial data. Restart all ranks on a failed collective.

Run the guard tests and the optional eight-GPU graph replay from the
repository root after rebuilding the library.

```sh
python -m pytest -q tests/models/kimi_k3/amd_specialized_decode/test_pull.py
python -m pytest -q tests/models/kimi_k3/amd_specialized_decode/test_dsa_numerics.py -k tp8_pull_replay
```

### Optional two-kernel K2 publisher

Set `K31_PAIR4=1` on all ranks alongside `K31_K2_PULL=1` and its
prerequisites. Rebuild the library and restart the workers. Check for
`TP8 K2 index pull prepared for seven draft tokens with pair4`. If any
rank lacks the new symbol or flag, all ranks keep the original K2
publisher. Eager selection and the standalone selector are unchanged.

The first kernel loads 4,096 scores per workgroup. The first eight
active workgroups independently derive two bounds from the same H8
sample. Other workgroups poll a single aligned 64-bit word for both
bounds. After 128 unsuccessful polls they compute the same bounds
locally. No workgroup depends on another being scheduled. The lower
bound controls admission. The upper bound, from sample rank
max(1, floor(E / 2)), sets the final histogram resolution.

The publisher counts candidates in 4,096 bins and compares full 32-bit
keys at the boundary, breaking ties by original index. It uses the
original exact selector for short rows, counts outside 2,048–8,192,
extreme negative keys, a boundary group larger than 128 or a boundary
in the saturated high bins. The exact selector can rescan the valid
prefix. The top-k remains unordered. The fallback may choose other
indices at tied scores. A different order can change FP8 reduction
rounding, so compare acceptance and speed on the intended workload.

Each runner owns one initially zeroed 98,560-byte workspace. The last
kernel resets its counters and pilot slots even on fallback. Serialize
replays using this runner. The cross-rank generation protocol and fatal
K2 peer timeout remain unchanged. A HIP launch error is fatal.

Run the optional graph tests on an idle MI355X and an idle TP8 node
respectively after building the library.

```sh
python -m pytest -q tests/models/kimi_k3/test_amd_compact_topk.py -k pair4
K31_PAIR4=1 python -m pytest -q tests/models/kimi_k3/amd_specialized_decode/test_dsa_numerics.py -k tp8_pull_replay
```

### Optional single-launch Pair4

With the K2 pull prerequisites and `K31_PAIR4=1`, set
`K31_PAIR4_FUSED=1` on all ranks and rebuild the library before restarting
the workers. Look for `with pair4-fused` in the K2 pull setup message.
If any rank lacks the switch, symbol or required workspace ABI, the group
keeps the two-launch Pair4 path. Set both Pair4 switches when running
the TP8 replay test above.

The pilot samples eight scores in each of the same 512 regions.
For E = 2,048 × 4,096 / length, admission uses sample rank
floor(E + 4.75 × sqrt(E) + 2). All valid scores are still scanned.
Each active workgroup reserves once, including empty tiles. The last
reservation elects a publisher. Each 64-bit candidate word contains its
own ready bit, score and index. After bounded polling the publisher
can restore up to 12,288 complete records to private scratch for exact
selection, including oversized pivot bins. An incomplete list, an
undershoot or an overflow triggers an independent full-row scan. No
workgroup needs another workgroup to run for it to finish.

The runner owns one zeroed 295,168-byte workspace. Two candidate banks
alternate with the existing 1–2,046 generation, including at wrap. Every
launch clears the opposite bank. Keep the workspace and generation
together across all layers, warmup and serialized replays. Never reset
one independently or use the same runner concurrently. K2 consumes the
same tagged output. As with Pair4, verify tail latency and acceptance
on the intended workload.

### Optional inline Pair4 at a joined K2 entry

On gfx950, build once with `python build.py --inline` in this directory before
starting the workers. This also builds the normal shared library. Keep the
generated local bitcode alongside it. The filename depends on the sources
and the JIT cache key includes the bitcode digest.

Add `K31_INLINE_PAIR4=1` to the single-launch Pair4 settings with `K31_JOIN=1`
and `K31_DSA_PRE_SCORE=1`. Check `K31_INLINE_PAIR4 compiled DSA layers` for
the admitted edges. Each TP rank needs the same build and settings. An absent
artifact or a failed build on one rank leaves that edge on ordinary publication.
Only the fresh D1a score row can be deferred and only during graph capture.

The 128 attention workgroups and any additional producers needed for long
rows snapshot the previous generation before voting. Each producer builds
the same pilot locally. Each ready word contains the original FP32 score,
its 20-bit position and a 12-bit bin. The quick path handles up to 8,192
candidates. The exact selector can reuse up to 12,288 complete records.
Its keys and histograms occupy 83,968 bytes of LDS. It reads the winning
positions from the original records in global scratch. Incomplete lists
and counts outside 2,048–12,288 still require a full scan for long rows.
The workspace, alternating banks, 1–2,046 tags and serialization rules
are shared with the single-launch path.

With those settings, the TP8 test
`test_numerics.py::test_kda_run_tp8_fast_options_are_bit_exact` also exercises
the inline selector across wrap. It checks the selected scores and reuses
the published rows for a bitwise comparison with ordinary joined K2.
