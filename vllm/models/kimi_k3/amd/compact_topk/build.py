# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Manually build the optional gfx950 selector against amd-aiter 0.1.29.post1."""

import hashlib
import importlib.util
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _source_dir() -> Path:
    spec = importlib.util.find_spec("aiter")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install amd-aiter 0.1.29.post1 with its kernel sources")
    src = Path(spec.origin).parents[1] / "aiter_meta" / "csrc"
    for line in (ROOT / "aiter.sha256").read_text().splitlines():
        digest, name = line.split()
        path = src / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise RuntimeError(f"Expected amd-aiter 0.1.29.post1 source at {path}")
    return src


def _generate(src: Path, tmp: Path) -> None:
    # Preserve AITER's license notices and use its original exact phase C,
    # including the full-row fallback on candidate overflow or undershoot.
    # AITER's LDS scan writers and readers alias across threads (ROCm/aiter
    # issue 10087). Strip the restrict qualifier on those pointers only.
    sampled = tmp / "topk_sampled"
    sampled.mkdir()
    for path in (src / "include/topk_sampled").glob("*.hpp"):
        header = path.read_text().replace("__restrict__ s_scan", "s_scan")
        if path.name == "topk_common.hip.hpp":
            # The TP8 shard owns one full causal row, always starting at 0.
            old = "const int s = starts[row];"
            if header.count(old) != 1:
                raise RuntimeError("Unsupported AITER RowExtents implementation")
            header = header.replace(old, "const int s = 0;")
        (sampled / path.name).write_text(header)

    # Stop before AITER's generic C++ binding and launch only the specializations
    # used by compact.hip. The threshold controls admission, never final rank.
    text = (src / "kernels/topk_per_row_sampled_kernels.cu").read_text()
    kernels, marker, _ = text.partition("struct Bufs")
    old = (
        "const int rank_row = RAGGED && len != pitch ? "
        "max(1, (int)((double)rank * pitch / len)) : rank;"
    )
    if not marker or kernels.count(old) != 1:
        raise RuntimeError("Unsupported AITER sampled selector")
    # Estimate the number of top-k hits in a sample of S elements. Extra
    # headroom reduces full-row rescans when the sample overestimates the tail.
    new = """const float expected = (float)(K * S) / len;
    const int rank_row = min(S, int(expected + 6.5f * sqrtf(expected) + 2.0f));"""
    kernels = kernels.replace("__restrict__ s_scan", "s_scan").replace(old, new)
    # Sampling a long run at column zero can overweight attention sinks.
    # Pick the middle 16 scores of each of 512 equal-width regions instead.
    # AITER already bypasses sampling for len < S, so each region has room
    # for at least four float4 vectors. Ignore any trailing partial vector.
    old_load = (
        "        const int chunk = u / v4_per_chunk;\n"
        "        const int off4  = u % v4_per_chunk;\n"
        "        return *(reinterpret_cast<const vfloat4*>(ri + "
        "(size_t)chunk * chunk_stride) + off4);"
    )
    if kernels.count(old_load) != 1:
        raise RuntimeError("Unsupported AITER pilot load")
    new_load = """        constexpr unsigned runs = KPT * 1024 / 16;
        constexpr unsigned width = 16 / 4;
        const unsigned run = unsigned(u) / width;
        const unsigned n4 = unsigned(len) / 4;
        const unsigned begin = (run * n4) / runs;
        const unsigned end = ((run + 1) * n4) / runs;
        const unsigned phase = (end - begin - width + 1) / 2;
        const unsigned idx = begin + phase + unsigned(u) % width;
        return reinterpret_cast<const vfloat4*>(ri)[idx];"""
    (tmp / "pilot.hpp").write_text(kernels.replace(old_load, new_load))


def main() -> None:
    src = _source_dir()
    output = ROOT / "_gfx950.so"
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        tmp = Path(directory)
        _generate(src, tmp)
        lib = tmp / output.name
        subprocess.run(
            [
                "hipcc",
                "--offload-arch=gfx950",
                "-std=c++20",
                "-O3",
                "-fPIC",
                "-shared",
                f"-I{tmp}",
                f"-I{src / 'include'}",
                str(ROOT / "compact.hip"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        lib.replace(output)
    print(f"Built {output}")


if __name__ == "__main__":
    main()
