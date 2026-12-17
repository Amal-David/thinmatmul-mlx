"""Compile the same bodies offline with standalone Metal entry points."""

import subprocess
import tempfile
from pathlib import Path


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for kernel in ("pair", "direct"):
            body = Path(__file__).with_name(kernel + ".metal").read_text()
            for dtype in ("half", "float"):
                src = Path(tmp) / f"{kernel}_{dtype}.metal"
                src.write_text(f"""#include <metal_stdlib>
using namespace metal;
constant uint K = 4096;
kernel void check(device const {dtype} *lhs [[buffer(0)]],
 device const {dtype} *rhs [[buffer(1)]], device float *dst [[buffer(2)]],
 uint3 thread_position_in_grid [[thread_position_in_grid]],
 uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
 uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
{body}
}}
""")
                subprocess.run(
                    [
                        "xcrun",
                        "metal",
                        "-fmodules-cache-path=" + tmp,
                        "-c",
                        str(src),
                        "-o",
                        str(src.with_suffix(".air")),
                    ],
                    check=True,
                )
                print("compiled", src.name)


if __name__ == "__main__":
    main()
