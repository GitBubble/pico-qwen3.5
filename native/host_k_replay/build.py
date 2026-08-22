#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the exact Qwen3.5 native host K-cache replay shared library."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
from typing import Sequence


SOURCE = Path(__file__).with_name("qwen35_host_k_replay.c")


def build(source: Path, output: Path, compiler: str,
          *, darwin: bool) -> list[str]:
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        compiler, "-O3", "-std=c11", "-fPIC", "-fno-fast-math",
        "-fno-associative-math", "-ffp-contract=off",
        "-fvisibility=hidden", "-Wall", "-Wextra", "-Werror",
    ]
    command += ["-dynamiclib"] if darwin else ["-shared"]
    command += [str(source), "-o", str(output), "-lm"]
    subprocess.run(command, check=True)
    return command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cc", default="cc")
    parser.add_argument("--darwin", action="store_true",
                        help="emit a Mach-O dynamic library instead of ELF")
    args = parser.parse_args(argv)
    command = build(args.source, args.output, args.cc, darwin=args.darwin)
    print("PASS: " + " ".join(command))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
