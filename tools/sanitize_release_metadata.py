#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Redact local paths and private board addresses from public JSON evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

PATTERNS = (
    (re.compile(r"/Users/[^/\s]+/project/svp_nnn_enablement(?:_integration)?"),
     "<source-workspace>"),
    (re.compile(r"/root/qwen35[-A-Za-z0-9_./]*"), "<board-workdir>"),
    (re.compile(r"/root/[A-Za-z0-9_.@+,:=/~-]+"), "<board-path>"),
    (re.compile(r"root@192\.168\.\d+\.\d+"), "<board-host>"),
    (re.compile(r"192\.168\.\d+\.\d+"), "<board-ip>"),
    (re.compile(r"fe80::[0-9a-fA-F:]+%[A-Za-z0-9_.-]+"), "<board-ipv6>"),
)

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def redact(value):
    if isinstance(value, str):
        count = 0
        for pattern, replacement in PATTERNS:
            value, changed = pattern.subn(replacement, value)
            count += changed
        return value, count
    if isinstance(value, list):
        output, count = [], 0
        for item in value:
            item, changed = redact(item)
            output.append(item)
            count += changed
        return output, count
    if isinstance(value, dict):
        output, count = {}, 0
        for key, item in value.items():
            item, changed = redact(item)
            output[key] = item
            count += changed
        return output, count
    return value, 0

def sanitize(path: Path) -> int:
    original = path.read_bytes()
    value = json.loads(original)
    value, count = redact(value)
    if not count:
        return 0
    if not isinstance(value, dict):
        raise ValueError(f"top-level JSON must be an object: {path}")
    value["public_redaction"] = {
        "schema": "pico.public_metadata_redaction.v1",
        "original_sha256": sha256(original),
        "replacement_count": count,
        "scope": [
            "local filesystem roots",
            "private board addresses",
            "ephemeral board work directories",
        ],
        "measurement_fields_modified": False,
    }
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    return count

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    total = 0
    for path in sorted(args.directory.rglob("*.json")):
        count = sanitize(path)
        if count:
            print(f"redacted {count:4d} occurrence(s): {path}")
            total += count
    print(f"PASS: redacted {total} occurrence(s)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
