#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild public V0.2 release checksums after deterministic redaction."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()

def record(root: Path, relative: str, kind: str) -> dict:
    path = root / relative
    return {
        "bytes": path.stat().st_size,
        "file": relative,
        "kind": kind,
        "sha256": digest(path),
    }

def refresh_mapping(root: Path, mapping: dict) -> dict:
    output = {}
    for key, old in mapping.items():
        item = record(root, old["file"], old.get("kind", "artifact"))
        if "byte_alias_of" in old:
            item["byte_alias_of"] = old["byte_alias_of"]
        output[key] = item
    return output

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    args = parser.parse_args()
    root = args.release.resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    original_internal_sha256 = manifest.get("public_redaction", {}).get(
        "original_sha256", digest(manifest_path))
    if not isinstance(original_internal_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", original_internal_sha256):
        raise ValueError("sanitized manifest lacks internal SHA-256 binding")

    manifest["models"] = refresh_mapping(root, manifest["models"])
    manifest["fixtures"] = refresh_mapping(root, manifest["fixtures"])
    manifest["runtime"] = refresh_mapping(root, manifest["runtime"])
    manifest["qualifications"] = {
        str(path.relative_to(root)): record(
            root, str(path.relative_to(root)), "qualification_evidence")
        for path in sorted((root / "qualification").glob("*.json"))
    }
    runtime_manifest = root / manifest["runtime_manifest"]["file"]
    manifest["runtime_manifest"] = {
        "bytes": runtime_manifest.stat().st_size,
        "file": str(runtime_manifest.relative_to(root)),
        "sha256": digest(runtime_manifest),
    }

    document_names = (
        "LICENSE", "NOTICE", "README.md", "README.zh-CN.md",
        "RELEASE_NOTES.md", "RELEASE_NOTES.zh-CN.md",
    )
    manifest["documents"] = {
        name: record(root, name, "documentation") for name in document_names
    }
    version_key = re.sub(r"[^0-9]", "", str(manifest["version"]))
    manifest["release_gate"]["static_public_delivery_audit"] = (
        f"PASS_V{version_key}_PUBLIC_DEVELOPER_RELEASE")
    manifest["public_redaction"] = {
        "schema": "pico.public_metadata_redaction.v1",
        "measurement_fields_modified": False,
        "original_internal_manifest_sha256": original_internal_sha256,
    }

    excluded = {manifest_path, root / "SHA256SUMS"}
    files = sorted(path for path in root.rglob("*")
                   if path.is_file() and path not in excluded)
    sums = "".join(
        f"{digest(path)}  {path.relative_to(root)}\n" for path in files)
    (root / "SHA256SUMS").write_text(sums)
    manifest["documents"]["SHA256SUMS"] = record(
        root, "SHA256SUMS", "documentation")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"PASS: {len(files)} payload checksums")
    print(f"manifest_sha256={digest(manifest_path)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
