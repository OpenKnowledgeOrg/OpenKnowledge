"""Check a staged, immutable Hub duplicate export before opening any detector views."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Mapping
from datetime import date, datetime
from glob import has_magic
from pathlib import Path
from typing import Any, cast

import duckdb

# Hub duplicates.models.DATASETS. A small key range can yield fewer parts.
PARTS: dict[str, int] = {"papers": 64, "xwalk": 8, "abstracts": 8, "openalex_works": 16}


def verify_file(root: Path, name: str, expected_size: int, crc32c: str) -> None:
    try:
        import google_crc32c
    except ImportError as exc:
        raise ValueError("Offline staging verification requires google-crc32c") from exc

    checksum: Any = google_crc32c.Checksum()
    size = 0
    with (root / name).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            checksum.update(chunk)
            size += len(chunk)
    if size != expected_size:
        raise ValueError(f"Size changed during verification of {name}")
    if base64.b64encode(bytes(checksum.digest())).decode("ascii") != crc32c:
        raise ValueError(f"CRC32C mismatch for {name}")


def read_manifest(
    root: Path, build_id: int | None, pinned_sha256: str | None
) -> tuple[dict[str, Any], str]:
    """Validate the Hub manifest before using its part names for local I/O."""
    root = root.absolute()
    manifest = root / "manifest.json"
    if has_magic(str(root)) or manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Expected a local export directory with manifest.json")
    try:
        raw = manifest.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if pinned_sha256 is not None:
            if not re.fullmatch(r"[0-9a-fA-F]{64}", pinned_sha256):
                raise ValueError("Expected a 64-digit hexadecimal manifest SHA-256")
            if digest != pinned_sha256.lower():
                raise ValueError("Manifest SHA-256 does not match the staging pin")
        loaded: Any = json.loads(raw)
        if not isinstance(loaded, dict):
            raise TypeError("manifest must be a JSON object")
        data: dict[str, Any] = cast(dict[str, Any], loaded)
        export_id = data["export_id"]
        if not isinstance(export_id, str) or not re.fullmatch(r"[0-9]{8}", export_id):
            raise ValueError("Expected a YYYYMMDD export_id")
        datetime.strptime(export_id, "%Y%m%d")
        if build_id is not None and int(export_id) != build_id:
            raise ValueError("Build ID does not match export_id")

        releases = data["releases"]
        expected = {
            name: date.fromisoformat(releases[name]).isoformat()
            for name in ("papers", "openalex_works")
        }
        for table in ("paper_xwalk", "paper_abstract_best"):
            expected[table] = expected["papers"]
            expected[f"{table}@openalex_works"] = expected["openalex_works"]
        if data["behind_papers"] != [] or releases != expected:
            raise ValueError("Missing, stale or inconsistent input releases")

        rows, files = data["rows"], data["files"]
        if rows.keys() != PARTS.keys() or files.keys() != PARTS.keys():
            raise ValueError("Unexpected export datasets")
        for dataset, limit in PARTS.items():
            if not 1 <= len(files[dataset]) <= limit:
                raise ValueError(f"Invalid part count for {dataset}")
            total = 0
            previous_stop: int | None = None
            for i, part in enumerate(files[dataset]):
                name = f"{dataset}/part-{i:05d}.parquet"
                if part["name"] != name:
                    raise ValueError(f"Expected export part {name}")
                if (
                    not isinstance(part["crc32c"], str)
                    or not re.fullmatch(r"[A-Za-z0-9+/]{6}==", part["crc32c"])
                    or type(part["generation"]) is not int
                    or part["generation"] <= 0
                ):
                    raise ValueError(f"Missing object identity for {name}")
                start, stop = part["key_start"], part["key_stop"]
                if (
                    type(start) is not int
                    or type(stop) is not int
                    or not 0 <= start < stop
                    or (i and start != previous_stop)
                ):
                    raise ValueError(f"Non-contiguous export bounds for {name}")
                previous_stop = stop
                if type(part["size"]) is not int or part["size"] <= 0:
                    raise ValueError(f"Invalid size for {name}")
                total += part["rows"]
            if total <= 0 or total != rows[dataset]:
                raise ValueError(f"Invalid total rows for {dataset}")
        return data, digest
    except (AttributeError, KeyError, TypeError, OSError) as exc:
        raise ValueError("Incomplete or unreadable duplicate export") from exc


def staged_generations(root: Path, data: Mapping[str, Any], digest: str) -> bool:
    """Whether a staging receipt recorded matching generations for these exact parts."""
    receipt = root / "receipt.json"
    if not receipt.exists() and not receipt.is_symlink():
        return False
    prefix = f"duplicates/input/{data['export_id']}/"
    expected = {p["name"]: p for parts in data["files"].values() for p in parts}
    try:
        record: dict[str, Any] = (
            cast(dict[str, Any], json.loads(receipt.read_bytes()))
            if not receipt.is_symlink()
            else {}
        )
        seen: dict[str, dict[str, Any]] = {
            str(o["name"]).removeprefix(prefix): o for o in record["objects"]
        }
        consistent = bool(
            record["generations_verified"] is True
            and record["manifest_sha256"] == digest
            and seen.keys() == expected.keys() | {"manifest.json"}
            and all(
                (seen[n]["generation"], seen[n]["size"], seen[n]["crc32c"])
                == (str(p["generation"]), str(p["size"]), p["crc32c"])
                for n, p in expected.items()
            )
        )
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        consistent = False
    if not consistent:
        raise ValueError("Staging receipt disagrees with the pinned manifest")
    return True


def _select_manifest_parts(
    files: Mapping[str, list[dict[str, Any]]],
    max_papers_parts: int | None,
) -> dict[str, list[dict[str, Any]]]:
    if max_papers_parts is None:
        return {dataset: list(files[dataset]) for dataset in PARTS}
    if max_papers_parts < 1:
        raise ValueError("max_papers_parts must be at least 1")
    papers = list(files["papers"][:max_papers_parts])
    key_start = int(papers[0]["key_start"])
    key_stop = int(papers[-1]["key_stop"])
    return {
        "papers": papers,
        "xwalk": [
            part
            for part in files["xwalk"]
            if int(part["key_start"]) < key_stop and int(part["key_stop"]) > key_start
        ],
        "abstracts": [
            part
            for part in files["abstracts"]
            if int(part["key_start"]) < key_stop and int(part["key_stop"]) > key_start
        ],
        "openalex_works": list(files["openalex_works"]),
    }


def verify_export(
    con: duckdb.DuckDBPyConnection,
    root: Path,
    build_id: int | None = None,
    *,
    pinned_sha256: str | None = None,
    max_papers_parts: int | None = None,
) -> dict[str, Any]:
    """Verify the manifest, listed Parquet footers, and optional CRC32C checksums.

    When ``max_papers_parts`` is set (subset test mode), verifies the first ``N`` paper parts,
    overlapping ``xwalk``/``abstracts`` parts, and ``openalex_works`` parts, while rejecting any
    Parquet files not listed in the manifest.
    """
    root = root.absolute()
    data, digest = read_manifest(root, build_id, pinned_sha256)
    files: dict[str, list[dict[str, Any]]] = data["files"]
    selected = _select_manifest_parts(files, max_papers_parts)
    all_manifest_paths = {str(root / part["name"]) for dataset in PARTS for part in files[dataset]}
    try:
        parts: dict[str, tuple[int, int]] = {}
        selected_paths: dict[str, list[str]] = {}
        for dataset in PARTS:
            ds_dir = root / dataset
            if ds_dir.is_symlink():
                raise ValueError(f"Invalid export directory for {dataset}")
            selected_paths[dataset] = []
            for part in selected[dataset]:
                path = root / part["name"]
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Expected export part {part['name']}")
                parts[str(path)] = (int(part["rows"]), int(part["size"]))
                selected_paths[dataset].append(str(path))
        on_disk = {str(path) for path in root.rglob("*.parquet")}
        if max_papers_parts is None:
            if on_disk != parts.keys():
                raise ValueError("Unexpected Parquet files in export")
        else:
            if not on_disk <= all_manifest_paths:
                raise ValueError("Unexpected Parquet files in export")
        if parts:
            metadata = con.execute(
                "SELECT file_name, num_rows, file_size_bytes FROM parquet_file_metadata(?)",
                [list(parts)],
            )
            found = {str(name): (int(n), int(size)) for name, n, size in metadata.fetchall()}
            if found != parts:
                raise ValueError("Parquet row count or file size disagrees with manifest")
        if pinned_sha256 is not None:
            for dataset in PARTS:
                for part in selected[dataset]:
                    verify_file(root, str(part["name"]), int(part["size"]), str(part["crc32c"]))
    except (AttributeError, KeyError, TypeError, OSError, duckdb.Error) as exc:
        raise ValueError("Incomplete or unreadable duplicate export") from exc

    selected_rows = {
        dataset: sum(int(part["rows"]) for part in selected[dataset]) for dataset in PARTS
    }
    result: dict[str, Any] = {
        "export_id": data["export_id"],
        "manifest_sha256": digest,
        "releases": data["releases"],
        "rows": data["rows"],
        "selected_rows": selected_rows,
        "selected_files": selected_paths,
        "papers_parts_total": len(files["papers"]),
        "papers_parts_used": len(selected["papers"]),
        "subset_mode": max_papers_parts is not None,
    }
    if pinned_sha256 is not None:
        result.update(
            crc32c_verified_parts=len(parts),
            generations_verified=(
                False if max_papers_parts is not None else staged_generations(root, data, digest)
            ),
        )
    return result
