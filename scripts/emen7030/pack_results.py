"""Pack every small EMEN 7030 result file into one zip for the report.

    python3 scripts/emen7030/pack_results.py

Writes ~/emen7030_results_<date>.zip with: logs/emen7030/results (JSON, CSV,
logs), generated configs, and per run its metrics.jsonl, config/identity/
baseline/status/hardware/data-policy JSON plus a SHA-256 list of every
checkpoint. Model weights, replay archives and reference motions are left out.
Standard library only.
"""

from __future__ import annotations

import hashlib
import time
import zipfile
from pathlib import Path

ROOT = Path("logs/emen7030")
RUN_FILES = {
    "metrics.jsonl", "config.json", "identity.json", "baseline.json", "status.json",
    "hardware.json", "data_policy.json", "stop_reason.json", "DONE",
}
SKIP_DIRS = {"online", "references", "pole-references", "replay", "scratch"}
SKIP_SUFFIXES = {".pt", ".pth", ".npz", ".npy", ".xml", ".zip"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def wanted(path: Path) -> bool:
    if any(part in SKIP_DIRS for part in path.parts):
        return False
    if path.suffix in SKIP_SUFFIXES:
        return False
    rel = path.relative_to(ROOT)
    if rel.parts[0].startswith("results") or rel.parts[0] in {"configs", "kick-configs"}:
        return True
    return path.name in RUN_FILES or path.name.endswith(".log")


def main() -> int:
    if not ROOT.is_dir():
        print("Run from the repository root; logs/emen7030 not found.")
        return 1
    output = Path.home() / f"emen7030_results_{time.strftime('%Y%m%d-%H%M')}.zip"
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and wanted(p))
    checkpoints = sorted(p for p in ROOT.rglob("*.pt") if not any(s in p.parts for s in SKIP_DIRS))
    hashes = "".join(
        f"{sha256(p)}  {p.stat().st_size}  {p}\n" for p in checkpoints if not p.is_symlink()
    )
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path)
        archive.writestr("checkpoints.sha256.txt", hashes)
    size = output.stat().st_size / 1e6
    print(f"{len(files)} files + {len(checkpoints)} checkpoint hashes -> {output} ({size:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
