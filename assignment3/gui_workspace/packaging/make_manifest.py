"""为交付目录生成 SHA256SUMS.txt（流式读取，不包含清单自身）。"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    manifest = root / "SHA256SUMS.txt"
    rows: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if path == manifest:
                continue
            rel = path.relative_to(root).as_posix()
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                    digest.update(chunk)
            rows.append(f"{digest.hexdigest()}  {rel}")
            if len(rows) % 500 == 0:
                print(f"hashed {len(rows)} files...", flush=True)
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {manifest} ({len(rows)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
