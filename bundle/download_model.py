"""Fetch the pinned Qwen3 files and validate size and SHA-256 before installing them."""

import argparse
import json
from pathlib import Path
import subprocess

from run_trial import MANIFEST, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mirror", default="https://huggingface.co", choices=["https://huggingface.co", "https://hf-mirror.com"])
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    root = f"{args.mirror}/{manifest['model']}/resolve/{manifest['revision']}"
    args.directory.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        destination = args.directory / entry["path"]
        if destination.is_file() and destination.stat().st_size == entry["bytes"] and digest(destination) == entry["sha256"]:
            continue
        pending = destination.with_name(destination.name + ".part")
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                        "--connect-timeout", "15", "--max-time", "900", "--output", str(pending),
                        f"{root}/{entry['path']}"], check=True)
        if pending.stat().st_size != entry["bytes"] or digest(pending) != entry["sha256"]:
            raise ValueError(f"Download differs from pin: {entry['path']}")
        pending.replace(destination)


if __name__ == "__main__":
    main()
