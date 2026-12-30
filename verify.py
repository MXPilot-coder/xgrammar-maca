"""Verify the published files locally with Python 3.10+. No package imports or network."""
from hashlib import sha256
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def check(name, digest):
    path = ROOT / name
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or not path.is_file():
        raise SystemExit(f"Missing or unsafe file: {name}")
    content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise SystemExit(f"Checksum mismatch: {name}")
    return content


def main():
    record = json.loads((ROOT / "release.json").read_bytes())
    for path, digest in record["sha256"].items():
        check(path, digest)
    original = json.loads((ROOT / "bundle/mxpilot-manifest.json").read_bytes())
    if original["manifest_sha256"] != record["original_manifest"] or original["source"]["commit"] != record["upstream_commit"]:
        raise SystemExit("Source or manifest mismatch")
    for item in original["files"]:
        check("bundle/" + item["path"], item["sha256"])
    if record["adapted"]:
        suite = json.loads((ROOT / "bundle/test-suite.json").read_bytes())
        for path, digest in suite["after"]["candidate"].items():
            check("adapted/" + path, digest)
    print(f'OK  {record["project"]}  {len(record["sha256"])} files verified offline')
    print("No GPU workload was executed.")


if __name__ == "__main__":
    main()
