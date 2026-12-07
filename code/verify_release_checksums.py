"""Generate or verify a SHA-256 inventory for the working bundle or ESM."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "SHA256SUMS.txt"
LEGACY_BUNDLE = "MTAP_TSV2026-123_BO_LAM_VIEC.zip"
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv"}


def inventory(root):
    paths = {}
    for file in root.rglob("*"):
        relative = file.relative_to(root)
        if (
            relative.as_posix() in {MANIFEST, LEGACY_BUNDLE} or file.suffix == ".pyc"
            or EXCLUDED_DIRS.intersection(relative.parts)
        ):
            continue
        if file.is_symlink():
            raise ValueError(f"Symbolic link in release inventory: {relative}")
        if file.is_file():
            with file.open("rb") as stream:
                paths[relative.as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return paths


def read_manifest(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        relative = PurePosixPath(name)
        if (
            relative.is_absolute() or ".." in relative.parts or "\\" in name
            or relative.as_posix() != name or name in entries
            or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError(f"Invalid checksum entry: {line}")
        entries[name] = digest
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    current = inventory(args.root)
    manifest = args.root / MANIFEST
    if args.write:
        manifest.write_text("".join(
            f"{digest}  {name}\n" for name, digest in sorted(current.items())
        ), encoding="utf-8", newline="\n")
    expected = read_manifest(manifest)
    missing = sorted(expected.keys() - current.keys())
    extra = sorted(current.keys() - expected.keys())
    changed = sorted(name for name in expected.keys() & current.keys() if expected[name] != current[name])
    for status, paths in (("Missing", missing), ("Unlisted", extra), ("Hash mismatch", changed)):
        for path in paths:
            print(f"{status}: {path}")
    print(f"{len(expected)} listed; {len(missing)} missing; {len(extra)} unlisted; {len(changed)} hash mismatches")
    return int(bool(missing or extra or changed))


if __name__ == "__main__":
    raise SystemExit(main())
