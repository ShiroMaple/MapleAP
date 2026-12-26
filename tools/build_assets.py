"""Package data separately. No executable code, user preferences or private patrol records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from src.core.asset_pack import digest, source_index, verify_pack


def build_assets(output: Path, *, project=Path(__file__).resolve().parents[1]):
    target = output.expanduser().resolve()
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"Select a new directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    index, objects = source_index(project)
    with tempfile.TemporaryDirectory(prefix=".assets-", dir=target.parent) as tmp:
        root = Path(tmp) / "assets"
        store = root / "library/objects"
        store.mkdir(parents=True)
        for key, path in objects.items():
            shutil.copyfile(path, store / f"{key}.png")
        (root / "library/index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
        for directory in ("models", "templates/profiles/classic_cn", "templates/profiles/mscw_classic"):
            for src in sorted((project / "assets" / directory).rglob("*")):
                rel = src.relative_to(project / "assets")
                if (not src.is_file() or src.suffix not in (".png", ".onnx", ".json")
                        or ("monsters" in rel.parts and src.name != "appearance.json")
                        or "maps" in rel.parts or "drops" in rel.parts):
                    continue
                if src.is_symlink():
                    raise ValueError(f"Not a regular data file: {src}")
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        hashes = {p.relative_to(root).as_posix(): digest(p.read_bytes())
                  for p in sorted(root.rglob("*")) if p.is_file()}
        manifest = {"version": 1, "id": digest(json.dumps(hashes, sort_keys=True).encode())[:16], "files": hashes}
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf8")
        verify_pack(root)
        if target.exists():
            target.rmdir()  # empty staging directory only
        root.rename(target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New or empty assets directory")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--zip", type=Path, help="Also create a new portable archive")
    args = parser.parse_args()
    info = verify_pack(args.output) if args.verify_only else build_assets(args.output)
    if args.zip:
        with zipfile.ZipFile(args.zip, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for key in ["manifest.json", *info["files"]]:
                archive.write(args.output / key, f"assets/{key}")
    print(f"Game assets {info['id']} · {len(info['files'])} files · {args.output}")


if __name__ == "__main__":
    main()
