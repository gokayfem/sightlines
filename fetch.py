"""Fetch the two Open Model Zoo IRs, RetinaFace weights and optional source movie."""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

ap = argparse.ArgumentParser()
ap.add_argument("--models-only", action="store_true")
args = ap.parse_args()
assets = json.loads(Path("assets.json").read_text())
for key, item in assets.items():
    if args.models_only and not key.startswith("models/"):
        continue
    path = Path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise SystemExit(f"Unexpected local file {path}. Move it aside and retry.")
        print("Verified", path, flush=True)
        continue
    print("Downloading", path, flush=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        f = Path(tmp) / path.name
        subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "2",
                "--max-time",
                "300",
                "--output",
                str(f),
                item["url"],
            ],
            check=True,
        )
        if sha256(f.read_bytes()).hexdigest() != item["sha256"]:
            raise SystemExit(
                f"Unexpected contents for {path}. Check the upstream release."
            )
        f.replace(path)
print("Assets ready.")
