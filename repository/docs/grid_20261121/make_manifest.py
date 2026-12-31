# -*- coding: utf-8 -*-
"""Build the delivery manifest for the exploratory grid round.

Enumerates every artefact with SHA-256 and size, plus the git commit trail, so a
reader can verify the package without trusting any single file.  Raw model files
are listed by hash (they stay in the run directories); large raw logs are listed
by path and hash as well.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files_under(base: Path, skip_dirs=("scratch", "models")):
    out = []
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(HERE)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if p.name == "MANIFEST.json":
            continue
        out.append(p)
    return out


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    entries = []
    for p in files_under(HERE):
        entries.append({"path": str(p.relative_to(HERE)), "size": p.stat().st_size,
                        "sha256": sha(p)})
    models = []
    for seed in (1, 2, 3, 4):
        for p in sorted((HERE / f"runs/U_s{seed}/models").glob("*.pt")):
            models.append({"path": str(p.relative_to(HERE)), "size": p.stat().st_size,
                           "sha256": sha(p)})
    payload = {
        "schema": "grid_delivery_manifest_v1",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": "Asia/Shanghai (UTC+8)",
        "status": "EXPLORATORY_NOT_BLIND",
        "repo": "code/c0_r1_p0_20261103",
        "git_head": git("rev-parse", "HEAD"),
        "git_log": git("log", "--oneline", "-12").splitlines(),
        "n_files": len(entries),
        "files": entries,
        "n_model_files": len(models),
        "model_files": models,
        "notes": [
            "scratch/ (smoke builds) is intentionally excluded from the manifest.",
            "Raw eval logs live under logs/ and are hashed here.",
            "Validation traces keep only manifest.json in git; per-seed trace files are hashed in evidence/trace_hashes.json.",
        ],
    }
    (HERE / "MANIFEST.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    print(json.dumps({"files": len(entries), "models": len(models),
                      "head": payload["git_head"]}, ensure_ascii=False))
    print("MANIFEST_OK")


if __name__ == "__main__":
    main()
