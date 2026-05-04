#!/usr/bin/env python3
"""Resume download BAAI/bge-m3 with progress bar.

Usage:
  python scripts/download_bge_m3.py
  python scripts/download_bge_m3.py --verify
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def load_env() -> Path:
    repo_root = Path(__file__).resolve().parent.parent

    try:
        from dotenv import load_dotenv

        load_dotenv(repo_root / ".env")
    except Exception:
        pass

    hf_home = os.getenv("HF_HOME", "").strip() or str(Path.home() / ".cache" / "huggingface")
    os.environ["HF_HOME"] = hf_home
    os.environ["HF_HUB_CACHE"] = str(Path(hf_home) / "hub")

    # keep progress bars visible
    os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)

    return Path(hf_home)


def folder_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for pp in path.rglob("*"):
        if pp.is_file():
            total += pp.stat().st_size
    return total / (1024**3)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Resume download BAAI/bge-m3")
    parser.add_argument(
        "--verify", action="store_true", help="Load SentenceTransformer and run one test encode"
    )
    args = parser.parse_args()

    hf_home = load_env()
    cache_dir = hf_home / "hub"

    print(f"HF_HOME: {hf_home}")
    print(f"HF_HUB_CACHE: {cache_dir}")
    print("\nResuming snapshot_download for BAAI/bge-m3 ...")

    from huggingface_hub import snapshot_download

    t0 = time.perf_counter()
    snapshot_path = snapshot_download(repo_id="BAAI/bge-m3", repo_type="model")
    elapsed = time.perf_counter() - t0

    print(f"\nDone in {elapsed:.1f}s")
    print(f"Snapshot: {snapshot_path}")

    model_cache = cache_dir / "models--BAAI--bge-m3"
    print(f"Cache size (approx): {folder_size_gb(model_cache):.2f} GB")

    if args.verify:
        print("\n[verify] Loading SentenceTransformer ...")
        t1 = time.perf_counter()
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("BAAI/bge-m3")
        vec = model.encode("test", show_progress_bar=False)
        print(f"[verify] OK, dim={len(vec)}")
        print(f"[verify] load+encode: {time.perf_counter() - t1:.1f}s")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
