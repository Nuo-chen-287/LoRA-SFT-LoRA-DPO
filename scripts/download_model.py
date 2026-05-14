"""Download Qwen3.5-9 from ModelScope into ./models/Qwen3.5-9B.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --revision master --local-dir /data/models/Qwen3.5-9B

After this finishes, pass `--model_name_or_path ./models/Qwen3.5-9B`
to the training and generation scripts.
"""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_MODEL_ID = "Qwen/Qwen3.5-9B"
DEFAULT_LOCAL_DIR = Path("./models/Qwen3.5-9B")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                        help=f"ModelScope model id (default: {DEFAULT_MODEL_ID})")
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR,
                        help=f"Local directory to save the model (default: {DEFAULT_LOCAL_DIR})")
    parser.add_argument("--revision", default=None,
                        help="Optional model revision / branch on ModelScope (e.g. master).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.local_dir.mkdir(parents=True, exist_ok=True)

    try:
        from modelscope import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "modelscope not installed. Run: pip install modelscope"
        ) from exc

    print(f"Downloading {args.model_id} -> {args.local_dir.resolve()}")
    kwargs = {"local_dir": str(args.local_dir)}
    if args.revision:
        kwargs["revision"] = args.revision

    snapshot_download(args.model_id, **kwargs)

    print()
    print(f"Done. Model is at: {args.local_dir.resolve()}")
    print("Next step example:")
    print(f"  python scripts/generate.py --model_name_or_path {args.local_dir} --use-4bit --interactive")


if __name__ == "__main__":
    main()
