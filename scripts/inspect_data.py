from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path, limit: int) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--limit", type=int, default=2)
    args = parser.parse_args()

    for name in ("sft_train.jsonl", "sft_eval.jsonl", "dpo_train.jsonl", "dpo_eval.jsonl"):
        path = args.data_dir / name
        print(f"\n{name}: {count_lines(path)} rows")
        for row in read_jsonl(path, args.limit):
            print(json.dumps(row, ensure_ascii=False, indent=2)[:2000])


if __name__ == "__main__":
    main()
