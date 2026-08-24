#!/usr/bin/env python3
import argparse
import logging
import sys
from pathlib import Path

from channel_builder import ChannelBuilder


def parse_args():
    parser = argparse.ArgumentParser(description="Add Stage2 pocket conditioning channels.")
    parser.add_argument("--input", required=True, help="Processed dataset root.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("channel_config.yml")), help="Channel configuration file.")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes.")
    parser.add_argument("--pdb-list", help="Optional text file with one PDB ID per line.")
    parser.add_argument("--limit", type=int, help="Optional sample limit for quick checks.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args()


def load_pdb_filter(path):
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def main():
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input directory does not exist: {input_path}")
        return 1

    builder = ChannelBuilder(args.config)
    success_count, fail_count = builder.process_batch(
        str(input_path),
        n_workers=args.workers,
        pdb_filter=load_pdb_filter(args.pdb_list),
        limit=args.limit,
    )
    total = success_count + fail_count
    success_rate = success_count / total * 100.0 if total else 0.0
    print(f"processed={total} success={success_count} failed={fail_count} success_rate={success_rate:.1f}%")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
